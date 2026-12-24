"""DXHR AnimFragment (typeid 2) decoder and Blender 5.2 Action Slot importer."""

from __future__ import annotations

import json
import os
import struct
from collections import deque
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np

from ..core.anim_events import EVENT_FPS, AnimEvent, EventReader
from ..core.bigfile import normalize_game_path
from ..core.drm import DRMDatabase, Reference, Section, read_drm
from ..core.names import anim_name, anim_path

_U16 = struct.Struct("<H").unpack_from
_I16 = struct.Struct("<h").unpack_from
_F32 = struct.Struct("<f").unpack_from

# A channel whose values all lie within this range is stored as a single key.
_CONSTANT_TOLERANCE = 1e-6

Vec3 = tuple[float, float, float]


@dataclass
class DecodedChannel:
    bone_id: int
    rot_quats: np.ndarray  # shape (key_count, 4) as (w, x, y, z)
    trans: np.ndarray      # shape (key_count, 3)
    has_trans: bool
    trans_mask: int = 0    # 3-bit mask: bit 0=X, bit 1=Y, bit 2=Z
    has_rot: bool = True


@dataclass
class DecodedAnimation:
    anim_id: int
    section_id: int
    key_count: int
    time_per_key: int
    has_subtracted_frame: bool
    channels: list[DecodedChannel]
    # From the fragment header, in game units and radians.
    bounds_min: Vec3 = (0.0, 0.0, 0.0)
    bounds_max: Vec3 = (0.0, 0.0, 0.0)
    root_delta: Vec3 = (0.0, 0.0, 0.0)
    root_rotation: Vec3 = (0.0, 0.0, 0.0)


def _decode_piecewise_linear(
    val_buf: bytes,
    val_off: int,
    len_buf: bytes,
    len_off: int,
    key_count: int,
    fixed_point: bool,
    num_entries: int,
) -> np.ndarray:
    """Decode mode-2 piecewise-linear channel matching cdc::AnimDecoder."""
    out = np.empty(key_count, dtype=np.float32)
    if num_entries == 0:
        out.fill(0.0)
        return out

    if fixed_point:
        vals = np.frombuffer(val_buf, dtype="<i2", count=num_entries, offset=val_off).astype(np.float32) / 4096.0
    else:
        vals = np.frombuffer(val_buf, dtype="<f4", count=num_entries, offset=val_off)

    deltas = np.asarray(vals, dtype=np.float64)
    lengths = np.frombuffer(
        len_buf[len_off + 6 : len_off + 6 + num_entries - 1], dtype=np.uint8
    ).astype(np.float64)
    n_segs = len(lengths)
    if n_segs == 0:
        out.fill(deltas[0])
        return out

    # The first value is absolute, each later one is the change over its segment.
    starts = np.concatenate(([0.0], np.cumsum(lengths)))
    bases = np.cumsum(deltas[: n_segs + 1])
    slopes = np.zeros(n_segs + 1)  # the extra segment holds the last value
    np.divide(deltas[1 : n_segs + 1], lengths, out=slopes[:-1], where=lengths > 0)

    keys = np.arange(key_count, dtype=np.float64)
    # A key on a boundary belongs to the segment that ends there.
    seg = np.searchsorted(starts[1:], keys, side="left")
    out[:] = bases[seg] + (keys - starts[seg]) * slopes[seg]
    return out


def _quat_log_to_wxyz(rot_log: np.ndarray) -> np.ndarray:
    """Vectorized conversion of exponential-map QuatLog (N, 3) to unit quaternions (N, 4) wxyz."""
    n = rot_log.shape[0]
    quats = np.zeros((n, 4), dtype=np.float32)
    angles_sq = np.sum(rot_log * rot_log, axis=1)
    angles = np.sqrt(angles_sq)

    small = angles < 1e-6
    quats[small, 0] = 1.0

    nz = ~small
    if np.any(nz):
        half = 0.5 * angles[nz]
        s = np.sin(half) / angles[nz]
        quats[nz, 0] = np.cos(half)
        quats[nz, 1:4] = rot_log[nz] * s[:, None]

    # q and -q are the same rotation: flip keys so neighbours interpolate the short way
    if n > 1:
        flips = np.einsum("ij,ij->i", quats[1:], quats[:-1]) < 0.0
        if flips.any():
            quats[1:][np.cumsum(flips) % 2 == 1] *= -1.0

    return quats


def decode_anim_fragment(anim_ref: Reference) -> DecodedAnimation | None:
    """Decode a cdc::AnimFragment section (typeid 2)."""
    payload = anim_ref.section.payload
    off = anim_ref.offset
    if off + 0x60 > len(payload):
        return None

    anim_id, key_count, time_per_key = struct.unpack_from("<hHh", payload, off + 0x30)
    if key_count == 0:
        return None
    seg_count = payload[off + 0x36]
    has_sub = bool(struct.unpack_from("<I", payload, off + 0x40)[0])
    header = struct.unpack_from("<12f", payload, off)

    bone_ids_ref = anim_ref.deref(0x50)
    masks_ref = anim_ref.deref(0x54)
    lengths_ref = anim_ref.deref(0x58)
    values_ref = anim_ref.deref(0x5C)

    if not isinstance(bone_ids_ref, Reference) or not isinstance(masks_ref, Reference):
        return None
    if not isinstance(values_ref, Reference):
        return None

    bone_ids_buf = bone_ids_ref.section.payload
    bone_ids_off = bone_ids_ref.offset

    masks_buf = masks_ref.section.payload
    masks_off = masks_ref.offset + 2  # skip 1-uint16 header

    val_buf = values_ref.section.payload
    val_off = values_ref.offset + 4  # skip 1-float header

    len_buf = lengths_ref.section.payload if isinstance(lengths_ref, Reference) else b""
    len_off = lengths_ref.offset if isinstance(lengths_ref, Reference) else 0

    channels: list[DecodedChannel] = []

    if key_count == 1:
        # Single-frame pose decompression (AnimFragmentNode::DecompressPose)
        for i in range(seg_count):
            if bone_ids_off + 2 * i + 2 > len(bone_ids_buf) or masks_off + 2 * i + 2 > len(masks_buf):
                break
            bone_id = _U16(bone_ids_buf, bone_ids_off + 2 * i)[0]
            mask = _U16(masks_buf, masks_off + 2 * i)[0] & 0xFF
            rot = np.zeros((1, 3), dtype=np.float32)
            trans = np.zeros((1, 3), dtype=np.float32)
            rot_mask = mask & 0x7
            has_rot = bool(rot_mask)
            trans_mask = (mask >> 4) & 0x7
            has_trans = bool(trans_mask)

            comp_idx = 0
            while mask:
                if mask & 1:
                    if val_off + 4 > len(val_buf):
                        break
                    val = _F32(val_buf, val_off)[0]
                    val_off += 4
                    if comp_idx < 3:
                        rot[0, comp_idx] = val
                    elif 4 <= comp_idx < 7:
                        trans[0, comp_idx - 4] = val
                mask >>= 1
                comp_idx += 1

            channels.append(
                DecodedChannel(
                    bone_id=bone_id,
                    rot_quats=_quat_log_to_wxyz(rot),
                    trans=trans,
                    has_trans=has_trans,
                    trans_mask=trans_mask,
                    has_rot=has_rot,
                )
            )
    else:
        # Multi-keyframe animation decompression (AnimFragmentNode::DecompressFrame)
        for i in range(seg_count):
            if bone_ids_off + 2 * i + 2 > len(bone_ids_buf) or masks_off + 2 * i + 2 > len(masks_buf):
                break
            bone_id = _U16(bone_ids_buf, bone_ids_off + 2 * i)[0]
            mask = _U16(masks_buf, masks_off + 2 * i)[0]
            channel_flags = mask & 0xF00
            if channel_flags:
                # Skip unsupported high-byte flags safely
                break

            rot = np.zeros((key_count, 3), dtype=np.float32)
            trans = np.zeros((key_count, 3), dtype=np.float32)
            rot_mask = mask & 0x7
            has_rot = bool(rot_mask)
            trans_mask = (mask >> 4) & 0x7
            has_trans = bool(trans_mask)

            comp_idx = 0
            while mask:
                if mask & 1:
                    if len_off + 2 > len(len_buf):
                        break
                    mode = _U16(len_buf, len_off)[0]
                    if mode == 0:  # tabulated raw
                        fmt16 = _U16(len_buf, len_off + 2)[0]
                        len_off += 4
                        if fmt16:
                            vals = (
                                np.frombuffer(val_buf, dtype="<i2", count=key_count, offset=val_off)
                                .astype(np.float32)
                                / 4096.0
                            )
                            val_off += 2 * ((key_count + 1) & ~1)
                        else:
                            vals = np.frombuffer(
                                val_buf, dtype="<f4", count=key_count, offset=val_off
                            ).copy()
                            val_off += 4 * key_count
                    elif mode == 1:  # constant
                        v = _F32(val_buf, val_off)[0]
                        vals = np.full(key_count, v, dtype=np.float32)
                        val_off += 4
                        len_off += 2
                    elif mode == 2:  # piecewise-linear
                        fmt16 = _U16(len_buf, len_off + 2)[0]
                        num_entries = _U16(len_buf, len_off + 4)[0]
                        vals = _decode_piecewise_linear(
                            val_buf,
                            val_off,
                            len_buf,
                            len_off,
                            key_count,
                            bool(fmt16),
                            num_entries,
                        )
                        if fmt16:
                            val_off += 2 * ((num_entries + 1) & ~1)
                        else:
                            val_off += 4 * num_entries
                        len_off += 5 + (num_entries | 1)
                    else:  # zero
                        vals = np.zeros(key_count, dtype=np.float32)
                        len_off += 2

                    if comp_idx < 3:
                        rot[:, comp_idx] = vals
                    elif 4 <= comp_idx < 7:
                        trans[:, comp_idx - 4] = vals

                mask >>= 1
                comp_idx += 1

            channels.append(
                DecodedChannel(
                    bone_id=bone_id,
                    rot_quats=_quat_log_to_wxyz(rot),
                    trans=trans,
                    has_trans=has_trans,
                    trans_mask=trans_mask,
                    has_rot=has_rot,
                )
            )

    return DecodedAnimation(
        anim_id=anim_id & 0xFFFF,
        section_id=anim_ref.section.s_id,
        key_count=key_count,
        time_per_key=time_per_key,
        has_subtracted_frame=has_sub,
        channels=channels,
        bounds_min=header[0:3],
        bounds_max=header[3:6],
        root_delta=header[6:9],
        root_rotation=header[9:12],
    )


@dataclass
class _BoneRest:
    name: str
    pivot: np.ndarray  # parent-space head position, scaled
    rot: np.ndarray  # 3x3 armature-space rest rotation
    inv: np.ndarray  # inverse of the 3x3 rest matrix


class _Rig:
    """Rest data of an imported armature, read once per import."""

    def __init__(self, armature_obj: bpy.types.Object) -> None:
        arm_data: bpy.types.Armature = armature_obj.data
        self.scale = float(arm_data.get("dxhr_scale", 1.0))
        self.by_id: dict[int, _BoneRest] = {}
        self.by_index: dict[int, _BoneRest] = {}
        for bone in arm_data.bones:
            rest = bone.matrix_local.to_3x3()
            info = _BoneRest(
                name=bone.name,
                pivot=np.array(bone.get("dxhr_pivot", (0.0, 0.0, 0.0))[:], dtype=np.float64),
                rot=np.array(rest.to_quaternion().to_matrix(), dtype=np.float64),
                inv=np.array(rest.inverted(), dtype=np.float64),
            )
            bone_id = int(bone.get("dxhr_bone_id", -1))
            bone_index = int(bone.get("dxhr_bone_index", -1))
            if bone_id >= 0:
                self.by_id[bone_id] = info
            if bone_index >= 0:
                self.by_index[bone_index] = info

    def bone_for(self, channel_index: int, bone_id: int) -> _BoneRest | None:
        # Channels are matched by position only on armatures without any bone IDs.
        return self.by_id.get(bone_id) if self.by_id else self.by_index.get(channel_index)

    @property
    def animatable(self) -> list[_BoneRest]:
        return list((self.by_id or self.by_index).values())


def _new_curves(fcurves, path: str, frames: np.ndarray, values: np.ndarray) -> None:
    """Create one F-Curve per column of `values`; an unchanging property gets one key."""
    if len(values) > 1 and (np.ptp(values, axis=0) <= _CONSTANT_TOLERANCE).all():
        values = values[:1]
    n = len(values)
    co = np.empty(n * 2, dtype=np.float32)
    co[0::2] = frames[:n]
    for comp in range(values.shape[1]):
        co[1::2] = values[:, comp]
        points = (fc := fcurves.new(path, index=comp)).keyframe_points
        points.add(n)
        points.foreach_set("co", co)
        fc.update()


def _key_rest_pose(fcurves, bone_names, keyed: set[str], frames: np.ndarray) -> None:
    """Add one rest-pose key for each bone rotation/location path not in `keyed`.

    Blender leaves unkeyed pose channels as they are when the active action
    changes, so without these keys a clip inherits the previous clip's offsets.
    """
    for name in bone_names:
        for prop, rest in (
            ("rotation_quaternion", np.array([[1.0, 0.0, 0.0, 0.0]])),
            ("location", np.zeros((1, 3))),
        ):
            path = f'pose.bones["{name}"].{prop}'
            if path not in keyed:
                _new_curves(fcurves, path, frames, rest)


def apply_animation_to_armature(
    armature_obj: bpy.types.Object,
    anim: DecodedAnimation,
    action_name: str,
    *,
    fps: float = 30.0,
    assign_action: bool = True,
    rig: _Rig | None = None,
) -> bpy.types.Action:
    """Create a Blender 5.2 Layered Action + Slot and populate F-Curves via foreach_set."""
    if rig is None:
        rig = _Rig(armature_obj)

    action = bpy.data.actions.new(action_name)
    slot = action.slots.new(id_type="OBJECT", name=armature_obj.name)
    layer = action.layers.new(name="Base")
    strip = layer.strips.new(type="KEYFRAME")
    channelbag = strip.channelbag(slot, ensure=True)
    fcurves = channelbag.fcurves

    # Frame timing: in CDC Engine, timePerKey == 100 equals 1 frame at 30fps
    step = max(0.01, float(anim.time_per_key) / 100.0) * (fps / 30.0)
    frames_np = (np.arange(anim.key_count, dtype=np.float32) * step) + 1.0

    keyed_paths: set[str] = set()
    for ch_idx, ch in enumerate(anim.channels):
        bone = rig.bone_for(ch_idx, ch.bone_id)
        if bone is None:
            continue

        # Parent-space rotation q to pose-bone space: rest^-1 * q * rest, which
        # keeps w and turns the vector part by the inverse rest rotation.
        q_basis = ch.rot_quats.copy()
        q_basis[:, 1:] = ch.rot_quats[:, 1:] @ bone.rot
        dp_rot = f'pose.bones["{bone.name}"].rotation_quaternion'
        keyed_paths.add(dp_rot)
        _new_curves(fcurves, dp_rot, frames_np, q_basis)

        if ch.has_trans:
            delta = ch.trans.astype(np.float64) * rig.scale
            if not anim.has_subtracted_frame:
                delta -= bone.pivot
            for axis in range(3):
                if not ch.trans_mask & (1 << axis):
                    delta[:, axis] = 0.0
            dp_loc = f'pose.bones["{bone.name}"].location'
            keyed_paths.add(dp_loc)
            _new_curves(fcurves, dp_loc, frames_np, delta @ bone.inv.T)

    _key_rest_pose(fcurves, [bone.name for bone in rig.animatable], keyed_paths, frames_np)

    # Ensure pose bones use QUATERNION rotation mode
    for pb in armature_obj.pose.bones:
        if pb.rotation_mode != "QUATERNION":
            pb.rotation_mode = "QUATERNION"

    # Manual frame range so the clip length survives NLA use and export, and a
    # fake user so actions not assigned to the armature are kept on save.
    first, last = float(frames_np[0]), float(frames_np[-1])
    action.use_frame_range = True
    action.frame_start = first
    action.frame_end = max(last, first + 1.0)
    action.use_fake_user = True

    if assign_action:
        if armature_obj.animation_data is None:
            armature_obj.animation_data_create()
        armature_obj.animation_data.action = action
        armature_obj.animation_data.action_slot = slot

    action["dxhr_anim_id"] = anim.anim_id
    action["dxhr_section_id"] = anim.section_id
    action["dxhr_key_count"] = anim.key_count
    source = anim_path(anim.section_id)
    if source:
        action["dxhr_source_path"] = source
    return action


def _add_event_markers(action: bpy.types.Action, events: list[AnimEvent], fps: float) -> None:
    """Add clip events as pose markers, and all of them as JSON in ``dxhr_events``.

    Events after the last frame (leftovers in the game data, or timers on
    single-frame poses) are only in the JSON.
    """
    if not events:
        return
    records = []
    for event in events:
        frame = 1.0 + event.frame * fps / EVENT_FPS
        records.append(event.as_dict() | {"blender_frame": round(frame, 3)})
        if frame <= action.frame_end + 0.5:
            action.pose_markers.new(event.label).frame = int(round(frame))
    action["dxhr_events"] = json.dumps(records)


def _add_root_motion(action: bpy.types.Action, anim: DecodedAnimation, scale: float) -> None:
    """Store the clip's root motion and bounding box as custom properties."""
    action["dxhr_root_delta"] = [v * scale for v in anim.root_delta]
    action["dxhr_root_rotation"] = list(anim.root_rotation)
    action["dxhr_bounds_min"] = [v * scale for v in anim.bounds_min]
    action["dxhr_bounds_max"] = [v * scale for v in anim.bounds_max]


def clip_name(drm_base: str, section_id: int) -> str:
    """Game name of a clip (from the bundled animlist), else ``<drm>_0x<id>``."""
    return anim_name(section_id) or f"{drm_base}_0x{section_id:04x}"


def list_animations_in_drm(sections) -> list[tuple[int, int, int, int]]:
    """Return [(section_index, s_id, key_count, seg_count)] for all AnimFragments."""
    out: list[tuple[int, int, int, int]] = []
    for sec in sections:
        if sec.typeid == 2 and len(sec.payload) >= 0x60:
            key_cnt = _U16(sec.payload, 0x32)[0]
            seg_cnt = sec.payload[0x36]
            out.append((sec.index, sec.s_id, key_cnt, seg_cnt))
    return out


@dataclass(frozen=True)
class _AnimSource:
    """A DRM holding AnimFragments."""

    path: str
    sections: Any
    root: int | None

    @property
    def base(self) -> str:
        return os.path.splitext(os.path.basename(self.path.replace("\\", "/")))[0]

    def candidates(self) -> list[tuple[_AnimSource, Section]]:
        return [(self, sec) for sec in self.sections if sec.typeid == 2]


def _normalize_dep_drm(dep: str) -> str:
    d = dep.strip()
    if d and not d.lower().endswith(".drm"):
        d += ".drm"
    return normalize_game_path(d)


def _should_skip_anim_dep(dep: str) -> bool:
    dl = dep.strip().lower().replace("/", "\\")
    return (
        not dl
        or dl.endswith("_dx9.drm")
        or dl.startswith("shaderlibs\\")
        or "\\shaderlibs\\" in dl
        or "barkevents\\" in dl
    )


def _find_animation_drms(
    db: DRMDatabase, start_drm_path: str, *, raise_if_missing_root: bool = False
) -> list[_AnimSource]:
    """Find AnimFragment-bearing DRMs starting at start_drm_path or via transitive drm_deps."""
    start_canon = _normalize_dep_drm(start_drm_path)
    sections, root, extra = db.load(start_canon, load_dependencies=False)
    if sections is None:
        if raise_if_missing_root:
            raise FileNotFoundError(f"Could not load animation DRM: {start_drm_path}")
        return []

    if any(sec.typeid == 2 for sec in sections):
        return [_AnimSource(start_canon, sections, root)]

    if extra is None:
        return []

    results: list[_AnimSource] = []
    visited: set[str] = {start_canon}
    queue: deque[str] = deque()
    for dep in extra.iter_drm_dependencies():
        if not _should_skip_anim_dep(dep):
            queue.append(_normalize_dep_drm(dep))

    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        cur_secs, cur_root, cur_ext = db.load(cur, load_dependencies=False)
        if cur_secs is None:
            continue
        if any(sec.typeid == 2 for sec in cur_secs):
            results.append(_AnimSource(cur, cur_secs, cur_root))
        if cur_ext is not None:
            for dep in cur_ext.iter_drm_dependencies():
                if not _should_skip_anim_dep(dep):
                    nd = _normalize_dep_drm(dep)
                    if nd not in visited:
                        queue.append(nd)

    return results


def _anim_matches_armature(arm_bone_ids, anim: DecodedAnimation) -> bool:
    """Return True if the decoded animation targets these bones with non-empty motion."""
    if not arm_bone_ids:
        return True

    matched = [ch for ch in anim.channels if ch.bone_id in arm_bone_ids]
    if not matched:
        return False
    if not any(ch.has_rot or ch.has_trans for ch in matched):
        return False

    n_arm = len(arm_bone_ids)
    n_anim = len(anim.channels)
    n_match = len(matched)
    if n_arm > 1 and n_anim > 1:
        if n_match < 2:
            return False
        if (n_match / n_anim) < 0.5 and (n_match / n_arm) < 0.5:
            return False
    elif n_arm == 1 and n_anim > 1:
        if (n_match / n_anim) < 0.5:
            return False

    return True


def _section_key_count(sec: Section) -> int:
    return _U16(sec.payload, 0x32)[0] if len(sec.payload) >= 0x34 else 0


def _clip_events(readers: list[EventReader], anim_id: int) -> list[AnimEvent]:
    """Events from the first animation table that has a list for the clip."""
    for reader in readers:
        if events := reader.events(anim_id):
            return events
    return []


def _event_readers(
    source: _AnimSource, db: DRMDatabase | None, context_drms: list[str]
) -> list[EventReader]:
    """Readers to ask for the events of a source's clips, most specific first.

    A character's own table wins over the shared animlib's. The character DRM
    also holds the footstep sounds that events in an animlib only refer to.
    """
    if db is None:
        return [EventReader(source.sections, source.root)]
    names = db.get_object_list()
    readers: list[EventReader] = []
    context: list[Section] = []
    for path in dict.fromkeys(_normalize_dep_drm(p) for p in context_drms if p):
        sections, root, _extra = db.load(path)
        if sections is not None and path != source.path:
            readers.append(EventReader(sections, root, names))
            context.extend(sections)
    readers.append(EventReader(source.sections, source.root, names, extra_sections=context))
    return readers


def _import_candidates(
    armature_obj: bpy.types.Object,
    candidates: list[tuple[_AnimSource, Section]],
    *,
    max_anims: int,
    fps: float,
    import_events: bool = False,
    import_root_motion: bool = False,
    db: DRMDatabase | None = None,
    drm_path: str = "",
) -> list[bpy.types.Action]:
    """Decode and apply (source, section) candidates onto the armature.

    Multi-key clips are imported before single-frame poses, so bind poses do not
    use up max_anims, and the first multi-key clip becomes the active action.
    Within each group clips go by section ID: the order sections are stored in a
    DRM is arbitrary (Jensen's starts with his death clips).
    The scene frame range is set to the active action's range.
    """
    ordered = sorted(candidates, key=lambda c: (_section_key_count(c[1]) <= 1, c[1].s_id))
    actions: list[bpy.types.Action] = []
    assigned: bpy.types.Action | None = None
    seen: set[int] = set()
    rig = _Rig(armature_obj)
    context_drms = [str(armature_obj.get("dxhr_source_drm", "")).strip(), drm_path]
    readers: dict[str, list[EventReader]] = {}

    for source, sec in ordered:
        if sec.s_id in seen:
            continue
        anim = decode_anim_fragment(Reference(source.sections, sec, 0))
        if anim is None or not anim.channels:
            continue
        if not _anim_matches_armature(rig.by_id, anim):
            continue
        seen.add(sec.s_id)

        act = apply_animation_to_armature(
            armature_obj,
            anim,
            clip_name(source.base, sec.s_id),
            fps=fps,
            assign_action=assigned is None,
            rig=rig,
        )
        if import_events:
            if source.path not in readers:
                readers[source.path] = _event_readers(source, db, context_drms)
            _add_event_markers(act, _clip_events(readers[source.path], sec.s_id), fps)
        if import_root_motion:
            _add_root_motion(act, anim, rig.scale)
        if assigned is None:
            assigned = act
        actions.append(act)
        if len(actions) >= max_anims:
            break

    if actions:
        # The Dope Sheet's "Only Show Selected" filter (on by default in the
        # Animation workspace) hides channels of unselected bones, which would
        # make every imported key invisible.
        for pb in armature_obj.pose.bones:
            pb.select = True
    if assigned is not None:
        _set_scene_range(bpy.context.scene, assigned)
        bpy.context.scene.frame_current = bpy.context.scene.frame_start
    return actions


def _set_scene_range(scene: bpy.types.Scene, action: bpy.types.Action) -> None:
    start, end = action.frame_range
    start_i = int(round(start))
    end_i = max(int(round(end)), start_i)
    if scene.frame_start != start_i or scene.frame_end != end_i:
        scene.frame_start = start_i
        scene.frame_end = end_i


def _on_action_changed() -> None:
    """Follow the active DXHR armature's action with the scene frame range.

    Switching clips in the Action Editor otherwise keeps the previous clip's
    range, so playback loops at the wrong frame.
    """
    context = bpy.context
    scene = getattr(context, "scene", None)
    view_layer = getattr(context, "view_layer", None)
    obj = view_layer.objects.active if view_layer is not None else None
    if scene is None or obj is None or obj.type != "ARMATURE" or obj.animation_data is None:
        return
    action = obj.animation_data.action
    if action is not None and "dxhr_anim_id" in action:
        _set_scene_range(scene, action)


_MSGBUS_OWNER = object()


def _subscribe_action_changes() -> None:
    bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    # The Action Editor's action selector writes AnimData.action directly.
    bpy.msgbus.subscribe_rna(
        key=(bpy.types.AnimData, "action"), owner=_MSGBUS_OWNER, args=(), notify=_on_action_changed
    )


@bpy.app.handlers.persistent
def _on_load_post(*_args) -> None:
    # Message bus subscriptions are dropped when a file is loaded.
    _subscribe_action_changes()


def register_action_range_sync() -> None:
    _subscribe_action_changes()
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)


def unregister_action_range_sync() -> None:
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)


def import_animations_from_db(
    db: DRMDatabase,
    drm_path: str,
    armature_obj: bpy.types.Object,
    *,
    section_ids: set[int] | None = None,
    max_anims: int = 20,
    fps: float = 30.0,
    import_events: bool = False,
    import_root_motion: bool = False,
) -> list[bpy.types.Action]:
    """Import AnimFragment sections from a DRM (or its linked animlibs) onto an Armature.

    import_events adds the clips' sounds, prop attachments and gameplay triggers as
    pose markers; import_root_motion stores root motion and bounds as custom properties.
    """
    candidates = _collect_db_candidates(db, drm_path, armature_obj)
    if section_ids is not None:
        candidates = [c for c in candidates if c[1].s_id in section_ids]
    return _import_candidates(
        armature_obj,
        candidates,
        max_anims=max_anims,
        fps=fps,
        import_events=import_events,
        import_root_motion=import_root_motion,
        db=db,
        drm_path=drm_path,
    )


def _collect_db_candidates(
    db: DRMDatabase, drm_path: str, armature_obj: bpy.types.Object | None
) -> list[tuple[_AnimSource, Section]]:
    """Return (source, section) for every AnimFragment reachable from drm_path.

    Falls back to the armature's source DRM when drm_path leads to no animations.
    """
    anim_sources = _find_animation_drms(db, drm_path, raise_if_missing_root=True)
    if not anim_sources and armature_obj is not None:
        src_drm = str(armature_obj.get("dxhr_source_drm", "")).strip()
        if src_drm and _normalize_dep_drm(src_drm) != _normalize_dep_drm(drm_path):
            anim_sources = _find_animation_drms(db, src_drm, raise_if_missing_root=False)

    return [c for source in anim_sources for c in source.candidates()]


def list_animation_clips(
    db: DRMDatabase, drm_path: str, armature_obj: bpy.types.Object | None = None
) -> list[tuple[str, int, int]]:
    """Return [(drm_base, section_id, key_count)] for the clips import would consider, by ID.

    A section ID found in several animation DRMs is listed once, from the first.
    """
    seen: set[int] = set()
    out: list[tuple[str, int, int]] = []
    for source, sec in _collect_db_candidates(db, drm_path, armature_obj):
        if sec.s_id in seen:
            continue
        seen.add(sec.s_id)
        out.append((source.base, sec.s_id, _section_key_count(sec)))
    out.sort(key=lambda c: c[1])
    return out


def import_animations_from_file(
    filepath: str,
    armature_obj: bpy.types.Object,
    *,
    max_anims: int = 20,
    fps: float = 30.0,
    import_events: bool = False,
    import_root_motion: bool = False,
) -> list[bpy.types.Action]:
    """Import AnimFragment sections from a standalone .drm file on disk."""
    with open(filepath, "rb") as f:
        data = f.read()
    sections, root, _extra = read_drm(data)
    if not sections:
        raise ValueError(f"Invalid DRM file: {filepath}")

    return _import_candidates(
        armature_obj,
        _AnimSource(filepath, sections, root).candidates(),
        max_anims=max_anims,
        fps=fps,
        import_events=import_events,
        import_root_motion=import_root_motion,
    )
