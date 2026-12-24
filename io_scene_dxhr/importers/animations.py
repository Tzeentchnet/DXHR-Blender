"""DXHR AnimFragment (typeid 2) decoder and Blender 5.2 Action Slot importer."""

from __future__ import annotations

import os
import struct
from collections import deque
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from ..core.bigfile import normalize_game_path
from ..core.drm import DRMDatabase, Reference, Section, read_drm
from ..core.names import anim_name, anim_path

_U16 = struct.Struct("<H").unpack_from
_I16 = struct.Struct("<h").unpack_from
_F32 = struct.Struct("<f").unpack_from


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

    seg_lens_start = len_off + 6
    max_segs = max(0, num_entries - 1)
    seg_lens = len_buf[seg_lens_start : seg_lens_start + max_segs]

    cur_base = float(vals[0])
    seg_idx = 0
    total = 0

    for k in range(key_count):
        while seg_idx < len(seg_lens) and (k - total) > seg_lens[seg_idx]:
            total += seg_lens[seg_idx]
            cur_base += float(vals[seg_idx + 1])
            seg_idx += 1

        if seg_idx < len(seg_lens) and seg_lens[seg_idx] > 0 and (seg_idx + 1) < len(vals):
            slope = float(vals[seg_idx + 1]) / float(seg_lens[seg_idx])
            out[k] = cur_base + (k - total) * slope
        else:
            out[k] = cur_base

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

    # Enforce shortest-path sign continuity across consecutive keyframes
    for k in range(1, n):
        if float(np.dot(quats[k], quats[k - 1])) < 0.0:
            quats[k] = -quats[k]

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
    )


def _key_rest_pose(fcurves, bone_names, keyed: set[str], frame: float) -> None:
    """Add one rest-pose key for each bone rotation/location path not in `keyed`.

    Blender leaves unkeyed pose channels as they are when the active action
    changes, so without these keys a clip inherits the previous clip's offsets.
    """
    for name in bone_names:
        for prop, rest in (
            ("rotation_quaternion", (1.0, 0.0, 0.0, 0.0)),
            ("location", (0.0, 0.0, 0.0)),
        ):
            path = f'pose.bones["{name}"].{prop}'
            if path in keyed:
                continue
            for comp, value in enumerate(rest):
                fc = fcurves.new(path, index=comp)
                fc.keyframe_points.add(1)
                fc.keyframe_points.foreach_set("co", (frame, value))
                fc.update()


def apply_animation_to_armature(
    armature_obj: bpy.types.Object,
    anim: DecodedAnimation,
    action_name: str,
    *,
    fps: float = 30.0,
    assign_action: bool = True,
) -> bpy.types.Action:
    """Create a Blender 5.2 Layered Action + Slot and populate F-Curves via foreach_set."""
    arm_data: bpy.types.Armature = armature_obj.data
    scale = float(arm_data.get("dxhr_scale", 1.0))

    # Build bone_id -> (bone_name, pivot_vec, rest_rot_mat3, rest_rot_quat)
    id_to_bone: dict[int, tuple[str, Vector, Matrix, Quaternion]] = {}
    idx_to_bone: dict[int, tuple[str, Vector, Matrix, Quaternion]] = {}
    for bone in arm_data.bones:
        b_idx = int(bone.get("dxhr_bone_index", -1))
        b_id = int(bone.get("dxhr_bone_id", -1))
        raw_piv = bone.get("dxhr_pivot", (0.0, 0.0, 0.0))
        piv = Vector((raw_piv[0], raw_piv[1], raw_piv[2]))
        rest_mat3 = bone.matrix_local.to_3x3()
        rest_q = rest_mat3.to_quaternion()
        info = (bone.name, piv, rest_mat3, rest_q)
        if b_id >= 0:
            id_to_bone[b_id] = info
        if b_idx >= 0:
            idx_to_bone[b_idx] = info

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
        target = id_to_bone.get(ch.bone_id)
        if target is None and not id_to_bone:
            target = idx_to_bone.get(ch_idx)
        if target is None:
            continue

        bone_name, piv, rest_mat3, rest_q = target
        rest_q_inv = rest_q.inverted()
        rest_inv3 = rest_mat3.inverted()

        # Convert CDC parent-space quaternion q_cdc to Blender pose-bone local space:
        # q_basis = rest_q_inv * q_cdc * rest_q
        q_basis = np.empty((anim.key_count, 4), dtype=np.float32)
        for k in range(anim.key_count):
            q_cdc = Quaternion(ch.rot_quats[k])
            qb = rest_q_inv @ q_cdc @ rest_q
            q_basis[k] = (qb.w, qb.x, qb.y, qb.z)
            if k > 0 and float(np.dot(q_basis[k], q_basis[k - 1])) < 0.0:
                q_basis[k] = -q_basis[k]

        dp_rot = f'pose.bones["{bone_name}"].rotation_quaternion'
        keyed_paths.add(dp_rot)
        for comp in range(4):
            fc = fcurves.new(dp_rot, index=comp)
            fc.keyframe_points.add(anim.key_count)
            co = np.empty(anim.key_count * 2, dtype=np.float32)
            co[0::2] = frames_np
            co[1::2] = q_basis[:, comp]
            fc.keyframe_points.foreach_set("co", co)
            fc.update()

        if ch.has_trans:
            tmask = ch.trans_mask if ch.trans_mask else 0x7
            loc_basis = np.empty((anim.key_count, 3), dtype=np.float32)
            for k in range(anim.key_count):
                if anim.has_subtracted_frame:
                    delta = Vector((
                        ch.trans[k, 0] * scale if (tmask & 1) else 0.0,
                        ch.trans[k, 1] * scale if (tmask & 2) else 0.0,
                        ch.trans[k, 2] * scale if (tmask & 4) else 0.0,
                    ))
                else:
                    delta = Vector((
                        (ch.trans[k, 0] * scale - piv[0]) if (tmask & 1) else 0.0,
                        (ch.trans[k, 1] * scale - piv[1]) if (tmask & 2) else 0.0,
                        (ch.trans[k, 2] * scale - piv[2]) if (tmask & 4) else 0.0,
                    ))
                lb = rest_inv3 @ delta
                loc_basis[k] = (lb.x, lb.y, lb.z)

            dp_loc = f'pose.bones["{bone_name}"].location'
            keyed_paths.add(dp_loc)
            for comp in range(3):
                fc = fcurves.new(dp_loc, index=comp)
                fc.keyframe_points.add(anim.key_count)
                co = np.empty(anim.key_count * 2, dtype=np.float32)
                co[0::2] = frames_np
                co[1::2] = loc_basis[:, comp]
                fc.keyframe_points.foreach_set("co", co)
                fc.update()

    animatable = id_to_bone or idx_to_bone
    _key_rest_pose(
        fcurves, [info[0] for info in animatable.values()], keyed_paths, float(frames_np[0])
    )

    # Ensure pose bones use QUATERNION rotation mode
    for pb in armature_obj.pose.bones:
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
) -> list[tuple[str, Any]]:
    """Find AnimFragment-bearing DRMs starting at start_drm_path or via transitive drm_deps."""
    start_canon = _normalize_dep_drm(start_drm_path)
    sections, _root, extra = db.load(start_canon, load_dependencies=False)
    if sections is None:
        if raise_if_missing_root:
            raise FileNotFoundError(f"Could not load animation DRM: {start_drm_path}")
        return []

    if any(sec.typeid == 2 for sec in sections):
        return [(start_canon, sections)]

    if extra is None:
        return []

    results: list[tuple[str, Any]] = []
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
        cur_secs, _r, cur_ext = db.load(cur, load_dependencies=False)
        if cur_secs is None:
            continue
        if any(sec.typeid == 2 for sec in cur_secs):
            results.append((cur, cur_secs))
        if cur_ext is not None:
            for dep in cur_ext.iter_drm_dependencies():
                if not _should_skip_anim_dep(dep):
                    nd = _normalize_dep_drm(dep)
                    if nd not in visited:
                        queue.append(nd)

    return results


def _anim_matches_armature(armature_obj: bpy.types.Object, anim: DecodedAnimation) -> bool:
    """Return True if the decoded animation targets this armature with non-empty motion."""
    arm_bone_ids = {
        int(b.get("dxhr_bone_id", -1))
        for b in armature_obj.data.bones
        if int(b.get("dxhr_bone_id", -1)) >= 0
    }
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


def _import_candidates(
    armature_obj: bpy.types.Object,
    candidates: list[tuple[str, Any, Section]],
    *,
    max_anims: int,
    fps: float,
) -> list[bpy.types.Action]:
    """Decode and apply (drm_base, sections, section) candidates onto the armature.

    Multi-key clips are imported before single-frame poses, so bind poses do not
    use up max_anims, and the first multi-key clip becomes the active action.
    Within each group clips go by section ID: the order sections are stored in a
    DRM is arbitrary (Jensen's starts with his death clips).
    The scene frame range is set to the active action's range.
    """
    ordered = sorted(candidates, key=lambda c: (_section_key_count(c[2]) <= 1, c[2].s_id))
    actions: list[bpy.types.Action] = []
    assigned: bpy.types.Action | None = None
    seen: set[int] = set()

    for base, sections, sec in ordered:
        if sec.s_id in seen:
            continue
        anim = decode_anim_fragment(Reference(sections, sec, 0))
        if anim is None or not anim.channels:
            continue
        if not _anim_matches_armature(armature_obj, anim):
            continue
        seen.add(sec.s_id)

        act = apply_animation_to_armature(
            armature_obj,
            anim,
            clip_name(base, sec.s_id),
            fps=fps,
            assign_action=assigned is None,
        )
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
) -> list[bpy.types.Action]:
    """Import AnimFragment sections from a DRM (or its linked animlibs) onto an Armature."""
    candidates = _collect_db_candidates(db, drm_path, armature_obj)
    if section_ids is not None:
        candidates = [c for c in candidates if c[2].s_id in section_ids]
    return _import_candidates(armature_obj, candidates, max_anims=max_anims, fps=fps)


def _collect_db_candidates(
    db: DRMDatabase, drm_path: str, armature_obj: bpy.types.Object | None
) -> list[tuple[str, Any, Section]]:
    """Return (drm_base, sections, section) for every AnimFragment reachable from drm_path.

    Falls back to the armature's source DRM when drm_path leads to no animations.
    """
    anim_sources = _find_animation_drms(db, drm_path, raise_if_missing_root=True)
    if not anim_sources and armature_obj is not None:
        src_drm = str(armature_obj.get("dxhr_source_drm", "")).strip()
        if src_drm and _normalize_dep_drm(src_drm) != _normalize_dep_drm(drm_path):
            anim_sources = _find_animation_drms(db, src_drm, raise_if_missing_root=False)

    candidates: list[tuple[str, Any, Section]] = []
    for src_path, src_sections in anim_sources:
        base = os.path.splitext(os.path.basename(src_path.replace("\\", "/")))[0]
        for sec in src_sections:
            if sec.typeid == 2:
                candidates.append((base, src_sections, sec))
    return candidates


def list_animation_clips(
    db: DRMDatabase, drm_path: str, armature_obj: bpy.types.Object | None = None
) -> list[tuple[str, int, int]]:
    """Return [(drm_base, section_id, key_count)] for the clips import would consider, by ID.

    A section ID found in several animation DRMs is listed once, from the first.
    """
    seen: set[int] = set()
    out: list[tuple[str, int, int]] = []
    for base, _sections, sec in _collect_db_candidates(db, drm_path, armature_obj):
        if sec.s_id in seen:
            continue
        seen.add(sec.s_id)
        out.append((base, sec.s_id, _section_key_count(sec)))
    out.sort(key=lambda c: c[1])
    return out


def import_animations_from_file(
    filepath: str,
    armature_obj: bpy.types.Object,
    *,
    max_anims: int = 20,
    fps: float = 30.0,
) -> list[bpy.types.Action]:
    """Import AnimFragment sections from a standalone .drm file on disk."""
    with open(filepath, "rb") as f:
        data = f.read()
    sections, _root, _extra = read_drm(data)
    if not sections:
        raise ValueError(f"Invalid DRM file: {filepath}")

    base = os.path.splitext(os.path.basename(filepath))[0]
    candidates = [(base, sections, sec) for sec in sections if sec.typeid == 2]
    return _import_candidates(armature_obj, candidates, max_anims=max_anims, fps=fps)
