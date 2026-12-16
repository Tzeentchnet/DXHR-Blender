"""DXHR skeleton / segment hierarchy parser and Blender Armature builder."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import bpy
from mathutils import Vector

from ..core.drm import Reference
from ..core.names import bone_name

_VEC3 = struct.Struct("<fff").unpack_from
_U32 = struct.Struct("<I").unpack_from
_BONEMAP_ENTRY = struct.Struct("<HH").unpack_from


@dataclass
class SegmentDef:
    index: int
    parent: int | None
    pivot: tuple[float, float, float]
    bone_id: int


def read_segments_from_dtp_model(
    model_ref: Reference,
) -> tuple[list[SegmentDef], dict[int, int]]:
    """Parse Segment[] and dtp::BoneMap from a dtp::Model reference."""
    seg_list_ref = model_ref.deref(0x68)
    if isinstance(seg_list_ref, Reference):
        num_segments = seg_list_ref.u32(0x00)
        seg_arr = seg_list_ref.deref(0x04)
    else:
        num_segments = model_ref.u32(0x04)
        seg_arr = model_ref.deref(0x0C)

    if not isinstance(seg_arr, Reference) or num_segments == 0:
        return [], {}

    # Parse dtp::BoneMap (count at +0x00, entries at +0x08 or deref(+0x08))
    id_to_index: dict[int, int] = {}
    index_to_id: dict[int, int] = {}
    bm_ref = model_ref.deref(0x6C)
    if isinstance(bm_ref, Reference):
        bm_count = bm_ref.u32(0x00)
        entries_ref = bm_ref.deref(0x08)
        if not isinstance(entries_ref, Reference):
            entries_ref = bm_ref.add(0x08)
        for i in range(bm_count):
            off = entries_ref.offset + i * 4
            if off + 4 > len(entries_ref.section.payload):
                break
            bone_id, bone_idx = _BONEMAP_ENTRY(entries_ref.section.payload, off)
            id_to_index[bone_id] = bone_idx
            index_to_id.setdefault(bone_idx, bone_id)

    segments: list[SegmentDef] = []
    for i in range(num_segments):
        seg = seg_arr.add(i * 64)
        pivot = seg.access(_VEC3, 0x20)
        raw_parent = seg.u32(0x38)
        parent = None if raw_parent == 0xFFFFFFFF or raw_parent >= num_segments else raw_parent
        bone_id = index_to_id.get(i, i if num_segments == 1 else -1)
        segments.append(SegmentDef(index=i, parent=parent, pivot=pivot, bone_id=bone_id))

    if num_segments == 1 and 0 not in index_to_id:
        id_to_index[0] = 0

    return segments, id_to_index


def read_segments_from_mesh_header(mesh_header_ref: Reference) -> list[SegmentDef]:
    """Fallback: read Segment[] from MeshHeader::skeleton (+0x0C) when no dtp::Model exists."""
    skel_ref = mesh_header_ref.deref(0x0C)
    if not isinstance(skel_ref, Reference):
        return []
    bone_count = skel_ref.u32(0x08)
    bones_ref = skel_ref.deref(0x0C)
    if not isinstance(bones_ref, Reference) or bone_count == 0 or bone_count > 1024:
        return []

    segments: list[SegmentDef] = []
    for i in range(bone_count):
        seg = bones_ref.add(i * 64)
        if seg.offset + 64 > len(seg.section.payload):
            break
        pivot = seg.access(_VEC3, 0x20)
        raw_parent = seg.u32(0x38)
        parent = None if raw_parent == 0xFFFFFFFF or raw_parent >= bone_count else raw_parent
        segments.append(SegmentDef(index=i, parent=parent, pivot=pivot, bone_id=-1))
    return segments


def segment_bone_names(segments: list[SegmentDef]) -> list[str]:
    """Bone names by segment index: the game joint name where the bone ID is
    listed and unique in this skeleton, else ``bone<index>``."""
    names: list[str] = []
    used: set[str] = set()
    for seg in segments:
        name = bone_name(seg.bone_id) if seg.bone_id > 0 else None
        if not name or name in used:
            name = f"bone{seg.index}"
        used.add(name)
        names.append(name)
    return names


def bone_names_by_index(armature_obj: bpy.types.Object) -> dict[int, str]:
    """Map segment index -> bone name for an armature made by build_armature."""
    out: dict[int, str] = {}
    for bone in armature_obj.data.bones:
        idx = bone.get("dxhr_bone_index")
        if idx is not None:
            out[int(idx)] = bone.name
    return out


def build_armature(
    context: bpy.types.Context,
    name: str,
    segments: list[SegmentDef],
    collection: bpy.types.Collection | None = None,
    scale: float = 1.0,
) -> bpy.types.Object | None:
    """Build a Blender Armature from DXHR Segment definitions."""
    if not segments:
        return None

    arm_data = bpy.data.armatures.new(name)
    arm_data.display_type = "STICK"
    arm_obj = bpy.data.objects.new(name, arm_data)
    target_coll = collection or context.scene.collection
    target_coll.objects.link(arm_obj)

    # Compute world rest positions (head = parent_world + pivot * scale)
    abs_pos: list[Vector] = []
    children_pos: dict[int | None, list[Vector]] = {}
    for seg in segments:
        px, py, pz = seg.pivot
        local_v = Vector((px * scale, py * scale, pz * scale))
        if seg.parent is not None and seg.parent < len(abs_pos):
            world_v = abs_pos[seg.parent] + local_v
        else:
            world_v = local_v
        abs_pos.append(world_v)
        children_pos.setdefault(seg.parent, []).append(world_v)

    prev_active = context.view_layer.objects.active
    prev_mode = prev_active.mode if prev_active else "OBJECT"
    if prev_active and prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="DESELECT")
    context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = arm_data.edit_bones
    bone_names = segment_bone_names(segments)
    ebones: list[bpy.types.EditBone] = []
    default_len = max(0.05 * scale * 100.0, 0.02) if scale < 0.1 else 0.25

    for seg in segments:
        b = edit_bones.new(bone_names[seg.index])
        ebones.append(b)
        if seg.parent is not None and seg.parent < len(ebones):
            b.parent = ebones[seg.parent]

        head = abs_pos[seg.index]
        b.head = head

        tail = None
        for cpos in children_pos.get(seg.index, []):
            if (cpos - head).length > 1e-5:
                tail = cpos
                break
        if tail is None:
            tail = head + Vector((0.0, default_len, 0.0))
        b.tail = tail

    bpy.ops.object.mode_set(mode="OBJECT")

    # Store metadata custom properties on Pose/Data bones for animation binding
    for seg in segments:
        bone = arm_data.bones[bone_names[seg.index]]
        bone["dxhr_bone_index"] = seg.index
        bone["dxhr_bone_id"] = seg.bone_id
        bone["dxhr_pivot"] = (
            seg.pivot[0] * scale,
            seg.pivot[1] * scale,
            seg.pivot[2] * scale,
        )

    arm_data["dxhr_scale"] = scale
    arm_data["dxhr_num_segments"] = len(segments)
    arm_obj.select_set(False)
    if prev_active and prev_active.name in context.view_layer.objects:
        context.view_layer.objects.active = prev_active

    return arm_obj
