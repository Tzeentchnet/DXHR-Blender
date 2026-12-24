"""NumPy-accelerated RenderModel, RenderTerrain, and CollisionMesh importers."""

from __future__ import annotations

import functools
import struct
from typing import Callable, Sequence, TypeVar

import bpy
import numpy as np
from mathutils import Matrix

from ..core.drm import MissingReference, Reference, Section
from .materials import MaterialRegistry
from .skeleton import bone_names_by_index

# Bit-reversed CRC32 attribute IDs from cdcRender/VertexDeclaration.cpp
VERTEX_ATTRIBUTES = {
    0xD2F7D823: "Position",
    0x36F5E414: "Normal",
    0x097879BD: "TesselationNormal",
    0xF1ED11C3: "Tangent",
    0x64A86F01: "Binormal",
    0x09B1D4EA: "PackedNTB",
    0x48E691C0: "SkinWeights",
    0x5156D8D3: "SkinIndices",
    0x7E7DD623: "Color1",
    0x733EF0FA: "Color2",
    0x8317902A: "TexCoord1",
    0x8E54B6F3: "TexCoord2",
    0x8A95AB44: "TexCoord3",
    0x94D2FB41: "TexCoord4",
}

_U32 = struct.Struct("<I").unpack_from
_U16 = struct.Struct("<H").unpack_from
_VEC4 = struct.Struct("<ffff").unpack_from
_ATTR_STRUCT = struct.Struct("<IHBB")


def _read_attr_numpy(
    raw_verts: np.ndarray, offset: int, fmt: int
) -> np.ndarray:
    """Decode a vertex attribute array using strided NumPy buffer views."""
    n = raw_verts.shape[0]
    if fmt == 0:  # float1
        return np.ascontiguousarray(raw_verts[:, offset : offset + 4]).view("<f4").reshape(n, 1)
    if fmt == 1:  # float2
        return np.ascontiguousarray(raw_verts[:, offset : offset + 8]).view("<f4").reshape(n, 2)
    if fmt == 2:  # float3
        return np.ascontiguousarray(raw_verts[:, offset : offset + 12]).view("<f4").reshape(n, 3)
    if fmt == 3:  # float4
        return np.ascontiguousarray(raw_verts[:, offset : offset + 16]).view("<f4").reshape(n, 4)
    if fmt in (4, 5, 6, 11):  # ubyte4 unorm
        return raw_verts[:, offset : offset + 4].astype(np.float32) / 255.0
    if fmt in (7, 8):  # ubyte4 uint (skinning indices)
        return raw_verts[:, offset : offset + 4].astype(np.int32)
    if fmt == 9:  # short4 typeless / sint
        return np.ascontiguousarray(raw_verts[:, offset : offset + 8]).view("<i2").reshape(n, 4).astype(np.float32)
    if fmt == 10:  # short4 sint
        return np.ascontiguousarray(raw_verts[:, offset : offset + 8]).view("<i2").reshape(n, 4).astype(np.float32)
    if fmt in (12, 19):  # short2 snorm
        s = np.ascontiguousarray(raw_verts[:, offset : offset + 4]).view("<i2").reshape(n, 2).astype(np.float32)
        return (s + 0.5) / 32767.5
    if fmt in (13, 20):  # short4 snorm
        s = np.ascontiguousarray(raw_verts[:, offset : offset + 8]).view("<i2").reshape(n, 4).astype(np.float32)
        return (s + 0.5) / 32767.5
    if fmt == 14:  # ushort2 unorm
        u = np.ascontiguousarray(raw_verts[:, offset : offset + 4]).view("<u2").reshape(n, 2).astype(np.float32)
        return u / 65535.0
    if fmt == 15:  # ushort4 unorm
        u = np.ascontiguousarray(raw_verts[:, offset : offset + 8]).view("<u2").reshape(n, 4).astype(np.float32)
        return u / 65535.0
    if fmt in (16, 17):  # R10G10B10A2
        u = np.ascontiguousarray(raw_verts[:, offset : offset + 4]).view("<u4").reshape(n)
        r = (u & 0x3FF).astype(np.float32)
        g = ((u >> 10) & 0x3FF).astype(np.float32)
        b = ((u >> 20) & 0x3FF).astype(np.float32)
        a = ((u >> 30) & 0x3).astype(np.float32)
        out = np.column_stack([r, g, b, a])
        if fmt == 17:
            out[:, :3] /= 1023.0
            out[:, 3] /= 3.0
        return out
    raise ValueError(f"Unsupported vertex attribute format: {fmt}")


_F = TypeVar("_F", bound=Callable)

# `Mesh.materials.append` (and slot assignment) makes Blender check the material slots of
# every object in the file, so on a full map (58k objects, ~690k slots) appending costs more
# than everything else in the import. Meshes repeat the same slot lists (terrain chunks share
# 19-60 slot lists), so each distinct list is appended once to an empty template mesh and
# new meshes are copies of it; copying an ID doesn't scan objects. Templates live for one
# top-level import call (see `uses_slot_templates`) and are removed when it returns.
_slot_templates: dict[tuple[int, ...], bpy.types.Mesh] = {}
_slot_template_depth = 0


def uses_slot_templates(fn: _F) -> _F:
    """Let meshes built during `fn` be copied from slot templates, removed when the outermost call returns."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _slot_template_depth
        _slot_template_depth += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _slot_template_depth -= 1
            if _slot_template_depth == 0:
                templates = []
                for tmpl in _slot_templates.values():
                    try:
                        tmpl.name  # noqa: B018 - raises ReferenceError if already removed
                        templates.append(tmpl)
                    except ReferenceError:
                        pass
                _slot_templates.clear()
                # One pass over the file; `meshes.remove` per template rescans it every call.
                if templates:
                    bpy.data.batch_remove(templates)

    return wrapper  # type: ignore[return-value]


def _new_mesh_with_materials(
    name: str, materials: Sequence[bpy.types.Material | None] | None
) -> bpy.types.Mesh:
    if not materials:
        return bpy.data.meshes.new(name)
    if _slot_template_depth == 0:
        mesh = bpy.data.meshes.new(name)
        for mat in materials:
            mesh.materials.append(mat)
        return mesh
    key = tuple(m.as_pointer() if m is not None else 0 for m in materials)
    tmpl = _slot_templates.get(key)
    if tmpl is None:
        tmpl = bpy.data.meshes.new("dxhr_slot_template")
        for mat in materials:
            tmpl.materials.append(mat)
        _slot_templates[key] = tmpl
    mesh = tmpl.copy()
    mesh.name = name
    return mesh


def _build_blender_mesh(
    name: str,
    positions: np.ndarray,
    tris: np.ndarray,
    normals: np.ndarray | None = None,
    uv_layers: list[tuple[str, np.ndarray]] | None = None,
    color_layers: list[tuple[str, np.ndarray]] | None = None,
    poly_mats: np.ndarray | None = None,
    materials: Sequence[bpy.types.Material | None] | None = None,
    scale: float = 1.0,
) -> bpy.types.Mesh:
    """Create a Blender 5.2 Mesh populated purely via NumPy and foreach_set."""
    if positions.size == 0 or tris.size == 0:
        return bpy.data.meshes.new(name)

    # Filter degenerate triangles
    valid = (
        (tris[:, 0] != tris[:, 1])
        & (tris[:, 1] != tris[:, 2])
        & (tris[:, 2] != tris[:, 0])
        & (tris[:, 0] < len(positions))
        & (tris[:, 1] < len(positions))
        & (tris[:, 2] < len(positions))
    )
    tris = tris[valid]
    if poly_mats is not None:
        poly_mats = poly_mats[valid]

    if tris.size == 0:
        return bpy.data.meshes.new(name)

    # Filter duplicate faces (same sorted vertex triple) while preserving face order
    a, b, c = np.sort(tris, axis=1).astype(np.int64).T
    base = int(c.max()) + 1
    if base < 1 << 21:  # three indices fit in one int64
        _, unique_idx = np.unique((a * base + b) * base + c, return_index=True)
    else:
        _, unique_idx = np.unique(np.stack((a, b, c), axis=1), axis=0, return_index=True)
    if len(unique_idx) < len(tris):
        unique_idx.sort()
        tris = tris[unique_idx]
        if poly_mats is not None:
            poly_mats = poly_mats[unique_idx]

    n_verts = len(positions)
    n_tris = len(tris)
    n_loops = n_tris * 3

    mesh = _new_mesh_with_materials(name, materials)
    coords = positions[:, :3].astype(np.float32, copy=True)
    if scale != 1.0:
        coords *= scale

    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", np.ascontiguousarray(coords).ravel())

    loop_v = np.ascontiguousarray(tris.astype(np.int32)).ravel()
    mesh.loops.add(n_loops)
    mesh.loops.foreach_set("vertex_index", loop_v)

    loop_starts = np.arange(0, n_loops, 3, dtype=np.int32)
    loop_totals = np.full(n_tris, 3, dtype=np.int32)
    mesh.polygons.add(n_tris)
    mesh.polygons.foreach_set("loop_start", loop_starts)
    mesh.polygons.foreach_set("loop_total", loop_totals)
    mesh.polygons.foreach_set("use_smooth", np.ones(n_tris, dtype=bool))

    if poly_mats is not None and len(poly_mats) == n_tris:
        max_mat = max(0, len(mesh.materials) - 1)
        clamped = np.clip(poly_mats.astype(np.int32), 0, max_mat)
        mesh.polygons.foreach_set("material_index", np.ascontiguousarray(clamped))

    mesh.update(calc_edges=True)

    # Set UV layers (V flipped for DirectX -> Blender)
    if uv_layers:
        built_uv_arrays: dict[str, np.ndarray] = {}
        for item in uv_layers:
            if len(item) >= 3:
                layer_name, uv_verts, uv_scale = item[0], item[1], item[2]
            else:
                layer_name, uv_verts = item[0], item[1]
                uv_scale = 16.0
            uv_scaled = np.empty((len(uv_verts), 2), dtype=np.float32)
            uv_scaled[:, 0] = uv_verts[:, 0] * uv_scale
            uv_scaled[:, 1] = 1.0 - (uv_verts[:, 1] * uv_scale)
            loop_uvs = np.ascontiguousarray(uv_scaled[loop_v]).ravel()
            uv_layer = mesh.uv_layers.new(name=layer_name)
            uv_layer.data.foreach_set("uv", loop_uvs)
            built_uv_arrays[layer_name] = loop_uvs

        # The vertex shader reads TEXCOORD1 but this mesh has no such stream: the game
        # feeds a constant there, not UV1. Copying UV1 tiles UV2-mapped overlays across
        # the mesh (e.g. the 32x32 hatch placeholder in chr_skin's decal slot on hands).
        # Use a constant D3D (0, 0), i.e. Blender (0, 1) after the V flip.
        if "TexCoord2" not in built_uv_arrays and "TexCoord1" in built_uv_arrays and materials:
            if any(m is not None and m.get("dxhr_uses_uv2") for m in materials):
                uv2_layer = mesh.uv_layers.new(name="TexCoord2")
                const_uv = np.zeros((n_loops, 2), dtype=np.float32)
                const_uv[:, 1] = 1.0
                uv2_layer.data.foreach_set("uv", const_uv.ravel())

    # Set Vertex Color attributes (BGRA -> RGBA linear on CORNER domain)
    if color_layers:
        for cname, col_verts in color_layers:
            col_rgba = np.ones((len(col_verts), 4), dtype=np.float32)
            c_dim = min(4, col_verts.shape[1])
            if c_dim >= 3:
                col_rgba[:, 0] = col_verts[:, 2]
                col_rgba[:, 1] = col_verts[:, 1]
                col_rgba[:, 2] = col_verts[:, 0]
                if c_dim == 4:
                    col_rgba[:, 3] = col_verts[:, 3]
            else:
                col_rgba[:, :c_dim] = col_verts[:, :c_dim]
            loop_cols = np.ascontiguousarray(col_rgba[loop_v]).ravel()
            cattr = mesh.color_attributes.new(
                name=cname, type="BYTE_COLOR", domain="CORNER"
            )
            cattr.data.foreach_set("color", loop_cols)

    # Apply custom split normals from vertex normals
    if normals is not None and len(normals) == n_verts:
        nrm = normals[:, :3].astype(np.float32, copy=True)
        lengths = np.linalg.norm(nrm, axis=1, keepdims=True)
        lengths[lengths < 1e-8] = 1.0
        nrm /= lengths
        mesh.normals_split_custom_set_from_vertices(np.ascontiguousarray(nrm))

    return mesh


def _uv_scale_for_format(fmt: int) -> float:
    return 15.999512 if fmt in (19, 20) else 1.0


def _resolve_section_material_ids(sec: Section, offset: int) -> list[int]:
    """Read raw section IDs from a RenderMesh/RenderTerrain material or texture DataList."""
    fixup = sec.fixupinfo.get(offset)
    if not fixup:
        return []
    madd = fixup[2]
    data = sec.payload
    if madd + 4 > len(data):
        return []
    count = _U32(data, madd)[0]
    ids: list[int] = []
    for i in range(count):
        if madd + 4 + 4 * (i + 1) > len(data):
            break
        ids.append(_U32(data, madd + 4 + 4 * i)[0])
    return ids


def _find_material_section(sections, sid: int) -> tuple[object, Section] | None:
    """Resolve a MaterialBlob (typeid 10) section from DBSections or a standalone Section list."""
    if hasattr(sections, "get"):
        return sections.get((10, sid))
    if isinstance(sections, list):
        fallback: Section | None = None
        for sec in sections:
            if sec.typeid == 10 and sec.s_id == sid:
                if (sec.language >> 30) != 1:
                    return sections, sec
                if fallback is None:
                    fallback = sec
        if fallback is not None:
            return sections, fallback
    return None


def _resolve_section_materials(
    sections,
    sec: Section,
    offset: int,
    mat_registry: MaterialRegistry | None,
    basename: str,
    material_overrides: dict[int, Reference] | None = None,
) -> list[bpy.types.Material | None]:
    """Resolve material section IDs referenced by a RenderMesh or RenderTerrain section.

    When `material_overrides` is provided, it maps `MaterialBlob.m_id` override slot IDs
    (> 0, at MaterialBlob +0x04) to replacement `MaterialBlob` References.
    """
    if mat_registry is None:
        return []
    fixup = sec.fixupinfo.get(offset)
    if not fixup:
        return []
    madd = fixup[2]
    data = sec.payload
    if madd + 4 > len(data):
        return []
    count = _U32(data, madd)[0]
    mats: list[bpy.types.Material | None] = []
    for i in range(count):
        if madd + 4 + 4 * (i + 1) > len(data):
            break
        sid = _U32(data, madd + 4 + 4 * i)[0]
        mat = None
        res = _find_material_section(sections, sid)
        if material_overrides and res is not None:
            _m_secs, m_sec = res
            if len(m_sec.payload) >= 8:
                mat_slot_id = _U32(m_sec.payload, 0x04)[0]
                if mat_slot_id > 0 and mat_slot_id in material_overrides:
                    mat = mat_registry.get_or_create(material_overrides[mat_slot_id], basename)
        if mat is None:
            mat = mat_registry.lookup(sid)
        if mat is None and res is not None:
            m_secs, m_sec = res
            mat = mat_registry.get_or_create(Reference(m_secs, m_sec, 0), basename)
        if mat is None:
            mat = bpy.data.materials.new(f"{basename}_missing_{sid:04x}")
            mat_registry.materials[sid] = mat
        mats.append(mat)
    return mats


def _decode_skin(
    raw_verts: np.ndarray, layout: dict[str, tuple[int, int]], n_bones: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-vertex (local bone index, weight) influence arrays, shape (n_verts, k).

    Invalid influences carry weight 0. Meshes without SkinIndices bind fully to local bone 0.
    """
    n = raw_verts.shape[0]
    if "SkinWeights" in layout and "SkinIndices" in layout:
        weights = _read_attr_numpy(raw_verts, *layout["SkinWeights"])
        sk_idx = _read_attr_numpy(raw_verts, *layout["SkinIndices"])
        # Determine whether 4th weight channel carries valid skinning weight
        n_comp = (
            4
            if (
                weights.shape[1] >= 4
                and np.any(weights[:, 3] > 0.001)
                and np.max(sk_idx[:, 3]) < n_bones
            )
            else 3
        )
        idx = sk_idx[:, :n_comp].astype(np.int32)
        w = weights[:, :n_comp].astype(np.float32)
        invalid = (w <= 1e-4) | (idx < 0) | (idx >= n_bones)
    elif "SkinIndices" in layout:
        # Rigid per-vertex skinning: SkinIndices without SkinWeights
        idx = _read_attr_numpy(raw_verts, *layout["SkinIndices"])[:, :1].astype(np.int32)
        w = np.ones((n, 1), dtype=np.float32)
        invalid = (idx < 0) | (idx >= n_bones)
    else:
        return np.zeros((n, 1), dtype=np.int32), np.ones((n, 1), dtype=np.float32)
    idx = np.where(invalid, 0, idx)
    w = np.where(invalid, 0.0, w).astype(np.float32)
    return idx, w


def _assign_skin(
    mobj: bpy.types.Object,
    armature_object: bpy.types.Object,
    bone_indices: Sequence[int],
    infl_idx: np.ndarray,
    infl_w: np.ndarray,
    names: dict[int, str],
) -> None:
    """Create bone vertex groups from influence arrays and add an Armature modifier.

    `names` maps segment index to bone name (see skeleton.bone_names_by_index).
    """
    vgroups = [mobj.vertex_groups.new(name=names.get(bi, f"bone{bi}")) for bi in bone_indices]
    for c in range(infl_idx.shape[1]):
        w_col = infl_w[:, c]
        idx_col = infl_idx[:, c]
        nz_verts = np.nonzero(w_col > 0.0)[0]
        if nz_verts.size == 0:
            continue
        local_bis = idx_col[nz_verts]
        for local_bi in np.unique(local_bis):
            vg = vgroups[int(local_bi)]
            sel = nz_verts[local_bis == local_bi]
            sel_w = w_col[sel]
            if np.all(sel_w == 1.0):
                vg.add(sel.tolist(), 1.0, "ADD")
                continue
            for vi, wv in zip(sel.tolist(), sel_w.tolist()):
                vg.add((vi,), wv, "ADD")
    mobj.parent = armature_object
    mod = mobj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = armature_object


def _parent_to_bone(
    mobj: bpy.types.Object, armature_object: bpy.types.Object, bone: bpy.types.Bone
) -> None:
    """Bone-parent a rigid part whose mesh origin sits at the bone head (armature space).

    The parent inverse cancels the bone's rest matrix, so at rest the part stays in place with
    its location at the bone head and zero rotation; posing the bone moves it rigidly.
    """
    mobj.parent = armature_object
    mobj.parent_type = "BONE"
    mobj.parent_bone = bone.name
    mobj.matrix_parent_inverse = (
        bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    ).inverted()
    mobj.location = bone.head_local


def _use_part_as_bone_shape(
    armature_object: bpy.types.Object, bone: bpy.types.Bone, mobj: bpy.types.Object
) -> None:
    """Display a rigid part as its bone's custom shape so clicking it in Pose Mode selects the bone.

    The part mesh is in armature axes relative to the bone head; the shape rotation cancels the
    bone's rest orientation so the shape overlays the part exactly. The largest part wins when
    several parts share a bone. Drawn as wireframe to avoid z-fighting with the part itself.
    """
    pbone = armature_object.pose.bones.get(bone.name)
    if pbone is None:
        return
    cur = pbone.custom_shape
    if cur is not None and cur.type == "MESH" and len(cur.data.vertices) >= len(mobj.data.vertices):
        return
    pbone.custom_shape = mobj
    pbone.use_custom_shape_bone_size = False
    pbone.custom_shape_scale_xyz = (1.0, 1.0, 1.0)
    pbone.custom_shape_translation = (0.0, 0.0, 0.0)
    pbone.custom_shape_rotation_euler = bone.matrix_local.to_3x3().inverted().to_euler()
    bone.show_wire = True


def _split_tris_by_bone(
    tris: np.ndarray, infl_idx: np.ndarray, infl_w: np.ndarray
) -> np.ndarray:
    """Return each triangle's local bone: the dominant bone shared by most of its corners."""
    dom = infl_idx[np.arange(len(infl_idx)), np.argmax(infl_w, axis=1)]
    d0, d1, d2 = dom[tris[:, 0]], dom[tris[:, 1]], dom[tris[:, 2]]
    return np.where(d1 == d2, d1, d0)


def read_rendermodel(
    context: bpy.types.Context,
    basename: str,
    data: bytes,
    *,
    instantiate: bool = True,
    armature_object: bpy.types.Object | None = None,
    materials: Sequence[bpy.types.Material | None] | None = None,
    collection: bpy.types.Collection | None = None,
    scale: float = 1.0,
    import_lods: bool = False,
    slot_materials: dict[int, bpy.types.Material] | None = None,
    replaceable_mat_indices: set[int] | None = None,
    split_by_bone: bool = False,
) -> list[tuple[bpy.types.Mesh, bpy.types.Object | None]]:
    """Parse a CDC 'Mesh' (ModelData) blob and build Blender meshes (NumPy accelerated).

    `slot_materials` maps a PrimGroup material slot (+0x20) to the material the owning Object
    assigns to it. A PrimGroup takes its slot material only when its own material index (+0x28)
    is in `replaceable_mat_indices` (placeholder materials the game always swaps out).

    `split_by_bone` splits each batch into one object per dominant bone. A part bound fully to
    one bone is bone-parented with its origin at the bone head (no modifier), so it can be
    selected and posed on its own; blended parts keep vertex groups and an Armature modifier.
    """
    if len(data) < 0x80 or data[:4] != b"Mesh":
        return []
    base_materials: list[bpy.types.Material | None] = list(materials or [])
    use_slots = bool(slot_materials) and bool(replaceable_mat_indices)
    bone_names = bone_names_by_index(armature_object) if armature_object is not None else {}

    n_indices = _U32(data, 0x0C)[0]
    o_prim_groups = _U32(data, 0x54)[0]
    o_batches = _U32(data, 0x58)[0]
    o_indices = _U32(data, 0x60)[0]
    n_batches = _U16(data, 0x66)[0]

    # Some level IMF blobs are truncated headers whose tables point past the payload.
    if o_indices + n_indices * 2 > len(data) or o_batches + n_batches * 0x60 > len(data):
        return []

    indices_np = np.frombuffer(data, dtype="<u2", count=n_indices, offset=o_indices)

    results: list[tuple[bpy.types.Mesh, bpy.types.Object | None]] = []
    submesh_idx = 0
    target_coll = collection or context.scene.collection

    for batch_i in range(n_batches):
        o_batch = o_batches + batch_i * 0x60
        f_distances = _VEC4(data, o_batch)
        n_local_submeshes = _U32(data, o_batch + 0x30)[0]
        n_bones = _U16(data, o_batch + 0x34)[0]
        o_bone_idxs = _U32(data, o_batch + 0x38)[0]
        o_vertices = _U32(data, o_batch + 0x3C)[0]
        o_format = _U32(data, o_batch + 0x4C)[0]
        n_vertices = _U32(data, o_batch + 0x50)[0]
        i_index = _U32(data, o_batch + 0x54)[0]
        n_triangles = _U32(data, o_batch + 0x58)[0]

        if not import_lods and f_distances[0] > 0.0:
            submesh_idx += n_local_submeshes
            continue

        if n_vertices == 0 or n_triangles == 0:
            submesh_idx += n_local_submeshes
            continue

        n_attr = _U16(data, o_format + 0x08)[0]
        i_stride = data[o_format + 0x0A]

        layout: dict[str, tuple[int, int]] = {}
        for j in range(n_attr):
            i_hash, i_loc, i_fmt, _buf = _ATTR_STRUCT.unpack_from(
                data, o_format + 0x10 + 8 * j
            )
            attr_name = VERTEX_ATTRIBUTES.get(i_hash)
            if attr_name:
                layout[attr_name] = (i_loc, i_fmt)

        # Build per-triangle indices & material indices from PrimGroups (skip shadow-only flags & 1)
        batch_tris = indices_np[i_index : i_index + n_triangles * 3].reshape(-1, 3)
        tris_parts: list[np.ndarray] = []
        poly_mats_parts: list[np.ndarray] = []
        batch_mats = list(base_materials)
        slot_used = False
        tri_cursor = 0
        for _j in range(n_local_submeshes):
            o_pg = o_prim_groups + 0x40 * submesh_idx
            n_tris_sub = _U32(data, o_pg + 0x14)[0]
            pg_flags = _U32(data, o_pg + 0x1C)[0]
            i_material = _U32(data, o_pg + 0x28)[0]
            if use_slots and i_material in replaceable_mat_indices:
                slot_mat = slot_materials.get(_U32(data, o_pg + 0x20)[0])
                if slot_mat is not None:
                    if slot_mat not in batch_mats:
                        batch_mats.append(slot_mat)
                    i_material = batch_mats.index(slot_mat)
                    slot_used = True
            submesh_idx += 1
            if n_tris_sub > 0:
                end_tri = min(len(batch_tris), tri_cursor + n_tris_sub)
                if (pg_flags & 1) == 0 and end_tri > tri_cursor:
                    tris_parts.append(batch_tris[tri_cursor:end_tri])
                    poly_mats_parts.append(
                        np.full(end_tri - tri_cursor, i_material, dtype=np.int32)
                    )
                tri_cursor = end_tri

        if n_local_submeshes > 0:
            if not tris_parts:
                continue
            tris = np.concatenate(tris_parts, axis=0)
            poly_mats = np.concatenate(poly_mats_parts)
        else:
            tris = batch_tris
            poly_mats = np.zeros(len(tris), dtype=np.int32)

        if slot_used:
            # Drop placeholder materials that slot materials replaced everywhere in this batch
            used = np.unique(poly_mats)
            used = used[(used >= 0) & (used < len(batch_mats))]
            remap = np.zeros(len(batch_mats), dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            poly_mats = remap[np.clip(poly_mats, 0, len(batch_mats) - 1)]
            batch_mats = [batch_mats[int(i)] for i in used]

        raw_verts = np.frombuffer(
            data, dtype=np.uint8, count=n_vertices * i_stride, offset=o_vertices
        ).reshape(n_vertices, i_stride)

        positions = _read_attr_numpy(raw_verts, *layout["Position"])
        normals = None
        if "Normal" in layout:
            n_raw = _read_attr_numpy(raw_verts, *layout["Normal"])
            normals = n_raw[:, :3] * 2.0 - 1.0

        uv_layers: list[tuple[str, np.ndarray, float]] = []
        for uv_name in ("TexCoord1", "TexCoord2", "TexCoord3", "TexCoord4"):
            if uv_name in layout:
                uv_loc, uv_fmt = layout[uv_name]
                uv_vals = _read_attr_numpy(raw_verts, uv_loc, uv_fmt)
                uv_layers.append((uv_name, uv_vals[:, :2], _uv_scale_for_format(uv_fmt)))

        color_layers: list[tuple[str, np.ndarray]] = []
        for cname in ("Color1", "Color2"):
            if cname in layout:
                c_vals = _read_attr_numpy(raw_verts, *layout[cname])
                color_layers.append((cname, c_vals))

        has_skin = n_bones > 0 and ("SkinIndices" in layout or n_bones == 1)
        bone_indices: list[int] = []
        infl_idx = infl_w = None
        if has_skin:
            bone_indices = [_U32(data, o_bone_idxs + 4 * k)[0] for k in range(n_bones)]
            infl_idx, infl_w = _decode_skin(raw_verts, layout, n_bones)

        # (name, local bone or None, vertex subset or None, tris, poly_mats)
        pieces: list[tuple[str, int | None, np.ndarray | None, np.ndarray, np.ndarray]] = []
        mesh_name = f"{basename}_{batch_i}"
        if split_by_bone and infl_idx is not None:
            in_range = np.all(tris < n_vertices, axis=1)
            tris, poly_mats = tris[in_range], poly_mats[in_range]
            tri_bone = _split_tris_by_bone(tris, infl_idx, infl_w)
            for local_b in np.unique(tri_bone).tolist():
                sel = tri_bone == local_b
                sub_tris = tris[sel]
                used = np.unique(sub_tris)
                pieces.append((
                    f"{mesh_name}_"
                    + bone_names.get(bone_indices[local_b], f"bone{bone_indices[local_b]}"),
                    local_b,
                    used,
                    np.searchsorted(used, sub_tris).astype(np.int32),
                    poly_mats[sel],
                ))
        else:
            pieces.append((mesh_name, None, None, tris, poly_mats))

        for piece_name, local_b, used, p_tris, p_mats in pieces:
            def _sub(arr: np.ndarray) -> np.ndarray:
                return arr if used is None else arr[used]

            mesh = _build_blender_mesh(
                piece_name,
                _sub(positions),
                p_tris,
                normals=_sub(normals) if normals is not None else None,
                uv_layers=[(n, _sub(a), s) for n, a, s in uv_layers],
                color_layers=[(n, _sub(a)) for n, a in color_layers],
                poly_mats=p_mats,
                materials=batch_mats,
                scale=scale,
            )

            mobj = None
            if instantiate:
                mobj = bpy.data.objects.new(piece_name, mesh)
                target_coll.objects.link(mobj)

                if armature_object is not None and infl_idx is not None:
                    p_idx, p_w = _sub(infl_idx), _sub(infl_w)
                    bone = None
                    if local_b is not None and not np.any((p_idx != local_b) & (p_w > 0.0)):
                        bi = bone_indices[local_b]
                        bone = armature_object.data.bones.get(bone_names.get(bi, f"bone{bi}"))
                    if bone is not None:
                        mesh.transform(Matrix.Translation(-bone.head_local))
                        mesh.update()
                        _parent_to_bone(mobj, armature_object, bone)
                        _use_part_as_bone_shape(armature_object, bone, mobj)
                    else:
                        _assign_skin(mobj, armature_object, bone_indices, p_idx, p_w, bone_names)

            results.append((mesh, mobj))

    return results


def read_renderterrain(
    context: bpy.types.Context,
    basename: str,
    data: bytes,
    *,
    instantiate: bool = True,
    materials: Sequence[bpy.types.Material | None] | None = None,
    collection: bpy.types.Collection | None = None,
    scale: float = 1.0,
    terrain_tex_ids: Sequence[int] | None = None,
    mat_ids: Sequence[int] | None = None,
    sections=None,
    mat_registry: MaterialRegistry | None = None,
) -> list[tuple[bpy.types.Mesh, bpy.types.Object | None]]:
    """Parse RenderTerrainDataHeader and build Blender meshes (NumPy accelerated)."""
    if len(data) < 0x40:
        return []

    n_lists = _U32(data, 0x08)[0]
    o_targets = _U32(data, 0x0C)[0]
    o_format_stream = _U32(data, 0x14)[0]
    n_formats = _U16(data, 0x18)[0]
    o_buffers = _U32(data, 0x20)[0]
    n_buffers = _U16(data, 0x24)[0]
    o_lists = _U32(data, 0x28)[0]
    o_indices = _U32(data, 0x34)[0]
    n_indices = _U32(data, 0x38)[0]

    if n_indices == 0:
        return []

    indices_np = np.frombuffer(data, dtype="<u2", count=n_indices, offset=o_indices)

    formats: list[tuple[int, dict[str, tuple[int, int]]]] = []
    cursor = o_format_stream
    for _ in range(n_formats):
        n_attr = _U16(data, cursor + 0x08)[0]
        i_stride = _U16(data, cursor + 0x0A)[0]
        cursor += 0x10
        layout: dict[str, tuple[int, int]] = {}
        for j in range(n_attr):
            i_hash, i_loc, i_fmt, _buf = _ATTR_STRUCT.unpack_from(data, cursor + j * 8)
            aname = VERTEX_ATTRIBUTES.get(i_hash)
            if aname:
                layout[aname] = (i_loc, i_fmt)
        cursor += n_attr * 8
        formats.append((i_stride, layout))

    decoded_buffers: list[dict[str, np.ndarray]] = []
    for i in range(n_buffers):
        o_buf = o_buffers + i * 0x10
        o_verts = _U32(data, o_buf + 0x00)[0]
        n_verts = _U32(data, o_buf + 0x08)[0]
        i_fmt_idx = _U32(data, o_buf + 0x0C)[0]
        i_stride, layout = formats[i_fmt_idx]
        raw_verts = np.frombuffer(
            data, dtype=np.uint8, count=n_verts * i_stride, offset=o_verts
        ).reshape(n_verts, i_stride)

        buf_dict: dict[str, tuple[np.ndarray, float]] = {}
        if "Position" in layout:
            pos_arr = _read_attr_numpy(raw_verts, *layout["Position"])
        else:
            pos_arr = _read_attr_numpy(raw_verts, 0x00, 2)
        buf_dict["Position"] = (pos_arr, 1.0)
        if "Normal" in layout:
            n_arr = _read_attr_numpy(raw_verts, *layout["Normal"])[:, :3] * 2.0 - 1.0
            buf_dict["Normal"] = (n_arr, 1.0)
        for uv_name in ("TexCoord1", "TexCoord2"):
            if uv_name in layout:
                uv_loc, uv_fmt = layout[uv_name]
                buf_dict[uv_name] = (
                    _read_attr_numpy(raw_verts, uv_loc, uv_fmt)[:, :2],
                    _uv_scale_for_format(uv_fmt),
                )
        if "TexCoord1" not in buf_dict and i_stride >= 16:
            buf_dict["TexCoord1"] = (_read_attr_numpy(raw_verts, 0x0C, 19), _uv_scale_for_format(19))
        if "Color1" in layout:
            buf_dict["Color1"] = (_read_attr_numpy(raw_verts, *layout["Color1"]), 1.0)
        decoded_buffers.append(buf_dict)

    results: list[tuple[bpy.types.Mesh, bpy.types.Object | None]] = []
    target_coll = collection or context.scene.collection

    for i in range(n_lists):
        o_list = _U32(data, o_lists + i * 4)[0]
        if o_list == 0 or o_list >= len(data) - 2:
            continue
        n_ranges = _U16(data, o_list)[0]
        for j in range(n_ranges):
            o_range = o_list + 4 + 16 * j
            target = _U16(data, o_range + 0x00)[0]
            count = _U16(data, o_range + 0x02)[0]
            first_index = _U32(data, o_range + 0x04)[0]
            if count < 3:
                continue

            group_off = o_targets + target * 0x20
            if group_off + 0x20 > len(data):
                continue
            mat_idx = _U32(data, group_off + 0x00)[0]
            buf_idx = _U32(data, group_off + 0x04)[0]
            group_flags = _U16(data, group_off + 0x08)[0]
            if (group_flags & 2) != 0 or (group_flags & 0x8000) != 0:
                continue
            if buf_idx >= len(decoded_buffers):
                continue

            # Resolve per-group instance texture overrides (m_instanceTextureIndices[4])
            chunk_mats: Sequence[bpy.types.Material | None] | None = materials
            chunk_poly_idx = mat_idx
            if (
                terrain_tex_ids
                and mat_ids
                and mat_registry is not None
                and sections is not None
                and 0 <= mat_idx < len(mat_ids)
                and hasattr(sections, "get")
            ):
                inst_raw = struct.unpack_from("<4I", data, group_off + 0x10)
                inst_ids = tuple(
                    terrain_tex_ids[ti] if ti < len(terrain_tex_ids) else 0
                    for ti in inst_raw
                )
                if any(tid != 0 for tid in inst_ids):
                    res = sections.get((10, mat_ids[mat_idx]))
                    if res is not None:
                        m_secs, m_sec = res
                        ov_mat = mat_registry.get_or_create(
                            Reference(m_secs, m_sec, 0),
                            basename,
                            instance_tex_ids=inst_ids,
                        )
                        chunk_mats = [ov_mat]
                        chunk_poly_idx = 0

            buf = decoded_buffers[buf_idx]
            chunk_idx = indices_np[first_index : first_index + count]
            if chunk_idx.size < 3:
                continue

            min_i = int(chunk_idx.min())
            max_i = int(chunk_idx.max())
            local_tris = (chunk_idx - min_i).reshape(-1, 3)

            positions = buf["Position"][0][min_i : max_i + 1]
            normals = buf["Normal"][0][min_i : max_i + 1] if "Normal" in buf else None
            uv_layers = []
            for uv_name in ("TexCoord1", "TexCoord2"):
                if uv_name in buf:
                    uv_arr, uv_scl = buf[uv_name]
                    uv_layers.append((uv_name, uv_arr[min_i : max_i + 1], uv_scl))
            color_layers = []
            if "Color1" in buf:
                color_layers.append(("Color1", buf["Color1"][0][min_i : max_i + 1]))

            poly_mats = np.full(len(local_tris), chunk_poly_idx, dtype=np.int32)
            name = f"{basename}_{i}_{j}"
            mesh = _build_blender_mesh(
                name,
                positions,
                local_tris,
                normals=normals,
                uv_layers=uv_layers,
                color_layers=color_layers,
                poly_mats=poly_mats,
                materials=chunk_mats,
                scale=scale,
            )

            mobj = None
            if instantiate:
                mobj = bpy.data.objects.new(name, mesh)
                target_coll.objects.link(mobj)
            results.append((mesh, mobj))

    return results


def read_collisionmesh(
    context: bpy.types.Context,
    name: str,
    vertex_bytes: bytes,
    index_bytes: bytes,
    *,
    instantiate: bool = True,
    collection: bpy.types.Collection | None = None,
    scale: float = 1.0,
) -> tuple[bpy.types.Mesh, bpy.types.Object | None]:
    """Build a collision mesh from raw float3 vertices and 12-byte index records."""
    n_verts = len(vertex_bytes) // 12
    n_tris = len(index_bytes) // 12
    positions = np.frombuffer(vertex_bytes, dtype="<f4", count=n_verts * 3).reshape(n_verts, 3)
    # 12 bytes per tri: <HHHBBHH -> first 3 uint16 are vertex indices
    idx_u16 = np.frombuffer(index_bytes, dtype="<u2", count=n_tris * 6).reshape(n_tris, 6)
    tris = idx_u16[:, :3]

    mesh = _build_blender_mesh(name, positions, tris, scale=scale)
    mobj = None
    if instantiate:
        mobj = bpy.data.objects.new(name, mesh)
        target_coll = collection or context.scene.collection
        target_coll.objects.link(mobj)
    return mesh, mobj


def load_rendermesh_section(
    context: bpy.types.Context,
    sections,
    sec: Section,
    basename: str,
    mat_registry: MaterialRegistry | None = None,
    *,
    instantiate: bool = True,
    armature_object: bpy.types.Object | None = None,
    collection: bpy.types.Collection | None = None,
    scale: float = 1.0,
    import_lods: bool = False,
    material_overrides: dict[int, Reference] | None = None,
    slot_materials: dict[int, bpy.types.Material] | None = None,
    replaceable_mat_indices: set[int] | None = None,
    split_by_bone: bool = False,
) -> list[tuple[bpy.types.Mesh, bpy.types.Object | None]]:
    """Dispatch a typeid 12 section (subtype 26 RenderModel or subtype 24 RenderTerrain)."""
    if sec.typeid != 12:
        return []

    if sec.subtypeid == 26:
        mesh_off = sec.payload.find(b"Mesh")
        if mesh_off == -1:
            return []
        mats = _resolve_section_materials(
            sections, sec, 0x08, mat_registry, basename, material_overrides=material_overrides
        )
        return read_rendermodel(
            context,
            basename,
            sec.payload[mesh_off:],
            instantiate=instantiate,
            armature_object=armature_object,
            materials=mats,
            collection=collection,
            scale=scale,
            import_lods=import_lods,
            slot_materials=slot_materials,
            replaceable_mat_indices=replaceable_mat_indices,
            split_by_bone=split_by_bone,
        )

    if sec.subtypeid == 24:
        fix = sec.fixupinfo.get(4)
        if not fix:
            return []
        data_off = fix[2]
        mats = _resolve_section_materials(sections, sec, 0x0C, mat_registry, basename)
        mat_ids = _resolve_section_material_ids(sec, 0x0C)
        terrain_tex_ids = _resolve_section_material_ids(sec, 0x08)
        return read_renderterrain(
            context,
            basename,
            sec.payload[data_off:],
            instantiate=instantiate,
            materials=mats,
            collection=collection,
            scale=scale,
            terrain_tex_ids=terrain_tex_ids,
            mat_ids=mat_ids,
            sections=sections,
            mat_registry=mat_registry,
        )

    return []
