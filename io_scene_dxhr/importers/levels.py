"""DXHR Level / Unit DRM importer (Cells, Streamgroups, IMF, Objects, Collision)."""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass, field

import bpy
import mathutils

from ..core.drm import DRMDatabase, MissingReference, Reference
from .materials import MaterialRegistry, ShaderRegistry
from .meshes import load_rendermesh_section, read_collisionmesh
from .models import _register_drm_assets, import_model_from_db
from .textures import TextureRegistry

_F4X4 = struct.Struct("<16f").unpack_from
_INTRO_HDR = struct.Struct("<fffLfffLfffLH").unpack_from
_U32 = struct.Struct("<I").unpack_from
_U16 = struct.Struct("<H").unpack_from
_U32X2 = struct.Struct("<II").unpack_from


@dataclass
class LevelImportOptions:
    scale: float = 0.003
    load_cells: bool = True
    load_streamgroups: bool = True
    load_imf: bool = True
    load_objects: bool = True
    load_collision: bool = False
    import_lods: bool = False
    load_helpers: bool = False


def _is_helper_object(obj_name: str) -> bool:
    low = obj_name.lower()
    return (
        low.startswith("deferred_")
        or low.startswith("deferredvol")
        or low in ("triggervolume", "mapdisplayvolume")
    )


@dataclass
class LevelImportResult:
    unit_name: str
    cell_objects: int = 0
    streamgroup_objects: int = 0
    imf_objects: int = 0
    interactive_objects: int = 0
    collision_objects: int = 0


def _get_or_create_collection(
    name: str, parent: bpy.types.Collection
) -> bpy.types.Collection:
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        parent.children.link(coll)
    elif coll.name not in parent.children:
        try:
            parent.children.link(coll)
        except RuntimeError:
            pass
    return coll


def _cdc_matrix_to_blender(mat16: tuple[float, ...], scale: float) -> mathutils.Matrix:
    """Convert column-major CDC 4x4 matrix to Blender row-major Matrix with scaled translation."""
    return mathutils.Matrix(
        (
            (mat16[0], mat16[4], mat16[8], mat16[12] * scale),
            (mat16[1], mat16[5], mat16[9], mat16[13] * scale),
            (mat16[2], mat16[6], mat16[10], mat16[14] * scale),
            (mat16[3], mat16[7], mat16[11], mat16[15]),
        )
    )


def _build_intro_matrix(
    rot: tuple[float, float, float],
    pos: tuple[float, float, float],
    scl: tuple[float, float, float],
    scale: float,
) -> mathutils.Matrix:
    """Build Intro transform matching cdc::Matrix::Build_XYZOrder + scale + position."""
    # Start with diagonal scale matrix stored as columns m[col][row]
    m = [
        [scl[0], 0.0, 0.0, 0.0],
        [0.0, scl[1], 0.0, 0.0],
        [0.0, 0.0, scl[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    # Apply RotZ(rot[2]), RotY(rot[1]), RotX(rot[0]) exactly as in cdcMath/Math.cpp
    for axis, a0, a1 in ((2, 0, 1), (1, 2, 0), (0, 1, 2)):
        ang = rot[axis]
        s = math.sin(ang)
        c = math.cos(ang)
        for col in range(4):
            t0 = m[col][a0]
            t1 = m[col][a1]
            m[col][a0] = t0 * c - t1 * s
            m[col][a1] = t0 * s + t1 * c

    return mathutils.Matrix(
        (
            (m[0][0], m[1][0], m[2][0], pos[0] * scale),
            (m[0][1], m[1][1], m[2][1], pos[1] * scale),
            (m[0][2], m[1][2], m[2][2], pos[2] * scale),
            (0.0, 0.0, 0.0, 1.0),
        )
    )


def import_level_from_db(
    context: bpy.types.Context,
    db: DRMDatabase,
    unit_drm_path: str,
    options: LevelImportOptions | None = None,
) -> LevelImportResult:
    """Import a DXHR unit/level DRM (and optionally its streamgroups, IMFs, objects, collision)."""
    opts = options or LevelImportOptions()
    sections, unit_idx, extra = db.load(unit_drm_path, load_dependencies=True)
    if sections is None:
        raise FileNotFoundError(f"Could not load level DRM: {unit_drm_path}")

    unit_name = os.path.splitext(os.path.basename(unit_drm_path.replace("\\", "/")))[0]
    root_coll = _get_or_create_collection(f"DXHR_{unit_name}", context.scene.collection)

    tex_reg = TextureRegistry()
    shader_reg = ShaderRegistry()
    synced_sh_drms: set[str] = set()

    def _sync_shaderlibs() -> None:
        for drm_id, (d_secs, _, _) in list(db.drm_cache.items()):
            if drm_id in synced_sh_drms:
                continue
            synced_sh_drms.add(drm_id)
            for s in d_secs:
                if s.typeid == 9:
                    shader_reg.register_section(s, db.shaderlib_names.get(s.s_id, drm_id))

    _sync_shaderlibs()
    mat_reg = MaterialRegistry(tex_reg, shader_reg)
    _register_drm_assets(
        sections, unit_name, tex_reg, mat_reg, shader_reg, db.shaderlib_names
    )

    result = LevelImportResult(unit_name=unit_name)

    # Mesh cache keyed by DRM path or ("sec", s_id) -> list[bpy.types.Mesh]
    mesh_cache: dict[object, list[bpy.types.Mesh]] = {}

    def get_meshes_for_path(drm_path: str) -> list[bpy.types.Mesh]:
        key = drm_path.lower()
        if key in mesh_cache:
            return mesh_cache[key]
        try:
            res = import_model_from_db(
                context,
                db,
                drm_path,
                tex_registry=tex_reg,
                mat_registry=mat_reg,
                scale=opts.scale,
                import_lods=opts.import_lods,
                import_skeleton=False,
                instantiate=False,
                model_permutations="PRIMARY_ONLY",
            )
            mesh_cache[key] = res.meshes
            return res.meshes
        except Exception:
            mesh_cache[key] = []
            return []

    def get_meshes_for_ref(ref: Reference) -> list[bpy.types.Mesh]:
        key = ("ref", ref.section.s_id, ref.section.index)
        if key in mesh_cache:
            return mesh_cache[key]
        _sync_shaderlibs()
        _register_drm_assets(
            ref.sections, unit_name, tex_reg, mat_reg, shader_reg, db.shaderlib_names
        )
        built = load_rendermesh_section(
            context,
            ref.sections,
            ref.section,
            f"{unit_name}_s{ref.section.s_id:04x}",
            mat_reg,
            instantiate=False,
            scale=opts.scale,
            import_lods=opts.import_lods,
        )
        meshes = [m for m, _o in built]
        mesh_cache[key] = meshes
        return meshes

    def spawn_instances(
        meshes: list[bpy.types.Mesh],
        base_name: str,
        matrix: mathutils.Matrix,
        coll: bpy.types.Collection,
    ) -> int:
        count = 0
        for mi, mesh in enumerate(meshes):
            if mesh is None:
                continue
            obj_name = base_name if len(meshes) == 1 else f"{base_name}_{mi}"
            obj = bpy.data.objects.new(obj_name, mesh)
            obj.matrix_world = matrix
            coll.objects.link(obj)
            count += 1
        return count

    def load_streamgroup(sg_name: str, sg_path: str, sg_parent_coll: bpy.types.Collection) -> None:
        full_path = f"pc-w\\streamgroups\\{sg_path}.drm"
        sg_sections, _sg_root, _sg_extra = db.load(full_path, load_dependencies=True)
        if sg_sections is None:
            return
        _sync_shaderlibs()
        sg_coll = _get_or_create_collection(f"{unit_name}_SG_{sg_name}", sg_parent_coll)
        _register_drm_assets(
            sg_sections,
            f"{unit_name}_{sg_name}",
            tex_reg,
            mat_reg,
            shader_reg,
            db.shaderlib_names,
        )
        for i, sec in enumerate(sg_sections):
            if sec.typeid == 12:
                built = load_rendermesh_section(
                    context,
                    sg_sections,
                    sec,
                    f"{sg_name}_{i}",
                    mat_reg,
                    instantiate=True,
                    collection=sg_coll,
                    scale=opts.scale,
                    import_lods=opts.import_lods,
                )
                result.streamgroup_objects += len(built)

    # Handle direct streamgroup DRM selection
    if unit_idx is None or unit_idx == 0xFFFFFFFF or unit_idx >= len(sections):
        sg_coll = _get_or_create_collection(f"{unit_name}_Streamgroups", root_coll)
        for i, sec in enumerate(sections):
            if sec.typeid == 12:
                built = load_rendermesh_section(
                    context,
                    sections,
                    sec,
                    f"{unit_name}_{i}",
                    mat_reg,
                    instantiate=True,
                    collection=sg_coll,
                    scale=opts.scale,
                    import_lods=opts.import_lods,
                )
                result.streamgroup_objects += len(built)
        return result

    unit_ref = Reference(sections, sections[unit_idx], 0)

    # 1. Terrain & Collision (sub0)
    sub0 = unit_ref.deref(0x00)
    if isinstance(sub0, Reference) and opts.load_collision:
        cd0_count = sub0.u32(0x14)
        cd0 = sub0.deref(0x18)
        if isinstance(cd0, Reference) and cd0_count > 0:
            cd_coll = _get_or_create_collection(f"{unit_name}_Collision", root_coll)
            for i in range(cd0_count):
                cd0_entry = cd0.add(i * 0x80)
                mat16 = cd0_entry.access(_F4X4, 0)
                cd1 = cd0_entry.deref(0x74)
                if not isinstance(cd1, Reference):
                    continue
                vtx = cd1.deref(0x20)
                idx = cd1.deref(0x24)
                if not isinstance(vtx, Reference) or not isinstance(idx, Reference):
                    continue
                idx_bytes = idx.section.payload
                pad = (-len(idx_bytes)) % 12
                if pad:
                    idx_bytes = idx_bytes + b"\x00" * pad
                mesh, obj = read_collisionmesh(
                    context,
                    f"{unit_name}_cd{i}",
                    vtx.section.payload,
                    idx_bytes,
                    instantiate=True,
                    collection=cd_coll,
                    scale=opts.scale,
                )
                if obj is not None:
                    obj.matrix_world = _cdc_matrix_to_blender(mat16, opts.scale)
                    result.collision_objects += 1

    # 2. Cells & Streamgroups (sub50)
    sub50 = unit_ref.deref(0x50)
    if isinstance(sub50, Reference):
        sub50_0 = sub50.deref(0x00)
        sub50_c = sub50.deref(0x0C)
        sub50_14 = sub50.deref(0x14)
        sub50_18 = sub50.deref(0x18)

        if opts.load_streamgroups and isinstance(sub50_0, Reference) and isinstance(sub50_c, Reference):
            sg_count = sub50_0.u32(0x0C)
            sg_root_coll = _get_or_create_collection(f"{unit_name}_Streamgroups", root_coll)
            for i in range(sg_count):
                sg = sub50_c.add(i * 0x14)
                sg_name_ref = sg.deref(0x00)
                sg_path_ref = sg.deref(0x0C)
                if isinstance(sg_path_ref, Reference):
                    sg_name = sg_name_ref.cstr() if isinstance(sg_name_ref, Reference) else f"sg_{i}"
                    sg_path = sg_path_ref.cstr().lower()
                    if sg_path:
                        load_streamgroup(sg_name, sg_path, sg_root_coll)

        if opts.load_cells:
            cells_coll = _get_or_create_collection(f"{unit_name}_Cells", root_coll)
            if isinstance(sub50_18, Reference):
                void_mesh_ref = sub50_18.deref(0x04)
                if isinstance(void_mesh_ref, Reference):
                    meshes = get_meshes_for_ref(void_mesh_ref)
                    result.cell_objects += spawn_instances(
                        meshes, f"{unit_name}_void", mathutils.Matrix.Identity(4), cells_coll
                    )

            if isinstance(sub50_0, Reference) and isinstance(sub50_14, Reference):
                cell_count, _cell_count2 = sub50_0.access(_U32X2, 0)
                for i in range(cell_count):
                    cell = sub50_14.deref(4 * i)
                    if not isinstance(cell, Reference):
                        continue
                    cell_sub0 = cell.deref(0x00)
                    cell_name = f"cell_{i}"
                    if isinstance(cell_sub0, Reference):
                        cname_ref = cell_sub0.deref(0x00)
                        if isinstance(cname_ref, Reference):
                            raw_name = cname_ref.cstr()
                            if raw_name:
                                cell_name = raw_name

                    cell_sub4 = cell.deref(0x04)
                    if isinstance(cell_sub4, Reference):
                        cell_mesh_ref = cell_sub4.deref(0x00)
                        if isinstance(cell_mesh_ref, Reference):
                            meshes = get_meshes_for_ref(cell_mesh_ref)
                            result.cell_objects += spawn_instances(
                                meshes,
                                cell_name,
                                mathutils.Matrix.Identity(4),
                                cells_coll,
                            )

    # 3. ADMD: IMF static instances + Interactive Objects (sub30)
    sub30 = unit_ref.deref(0x30)
    if isinstance(sub30, Reference):
        if opts.load_imf:
            imf_count = sub30.u32(0xA4)
            imf_ref = sub30.deref(0xA8)
            if isinstance(imf_ref, Reference) and imf_count > 0:
                imf_coll = _get_or_create_collection(f"{unit_name}_IMF", root_coll)
                for i in range(imf_count):
                    base_off = i * 0x90
                    mat16 = imf_ref.access(_F4X4, base_off)
                    dtpid = imf_ref.u32(base_off + 0x48)
                    fname_ref = imf_ref.deref(base_off + 0x4C)
                    world_mat = _cdc_matrix_to_blender(mat16, opts.scale)

                    if dtpid and not isinstance(fname_ref, Reference):
                        dtp_mesh = db.lookup(7, dtpid)
                        if isinstance(dtp_mesh, Reference):
                            imf_res_ref = dtp_mesh.deref(0x04)
                            if isinstance(imf_res_ref, Reference):
                                meshes = get_meshes_for_ref(imf_res_ref)
                                result.imf_objects += spawn_instances(
                                    meshes,
                                    f"imf_dtp_{dtpid:04x}_{i}",
                                    world_mat,
                                    imf_coll,
                                )
                    elif isinstance(fname_ref, Reference):
                        fname = fname_ref.cstr()
                        if fname:
                            meshes = get_meshes_for_path(fname)
                            bname = os.path.splitext(os.path.basename(fname.replace("\\", "/")))[0]
                            result.imf_objects += spawn_instances(
                                meshes, f"{bname}_{i}", world_mat, imf_coll
                            )

        if opts.load_objects:
            obj_count = sub30.u32(0x14)
            obj_arr = sub30.deref(0x18)
            if isinstance(obj_arr, Reference) and obj_count > 0:
                objlist = db.get_object_list()
                obj_coll = _get_or_create_collection(f"{unit_name}_Objects", root_coll)
                for i in range(obj_count):
                    off = obj_arr.offset + i * 0x70
                    if off + 0x36 > len(obj_arr.section.payload):
                        break
                    posrot = _INTRO_HDR(obj_arr.section.payload, off)
                    rot = (posrot[0], posrot[1], posrot[2])
                    pos = (posrot[4], posrot[5], posrot[6])
                    scl = (posrot[8], posrot[9], posrot[10])
                    obj_idx = posrot[12]

                    obj_name = objlist.get(obj_idx)
                    if not obj_name:
                        continue
                    if not opts.load_helpers and _is_helper_object(obj_name):
                        continue
                    drm_path = f"pc-w\\{obj_name}.drm"
                    meshes = get_meshes_for_path(drm_path)
                    if not meshes:
                        continue
                    world_mat = _build_intro_matrix(rot, pos, scl, opts.scale)
                    result.interactive_objects += spawn_instances(
                        meshes, f"{obj_name}_{i}", world_mat, obj_coll
                    )

    context.view_layer.update()
    return result
