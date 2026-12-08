"""DXHR Level / Unit DRM importer (Cells, Streamgroups, IMF, Objects, Collision)."""

from __future__ import annotations

import math
import os
import re
import struct
import traceback
from dataclasses import dataclass, field
from typing import Callable

import bpy
import mathutils

from ..core.drm import DRMDatabase, MissingReference, Reference
from .materials import MaterialRegistry, ShaderRegistry
from .meshes import load_rendermesh_section, read_collisionmesh, uses_slot_templates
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
    load_trigger_planes: bool = False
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


@dataclass
class LevelImportCache:
    """Registries and mesh cache shared across unit imports, so a full map builds each asset once."""

    tex_reg: TextureRegistry = field(default_factory=TextureRegistry)
    shader_reg: ShaderRegistry = field(default_factory=ShaderRegistry)
    mat_reg: MaterialRegistry | None = None
    synced_sh_drms: set[str] = field(default_factory=set)
    # Keyed by lowercase DRM path or ("ref", drm_id, s_id, section index) -> list[bpy.types.Mesh]
    mesh_cache: dict[object, list[bpy.types.Mesh]] = field(default_factory=dict)
    loaded_streamgroups: set[str] = field(default_factory=set)
    skipped_meshes: int = 0

    def __post_init__(self) -> None:
        if self.mat_reg is None:
            self.mat_reg = MaterialRegistry(self.tex_reg, self.shader_reg)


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


@uses_slot_templates
def import_level_from_db(
    context: bpy.types.Context,
    db: DRMDatabase,
    unit_drm_path: str,
    options: LevelImportOptions | None = None,
    *,
    cache: LevelImportCache | None = None,
    parent_collection: bpy.types.Collection | None = None,
) -> LevelImportResult:
    """Import a DXHR unit/level DRM (and optionally its streamgroups, IMFs, objects, collision).

    Pass a shared `cache` to reuse textures, materials and meshes across several units.
    A mesh that fails to build is skipped (counted in `cache.skipped_meshes`).
    """
    opts = options or LevelImportOptions()
    cache = cache or LevelImportCache()
    sections, unit_idx, extra = db.load(unit_drm_path, load_dependencies=True)
    if sections is None:
        raise FileNotFoundError(f"Could not load level DRM: {unit_drm_path}")

    unit_name = os.path.splitext(os.path.basename(unit_drm_path.replace("\\", "/")))[0]
    root_coll = _get_or_create_collection(
        f"DXHR_{unit_name}", parent_collection or context.scene.collection
    )

    tex_reg = cache.tex_reg
    shader_reg = cache.shader_reg
    synced_sh_drms = cache.synced_sh_drms

    def _sync_shaderlibs() -> None:
        for drm_id, (d_secs, _, _) in list(db.drm_cache.items()):
            if drm_id in synced_sh_drms:
                continue
            synced_sh_drms.add(drm_id)
            for s in d_secs:
                if s.typeid == 9:
                    shader_reg.register_section(s, db.shaderlib_names.get(s.s_id, drm_id))

    _sync_shaderlibs()
    mat_reg = cache.mat_reg
    _register_drm_assets(
        sections, unit_name, tex_reg, mat_reg, shader_reg, db.shaderlib_names
    )

    result = LevelImportResult(unit_name=unit_name)

    mesh_cache = cache.mesh_cache

    def safe_build(label: str, build: Callable[[], list]) -> list:
        try:
            return build()
        except Exception:
            cache.skipped_meshes += 1
            print(f"DXHR: skipped {label} in {unit_name}:\n{traceback.format_exc()}")
            return []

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
        key = ("ref", getattr(ref.sections, "drm_id", None), ref.section.s_id, ref.section.index)
        if key in mesh_cache:
            return mesh_cache[key]
        _sync_shaderlibs()
        _register_drm_assets(
            ref.sections, unit_name, tex_reg, mat_reg, shader_reg, db.shaderlib_names
        )
        built = safe_build(
            f"mesh section {ref.section.s_id:04x}",
            lambda: load_rendermesh_section(
                context,
                ref.sections,
                ref.section,
                f"{unit_name}_s{ref.section.s_id:04x}",
                mat_reg,
                instantiate=False,
                scale=opts.scale,
                import_lods=opts.import_lods,
            ),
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
        if full_path in cache.loaded_streamgroups:
            return
        cache.loaded_streamgroups.add(full_path)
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
                built = safe_build(
                    f"streamgroup {sg_name} mesh {i}",
                    lambda: load_rendermesh_section(
                        context,
                        sg_sections,
                        sec,
                        f"{sg_name}_{i}",
                        mat_reg,
                        instantiate=True,
                        collection=sg_coll,
                        scale=opts.scale,
                        import_lods=opts.import_lods,
                    ),
                )
                result.streamgroup_objects += len(built)

    # Handle direct streamgroup DRM selection
    if unit_idx is None or unit_idx == 0xFFFFFFFF or unit_idx >= len(sections):
        sg_coll = _get_or_create_collection(f"{unit_name}_Streamgroups", root_coll)
        for i, sec in enumerate(sections):
            if sec.typeid == 12:
                built = safe_build(
                    f"mesh {i}",
                    lambda: load_rendermesh_section(
                        context,
                        sections,
                        sec,
                        f"{unit_name}_{i}",
                        mat_reg,
                        instantiate=True,
                        collection=sg_coll,
                        scale=opts.scale,
                        import_lods=opts.import_lods,
                    ),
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
                try:
                    _mesh, obj = read_collisionmesh(
                        context,
                        f"{unit_name}_cd{i}",
                        vtx.section.payload,
                        idx_bytes,
                        instantiate=True,
                        collection=cd_coll,
                        scale=opts.scale,
                    )
                except Exception:
                    cache.skipped_meshes += 1
                    print(f"DXHR: skipped collision mesh {i} in {unit_name}:\n{traceback.format_exc()}")
                    continue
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
                    if not opts.load_trigger_planes and obj_name.lower() == "triggerplane":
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


# ---------------------------------------------------------------------------
# Full map import: a map's units are listed in <map>__masterunit.drm and all
# share one world space, so they line up when imported side by side.
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(rb"([a-z0-9][a-z0-9_]{2,63})\x00")


def _unit_stem(drm_path: str) -> str:
    return os.path.splitext(os.path.basename(drm_path.replace("\\", "/")))[0].lower()


def _root_strings(db: DRMDatabase, drm_path: str) -> list[str]:
    sections, root_idx, _extra = db.load(drm_path)
    if sections is None or root_idx is None or not (0 <= root_idx < len(sections)):
        return []
    payload = sections[root_idx].payload
    return [m.group(1).decode("ascii") for m in _NAME_RE.finditer(payload)]


def _unit_exists(db: DRMDatabase, name: str) -> bool:
    exists = getattr(db.fs, "exists", None)
    path = f"pc-w\\{name}.drm"
    if exists is not None:
        return bool(exists(path))
    return db.load_raw(path) is not None


def find_masterunit(db: DRMDatabase, unit_drm_path: str) -> str | None:
    """Return the BIGFILE path of the masterunit DRM for any unit of a map (or the masterunit itself)."""
    stem = _unit_stem(unit_drm_path)
    if stem.endswith("_masterunit"):
        return f"pc-w\\{stem}.drm"
    # Units name their masterunit in the root section ("det_city__masterunit", "dlc_masterunit").
    for name in _root_strings(db, unit_drm_path):
        if name.endswith("_masterunit") and _unit_exists(db, name):
            return f"pc-w\\{name}.drm"
    # Background units don't; fall back to the longest name prefix that has one.
    parts = stem.split("_")
    for k in range(len(parts) - 1, 0, -1):
        base = "_".join(parts[:k]).rstrip("_")
        for name in (f"{base}__masterunit", f"{base}_masterunit"):
            if base and _unit_exists(db, name):
                return f"pc-w\\{name}.drm"
    return None


def list_map_units(db: DRMDatabase, masterunit_path: str) -> list[str]:
    """Unit DRM paths listed in a masterunit's unit table, in table order."""
    out: list[str] = []
    seen: set[str] = set()
    for name in _root_strings(db, masterunit_path):
        if name in seen or name.endswith("_masterunit"):
            continue
        seen.add(name)
        if _unit_exists(db, name):
            out.append(f"pc-w\\{name}.drm")
    return out


@dataclass
class MapImportResult:
    map_name: str
    units: list[LevelImportResult] = field(default_factory=list)
    failed_units: list[tuple[str, str]] = field(default_factory=list)
    skipped_meshes: int = 0

    def total(self, attr: str) -> int:
        return sum(getattr(u, attr) for u in self.units)


@uses_slot_templates
def import_map_from_db(
    context: bpy.types.Context,
    db: DRMDatabase,
    drm_path: str,
    options: LevelImportOptions | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> MapImportResult:
    """Import every unit of the map that `drm_path` (any unit, or the masterunit) belongs to."""
    master = find_masterunit(db, drm_path)
    if master is None:
        raise FileNotFoundError(f"No masterunit found for {drm_path}")
    units = list_map_units(db, master)
    if not units:
        raise FileNotFoundError(f"Masterunit {master} lists no units")

    map_name = _unit_stem(master).removesuffix("masterunit").rstrip("_")
    map_coll = _get_or_create_collection(f"DXHR_Map_{map_name}", context.scene.collection)
    cache = LevelImportCache()
    result = MapImportResult(map_name=map_name)

    for i, unit_path in enumerate(units):
        if progress is not None:
            progress(i, len(units), unit_path)
        try:
            res = import_level_from_db(
                context, db, unit_path, options, cache=cache, parent_collection=map_coll
            )
            result.units.append(res)
        except Exception as exc:
            print(f"DXHR: unit {unit_path} failed:\n{traceback.format_exc()}")
            result.failed_units.append((unit_path, str(exc)))
    if progress is not None:
        progress(len(units), len(units), "")

    result.skipped_meshes = cache.skipped_meshes
    context.view_layer.update()
    return result
