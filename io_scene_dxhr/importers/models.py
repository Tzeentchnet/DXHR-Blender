"""High-level DXHR Object / Model DRM importer."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

import bpy

from ..core.drm import DRMDatabase, Reference, Section, read_drm
from .materials import MaterialRegistry, ShaderRegistry
from .meshes import (
    _find_material_section,
    _resolve_section_material_ids,
    load_rendermesh_section,
    uses_slot_templates,
)
from .skeleton import (
    SegmentDef,
    build_armature,
    read_segments_from_dtp_model,
    read_segments_from_mesh_header,
)
from .textures import TextureRegistry

_U32 = struct.Struct("<I").unpack_from
_U16 = struct.Struct("<H").unpack_from
_HH = struct.Struct("<HH").unpack_from
_ANIM_ENTRY = struct.Struct("<HHII").unpack_from
_II = struct.Struct("<II").unpack_from
_KIT_53_SIG = b"\x01\x00\x53\x00\x0b\xb0\x00\x00"

MODEL_PERMUTATION_ITEMS = (
    (
        "COLLECTIONS",
        "Separate Collections",
        "Import all model permutations (e.g. damaged/destroyed states) into their own sub-collections; extra permutations start hidden",
    ),
    (
        "PRIMARY_ONLY",
        "Primary Only",
        "Import only the primary model (m0) and skip damaged, destroyed, or alternate permutations",
    ),
    (
        "ALL",
        "All (Same Collection)",
        "Import all model permutations flat into the same collection",
    ),
)


@dataclass
class CharacterKitPart:
    slot_name: str
    rmesh_ref: Reference
    material_overrides: dict[int, Reference] = field(default_factory=dict)


@dataclass
class CharacterKitInfo:
    head_overrides: dict[int, Reference] = field(default_factory=dict)
    linked_parts: list[CharacterKitPart] = field(default_factory=list)
    slot_overrides: dict[str, dict[int, Reference]] = field(default_factory=dict)


def _normalize_drm_dep(dep: str) -> str:
    d = dep.strip()
    if d and not d.lower().endswith(".drm"):
        d += ".drm"
    return d


def _sync_shaderlibs_from_db(db: DRMDatabase, sh_reg: ShaderRegistry) -> None:
    for drm_id, (dep_secs, _, _) in list(db.drm_cache.items()):
        for sec in dep_secs:
            if sec.typeid == 9:
                sh_reg.register_section(sec, db.shaderlib_names.get(sec.s_id, drm_id))


def _collect_slot_overrides(
    base_ref: Reference, slot_offsets: tuple[tuple[int, int], ...]
) -> dict[int, Reference]:
    """Map MaterialBlob.m_id override slot IDs from a CharacterKitData struct to Materials."""
    payload_len = len(base_ref.section.payload)
    entries: list[tuple[int, int, Reference]] = []
    for default_slot_id, off in slot_offsets:
        if base_ref.offset + off + 4 > payload_len:
            continue
        mref = base_ref.deref(off)
        if not (isinstance(mref, Reference) and mref.section.typeid == 10):
            continue
        ov_mid = mref.u32(0x04) if mref.offset + 8 <= len(mref.section.payload) else 0
        entries.append((default_slot_id, ov_mid, mref))

    overrides: dict[int, Reference] = {}
    # Pass 1: positional/default bindings (m_id matches slot, is 0, or is non-slot ID >= 0x100)
    for default_slot_id, ov_mid, mref in entries:
        if ov_mid == default_slot_id or ov_mid == 0 or ov_mid >= 0x100:
            overrides[default_slot_id] = mref

    # Pass 2: relocated m_id bindings (e.g. slot 2 field carrying m_id=3 when slot 3 is null)
    for default_slot_id, ov_mid, mref in entries:
        if 0 < ov_mid < 0x100 and ov_mid != default_slot_id:
            if ov_mid not in overrides:
                overrides[ov_mid] = mref
            elif default_slot_id not in overrides:
                overrides[default_slot_id] = mref

    return overrides


def _parse_kit_block(kit_ref: Reference) -> CharacterKitInfo:
    """Parse a CharacterKitData block (relative to +0x00 of the kit struct)."""
    payload_len = len(kit_ref.section.payload)
    head_overrides = _collect_slot_overrides(kit_ref, ((1, 0x08), (2, 0x0C), (3, 0x10)))

    linked_parts: list[CharacterKitPart] = []
    slot_overrides: dict[str, dict[int, Reference]] = {}
    slot_defs = (
        ("torso", 0x14, ((1, 0x18), (2, 0x1C))),
        ("hands", 0x20, ((1, 0x24),)),
        ("legs", 0x28, ((1, 0x2C), (2, 0x30), (3, 0x34))),
    )
    for slot_name, rm_off, mat_slots in slot_defs:
        overrides = _collect_slot_overrides(kit_ref, mat_slots)
        if overrides:
            slot_overrides[slot_name] = overrides
        if kit_ref.offset + rm_off + 4 > payload_len:
            continue
        rm_ref = kit_ref.deref(rm_off)
        if not (isinstance(rm_ref, Reference) and rm_ref.section.typeid == 12):
            continue
        linked_parts.append(CharacterKitPart(slot_name, rm_ref, overrides))

    if kit_ref.offset + 0x40 <= payload_len:
        acc_arr = kit_ref.deref(0x38)
        acc_cnt = kit_ref.u32(0x3C)
        if isinstance(acc_arr, Reference) and 0 < acc_cnt <= 32:
            acc_len = len(acc_arr.section.payload)
            for ai in range(acc_cnt):
                if acc_arr.offset + (ai + 1) * 8 > acc_len:
                    break
                rm_ref = acc_arr.deref(ai * 8)
                if not (isinstance(rm_ref, Reference) and rm_ref.section.typeid == 12):
                    continue
                overrides = _collect_slot_overrides(acc_arr, ((1, ai * 8 + 4),))
                slot_name = f"acc{ai}"
                if overrides:
                    slot_overrides[slot_name] = overrides
                linked_parts.append(CharacterKitPart(slot_name, rm_ref, overrides))

    return CharacterKitInfo(
        head_overrides=head_overrides,
        linked_parts=linked_parts,
        slot_overrides=slot_overrides,
    )


def _merge_kit_info(ext_info: CharacterKitInfo, inline_info: CharacterKitInfo) -> CharacterKitInfo:
    merged_head = dict(ext_info.head_overrides)
    merged_head.update(inline_info.head_overrides)

    merged_slot_overrides = {k: dict(v) for k, v in ext_info.slot_overrides.items()}
    for k, v in inline_info.slot_overrides.items():
        merged_slot_overrides.setdefault(k, {}).update(v)

    inline_by_slot = {p.slot_name: p for p in inline_info.linked_parts}
    ext_by_slot = {p.slot_name: p for p in ext_info.linked_parts}
    merged_parts: list[CharacterKitPart] = []
    seen_slots: set[str] = set()
    for p in ext_info.linked_parts:
        seen_slots.add(p.slot_name)
        if p.slot_name in inline_by_slot:
            merged_parts.append(inline_by_slot[p.slot_name])
        elif p.slot_name in inline_info.slot_overrides:
            merged_ov = dict(p.material_overrides)
            merged_ov.update(inline_info.slot_overrides[p.slot_name])
            merged_parts.append(CharacterKitPart(p.slot_name, p.rmesh_ref, merged_ov))
        else:
            merged_parts.append(p)
    for p in inline_info.linked_parts:
        if p.slot_name not in seen_slots and p.slot_name not in ext_by_slot:
            merged_parts.append(p)
    return CharacterKitInfo(
        head_overrides=merged_head,
        linked_parts=merged_parts,
        slot_overrides=merged_slot_overrides,
    )


def _is_kit_root_section(sections, root_sec: Section | None) -> bool:
    """Return True if `root_sec` is a standalone CharacterKitData DTP section (typeid 7)."""
    if root_sec is None or root_sec.typeid != 7 or len(root_sec.payload) < 0x40:
        return False
    kit_ref = Reference(sections, root_sec, 0)
    if kit_ref.u32(0x00) == 0:
        return False
    for off in (0x14, 0x20, 0x28):
        rm_ref = kit_ref.deref(off)
        if isinstance(rm_ref, Reference) and rm_ref.section.typeid == 12:
            return True
    return False


def _extract_anim_ids(dtp_ref: Reference) -> list[int]:
    num_anims = dtp_ref.u32(0x38)
    anims_arr = dtp_ref.deref(0x3C)
    anim_ids: list[int] = []
    if isinstance(anims_arr, Reference) and num_anims > 0:
        for ai in range(num_anims):
            off = anims_arr.offset + ai * 12
            if off + 12 > len(anims_arr.section.payload):
                break
            aid, _w2, _d4, _d8 = _ANIM_ENTRY(anims_arr.section.payload, off)
            if aid:
                anim_ids.append(aid)
    return anim_ids


def _register_drm_with_deps(
    db: DRMDatabase,
    sections,
    extra,
    basename: str,
    tex_reg: TextureRegistry,
    mat_reg: MaterialRegistry,
    sh_reg: ShaderRegistry,
) -> None:
    """Load non-shaderlib dependency DRMs, sync ShaderLibs & textures, then register materials."""
    dep_sections_list = []
    if extra is not None:
        for dep in extra.iter_drm_dependencies():
            dep_l = dep.strip().lower().replace("/", "\\")
            if not dep_l or dep_l.endswith("_dx9.drm") or "barkevents\\" in dep_l:
                continue
            is_sh = dep_l.startswith("shaderlibs\\") or "\\shaderlibs\\" in dep_l
            dep_secs, _, _ = db.load(_normalize_drm_dep(dep), load_dependencies=not is_sh)
            if dep_secs is not None:
                dep_sections_list.append(dep_secs)

    _sync_shaderlibs_from_db(db, sh_reg)
    for dep_secs in dep_sections_list:
        for sec in dep_secs:
            if sec.typeid == 5:
                tex_reg.register_section(sec)
    if sections is not None:
        for sec in sections:
            if sec.typeid == 5:
                tex_reg.register_section(sec)

    for dep_secs in dep_sections_list:
        _register_drm_assets(
            dep_secs, basename, tex_reg, mat_reg, sh_reg, db.shaderlib_names
        )
    if sections is not None:
        _register_drm_assets(
            sections, basename, tex_reg, mat_reg, sh_reg, db.shaderlib_names
        )


def _find_kit_ref(p104: Reference | None) -> tuple[Reference | None, int | None]:
    """Locate the CharacterKitData block and its header tag inside a character's p104 struct."""
    if not isinstance(p104, Reference):
        return None, None
    pay = p104.section.payload
    pay_len = len(pay)
    if p104.offset + 8 <= pay_len and p104.u32(0x04) == 0x0000B00B:
        hdr0 = p104.u32(0x00)
        if hdr0 == 0x005D0001 and p104.offset + 0x08 + 0x40 <= pay_len:
            return p104.add(0x08), 0x005D0001
        if hdr0 == 0x00550001 and p104.offset + 0xB0 + 0x40 <= pay_len:
            return p104.add(0xB0), 0x00550001

    pos = p104.offset
    while True:
        idx = pay.find(_KIT_53_SIG, pos)
        if idx == -1:
            break
        if (idx - p104.offset) % 4 == 0 and idx + 0x18 + 0x40 <= pay_len:
            return Reference(p104.sections, p104.section, idx + 0x18), 0x00530001
        pos = idx + 4
    return None, None


def _kit_has_data(kit_ref: Reference | None) -> bool:
    """Return True if a CharacterKitData block carries any parts, overrides, or external kit link."""
    if kit_ref is None or kit_ref.offset + 0x40 > len(kit_ref.section.payload):
        return False
    if kit_ref.u32(0x00) == 0:
        return False
    for off in (0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x34):
        if kit_ref.deref(off) is not None:
            return True
    if kit_ref.u32(0x3C) > 0:
        return True
    if kit_ref.offset + 0x44 <= len(kit_ref.section.payload) and kit_ref.deref(0x40) is not None:
        return True
    return False


def _material_is_placeholder(
    sections, m_sec: Section, tex_dims: dict[int, tuple[int, int]]
) -> bool:
    """Return True if a MaterialBlob has no real textures (only missing or <=32px dummy textures)."""
    mref = Reference(sections, m_sec, 0)
    for idx in (3, 8, 4, 1):
        sub = mref.deref(0x4C + 4 * idx)
        if not isinstance(sub, Reference):
            continue
        end_a = sub.u8(0x16)
        cnt_b = sub.u8(0x15)
        if end_a == 0 and cnt_b == 0:
            return True
        tx = sub.deref(0x18)
        if isinstance(tx, Reference) and end_a > 0:
            max_dim = 0
            for ri in range(end_a):
                if tx.offset + (ri + 1) * 16 > len(tx.section.payload):
                    break
                tr = tx.deref(ri * 16)
                tid = tr.get_id() if tr is not None else tx.u32(ri * 16)
                dims = tex_dims.get(tid)
                if dims is None and hasattr(sections, "get"):
                    tres = sections.get((5, tid))
                    if tres is not None and len(tres[1].payload) >= 20:
                        dims = _HH(tres[1].payload, 0x10)
                        tex_dims[tid] = dims
                w, h = dims if dims is not None else (0, 0)
                if w > max_dim:
                    max_dim = w
                if h > max_dim:
                    max_dim = h
            return max_dim <= 32
        return True
    return True


# Object state-machine "set material" action: (-1, 0, 0, 1, slot, MaterialBlob s_id), all u32
_SET_SLOT_MATERIAL_SIG = struct.pack("<4I", 0xFFFFFFFF, 0, 0, 1)


def _collect_slot_material_ids(sections) -> dict[int, int]:
    """Map PrimGroup material slots to MaterialBlob IDs from an Object DRM's DTP actions.

    Props such as rail_turret_a ship RenderModels whose only material is a black placeholder;
    the Object's state machine assigns the real materials per PrimGroup slot (+0x20). A slot
    set by several actions (e.g. an indicator light per AI state) keeps the first one found.
    """
    mat_ids: set[int] = set()
    dtps: list[Section] = []
    for sec in sections:
        if sec.typeid == 10:
            mat_ids.add(sec.s_id)
        elif sec.typeid == 7:
            dtps.append(sec)
    slots: dict[int, int] = {}
    for sec in dtps:
        data = sec.payload
        o = data.find(_SET_SLOT_MATERIAL_SIG)
        while o != -1:
            if o % 4 == 0 and o + 24 <= len(data):
                slot, mid = _II(data, o + 16)
                if 0 < slot < 0x100 and mid in mat_ids:
                    slots.setdefault(slot, mid)
            o = data.find(_SET_SLOT_MATERIAL_SIG, o + 4)
    return slots


def _material_has_only_dummy_textures(sections, m_sec: Section) -> bool:
    """Return True if a MaterialBlob's color pass samples local textures that are all <=32px.

    Stricter than `_material_is_placeholder`: texture-less materials (glows, render-to-texture
    screens) are real materials and must not be replaced by slot materials.
    """
    mref = Reference(sections, m_sec, 0)
    for idx in (3, 8, 4, 1):
        sub = mref.deref(0x4C + 4 * idx)
        if not isinstance(sub, Reference):
            continue
        end_a = sub.u8(0x16)
        tx = sub.deref(0x18)
        if end_a == 0 or not isinstance(tx, Reference):
            return False
        for ri in range(end_a):
            if tx.offset + (ri + 1) * 16 > len(tx.section.payload):
                return False
            tr = tx.deref(ri * 16)
            tid = tr.get_id() if isinstance(tr, Reference) else tx.u32(ri * 16)
            tres = _find_section(sections, 5, tid)
            if tres is None or len(tres.payload) < 20:
                return False
            w, h = _HH(tres.payload, 0x10)
            if max(w, h) > 32:
                return False
        return True
    return False


def _find_section(sections, typeid: int, s_id: int) -> Section | None:
    if hasattr(sections, "get"):
        res = sections.get((typeid, s_id))
        return res[1] if res is not None else None
    for sec in sections:
        if sec.typeid == typeid and sec.s_id == s_id:
            return sec
    return None


def _resolve_slot_materials(
    rmesh_ref: Reference,
    slot_ids: dict[int, int],
    mat_reg: MaterialRegistry,
    basename: str,
) -> tuple[dict[int, bpy.types.Material] | None, set[int] | None]:
    """Return (slot -> Material, placeholder material indices) for one RenderModel."""
    if not slot_ids or rmesh_ref.section.typeid != 12 or rmesh_ref.section.subtypeid != 26:
        return None, None
    replaceable: set[int] = set()
    for i, sid in enumerate(_resolve_section_material_ids(rmesh_ref.section, 0x08)):
        res = _find_material_section(rmesh_ref.sections, sid)
        if res is not None and _material_has_only_dummy_textures(res[0], res[1]):
            replaceable.add(i)
    if not replaceable:
        return None, None
    slot_mats: dict[int, bpy.types.Material] = {}
    for slot, mid in slot_ids.items():
        res = _find_material_section(rmesh_ref.sections, mid)
        if res is not None and not _material_has_only_dummy_textures(res[0], res[1]):
            slot_mats[slot] = mat_reg.get_or_create(Reference(res[0], res[1], 0), basename)
    return (slot_mats or None), replaceable


def _is_placeholder_character_rig(sections, dtp_ref: Reference) -> bool:
    """Return True if an Object DRM is a base archetype with an empty kit and placeholder slot materials."""
    if dtp_ref.offset + 0x108 > len(dtp_ref.section.payload):
        return False
    p104 = dtp_ref.deref(0x104)
    kit_ref, _hdr0 = _find_kit_ref(p104)
    if kit_ref is None or _kit_has_data(kit_ref):
        return False

    num_models = dtp_ref.u16(0xFC)
    models_arr = dtp_ref.deref(0x100)
    if not isinstance(models_arr, Reference) or num_models == 0:
        return False
    model0 = models_arr.deref(0)
    if not isinstance(model0, Reference) or model0.offset + 0x68 > len(model0.section.payload):
        return False
    rmesh_ref = model0.deref(0x64)
    if (
        not isinstance(rmesh_ref, Reference)
        or rmesh_ref.section.typeid != 12
        or rmesh_ref.section.subtypeid != 26
    ):
        return False

    mat_ids = _resolve_section_material_ids(rmesh_ref.section, 0x08)
    if not mat_ids:
        return False

    tex_dims: dict[int, tuple[int, int]] = {}
    for sec in sections:
        if sec.typeid == 5 and len(sec.payload) >= 20:
            tex_dims[sec.s_id] = _HH(sec.payload, 0x10)

    slot_mats: list[Section] = []
    for sid in mat_ids:
        res = _find_material_section(rmesh_ref.sections, sid)
        if res is None:
            continue
        _m_secs, m_sec = res
        if len(m_sec.payload) >= 8:
            mid = _U32(m_sec.payload, 0x04)[0]
            if 0 < mid < 0x100:
                slot_mats.append(m_sec)

    if not slot_mats:
        return False
    return all(_material_is_placeholder(rmesh_ref.sections, m_sec, tex_dims) for m_sec in slot_mats)


def _pick_derived_character_drm(db: DRMDatabase, base_drm_path: str) -> str | None:
    """Pick the best non-placeholder derived character Object DRM referencing `base_drm_path`."""
    candidates = db.find_derived_object_drms(base_drm_path)
    if not candidates:
        return None

    base_stem = os.path.splitext(os.path.basename(base_drm_path.replace("\\", "/")))[0].lower()

    def _rank_key(cand: str) -> tuple[int, int, int, str]:
        stem = os.path.splitext(os.path.basename(cand.replace("\\", "/")))[0].lower()
        is_corpse = 1 if "_corpse_" in stem else 0
        if stem.endswith("_" + base_stem):
            suffix_rank = 0
        elif base_stem in stem:
            suffix_rank = 1
        else:
            suffix_rank = 2
        is_cutscene = 1 if stem.startswith("sce_") else 0
        return (is_corpse, suffix_rank, is_cutscene, stem)

    corpse_fallback: str | None = None
    for cand in sorted(candidates, key=_rank_key):
        raw = db.load_raw(cand)
        if not raw:
            continue
        cand_secs, cand_root_idx, _cand_extra = read_drm(raw, specmask=db.specmask)
        if (
            not cand_secs
            or cand_root_idx is None
            or not (0 <= cand_root_idx < len(cand_secs))
        ):
            continue
        cand_root = cand_secs[cand_root_idx]
        if cand_root.typeid != 11:
            continue
        cand_dtp = Reference(cand_secs, cand_root, 0).deref(0x00)
        if (
            not isinstance(cand_dtp, Reference)
            or cand_dtp.offset + 0x108 > len(cand_dtp.section.payload)
        ):
            continue
        cand_p104 = cand_dtp.deref(0x104)
        cand_kit_ref, cand_hdr0 = _find_kit_ref(cand_p104)
        if cand_kit_ref is None:
            continue
        if _is_placeholder_character_rig(cand_secs, cand_dtp):
            continue
        if cand_hdr0 != 0x00550001:
            return cand
        if corpse_fallback is None:
            corpse_fallback = cand

    return corpse_fallback


def _resolve_character_kit(
    db: DRMDatabase | None,
    dtp_ref: Reference,
    basename: str,
    tex_reg: TextureRegistry,
    mat_reg: MaterialRegistry,
    sh_reg: ShaderRegistry | None = None,
) -> CharacterKitInfo | None:
    """Resolve inline or external CharacterKitData from a character's dtp_ref (+0x104)."""
    if dtp_ref.offset + 0x108 > len(dtp_ref.section.payload):
        return None
    p104 = dtp_ref.deref(0x104)
    kit_ref, _hdr0 = _find_kit_ref(p104)
    if kit_ref is None or kit_ref.u32(0x00) == 0:
        return None

    inline_info = _parse_kit_block(kit_ref)
    if db is not None and kit_ref.offset + 0x44 <= len(kit_ref.section.payload):
        ext_ref = kit_ref.deref(0x40)
        if isinstance(ext_ref, Reference) and ext_ref.section.typeid == 7:
            ext_drm_id = getattr(ext_ref.sections, "drm_id", None)
            if ext_drm_id:
                ext_secs, _, ext_extra = db.load(ext_drm_id, load_dependencies=True)
                if sh_reg is not None:
                    _register_drm_with_deps(
                        db, ext_secs, ext_extra, basename, tex_reg, mat_reg, sh_reg
                    )
            ext_info = _parse_kit_block(ext_ref)
            return _merge_kit_info(ext_info, inline_info)

    return inline_info


@dataclass
class ImportedModelResult:
    objects: list[bpy.types.Object] = field(default_factory=list)
    meshes: list[bpy.types.Mesh] = field(default_factory=list)
    armatures: list[bpy.types.Object] = field(default_factory=list)
    anim_ids: list[int] = field(default_factory=list)


def _register_drm_assets(
    sections,
    basename: str,
    tex_registry: TextureRegistry,
    mat_registry: MaterialRegistry,
    shader_registry: ShaderRegistry | None = None,
    shaderlib_names: dict[int, str] | None = None,
) -> None:
    """Register ShaderLibs (typeid 9), PCD9 textures (typeid 5), then MaterialBlobs (typeid 10)."""
    sec_list = list(sections)
    if shader_registry is not None:
        for sec in sec_list:
            if sec.typeid == 9:
                name = shaderlib_names.get(sec.s_id, "") if shaderlib_names else ""
                shader_registry.register_section(sec, name)
    for sec in sec_list:
        if sec.typeid == 5:
            tex_registry.register_section(sec)
    for sec in sec_list:
        if sec.typeid == 10 and (sec.language >> 30) != 1:
            mat_registry.register_section(sections, sec, basename)


def _find_layer_collection(
    layer_coll: bpy.types.LayerCollection, target: bpy.types.Collection
) -> bpy.types.LayerCollection | None:
    """Recursively locate the LayerCollection wrapping `target`."""
    if layer_coll.collection == target:
        return layer_coll
    for child in layer_coll.children:
        found = _find_layer_collection(child, target)
        if found is not None:
            return found
    return None


def _import_object_models(
    context: bpy.types.Context,
    dtp_ref: Reference,
    basename: str,
    source_drm: str,
    mat_reg: MaterialRegistry,
    kit_info: CharacterKitInfo | None,
    *,
    collection: bpy.types.Collection | None,
    scale: float,
    import_lods: bool,
    import_skeleton: bool,
    import_linked_meshes: bool,
    instantiate: bool,
    model_permutations: str = "COLLECTIONS",
    requested_drm: str | None = None,
    split_by_bone: bool = False,
) -> ImportedModelResult:
    """Import an Object (typeid 11) DTP model array, skeleton, and linked kit parts."""
    result = ImportedModelResult()
    num_models = dtp_ref.u16(0xFC)
    models_arr = dtp_ref.deref(0x100)
    anim_ids = _extract_anim_ids(dtp_ref)
    result.anim_ids = anim_ids

    if not isinstance(models_arr, Reference) or num_models == 0:
        return result

    valid_models: list[tuple[int, Reference, Reference]] = []
    for mi in range(num_models):
        model_ref = models_arr.deref(mi * 4)
        if not isinstance(model_ref, Reference):
            continue
        rmesh_ref = model_ref.deref(0x64)
        if not isinstance(rmesh_ref, Reference):
            continue
        valid_models.append((mi, model_ref, rmesh_ref))

    if not valid_models:
        return result

    slot_material_ids = _collect_slot_material_ids(dtp_ref.sections)

    if model_permutations == "PRIMARY_ONLY":
        selected_models = [valid_models[0]]
    else:
        selected_models = valid_models

    has_multiple = len(selected_models) > 1
    base_coll = collection or context.scene.collection
    use_perm_collections = instantiate and has_multiple and model_permutations == "COLLECTIONS"
    perm_root_coll: bpy.types.Collection | None = None
    if use_perm_collections:
        perm_root_coll = bpy.data.collections.new(basename)
        base_coll.children.link(perm_root_coll)

    primary_shown = False
    imported_rm_ids: set[int] = set()
    for mi, model_ref, rmesh_ref in selected_models:
        if use_perm_collections:
            assert perm_root_coll is not None
            model_coll = bpy.data.collections.new(f"{basename}_m{mi}")
            perm_root_coll.children.link(model_coll)
        else:
            model_coll = base_coll

        arm_obj = None
        if import_skeleton and instantiate:
            segments, _id_map = read_segments_from_dtp_model(model_ref)
            if not segments:
                segments = read_segments_from_mesh_header(rmesh_ref)
            if segments:
                arm_name = f"{basename}_Armature" if not has_multiple else f"{basename}_Armature_{mi}"
                arm_obj = build_armature(
                    context, arm_name, segments, collection=model_coll, scale=scale
                )
                if arm_obj is not None:
                    arm_obj["dxhr_anim_ids"] = anim_ids
                    arm_obj["dxhr_source_drm"] = source_drm
                    if requested_drm:
                        arm_obj["dxhr_requested_drm"] = requested_drm
                    result.armatures.append(arm_obj)
                    result.objects.append(arm_obj)

        rm_name = basename if not has_multiple else f"{basename}_m{mi}"
        head_overrides = kit_info.head_overrides if (mi == 0 and kit_info is not None) else None
        slot_mats, replaceable = _resolve_slot_materials(
            rmesh_ref, slot_material_ids, mat_reg, basename
        )
        built = load_rendermesh_section(
            context,
            rmesh_ref.sections,
            rmesh_ref.section,
            rm_name,
            mat_reg,
            instantiate=instantiate,
            armature_object=arm_obj,
            collection=model_coll,
            scale=scale,
            import_lods=import_lods,
            split_by_bone=split_by_bone,
            material_overrides=head_overrides,
            slot_materials=slot_mats,
            replaceable_mat_indices=replaceable,
        )
        imported_rm_ids.add(rmesh_ref.section.s_id)
        for mesh, mobj in built:
            result.meshes.append(mesh)
            if mobj is not None:
                result.objects.append(mobj)

        if mi == 0 and import_linked_meshes and kit_info is not None:
            for part in kit_info.linked_parts:
                if part.rmesh_ref.section.s_id in imported_rm_ids:
                    continue
                imported_rm_ids.add(part.rmesh_ref.section.s_id)
                part_built = load_rendermesh_section(
                    context,
                    part.rmesh_ref.sections,
                    part.rmesh_ref.section,
                    f"{basename}_{part.slot_name}",
                    mat_reg,
                    instantiate=instantiate,
                    armature_object=arm_obj,
                    collection=model_coll,
                    scale=scale,
                    import_lods=import_lods,
                    split_by_bone=split_by_bone,
                    material_overrides=part.material_overrides,
                )
                for mesh, mobj in part_built:
                    result.meshes.append(mesh)
                    if mobj is not None:
                        result.objects.append(mobj)

        # Hide secondary permutation collections only after build_armature / object creation
        # so view-layer selection and EDIT mode calls on the armature succeed.
        if use_perm_collections:
            assert perm_root_coll is not None
            if len(model_coll.objects) == 0:
                perm_root_coll.children.unlink(model_coll)
                bpy.data.collections.remove(model_coll)
            elif not primary_shown:
                primary_shown = True
            else:
                model_coll.hide_render = True
                lc = _find_layer_collection(context.view_layer.layer_collection, model_coll)
                if lc is not None:
                    lc.hide_viewport = True

    if use_perm_collections and perm_root_coll is not None and len(perm_root_coll.children) == 0:
        base_coll.children.unlink(perm_root_coll)
        bpy.data.collections.remove(perm_root_coll)

    return result


@uses_slot_templates
def import_model_from_db(
    context: bpy.types.Context,
    db: DRMDatabase,
    drm_path: str,
    *,
    tex_registry: TextureRegistry | None = None,
    mat_registry: MaterialRegistry | None = None,
    shader_registry: ShaderRegistry | None = None,
    collection: bpy.types.Collection | None = None,
    scale: float = 0.003,
    import_lods: bool = False,
    import_skeleton: bool = True,
    import_linked_meshes: bool = True,
    instantiate: bool = True,
    model_permutations: str = "COLLECTIONS",
    split_by_bone: bool = False,
    _name_override: str | None = None,
    _allow_derived_fallback: bool = True,
    _requested_drm: str | None = None,
) -> ImportedModelResult:
    """Import a DXHR Object or RenderMesh DRM from a DRMDatabase."""
    sections, root_idx, extra = db.load(drm_path, load_dependencies=True)
    if sections is None:
        raise FileNotFoundError(f"Could not load DRM: {drm_path}")

    basename = _name_override or os.path.splitext(os.path.basename(drm_path.replace("\\", "/")))[0]
    root_sec = sections[root_idx] if (root_idx is not None and 0 <= root_idx < len(sections)) else None

    if (
        import_linked_meshes
        and _allow_derived_fallback
        and root_sec is not None
        and root_sec.typeid == 11
    ):
        dtp_ref = Reference(sections, root_sec, 0).deref(0x00)
        if isinstance(dtp_ref, Reference) and _is_placeholder_character_rig(sections, dtp_ref):
            derived_drm = _pick_derived_character_drm(db, drm_path)
            if derived_drm is not None:
                return import_model_from_db(
                    context,
                    db,
                    derived_drm,
                    tex_registry=tex_registry,
                    mat_registry=mat_registry,
                    shader_registry=shader_registry,
                    collection=collection,
                    scale=scale,
                    import_lods=import_lods,
                    import_skeleton=import_skeleton,
                    import_linked_meshes=import_linked_meshes,
                    instantiate=instantiate,
                    model_permutations=model_permutations,
                    split_by_bone=split_by_bone,
                    _name_override=basename,
                    _allow_derived_fallback=False,
                    _requested_drm=drm_path,
                )

    tex_reg = tex_registry or TextureRegistry()
    sh_reg = shader_registry or (
        mat_registry.shader_registry if mat_registry and mat_registry.shader_registry else ShaderRegistry()
    )
    mat_reg = mat_registry or MaterialRegistry(tex_reg, sh_reg)

    _register_drm_with_deps(
        db, sections, extra, basename, tex_reg, mat_reg, sh_reg
    )

    result = ImportedModelResult()
    target_coll = collection or context.scene.collection

    if root_sec is not None and root_sec.typeid == 11:  # Object
        obj_ref = Reference(sections, root_sec, 0)
        dtp_ref = obj_ref.deref(0x00)
        if isinstance(dtp_ref, Reference):
            kit_info = _resolve_character_kit(
                db, dtp_ref, basename, tex_reg, mat_reg, sh_reg
            )
            return _import_object_models(
                context,
                dtp_ref,
                basename,
                drm_path,
                mat_reg,
                kit_info,
                collection=target_coll,
                scale=scale,
                import_lods=import_lods,
                import_skeleton=import_skeleton,
                import_linked_meshes=import_linked_meshes,
                instantiate=instantiate,
                model_permutations=model_permutations,
                requested_drm=_requested_drm,
                split_by_bone=split_by_bone,
            )

    if _is_kit_root_section(sections, root_sec):
        assert root_sec is not None
        kit_info = _parse_kit_block(Reference(sections, root_sec, 0))
        head_rmesh_ref: Reference | None = None
        head_model_ref: Reference | None = None
        anim_ids: list[int] = []

        if import_linked_meshes:
            owner_drm = db.find_kit_owner_drm(drm_path)
            if owner_drm:
                owner_secs, owner_root_idx, owner_extra = db.load(
                    owner_drm, load_dependencies=True
                )
                if (
                    owner_secs is not None
                    and owner_root_idx is not None
                    and 0 <= owner_root_idx < len(owner_secs)
                ):
                    owner_root = owner_secs[owner_root_idx]
                    if owner_root.typeid == 11:
                        _register_drm_with_deps(
                            db, owner_secs, owner_extra, basename, tex_reg, mat_reg, sh_reg
                        )
                        owner_dtp = Reference(owner_secs, owner_root, 0).deref(0x00)
                        if isinstance(owner_dtp, Reference):
                            anim_ids = _extract_anim_ids(owner_dtp)
                            result.anim_ids = anim_ids
                            num_models = owner_dtp.u16(0xFC)
                            models_arr = owner_dtp.deref(0x100)
                            if isinstance(models_arr, Reference) and num_models > 0:
                                m0 = models_arr.deref(0)
                                if isinstance(m0, Reference):
                                    rm0 = m0.deref(0x64)
                                    if isinstance(rm0, Reference) and rm0.section.typeid == 12:
                                        head_model_ref = m0
                                        head_rmesh_ref = rm0

        arm_obj = None
        if import_skeleton and instantiate:
            segments: list[SegmentDef] = []
            if head_model_ref is not None:
                segments, _id_map = read_segments_from_dtp_model(head_model_ref)
            if not segments and head_rmesh_ref is not None:
                segments = read_segments_from_mesh_header(head_rmesh_ref)
            if not segments:
                for part in kit_info.linked_parts:
                    segments = read_segments_from_mesh_header(part.rmesh_ref)
                    if segments:
                        break
            if segments:
                arm_obj = build_armature(
                    context,
                    f"{basename}_Armature",
                    segments,
                    collection=target_coll,
                    scale=scale,
                )
                if arm_obj is not None:
                    arm_obj["dxhr_anim_ids"] = anim_ids
                    arm_obj["dxhr_source_drm"] = drm_path
                    result.armatures.append(arm_obj)
                    result.objects.append(arm_obj)

        imported_rm_ids: set[int] = set()
        if head_rmesh_ref is not None:
            imported_rm_ids.add(head_rmesh_ref.section.s_id)
            head_built = load_rendermesh_section(
                context,
                head_rmesh_ref.sections,
                head_rmesh_ref.section,
                f"{basename}_head",
                mat_reg,
                instantiate=instantiate,
                armature_object=arm_obj,
                collection=target_coll,
                scale=scale,
                import_lods=import_lods,
                split_by_bone=split_by_bone,
                material_overrides=kit_info.head_overrides,
            )
            for mesh, mobj in head_built:
                result.meshes.append(mesh)
                if mobj is not None:
                    result.objects.append(mobj)

        for part in kit_info.linked_parts:
            if part.rmesh_ref.section.s_id in imported_rm_ids:
                continue
            imported_rm_ids.add(part.rmesh_ref.section.s_id)
            part_built = load_rendermesh_section(
                context,
                part.rmesh_ref.sections,
                part.rmesh_ref.section,
                f"{basename}_{part.slot_name}",
                mat_reg,
                instantiate=instantiate,
                armature_object=arm_obj,
                collection=target_coll,
                scale=scale,
                import_lods=import_lods,
                split_by_bone=split_by_bone,
                material_overrides=part.material_overrides,
            )
            for mesh, mobj in part_built:
                result.meshes.append(mesh)
                if mobj is not None:
                    result.objects.append(mobj)
        return result

    # Fallback: import all RenderMesh sections in the DRM directly
    for sec in sections:
        if sec.typeid == 12:
            sec_name = f"{basename}_{sec.index}"
            arm_obj = None
            if import_skeleton and instantiate and sec.subtypeid == 26:
                segs = read_segments_from_mesh_header(Reference(sections, sec, 0))
                if segs:
                    arm_obj = build_armature(
                        context,
                        f"{sec_name}_Armature",
                        segs,
                        collection=target_coll,
                        scale=scale,
                    )
                    if arm_obj is not None:
                        result.armatures.append(arm_obj)
                        result.objects.append(arm_obj)

            built = load_rendermesh_section(
                context,
                sections,
                sec,
                sec_name,
                mat_reg,
                instantiate=instantiate,
                armature_object=arm_obj,
                collection=target_coll,
                scale=scale,
                import_lods=import_lods,
            split_by_bone=split_by_bone,
            )
            for mesh, mobj in built:
                result.meshes.append(mesh)
                if mobj is not None:
                    result.objects.append(mobj)

    return result


@uses_slot_templates
def import_standalone_drm_file(
    context: bpy.types.Context,
    filepath: str,
    *,
    scale: float = 0.003,
    import_lods: bool = False,
    import_skeleton: bool = True,
    model_permutations: str = "COLLECTIONS",
    split_by_bone: bool = False,
) -> ImportedModelResult:
    """Import a standalone .drm file from disk without needing a BIGFILE."""
    with open(filepath, "rb") as f:
        data = f.read()
    sections, root_idx, _extra = read_drm(data)
    if not sections:
        raise ValueError(f"Unsupported or invalid DRM file: {filepath}")

    basename = os.path.splitext(os.path.basename(filepath))[0]
    tex_reg = TextureRegistry()
    mat_reg = MaterialRegistry(tex_reg)
    _register_drm_assets(sections, basename, tex_reg, mat_reg)

    result = ImportedModelResult()
    root_sec = (
        sections[root_idx]
        if (root_idx is not None and 0 <= root_idx < len(sections))
        else None
    )
    if root_sec is not None and root_sec.typeid == 11:
        dtp_ref = Reference(sections, root_sec, 0).deref(0x00)
        if isinstance(dtp_ref, Reference):
            kit_info = _resolve_character_kit(
                None, dtp_ref, basename, tex_reg, mat_reg, None
            )
            obj_res = _import_object_models(
                context,
                dtp_ref,
                basename,
                filepath,
                mat_reg,
                kit_info,
                collection=None,
                scale=scale,
                import_lods=import_lods,
                import_skeleton=import_skeleton,
                import_linked_meshes=True,
                instantiate=True,
                model_permutations=model_permutations,
                split_by_bone=split_by_bone,
            )
            if obj_res.meshes or obj_res.armatures:
                return obj_res

    if _is_kit_root_section(sections, root_sec):
        assert root_sec is not None
        kit_info = _parse_kit_block(Reference(sections, root_sec, 0))
        arm_obj = None
        if import_skeleton:
            segs: list[SegmentDef] = []
            for part in kit_info.linked_parts:
                segs = read_segments_from_mesh_header(part.rmesh_ref)
                if segs:
                    break
            if segs:
                arm_obj = build_armature(
                    context, f"{basename}_Armature", segs, scale=scale
                )
                if arm_obj is not None:
                    result.armatures.append(arm_obj)
                    result.objects.append(arm_obj)

        imported_rm_ids: set[int] = set()
        for part in kit_info.linked_parts:
            if part.rmesh_ref.section.s_id in imported_rm_ids:
                continue
            imported_rm_ids.add(part.rmesh_ref.section.s_id)
            part_built = load_rendermesh_section(
                context,
                part.rmesh_ref.sections,
                part.rmesh_ref.section,
                f"{basename}_{part.slot_name}",
                mat_reg,
                instantiate=True,
                armature_object=arm_obj,
                scale=scale,
                import_lods=import_lods,
                split_by_bone=split_by_bone,
                material_overrides=part.material_overrides,
            )
            for mesh, mobj in part_built:
                result.meshes.append(mesh)
                if mobj is not None:
                    result.objects.append(mobj)
        return result

    for sec in sections:
        if sec.typeid == 12:
            sec_name = f"{basename}_{sec.index}"
            arm_obj = None
            if import_skeleton and sec.subtypeid == 26:
                segs = read_segments_from_mesh_header(Reference(sections, sec, 0))
                if segs:
                    arm_obj = build_armature(
                        context, f"{sec_name}_Armature", segs, scale=scale
                    )
                    if arm_obj is not None:
                        result.armatures.append(arm_obj)
                        result.objects.append(arm_obj)

            built = load_rendermesh_section(
                context,
                sections,
                sec,
                sec_name,
                mat_reg,
                instantiate=True,
                armature_object=arm_obj,
                scale=scale,
                import_lods=import_lods,
            split_by_bone=split_by_bone,
            )
            for mesh, mobj in built:
                result.meshes.append(mesh)
                if mobj is not None:
                    result.objects.append(mobj)
    return result
