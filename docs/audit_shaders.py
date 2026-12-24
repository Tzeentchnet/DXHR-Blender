#!/usr/bin/env python3
"""Pure-Python (bpy-free) DXHR DX11 ShaderLib & MaterialBlob audit tool.

Usage examples:
    python docs/audit_shaders.py "C:\\path\\to\\DXHR" "pc-w\\det_adam_apt_a.drm"
    python docs/audit_shaders.py "C:\\path\\to\\DXHR" "pc-w\\det_adam_apt_a.drm" --mat 0x007e --mat 0x06fc
    python docs/audit_shaders.py "C:\\path\\to\\DXHR" "pc-w\\det_adam_apt_a.drm" --family wetroad_v3
    python docs/audit_shaders.py "C:\\path\\to\\DXHR" "pc-w\\jensen_trenchcoat.drm" --no-traverse --dump-unmapped
"""

from __future__ import annotations

import argparse
import collections
import os
import struct
import sys
import time
import types
from pathlib import Path


def _install_addon_shim() -> None:
    """Allow importing io_scene_dxhr.core.* and shader_analysis without Blender's bpy."""
    if "io_scene_dxhr" in sys.modules:
        return
    repo_root = Path(__file__).resolve().parent.parent
    pkg_dir = repo_root / "io_scene_dxhr"
    pkg = types.ModuleType("io_scene_dxhr")
    pkg.__path__ = [str(pkg_dir)]
    sys.modules["io_scene_dxhr"] = pkg


_install_addon_shim()

from io_scene_dxhr.core.drm import DRMDatabase, Reference  # noqa: E402
from io_scene_dxhr.core.dxbc import (  # noqa: E402
    SRV_DIM_TEXTURECUBE,
    extract_dxbc_from_shaderlib,
    parse_dxbc,
)
from io_scene_dxhr.importers.shader_analysis import (  # noqa: E402
    TexBinding,
    analyze_pixel_shader,
    unpack_cb_rows,
)

_PCD9_STRUCT = struct.Struct("<LLLLHHHBBHB")
_NON_GEOM_EXACT = {"shadowmesh", "volspheremt", "vollight", "postprocess", "fxaaconsole", "3lcc_sat_vignette"}


def _classify_blend_state(blend_c: int) -> str:
    blend_enable = bool(blend_c & 1)
    src_blend = (blend_c >> 4) & 0xF
    dst_blend = (blend_c >> 8) & 0xF
    if not blend_enable:
        if (blend_c & 0x07000000) != 0x07000000:
            return "ALPHA_TEST"
        return "OPAQUE"
    if (src_blend == 0 and dst_blend == 2) or (src_blend == 6 and dst_blend == 4):
        return "MODULATE"
    if dst_blend == 1:
        return "ADDITIVE"
    return "ALPHA_BLEND"


def _shader_family(drm_name: str) -> str:
    if not drm_name:
        return "<unknown>"
    base = drm_name.replace("\\", "/").rsplit("/", 1)[-1]
    if base.endswith("_dx11.drm"):
        base = base[:-9]
    parts = base.rsplit("_", 1)
    if len(parts) == 2 and len(parts[1]) == 16:
        return parts[0]
    return base


def _is_non_geometry_family(fam: str) -> bool:
    return fam.startswith(("deferred", "cc_", "depthblur", "mediumblur", "maxblur")) or fam in _NON_GEOM_EXACT


def _traverse_unit_dependencies(db: DRMDatabase, unit_drm: str) -> None:
    """Mirror importers/levels.py traversal for streamgroups, IMFs, and Intro objects."""
    secs, unit_idx, _extra = db.load(unit_drm, load_dependencies=True)
    if secs is None or unit_idx is None or unit_idx == 0xFFFFFFFF or unit_idx >= len(secs):
        return
    unit_ref = Reference(secs, secs[unit_idx], 0)

    sub50 = unit_ref.deref(0x50)
    if isinstance(sub50, Reference):
        s0, sc = sub50.deref(0x00), sub50.deref(0x0C)
        if isinstance(s0, Reference) and isinstance(sc, Reference):
            sg_count = s0.u32(0x0C)
            for i in range(sg_count):
                sp = sc.add(i * 0x14).deref(0x0C)
                if isinstance(sp, Reference):
                    sg_name = sp.cstr().lower()
                    if sg_name:
                        db.load(f"pc-w\\streamgroups\\{sg_name}.drm", load_dependencies=True)

    sub30 = unit_ref.deref(0x30)
    if isinstance(sub30, Reference):
        ir = sub30.deref(0xA8)
        if isinstance(ir, Reference):
            imf_count = sub30.u32(0xA4)
            for i in range(imf_count):
                fr = ir.deref(i * 0x90 + 0x4C)
                if isinstance(fr, Reference):
                    fname = fr.cstr()
                    if fname:
                        db.load(fname, load_dependencies=True)

        oa = sub30.deref(0x18)
        objlist = db.get_object_list()
        if isinstance(oa, Reference):
            obj_count = sub30.u32(0x14)
            for i in range(obj_count):
                off = oa.offset + i * 0x70
                if off + 0x36 > len(oa.section.payload):
                    break
                obj_idx = struct.unpack_from("<H", oa.section.payload, off + 0x30)[0]
                obj_name = objlist.get(obj_idx)
                if obj_name:
                    db.load(f"pc-w\\{obj_name}.drm", load_dependencies=True)


def _parse_int_id(val: str) -> int:
    return int(val, 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit DXHR DX11 ShaderLibs and MaterialBlobs in pure Python (no Blender required)."
    )
    parser.add_argument("game_dir", help="DXHR directory containing BIGFILE.000 or unpacked pc-w/")
    parser.add_argument("drm_path", help="Target DRM path inside archive (e.g. pc-w\\det_adam_apt_a.drm)")
    parser.add_argument(
        "--no-traverse",
        action="store_true",
        help="Do not traverse unit streamgroups, IMFs, or Intro objects (only direct DRM dependencies).",
    )
    parser.add_argument(
        "--family",
        default="",
        help="Print per-material details matching this shader family substring.",
    )
    parser.add_argument(
        "--mat",
        action="append",
        default=[],
        help="Inspect specific material section ID(s) in hex or dec (e.g. --mat 0x007e). Repeatable.",
    )
    parser.add_argument(
        "--show-empty",
        action="store_true",
        help="List materials whose analyzed base_color, emission, reflection, and alpha are all None.",
    )
    parser.add_argument(
        "--dump-unmapped",
        action="store_true",
        help="Scan all parsed PS/VS DXBC programs for unmapped opcodes (op_NNN).",
    )
    args = parser.parse_args(argv)

    mat_filter = {_parse_int_id(m) for m in args.mat}
    fam_filter = args.family.strip().lower()

    t0 = time.perf_counter()
    db = DRMDatabase(args.game_dir)
    if db.load(args.drm_path, load_dependencies=True)[0] is None:
        print(f"Could not load DRM: {args.drm_path}", file=sys.stderr)
        return 1
    if not args.no_traverse:
        _traverse_unit_dependencies(db, args.drm_path)

    # Index PCD9 texture headers and parsed ShaderLib DXBC programs
    tex_meta: dict[int, tuple[int, int, int, int, int]] = {}
    shlibs: dict[int, tuple[object, str]] = {}
    dxbc_extract_fail = 0
    dxbc_parse_fail = 0
    unmapped_ops: dict[int, list[str]] = collections.defaultdict(list)

    for (tid, sid), (drm_id, sidx) in db.index.items():
        sec = db.load_single(drm_id, sidx)
        if sec is None:
            continue
        if tid == 5 and len(sec.payload) >= 28 and sec.payload[:4] == b"PCD9":
            _m, fmt, _ld, _uc, w, h, _d, _u16, _mips, flags, tcls = _PCD9_STRUCT.unpack_from(
                sec.payload, 0
            )
            tex_meta[sid] = (fmt, tcls, w, h, flags & 7)
        elif tid == 9:
            sh_name = db.shaderlib_names.get(sid, drm_id)
            extracted = extract_dxbc_from_shaderlib(sec.payload)
            if extracted is None:
                dxbc_extract_fail += 1
                continue
            prog = parse_dxbc(extracted[1])
            if prog is None:
                dxbc_parse_fail += 1
                continue
            shlibs[sid] = (prog, sh_name)
            if args.dump_unmapped:
                for ins in prog.insns:
                    if ins.opname.startswith("op_"):
                        unmapped_ops[ins.opcode].append(f"0x{sid:04x} ({_shader_family(sh_name)})")

    total_mats = 0
    no_sub38 = 0
    missing_ps = 0
    geom_ok = 0
    geom_fail = 0
    non_geom = 0
    blend_counts: collections.Counter[str] = collections.Counter()
    fam_counts: collections.Counter[str] = collections.Counter()
    uv2_count = 0
    color_count = 0
    glass_count = 0
    normal_count = 0
    empty_mats: list[tuple[int, str, str]] = []

    for (tid, sid), (drm_id, sidx) in sorted(db.index.items(), key=lambda item: item[0][1]):
        if tid != 10:
            continue
        sec = db.load_single(drm_id, sidx)
        if sec is None or (sec.language >> 30) == 1:
            continue
        total_mats += 1

        drm_secs, _, _ = db.load(drm_id, load_dependencies=False)
        mat_ref = Reference(drm_secs, sec, 0)
        blend_c = mat_ref.u32(0x0C)
        blend_mode = _classify_blend_state(blend_c)
        blend_counts[blend_mode] += 1

        sub = mat_ref.deref(0x4C + 4 * 3) or mat_ref.deref(0x4C + 4 * 8)
        if not isinstance(sub, Reference):
            no_sub38 += 1
            continue

        ps_ref = sub.deref(0x00)
        vs_ref = sub.deref(0x04)
        ps_id = ps_ref.get_id() if ps_ref is not None else None
        vs_id = vs_ref.get_id() if vs_ref is not None else None
        if ps_id is None or ps_id not in shlibs:
            missing_ps += 1
            continue

        ps_prog, ps_name = shlibs[ps_id]
        vs_prog = shlibs[vs_id][0] if (vs_id is not None and vs_id in shlibs) else None
        fam = _shader_family(ps_name)
        fam_counts[fam] += 1

        end_a = sub.u8(0x16)
        beg_b = sub.u8(0x17)
        cnt_b = sub.u8(0x15)
        t_base = sub.deref(0x18)
        bindings: dict[int, TexBinding] = {}
        tex_debug: list[str] = []
        if isinstance(t_base, Reference):
            tot = min(max(end_a, beg_b + cnt_b), 16)
            for ri in range(tot):
                base = ri * 16
                if t_base.offset + base + 16 > len(t_base.section.payload):
                    break
                tr = t_base.deref(base)
                tex_id = tr.get_id() if tr is not None else t_base.u32(base)
                fb = t_base.u8(base + 0x0C)
                slot = t_base.u8(base + 0x0D)
                if ri < end_a:
                    meta = tex_meta.get(tex_id)
                    tcls = meta[1] if meta is not None else (fb >> 5)
                    wflags = meta[4] if meta is not None else 7
                    rdef = ps_prog.rdef_textures.get(slot)
                    is_cube = (tcls == 3) or (rdef is not None and rdef[1] == SRV_DIM_TEXTURECUBE)
                    bindings[slot] = TexBinding("local", tex_id, wflags, is_cube, tcls == 4)
                    dim_s = f"{meta[2]}x{meta[3]}" if meta else "?"
                    tex_debug.append(f"t{slot}=local:0x{tex_id:04x}({dim_s},cls={tcls},wrap={wflags})")
                elif ri < beg_b:
                    fi = fb & 0x1F
                    bindings[slot] = TexBinding("global", fi)
                    tex_debug.append(f"t{slot}=global:fi={fi}")
                else:
                    fi = fb & 0x1F
                    bindings[slot] = TexBinding("instance", fi)
                    tex_debug.append(f"t{slot}=inst:fi={fi}(fallback=0x{tex_id:04x})")

        ps_cb_ref = sub.deref(0x20)
        ps_cb_sz = sub.u32(0x1C) * 16
        ps_cb = (
            ps_cb_ref.section.payload[ps_cb_ref.offset : ps_cb_ref.offset + ps_cb_sz]
            if isinstance(ps_cb_ref, Reference) and ps_cb_sz > 0
            else b""
        )
        vs_cb_ref = sub.deref(0x30)
        vs_cb_sz = sub.u32(0x2C) * 16
        vs_cb = (
            vs_cb_ref.section.payload[vs_cb_ref.offset : vs_cb_ref.offset + vs_cb_sz]
            if isinstance(vs_cb_ref, Reference) and vs_cb_sz > 0
            else b""
        )

        analyzed = analyze_pixel_shader(
            ps_prog=ps_prog,
            vs_prog=vs_prog,
            tex_bindings=bindings,
            ps_cb_data=ps_cb,
            ps_first_row=sub.u8(0x34),
            ps_num_rows=sub.u8(0x35),
            vs_cb_data=vs_cb,
            vs_first_row=sub.u8(0x36),
            vs_num_rows=sub.u8(0x37),
        )

        is_non_geom = _is_non_geometry_family(fam)
        if analyzed is None:
            if is_non_geom:
                non_geom += 1
            else:
                geom_fail += 1
            continue

        if is_non_geom:
            non_geom += 1
        else:
            geom_ok += 1
            if analyzed.uses_uv2:
                uv2_count += 1
            if analyzed.uses_color:
                color_count += 1
            if analyzed.is_glass:
                glass_count += 1
            if analyzed.normal is not None:
                normal_count += 1
            if (
                analyzed.base_color is None
                and analyzed.emission is None
                and analyzed.reflection_weight is None
                and analyzed.alpha is None
            ):
                empty_mats.append((sid, fam, drm_id))

        if sid in mat_filter or (fam_filter and fam_filter in fam.lower()):
            print(f"\n[MAT 0x{sid:04x}] family={fam} blend={blend_mode}(0x{blend_c:08x}) drm={drm_id}")
            print(
                f"  PS=0x{ps_id:04x} VS={f'0x{vs_id:04x}' if vs_id is not None else 'None'} "
                f"endA={end_a} begB={beg_b} cntB={cnt_b} psRows={sub.u32(0x1C)} vsRows={sub.u32(0x2C)}"
            )
            if tex_debug:
                print("  Textures:", ", ".join(tex_debug))
            for r_idx, row in enumerate(unpack_cb_rows(ps_cb)):
                print(f"  ps_cb3[{r_idx}] = ({row[0]:.4g}, {row[1]:.4g}, {row[2]:.4g}, {row[3]:.4g})")
            print(
                f"  Analyzed: base={analyzed.base_color is not None}, emit={analyzed.emission is not None}, "
                f"spec={analyzed.specular_tint is not None}(p={analyzed.specular_power:.1f}), "
                f"refl={analyzed.reflection_weight is not None}, norm={analyzed.normal is not None}, "
                f"alpha={analyzed.alpha is not None}, uv2={analyzed.uses_uv2}, col={analyzed.uses_color}, "
                f"glass={analyzed.is_glass}, unlit={analyzed.is_unlit}, glight={analyzed.uses_global_light}"
            )

    elapsed = time.perf_counter() - t0
    print("\n=== DXHR Pure-Python Shader Audit ===")
    print(f"DRM: {args.drm_path}  (elapsed: {elapsed:.2f}s)")
    print(f"Indexed DRMs: {len(db.drm_cache)}  |  PCD9 Textures: {len(tex_meta)}  |  DX11 ShaderLibs: {len(shlibs)}")
    print(f"DXBC Failures: extract={dxbc_extract_fail}, parse={dxbc_parse_fail}")
    print(
        f"Materials (DX11): {total_mats} total  |  {geom_ok} geom analyzed, "
        f"{geom_fail} geom failed, {non_geom} non-geom, {no_sub38} no-submat3/8, {missing_ps} missing-ps"
    )
    print(f"Features (geom): normal={normal_count}, uv2={uv2_count}, color={color_count}, glass={glass_count}")
    print(f"Blend modes: {dict(blend_counts)}")
    print(f"Top families: {fam_counts.most_common(15)}")
    print(f"Empty geometry outputs: {len(empty_mats)}")
    if args.show_empty and empty_mats:
        for sid, fam, drm_id in empty_mats:
            print(f"  empty: 0x{sid:04x} ({fam}) in {drm_id}")
    if args.dump_unmapped:
        if unmapped_ops:
            print("Unmapped DXBC opcodes:")
            for op, sites in sorted(unmapped_ops.items()):
                print(f"  op_{op}: {len(sites)} occurrences (sample: {sites[:5]})")
        else:
            print("Unmapped DXBC opcodes: none")

    return 0 if (dxbc_parse_fail == 0 and geom_fail == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
