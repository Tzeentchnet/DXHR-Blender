"""Build io_scene_dxhr/data/drm_index_dc.txt.gz from a DXHR install.

Reads every .drm in the bundled filelist from BIGFILE.000..NNN (or an unpacked
directory), inspects only the DRM header and section table, and writes one
line per DRM: ``<flags>\\t<path>``.

Flags (any combination, empty when nothing is importable):
    M  contains RenderMesh sections (typeid 12)
    A  contains Animation sections (typeid 2)
    L  level unit: root section is Generic (typeid 0) and the DRM carries the
       unit DTPData block (typeid 7 / subtype 16). Scenario overlays
       (``s_*``) and ``*_database`` DRMs share that layout and are excluded.

Usage (from the repository root, Python 3.11+):
    python docs/build_drm_index.py "D:\\Games\\Deus Ex Human Revolution Director's Cut"
"""

from __future__ import annotations

import gzip
import struct
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
pkg = types.ModuleType("io_scene_dxhr")
pkg.__path__ = [str(ROOT / "io_scene_dxhr")]
sys.modules["io_scene_dxhr"] = pkg

from io_scene_dxhr.core.bigfile import open_game_filesystem  # noqa: E402
from io_scene_dxhr.core.drm import cdrm, load_bundled_filelist  # noqa: E402

_HDR = struct.Struct("<8I")
_SEC = struct.Struct("<IBBHIII")


def classify(data: bytes, path: str) -> str:
    d = cdrm(data)
    version, _dds, _ods, _u0c, _u10, _flags, count, root = _HDR.unpack_from(d, 0)
    if version not in (19, 21):
        return ""
    has_mesh = has_anim = has_unit_dtp = False
    root_type = None
    for i in range(count):
        _size, typeid, _u5, _u6, reloc_flags, _sid, _lang = _SEC.unpack_from(d, 32 + 20 * i)
        subtype = (reloc_flags >> 1) & 0x7F
        if typeid == 12:
            has_mesh = True
        elif typeid == 2:
            has_anim = True
        elif typeid == 7 and subtype == 16:
            has_unit_dtp = True
        if i == root:
            root_type = typeid

    stem = path.lower().rsplit("\\", 1)[-1].removesuffix(".drm")
    is_level = (
        has_unit_dtp
        and root_type == 0
        and path.lower().count("\\") == 1  # directly under pc-w\
        and not stem.startswith("s_")
        and not stem.endswith("_database")
    )
    return ("L" if is_level else "") + ("M" if has_mesh else "") + ("A" if has_anim else "")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    fs = open_game_filesystem(sys.argv[1])
    paths = [p for p in load_bundled_filelist() if p.lower().endswith(".drm")]
    lines: list[str] = []
    missing = 0
    for p in paths:
        raw = fs.get(p)
        if raw is None:
            missing += 1
            continue
        try:
            flags = classify(raw, p)
        except (ValueError, struct.error):
            flags = ""
        lines.append(f"{flags}\t{p}")

    out = ROOT / "io_scene_dxhr" / "data" / "drm_index_dc.txt.gz"
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
        f.write("\n".join(lines) + "\n")

    counts = {k: sum(1 for ln in lines if k in ln.split("\t")[0]) for k in "LMA"}
    empty = sum(1 for ln in lines if ln.startswith("\t"))
    print(f"Wrote {len(lines)} entries to {out} ({missing} missing in archive)")
    print(f"levels={counts['L']} mesh={counts['M']} anim={counts['A']} nothing-importable={empty}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
