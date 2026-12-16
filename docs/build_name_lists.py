"""Build the bundled asset name lists in io_scene_dxhr/data/ from DXHR .ids dumps.

DRMs store only numeric IDs. The game's ``.ids`` lists map those IDs to source
paths. The lists that match the PC Director's Cut come from the PS3 Director's
Cut CACHE archive (``animlist.ids``, ``textures.ids``, ``boneid.ids`` dumped as
``animlist_dc.txt``, ``textures_dc.txt``, ``boneid_dc.txt``; thanks to
zemmyang, issue #1). The PC ``pc-dev\\*.ids`` are from a Missing Link build and
do not match.

Usage:  python docs/build_name_lists.py <folder with the *_dc.txt dumps>

Each dump is ``<header>`` then ``<id>,<path>`` lines. Each output line is
``<id>\\t<short name>\\t<path>``. The short name is the file name plus as many
parent folders as it takes to be unique within the list.
"""

from __future__ import annotations

import collections
import gzip
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "io_scene_dxhr" / "data"

# <mode>_<fps>_?_?_<start>_<end>_?_? suffix of animation source names
_ANIM_SUFFIX = re.compile(
    r"_(?:free|none|linear2)_\d+_-?\d+_-?\d+_(-?\d+)_(-?\d+)_-?\d+_-?\d+$"
)
# Folders that only add length to a short name
_NOISE_DIRS = {"ani", "animation", "game", "art", "textures", "texture"}


def _read_dump(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    with open(path, encoding="latin-1") as f:
        next(f, None)  # "<columns>,<count>" header
        for line in f:
            num, sep, name = line.rstrip("\r\n").partition(",")
            if sep and num.strip().isdigit() and name.strip():
                out[int(num)] = name.strip()
    return out


def _strip_root(path: str) -> list[str]:
    parts = [p for p in path.replace("/", "\\").split("\\") if p]
    if parts and parts[0].endswith(":"):  # d:\dx3dlc\...
        parts = parts[2:]
    return parts


def _anim_parts(path: str) -> list[str]:
    parts = _strip_root(path)
    base = parts[-1]
    m = _ANIM_SUFFIX.search(base)
    if m:
        start, end = m.group(1), m.group(2)
        base = base[: m.start()]
        if (start, end) != ("0", "0"):
            # Several clips cut from one source file: keep the frame range
            base += f"_{start}-{'end' if end == '0' else end}"
    return [p for p in parts[:-1] if p not in _NOISE_DIRS] + [base]


def _texture_parts(path: str) -> list[str]:
    parts = _strip_root(path)
    base, sep, kind = parts[-1].partition("|")
    if sep and kind and not base.endswith("_" + kind):
        base = f"{base}_{kind}"  # metal_border|normals -> metal_border_normals
    return [p for p in parts[:-1] if p not in _NOISE_DIRS] + [base]


def _unique_short_names(items: dict[int, list[str]]) -> dict[int, str]:
    depth = dict.fromkeys(items, 1)
    while True:
        names = {i: "/".join(items[i][-depth[i]:]) for i in items}
        counts = collections.Counter(names.values())
        grew = False
        for i, n in names.items():
            if counts[n] > 1 and depth[i] < len(items[i]):
                depth[i] += 1
                grew = True
        if not grew:
            break
    counts = collections.Counter(names.values())
    return {i: n if counts[n] == 1 else f"{n}_{i:04x}" for i, n in names.items()}


def _write(out_name: str, full: dict[int, str], short: dict[int, str]) -> None:
    out = DATA / out_name
    with gzip.open(out, "wt", encoding="utf-8", newline="\n") as f:
        for i in sorted(full):
            f.write(f"{i}\t{short[i]}\t{full[i]}\n")
    print(f"{out.relative_to(ROOT)}: {len(full)} names")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])

    anims = _read_dump(src / "animlist_dc.txt")
    _write("anim_names_dc.tsv.gz", anims,
           _unique_short_names({i: _anim_parts(p) for i, p in anims.items()}))

    textures = _read_dump(src / "textures_dc.txt")
    _write("texture_names_dc.tsv.gz", textures,
           _unique_short_names({i: _texture_parts(p) for i, p in textures.items()}))

    bones = _read_dump(src / "boneid_dc.txt")
    _write("bone_names_dc.tsv.gz", bones,
           _unique_short_names({i: [p] for i, p in bones.items()}))


if __name__ == "__main__":
    main()
