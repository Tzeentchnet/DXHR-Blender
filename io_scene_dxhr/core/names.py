"""Asset names for the Director's Cut, from the bundled .ids name lists.

DRMs store only numeric IDs. The lists in data/*_names_dc.tsv.gz (built by
docs/build_name_lists.py) map animation, texture and bone IDs to the game's
source names. Each lookup returns None when an ID is not listed or the list
file is missing, so callers keep their numeric fallback names.
"""

from __future__ import annotations

import gzip
from pathlib import Path

_DATA = Path(__file__).resolve().parent.parent / "data"
_TABLES: dict[str, dict[int, tuple[str, str]]] = {}


def _table(kind: str) -> dict[int, tuple[str, str]]:
    table = _TABLES.get(kind)
    if table is None:
        table = {}
        path = _DATA / f"{kind}_names_dc.tsv.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    num, short, full = line.rstrip("\n").split("\t", 2)
                    table[int(num)] = (short, full)
        _TABLES[kind] = table
    return table


def _get(kind: str, ident: int, field: int) -> str | None:
    entry = _table(kind).get(ident)
    return entry[field] if entry else None


def anim_name(anim_id: int) -> str | None:
    """Short unique clip name, e.g. ``aug_doublekill_back_a_npc1``."""
    return _get("anim", anim_id, 0)


def anim_path(anim_id: int) -> str | None:
    """Full source path the clip was exported from."""
    return _get("anim", anim_id, 1)


def texture_name(tex_id: int) -> str | None:
    """Short unique texture name, e.g. ``adam_jensen_trenchcoat_d``."""
    return _get("texture", tex_id, 0)


def texture_path(tex_id: int) -> str | None:
    return _get("texture", tex_id, 1)


def bone_name(bone_id: int) -> str | None:
    """Skeleton joint name, e.g. ``l_hipjoint``."""
    return _get("bone", bone_id, 0)
