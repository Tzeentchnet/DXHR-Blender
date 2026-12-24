"""CDRM decompression, DRM v19/v21 section parser, relocation resolver, and DB."""

from __future__ import annotations

import gzip
import os
import struct
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bigfile import BigFile, UnpackedGame, normalize_game_path, open_game_filesystem

CONTENT_TYPE_NAMES = {
    0: "Generic",
    1: "Empty",
    2: "Animation",
    5: "RenderResource",
    6: "FMODSoundBank",
    7: "DTPData",
    8: "Script",
    9: "ShaderLib",
    10: "Material",
    11: "Object",
    12: "RenderMesh",
    13: "CollisionMesh",
    14: "StreamGroupList",
    15: "AnyType",
}

_HEADER_STRUCT = struct.Struct("<IIIIIIII")
_SECTION_STRUCT = struct.Struct("<IBBHIII")
_RELOC_HDR_STRUCT = struct.Struct("<IIIII")
_U32_STRUCT = struct.Struct("<I")


def _align16(v: int) -> int:
    return (v + 15) & ~15


@dataclass
class Section:
    s_id: int
    index: int
    typeid: int
    subtypeid: int
    language: int
    unk5: int
    unk6: int
    fixup: bytes
    payload: bytes
    fixupinfo: dict[int, tuple[int, Any, int]] = field(default_factory=dict)

    def __repr__(self) -> str:
        tname = CONTENT_TYPE_NAMES.get(self.typeid, f"Type{self.typeid}")
        return f"<Section #{self.index} {tname}({self.typeid}/{self.subtypeid}) id=0x{self.s_id:04x} len={len(self.payload)}>"


@dataclass
class DRMExtraData:
    obj_dependency_list: bytes
    drm_dependency_list: bytes
    unknown0C: int
    unknown10: int
    flags: int

    def iter_drm_dependencies(self) -> list[str]:
        if not self.drm_dependency_list:
            return []
        return [
            item.decode("ascii", errors="ignore")
            for item in self.drm_dependency_list.split(b"\x00")
            if item
        ]

    def iter_obj_dependencies(self) -> list[str]:
        if not self.obj_dependency_list:
            return []
        return [
            item.decode("ascii", errors="ignore")
            for item in self.obj_dependency_list.split(b"\x00")
            if item
        ]


class MissingReference:
    def __init__(self, key: tuple[int, int]):
        self.key = key

    def get_id(self) -> int:
        return self.key[1]

    def __repr__(self) -> str:
        return f"<MissingReference type={self.key[0]} id=0x{self.key[1]:04x}>"


class Reference:
    """Pointer-like reference into a DRM section payload with relocation deref."""

    __slots__ = ("sections", "section", "offset")

    def __init__(self, sections: Any, section: Section, offset: int = 0):
        self.sections = sections
        self.section = section
        self.offset = offset

    def get_id(self) -> int:
        return self.section.s_id

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Reference)
            and self.section is other.section
            and self.offset == other.offset
        )

    def __hash__(self) -> int:
        return hash((id(self.section), self.offset))

    def __str__(self) -> str:
        return f"#{self.section.s_id:04x}:{self.offset:x}"

    def __repr__(self) -> str:
        return f"<Reference #{self.section.s_id:04x}:{self.offset:x}>"

    def add(self, offset: int = 0) -> Reference:
        return Reference(self.sections, self.section, self.offset + offset)

    def deref(self, offset: int = 0) -> Reference | MissingReference | None:
        target_site = self.offset + offset
        reloc = self.section.fixupinfo.get(target_site)
        if reloc is None:
            return None

        _kind, target, target_offset = reloc
        if isinstance(self.sections, list):
            if isinstance(target, tuple):
                return MissingReference(target)
            section = self.sections[target]
            return Reference(self.sections, section, target_offset)

        resolved = self.sections.get(target)
        if resolved is None:
            if isinstance(target, tuple):
                return MissingReference(target)
            return None
        sections_obj, section = resolved
        return Reference(sections_obj, section, target_offset)

    def access(self, unpack_from, offset: int = 0):
        return unpack_from(self.section.payload, self.offset + offset)

    def u32(self, offset: int = 0) -> int:
        return struct.unpack_from("<I", self.section.payload, self.offset + offset)[0]

    def i32(self, offset: int = 0) -> int:
        return struct.unpack_from("<i", self.section.payload, self.offset + offset)[0]

    def u16(self, offset: int = 0) -> int:
        return struct.unpack_from("<H", self.section.payload, self.offset + offset)[0]

    def i16(self, offset: int = 0) -> int:
        return struct.unpack_from("<h", self.section.payload, self.offset + offset)[0]

    def u8(self, offset: int = 0) -> int:
        return self.section.payload[self.offset + offset]

    def f32(self, offset: int = 0) -> float:
        return struct.unpack_from("<f", self.section.payload, self.offset + offset)[0]

    def access_null_terminated(self, offset: int = 0) -> bytes:
        start = self.offset + offset
        payload = self.section.payload
        zero = payload.find(b"\x00", start)
        if zero == -1:
            return payload[start:]
        return payload[start:zero]

    def cstr(self, offset: int = 0) -> str:
        return self.access_null_terminated(offset).decode("ascii", errors="replace")

    def valid(self) -> bool:
        return 0 <= self.offset < len(self.section.payload)


# zlib releases the GIL, but handing over a small chunk costs more than inflating it.
_THREADED_CHUNK_SIZE = 32 * 1024
_inflate_pool: ThreadPoolExecutor | None = None


def _inflate_async(chunk: bytes) -> Future[bytes]:
    global _inflate_pool
    if _inflate_pool is None:
        _inflate_pool = ThreadPoolExecutor(4, thread_name_prefix="dxhr_inflate")
    return _inflate_pool.submit(zlib.decompress, chunk)


def cdrm(data: bytes) -> bytes:
    """Decompress a CDRM container if present."""
    if len(data) < 16:
        return data
    magic, _version, count, _padding = struct.unpack_from("<IIII", data, 0)
    if magic != 0x4D524443:
        return data

    cursor = _align16(16 + count * 8)
    chunks: list[tuple[bytes | Future[bytes], int]] = []
    for info, packed_size in struct.iter_unpack("<II", data[16 : 16 + 8 * count]):
        unpacked_size = info >> 8
        dtype = info & 0xFF
        chunk = data[cursor : cursor + packed_size]
        cursor += (packed_size + 0xF) & ~0xF
        if dtype == 2:
            threaded = unpacked_size >= _THREADED_CHUNK_SIZE
            chunk = _inflate_async(chunk) if threaded else zlib.decompress(chunk)
        elif dtype != 1:
            raise ValueError(f"Unsupported CDRM compression type: {dtype}")
        chunks.append((chunk, unpacked_size))

    outparts: list[bytes] = []
    for chunk, unpacked_size in chunks:
        if isinstance(chunk, Future):
            chunk = chunk.result()
        if len(chunk) != unpacked_size:
            raise ValueError(
                f"CDRM unpacked size mismatch: got {len(chunk)}, expected {unpacked_size}"
            )
        outparts.append(chunk)
        pad = (16 - len(chunk)) & 0xF
        if pad:
            outparts.append(b"\x00" * pad)
    return b"".join(outparts)


def read_drm_dependencies_fast(data: bytes) -> list[str]:
    """Read a DRM's dependency string table by decompressing only the header chunks."""
    if not data or len(data) < 32:
        return []

    if data[:4] == b"CDRM":
        magic, _version, count, _padding = struct.unpack_from("<IIII", data, 0)
        if magic != 0x4D524443 or count == 0:
            return []
        cursor = _align16(16 + count * 8)
        buf = bytearray()
        header_parsed = False
        dep_start = 0
        dep_end = 0
        for idx in range(count):
            desc_off = 16 + idx * 8
            if desc_off + 8 > len(data):
                break
            info, packed_size = struct.unpack_from("<II", data, desc_off)
            unpacked_size = info >> 8
            dtype = info & 0xFF
            chunk = data[cursor : cursor + packed_size]
            if dtype == 1:
                pass
            elif dtype == 2:
                chunk = zlib.decompress(chunk)
            else:
                return []
            if len(chunk) != unpacked_size:
                return []
            buf.extend(chunk)
            pad = (16 - len(chunk)) & 0xF
            if pad:
                buf.extend(b"\x00" * pad)
            cursor += (packed_size + 0xF) & ~0xF

            if not header_parsed and len(buf) >= 32:
                version, drm_dep_size, obj_dep_size, _u0c, _u10, _flg, section_count, _root = (
                    _HEADER_STRUCT.unpack_from(buf, 0)
                )
                if version not in (19, 21) or drm_dep_size == 0:
                    return []
                dep_start = 32 + section_count * 20 + obj_dep_size
                dep_end = dep_start + drm_dep_size
                header_parsed = True
            if header_parsed and len(buf) >= dep_end:
                break

        if not header_parsed or len(buf) < dep_end:
            return []
        dep_bytes = bytes(buf[dep_start:dep_end])
    else:
        version, drm_dep_size, obj_dep_size, _u0c, _u10, _flg, section_count, _root = (
            _HEADER_STRUCT.unpack_from(data, 0)
        )
        if version not in (19, 21) or drm_dep_size == 0:
            return []
        dep_start = 32 + section_count * 20 + obj_dep_size
        dep_end = dep_start + drm_dep_size
        if dep_end > len(data):
            return []
        dep_bytes = data[dep_start:dep_end]

    return [
        item.decode("ascii", errors="ignore")
        for item in dep_bytes.split(b"\x00")
        if item
    ]


def read_reloc(
    data: bytes,
    ty_id_to_index: dict[tuple[int, int], int],
    current_section_index: int,
    current_section_payload: bytes,
) -> dict[int, tuple[int, Any, int]]:
    """Decode DRM section relocation table."""
    if not data:
        return {}

    relocs: dict[int, tuple[int, Any, int]] = {}
    f0, f1, f2, _f3, f4 = _RELOC_HDR_STRUCT.unpack_from(data, 0)
    c = 20

    for (value,) in struct.iter_unpack("<Q", data[c : c + 8 * f0]):
        patchsite = value & 0xFFFFFFFF
        targetoff = (value >> 32) & 0xFFFFFFFF
        relocs[patchsite] = (0, current_section_index, targetoff)
        c += 8

    for (value,) in struct.iter_unpack("<Q", data[c : c + 8 * f1]):
        targetidx = value & 0x3FFF
        patchsite = (value & 0x0000003FFFFFC000) >> 12
        targetoff = (value & 0xFFFFFFC000000000) >> 38
        relocs[patchsite] = (1, targetidx, targetoff)
        c += 8

    unpack_u32 = _U32_STRUCT.unpack_from
    for (value,) in struct.iter_unpack("<I", data[c : c + 4 * f2]):
        patchsite = (value & 0x01FFFFFF) * 4
        targetty = value >> 25
        targetid = unpack_u32(current_section_payload, patchsite)[0]
        key = (targetty, targetid)
        relocs[patchsite] = (2, ty_id_to_index.get(key, key), 0)
        c += 4

    for (value,) in struct.iter_unpack("<I", data[c : c + 4 * f4]):
        patchsite = (value & 0x01FFFFFF) * 4
        targetty = value >> 25
        targetid = unpack_u32(current_section_payload, patchsite)[0]
        key = (targetty, targetid)
        relocs[patchsite] = (4, ty_id_to_index.get(key, key), 0)
        c += 4

    return relocs


def read_drm(
    data: bytes, *, specmask: int = 0xBFFF0001
) -> tuple[list[Section] | None, int | None, DRMExtraData | None]:
    """Parse a decompressed DRM v19/v21 buffer into Sections."""
    if not data or len(data) < 32:
        return None, None, None
    if data[:4] == b"CDRM":
        data = cdrm(data)

    (
        version,
        drm_dep_size,
        obj_dep_size,
        unknown0C,
        unknown10,
        flags,
        section_count,
        root_section,
    ) = _HEADER_STRUCT.unpack_from(data, 0)

    if version not in (19, 21):
        return None, None, None

    sec_table_end = 32 + section_count * 20
    obj_dep_list = data[sec_table_end : sec_table_end + obj_dep_size]
    drm_dep_start = sec_table_end + obj_dep_size
    drm_dep_list = data[drm_dep_start : drm_dep_start + drm_dep_size]
    cursor = _align16(drm_dep_start + drm_dep_size)

    raw_headers = list(_SECTION_STRUCT.iter_unpack(data[32:sec_table_end]))
    ty_id_to_index: dict[tuple[int, int], int] = {}
    for i, (
        _payload_size,
        typeid,
        _unk5,
        _unk6,
        _reloc_and_flags,
        s_id,
        language,
    ) in enumerate(raw_headers):
        ty_id_to_index.setdefault((typeid, s_id), i)

    sections: list[Section] = []
    for i, (
        payload_size,
        typeid,
        unk5,
        unk6,
        reloc_size_and_flags,
        s_id,
        language,
    ) in enumerate(raw_headers):
        subtypeid = (reloc_size_and_flags >> 1) & 0x7F
        reloc_size = reloc_size_and_flags >> 8

        fixup = data[cursor : cursor + reloc_size]
        cursor = _align16(cursor + reloc_size)
        payload = data[cursor : cursor + payload_size]
        cursor = _align16(cursor + payload_size)

        fixupinfo = read_reloc(fixup, ty_id_to_index, i, payload)
        sections.append(
            Section(
                s_id=s_id,
                index=i,
                typeid=typeid,
                subtypeid=subtypeid,
                language=language,
                unk5=unk5,
                unk6=unk6,
                fixup=fixup,
                payload=payload,
                fixupinfo=fixupinfo,
            )
        )

    extra = DRMExtraData(
        obj_dependency_list=obj_dep_list,
        drm_dependency_list=drm_dep_list,
        unknown0C=unknown0C,
        unknown10=unknown10,
        flags=flags,
    )
    return sections, root_section, extra


class DBSections:
    """Section collection view that resolves cross-DRM references via DRMDatabase."""

    def __init__(self, db: DRMDatabase, drm_id: str):
        self.db = db
        self.drm_id = drm_id

    def __getitem__(self, i: int) -> Section:
        res = self.get(i)
        if res is None:
            raise KeyError(i)
        return res[1]

    def __len__(self) -> int:
        return self.db.section_count.get(self.drm_id, 0)

    def __iter__(self):
        return (self.get(i)[1] for i in range(len(self)))

    def get(self, i: int | tuple[int, int]) -> tuple[DBSections, Section] | None:
        if isinstance(i, tuple):
            typeid, s_id = i
            loc = self.db.index.get((typeid, s_id))
            if loc is None:
                return None
            drm_id, section_index = loc
        else:
            drm_id, section_index = self.drm_id, i
        section = self.db.load_single(drm_id, section_index)
        if section is None:
            return None
        return DBSections(self.db, drm_id), section


class DRMDatabase:
    """High-level DRM archive database with cross-DRM section indexing."""

    def __init__(
        self,
        source: str | BigFile | UnpackedGame,
        specmask: int = 0xBFFF0001,
    ):
        if isinstance(source, (BigFile, UnpackedGame)):
            self.fs = source
        else:
            self.fs = open_game_filesystem(source)
        self.specmask = specmask
        self.index: dict[tuple[int, int], tuple[str, int]] = {}
        self.drm_cache: dict[str, tuple[list[Section], int, DRMExtraData]] = {}
        self.section_count: dict[str, int] = {}
        self._objectlist: dict[int, str] | None = None
        self._objectlist_by_name: dict[str, int] | None = None
        self._reverse_dep_index: dict[str, list[str]] | None = None
        self.shaderlib_names: dict[int, str] = {}

    def close(self) -> None:
        if isinstance(self.fs, BigFile):
            self.fs.close()

    def _canonical_drm_id(self, path: str) -> str:
        return normalize_game_path(path)

    def load_raw(self, path: str) -> bytes | None:
        return self.fs.get(path, self.specmask, self.specmask)

    def load_single(self, drm_id: str, section_index: int) -> Section | None:
        cached = self.drm_cache.get(drm_id)
        if cached is not None:
            sections = cached[0]
            if 0 <= section_index < len(sections):
                return sections[section_index]
            return None
        sections, _root, _extra = self.load(drm_id)
        if sections is None:
            return None
        return sections[section_index]

    def load(
        self, path: str, *, load_dependencies: bool = False
    ) -> tuple[DBSections | None, int | None, DRMExtraData | None]:
        drm_id = self._canonical_drm_id(path)
        cached = self.drm_cache.get(drm_id)
        if cached is not None:
            _sections, root_section, extra = cached
            if load_dependencies:
                self._ensure_dependencies(extra)
            return DBSections(self, drm_id), root_section, extra

        data = self.load_raw(path)
        if data is None and drm_id != path:
            data = self.load_raw(drm_id)
        if data is None:
            return None, None, None

        if data[:4] == b"CDRM":
            data = cdrm(data)

        sections, root_section, extra = read_drm(data, specmask=self.specmask)
        if sections is None:
            return None, None, None

        for i, sec in enumerate(sections):
            # Keep first-indexed or overwrite with matching language
            key = (sec.typeid, sec.s_id)
            if key not in self.index or (sec.language & self.specmask) == self.specmask:
                self.index[key] = (drm_id, i)
            if sec.typeid == 9 and sec.s_id not in self.shaderlib_names:
                self.shaderlib_names[sec.s_id] = drm_id

        self.drm_cache[drm_id] = (sections, root_section, extra)
        self.section_count[drm_id] = len(sections)

        if load_dependencies and extra is not None:
            self._ensure_dependencies(extra)

        return DBSections(self, drm_id), root_section, extra

    def _ensure_dependencies(self, extra: DRMExtraData) -> None:
        for dep in extra.iter_drm_dependencies():
            dep_l = dep.strip().lower()
            if not dep_l or dep_l.endswith("_dx9.drm") or "barkevents\\" in dep_l or "barkevents/" in dep_l:
                continue
            if not dep_l.endswith(".drm"):
                dep = f"{dep.strip()}.drm"
            dep_path = normalize_game_path(dep)
            if dep_path not in self.drm_cache:
                self.load(dep_path, load_dependencies=False)
        for obj_dep in extra.iter_obj_dependencies():
            obj_name = obj_dep.strip().lower()
            if not obj_name:
                continue
            if not obj_name.endswith(".drm"):
                obj_name += ".drm"
            obj_path = normalize_game_path(obj_name)
            if obj_path not in self.drm_cache:
                self.load(obj_path, load_dependencies=False)

    def lookup(self, typeid: int, s_id: int) -> Reference | None:
        loc = self.index.get((typeid, s_id))
        if loc is None:
            return None
        drm_id, section_index = loc
        sections_view, _root, _extra = self.load(drm_id)
        if sections_view is None:
            return None
        return Reference(sections_view, sections_view[section_index], 0)

    def get_object_list(self) -> dict[int, str]:
        if self._objectlist is not None:
            return self._objectlist
        mapping: dict[int, str] = {}
        rev: dict[str, int] = {}
        raw = self.load_raw(r"pc-w\objectlist.txt")
        if raw:
            lines = raw.decode("ascii", errors="ignore").splitlines()
            for line in lines[1:]:
                if "," not in line:
                    continue
                num_str, name = line.split(",", 1)
                num_str = num_str.strip()
                name = name.strip()
                if num_str.isdigit() and name:
                    idx = int(num_str)
                    mapping[idx] = name
                    rev[name.lower()] = idx
        self._objectlist = mapping
        self._objectlist_by_name = rev
        return mapping

    def _ensure_reverse_dep_index(self) -> dict[str, list[str]]:
        """Lazily build dep_key -> [top-level DRM paths] across all top-level DRMs."""
        if self._reverse_dep_index is not None:
            return self._reverse_dep_index

        index: dict[str, list[str]] = {}
        if hasattr(self.fs, "filelist") and self.fs.filelist:
            raw_paths = list(self.fs.filelist)
        else:
            raw_paths = load_bundled_filelist()

        candidates = sorted(
            {
                p_norm
                for p in raw_paths
                for p_norm in (normalize_game_path(p),)
                if p_norm.endswith(".drm")
                and "\\" not in p_norm.removeprefix("pc-w\\")
            }
        )
        for cand in candidates:
            raw = self.load_raw(cand)
            if not raw:
                continue
            for dep in read_drm_dependencies_fast(raw):
                dep_key = (
                    dep.strip()
                    .lower()
                    .replace("/", "\\")
                    .removeprefix("pc-w\\")
                    .removesuffix(".drm")
                )
                if (
                    not dep_key
                    or dep_key.startswith("shaderlibs\\")
                    or dep_key.startswith("animation\\")
                    or "barkevents\\" in dep_key
                ):
                    continue
                index.setdefault(dep_key, []).append(cand)

        self._reverse_dep_index = index
        return index

    def find_kit_owner_drm(self, kit_drm_path: str) -> str | None:
        """Find a character Object DRM that references the given kitsystems DRM."""
        kit_key = (
            normalize_game_path(kit_drm_path)
            .removeprefix("pc-w\\")
            .removesuffix(".drm")
        )
        owners = self._ensure_reverse_dep_index().get(kit_key)
        return owners[0] if owners else None

    def find_derived_object_drms(self, base_drm_path: str) -> list[str]:
        """Return top-level DRMs that depend on `base_drm_path`."""
        base_key = (
            normalize_game_path(base_drm_path)
            .removeprefix("pc-w\\")
            .removesuffix(".drm")
        )
        return list(self._ensure_reverse_dep_index().get(base_key, ()))


def load_bundled_filelist() -> list[str]:
    """Load the bundled Director's Cut filelist from data/filelist_dc.txt.gz."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "filelist_dc.txt.gz"
    if not data_path.is_file():
        return []
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


_DRM_INDEX: dict[str, str] | None = None


def load_bundled_drm_index() -> dict[str, str]:
    """Load data/drm_index_dc.txt.gz: lowercase DRM path -> content flags.

    Flags: ``L`` level unit, ``M`` has RenderMesh, ``A`` has Animation; an
    empty string means the DRM holds nothing the addon can import. Built by
    docs/build_drm_index.py. Returns {} if the file is missing.
    """
    global _DRM_INDEX
    if _DRM_INDEX is None:
        index: dict[str, str] = {}
        data_path = Path(__file__).resolve().parent.parent / "data" / "drm_index_dc.txt.gz"
        if data_path.is_file():
            with gzip.open(data_path, "rt", encoding="utf-8") as f:
                for line in f:
                    flags, sep, path = line.rstrip("\r\n").partition("\t")
                    if sep:
                        index[path.lower()] = flags
        _DRM_INDEX = index
    return _DRM_INDEX
