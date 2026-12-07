"""BIGFILE.000..NNN archive and unpacked pc-w/ directory reader for DXHR."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from zlib import crc32

# Bit-reversal lookup table for CDC's reversed CRC32 (crc32r)
_FLIPBYTE = bytes(
    int(f"{i:08b}"[::-1], 2) for i in range(256)
)

_UINT32 = struct.Struct("<I").unpack_from
_UINT32X4 = struct.Struct("<IIII").unpack_from

_VOLUME_SPAN = 0x7FF00000
_DEFAULT_SPECMASK = 0xBFFF0001


def _flipword(w: int) -> int:
    return (
        (_FLIPBYTE[(w >> 24) & 0xFF])
        | (_FLIPBYTE[(w >> 16) & 0xFF] << 8)
        | (_FLIPBYTE[(w >> 8) & 0xFF] << 16)
        | (_FLIPBYTE[w & 0xFF] << 24)
    )


def crc32r(data: str | bytes) -> int:
    """Compute bit-reversed CRC32 hash used by CDC Engine bigfiles."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    flipped = bytes(_FLIPBYTE[b] for b in data)
    return _flipword(crc32(flipped))


def normalize_game_path(path: str) -> str:
    """Normalize a relative archive path to lowercase backslash form with pc-w\\ prefix."""
    p = path.strip().replace("/", "\\").lower()
    if p.startswith("\\"):
        p = p[1:]
    if not p.startswith("pc-w\\") and not p.startswith("pc-w/"):
        p = "pc-w\\" + p
    return p


class BigFile:
    """Reader for multi-volume DXHR BIGFILE.000..NNN archives."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = str(path)
        self.base_dir = os.path.dirname(self.path)
        self.entries: dict[int, list[tuple[int, int, int]]] = {}
        self.files: list = []
        self._read_index()
        self._open_volumes()

    def _read_index(self) -> None:
        with open(self.path, "rb") as f:
            f.seek(68)
            count = _UINT32(f.read(4))[0]
            hashes_b = f.read(count * 4)
            entries_b = f.read(count * 16)

        unpack_hash = _UINT32
        unpack_entry = _UINT32X4
        entries = self.entries
        for i in range(count):
            file_hash = unpack_hash(hashes_b, 4 * i)[0]
            file_size, file_offset, file_language, _zero = unpack_entry(entries_b, 16 * i)
            entries.setdefault(file_hash, []).append(
                (file_offset * 2048, file_size, file_language)
            )

    def _open_volumes(self) -> None:
        stem = self.path[:-3]
        for i in range(1000):
            vol_path = f"{stem}{i:03d}"
            if not os.path.isfile(vol_path):
                break
            self.files.append(open(vol_path, "rb"))

    def close(self) -> None:
        for f in self.files:
            try:
                f.close()
            except OSError:
                pass
        self.files.clear()

    def __del__(self) -> None:
        self.close()

    def _get_slice(self, offset: int, size: int) -> bytes:
        filenr = offset // _VOLUME_SPAN
        f = self.files[filenr]
        f.seek(offset % _VOLUME_SPAN)
        return f.read(size)

    def _hash_for(self, path: int | str | bytes) -> int:
        if isinstance(path, int):
            return path
        if isinstance(path, bytes):
            return crc32r(path)
        return crc32r(path.encode("utf-8"))

    def exists(self, path: int | str | bytes) -> bool:
        """Return True if the hashed path exists in the archive index."""
        file_hash = self._hash_for(path)
        if file_hash in self.entries:
            return True
        if isinstance(path, str):
            alt = normalize_game_path(path)
            if crc32r(alt) in self.entries:
                return True
        return False

    def get(
        self,
        path: int | str | bytes,
        language_mask: int = _DEFAULT_SPECMASK,
        language_ref: int = _DEFAULT_SPECMASK,
    ) -> bytes | None:
        """Read raw bytes for path matching the language mask, with fallback."""
        candidates_to_try = [path]
        if isinstance(path, str):
            norm = normalize_game_path(path)
            if norm != path:
                candidates_to_try.append(norm)
            raw_lower = path.strip().replace("/", "\\").lower()
            if raw_lower not in candidates_to_try:
                candidates_to_try.append(raw_lower)

        for cand in candidates_to_try:
            file_hash = self._hash_for(cand)
            records = self.entries.get(file_hash)
            if not records:
                continue
            for offset, size, language in records:
                if (language & language_mask) == language_ref:
                    return self._get_slice(offset, size)
            # Fallback to any language / spec record if exact mask didn't match
            for offset, size, language in records:
                if (language & 0xBFFF0000) == 0xBFFF0000:
                    return self._get_slice(offset, size)
            offset, size, _ = records[0]
            return self._get_slice(offset, size)
        return None


class UnpackedGame:
    """Reader for unpacked DXHR game directory (containing pc-w/ or DRM files)."""

    def __init__(self, basepath: str | os.PathLike[str]):
        self.basepath = os.path.abspath(str(basepath))
        self._index: dict[str, str] = {}
        self.filelist: list[str] = []
        self._scan()

    def _scan(self) -> None:
        base_len = len(self.basepath.rstrip("/\\")) + 1
        for root, _dirs, files in os.walk(self.basepath):
            for fname in files:
                full = os.path.join(root, fname)
                rel = full[base_len:].replace("/", "\\")
                self.filelist.append(rel)
                self._index[rel.lower()] = full

    def exists(self, path: str | bytes) -> bool:
        if isinstance(path, bytes):
            path = path.decode("utf-8", errors="ignore")
        key = path.strip().replace("/", "\\").lower()
        if key in self._index:
            return True
        norm = normalize_game_path(key)
        return norm in self._index or (
            norm.startswith("pc-w\\") and norm[5:] in self._index
        )

    def get(
        self,
        path: str | bytes,
        language_mask: int = _DEFAULT_SPECMASK,
        language_ref: int = _DEFAULT_SPECMASK,
    ) -> bytes | None:
        if isinstance(path, bytes):
            path = path.decode("utf-8", errors="ignore")
        key = path.strip().replace("/", "\\").lower()
        candidates = [key, normalize_game_path(key)]
        if key.startswith("pc-w\\"):
            candidates.append(key[5:])
        for cand in candidates:
            full = self._index.get(cand)
            if full and os.path.isfile(full):
                with open(full, "rb") as f:
                    return f.read()
        return None


def open_game_filesystem(game_path: str) -> BigFile | UnpackedGame:
    """Open either BIGFILE.000 (from dir or file path) or an unpacked directory."""
    p = Path(game_path.strip())
    if p.is_file() and p.name.upper().startswith("BIGFILE."):
        big0 = p.parent / "BIGFILE.000"
        return BigFile(big0 if big0.is_file() else p)
    if p.is_dir():
        big0 = p / "BIGFILE.000"
        if big0.is_file():
            return BigFile(big0)
        return UnpackedGame(p)
    raise FileNotFoundError(f"DXHR game path not found: {game_path}")
