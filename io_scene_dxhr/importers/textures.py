"""PCD9 texture decoder and Blender 5.2 direct in-memory DDS image importer."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import bpy
import numpy as np

from ..core.drm import Section
from ..core.names import texture_name, texture_path

_PCD9_STRUCT = struct.Struct("<LLLLHHHBBHB")

_FMT_DXT1 = 0x31545844
_FMT_DXT2 = 0x32545844
_FMT_DXT3 = 0x33545844
_FMT_DXT4 = 0x34545844
_FMT_DXT5 = 0x35545844

_DXT_FORMATS = {_FMT_DXT1, _FMT_DXT2, _FMT_DXT3, _FMT_DXT4, _FMT_DXT5}
_ARGB32_FORMATS = {20, 21, 22, 26, 27, 29, 30, 32, 33}

TEX_CLASS_UNKNOWN = 0
TEX_CLASS_2D = 1
TEX_CLASS_3D = 2
TEX_CLASS_CUBE = 3
TEX_CLASS_NORMAL = 4


@dataclass
class LoadedTexture:
    s_id: int
    image: bpy.types.Image | None
    tex_fmt: int
    tex_class: int
    width: int
    height: int
    is_dxt5nm: bool = False
    wrap_flags: int = 7


def _calc_mip_byte_size(tex_fmt: int, width: int, height: int) -> int:
    w = max(1, width)
    h = max(1, height)
    if tex_fmt in _DXT_FORMATS:
        blk = 8 if tex_fmt in (_FMT_DXT1, _FMT_DXT2) else 16
        return ((w + 3) // 4) * ((h + 3) // 4) * blk
    if tex_fmt in _ARGB32_FORMATS or tex_fmt in (31, 34, 35, 112, 114):
        return w * h * 4
    if tex_fmt in (23, 24, 25, 111):
        return w * h * 2
    if tex_fmt == 28:
        return w * h
    if tex_fmt in (36, 113, 115):
        return w * h * 8
    if tex_fmt == 116:
        return w * h * 16
    return w * h * 4


def build_dds_from_pcd9(data: bytes) -> tuple[int, int, int, int, bytes]:
    """Convert a PCD9 payload into a standard 2D DDS blob (extracting slice 0 if cube/3D)."""
    if len(data) < 28 or data[:4] != b"PCD9":
        raise ValueError("Invalid PCD9 header")

    (
        _magic,
        tex_fmt,
        _len_data,
        _unkC,
        width,
        height,
        depth,
        _unk16,
        num_mipmaps,
        flags,
        tex_class,
    ) = _PCD9_STRUCT.unpack_from(data, 0)

    mip_count = num_mipmaps + 1  # The field counts the levels below the base one
    is_cube = bool(flags & 0x8000) or tex_class == TEX_CLASS_CUBE
    is_volume = bool(flags & 0x4000) and depth > 1

    # Extract only the first 2D slice / mip 0 if cubemap or 3D texture so Blender loads it cleanly
    pixel_data = memoryview(data)[28:]
    if is_cube or is_volume:
        slice0_size = _calc_mip_byte_size(tex_fmt, width, height)
        pixel_bytes = bytes(pixel_data[:slice0_size])
        header_mips = 1
    else:
        pixel_bytes = bytes(pixel_data)
        header_mips = mip_count

    is_dxt = tex_fmt in _DXT_FORMATS
    caps_flags = 0x1 | 0x2 | 0x4 | 0x1000
    caps_flags |= 0x80000 if is_dxt else 0x8
    if header_mips > 1:
        caps_flags |= 0x20000

    if tex_fmt in _ARGB32_FORMATS:
        pitch = 4 * width
        pf_flags = 0x40 | 0x1  # DDPF_RGB | DDPF_ALPHAPIXELS
        fourcc = 0
        rgb_bits = 32
        masks = (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    elif is_dxt:
        cols = max(1, (width + 3) // 4)
        rows = max(1, (height + 3) // 4)
        blk_size = 8 if tex_fmt in (_FMT_DXT1, _FMT_DXT2) else 16
        pitch = cols * rows * blk_size
        pf_flags = 0x4  # DDPF_FOURCC
        fourcc = _FMT_DXT1 if tex_fmt == _FMT_DXT2 else (
            _FMT_DXT3 if tex_fmt == _FMT_DXT4 else tex_fmt
        )
        rgb_bits = 0
        masks = (0, 0, 0, 0)
    else:
        raise ValueError(f"Non-DDS direct format 0x{tex_fmt:x}")

    caps1 = 0x1000
    if header_mips > 1:
        caps1 |= 0x8 | 0x400000

    header = bytearray(128)
    header[0:4] = b"DDS "
    struct.pack_into(
        "<7I",
        header,
        4,
        124,
        caps_flags,
        height,
        width,
        pitch,
        0,
        header_mips,
    )
    struct.pack_into(
        "<8I",
        header,
        76,
        32,
        pf_flags,
        fourcc,
        rgb_bits,
        *masks,
    )
    struct.pack_into("<4I", header, 108, caps1, 0, 0, 0)

    return width, height, tex_fmt, tex_class, bytes(header) + pixel_bytes


def _decode_fallback_rgba_numpy(data: bytes, tex_fmt: int, width: int, height: int) -> np.ndarray:
    """Decode non-DXT/non-ARGB32 PCD9 mip 0 formats into float32 RGBA (flipped for Blender)."""
    raw = memoryview(data)[28:]
    count = width * height

    if tex_fmt == 28:  # A8_UNORM
        a = np.frombuffer(raw[:count], dtype=np.uint8).astype(np.float32) / 255.0
        rgba = np.ones((count, 4), dtype=np.float32)
        rgba[:, 3] = a
    elif tex_fmt == 23:  # B5G6R5_UNORM
        v = np.frombuffer(raw[: count * 2], dtype=np.uint16)
        r = ((v >> 11) & 0x1F).astype(np.float32) / 31.0
        g = ((v >> 5) & 0x3F).astype(np.float32) / 63.0
        b = (v & 0x1F).astype(np.float32) / 31.0
        rgba = np.column_stack([r, g, b, np.ones(count, dtype=np.float32)])
    elif tex_fmt in (24, 25):  # B5G5R5A1
        v = np.frombuffer(raw[: count * 2], dtype=np.uint16)
        r = ((v >> 10) & 0x1F).astype(np.float32) / 31.0
        g = ((v >> 5) & 0x1F).astype(np.float32) / 31.0
        b = (v & 0x1F).astype(np.float32) / 31.0
        a = ((v >> 15) & 1).astype(np.float32) if tex_fmt == 24 else np.ones(count, dtype=np.float32)
        rgba = np.column_stack([r, g, b, a])
    elif tex_fmt == 111:  # R16_FLOAT
        r = np.frombuffer(raw[: count * 2], dtype=np.float16).astype(np.float32)
        rgba = np.column_stack([r, r, r, np.ones(count, dtype=np.float32)])
    elif tex_fmt == 112:  # R16G16_FLOAT
        rg = np.frombuffer(raw[: count * 4], dtype=np.float16).reshape(count, 2).astype(np.float32)
        rgba = np.column_stack([rg, np.zeros(count, dtype=np.float32), np.ones(count, dtype=np.float32)])
    elif tex_fmt == 113:  # R16G16B16A16_FLOAT
        rgba = np.frombuffer(raw[: count * 8], dtype=np.float16).reshape(count, 4).astype(np.float32)
    elif tex_fmt == 114:  # R32_FLOAT
        r = np.frombuffer(raw[: count * 4], dtype=np.float32)
        rgba = np.column_stack([r, r, r, np.ones(count, dtype=np.float32)])
    elif tex_fmt == 115:  # R32G32_FLOAT
        rg = np.frombuffer(raw[: count * 8], dtype=np.float32).reshape(count, 2)
        rgba = np.column_stack([rg, np.zeros(count, dtype=np.float32), np.ones(count, dtype=np.float32)])
    elif tex_fmt == 116:  # R32G32B32A32_FLOAT
        rgba = np.frombuffer(raw[: count * 16], dtype=np.float32).reshape(count, 4).copy()
    else:
        rgba = np.ones((count, 4), dtype=np.float32)

    # Flip vertically from DirectX top-left to Blender bottom-left
    return rgba.reshape(height, width, 4)[::-1].ravel()


class TextureRegistry:
    """Caches imported Blender images per (s_id, colorspace) with zero temp files."""

    def __init__(self) -> None:
        self.raw_sections: dict[int, bytes] = {}
        self.metadata: dict[int, tuple[int, int, int, int]] = {}
        self.wrap_modes: dict[int, int] = {}
        self.cache: dict[tuple[int, str], LoadedTexture] = {}

    def register_section(self, sec: Section) -> None:
        if sec.typeid == 5 and len(sec.payload) >= 28 and sec.payload[:4] == b"PCD9":
            self.raw_sections[sec.s_id] = sec.payload
            _m, tex_fmt, _l, _u, w, h, _d, _u16, _mips, _flags, tex_class = _PCD9_STRUCT.unpack_from(
                sec.payload, 0
            )
            self.metadata[sec.s_id] = (tex_fmt, tex_class, w, h)
            self.wrap_modes[sec.s_id] = _flags & 7

    def get_meta(self, s_id: int) -> tuple[int, int, int, int] | None:
        return self.metadata.get(s_id)

    def get_wrap_flags(self, s_id: int) -> int:
        return self.wrap_modes.get(s_id, 7)

    def get_or_load(
        self, s_id: int, basename: str = "dxhr_tex", colorspace: str = "sRGB"
    ) -> LoadedTexture | None:
        key = (s_id, colorspace)
        if key in self.cache:
            return self.cache[key]

        data = self.raw_sections.get(s_id)
        if data is None:
            return None

        _m, tex_fmt, _l, _u, width, height, _d, _u16, _mips, _flags, tex_class = _PCD9_STRUCT.unpack_from(
            data, 0
        )

        cs_tag = "col" if colorspace == "sRGB" else "raw"
        # Texture IDs are global in the Director's Cut, so a named image is
        # shared by every import that uses that texture.
        game_name = texture_name(s_id)
        img_name = f"{game_name}_{cs_tag}" if game_name else f"{basename}_{s_id:04x}_{cs_tag}"

        img = bpy.data.images.get(img_name)
        if img is None:
            if tex_fmt in _DXT_FORMATS or tex_fmt in _ARGB32_FORMATS:
                w, h, tex_fmt, tex_class, dds_blob = build_dds_from_pcd9(data)
                img = bpy.data.images.new(img_name, width=w, height=h, alpha=True)
                img.source = "FILE"
                img.filepath = f"{img_name}.dds"
                img.pack(data=dds_blob, data_len=len(dds_blob))
            else:
                rgba = _decode_fallback_rgba_numpy(data, tex_fmt, width, height)
                img = bpy.data.images.new(
                    img_name, width=width, height=height, alpha=True, float_buffer=tex_fmt >= 111
                )
                img.pixels.foreach_set(rgba)
                img.pack()

            try:
                img.colorspace_settings.name = colorspace
            except TypeError:
                pass
            img.alpha_mode = "STRAIGHT"
            img["dxhr_tex_id"] = s_id
            source = texture_path(s_id)
            if source:
                img["dxhr_source_path"] = source

        is_dxt5nm = tex_class == TEX_CLASS_NORMAL and tex_fmt in (_FMT_DXT5, _FMT_DXT4)
        entry = LoadedTexture(
            s_id=s_id,
            image=img,
            tex_fmt=tex_fmt,
            tex_class=tex_class,
            width=width,
            height=height,
            is_dxt5nm=is_dxt5nm,
            wrap_flags=self.wrap_modes.get(s_id, 7),
        )
        self.cache[key] = entry
        return entry
