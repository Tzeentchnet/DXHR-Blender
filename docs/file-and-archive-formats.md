# DXHR File & Archive Formats Reference

Technical specification of the **Deus Ex: Human Revolution (Director's Cut, PC)** binary archives and asset containers supported by `io_scene_dxhr`. All offsets, bitfields, and algorithms below are verified against the addon's pure-Python readers and `rrika/cdcEngineDXHR`, and can be reused independently of Blender by researchers, toolmakers, and archivists.

---

## 1. Conventions & Coordinate Spaces

- **Endianness**: Little-endian (`<`) across all PC (`pc-w`) archives and binary payloads.
- **Scale**: Human characters are ~612 raw engine units tall; the default addon scale (`0.003`, configurable via Add-on Preferences) converts them to ~1.84 m in Blender.
- **Axes**: Right-handed Z-up world space (DirectX matrices stored row-major as 4×4 `float32`; `dtp` / `Intro` transforms store Euler XYZ rotations in radians, positions, and scale).
- **UV Origin**: DirectX top-left `(0, 0)` with V growing downward (`v_opengl = 1.0 - v_dx`).
- **Vertex Color Byte Order**: `B8G8R8A8` (`D3DCOLOR` / `DXGI_FORMAT_B8G8R8A8_UNORM`), linear per-channel when used as shader blend masks (`2xdns_perchannel`, `wetroad_v3`).

---

## 2. Multi-Volume Archive: `BIGFILE.000` .. `BIGFILE.NNN`

Implemented in [`io_scene_dxhr/core/bigfile.py`](../io_scene_dxhr/core/bigfile.py).

DXHR splits packed assets across 2 GiB-bounded volume files (`BIGFILE.000`, `BIGFILE.001`, ...). All archive metadata and the master index live at the start of `BIGFILE.000`.

### 2.1 Master Index Layout (`BIGFILE.000`)

| Offset | Size | Type | Field |
| :--- | :--- | :--- | :--- |
| `0x44` | 4 | `uint32` | `count` — number of indexed file records |
| `0x48` | `4 * count` | `uint32[]` | `hashes[count]` — bit-reversed CRC32 (`crc32r`) path hashes |
| `0x48 + 4*count` | `16 * count` | `Entry[]` | Record array (16 bytes per entry) |

Each 16-byte `Entry` (`<IIII`):
- `+0x00` (`uint32`): `file_size` (bytes)
- `+0x04` (`uint32`): `sector_offset` (multiply by **`2048`** for byte offset across virtual volume space)
- `+0x08` (`uint32`): `language` / specialization bitmask
- `+0x0C` (`uint32`): reserved (`0`)

**Volume Addressing**:
- Span size: `_VOLUME_SPAN = 0x7FF00000` (2,146,435,072 bytes)
- `byte_offset = sector_offset * 2048`
- `volume_index = byte_offset // 0x7FF00000` (`BIGFILE.{volume_index:03d}`)
- `volume_offset = byte_offset % 0x7FF00000`

### 2.2 Path Normalization & Bit-Reversed CRC32 (`crc32r`)

1. Lowercase the relative path, normalize `/` to `\`, strip leading `\`, and ensure the `pc-w\` prefix (e.g. `pc-w\det_adam_apt_a.drm`).
2. Reverse the 8 bits of each ASCII byte, compute standard IEEE 802.3 CRC32 (`zlib.crc32`), then reverse all 32 bits of the resulting digest (`_flipword`).
3. **Specialization / Language Filtering**: When multiple entries share the same hash, `BigFile.get` matches `(language & specmask) == specmask` where default `specmask = 0xBFFF0001` (PC + English/default), falling back to `(language & 0xBFFF0000) == 0xBFFF0000`, then to the first record, if no locale-specific match exists.

### 2.3 Name Lists

Because `BIGFILE.000` stores hashes rather than strings:
- **`pc-w\objectlist.txt`** (inside the archive): CSV mapping numeric object IDs to object DRM basenames (`id,name`, skipping header line 0).
- **[`io_scene_dxhr/data/filelist_dc.txt.gz`](../io_scene_dxhr/data/filelist_dc.txt.gz)**: Bundled gzipped list of known Director's Cut archive paths.
- **[`io_scene_dxhr/data/drm_index_dc.txt.gz`](../io_scene_dxhr/data/drm_index_dc.txt.gz)**: What each DRM in that list holds, as `flags<TAB>path` lines (`L` = level unit, `M` = render mesh, `A` = animation). Rebuilt with [`build_drm_index.py`](build_drm_index.py).
- **`anim_names_dc.tsv.gz`, `texture_names_dc.tsv.gz`, `bone_names_dc.tsv.gz`** (same folder): Game names for animation, texture and bone IDs, from the PS3 Director's Cut `.ids` files. Rebuilt with [`build_name_lists.py`](build_name_lists.py). The `.ids` files in the PC archive are from another build and don't match the PC section IDs.

---

## 3. `CDRM` Compression Wrapper

Implemented in `cdrm()` in [`io_scene_dxhr/core/drm.py`](../io_scene_dxhr/core/drm.py).

Most `.drm` files inside `BIGFILE` begin with a `CDRM` chunked compression envelope (`magic = 0x4D524443`, `"CDRM"`).

| Offset | Size | Type | Field |
| :--- | :--- | :--- | :--- |
| `0x00` | 4 | `char[4]` | `"CDRM"` (`0x4D524443`) |
| `0x04` | 4 | `uint32` | `version` |
| `0x08` | 4 | `uint32` | `chunk_count` |
| `0x0C` | 4 | `uint32` | `padding` |
| `0x10` | `8 * chunk_count` | `(uint32, uint32)[]` | `(info, packed_size)` descriptors |

Each descriptor decodes as:
- `unpacked_size = info >> 8`
- `compression_type = info & 0xFF` (`1` = raw uncompressed, `2` = `zlib.decompress`)
- Chunks start at `align16(0x10 + 8 * chunk_count)`; each input chunk advances cursor by `align16(packed_size)` and each output chunk is padded with zeroes to a 16-byte boundary before concatenation.

---

## 4. `DRM` Archive & Section Relocation Format (v19 / v21)

Implemented in `read_drm()` and `read_reloc()` in [`io_scene_dxhr/core/drm.py`](../io_scene_dxhr/core/drm.py).

### 4.1 DRM Header (32 bytes, `<8I`)

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0x00` | 4 | `version` | Supported: `19` or `21` |
| `0x04` | 4 | `drm_dep_size` | Byte length of null-separated DRM dependency strings |
| `0x08` | 4 | `obj_dep_size` | Byte length of null-separated object dependency names |
| `0x0C` | 4 | `unknown0C` | Reserved / flags |
| `0x10` | 4 | `unknown10` | Reserved / flags |
| `0x14` | 4 | `flags` | DRM flags |
| `0x18` | 4 | `section_count` | Number of section headers immediately following |
| `0x1C` | 4 | `root_section` | Index of entry/root section (`0xFFFFFFFF` if none, e.g. streamgroups) |

### 4.2 Section Headers (`20` bytes each, `<IBBHIII`)

Immediately after the 32-byte header follow `section_count` records, then `obj_dep_list`, then `drm_dep_list`, then `align16(...)` to the first section's relocation/payload blocks:

| Offset | Size | Type | Field | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 4 | `uint32` | `payload_size` | Aligned up to 16 bytes in file stream |
| `0x04` | 1 | `uint8` | `typeid` | Section content type (table below) |
| `0x05` | 1 | `uint8` | `unk5` | Engine metadata |
| `0x06` | 2 | `uint16` | `unk6` | Engine metadata |
| `0x08` | 4 | `uint32` | `reloc_size_and_flags` | `subtypeid = (v >> 1) & 0x7F`; `reloc_size = v >> 8` |
| `0x0C` | 4 | `uint32` | `s_id` | Globally unique content ID (within `typeid`) |
| `0x10` | 4 | `uint32` | `language` | `(language >> 30) == 1` marks DX9-specific variants (skipped by DX11 loader) |

**`CONTENT_TYPE_NAMES` (`typeid`)**:

| `typeid` | Name | `typeid` | Name |
| :--- | :--- | :--- | :--- |
| `0` | `Generic` (Units, IMF tables, ADMD) | `8` | `Script` |
| `1` | `Empty` | `9` | `ShaderLib` (`PCDX11ShaderLib` table) |
| `2` | `Animation` (`AnimFragment`) | `10` | `Material` (`MaterialBlob`) |
| `5` | `RenderResource` (`PCD9` texture) | `11` | `Object` (`dtp::Model` / object root) |
| `6` | `FMODSoundBank` | `12` | `RenderMesh` (`subtype 26`: model, `subtype 24`: terrain) |
| `7` | `DTPData` | `13` | `CollisionMesh` |
| | | `14` | `StreamGroupList` |

### 4.3 Relocation Table (`fixup`)

If `reloc_size > 0`, a 20-byte header `<5I` gives five counts `(f0, f1, f2, f3, f4)` followed by packed records resolving offsets stored in the section's `payload`:

1. **`f0` (`uint64[]`) — Intra-section pointers**:
   - `patchsite = val & 0xFFFFFFFF` (byte offset in current section)
   - `targetoff = (val >> 32) & 0xFFFFFFFF`
2. **`f1` (`uint64[]`) — Inter-section pointers (same DRM)**:
   - `targetidx = val & 0x3FFF` (section index in current DRM)
   - `patchsite = (val & 0x0000003FFFFFC000) >> 12`
   - `targetoff = (val & 0xFFFFFFC000000000) >> 38`
3. **`f2` & `f4` (`uint32[]`) — Cross-DRM / Typed ID References**:
   - `patchsite = (val & 0x01FFFFFF) * 4`
   - `targetty = val >> 25` (`typeid`)
   - `targetid = u32(payload, patchsite)` (`s_id` stored inline at `patchsite` before relocation)

---

## 5. `PCD9` Texture Container (`typeid == 5`)

Implemented in [`io_scene_dxhr/importers/textures.py`](../io_scene_dxhr/importers/textures.py).

Every `RenderResource` texture begins with a 28-byte `PCD9` header (`<LLLLHHHBBHB`) followed immediately by contiguous mipmap pixel bytes (`mip 0..N-1`, slice 0..D-1 / face 0..5):

| Offset | Size | Type | Field | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 4 | `uint32` | `magic` | `0x39444350` (`"PCD9"`) |
| `0x04` | 4 | `uint32` | `tex_fmt` | DXT FourCC (`"DXT1"`..`"DXT5"`) or D3DFORMAT integer (`20..36`, `111..116`) |
| `0x08` | 4 | `uint32` | `len_data` | Payload size after header |
| `0x0C` | 4 | `uint32` | `unkC` | Reserved |
| `0x10` | 2 | `uint16` | `width` | Pixels |
| `0x12` | 2 | `uint16` | `height` | Pixels |
| `0x14` | 2 | `uint16` | `depth` | Slice count for volume (`3D`) textures |
| `0x16` | 1 | `uint8` | `unk16` | Reserved |
| `0x17` | 1 | `uint8` | `num_mipmaps` | Mip levels below the base one (levels stored = value + 1) |
| `0x18` | 2 | `uint16` | `flags` | `flags & 7`: wrap/sampler flags (`(flags & 3) == 0` -> Clamp, non-zero -> Repeat); `0x4000`: volume; `0x8000`: cubemap |
| `0x1A` | 1 | `uint8` | `tex_class` | `1=2D`, `2=3D`, `3=Cube`, `4=Normal` |
| `0x1B` | 1 | | | Padding |

**DDS Conversion**: Prepending a standard 128-byte `DDS ` header wraps `PCD9` pixel data directly (using mip 0 slice 0 when `is_cube` or `is_volume`).
**DXHR Normal Encoding**: DXHR normal maps (`tex_class == 4`, typically `DXT1` with `B = 0`, or `DXT5`) encode `X` in `R` and `Y_dx` via `G * A` (`nx = R*2 - 1`, `ny_dx = (G*A)*2 - 1`, `nz = sqrt(max(0, 1 - nx^2 - ny_dx^2))`).

---

## 6. `ShaderLib` (`typeid == 9`) & `DXBCWrapper`

Implemented in [`io_scene_dxhr/core/dxbc.py`](../io_scene_dxhr/core/dxbc.py).

DX11 shader libraries live in `pc-w\shaderlibs\*_dx11.drm`. Each `typeid == 9` section holds one `PCDX11ShaderTable`:

| Offset | Size | Type | Field |
| :--- | :--- | :--- | :--- |
| `0x00` | 4 | `uint32` | `libType` (`0` = Vertex Shader, `1` = Pixel Shader) |
| `0x04` | 4 | `uint32` | `numShaders << 2` (divide by 4 for specialization slot count) |
| `0x08` | 4 | `uint32` | Table header metadata |
| `0x0C` | `4 * numShaders` | `uint32[]` | `offsets[i]` relative to offset `0x04` (`0xFFFFFFFF` = empty specialization slot). The array itself starts 8 bytes after that base |

At `wrapper_off = 0x04 + offsets[i]`, each populated shader entry has a 16-byte `DXBCWrapper`:
- `+0x00` (`uint32`): magic `0xBAADF00D`
- `+0x04` (`uint32`): `wrapper_size` (total bytes including this 16-byte header)
- `+0x10` .. `+wrapper_size`: standard Microsoft `"DXBC"` bytecode container containing `RDEF` (texture `tN` resource names/dimensions), `ISGN`/`OSGN` (semantic signatures), `ICB` (`customdata` subtype 3 immediate constant buffers), and `SHEX`/`SHDR` SM4/SM5 token streams.

---

## 7. `MaterialBlob` (`typeid == 10`)

Parsed in [`io_scene_dxhr/importers/materials.py`](../io_scene_dxhr/importers/materials.py) (matching `cdcRender/MaterialData.h`).

### 7.1 `MaterialBlob` Header

| Offset | Size | Type | Field | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `0x04` | 4 | `uint32` | `m_id` | Material ID |
| `0x08` | 4 | `uint32` | `renderTargetWriteMask` | Output write mask |
| `0x0C` | 4 | `uint32` | `blendStateC` | `blendEnable = v & 1`; `blendOp = (v >> 1) & 7` (`0=ADD, 2=REV_SUBTRACT`); `srcBlend = (v >> 4) & 0xF`; `dstBlend = (v >> 8) & 0xF`; `(v & 0x07000000) != 0x07000000` when `!blendEnable` indicates alpha test |
| `0x16` | 2 | `uint16` | `fadeMode` | Fade mode |
| `0x18` | 4 | `uint32` | `dword18` | Bit `0x80` = double-sided (`!backface_culling`), bit `0x01` = glow/emissive flag |
| `0x29` | 1 | `uint8` | `alphaThreshold` | Cutout threshold `[0..255]` -> `val / 255.0` |
| `0x4C` | `16 * 4` | `Ref[16]` | `subMat4C[16]` | Pass submaterials (`3`/`8` = main lit/translucent pass, `7` = G-buffer normal prepass, `4`/`1` = secondary passes) |

### 7.2 `MaterialBlobSub` & `MaterialTexRef`

`MaterialBlobSub`:
- `0x00`: `Ref` -> Pixel `ShaderLib` (`typeid == 9`)
- `0x04`: `Ref` -> Vertex `ShaderLib` (`typeid == 9`)
- `0x15` (`uint8`): `psRefIndexCountB` (instance texture count)
- `0x16` (`uint8`): `psRefIndexEndA` (local texture count)
- `0x17` (`uint8`): `psRefIndexBeginB` (`global_count = beginB - endA`)
- `0x18`: `Ref` -> `MaterialTexRef[]` (`16` bytes each: `u32/Ref tex_id` `+0x00`, `f32 mipLodBias` `+0x04`, `u32 category` `+0x08`, `u8 fallbackIndex` `+0x0C`, `u8 slotIndex` `tN` `+0x0D`, `u16 filter` `+0x0E`)
- `0x1C` (`uint32`): `psBufferSize` (**number of 16-byte `Vector4` rows**, not bytes)
- `0x20`: `Ref` -> `psBufferData` (`cb3`)
- `0x2C` (`uint32`): `vsBufferSize` (**number of 16-byte `Vector4` rows**)
- `0x30`: `Ref` -> `vsBufferData` (`cb3`/`cb4`)
- `0x34..0x37` (`uint8[4]`): `psBufferFirstRow`, `psBufferNumRows`, `vsBufferFirstRow`, `vsBufferNumRows`

---

## 8. Geometry, Vertex Formats, & Collision (`typeid == 12`, `13`)

Implemented in [`io_scene_dxhr/importers/meshes.py`](../io_scene_dxhr/importers/meshes.py).

### 8.1 `RenderModel` (`typeid == 12`, `subtypeid == 26`)

Material ID table (`[count, sid0, sid1, ...]`) is resolved via section relocation at offset `0x08`. Inside the section payload, the `"Mesh"` (`ModelData`) block has:
- `0x0C` (`uint32`): `numIndices` (`uint16[]` at `o_indices` `0x60`)
- `0x54` (`uint32`): `o_primGroups` (`0x40` bytes per `PrimGroup`: `startIndex` `+0x10`, `triangleCount` `+0x14`, `flags` `+0x1C` where `flags & 1` = shadow-only pass, material slot ID `+0x20` for materials assigned by the owning `Object`, `materialIndex` `+0x28`)
- `0x58` (`uint32`): `o_batches` (`0x60` bytes per `ModelBatch`), count `n_batches` (`uint16` at `0x66`): LOD distance bounds `+0x00` (`f32[4]`), submesh count `+0x30`, bone count `+0x34` (`uint16`), bone index array `+0x38`, vertices offset `+0x3C`, `VertexDecl` offset `+0x4C`, `numVertices` `+0x50`, `startIndex` `+0x54`, `numTriangles` `+0x58`.

### 8.2 `RenderTerrain` (`typeid == 12`, `subtypeid == 24`)

Section relocations:
- `0x04`: `RenderTerrainDataHeader` offset
- `0x08`: `pTextures` (`DataList<uint32>` of texture `s_id`s for terrain instance overrides)
- `0x0C`: `pMaterials` (`DataList<uint32>` of material `s_id`s)

Inside `RenderTerrainDataHeader`:
- `0x08`/`0x28`: `n_lists` / `o_lists` (`TerrainChunkArray` offsets)
- `0x0C`: `o_targets` (`RenderTerrainGroup[]`, `0x20` bytes each: `materialIndex` `+0x00`, `vbIndex` `+0x04`, `uint16 flags` `+0x08` where `flags & 2` = shadow-only and `flags & 0x8000` = hidden, `renderPasses` `+0x0C`, `uint32 m_instanceTextureIndices[4]` `+0x10`)
- `0x14`/`0x18`: `VertexDecl` stream offset & count
- `0x20`/`0x24`: Vertex buffer descriptors (`0x10` bytes each: `o_verts`, `unk`, `n_verts`, `fmt_idx`)
- `0x34`/`0x38`: Index buffer offset & count (`uint16[]`)

Each chunk entry gives a triangle range: `uint16` target group, `uint16` triangle count, `uint32` first index.

### 8.3 `VertexDeclaration` & Attribute IDs

A declaration has a 16-byte header with the attribute count (`uint16 +0x08`) and vertex stride (`+0x0A`), then 8 bytes per attribute: `<IHBB` (`hash`, `byte_offset`, `format`, `stream`). The hash is the bit-reversed CRC32 of the attribute name:

| Hash | Name | Hash | Name |
| :--- | :--- | :--- | :--- |
| `0xD2F7D823` | `Position` | `0x7E7DD623` | `Color1` |
| `0x36F5E414` | `Normal` | `0x733EF0FA` | `Color2` |
| `0x097879BD` | `TesselationNormal` | `0x8317902A` | `TexCoord1` |
| `0xF1ED11C3` | `Tangent` | `0x8E54B6F3` | `TexCoord2` |
| `0x64A86F01` | `Binormal` | `0x8A95AB44` | `TexCoord3` |
| `0x09B1D4EA` | `PackedNTB` | `0x94D2FB41` | `TexCoord4` |
| `0x48E691C0` | `SkinWeights` | `0x5156D8D3` | `SkinIndices` |

Any attribute can use any of these formats:

| `format` | Decoding |
| :--- | :--- |
| `0`..`3` | `float1`..`float4` |
| `4`, `5`, `6`, `11` | `ubyte4` unorm (`/ 255`); vertex colors are stored `BGRA` |
| `7`, `8` | `ubyte4` integer |
| `9`, `10` | `short4` integer |
| `12`, `19` | `short2` snorm (`(s + 0.5) / 32767.5`) |
| `13`, `20` | `short4` snorm (`(s + 0.5) / 32767.5`) |
| `14`, `15` | `ushort2` / `ushort4` unorm (`/ 65535`) |
| `16`, `17` | `R10G10B10A2` integer / unorm |

**Note**: Multiply UVs by `15.999512` only when their format is `19` or `20` (`1.0` otherwise).

### 8.4 `CollisionMesh` (`typeid == 13` / Unit sub0)

- Vertex buffer: tightly packed `float3` (`12` bytes/vertex).
- Index buffer: `12` bytes per triangle (`<HHHBBHH`), where the first three `uint16` values are vertex indices.

---

## 9. Skeletons, Animations & Animation Events (`typeid == 2`, `6`, `7`, `11`)

Implemented in [`io_scene_dxhr/importers/skeleton.py`](../io_scene_dxhr/importers/skeleton.py), [`io_scene_dxhr/importers/animations.py`](../io_scene_dxhr/importers/animations.py) and [`io_scene_dxhr/core/anim_events.py`](../io_scene_dxhr/core/anim_events.py).

### 9.1 Skeleton (`Segment[]`)

A skeleton is an array of 64-byte `Segment`s: local `pivot` (`float3`) at `+0x20` and `parent` (`uint32`, `0xFFFFFFFF` = root) at `+0x38`. It is found in one of three places:

- `dtp::Model + 0x68` -> a list header (`count` at `+0x00`, array `Ref` at `+0x04`).
- `dtp::Model` itself (`count` at `+0x04`, array `Ref` at `+0x0C`).
- `MeshHeader::skeleton` (`+0x0C`), when there is no `dtp::Model` (`count` at `+0x08`, array `Ref` at `+0x0C`).

`dtp::Model + 0x6C` points to the `dtp::BoneMap` (`count` at `+0x00`, entries from `+0x08`), whose `(u16 bone_id, u16 bone_idx)` pairs give segments the IDs that animations use. Bones without a pair, such as cloth bones, can't be animated by a clip.

### 9.2 Modular Character Kits (`CharacterKitData`)

Character `Object` (`typeid == 11`) DTP roots reference a character-properties block at `dtp_ref + 0x104` (`p104`), which embeds a `CharacterKitData` struct under one of three `(hdr0, 0x0000B00B)` header layouts:
- `0x005D0001` at `p104 + 0x00` -> `CharacterKitData` starts at `p104 + 0x08` (standard live characters).
- `0x00550001` at `p104 + 0x00` -> `CharacterKitData` starts at `p104 + 0xB0` (corpse variants).
- `0x00530001` at an aligned offset inside `p104` -> `CharacterKitData` starts at `hdr + 0x18` (base archetypes and select level variants).
- Inside `CharacterKitData`: `+0x00` active flag, `+0x08..+0x10` head material override `Ref`s (`m_id` slots 1–3), `+0x14/+0x20/+0x28` torso/hands/legs `RenderMesh` `Ref`s with adjacent material override `Ref`s, `+0x38/+0x3C` accessory `(RenderMesh, Material)` array/count, and `+0x40` optional external `kitsystems\*.drm` `Ref`.
- **Base Archetype Inheritance**: Base archetype DRMs (such as `pc-w\civilian_sherriterhorst.drm`, `pc-w\civilian_farida.drm`, `pc-w\bodyguard_black_a.drm`) carry an empty `0x00530001` kit and a generic placeholder head `RenderMesh` whose override-slot materials (`0 < m_id < 0x100`) only reference dummy `<= 32×32` textures. Derived per-level character DRMs (e.g. `pc-w\det1_adamapt_civilian_sherriterhorst.drm`) declare the base DRM in their `drm_deps` and supply the full head, kit parts, materials, and textures.

### 9.3 `AnimFragment` (`typeid == 2`)

| Offset | Type | Field | Notes |
| :--- | :--- | :--- | :--- |
| `0x00` | `float3` | bounds min | Bounding box of the clip, in model space |
| `0x0C` | `float3` | bounds max | |
| `0x18` | `float3` | root translation | Displacement of the character over the clip |
| `0x24` | `float3` | root rotation | Radians per axis (turn clips have ±1.57 or ±3.14 on Z) |
| `0x30` | `int16` | `anim_id` | |
| `0x32` | `uint16` | `key_count` | |
| `0x34` | `int16` | `time_per_key` | `100` = one frame at 30 fps |
| `0x36` | `uint8` | `seg_count` | Number of bone channels |
| `0x38` | `uint32` | extra channel count | `0` in every Director's Cut clip |
| `0x3C` | `uint32` | unknown flag | Mostly set on clips with root motion |
| `0x40` | `uint32` | `has_subtracted_frame` | Additive clip: translations are offsets, not positions |
| `0x50` | `Ref` | `bone_ids` | `uint16[seg_count]` |
| `0x54` | `Ref` | `masks` | `uint16[seg_count]` after a 2-byte header; bits `0..2` = rotation XYZ, bits `4..6` = translation XYZ |
| `0x58` | `Ref` | `lengths` | Mode and segment-length stream |
| `0x5C` | `Ref` | `values` | Value stream after a 4-byte header |

- **`key_count == 1`** (a pose): one `float32` per set mask bit.
- **`key_count > 1`**: each set mask bit has a `uint16 mode` in `lengths`: `0` = one value per key, `1` = constant, `2` = piecewise linear, `3` = zero. Modes `0` and `2` are followed by a `uint16` that selects `int16` values (`/ 4096.0`) over `float32`. Mode `2` then stores the entry count and one `uint8` length per segment; the first value is absolute and each later one is the change over its segment.
- **Rotations** are exponential-map **QuatLog** vectors $v \in \mathbb{R}^3$: angle $\theta = \|v\|$, unit quaternion $q = \left(\cos\frac{\theta}{2},\; \frac{\sin(\theta/2)}{\theta} v\right)$, relative to the parent bone.
- **Root motion** is non-zero in 1,161 of the 8,430 clips. The `t` bone channel usually carries the same displacement, but not always: it matched in 61 of the 100 clips compared, so read the header when the exact value matters.

### 9.4 Animation Tables

A DRM lists the clips it uses in a table of 12-byte entries. The table is reached from the DRM's root section:

- **Characters and props** (root `typeid == 11`): the `Object`'s DTPData has the count at `+0x38` and the table `Ref` at `+0x3C`.
- **Shared animlibs** (`pc-w\animation\animlibs\*.drm`, root `typeid == 7`): the root section has the table `Ref` at `+0x00` and the count at `+0x04`.

| Offset | Type | Field |
| :--- | :--- | :--- |
| `0x00` | `uint16` | `AnimFragment` section ID |
| `0x02` | `uint16` | Always `0xFFFF` |
| `0x04` | `Ref` | Event list (`typeid 7`, `subtypeid 19`), or none |
| `0x08` | `uint32` | Always `0` |

A clip's events belong to the table, not to the clip, so two characters can use one clip with different events. A clip can also be listed twice in one table, nearly always with the same event list.

### 9.5 Event Lists (`typeid == 7`, `subtypeid == 19`)

The engine's counterpart to Unreal AnimNotifies. 612 of the 1,031 DRMs with an animation table have events, 70,367 in total.

The pointer at `+0x04` leads to the first record. Records follow each other until one starts with `0xFFFF`:

| Offset | Type | Field |
| :--- | :--- | :--- |
| `0x00` | `uint16` | Bits `0..7` = kind, bits `8..11` = flags, bits `12..15` = payload size in dwords |
| `0x02` | `uint16` | Frame, at 30 fps from the start of the clip (not a key index) |
| `0x04` | `uint32` | Always `1` |
| `0x08` | `uint32[]` | Payload |

Records are not sorted by frame, and some lie past the end of the clip.

**Kinds `0` and `4` are sounds** (73% of all events). The second payload dword points to a sound node (section 9.6). **Other kinds** start with a `uint16` event ID and a `uint16` parameter.

The engine's names for the event IDs are not in the game files. The importer labels an ID only when its payload names the thing, or when every clip that uses it clearly does the same thing:

| Kind / ID | Count | Importer label | Payload after the ID | Evidence |
| :--- | :--- | :--- | :--- | :--- |
| `1/13` | 1,029 | `Named: <string>` | Pointer to a string, three floats (the first two always `1.0`) | The string (`uberobjects\boxguard_step`) |
| `1/65`, `5/65` | 201 | `Attach: <object>` | Object ID (`objectlist.txt`), a small number (unknown) | IDs are hand props (`lw_cigarette_a`) |
| `1/66`, `5/66` | 829 | `Detach: <object>` | Object ID, then `77, 0, 0` (unknown) | Clips that leave a seat or draw a weapon list every possible hand prop at frame 0. Where a list has both, the detach comes after the attach (71 of 73) |
| `2/27` | 140 | `Projectile release` | None | Throws and missile launches |
| `2/29` | 233 | `Grenade out` | None | Grenade throws, before the release |
| `2/30` | 229 | `Reload` | None | Reload clips |
| `2/41` | 110 | `Footstep` | None | Two per cycle on player walk and run clips |

Everything else is imported as `Event <kind>/<id>`. Common ones that are not understood: `1/63` (3,058, mostly a 0/1 switch on movement clips), `1/69` (1,747, on hit reactions and deaths), `1/3` (1,630, probably effects), `1/50` (840, refers to a DTPData section, mostly on takedowns) and `2/23`, `2/31`, `2/33`, `2/43` (takedown clips).

### 9.6 Sound Nodes & Definitions (`typeid == 7`, `subtypeid == 13`)

Event lists and sound definitions share one 12-byte node: `uint32` type, `Ref` to its data, `uint32` ID of the section it is in. A definition section starts with its root node.

| Type | Meaning | Data |
| :--- | :--- | :--- |
| `1` | Another definition | `uint32` definition ID |
| `3` | Wave | `uint32` `FMODSoundBank` section ID, `uint32` weight |
| `5` | Playback settings | Child node `Ref` at `+0x00` |
| `7` | Switch, e.g. on the floor material | `uint32` default definition ID at `+0x08`, case count at `+0x0C`, then 12-byte cases starting with a definition ID |
| `8` | List of alternatives | Count at `+0x00`, `Ref` to an array of node pointers at `+0x04`, `Ref` to the nodes themselves at `+0x08` |

Types `0` (empty), `4`, `6`, `10`, `11` and `12` also occur, less often. The importer finds the waves inside them without decoding their settings.

Each `FMODSoundBank` section (`typeid == 6`) wraps an `FSB4` bank. The first sample's name is 30 bytes at `+0x32` from the `FSB4` magic, cut short if longer (`Fst_Civ_Female_Run_Asphalt_01_`).

Footsteps and body falls switch on the floor, so their waves are in the level DRMs. From a character or animlib DRM alone the importer names them from a short built-in list (`Sound: Footstep walk`).

---

## 10. Level / Unit Topology (`Unit`, `Cell`, `StreamGroup`, `IMF`, `Intro`)

Implemented in [`io_scene_dxhr/importers/levels.py`](../io_scene_dxhr/importers/levels.py).

The unit DRM's `root_section` points to the level root:
- **`+0x00`**: Collision cell descriptors (`cd0` count `+0x14`, array `+0x18`, `0x80`-byte entries: `mat16` at `+0x00`, `cd1` ref at `+0x74` -> `vtx` `+0x20`, `idx` `+0x24`).
- **`+0x50`**: Cells & StreamGroups (`sub50`):
  - `sub50 + 0x00`: `[cell_count, cell_count2, ..., sg_count @ +0x0C]`
  - `sub50 + 0x0C`: StreamGroup table (`0x14` bytes each: name ref `+0x00`, DRM stem `+0x0C` -> `pc-w\streamgroups\<name>.drm`)
  - `sub50 + 0x14`: Cell pointers (`+0x00` -> name ref, `+0x04` -> `RenderTerrain` mesh ref)
  - `sub50 + 0x18`: Void mesh ref (`+0x04`)
- **`+0x30` (`ADMD`)**:
  - `imf_count` (`u32 +0xA4`), `imf_ref` (`+0xA8`, `0x90` bytes per entry: `4x4` matrix `+0x00`, `dtpid` `+0x48`, DRM path string ref `+0x4C`). Entries without a path use the `DTPData` section `dtpid`, whose `+0x04` points to the `RenderMesh`
  - Interactive `Intro` object instances (`u32 +0x14` count, `+0x18` ref, `0x70`-byte stride with Euler rotation `+0x00`, position `+0x10`, scale `+0x20`, and `uint16 object_id` at `+0x30` resolved via `pc-w\objectlist.txt`).
  - **Non-Visual Engine Helpers**: Object names starting with `deferred_`, `deferredvol`, or matching `triggervolume` / `mapdisplayvolume` represent shader lighting/post-process/gameplay volumes rather than render geometry.

### 10.1 Maps & Masterunits

Each map (hub or mission) is split into several unit DRMs, all in **one shared world space**: placing every unit at its own cell and IMF transforms lines them up with no per-unit offset.

- `pc-w\<map>__masterunit.drm` (or `<map>_masterunit.drm` for `det_fema` and `dlc`) lists the map's units. Its root section holds an inline table of `0x100`-byte entries, each starting with a null-terminated unit name (`det_city_sarif`, …). The table's start offset differs per map (`0x80` for `det_city`, `0x70` for `sha_tym`), so the importer reads every name-like string in the root and keeps the ones that exist as `pc-w\<name>.drm`.
- A unit's root section names its masterunit, its background unit and its neighbours. Background units (`*_background`) don't name a masterunit; their map is found by name prefix.
- Some listed units look like alternate story states of one area (`det_adam_apt_a/b/c`) and may overlap when imported together.

---

## 11. Pure-Python Extraction Recipes (No Blender)

Run these from the repository root with Python 3.11+. Every recipe needs this setup first, because importing `io_scene_dxhr` normally loads Blender's `bpy`:

```python
import sys, types
from pathlib import Path

pkg = types.ModuleType("io_scene_dxhr")
pkg.__path__ = [str(Path("io_scene_dxhr").resolve())]
sys.modules["io_scene_dxhr"] = pkg

from io_scene_dxhr.core.drm import CONTENT_TYPE_NAMES, DRMDatabase

db = DRMDatabase(r"C:\path\to\DXHR")
```

### List DRM Sections & Dependencies

```python
sections, root_idx, extra = db.load(r"pc-w\det_adam_apt_a.drm")
print("Root:", root_idx, "DRM deps:", extra.iter_drm_dependencies())
for sec in sections:
    print(f"#{sec.index:03d} id=0x{sec.s_id:04x} {CONTENT_TYPE_NAMES.get(sec.typeid)} sub={sec.subtypeid} len={len(sec.payload)}")
```

### List a Character's Animation Events

```python
from io_scene_dxhr.core.anim_events import EventReader, iter_animation_table
from io_scene_dxhr.core.names import anim_name

sections, root_idx, _ = db.load(r"pc-w\jensen_trenchcoat.drm")
reader = EventReader(sections, root_idx, db.get_object_list())
for anim_id in sorted({anim_id for anim_id, _ in iter_animation_table(sections, root_idx)}):
    for event in reader.events(anim_id):
        print(anim_name(anim_id) or f"0x{anim_id:04x}", event.frame, event.label)
```

### Dump Raw `DXBC` Files from a `ShaderLib` DRM

Writes the first compiled shader of each `ShaderLib`. Pass `shader_index` to get another specialization slot; an empty slot returns the first one.

```python
from io_scene_dxhr.core.dxbc import extract_dxbc_from_shaderlib

sections, _, _ = db.load(r"pc-w\shaderlibs\dnsr_87ab89c0b3a50c58_dx11.drm")
for sec in sections:
    if sec.typeid == 9 and (res := extract_dxbc_from_shaderlib(sec.payload)):
        lib_type, dxbc_bytes = res
        kind = "ps" if lib_type == 1 else "vs"
        Path(f"shader_{sec.s_id:04x}_{kind}.dxbc").write_bytes(dxbc_bytes)
```

### Convert `PCD9` Textures to `.dds`

For the `DXT1`..`DXT5` textures that make up nearly all of the game's art. Volume textures and cubemaps would need the matching DDS caps.

```python
import struct

def pcd9_to_dds(payload: bytes) -> bytes:
    _m, fmt, _ld, _uc, w, h, depth, _u16, mips, flags, tcls = struct.unpack_from("<LLLLHHHBBHB", payload, 0)
    blk = 8 if fmt in (0x31545844, 0x32545844) else 16  # DXT1/DXT2 use 8-byte blocks
    pitch = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * blk
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<7I", hdr, 4, 124, 0xA1007, h, w, pitch, 0, mips + 1)
    struct.pack_into("<5I", hdr, 76, 32, 0x4, fmt, 0, 0)
    struct.pack_into("<I", hdr, 108, 0x401008 if mips else 0x1000)
    return bytes(hdr) + payload[28:]

sections, _, _ = db.load(r"pc-w\jensen_trenchcoat.drm")
for sec in sections:
    if sec.typeid == 5 and sec.payload[4:7] == b"DXT":
        Path(f"texture_{sec.s_id:04x}.dds").write_bytes(pcd9_to_dds(sec.payload))
```
