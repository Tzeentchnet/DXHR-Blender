# `io_scene_dxhr` Documentation

Technical documentation and pure-Python developer tools for **Deus Ex: Human Revolution (Director's Cut)** archives, shaders, and assets.

## Contents

- **[DX11 Shader Audit & Extension Guide](shader-audit-and-extension.md)**
  - Architecture of the DX11 `ShaderLib` DXBC symbolic evaluator (`dxbc.py` -> `shader_analysis.py` -> `materials.py`)
  - Using [`audit_shaders.py`](audit_shaders.py) outside Blender to audit levels, props, `cb3` rows, texture bindings, and unmapped SM4/SM5 opcodes
  - Extending support for additional shader families, opcodes, constant buffers, and Blender 5.2 blend modes
- **[DXHR File & Archive Formats Reference](file-and-archive-formats.md)**
  - Non-Blender binary format specifications (`BIGFILE.000..NNN` + `crc32r`, `CDRM`, `DRM` v19/v21 + relocations, `PCD9`, `ShaderLib`/`DXBCWrapper`, `MaterialBlob`, `RenderModel`/`RenderTerrain`, `CollisionMesh`, `Segment` + `AnimFragment`, animation event lists and sound definitions, `Unit`/`Cell`/`StreamGroup`/`IMF`/`Intro`)
  - Standalone Python extraction recipes (section dumping, animation event listing, raw `.dxbc` extraction, `PCD9 -> .dds` conversion)
- **[`audit_shaders.py`](audit_shaders.py)**
  - Runnable pure-Python (`bpy`-free) CLI script for inspecting and validating DX11 shader analysis coverage
- **[`build_drm_index.py`](build_drm_index.py)** and **[`build_name_lists.py`](build_name_lists.py)**
  - Rebuild the data files bundled in [`io_scene_dxhr/data/`](../io_scene_dxhr/data/): the list of what each DRM holds, and the game names of animations, textures and bones
