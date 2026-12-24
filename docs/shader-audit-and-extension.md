# DX11 Shader Audit & Extension Guide

This document explains how `io_scene_dxhr` turns compiled Direct3D 11 (`ShaderLib`) bytecode and `MaterialBlob` data into Blender 5.2 shader node graphs, how to run the pure-Python shader audit without launching Blender, and how to extend support to new shader families, opcodes, or blend states in other DXHR levels and DLCs.

---

## 1. Architecture & Pipeline

Unlike traditional heuristic importers that guess texture roles from filenames or slot numbers, `io_scene_dxhr` symbolically executes each material's actual compiled DX11 pixel shader (`SHEX`/`SHDR`) and inspects its paired vertex shader:

```
MaterialBlob (typeid 10)
  ├── subMat4C[3] or subMat4C[8] (main shading pass)
  │     ├── ps_id ──► ShaderLib (typeid 9) ──► core/dxbc.py ──► DXBCProgram (PS)
  │     ├── vs_id ──► ShaderLib (typeid 9) ──► core/dxbc.py ──► DXBCProgram (VS)
  │     ├── psBufferData / vsBufferData ─────► Vector4 cb3 rows (u32 * 16 bytes)
  │     └── psTextureRef[] (endA / beginB / countB) ──► local, global, instance tN slots
  │
  ▼
importers/shader_analysis.py :: analyze_pixel_shader(...)
  └──► AnalyzedMaterial (base_color, emission, specular_tint, specular_power,
                         reflection_weight, normal, alpha, uses_uv2, uses_color,
                         is_glass, is_unlit, uses_global_light)
  │
  ▼
importers/materials.py :: MaterialRegistry + _ExprNodeCompiler
  └──► Blender 5.2 ShaderNodeTree (Principled BSDF / Emission+Transparent / Modulate)
```

If a standalone `.drm` lacks `ShaderLib` dependencies, `MaterialRegistry` falls back to `_build_fallback_material`, which still applies exact `blendStateC` classification, `PCD9` wrap flags, and `DXHR_Normal_Decode` (including OpenGL Y-flip).

---

## 2. Running the Pure-Python Shader Audit

`importers/textures.py` and `importers/materials.py` depend on `bpy`, whereas `core/bigfile.py`, `core/drm.py`, `core/dxbc.py`, and `importers/shader_analysis.py` are pure Python. Because importing `io_scene_dxhr` normally executes `io_scene_dxhr/__init__.py` (which imports Blender operators), [`docs/audit_shaders.py`](audit_shaders.py) uses a standard `types.ModuleType("io_scene_dxhr")` package shim so you can audit an entire level or prop in about a second using any Python 3.11+ interpreter.

### Common Commands

Audit an entire unit level (including streamgroups, IMFs, and `Intro` objects):

```powershell
python docs/audit_shaders.py "C:\path\to\DXHR" "pc-w\det_adam_apt_a.drm"
```

Inspect specific materials (PS/VS IDs, texture bindings, `cb3` rows, and analyzed channel flags):

```powershell
python docs/audit_shaders.py "C:\path\to\DXHR" "pc-w\det_adam_apt_a.drm" --mat 0x007e --mat 0x06fc --mat 0x078e
```

Filter by shader family or inspect only a standalone `.drm` without unit traversal:

```powershell
python docs/audit_shaders.py "C:\path\to\DXHR" "pc-w\det_adam_apt_a.drm" --family wetroad_v3
python docs/audit_shaders.py "C:\path\to\DXHR" "pc-w\jensen_trenchcoat.drm" --no-traverse --dump-unmapped
```

Find materials that analyzed to empty outputs (or check for unmapped SM4/SM5 opcodes):

```powershell
python docs/audit_shaders.py "C:\path\to\DXHR" "pc-w\det_adam_apt_a.drm" --show-empty --dump-unmapped
```

### Interpreting Audit Metrics

- **`DX11 ShaderLibs` / `DXBC Failures`**: Every `typeid == 9` section in `db.index` is unpacked from its `DXBCWrapper` (`0xBAADF00D`) and parsed with `parse_dxbc`. Both `extract` and `parse` should be `0`.
- **`missing-ps`**: The material's pixel shader isn't in any DRM the audit loaded. This is usually a limit of the audit, not of the importer: DRMs reached only as a dependency of another object are loaded without their own `shaderlibs` DRMs. Audit such a DRM directly to check its materials.
- **`geom analyzed` vs `non-geom`**: Non-geometry shaders (`shadowmesh`, `deferred_*`, `volspheremt`, `vollight`, `cc_*`, `depthblur_*`, `mediumblur_*`, `maxblur_*`, `fxaaconsole`, `3lcc_sat_vignette`, `postprocess`) either write G-buffer depth/stencil only or read `cb4` lighting volumes / full-screen render targets that evaluate to empty in forward material extraction.
- **`Empty geometry outputs`**: Geometry materials whose `base_color`, `emission`, `reflection_weight`, and `alpha` are all `None` indicate a shader pattern the symbolic analyzer collapsed to zero (for example, an unrecognized global buffer/constant convention or missing opcode).

---

## 3. How the Symbolic Analyzer Works

### 3.1 Constant Buffer Layout & Seeding

`analyze_pixel_shader` in [`io_scene_dxhr/importers/shader_analysis.py`](../io_scene_dxhr/importers/shader_analysis.py) seeds constant buffers according to `cdcRender/PCDX11StateManager.cpp` and `PCDX11Material.cpp`:

| Buffer | Engine Role | Analyzer Seeding & Purpose |
| :--- | :--- | :--- |
| `cb1` | `DrawableBuffer` (per-instance) | `cb1[0] = (1,1,1,1)` instance tint; `cb1[2] = (1,1,1,1)` instance opacity |
| `cb2` | `SceneBuffer` (frame/view) | `cb2[10] = (0,0,1,1)` (`_PROV_CAM`), `cb2[27..28] = 0` (cancel hemi ambient), `cb2[29] = 0` (disable distance fog), `cb2[33] = 0` (disable augmentation vision tint), `cb2[24] = 0` (time), `cb2[43] = 1`, `cb2[44] = (0,0,1,1)`, all other rows `1` |
| `cb3` | `MaterialBuffer` (per-material) | Rows `0..ps_rows-1` from `MaterialBlobSub::psBufferData`; instance rows `ps_first_row..+ps_num_rows` defaulted to `(1,1,1,1)` |
| `cb4` | `LightBuffer` (forward lights + AO) | Zeroed (`0,0,0,0`), so `if_nz cb4[62..68].x` forward point/spot loops and AO projectors are skipped cleanly |
| `cb5` | Per-instance user color | `(1,1,1,1)` (needed by `fullbright_instance_colored`) |

### 3.2 Texture Binding Ranges

From `MaterialBlobSub` in `MaterialData.h`, `psTextureRef` entries are ordered into three contiguous ranges:
1. `[0 .. ps_end_a)`: **Material-local textures** (`sec.s_id`, wrap mode from `PCD9` flags & 7, class `2D`/`CUBE`/`NORMAL`).
2. `[ps_end_a .. ps_begin_b)`: **Global engine textures** keyed by `fi = fallback_index & 0x1F`:
   - `fi == 10`: Scene depth buffer (seeded `1.0`).
   - `fi == 11`: SSAO buffer (seeded `1.0` so baked SSAO doesn't black out diffuse).
   - `fi == 12`: `DeferredBufferTexture` lighting accumulation (seeded `Sym("LIGHT")`). Note that DXHR encodes deferred lighting at **half scale** and multiplies `t_light * 2.0` inside shaders.
3. `[ps_begin_b .. ps_begin_b + ps_count_b)`: **Instance textures** resolved at runtime from `pInstanceTextures[fi - 1]` (used e.g. by `RenderTerrainGroup::m_instanceTextureIndices[4]`).

### 3.3 Vertex Shader UV & Attribute Conventions

- **UV2 Swapping**: DXHR vertex shaders routinely pack UV1 into `o_tc0.xy` and **swapped UV2 (`V, U`)** into `o_tc0.zw` (`mul o2.zw, v4.yyyx, cb3[1].yyyy`). `detect_vs_uv2_info(vs_prog)` checks the actual `TEXCOORD0` output write mask and swizzle in the vertex shader (`src.swizzle[2] == 1 and src.swizzle[3] == 0`), and `_extract_vs_uv_scales` applies any `vsBufferData` UV scale (`cb3[row]`).
- **Missing `TexCoord2` Fallback**: When a shader reads `.wz` / UV2 (`uses_uv2 == True`) on a mesh that omits `TexCoord2` in its `VertexDeclaration`, `meshes.py` adds a `TexCoord2` layer filled with a constant D3D `(0, 0)` (Blender `(0, 1)` after the V flip). The game feeds a constant to `TEXCOORD1` when the stream is absent; duplicating `TexCoord1` instead would tile UV2-mapped overlays across the mesh (e.g. the 32x32 hatch placeholder in `chr_skin`'s decal slot on hands).

### 3.4 Provenance Tracking, Normals, Specular, & Lighting Extraction

1. **TBN Normal Capture**: PS inputs `TEXCOORD2` (`N`), `TEXCOORD3` (`T`), and `TEXCOORD4` (`B`) are seeded as orthogonal unit basis vectors `(0,0,1)`, `(1,0,0)`, `(0,1,0)` carrying provenance bits `_PROV_N` (`4`), `_PROV_T` (`1`), and `_PROV_B` (`2`). The exact `mad`/`add` instruction where all three bits meet (`_PROV_T | _PROV_B | _PROV_N == 7`) captures the **pre-normalized tangent-space normal vector** `(nx_ts, ny_ts, nz_ts)`—automatically preserving `G * A` unpacking, deadzone clamps, negative strength flips (such as `2xdns_perchannel` `cb3[2].w = -1.0`), and multi-layer normal blends (`wetroad_v3`, `2xdns_*`) before replacing the working register with unit `N`.
2. **Specular & Reflection Isolation**: Camera direction `_PROV_CAM` + `_PROV_N` in `dp3` folds to `Sym("NDOTV")`; reflection vectors (`_PROV_REFL`) dotted against constant highlight directions followed by `log2 -> mul(power) -> exp2` capture `specular_power` and collapse to `Sym("SPEC_LOBE")`. `TexCube` samples produce `TexCube(slot, tex_id, ch)` substituted via `ENV_CUBE` during evaluation.
3. **Partial Evaluation Decomposition**:
   When decomposing `o0.rgb`, `partial_eval(..., drop_light_sat=True)` strips outer LDR output saturation (`_sat`) on expressions containing `Sym("LIGHT")` so specular and diffuse don't clamp together at `1.0`:
   - `emission` (`unlit`): `eval(LIGHT=0, SPEC_LOBE=0, ENV_CUBE=0)`
   - `base_color`: `eval(LIGHT=0.5, SPEC_LOBE=0, ENV_CUBE=0) - unlit` (`LIGHT = 0.5` cancels the deferred buffer's `2.0x` factor)
   - `specular_tint`: `eval(LIGHT=0.5, SPEC_LOBE=1, ENV_CUBE=0) - with_diff`
   - `reflection_weight`: `eval(LIGHT=0.5, SPEC_LOBE=0, ENV_CUBE=1) - with_diff`

---

## 4. Extending Shader & Material Support

When importing a new DXHR level or DLC (e.g. *The Missing Link* or Detroit streets) and encountering missing/incorrect materials:

### Step 1: Audit the Target DRM
Run `docs/audit_shaders.py` with `--dump-unmapped --show-empty` on the target `.drm`.

### Step 2: Adding New DXBC Opcodes
If `--dump-unmapped` reports `op_<num>` instructions:
1. Look up the opcode number in Microsoft's `D3D10_SB_OPCODE_TYPE` (`d3d11TokenizedProgramFormat.hpp`).
2. Add it to `OP_NAMES` in [`io_scene_dxhr/core/dxbc.py`](../io_scene_dxhr/core/dxbc.py).
3. Implement its symbolic behavior in `analyze_pixel_shader` inside [`io_scene_dxhr/importers/shader_analysis.py`](../io_scene_dxhr/importers/shader_analysis.py), always checking `n_ops = len(ins.operands)` first because instructions using dynamic relative indexing (`r0.x`) stop operand parsing early (`dxbc.py` `rep in (2, 3)`).

### Step 3: Supporting New CB Conventions or Global Slots
- If a shader uses an unhandled `SceneBuffer` row (`cb2[row]`) or new global `fi = fallback_index & 0x1F` slot, inspect the disassembly (using `parse_dxbc` or a quick print of `insns`) and add explicit seeding in `get_cb` or the `"global"` branch of `sample` in `shader_analysis.py`.
- Note the difference between **deadzone bypass** `div` (`saturate=False`, where `1 / 0` multiplies `add_sat(-|n|, 0) = 0`) and **soft-depth particle/planar fade** `div_sat` (`saturate=True`, where `pos_depth / 0.0 = +inf -> 1.0` in IEEE 754 D3D11, handled in `shader_analysis.py`).

### Step 4: Extending Blender 5.2 Graph Compilation
All Blender node building lives in [`io_scene_dxhr/importers/materials.py`](../io_scene_dxhr/importers/materials.py):
- **How expressions become nodes**: `_build_shader` picks the shader setup for the blend mode and calls `_ExprNodeCompiler`. Its `compile_rgb` handles colors: `compile_vector` builds one vector node for all three channels where they share the same operation, and falls back to `compile_scalar` for each channel where they don't. Vector nodes matter for import speed, because Blender re-runs the tree update for each node it adds. `_layout_nodes` then places the nodes in columns by their distance from the output.
- **New `Expr` ops**: Add the scalar case to `compile_scalar` (`_compile_unary` / `_compile_binary`), and a vector case to `_compile_vector_unary` / `_compile_vector_binary` if Blender has a matching vector node. An op without a vector case still works, with more nodes. DXBC `exp` and `log` are **base-2** `2^x` and `log2(x)`, not base-$e$.
- **Blender 5.2 `ShaderNodeMix` Rule**: `ShaderNodeMix` reuses socket names (`"Result"`, `"A"`, `"B"`) across multiple types. **Always index sockets numerically**:
  - `data_type = "FLOAT"`: `inputs[0]` (Factor), `inputs[2]` (A), `inputs[3]` (B) -> `outputs[0]` (Result).
  - `data_type = "RGBA"`: `inputs[0]` (Factor), `inputs[6]` (A), `inputs[7]` (B) -> `outputs[2]` (Result).
  - `data_type = "VECTOR"`: `inputs[0]` (Factor), `inputs[4]` (A), `inputs[5]` (B) -> `outputs[1]` (Result).
- **Clamping a vector**: Vector Math has no clamp option, so `saturate` on a vector uses `ShaderNodeMapRange` with `data_type = "FLOAT_VECTOR"` (`inputs[6]` -> `outputs[1]`, default range `0..1`).
- **Affine V-Flipped UVs**: Because `meshes.py` flips UVs on import (`v_bl = 1 - v_dx`), an affine shader transform `v_dx' = av * v_dx + bv` maps to `ShaderNodeMapping(vector_type='POINT')` via `Scale.y = av`, `Location.y = 1.0 - av - bv`.
- **Blend Modes (`blendStateC`)**: Add new `(src_blend, dst_blend, blend_op)` combinations in `_classify_blend_state` and `_build_shader`.

---

## 5. Documented Pitfalls & Verified Families

### Critical Findings Solved in Codebase
- **`MaterialBlobSub::psBufferSize` / `vsBufferSize` Units**: Offsets `0x1C` and `0x2C` store counts of **16-byte `Vector4` rows**, not byte lengths (`byte_len = rows * 16`).
- **Normal Maps (DXT1 `B=0` & OpenGL Y-Flip)**: In DXHR (even in DXT1 normal maps where `B=0` and `A=1`), shaders compute `ny_dx = (G * A) * 2 - 1`. Because Blender flips `V = 1 - V_dx` while geometry tangents follow DirectX UV space, tangent-space normal Y must be negated (`ny_gl = -ny_dx`, equivalently `G_gl = 1 - G * A`).
- **Vertex Color Encoding**: `Color1`/`Color2` attributes are stored as `B8G8R8A8` (`D3DCOLOR`). `meshes.py` swaps channels `[2, 1, 0, 3]` and uploads via linear `foreach_set("color", ...)` rather than `"color_srgb"`.
- **UV Short2 Scaling**: Only vertex attribute formats `19` and `20` (`short2`/`short4` snorm) scale by `15.999512` (from `PCDX11StreamDeclCache.cpp`); `float2` and `ushort2` UVs scale by `1.0`.

### Verified Shader Families in `pc-w\det_adam_apt_a.drm`

The audit of `pc-w\det_adam_apt_a.drm` and its streamgroups, IMFs and objects finds 465 DX11 materials and 1,413 `ShaderLib`s, with `0` DXBC failures, `0` unmapped opcodes and `0` analyzer failures:

- **380** geometry materials analyzed. **9** of them, all `fresnel_planar` or `fresnel_planar_scroll`, still report empty outputs.
- **17** non-geometry materials.
- **68** `missing-ps`, from 21 DRMs loaded only as dependencies of other objects. None are missing once the shader libraries of those DRMs are loaded too.

Families seen:

| Family | Capabilities / Roles Observed |
| :--- | :--- |
| `d`, `dn`, `ds`, `dns`, `da`, `dr`, `dnr`, `dnsr`, `basicdns` | Standard deferred-lit opaque/cutout/decal surfaces (`Principled BSDF`, `Coat Weight` for cubemap reflections, GGX roughness from `specular_power`) |
| `2xdns_perchannel`, `2xdns_rfl`, `2xdns`, `2d1n1r`, `2d1n1s` | Multi-layer material blending driven by `Color1` RGBA channels + mask map + `TexCoord1`/`TexCoord2` UV sets + dual normal blending |
| `wetroad_v3` | Vertex-color + mask-driven wet puddle blending, dual normal flatten toward `(0,0,1)`, darkened porous diffuse, high clearcoat specular over puddles |
| `basicglow`, `d_unlit`, `fullbright_instance_colored`, `advert_lcds`, `billboardfx_srt` | Self-illuminated emissive surfaces (`Emission Color`), scrolling/unlit monitors, instance-colored light fixtures |
| `parallax_lightpanel`, `parallax_lightpanel_dirt` | Hybrid lit diffuse + recessed emissive light panel (`Emission` + `Base Color` + normal map) |
| `epaper`, `window_fg_atlas` | Alpha-blended glowing UI/glass overlays with UV2 mask and cubemap reflections |
| `glass2`, `glass2_decal`, `fresnel_planar`, `fresnel_planar_scroll` | Grazing Fresnel (`1 - NdotV`) transparency/glow + high-power specular highlights (`glass2` at `p = 50`) |
| `modulate_decal`, `decal` | Multiplicative / `dst * (src + srcA)` grunge decals (`ShaderNodeBsdfTransparent`) |
| `lightbeamobj`, `lookat_fog` | Volumetric light cones and distance-faded additive beam cards (`ADDITIVE`: `Transparent + Emission`) |
