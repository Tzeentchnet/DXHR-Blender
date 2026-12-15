# Deus Ex: Human Revolution Importer (`io_scene_dxhr`) for Blender 5.2

A Blender 5.2+ add-on / extension to import **Deus Ex: Human Revolution (Director's Cut)** models, skeletons, animations, materials, textures, and levels directly from `BIGFILE.000`..`BIGFILE.008` or unpacked `pc-w/` directories.

**[Download the latest release](https://github.com/Tzeentchnet/DXHR-Blender/releases/latest)** · Requires Blender 5.2+ and your own copy of the game.

## Gallery

All shots are headless Blender 5.2 EEVEE renders of the importer's output, with no manual material fixes (models imported with the primary permutation only).

| | |
|:---:|:---:|
| ![Adam Jensen](docs/images/character_jensen.png) | ![Lawrence Barrett, posed by an imported animation](docs/images/character_barrett.png) |
| **Character**: `cinematic_adamjensen_commando` (skinned mesh, armature, shader-driven materials) | **Animation**: `npc_barrett` posed mid-clip by an imported `AnimFragment` action |
| ![Combat rifle](docs/images/weapon_combatrifle.png) | ![Floor turret](docs/images/turret_floor.png) |
| **Weapon**: `weapon_combatrifle_npc` | **Separate Parts by Bone**: `turret_floor` split into bone-parented parts |
| ![Chiron Building lobby](docs/images/level_det_adam_apt_a.png) | ![Detroit hub, full map](docs/images/map_det_city.png) |
| **Level / Unit**: `det_adam_apt_a` (Chiron Building lobby; ceilings hidden for the shot) | **Import Full Map**: all 19 units of `det_city` (58k objects; light cards, trigger planes and skyline backdrops hidden for the shot) |

## Features
- **Direct BIGFILE & CDRM Support**: Reads multi-volume `BIGFILE.000`..`008` archives and `CDRM` zlib-compressed `.drm` sections without requiring external extraction.
- **Blender 5.2 Direct Texture Importing**: Converts `PCD9` textures directly in memory and packs DDS blobs via `Image.pack(data=..., data_len=...)` with zero temporary disk files, plus NumPy fallback decoding for specialized formats.
- **DX11 Shader-Driven Material Node Builder**: Loads `ShaderLib` (`typeid 9`) DXBC shaders, symbolically analyzes pixel/vertex shader constant buffers (`psBufferData`/`vsBufferData`), texture bindings, multi-layer vertex-color/UV2 blends, Fresnel glass, modulate decals, and OpenGL-flipped (`G * A`) normal maps into Blender 5.2 node graphs (with heuristic fallback for standalone DRMs).
- **NumPy-Accelerated Mesh & Skeleton Importer**: Decodes `RenderModel`, `RenderTerrain` (including per-group instance textures), and `CollisionMesh` vertex attributes, format-aware UVs, BGRA-to-linear vertex colors, normals, and skinning weights using NumPy strided views and `foreach_set` while filtering shadow-only primitive/terrain groups.
- **Separate Parts by Bone**: Optional model import mode that splits each mesh into one object per bone. Rigidly bound parts (e.g. the base, head, and barrels of `turret_floor`) are parented to their bone with the origin at the pivot and are used as the bone's custom shape, so clicking a part in Pose Mode selects its bone. Posing a bone carries its child parts along (e.g. the head takes both barrels with it), and imported DXHR animations still drive them.
- **Blender 5.2 Layered Actions & Slots**: Decodes `AnimFragment` (`typeid 2`) tracks (single-frame poses, tabulated, constant, and piecewise-linear `AnimDecoder` curves) into Blender 5.2 `Action` layers, strips, and `OBJECT` slots.
- **Level / Unit Importer**: Imports unit terrain cells, void terrain, streamgroups, instanced IMF props, interactive `Intro` objects, and optional collision meshes and gameplay trigger planes (both off by default) organized into collections. **Import Full Map** imports every unit of the selected unit's map (as listed by its `__masterunit` DRM) into one `DXHR_Map_<map>` collection, sharing textures, materials and meshes across units; meshes that can't be read are skipped and counted instead of stopping the import.
- **Animation Clip Picker**: **List Clips of Selected DRM** in the sidebar lists every clip a DRM (or the animation DRMs it links to) holds, with its section ID and key count. Tick the clips to import. With none ticked, **Max Animations** clips are imported in section-ID order.
- **3D View BIGFILE Browser**: Searchable sidebar panel (`View3D > N-Panel > DXHR`) backed by the Director's Cut filelist, with Levels / Characters & Objects / IMF Props / Animations categories. DRMs with nothing importable (shader libraries, cinematic streams, credits images, database tables) are hidden unless the eye toggle is on. The classification comes from `io_scene_dxhr/data/drm_index_dc.txt.gz`, regenerated with `python docs/build_drm_index.py <game dir>`.

## Installation (Blender 5.2)
1. Download `io_scene_dxhr-1.0.13.zip` from the [latest release](https://github.com/Tzeentchnet/DXHR-Blender/releases/latest) and install it via **Edit > Preferences > Get Extensions > Install from Disk...** (or drag the zip into Blender). To rebuild it: `blender --command extension build --source-dir io_scene_dxhr --output-dir dist`.
2. Enable **Deus Ex: Human Revolution Importer** and set **DXHR Game Directory** to your installation folder containing `BIGFILE.000` (or an unpacked `pc-w/` folder). Left empty, the addon uses a Steam install it finds automatically (the magnifier button next to the field fills it in).
3. Use **File > Import > Deus Ex: HR ...** or the **DXHR** sidebar tab in the 3D Viewport.

## Documentation

- [Documentation Index](docs/README.md)
- [DX11 Shader Audit & Extension Guide](docs/shader-audit-and-extension.md) (plus runnable [`docs/audit_shaders.py`](docs/audit_shaders.py))
- [DXHR File & Archive Formats Reference](docs/file-and-archive-formats.md)

## License & Disclaimer

Released under the [GNU GPL v3.0 or later](LICENSE), as declared in `blender_manifest.toml`.

This is an unofficial fan project, not affiliated with or endorsed by Eidos-Montréal or Square Enix. No game assets are included: the add-on reads files from a copy of *Deus Ex: Human Revolution – Director's Cut* that you own. *Deus Ex* and all related assets are trademarks and property of their respective owners.
