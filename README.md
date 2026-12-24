# Deus Ex: Human Revolution Importer (`io_scene_dxhr`) for Blender 5.2

<img src="docs/images/top-new-features.webp" alt="Top new features: animation events as pose markers, root motion and bounding boxes, event export with glTF or as JSON, faster imports, materials with half as many nodes, original game names, a searchable clip picker, and clips that no longer inherit the previous clip's pose">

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
- **Blender 5.2 Layered Actions & Slots**: Decodes `AnimFragment` (`typeid 2`) tracks (single-frame poses, tabulated, constant, and piecewise-linear `AnimDecoder` curves) into Blender 5.2 `Action` layers, strips, and `OBJECT` slots. Channels that don't change during a clip get a single key.
- **Animation Events and Root Motion** (optional): Imports the game's version of Unreal AnimNotifies as pose markers, and each clip's root motion and bounding box as custom properties. See [Animation events and root motion](#animation-events-and-root-motion).
- **Level / Unit Importer**: Imports unit terrain cells, void terrain, streamgroups, instanced IMF props, interactive `Intro` objects, and optional collision meshes and gameplay trigger planes (both off by default) organized into collections. **Import Full Map** imports every unit of the selected unit's map (as listed by its `__masterunit` DRM) into one `DXHR_Map_<map>` collection, sharing textures, materials and meshes across units. For single units and full maps, meshes that can't be read are skipped and counted instead of stopping the import.
- **Game Asset Names**: Imported animations, textures and bones are named the way the game's developers named them, instead of by numeric ID. See [Game asset names](#game-asset-names).
- **Animation Clip Picker**: **List Clips of Selected DRM** in the sidebar lists every clip a DRM (or the animation DRMs it links to) holds, with its game name, section ID and key count. Tick the clips to import. With none ticked, **Max Animations** clips are imported in section-ID order.
- **3D View BIGFILE Browser**: Searchable sidebar panel (`View3D > N-Panel > DXHR`) backed by the Director's Cut filelist, with Levels / Characters & Objects / IMF Props / Animations categories. DRMs with nothing importable (shader libraries, cinematic streams, credits images, database tables) are hidden unless the eye toggle is on. The classification comes from `io_scene_dxhr/data/drm_index_dc.txt.gz`, regenerated with `python docs/build_drm_index.py <game dir>`.

## Installation (Blender 5.2)
1. Download `io_scene_dxhr-1.0.15.zip` from the [latest release](https://github.com/Tzeentchnet/DXHR-Blender/releases/latest) and install it via **Edit > Preferences > Get Extensions > Install from Disk...** (or drag the zip into Blender). To rebuild it: `blender --command extension build --source-dir io_scene_dxhr --output-dir dist`.
2. Enable **Deus Ex: Human Revolution Importer** and set **DXHR Game Directory** to your installation folder containing `BIGFILE.000` (or an unpacked `pc-w/` folder). Left empty, the addon uses a Steam install it finds automatically (the magnifier button next to the field fills it in).
3. Use **File > Import > Deus Ex: HR ...** or the **DXHR** sidebar tab in the 3D Viewport.

## Game asset names

DRM files store animations, textures and bones by number only. The add-on ships name lists for the Director's Cut (in `io_scene_dxhr/data/`) and uses them to name what it imports:

| What | Before | Now |
|---|---|---|
| Animation actions (and the clip picker) | `jensen_trenchcoat_0x0571` | `aug_doublekill_back_a_npc1` |
| Texture images | `jensen_trenchcoat_1183_col` | `adam_jensen_trenchcoat_d_col` |
| Armature bones and vertex groups | `bone2`, `bone8` | `waistjoint`, `l_hipjoint` |

- This makes it easy to find a specific clip, such as a takedown, idle or cover move, among the hundreds a character DRM holds. The clip picker shows the name, section ID and key count, and its search box matches names and IDs.
- When two clips or textures share a file name, the name includes enough parent folders to tell them apart (`stungun/wpn_reload`). Clips cut from one source file keep their frame range (`m_plr_jump_56-end`).
- Each imported action and image also stores its full game source path in a `dxhr_source_path` custom property, and its ID in `dxhr_section_id` / `dxhr_tex_id`.
- Anything not in the lists keeps its numeric name. Some bones (for example cloth bones) have no ID and stay `bone<N>`.

The lists are the game's own `.ids` files, dumped from the **PS3 Director's Cut** by zemmyang. The `.ids` files in the PC release come from a different build and give wrong names. To rebuild the bundled lists from the dumps (`animlist_dc.txt`, `textures_dc.txt`, `boneid_dc.txt`), run `python docs/build_name_lists.py <dump folder>`.

## Animation events and root motion

Two checkboxes in the sidebar's **Animation Clips** box, also in the **File > Import** options for animations. Both are off by default.

**Events** imports what the game triggers during a clip: sounds, props attached to or removed from the hands, reloads, grenade throws and so on.

- Each event becomes a pose marker on the action, visible in the Action Editor.
- The action's `dxhr_events` custom property holds the same events as JSON, with these fields: `frame` (at 30 fps, from the start of the clip), `blender_frame`, `label`, `kind`, `id`, `param`, `flags`, `data`, and `sounds` (the sample names a sound event can play).
- Events past the end of a clip, which the game data does contain, are only in the JSON.
- The game files don't name the event types. Sounds, named events and props get their label from the event's own data. `Projectile release`, `Grenade out`, `Reload` and `Footstep` are inferred from the clips that use them. Anything else is labelled by number, such as `Event 1/63`. See the [format reference](docs/file-and-archive-formats.md#95-event-lists-typeid--7-subtypeid--19) for what is known about each.

**Root Motion & Bounds** stores `dxhr_root_delta` (how far the character moves over the clip), `dxhr_root_rotation` (radians) and `dxhr_bounds_min` / `dxhr_bounds_max` on the action. Distances use the import scale.

glTF export includes these properties when **Custom Properties** is ticked in its export options. FBX export drops them. To recreate the events as AnimNotifies in another engine, write them to a file from Blender's Text Editor:

```python
import bpy, json

clips = {a.name: json.loads(a["dxhr_events"]) for a in bpy.data.actions if "dxhr_events" in a}
with open(bpy.path.abspath("//dxhr_events.json"), "w", encoding="utf-8") as f:
    json.dump(clips, f, indent=1)
```

This writes `dxhr_events.json` next to the saved `.blend`. An event's time in seconds is `frame / 30`.

## Custom properties

Imported data keeps its game IDs and settings in custom properties, for use in scripts:

| On | Properties |
|---|---|
| Actions | `dxhr_anim_id`, `dxhr_section_id`, `dxhr_key_count`, `dxhr_source_path`, plus the optional ones [above](#animation-events-and-root-motion) |
| Armature objects | `dxhr_source_drm`, `dxhr_requested_drm` (when a different DRM was asked for), `dxhr_anim_ids` (clips the model lists) |
| Armature data | `dxhr_scale` (import scale), `dxhr_num_segments` |
| Bones | `dxhr_bone_index`, `dxhr_bone_id`, `dxhr_pivot` |
| Materials | `dxhr_mat_id`, `dxhr_shader_family`, `dxhr_blend_state`, `dxhr_blend_mode`, `dxhr_fade_mode`, `dxhr_flags`, `dxhr_uses_uv2`, `dxhr_uses_color` |
| Images | `dxhr_tex_id`, `dxhr_source_path` |

## Documentation

- [Documentation Index](docs/README.md)
- [DX11 Shader Audit & Extension Guide](docs/shader-audit-and-extension.md) (plus runnable [`docs/audit_shaders.py`](docs/audit_shaders.py))
- [DXHR File & Archive Formats Reference](docs/file-and-archive-formats.md)

## Credits

- **zemmyang**: dumped the PS3 base and Director's Cut name lists that give imported animations, textures and bones their game names ([#1](https://github.com/Tzeentchnet/DXHR-Blender/issues/1)).
- **Vincent Joyal**, Eidos-Montréal: [artwork](https://cdnb.artstation.com/p/assets/images/images/005/301/997/large/vincent-joyal-h-nsn-01.jpg) used, cropped and darkened, as the background of the new features image.

## License & Disclaimer

Released under the [GNU GPL v3.0 or later](LICENSE), as declared in `blender_manifest.toml`. The license does not cover the artwork behind the new features image, which belongs to its owners.

This is an unofficial fan project, not affiliated with or endorsed by Eidos-Montréal or Square Enix. The add-on includes no game assets (only lists of file and asset names, used for labels): it reads files from a copy of *Deus Ex: Human Revolution – Director's Cut* that you own. *Deus Ex* and all related assets are trademarks and property of their respective owners.
