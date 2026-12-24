"""Addon preferences and scene state properties for io_scene_dxhr."""

from __future__ import annotations

import os
import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)

from ..core.drm import DRMDatabase
from ..importers.models import MODEL_PERMUTATION_ITEMS

DEFAULT_IMPORT_SCALE = 0.003

EVENTS_DESCRIPTION = (
    "Add each clip's sounds, prop attachments and gameplay triggers (the game's version of "
    "Unreal AnimNotifies) as pose markers on the action, and as JSON in its dxhr_events property"
)
ROOT_MOTION_DESCRIPTION = (
    "Store each clip's root motion (translation and rotation) and bounding box as custom "
    "properties on the action"
)


def get_addon_prefs(context: bpy.types.Context | None = None) -> DXHRPreferences | None:
    ctx = context or bpy.context
    prefs = getattr(ctx, "preferences", None)
    if prefs is None:
        return None
    addon = prefs.addons.get(__package__.rsplit(".", 1)[0])
    return addon.preferences if addon else None


def get_default_scale(context: bpy.types.Context | None = None) -> float:
    """Return the configured default import scale from Add-on Preferences."""
    prefs = get_addon_prefs(context)
    if prefs is not None:
        return float(prefs.default_scale)
    return DEFAULT_IMPORT_SCALE


def _on_default_scale_update(self, context: bpy.types.Context) -> None:
    """Clear per-scene scale overrides so open scenes reflect updated Preferences."""
    for scene in bpy.data.scenes:
        props = getattr(scene, "dxhr_props", None)
        if props is not None and props.is_property_set("import_scale_override"):
            props.property_unset("import_scale_override")


def _get_scene_import_scale(self) -> float:
    if self.is_property_set("import_scale_override"):
        return float(self.import_scale_override)
    return get_default_scale()


def _set_scene_import_scale(self, value: float) -> None:
    if abs(value - get_default_scale()) < 1e-9:
        if self.is_property_set("import_scale_override"):
            self.property_unset("import_scale_override")
    else:
        self.import_scale_override = value


# Steam app ids: Director's Cut first (matches the bundled filelist), then the original release.
_STEAM_APP_IDS = ("238010", "28050")
_detected_game_path: str | None = None


def _steam_roots() -> list[str]:
    roots: list[str] = []
    if os.name == "nt":
        try:
            import winreg

            for hive, key, value in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
            ):
                try:
                    with winreg.OpenKey(hive, key) as k:
                        roots.append(os.path.normpath(winreg.QueryValueEx(k, value)[0]))
                except OSError:
                    pass
        except ImportError:
            pass
    else:
        home = os.path.expanduser("~")
        roots += [
            os.path.join(home, ".steam", "steam"),
            os.path.join(home, ".local", "share", "Steam"),
            os.path.join(home, "Library", "Application Support", "Steam"),
        ]
    return [r for r in dict.fromkeys(roots) if os.path.isdir(r)]


def detect_game_path() -> str:
    """Find a Steam install of DXHR containing BIGFILE.000, or return ""."""
    libraries: list[str] = []
    for root in _steam_roots():
        libraries.append(root)
        vdf = os.path.join(root, "steamapps", "libraryfolders.vdf")
        try:
            with open(vdf, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split('"')
                    if len(parts) >= 4 and parts[1].lower() == "path":
                        libraries.append(os.path.normpath(parts[3].replace("\\\\", "\\")))
        except OSError:
            pass

    for lib in dict.fromkeys(libraries):
        steamapps = os.path.join(lib, "steamapps")
        for app_id in _STEAM_APP_IDS:
            manifest = os.path.join(steamapps, f"appmanifest_{app_id}.acf")
            try:
                with open(manifest, encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        parts = line.strip().split('"')
                        if len(parts) >= 4 and parts[1].lower() == "installdir":
                            cand = os.path.join(steamapps, "common", parts[3])
                            if os.path.isfile(os.path.join(cand, "BIGFILE.000")):
                                return cand
            except OSError:
                pass
    return ""


def _cached_detected_game_path() -> str:
    global _detected_game_path
    if _detected_game_path is None:
        _detected_game_path = detect_game_path()
    return _detected_game_path


def resolve_game_path(context: bpy.types.Context | None = None, override: str = "") -> str:
    """Return the game directory: explicit override, then Preferences, then a detected Steam install."""
    if override and os.path.exists(override):
        return override
    prefs = get_addon_prefs(context)
    if prefs and prefs.game_path:
        path = bpy.path.abspath(prefs.game_path)
        return path if os.path.exists(path) else ""
    return _cached_detected_game_path()


class DXHRPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__.rsplit(".", 1)[0]

    game_path: StringProperty(
        name="DXHR Game Directory",
        description="Folder containing BIGFILE.000..008 or unpacked pc-w/ directory. "
        "Leave empty to use an auto-detected Steam install",
        subtype="DIR_PATH",
        default="",
    )

    default_scale: FloatProperty(
        name="Default Import Scale",
        description="Scale multiplier applied to raw DXHR coordinates on import (0.003 scales ~612-unit human characters to ~1.84 m)",
        default=DEFAULT_IMPORT_SCALE,
        min=0.0001,
        max=100.0,
        soft_min=0.0001,
        soft_max=1.0,
        step=1,
        precision=4,
        update=_on_default_scale_update,
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        row = layout.row(align=True)
        row.prop(self, "game_path")
        row.operator("dxhr.detect_game_path", text="", icon="VIEWZOOM")
        if not self.game_path:
            detected = _cached_detected_game_path()
            layout.label(
                text=f"Auto-detected: {detected}" if detected else "No Steam install detected; set the folder manually",
                icon="INFO" if detected else "ERROR",
            )
        layout.prop(self, "default_scale")


class DXHRFileEntry(bpy.types.PropertyGroup):
    path: StringProperty(name="DRM Path")
    display_name: StringProperty(name="Name")
    flags: StringProperty(name="Content Flags")


class DXHRAnimClip(bpy.types.PropertyGroup):
    # name (from PropertyGroup) holds the label shown and searched in the clip list.
    section_id: IntProperty(name="Section ID")
    key_count: IntProperty(name="Keys")
    source: StringProperty(name="Animation DRM")
    selected: BoolProperty(name="Import", description="Import this clip", default=False)


def _on_browser_filter_update(self, context: bpy.types.Context) -> None:
    """Re-run the list filter when category / toggles change, once the list has been shown."""
    if not self.filelist_loaded:
        return
    from .operators import populate_filelist

    populate_filelist(context)


class DXHRSceneProperties(bpy.types.PropertyGroup):
    search_query: StringProperty(
        name="Search",
        description="Filter BIGFILE DRM entries by substring",
        default="",
        update=_on_browser_filter_update,
    )
    category: EnumProperty(
        name="Category",
        items=[
            ("LEVELS", "Levels", "Game level unit DRMs (e.g. det_adam_apt_a, sha_city_lowerworker)"),
            ("OBJECTS", "Characters & Objects", "Character, weapon and object DRMs"),
            ("IMF", "IMF Props", "Instantiated mesh files (pc-w\\imf\\...)"),
            ("ANIMS", "Animations", "DRMs that contain animation data"),
            ("ALL", "All DRMs", "Show all DRM files"),
        ],
        default="LEVELS",
        update=_on_browser_filter_update,
    )
    show_empty: BoolProperty(
        name="Show Empty DRMs",
        description="Also list DRMs with no meshes, animations or level data "
        "(shader libraries, cinematic streams, credits images, database tables)",
        default=False,
        update=_on_browser_filter_update,
    )
    filelist_entries: CollectionProperty(type=DXHRFileEntry)
    filelist_index: IntProperty(name="Active Entry", default=0)
    filelist_loaded: BoolProperty(default=False)
    filelist_total: IntProperty(default=0)

    import_scale_override: FloatProperty(
        name="Import Scale Override",
        default=DEFAULT_IMPORT_SCALE,
        min=0.0001,
        max=100.0,
        options={"HIDDEN"},
    )
    import_scale: FloatProperty(
        name="Scale",
        description="Scale multiplier applied on import (defaults to Default Import Scale in Add-on Preferences)",
        default=DEFAULT_IMPORT_SCALE,
        min=0.0001,
        max=100.0,
        soft_min=0.0001,
        soft_max=1.0,
        step=1,
        precision=4,
        get=_get_scene_import_scale,
        set=_set_scene_import_scale,
    )
    import_lods: BoolProperty(name="Import LODs", default=False)
    import_skeleton: BoolProperty(name="Import Skeleton", default=True)
    import_linked_meshes: BoolProperty(
        name="Linked Meshes",
        description="Import modular character kit parts (body, hands, legs, accessories) onto the armature",
        default=True,
    )
    model_permutations: EnumProperty(
        name="Permutations",
        description="How to handle models with multiple permutations (e.g. intact, damaged, and destroyed states)",
        items=MODEL_PERMUTATION_ITEMS,
        default="COLLECTIONS",
    )
    split_by_bone: BoolProperty(
        name="Separate Parts",
        description=(
            "Split each mesh into one object per bone. Rigid parts (e.g. turret base, head, "
            "barrels) are parented to their bone with the origin at the pivot and become the bone's "
            "custom shape, so clicking a part in Pose Mode selects its bone"
        ),
        default=False,
    )
    lvl_cells: BoolProperty(name="Cells", default=True)
    lvl_streamgroups: BoolProperty(name="Streamgroups", default=True)
    lvl_imf: BoolProperty(name="IMF Props", default=True)
    lvl_objects: BoolProperty(name="Interactive Objects", default=True)
    lvl_collision: BoolProperty(name="Collision Meshes", default=False)
    lvl_trigger_planes: BoolProperty(
        name="Trigger Planes",
        description="Import gameplay trigger planes (invisible in game, shown as flat textured sheets)",
        default=False,
    )
    anim_max_count: IntProperty(
        name="Max Animations",
        description="Clips to import when none are ticked in the clip list (lowest section IDs first)",
        default=10,
        min=1,
        max=1000,
    )
    anim_events: BoolProperty(
        name="Events",
        description=EVENTS_DESCRIPTION,
        default=False,
    )
    anim_root_motion: BoolProperty(
        name="Root Motion & Bounds",
        description=ROOT_MOTION_DESCRIPTION,
        default=False,
    )
    anim_clips: CollectionProperty(type=DXHRAnimClip)
    anim_clips_index: IntProperty(name="Active Clip", default=0)
    anim_clips_drm: StringProperty(
        name="Listed DRM", description="Browser DRM the clip list was built from", default=""
    )


_DB_CACHE: dict[str, DRMDatabase] = {}


def get_cached_db(game_path: str) -> DRMDatabase:
    norm = os.path.abspath(game_path)
    db = _DB_CACHE.get(norm)
    if db is None:
        db = DRMDatabase(norm)
        _DB_CACHE[norm] = db
    return db


def clear_db_cache() -> None:
    for db in _DB_CACHE.values():
        db.close()
    _DB_CACHE.clear()
