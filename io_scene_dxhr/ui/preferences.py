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

DEFAULT_IMPORT_SCALE = 0.003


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


def resolve_game_path(context: bpy.types.Context | None = None, override: str = "") -> str:
    if override and os.path.exists(override):
        return override
    prefs = get_addon_prefs(context)
    if prefs and prefs.game_path and os.path.exists(prefs.game_path):
        return prefs.game_path
    return ""


class DXHRPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__.rsplit(".", 1)[0]

    game_path: StringProperty(
        name="DXHR Game Directory",
        description="Folder containing BIGFILE.000..008 or unpacked pc-w/ directory",
        subtype="DIR_PATH",
        default=r"C:\Users\KENP\Downloads\LuaTools Depots\238010",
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
        layout.prop(self, "game_path")
        layout.prop(self, "default_scale")


class DXHRFileEntry(bpy.types.PropertyGroup):
    path: StringProperty(name="DRM Path")
    display_name: StringProperty(name="Name")


class DXHRSceneProperties(bpy.types.PropertyGroup):
    search_query: StringProperty(
        name="Search",
        description="Filter BIGFILE DRM entries by substring",
        default="",
    )
    category: EnumProperty(
        name="Category",
        items=[
            ("ALL", "All DRMs", "Show all DRM files"),
            ("LEVELS", "Levels / Units", "Top-level unit and scenario DRMs"),
            ("ANIMS", "Animations", "Animation library DRMs"),
            ("IMF", "IMF Props", "Instantiated mesh files (pc-w\\imf\\...)"),
            ("OBJECTS", "Characters & Objects", "Object and character DRMs"),
        ],
        default="ALL",
    )
    filelist_entries: CollectionProperty(type=DXHRFileEntry)
    filelist_index: IntProperty(name="Active Entry", default=0)
    filelist_loaded: BoolProperty(default=False)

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
    lvl_cells: BoolProperty(name="Cells", default=True)
    lvl_streamgroups: BoolProperty(name="Streamgroups", default=True)
    lvl_imf: BoolProperty(name="IMF Props", default=True)
    lvl_objects: BoolProperty(name="Interactive Objects", default=True)
    lvl_collision: BoolProperty(name="Collision Meshes", default=False)
    anim_max_count: IntProperty(name="Max Animations", default=10, min=1, max=500)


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
