"""Blender 5.2 Add-on for importing Deus Ex: Human Revolution assets."""

from __future__ import annotations

import bpy
from bpy.props import PointerProperty

from .importers.animations import register_action_range_sync, unregister_action_range_sync
from .ui.operators import (
    DXHR_OT_anim_clips_select,
    DXHR_OT_browser_import,
    DXHR_OT_detect_game_path,
    DXHR_OT_import_animation,
    DXHR_OT_import_level,
    DXHR_OT_import_model,
    DXHR_OT_list_anim_clips,
    DXHR_OT_refresh_filelist,
)
from .ui.panels import DXHR_PT_main, DXHR_UL_anim_clips, DXHR_UL_filelist
from .ui.preferences import (
    DXHRAnimClip,
    DXHRFileEntry,
    DXHRPreferences,
    DXHRSceneProperties,
    clear_db_cache,
)

bl_info = {
    "name": "Deus Ex: Human Revolution Importer",
    "author": "DXHR-Blender Contributors",
    "version": (1, 0, 15),
    "blender": (5, 2, 0),
    "location": "File > Import / View3D > Sidebar > DXHR",
    "description": "Import DXHR models, skeletons, animations, materials, textures, and levels",
    "category": "Import-Export",
}

_CLASSES = (
    DXHRPreferences,
    DXHRFileEntry,
    DXHRAnimClip,
    DXHRSceneProperties,
    DXHR_OT_refresh_filelist,
    DXHR_OT_detect_game_path,
    DXHR_OT_import_model,
    DXHR_OT_import_level,
    DXHR_OT_import_animation,
    DXHR_OT_browser_import,
    DXHR_OT_list_anim_clips,
    DXHR_OT_anim_clips_select,
    DXHR_UL_filelist,
    DXHR_UL_anim_clips,
    DXHR_PT_main,
)


def _menu_import_model(self, context):
    self.layout.operator(DXHR_OT_import_model.bl_idname, text="Deus Ex: HR Model (.drm)")


def _menu_import_level(self, context):
    self.layout.operator(DXHR_OT_import_level.bl_idname, text="Deus Ex: HR Level / Unit (.drm)")


def _menu_import_anim(self, context):
    self.layout.operator(DXHR_OT_import_animation.bl_idname, text="Deus Ex: HR Animation (.drm)")


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.dxhr_props = PointerProperty(type=DXHRSceneProperties)
    bpy.types.TOPBAR_MT_file_import.append(_menu_import_model)
    bpy.types.TOPBAR_MT_file_import.append(_menu_import_level)
    bpy.types.TOPBAR_MT_file_import.append(_menu_import_anim)
    register_action_range_sync()


def unregister() -> None:
    unregister_action_range_sync()
    bpy.types.TOPBAR_MT_file_import.remove(_menu_import_anim)
    bpy.types.TOPBAR_MT_file_import.remove(_menu_import_level)
    bpy.types.TOPBAR_MT_file_import.remove(_menu_import_model)
    if hasattr(bpy.types.Scene, "dxhr_props"):
        del bpy.types.Scene.dxhr_props
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    clear_db_cache()
