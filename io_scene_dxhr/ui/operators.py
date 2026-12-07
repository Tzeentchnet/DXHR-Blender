"""Blender import operators and BIGFILE browser actions for DXHR."""

from __future__ import annotations

import os
import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..core.drm import load_bundled_filelist
from ..importers.animations import import_animations_from_db, import_animations_from_file
from ..importers.levels import LevelImportOptions, import_level_from_db
from ..importers.models import import_model_from_db, import_standalone_drm_file
from .preferences import (
    DEFAULT_IMPORT_SCALE,
    get_cached_db,
    get_default_scale,
    resolve_game_path,
)


def _resolve_operator_scale(operator: bpy.types.Operator, context: bpy.types.Context) -> float:
    if operator.properties.is_property_set("scale"):
        return float(operator.scale)
    return get_default_scale(context)


def _filter_paths(paths: list[str], query: str, category: str) -> list[str]:
    q = query.strip().lower()
    out: list[str] = []
    for p in paths:
        pl = p.lower()
        if not pl.endswith(".drm"):
            continue
        if q and q not in pl:
            continue
        if category == "ANIMS":
            if "anim" not in pl:
                continue
        elif category == "IMF":
            if not pl.startswith("pc-w\\imf\\") and "\\imf\\" not in pl:
                continue
        elif category == "LEVELS":
            if "\\" in pl.removeprefix("pc-w\\"):
                continue
            if any(k in pl for k in ("global", "player", "shader", "script", "cine")):
                continue
        elif category == "OBJECTS":
            if "\\imf\\" in pl or "streamgroups\\" in pl or "shaderlibs\\" in pl:
                continue
        out.append(p)
        if len(out) >= 1000:
            break
    return out


class DXHR_OT_refresh_filelist(bpy.types.Operator):
    bl_idname = "dxhr.refresh_filelist"
    bl_label = "Refresh DXHR File List"
    bl_description = "Populate the BIGFILE DRM browser list"

    def execute(self, context: bpy.types.Context):
        props = context.scene.dxhr_props
        all_paths = load_bundled_filelist()
        if not all_paths:
            gpath = resolve_game_path(context)
            if gpath:
                db = get_cached_db(gpath)
                if hasattr(db.fs, "filelist"):
                    all_paths = list(db.fs.filelist)

        filtered = _filter_paths(all_paths, props.search_query, props.category)
        props.filelist_entries.clear()
        for p in filtered:
            item = props.filelist_entries.add()
            item.path = p
            item.display_name = p.removeprefix("pc-w\\")
        props.filelist_index = 0
        props.filelist_loaded = True
        self.report({"INFO"}, f"Listed {len(filtered)} DRM entries")
        return {"FINISHED"}


class DXHR_OT_import_model(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.dxhr_model"
    bl_label = "Import DXHR Model (.drm)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".drm"
    filter_glob: StringProperty(default="*.drm", options={"HIDDEN"})

    archive_path: StringProperty(
        name="BIGFILE DRM Path",
        description="Optional path inside BIGFILE (e.g. pc-w\\cinematic_adamjensen_commando.drm)",
        default="",
    )
    scale: FloatProperty(
        name="Scale",
        description="Scale multiplier applied to DXHR coordinates on import",
        default=DEFAULT_IMPORT_SCALE,
        min=0.0001,
        max=100.0,
        soft_min=0.0001,
        soft_max=1.0,
        step=1,
        precision=4,
        options={"SKIP_SAVE"},
    )
    import_lods: BoolProperty(name="Import LODs", default=False)
    import_skeleton: BoolProperty(name="Import Skeleton", default=True)
    import_linked_meshes: BoolProperty(
        name="Import Linked Meshes",
        description="Import modular character kit parts onto the armature",
        default=True,
    )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        if not self.properties.is_property_set("scale"):
            self.scale = get_default_scale(context)
        return super().invoke(context, event)

    def execute(self, context: bpy.types.Context):
        gpath = resolve_game_path(context)
        scale = _resolve_operator_scale(self, context)
        if self.archive_path:
            if not gpath:
                self.report({"ERROR"}, "Set DXHR Game Directory in addon preferences")
                return {"CANCELLED"}
            db = get_cached_db(gpath)
            res = import_model_from_db(
                context,
                db,
                self.archive_path,
                scale=scale,
                import_lods=self.import_lods,
                import_skeleton=self.import_skeleton,
                import_linked_meshes=self.import_linked_meshes,
            )
            self.report(
                {"INFO"},
                f"Imported {len(res.meshes)} mesh(es), {len(res.armatures)} armature(s) from {self.archive_path}",
            )
            return {"FINISHED"}

        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({"ERROR"}, "Select a valid .drm file")
            return {"CANCELLED"}

        if gpath and self.filepath.lower().startswith(os.path.abspath(gpath).lower()):
            db = get_cached_db(gpath)
            rel = os.path.relpath(self.filepath, gpath)
            res = import_model_from_db(
                context,
                db,
                rel,
                scale=scale,
                import_lods=self.import_lods,
                import_skeleton=self.import_skeleton,
                import_linked_meshes=self.import_linked_meshes,
            )
        else:
            res = import_standalone_drm_file(
                context,
                self.filepath,
                scale=scale,
                import_lods=self.import_lods,
                import_skeleton=self.import_skeleton,
            )
        self.report({"INFO"}, f"Imported {len(res.meshes)} mesh(es)")
        return {"FINISHED"}


class DXHR_OT_import_level(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.dxhr_level"
    bl_label = "Import DXHR Level / Unit (.drm)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".drm"
    filter_glob: StringProperty(default="*.drm", options={"HIDDEN"})

    archive_path: StringProperty(
        name="BIGFILE Unit DRM Path",
        description="Unit DRM path inside BIGFILE (e.g. pc-w\\det_adam_apt_a.drm)",
        default="",
    )
    scale: FloatProperty(
        name="Scale",
        description="Scale multiplier applied to DXHR coordinates on import",
        default=DEFAULT_IMPORT_SCALE,
        min=0.0001,
        max=100.0,
        soft_min=0.0001,
        soft_max=1.0,
        step=1,
        precision=4,
        options={"SKIP_SAVE"},
    )
    load_cells: BoolProperty(name="Load Unit Cells", default=True)
    load_streamgroups: BoolProperty(name="Load Streamgroups", default=True)
    load_imf: BoolProperty(name="Load IMF Props", default=True)
    load_objects: BoolProperty(name="Load Interactive Objects", default=True)
    load_collision: BoolProperty(name="Load Collision Meshes", default=False)
    import_lods: BoolProperty(name="Import LODs", default=False)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        if not self.properties.is_property_set("scale"):
            self.scale = get_default_scale(context)
        return super().invoke(context, event)

    def execute(self, context: bpy.types.Context):
        gpath = resolve_game_path(context)
        if not gpath:
            self.report({"ERROR"}, "Set DXHR Game Directory in addon preferences")
            return {"CANCELLED"}
        db = get_cached_db(gpath)

        target = self.archive_path
        if not target and self.filepath:
            target = os.path.relpath(self.filepath, gpath) if self.filepath.lower().startswith(os.path.abspath(gpath).lower()) else os.path.basename(self.filepath)
        if not target:
            self.report({"ERROR"}, "No level DRM specified")
            return {"CANCELLED"}

        opts = LevelImportOptions(
            scale=_resolve_operator_scale(self, context),
            load_cells=self.load_cells,
            load_streamgroups=self.load_streamgroups,
            load_imf=self.load_imf,
            load_objects=self.load_objects,
            load_collision=self.load_collision,
            import_lods=self.import_lods,
        )
        res = import_level_from_db(context, db, target, opts)
        self.report(
            {"INFO"},
            f"Level {res.unit_name}: {res.cell_objects} cells, {res.streamgroup_objects} streamgroup, {res.imf_objects} IMF, {res.interactive_objects} objects",
        )
        return {"FINISHED"}


class DXHR_OT_import_animation(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.dxhr_animation"
    bl_label = "Import DXHR Animation (.drm)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".drm"
    filter_glob: StringProperty(default="*.drm", options={"HIDDEN"})

    archive_path: StringProperty(
        name="BIGFILE Anim DRM Path",
        description="Animation DRM inside BIGFILE (e.g. pc-w\\animation\\animlibs\\human.drm)",
        default="",
    )
    max_anims: IntProperty(name="Max Animations", default=10, min=1, max=500)
    fps: FloatProperty(name="FPS", default=30.0, min=1.0, max=240.0)

    def execute(self, context: bpy.types.Context):
        arm = context.active_object
        if arm is None or arm.type != "ARMATURE":
            self.report({"ERROR"}, "Select a target DXHR Armature object first")
            return {"CANCELLED"}

        if self.archive_path:
            gpath = resolve_game_path(context)
            if not gpath:
                self.report({"ERROR"}, "Set DXHR Game Directory in addon preferences")
                return {"CANCELLED"}
            db = get_cached_db(gpath)
            acts = import_animations_from_db(
                db, self.archive_path, arm, max_anims=self.max_anims, fps=self.fps
            )
        else:
            if not self.filepath or not os.path.isfile(self.filepath):
                self.report({"ERROR"}, "Select a valid .drm file")
                return {"CANCELLED"}
            acts = import_animations_from_file(
                self.filepath, arm, max_anims=self.max_anims, fps=self.fps
            )

        if not acts:
            self.report(
                {"WARNING"},
                "No compatible animations found in the selected DRM or its linked dependencies. "
                "Select an animation library under the Animations category (e.g. animation\\animlibs\\human.drm).",
            )
        else:
            self.report({"INFO"}, f"Imported {len(acts)} animation action(s) onto {arm.name}")
        return {"FINISHED"}


class DXHR_OT_browser_import(bpy.types.Operator):
    bl_idname = "dxhr.browser_import"
    bl_label = "Import Selected DXHR Asset"
    bl_options = {"REGISTER", "UNDO"}

    mode: StringProperty(default="MODEL")

    def execute(self, context: bpy.types.Context):
        props = context.scene.dxhr_props
        if not (0 <= props.filelist_index < len(props.filelist_entries)):
            self.report({"ERROR"}, "No DRM entry selected")
            return {"CANCELLED"}
        drm_path = props.filelist_entries[props.filelist_index].path
        gpath = resolve_game_path(context)
        if not gpath:
            self.report({"ERROR"}, "Set DXHR Game Directory in addon preferences")
            return {"CANCELLED"}
        db = get_cached_db(gpath)

        if self.mode == "MODEL":
            res = import_model_from_db(
                context,
                db,
                drm_path,
                scale=props.import_scale,
                import_lods=props.import_lods,
                import_skeleton=props.import_skeleton,
                import_linked_meshes=props.import_linked_meshes,
            )
            self.report({"INFO"}, f"Imported {len(res.meshes)} mesh(es) from {drm_path}")
        elif self.mode == "LEVEL":
            opts = LevelImportOptions(
                scale=props.import_scale,
                load_cells=props.lvl_cells,
                load_streamgroups=props.lvl_streamgroups,
                load_imf=props.lvl_imf,
                load_objects=props.lvl_objects,
                load_collision=props.lvl_collision,
                import_lods=props.import_lods,
            )
            res = import_level_from_db(context, db, drm_path, opts)
            self.report(
                {"INFO"},
                f"Level {res.unit_name}: {res.cell_objects} cells, {res.imf_objects} IMF, {res.interactive_objects} objects",
            )
        elif self.mode == "ANIM":
            arm = context.active_object
            if arm is None or arm.type != "ARMATURE":
                self.report({"ERROR"}, "Select a target DXHR Armature object first")
                return {"CANCELLED"}
            acts = import_animations_from_db(
                db, drm_path, arm, max_anims=props.anim_max_count
            )
            if not acts:
                self.report(
                    {"WARNING"},
                    "No compatible animations found in the selected DRM or its linked dependencies. "
                    "Select an animation library under the Animations category (e.g. animation\\animlibs\\human.drm).",
                )
            else:
                self.report({"INFO"}, f"Imported {len(acts)} animation(s) onto {arm.name}")

        return {"FINISHED"}
