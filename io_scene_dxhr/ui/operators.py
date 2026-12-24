"""Blender import operators and BIGFILE browser actions for DXHR."""

from __future__ import annotations

import functools
import os
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..core.drm import load_bundled_drm_index, load_bundled_filelist
from ..core.names import anim_name
from ..importers.animations import (
    import_animations_from_db,
    import_animations_from_file,
    list_animation_clips,
)
from ..importers.levels import (
    LevelImportOptions,
    LevelImportResult,
    import_level_from_db,
    import_map_from_db,
)
from ..importers.models import MODEL_PERMUTATION_ITEMS, import_model_from_db, import_standalone_drm_file
from .preferences import (
    DEFAULT_IMPORT_SCALE,
    EVENTS_DESCRIPTION,
    ROOT_MOTION_DESCRIPTION,
    detect_game_path,
    get_addon_prefs,
    get_cached_db,
    get_default_scale,
    resolve_game_path,
)


def _resolve_operator_scale(operator: bpy.types.Operator, context: bpy.types.Context) -> float:
    if operator.properties.is_property_set("scale"):
        return float(operator.scale)
    return get_default_scale(context)


def _path_in_game(filepath: str, gpath: str) -> str | None:
    """Path of a file relative to the game directory, or None when it lies elsewhere."""
    if not gpath:
        return None
    try:
        rel = os.path.relpath(filepath, gpath)
    except ValueError:  # different drive
        return None
    return None if rel == os.pardir or rel.startswith(os.pardir + os.sep) else rel


def _report_errors(execute):
    """Show a missing or invalid DRM as an error message instead of a traceback."""

    @functools.wraps(execute)
    def wrapper(self, context: bpy.types.Context):
        try:
            return execute(self, context)
        except (FileNotFoundError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    return wrapper


def _event_summary(actions) -> str:
    """Tail for the import report: how many of the actions carry events."""
    with_events = sum(1 for act in actions if "dxhr_events" in act)
    return f"; {with_events} with events" if with_events else ""


def _report_level(operator: bpy.types.Operator, res: LevelImportResult) -> None:
    msg = (
        f"Level {res.unit_name}: {res.cell_objects} cells, {res.streamgroup_objects} streamgroup, "
        f"{res.imf_objects} IMF, {res.interactive_objects} objects"
    )
    if res.skipped_meshes:
        operator.report({"WARNING"}, f"{msg}; skipped {res.skipped_meshes} mesh(es) (see console)")
    else:
        operator.report({"INFO"}, msg)


MAX_LIST_ENTRIES = 2000

# Level unit DRMs sit directly under pc-w\ and start with a hub/mission prefix.
# Used only for DRMs missing from the bundled index (e.g. other game editions).
_LEVEL_PREFIXES = ("det_", "sha_", "pan_", "pic_", "sin_", "dlc_")


def _guess_flags(pl: str) -> str:
    """Name-based fallback classification for DRMs absent from the bundled index."""
    rel = pl.removeprefix("pc-w\\")
    stem = rel.removesuffix(".drm")
    if "\\" not in rel and stem.startswith(_LEVEL_PREFIXES) and not stem.endswith("_database"):
        return "L"
    if rel.startswith(("shaderlibs\\", "design_database\\", "audio\\", "art\\cinematics\\cinstream\\")):
        return ""
    if "anim" in rel:
        return "A"
    return "M"


def _filter_paths(
    paths: list[str],
    query: str,
    category: str,
    show_empty: bool = False,
    limit: int = MAX_LIST_ENTRIES,
) -> tuple[list[tuple[str, str]], int]:
    """Return ([(path, flags), ...] up to limit, total match count)."""
    index = load_bundled_drm_index()
    q = query.strip().lower()
    out: list[tuple[str, str]] = []
    total = 0
    for p in paths:
        pl = p.lower()
        if not pl.endswith(".drm"):
            continue
        if q and q not in pl:
            continue
        key = pl if pl.startswith("pc-w\\") else "pc-w\\" + pl
        flags = index.get(key)
        if flags is None:
            flags = _guess_flags(key)

        if category == "LEVELS":
            if "L" not in flags:
                continue
        elif category == "ANIMS":
            if "A" not in flags:
                continue
        elif category == "IMF":
            if "\\imf\\" not in key:
                continue
        elif category == "OBJECTS":
            if "L" in flags or "\\imf\\" in key or "\\streamgroups\\" in key or "\\shaderlibs\\" in key:
                continue

        if not flags and not show_empty:
            continue

        total += 1
        if len(out) < limit:
            out.append((p, flags))
    return out, total


def populate_filelist(context: bpy.types.Context) -> tuple[int, int]:
    """Refill the scene's DRM browser list from the current search/category. Returns (shown, total)."""
    props = context.scene.dxhr_props
    all_paths = load_bundled_filelist()
    if not all_paths:
        gpath = resolve_game_path(context)
        if gpath:
            db = get_cached_db(gpath)
            if hasattr(db.fs, "filelist"):
                all_paths = list(db.fs.filelist)

    filtered, total = _filter_paths(
        all_paths, props.search_query, props.category, props.show_empty
    )
    props.filelist_entries.clear()
    for p, flags in filtered:
        item = props.filelist_entries.add()
        item.path = p
        item.display_name = p.removeprefix("pc-w\\")
        item.flags = flags
    props.filelist_index = 0
    props.filelist_loaded = True
    props.filelist_total = total
    return len(filtered), total


class DXHR_OT_refresh_filelist(bpy.types.Operator):
    bl_idname = "dxhr.refresh_filelist"
    bl_label = "Refresh DXHR File List"
    bl_description = "Populate the BIGFILE DRM browser list"

    def execute(self, context: bpy.types.Context):
        shown, total = populate_filelist(context)
        if shown < total:
            self.report({"INFO"}, f"Listed {shown} of {total} DRM entries (refine the search to see more)")
        else:
            self.report({"INFO"}, f"Listed {total} DRM entries")
        return {"FINISHED"}


class DXHR_OT_detect_game_path(bpy.types.Operator):
    bl_idname = "dxhr.detect_game_path"
    bl_label = "Detect DXHR Install"
    bl_description = "Search Steam libraries for a DXHR install and fill in the game directory"

    def execute(self, context: bpy.types.Context):
        path = detect_game_path()
        if not path:
            self.report({"WARNING"}, "No Steam install of DXHR found; set the folder manually")
            return {"CANCELLED"}
        prefs = get_addon_prefs(context)
        if prefs is not None:
            prefs.game_path = path
        self.report({"INFO"}, f"Found DXHR at {path}")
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
    model_permutations: EnumProperty(
        name="Permutations",
        description="How to handle models with multiple permutations (e.g. intact, damaged, and destroyed states)",
        items=MODEL_PERMUTATION_ITEMS,
        default="COLLECTIONS",
    )
    split_by_bone: BoolProperty(
        name="Separate Parts by Bone",
        description=(
            "Split each mesh into one object per bone. Rigid parts (e.g. turret base, head, "
            "barrels) are parented to their bone with the origin at the pivot and become the bone's "
            "custom shape, so clicking a part in Pose Mode selects its bone"
        ),
        default=False,
    )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        if not self.properties.is_property_set("scale"):
            self.scale = get_default_scale(context)
        return super().invoke(context, event)

    @_report_errors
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
                model_permutations=self.model_permutations,
                split_by_bone=self.split_by_bone,
            )
            self.report(
                {"INFO"},
                f"Imported {len(res.meshes)} mesh(es), {len(res.armatures)} armature(s) from {self.archive_path}",
            )
            return {"FINISHED"}

        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({"ERROR"}, "Select a valid .drm file")
            return {"CANCELLED"}

        rel = _path_in_game(self.filepath, gpath)
        if rel is not None:
            db = get_cached_db(gpath)
            res = import_model_from_db(
                context,
                db,
                rel,
                scale=scale,
                import_lods=self.import_lods,
                import_skeleton=self.import_skeleton,
                import_linked_meshes=self.import_linked_meshes,
                model_permutations=self.model_permutations,
                split_by_bone=self.split_by_bone,
            )
        else:
            res = import_standalone_drm_file(
                context,
                self.filepath,
                scale=scale,
                import_lods=self.import_lods,
                import_skeleton=self.import_skeleton,
                model_permutations=self.model_permutations,
                split_by_bone=self.split_by_bone,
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
    load_trigger_planes: BoolProperty(
        name="Load Trigger Planes",
        description="Import gameplay trigger planes (invisible in game, shown as flat textured sheets)",
        default=False,
    )
    import_lods: BoolProperty(name="Import LODs", default=False)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        if not self.properties.is_property_set("scale"):
            self.scale = get_default_scale(context)
        return super().invoke(context, event)

    @_report_errors
    def execute(self, context: bpy.types.Context):
        gpath = resolve_game_path(context)
        if not gpath:
            self.report({"ERROR"}, "Set DXHR Game Directory in addon preferences")
            return {"CANCELLED"}
        db = get_cached_db(gpath)

        target = self.archive_path
        if not target and self.filepath:
            target = _path_in_game(self.filepath, gpath)
            if target is None:
                self.report(
                    {"ERROR"},
                    "Levels link to other game files; pick a DRM inside the DXHR Game Directory",
                )
                return {"CANCELLED"}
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
            load_trigger_planes=self.load_trigger_planes,
            import_lods=self.import_lods,
        )
        res = import_level_from_db(context, db, target, opts)
        _report_level(self, res)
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
    max_anims: IntProperty(name="Max Animations", default=10, min=1, max=1000)
    fps: FloatProperty(name="FPS", default=30.0, min=1.0, max=240.0)
    import_events: BoolProperty(name="Events", description=EVENTS_DESCRIPTION, default=False)
    import_root_motion: BoolProperty(
        name="Root Motion & Bounds", description=ROOT_MOTION_DESCRIPTION, default=False
    )

    @_report_errors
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
                db,
                self.archive_path,
                arm,
                max_anims=self.max_anims,
                fps=self.fps,
                import_events=self.import_events,
                import_root_motion=self.import_root_motion,
            )
        else:
            if not self.filepath or not os.path.isfile(self.filepath):
                self.report({"ERROR"}, "Select a valid .drm file")
                return {"CANCELLED"}
            acts = import_animations_from_file(
                self.filepath,
                arm,
                max_anims=self.max_anims,
                fps=self.fps,
                import_events=self.import_events,
                import_root_motion=self.import_root_motion,
            )

        if not acts:
            self.report(
                {"WARNING"},
                "No compatible animations found in the selected DRM or its linked dependencies. "
                "Select an animation library under the Animations category (e.g. animation\\animlibs\\human.drm).",
            )
        else:
            self.report({"INFO"}, f"Imported {len(acts)} animation action(s) onto {arm.name}{_event_summary(acts)}")
        return {"FINISHED"}


class DXHR_OT_browser_import(bpy.types.Operator):
    bl_idname = "dxhr.browser_import"
    bl_label = "Import Selected DXHR Asset"
    bl_options = {"REGISTER", "UNDO"}

    mode: StringProperty(default="MODEL")

    @_report_errors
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
                model_permutations=props.model_permutations,
                split_by_bone=props.split_by_bone,
            )
            self.report({"INFO"}, f"Imported {len(res.meshes)} mesh(es) from {drm_path}")
        elif self.mode in {"LEVEL", "MAP"}:
            opts = LevelImportOptions(
                scale=props.import_scale,
                load_cells=props.lvl_cells,
                load_streamgroups=props.lvl_streamgroups,
                load_imf=props.lvl_imf,
                load_objects=props.lvl_objects,
                load_collision=props.lvl_collision,
                load_trigger_planes=props.lvl_trigger_planes,
                import_lods=props.import_lods,
            )
            if self.mode == "MAP":
                return self._import_map(context, db, drm_path, opts)
            res = import_level_from_db(context, db, drm_path, opts)
            _report_level(self, res)
        elif self.mode == "ANIM":
            arm = context.active_object
            if arm is None or arm.type != "ARMATURE":
                self.report({"ERROR"}, "Select a target DXHR Armature object first")
                return {"CANCELLED"}
            ticked = (
                {c.section_id for c in props.anim_clips if c.selected}
                if props.anim_clips_drm == drm_path
                else set()
            )
            acts = import_animations_from_db(
                db,
                drm_path,
                arm,
                section_ids=ticked or None,
                max_anims=len(ticked) if ticked else props.anim_max_count,
                import_events=props.anim_events,
                import_root_motion=props.anim_root_motion,
            )
            if not acts:
                self.report(
                    {"WARNING"},
                    "No compatible animations found in the selected DRM or its linked dependencies. "
                    "Select an animation library under the Animations category (e.g. animation\\animlibs\\human.drm).",
                )
            else:
                self.report({"INFO"}, f"Imported {len(acts)} animation(s) onto {arm.name}{_event_summary(acts)}")

        return {"FINISHED"}

    def _import_map(self, context, db, drm_path, opts):
        wm = context.window_manager

        def progress(done: int, total: int, unit_path: str) -> None:
            if done == 0:
                wm.progress_begin(0, total)
            wm.progress_update(done)
            if unit_path:
                print(f"DXHR: importing unit {done + 1}/{total}: {unit_path}")

        try:
            res = import_map_from_db(context, db, drm_path, opts, progress=progress)
        finally:
            wm.progress_end()

        msg = (
            f"Map {res.map_name}: {len(res.units)} units, {res.total('cell_objects')} cells, "
            f"{res.total('imf_objects')} IMF, {res.total('interactive_objects')} objects"
        )
        if skipped := res.total("skipped_meshes"):
            msg += f"; skipped {skipped} mesh(es) (see console)"
        if res.failed_units:
            names = ", ".join(os.path.basename(p.replace("\\", "/")) for p, _e in res.failed_units)
            self.report({"WARNING"}, f"{msg}; failed units: {names} (see console)")
        else:
            self.report({"INFO"}, msg)
        return {"FINISHED"}


class DXHR_OT_list_anim_clips(bpy.types.Operator):
    bl_idname = "dxhr.list_anim_clips"
    bl_label = "List Animation Clips"
    bl_description = (
        "List the animation clips of the selected DRM (and the animation DRMs it links to), "
        "so you can tick the ones to import"
    )
    bl_options = {"REGISTER"}

    @_report_errors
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
        arm = context.active_object
        if arm is not None and arm.type != "ARMATURE":
            arm = None

        clips = list_animation_clips(db, drm_path, arm)

        props.anim_clips.clear()
        for base, s_id, keys in clips:
            item = props.anim_clips.add()
            kind = f"{keys} keys" if keys > 1 else "pose"
            game_name = anim_name(s_id)
            if game_name:
                item.name = f"{game_name}  (0x{s_id:04x}, {kind})"
            else:
                item.name = f"{base}_0x{s_id:04x}  ({kind})"
            item.section_id = s_id
            item.key_count = keys
            item.source = base
        props.anim_clips_index = 0
        props.anim_clips_drm = drm_path if clips else ""
        if clips:
            self.report({"INFO"}, f"Listed {len(clips)} clip(s); tick the ones to import")
        else:
            self.report({"WARNING"}, "No animation clips found for this DRM")
        return {"FINISHED"}


class DXHR_OT_anim_clips_select(bpy.types.Operator):
    bl_idname = "dxhr.anim_clips_select"
    bl_label = "Select Animation Clips"
    bl_description = "Tick or untick the listed animation clips"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(
        items=[
            ("ALL", "All", "Tick every clip"),
            ("NONE", "None", "Untick every clip"),
            ("ANIMATED", "Animated", "Tick only clips with more than one key (skip single-frame poses)"),
        ],
        default="ALL",
    )

    def execute(self, context: bpy.types.Context):
        for clip in context.scene.dxhr_props.anim_clips:
            if self.action == "ALL":
                clip.selected = True
            elif self.action == "NONE":
                clip.selected = False
            else:
                clip.selected = clip.key_count > 1
        return {"FINISHED"}
