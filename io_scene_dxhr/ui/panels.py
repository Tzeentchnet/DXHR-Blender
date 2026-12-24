"""3D Viewport N-Panel BIGFILE browser for DXHR."""

from __future__ import annotations

import os
import bpy

from .preferences import resolve_game_path


class DXHR_UL_filelist(bpy.types.UIList):
    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            flags = item.flags
            if "L" in flags:
                ico = "WORLD"
            elif "M" in flags:
                ico = "MESH_DATA"
            elif "A" in flags:
                ico = "ARMATURE_DATA"
            else:
                ico = "FILE"
            layout.label(text=item.display_name, icon=ico)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text="", icon="FILE_3D")


class DXHR_UL_anim_clips(bpy.types.UIList):
    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.prop(item, "selected", text="")
            row.label(text=item.name, icon="ACTION" if item.key_count > 1 else "POSE_HLT")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text="", icon="ACTION")


class DXHR_PT_main(bpy.types.Panel):
    bl_label = "Deus Ex: Human Revolution"
    bl_idname = "DXHR_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DXHR"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = context.scene.dxhr_props
        gpath = resolve_game_path(context)

        box = layout.box()
        if gpath:
            has_big = os.path.isfile(os.path.join(gpath, "BIGFILE.000"))
            mode_str = "BIGFILE.000" if has_big else "Unpacked"
            box.label(text=f"Source ({mode_str}): {os.path.basename(gpath.rstrip('/\\'))}", icon="CHECKMARK")
        else:
            box.label(text="Set DXHR Game Directory in Preferences", icon="ERROR")

        # Browser controls
        row = layout.row(align=True)
        row.prop(props, "search_query", text="", icon="VIEWZOOM")
        row.operator("dxhr.refresh_filelist", text="", icon="FILE_REFRESH")

        row = layout.row(align=True)
        row.prop(props, "category", text="")
        row.prop(props, "show_empty", text="", icon="HIDE_OFF" if props.show_empty else "HIDE_ON")

        layout.template_list(
            "DXHR_UL_filelist",
            "",
            props,
            "filelist_entries",
            props,
            "filelist_index",
            rows=7,
        )
        if not props.filelist_loaded:
            layout.label(text="Press Refresh to list DRMs", icon="INFO")
        elif len(props.filelist_entries) < props.filelist_total:
            layout.label(
                text=f"Showing {len(props.filelist_entries)} of {props.filelist_total}; refine search",
                icon="INFO",
            )

        # Import actions for selected entry
        col = layout.column(align=True)
        op_m = col.operator("dxhr.browser_import", text="Import Model / Prop", icon="MESH_DATA")
        op_m.mode = "MODEL"
        op_l = col.operator("dxhr.browser_import", text="Import Level / Unit", icon="WORLD")
        op_l.mode = "LEVEL"
        op_f = col.operator("dxhr.browser_import", text="Import Full Map", icon="WORLD_DATA")
        op_f.mode = "MAP"
        op_a = col.operator("dxhr.browser_import", text="Import Animations to Armature", icon="ARMATURE_DATA")
        op_a.mode = "ANIM"

        # Shared settings
        sbox = layout.box()
        sbox.label(text="Import Settings", icon="PREFERENCES")
        sbox.prop(props, "import_scale")
        row_m = sbox.row(align=True)
        row_m.prop(props, "import_skeleton")
        row_m.prop(props, "import_lods")
        row_l = sbox.row(align=True)
        row_l.prop(props, "import_linked_meshes")
        row_l.prop(props, "split_by_bone")
        sbox.prop(props, "model_permutations")

        abox = layout.box()
        abox.label(text="Animation Clips", icon="ACTION")
        abox.operator("dxhr.list_anim_clips", text="List Clips of Selected DRM", icon="FILE_REFRESH")
        cur = (
            props.filelist_entries[props.filelist_index].path
            if 0 <= props.filelist_index < len(props.filelist_entries)
            else ""
        )
        n_sel = 0
        if props.anim_clips:
            abox.template_list(
                "DXHR_UL_anim_clips",
                "",
                props,
                "anim_clips",
                props,
                "anim_clips_index",
                rows=6,
            )
            row = abox.row(align=True)
            for action, label in (("ALL", "All"), ("ANIMATED", "Animated"), ("NONE", "None")):
                row.operator("dxhr.anim_clips_select", text=label).action = action
            if cur != props.anim_clips_drm:
                abox.label(text="List is for another DRM; list again", icon="ERROR")
            else:
                n_sel = sum(1 for c in props.anim_clips if c.selected)
                if n_sel:
                    abox.label(text=f"Importing the {n_sel} ticked of {len(props.anim_clips)}", icon="INFO")
                else:
                    abox.label(text="None ticked; importing by Max Animations", icon="INFO")
        if not n_sel:
            abox.prop(props, "anim_max_count")
        row = abox.row(align=True)
        row.prop(props, "anim_events")
        row.prop(props, "anim_root_motion")

        lbox = layout.box()
        lbox.label(text="Level Options", icon="OUTLINER_COLLECTION")
        grid = lbox.grid_flow(columns=2, align=True)
        grid.prop(props, "lvl_cells")
        grid.prop(props, "lvl_streamgroups")
        grid.prop(props, "lvl_imf")
        grid.prop(props, "lvl_objects")
        grid.prop(props, "lvl_collision")
        grid.prop(props, "lvl_trigger_planes")
