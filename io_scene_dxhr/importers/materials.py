"""CDC MaterialBlob (typeid 10) parser and DX11-shader-driven Blender material builder."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import bpy

from ..core.drm import MissingReference, Reference, Section
from ..core.dxbc import SRV_DIM_TEXTURECUBE, DXBCProgram, extract_dxbc_from_shaderlib, parse_dxbc
from .shader_analysis import (
    AnalyzedMaterial,
    BinOp,
    Const,
    Expr,
    Select,
    Sym,
    Tex2D,
    TexBinding,
    TexCube,
    UnOp,
    analyze_pixel_shader,
    expr_to_float,
)
from .textures import TEX_CLASS_2D, TEX_CLASS_CUBE, TEX_CLASS_NORMAL, TextureRegistry


@dataclass
class TexRefEntry:
    tex_id: int
    mip_lod_bias: float
    category: int
    fallback_index: int
    slot_index: int
    filter_val: int


@dataclass
class SubMaterialInfo:
    index: int
    ps_id: int | None
    vs_id: int | None
    ps_end_a: int
    ps_begin_b: int
    ps_count_b: int
    tex_refs: list[TexRefEntry] = field(default_factory=list)
    ps_buffer_data: bytes = b""
    ps_first_row: int = 0
    ps_num_rows: int = 0
    vs_buffer_data: bytes = b""
    vs_first_row: int = 0
    vs_num_rows: int = 0


class ShaderRegistry:
    """Caches raw ShaderLib sections (typeid 9) and lazily parsed DXBC programs."""

    def __init__(self) -> None:
        self.raw_sections: dict[int, bytes] = {}
        self.names: dict[int, str] = {}
        self.cache: dict[tuple[int, int], DXBCProgram | None] = {}

    def register_section(self, sec: Section, drm_name: str = "") -> None:
        if sec.typeid == 9 and len(sec.payload) >= 16:
            if sec.s_id not in self.raw_sections:
                self.raw_sections[sec.s_id] = sec.payload
            if drm_name and sec.s_id not in self.names:
                self.names[sec.s_id] = drm_name

    def get_program(self, s_id: int | None, shader_index: int = 0) -> DXBCProgram | None:
        if s_id is None:
            return None
        key = (s_id, shader_index)
        if key in self.cache:
            return self.cache[key]
        payload = self.raw_sections.get(s_id)
        if payload is None:
            self.cache[key] = None
            return None
        extracted = extract_dxbc_from_shaderlib(payload, shader_index)
        if extracted is None:
            self.cache[key] = None
            return None
        prog = parse_dxbc(extracted[1])
        self.cache[key] = prog
        return prog

    def get_family(self, s_id: int | None) -> str:
        if s_id is None:
            return ""
        name = self.names.get(s_id, "")
        if not name:
            return ""
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        if base.endswith("_dx11.drm"):
            base = base[:-9]
        parts = base.rsplit("_", 1)
        if len(parts) == 2 and len(parts[1]) == 16:
            return parts[0]
        return base


def _ref_id(ref: Reference | MissingReference | None) -> int | None:
    if ref is None:
        return None
    return ref.get_id()


def _srgb_to_linear(c: float) -> float:
    if c <= 0.0:
        return 0.0
    if c <= 0.04045:
        return c / 12.92
    if c <= 1.0:
        return ((c + 0.055) / 1.055) ** 2.4
    return c ** 2.2


def _classify_blend_state(blend_c: int) -> tuple[str, int, int, int]:
    """Classify DXHR `blendStateC` into `(mode, blend_op, src_blend, dst_blend)`."""
    blend_enable = bool(blend_c & 1)
    blend_op = (blend_c >> 1) & 7
    src_blend = (blend_c >> 4) & 0xF
    dst_blend = (blend_c >> 8) & 0xF

    if not blend_enable:
        if (blend_c & 0x07000000) != 0x07000000:
            return "ALPHA_TEST", blend_op, src_blend, dst_blend
        return "OPAQUE", blend_op, src_blend, dst_blend

    if (src_blend == 0 and dst_blend == 2) or (src_blend == 6 and dst_blend == 4):
        return "MODULATE", blend_op, src_blend, dst_blend
    if dst_blend == 1:
        return "ADDITIVE", blend_op, src_blend, dst_blend
    return "ALPHA_BLEND", blend_op, src_blend, dst_blend


def _get_or_create_normal_decode_nodegroup() -> bpy.types.NodeTree:
    """Create reusable node group decoding DXHR normal (X=R, Y_dx=G*A) with OpenGL Y-flip."""
    ng_name = "DXHR_Normal_Decode"
    existing = bpy.data.node_groups.get(ng_name)
    if existing is not None:
        return existing

    ng = bpy.data.node_groups.new(ng_name, "ShaderNodeTree")
    ng.interface.new_socket(name="Color", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Alpha", in_out="INPUT", socket_type="NodeSocketFloat")
    s_scale = ng.interface.new_socket(name="Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_scale.default_value = 1.0
    ng.interface.new_socket(name="Normal", in_out="OUTPUT", socket_type="NodeSocketColor")

    nodes = ng.nodes
    links = ng.links

    n_in = nodes.new("NodeGroupInput")
    n_in.location = (-850, 0)
    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (700, 0)

    sep = nodes.new("ShaderNodeSeparateColor")
    sep.location = (-660, 120)
    links.new(n_in.outputs["Color"], sep.inputs["Color"])

    # g_mul_a = G * A
    ga = nodes.new("ShaderNodeMath")
    ga.operation = "MULTIPLY"
    ga.location = (-500, -40)
    links.new(sep.outputs["Green"], ga.inputs[0])
    links.new(n_in.outputs["Alpha"], ga.inputs[1])

    # nx_raw = R * 2 - 1
    nx_raw = nodes.new("ShaderNodeMapRange")
    nx_raw.location = (-340, 200)
    nx_raw.inputs["To Min"].default_value = -1.0
    nx_raw.inputs["To Max"].default_value = 1.0
    links.new(sep.outputs["Red"], nx_raw.inputs["Value"])

    # ny_dx = (G*A) * 2 - 1
    ny_dx = nodes.new("ShaderNodeMapRange")
    ny_dx.location = (-340, -40)
    ny_dx.inputs["To Min"].default_value = -1.0
    ny_dx.inputs["To Max"].default_value = 1.0
    links.new(ga.outputs["Value"], ny_dx.inputs["Value"])

    # nx^2 + ny^2 -> nz = sqrt(max(0, 1 - sum))
    nx2 = nodes.new("ShaderNodeMath")
    nx2.operation = "MULTIPLY"
    nx2.location = (-120, 220)
    links.new(nx_raw.outputs["Result"], nx2.inputs[0])
    links.new(nx_raw.outputs["Result"], nx2.inputs[1])

    ny2 = nodes.new("ShaderNodeMath")
    ny2.operation = "MULTIPLY"
    ny2.location = (-120, 60)
    links.new(ny_dx.outputs["Result"], ny2.inputs[0])
    links.new(ny_dx.outputs["Result"], ny2.inputs[1])

    sum_xy = nodes.new("ShaderNodeMath")
    sum_xy.operation = "ADD"
    sum_xy.location = (60, 140)
    links.new(nx2.outputs["Value"], sum_xy.inputs[0])
    links.new(ny2.outputs["Value"], sum_xy.inputs[1])

    one_minus = nodes.new("ShaderNodeMath")
    one_minus.operation = "SUBTRACT"
    one_minus.use_clamp = True
    one_minus.location = (220, 140)
    one_minus.inputs[0].default_value = 1.0
    links.new(sum_xy.outputs["Value"], one_minus.inputs[1])

    nz = nodes.new("ShaderNodeMath")
    nz.operation = "SQRT"
    nz.location = (380, 140)
    links.new(one_minus.outputs["Value"], nz.inputs[0])

    # Scale nx and flip+scale ny_gl = -ny_dx * Scale
    nx_s = nodes.new("ShaderNodeMath")
    nx_s.operation = "MULTIPLY"
    nx_s.location = (-120, -140)
    links.new(nx_raw.outputs["Result"], nx_s.inputs[0])
    links.new(n_in.outputs["Scale"], nx_s.inputs[1])

    neg_scale = nodes.new("ShaderNodeMath")
    neg_scale.operation = "MULTIPLY"
    neg_scale.location = (-340, -260)
    neg_scale.inputs[1].default_value = -1.0
    links.new(n_in.outputs["Scale"], neg_scale.inputs[0])

    ny_gl = nodes.new("ShaderNodeMath")
    ny_gl.operation = "MULTIPLY"
    ny_gl.location = (-120, -280)
    links.new(ny_dx.outputs["Result"], ny_gl.inputs[0])
    links.new(neg_scale.outputs["Value"], ny_gl.inputs[1])

    # Remap [-1, 1] -> [0, 1] for Blender tangent-space Normal Map
    r_01 = nodes.new("ShaderNodeMapRange")
    r_01.location = (180, -140)
    r_01.inputs["From Min"].default_value = -1.0
    r_01.inputs["From Max"].default_value = 1.0
    links.new(nx_s.outputs["Value"], r_01.inputs["Value"])

    g_01 = nodes.new("ShaderNodeMapRange")
    g_01.location = (180, -320)
    g_01.inputs["From Min"].default_value = -1.0
    g_01.inputs["From Max"].default_value = 1.0
    links.new(ny_gl.outputs["Value"], g_01.inputs["Value"])

    b_01 = nodes.new("ShaderNodeMapRange")
    b_01.location = (380, -40)
    b_01.inputs["From Min"].default_value = -1.0
    b_01.inputs["From Max"].default_value = 1.0
    links.new(nz.outputs["Value"], b_01.inputs["Value"])

    comb = nodes.new("ShaderNodeCombineColor")
    comb.location = (540, 0)
    links.new(r_01.outputs["Result"], comb.inputs["Red"])
    links.new(g_01.outputs["Result"], comb.inputs["Green"])
    links.new(b_01.outputs["Result"], comb.inputs["Blue"])
    links.new(comb.outputs["Color"], n_out.inputs["Normal"])

    return ng


def _read_submaterial(sub_idx: int, sub_ref: Reference | MissingReference | None) -> SubMaterialInfo | None:
    if not isinstance(sub_ref, Reference):
        return None
    ps = _ref_id(sub_ref.deref(0x00))
    vs = _ref_id(sub_ref.deref(0x04))
    tx = sub_ref.deref(0x18)
    cnt_b = sub_ref.u8(0x15)
    end_a = sub_ref.u8(0x16)
    beg_b = sub_ref.u8(0x17)

    ps_rows = sub_ref.u32(0x1C)
    ps_buf_ref = sub_ref.deref(0x20)
    ps_buf = b""
    if isinstance(ps_buf_ref, Reference) and ps_rows > 0:
        ps_byte_len = ps_rows * 16
        ps_buf = ps_buf_ref.section.payload[ps_buf_ref.offset : ps_buf_ref.offset + ps_byte_len]

    vs_rows = sub_ref.u32(0x2C)
    vs_buf_ref = sub_ref.deref(0x30)
    vs_buf = b""
    if isinstance(vs_buf_ref, Reference) and vs_rows > 0:
        vs_byte_len = vs_rows * 16
        vs_buf = vs_buf_ref.section.payload[vs_buf_ref.offset : vs_buf_ref.offset + vs_byte_len]

    ps_first = sub_ref.u8(0x34)
    ps_num = sub_ref.u8(0x35)
    vs_first = sub_ref.u8(0x36)
    vs_num = sub_ref.u8(0x37)

    refs: list[TexRefEntry] = []
    if isinstance(tx, Reference):
        total = min(max(end_a, beg_b + cnt_b), 16)
        for ri in range(total):
            base = ri * 16
            if tx.offset + base + 16 > len(tx.section.payload):
                break
            tex_ref = tx.deref(base)
            tex_id = tex_ref.get_id() if tex_ref is not None else tx.u32(base)
            mip_bias = tx.f32(base + 0x04)
            cat = tx.u32(base + 0x08)
            fb = tx.u8(base + 0x0C)
            slot = tx.u8(base + 0x0D)
            flt = tx.u16(base + 0x0E)
            refs.append(
                TexRefEntry(
                    tex_id=tex_id,
                    mip_lod_bias=mip_bias,
                    category=cat,
                    fallback_index=fb,
                    slot_index=slot,
                    filter_val=flt,
                )
            )
    return SubMaterialInfo(
        index=sub_idx,
        ps_id=ps,
        vs_id=vs,
        ps_end_a=end_a,
        ps_begin_b=beg_b,
        ps_count_b=cnt_b,
        tex_refs=refs,
        ps_buffer_data=ps_buf,
        ps_first_row=ps_first,
        ps_num_rows=ps_num,
        vs_buffer_data=vs_buf,
        vs_first_row=vs_first,
        vs_num_rows=vs_num,
    )


def _match_affine_uv(e: Expr) -> tuple[str, float, float] | None:
    """Match `a * UVn_C + b` -> `(sym_name, a, b)` or None."""
    if isinstance(e, Sym) and e.name in ("UV1_U", "UV1_V", "UV2_U", "UV2_V"):
        return e.name, 1.0, 0.0
    if isinstance(e, BinOp) and e.op == "mul":
        cf = expr_to_float(e.a)
        if cf is not None and isinstance(e.b, Sym) and e.b.name in ("UV1_U", "UV1_V", "UV2_U", "UV2_V"):
            return e.b.name, cf, 0.0
        cf2 = expr_to_float(e.b)
        if cf2 is not None and isinstance(e.a, Sym) and e.a.name in ("UV1_U", "UV1_V", "UV2_U", "UV2_V"):
            return e.a.name, cf2, 0.0
    if isinstance(e, BinOp) and e.op == "add":
        cf = expr_to_float(e.a)
        if cf is not None:
            inner = _match_affine_uv(e.b)
            if inner is not None:
                return inner[0], inner[1], inner[2] + cf
        cf2 = expr_to_float(e.b)
        if cf2 is not None:
            inner = _match_affine_uv(e.a)
            if inner is not None:
                return inner[0], inner[1], inner[2] + cf2
    return None


def _match_rgb_tex_sample(
    r: Expr, g: Expr, b: Expr
) -> tuple[Tex2D, tuple[float, float, float]] | None:
    """Detect direct RGB texture read or `tint * Tex2D` where all 3 channels share one sample."""
    def _unwrap(ch_e: Expr) -> tuple[Tex2D, float] | None:
        if isinstance(ch_e, Tex2D):
            return ch_e, 1.0
        if isinstance(ch_e, BinOp) and ch_e.op == "mul":
            cf = expr_to_float(ch_e.a)
            if cf is not None and isinstance(ch_e.b, Tex2D):
                return ch_e.b, cf
            cf2 = expr_to_float(ch_e.b)
            if cf2 is not None and isinstance(ch_e.a, Tex2D):
                return ch_e.a, cf2
        return None

    ur, ug, ub = _unwrap(r), _unwrap(g), _unwrap(b)
    if ur is None or ug is None or ub is None:
        return None
    tr, kr = ur
    tg, kg = ug
    tb, kb = ub
    if (
        tr.tex_id == tg.tex_id == tb.tex_id
        and tr.channel == 0
        and tg.channel == 1
        and tb.channel == 2
        and tr.u == tg.u == tb.u
        and tr.v == tg.v == tb.v
    ):
        return tr, (kr, kg, kb)
    return None


class _ExprNodeCompiler:
    """Compiles symbolic `Expr` AST trees into compact Blender 5.2 shader nodes."""

    def __init__(
        self,
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
        tex_registry: TextureRegistry,
        basename: str,
    ) -> None:
        self.nodes = nodes
        self.links = links
        self.tex_registry = tex_registry
        self.basename = basename

        # Keyed by the expression itself: Expr nodes hash and compare structurally, so equal
        # subexpressions built separately by the shader analysis share one set of nodes.
        self._scalar_cache: dict[tuple[Expr, str], tuple[bpy.types.NodeSocket | None, float]] = {}
        self._uv_sep_cache: dict[str, tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]] = {}
        self._col_attr_node: bpy.types.ShaderNodeAttribute | None = None
        self._col_sep_node: bpy.types.ShaderNodeSeparateColor | None = None
        self._tex_cache: dict[tuple[int, Expr, Expr, str], bpy.types.ShaderNodeTexImage] = {}
        self._tex_sep_cache: dict[bpy.types.ShaderNodeTexImage, bpy.types.ShaderNodeSeparateColor] = {}
        self._ndotv_sock: bpy.types.NodeSocket | None = None
        self._nx_y = 0

    def _next_x(self) -> int:
        self._nx_y -= 1
        return -900 + (self._nx_y % 4) * 140

    def _new_math(
        self,
        op: str,
        a: tuple[bpy.types.NodeSocket | None, float],
        b: tuple[bpy.types.NodeSocket | None, float] | None = None,
        *,
        use_clamp: bool = False,
        x: int = -400,
        y: int = 0,
    ) -> tuple[bpy.types.NodeSocket, float]:
        m = self.nodes.new("ShaderNodeMath")
        m.operation = op
        if use_clamp:  # every RNA write re-runs the node tree update; False is the default
            m.use_clamp = True
        m.location = (x, y)
        if a[0] is not None:
            self.links.new(a[0], m.inputs[0])
        else:
            m.inputs[0].default_value = a[1]
        if b is not None:
            if b[0] is not None:
                self.links.new(b[0], m.inputs[1])
            else:
                m.inputs[1].default_value = b[1]
        return m.outputs[0], 0.0

    def _get_uv_sep(self, layer_name: str) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
        cached = self._uv_sep_cache.get(layer_name)
        if cached is not None:
            return cached
        uv = self.nodes.new("ShaderNodeUVMap")
        uv.uv_map = layer_name
        uv.location = (-1350, 100 if layer_name == "TexCoord1" else -120)
        sep = self.nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-1160, 100 if layer_name == "TexCoord1" else -120)
        self.links.new(uv.outputs["UV"], sep.inputs["Vector"])
        # Note: mesh stores v_blender = 1 - v_dx, so v_dx = 1 - sep.Y
        inv_v = self.nodes.new("ShaderNodeMath")
        inv_v.operation = "SUBTRACT"
        inv_v.location = (-980, (100 if layer_name == "TexCoord1" else -120) - 60)
        inv_v.inputs[0].default_value = 1.0
        self.links.new(sep.outputs["Y"], inv_v.inputs[1])
        pair = (sep.outputs["X"], inv_v.outputs[0])
        self._uv_sep_cache[layer_name] = pair
        return pair

    def _get_col_attr(self) -> tuple[bpy.types.ShaderNodeAttribute, bpy.types.ShaderNodeSeparateColor]:
        if self._col_attr_node is None:
            attr = self.nodes.new("ShaderNodeAttribute")
            attr.attribute_name = "Color1"
            attr.location = (-1250, -340)
            sep = self.nodes.new("ShaderNodeSeparateColor")
            sep.location = (-1040, -340)
            self.links.new(attr.outputs["Color"], sep.inputs["Color"])
            self._col_attr_node = attr
            self._col_sep_node = sep
        assert self._col_sep_node is not None
        return self._col_attr_node, self._col_sep_node

    def _get_ndotv(self) -> bpy.types.NodeSocket:
        if self._ndotv_sock is not None:
            return self._ndotv_sock
        geom = self.nodes.new("ShaderNodeNewGeometry")
        geom.location = (-1150, -540)
        dot = self.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.location = (-940, -540)
        self.links.new(geom.outputs["Normal"], dot.inputs[0])
        self.links.new(geom.outputs["Incoming"], dot.inputs[1])
        cl = self.nodes.new("ShaderNodeClamp")
        cl.location = (-740, -540)
        self.links.new(dot.outputs["Value"], cl.inputs["Value"])
        self._ndotv_sock = cl.outputs["Result"]
        return self._ndotv_sock

    def _get_tex_node(self, tex: Tex2D, colorspace: str) -> bpy.types.ShaderNodeTexImage | None:
        if tex.tex_id == 0:
            return None
        key = (tex.tex_id, tex.u, tex.v, colorspace)
        cached = self._tex_cache.get(key)
        if cached is not None:
            return cached

        loaded = self.tex_registry.get_or_load(tex.tex_id, self.basename, colorspace)
        if loaded is None or loaded.image is None:
            return None

        tnode = self.nodes.new("ShaderNodeTexImage")
        tnode.image = loaded.image
        tnode.extension = "EXTEND" if (loaded.wrap_flags & 3) == 0 else "REPEAT"
        tnode.label = f"id=0x{tex.tex_id:04x} slot={tex.slot} ({colorspace})"
        tnode.location = (-720, 320 - len(self._tex_cache) * 260)

        # Build UV vector: fast UVMap + Mapping for affine, general CombineXYZ otherwise
        au = _match_affine_uv(tex.u)
        av = _match_affine_uv(tex.v)
        if (
            au is not None
            and av is not None
            and au[0].endswith("_U")
            and av[0].endswith("_V")
            and au[0][:3] == av[0][:3]
        ):
            layer_name = "TexCoord1" if au[0].startswith("UV1") else "TexCoord2"
            uv_map = self.nodes.new("ShaderNodeUVMap")
            uv_map.uv_map = layer_name
            uv_map.location = (-1180, tnode.location[1])
            _, au_s, bu_o = au
            _, av_s, bv_o = av
            if abs(au_s - 1.0) < 1e-5 and abs(av_s - 1.0) < 1e-5 and abs(bu_o) < 1e-5 and abs(bv_o) < 1e-5:
                self.links.new(uv_map.outputs["UV"], tnode.inputs["Vector"])
            else:
                mapping = self.nodes.new("ShaderNodeMapping")
                mapping.vector_type = "POINT"
                mapping.location = (-960, tnode.location[1])
                mapping.inputs["Scale"].default_value = (au_s, av_s, 1.0)
                mapping.inputs["Location"].default_value = (bu_o, 1.0 - av_s - bv_o, 0.0)
                self.links.new(uv_map.outputs["UV"], mapping.inputs["Vector"])
                self.links.new(mapping.outputs["Vector"], tnode.inputs["Vector"])
        else:
            su = self.compile_scalar(tex.u, "Non-Color")
            sv = self.compile_scalar(tex.v, "Non-Color")
            # Convert DX V -> Blender V = 1 - sv
            sv_bl = self._new_math("SUBTRACT", (None, 1.0), sv, x=-980, y=int(tnode.location[1]) - 60)
            comb = self.nodes.new("ShaderNodeCombineXYZ")
            comb.location = (-860, tnode.location[1])
            if su[0] is not None:
                self.links.new(su[0], comb.inputs["X"])
            else:
                comb.inputs["X"].default_value = su[1]
            self.links.new(sv_bl[0], comb.inputs["Y"])
            self.links.new(comb.outputs["Vector"], tnode.inputs["Vector"])

        self._tex_cache[key] = tnode
        return tnode

    def compile_scalar(
        self, e: Expr, default_cs: str = "Non-Color"
    ) -> tuple[bpy.types.NodeSocket | None, float]:
        ckey = (e, default_cs)
        cached = self._scalar_cache.get(ckey)
        if cached is not None:
            return cached

        res: tuple[bpy.types.NodeSocket | None, float]
        if isinstance(e, Const):
            res = (None, e.val)
        elif isinstance(e, Sym):
            if e.name == "UV1_U":
                res = (self._get_uv_sep("TexCoord1")[0], 0.0)
            elif e.name == "UV1_V":
                res = (self._get_uv_sep("TexCoord1")[1], 0.0)
            elif e.name == "UV2_U":
                res = (self._get_uv_sep("TexCoord2")[0], 0.0)
            elif e.name == "UV2_V":
                res = (self._get_uv_sep("TexCoord2")[1], 0.0)
            elif e.name in ("COL_R", "COL_G", "COL_B"):
                _, sep = self._get_col_attr()
                ch = {"COL_R": "Red", "COL_G": "Green", "COL_B": "Blue"}[e.name]
                res = (sep.outputs[ch], 0.0)
            elif e.name == "COL_A":
                attr, _ = self._get_col_attr()
                res = (attr.outputs["Alpha"], 0.0)
            elif e.name == "NDOTV":
                res = (self._get_ndotv(), 0.0)
            else:
                res = (None, 1.0)
        elif isinstance(e, TexCube):
            res = (None, 1.0)
        elif isinstance(e, Tex2D):
            cs = "Non-Color" if (e.is_normal or e.channel == 3) else default_cs
            tnode = self._get_tex_node(e, cs)
            if tnode is None:
                res = (None, 1.0 if e.channel == 3 else 0.0)
            elif e.channel == 3:
                res = (tnode.outputs["Alpha"], 0.0)
            else:
                sep = self._tex_sep_cache.get(tnode)
                if sep is None:
                    sep = self.nodes.new("ShaderNodeSeparateColor")
                    sep.location = (tnode.location[0] + 270, tnode.location[1] - 40)
                    self.links.new(tnode.outputs["Color"], sep.inputs["Color"])
                    self._tex_sep_cache[tnode] = sep
                res = (sep.outputs[e.channel], 0.0)
        elif isinstance(e, UnOp):
            sa = self.compile_scalar(e.a, default_cs)
            x = -460
            if e.op == "neg":
                res = self._new_math("MULTIPLY", sa, (None, -1.0), x=x)
            elif e.op == "abs":
                res = self._new_math("ABSOLUTE", sa, x=x)
            elif e.op == "sat":
                cl = self.nodes.new("ShaderNodeClamp")
                cl.location = (x, 0)
                if sa[0] is not None:
                    self.links.new(sa[0], cl.inputs["Value"])
                else:
                    cl.inputs["Value"].default_value = sa[1]
                res = (cl.outputs["Result"], 0.0)
            elif e.op == "sqrt":
                res = self._new_math("SQRT", sa, x=x)
            elif e.op == "rsq":
                sq = self._new_math("SQRT", sa, x=x - 80)
                res = self._new_math("DIVIDE", (None, 1.0), sq, x=x)
            elif e.op == "exp":
                res = self._new_math("POWER", (None, 2.0), sa, x=x)
            elif e.op == "log":
                res = self._new_math("LOGARITHM", sa, (None, 2.0), x=x)
            elif e.op == "frc":
                res = self._new_math("FRACT", sa, x=x)
            elif e.op == "round_ni":
                res = self._new_math("FLOOR", sa, x=x)
            elif e.op == "round_pi":
                res = self._new_math("CEIL", sa, x=x)
            elif e.op == "round_z":
                res = self._new_math("TRUNC", sa, x=x)
            elif e.op == "round_ne":
                res = self._new_math("ROUND", sa, x=x)
            elif e.op == "sin":
                res = self._new_math("SINE", sa, x=x)
            elif e.op == "cos":
                res = self._new_math("COSINE", sa, x=x)
            else:
                res = sa
        elif isinstance(e, BinOp):
            sa = self.compile_scalar(e.a, default_cs)
            sb = self.compile_scalar(e.b, default_cs)
            x = -360
            op_map = {
                "add": "ADD",
                "mul": "MULTIPLY",
                "div": "DIVIDE",
                "min": "MINIMUM",
                "max": "MAXIMUM",
                "lt": "LESS_THAN",
            }
            if e.op in op_map:
                res = self._new_math(op_map[e.op], sa, sb, x=x)
            elif e.op == "ge":
                lt = self._new_math("LESS_THAN", sa, sb, x=x - 80)
                res = self._new_math("SUBTRACT", (None, 1.0), lt, x=x)
            elif e.op in ("eq", "ne"):
                cmp_node = self.nodes.new("ShaderNodeMath")
                cmp_node.operation = "COMPARE"
                cmp_node.location = (x, 0)
                if sa[0] is not None:
                    self.links.new(sa[0], cmp_node.inputs[0])
                else:
                    cmp_node.inputs[0].default_value = sa[1]
                if sb[0] is not None:
                    self.links.new(sb[0], cmp_node.inputs[1])
                else:
                    cmp_node.inputs[1].default_value = sb[1]
                cmp_node.inputs[2].default_value = 1e-4
                if e.op == "eq":
                    res = (cmp_node.outputs[0], 0.0)
                else:
                    res = self._new_math("SUBTRACT", (None, 1.0), (cmp_node.outputs[0], 0.0), x=x + 80)
            else:
                res = sa
        elif isinstance(e, Select):
            sc = self.compile_scalar(e.cond, default_cs)
            sa = self.compile_scalar(e.a, default_cs)
            sb = self.compile_scalar(e.b, default_cs)
            mix = self.nodes.new("ShaderNodeMix")
            mix.data_type = "FLOAT"
            mix.clamp_factor = True
            mix.location = (-320, 0)
            # Blender 5.2 FLOAT Mix sockets: 0=Factor, 2=A (when 0), 3=B (when 1) -> out 0
            if sc[0] is not None:
                self.links.new(sc[0], mix.inputs[0])
            else:
                mix.inputs[0].default_value = sc[1]
            if sb[0] is not None:
                self.links.new(sb[0], mix.inputs[2])
            else:
                mix.inputs[2].default_value = sb[1]
            if sa[0] is not None:
                self.links.new(sa[0], mix.inputs[3])
            else:
                mix.inputs[3].default_value = sa[1]
            res = (mix.outputs[0], 0.0)
        else:
            res = (None, 0.0)

        self._scalar_cache[ckey] = res
        return res

    def compile_rgb(
        self,
        r: Expr,
        g: Expr,
        b: Expr,
        *,
        is_color_data: bool = True,
    ) -> tuple[bpy.types.NodeSocket | None, tuple[float, float, float, float]]:
        """Compile an RGB triplet into a color socket or constant RGBA tuple."""
        cs = "sRGB" if is_color_data else "Non-Color"

        # Fast-path 1: pure constant RGB
        fr, fg, fb = expr_to_float(r), expr_to_float(g), expr_to_float(b)
        if fr is not None and fg is not None and fb is not None:
            if is_color_data:
                return None, (_srgb_to_linear(fr), _srgb_to_linear(fg), _srgb_to_linear(fb), 1.0)
            return None, (fr, fg, fb, 1.0)

        # Fast-path 2: direct `Tex2D` or `tint * Tex2D`
        direct = _match_rgb_tex_sample(r, g, b)
        if direct is not None:
            tex, tint = direct
            tnode = self._get_tex_node(tex, cs)
            if tnode is not None:
                if all(abs(t - 1.0) < 1e-5 for t in tint):
                    return tnode.outputs["Color"], (1.0, 1.0, 1.0, 1.0)
                tl = tuple(_srgb_to_linear(t) if is_color_data else t for t in tint)
                mul_rgb = self.nodes.new("ShaderNodeMix")
                mul_rgb.data_type = "RGBA"
                mul_rgb.blend_type = "MULTIPLY"
                mul_rgb.clamp_result = False
                mul_rgb.location = (-220, int(tnode.location[1]))
                mul_rgb.inputs[0].default_value = 1.0
                self.links.new(tnode.outputs["Color"], mul_rgb.inputs[6])
                mul_rgb.inputs[7].default_value = (tl[0], tl[1], tl[2], 1.0)
                return mul_rgb.outputs[2], (1.0, 1.0, 1.0, 1.0)

        # Convert sRGB constant tint triplets where explicit `tint * x` is nested?
        sr = self.compile_scalar(r, cs)
        sg = self.compile_scalar(g, cs)
        sb = self.compile_scalar(b, cs)
        comb = self.nodes.new("ShaderNodeCombineColor")
        comb.location = (-180, 120 if is_color_data else -140)
        for idx, (sock, val) in enumerate((sr, sg, sb)):
            if sock is not None:
                self.links.new(sock, comb.inputs[idx])
            else:
                comb.inputs[idx].default_value = _srgb_to_linear(val) if is_color_data else val
        return comb.outputs["Color"], (1.0, 1.0, 1.0, 1.0)


def _wire_scalar_or_value(
    links: bpy.types.NodeLinks,
    sock_val: tuple[bpy.types.NodeSocket | None, float],
    dst_input: bpy.types.NodeSocket,
) -> None:
    if sock_val[0] is not None:
        links.new(sock_val[0], dst_input)
    else:
        dst_input.default_value = sock_val[1]


def _wire_rgb_or_value(
    links: bpy.types.NodeLinks,
    rgb_val: tuple[bpy.types.NodeSocket | None, tuple[float, float, float, float]],
    dst_input: bpy.types.NodeSocket,
) -> None:
    if rgb_val[0] is not None:
        links.new(rgb_val[0], dst_input)
    else:
        dst_input.default_value = rgb_val[1]


class MaterialRegistry:
    """Builds and caches Blender materials from CDC MaterialBlob sections."""

    def __init__(
        self,
        tex_registry: TextureRegistry,
        shader_registry: ShaderRegistry | None = None,
    ) -> None:
        self.tex_registry = tex_registry
        self.shader_registry = shader_registry
        self.materials: dict[int, bpy.types.Material] = {}
        self._variant_cache: dict[tuple[int, tuple[int, ...]], bpy.types.Material] = {}
        # Registered but not yet built: s_id -> (sections, section, basename). Building a
        # material is the most expensive part of an import and many registered MaterialBlobs
        # are never used by a mesh, so they are built on first lookup.
        self._pending: dict[int, tuple[object, Section, str]] = {}

    def lookup(self, s_id: int) -> bpy.types.Material | None:
        """Return the material for a registered MaterialBlob section, building it on first use."""
        mat = self.materials.get(s_id)
        if mat is None and s_id in self._pending:
            secs, sec, base = self._pending[s_id]
            mat = self.get_or_create(Reference(secs, sec, 0), base)
        return mat

    def get_or_create(
        self,
        mat_ref: Reference,
        basename: str = "dxhr_mat",
        instance_tex_ids: tuple[int, ...] = (),
    ) -> bpy.types.Material:
        s_id = mat_ref.section.s_id
        # Strip trailing zeroes so canonical () matches uninstantiated lookups
        norm_inst = tuple(instance_tex_ids)
        while norm_inst and norm_inst[-1] == 0:
            norm_inst = norm_inst[:-1]
        vkey = (s_id, norm_inst)
        if vkey in self._variant_cache:
            return self._variant_cache[vkey]
        if not norm_inst and s_id in self.materials:
            return self.materials[s_id]

        pending = self._pending.pop(s_id, None) if not norm_inst else None
        if pending is not None:
            # Build it exactly as eager registration did: from the registering DRM, named after it.
            mat_ref = Reference(pending[0], pending[1], 0)
            basename = pending[2]
        mat = self._build_material(mat_ref, basename, norm_inst)
        self._variant_cache[vkey] = mat
        if not norm_inst:
            self.materials[s_id] = mat
        return mat

    def register_section(self, sections, sec: Section, basename: str = "dxhr_mat") -> None:
        """Register a MaterialBlob section; it is built by the first lookup that needs it."""
        if sec.typeid != 10 or (sec.language >> 30) == 1:
            return
        if sec.s_id not in self.materials and sec.s_id not in self._pending:
            self._pending[sec.s_id] = (sections, sec, basename)

    def _build_tex_bindings(
        self,
        sub: SubMaterialInfo,
        ps_prog: DXBCProgram,
        instance_tex_ids: tuple[int, ...],
    ) -> dict[int, TexBinding]:
        bindings: dict[int, TexBinding] = {}
        for ri, tref in enumerate(sub.tex_refs):
            if ri < sub.ps_end_a:
                meta = self.tex_registry.get_meta(tref.tex_id)
                tclass = meta[1] if meta is not None else (tref.fallback_index >> 5)
                wflags = self.tex_registry.get_wrap_flags(tref.tex_id)
                rdef = ps_prog.rdef_textures.get(tref.slot_index)
                is_cube = (tclass == TEX_CLASS_CUBE) or (
                    rdef is not None and rdef[1] == SRV_DIM_TEXTURECUBE
                )
                is_normal = tclass == TEX_CLASS_NORMAL
                bindings[tref.slot_index] = TexBinding(
                    source="local",
                    tex_id=tref.tex_id,
                    wrap_flags=wflags,
                    is_cube=is_cube,
                    is_normal=is_normal,
                )
            elif ri < sub.ps_begin_b:
                bindings[tref.slot_index] = TexBinding(
                    source="global",
                    tex_id=tref.fallback_index & 0x1F,
                )
            else:
                inst_idx = (tref.fallback_index & 0x1F) - 1
                inst_id = (
                    instance_tex_ids[inst_idx]
                    if 0 <= inst_idx < len(instance_tex_ids) and instance_tex_ids[inst_idx] != 0
                    else tref.tex_id
                )
                meta = self.tex_registry.get_meta(inst_id)
                tclass = meta[1] if meta is not None else (tref.fallback_index >> 5)
                wflags = self.tex_registry.get_wrap_flags(inst_id)
                rdef = ps_prog.rdef_textures.get(tref.slot_index)
                is_cube = (tclass == TEX_CLASS_CUBE) or (
                    rdef is not None and rdef[1] == SRV_DIM_TEXTURECUBE
                )
                is_normal = tclass == TEX_CLASS_NORMAL
                bindings[tref.slot_index] = TexBinding(
                    source="instance",
                    tex_id=inst_id,
                    wrap_flags=wflags,
                    is_cube=is_cube,
                    is_normal=is_normal,
                )
        return bindings

    def _build_material(
        self,
        mat_ref: Reference,
        basename: str,
        instance_tex_ids: tuple[int, ...],
    ) -> bpy.types.Material:
        s_id = mat_ref.section.s_id
        suffix = ""
        if instance_tex_ids:
            suffix = "_" + "_".join(f"{t:x}" for t in instance_tex_ids[:2])
        mat_name = f"{basename}_{s_id:04x}{suffix}"
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True

        blend_c = mat_ref.u32(0x0C)
        fade_mode = mat_ref.u16(0x16)
        dword18 = mat_ref.u32(0x18)
        alpha_threshold = mat_ref.u8(0x29) / 255.0

        double_sided = bool(dword18 & 0x80)
        blend_mode, blend_op, src_blend, dst_blend = _classify_blend_state(blend_c)

        mat.use_backface_culling = not double_sided
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = (
                "BLENDED" if blend_mode in ("ALPHA_BLEND", "ADDITIVE", "MODULATE") else "DITHERED"
            )

        mat["dxhr_mat_id"] = f"0x{s_id:04x}"
        mat["dxhr_blend_state"] = f"0x{blend_c:08x}"
        mat["dxhr_blend_mode"] = blend_mode
        mat["dxhr_fade_mode"] = fade_mode
        mat["dxhr_flags"] = f"0x{dword18:08x}"

        submats: dict[int, SubMaterialInfo] = {}
        for idx in (0, 1, 3, 4, 7, 8):
            info = _read_submaterial(idx, mat_ref.deref(0x4C + 4 * idx))
            if info is not None:
                submats[idx] = info

        color_sub = submats.get(3) or submats.get(8) or submats.get(4) or submats.get(1)
        normal_sub = submats.get(7)

        # Try DXBC shader analysis first when ShaderRegistry has bytecode
        analyzed: AnalyzedMaterial | None = None
        family_name = ""
        if color_sub is not None and self.shader_registry is not None and color_sub.ps_id is not None:
            family_name = self.shader_registry.get_family(color_sub.ps_id)
            ps_prog = self.shader_registry.get_program(color_sub.ps_id)
            vs_prog = self.shader_registry.get_program(color_sub.vs_id)
            if ps_prog is not None:
                bindings = self._build_tex_bindings(color_sub, ps_prog, instance_tex_ids)
                analyzed = analyze_pixel_shader(
                    ps_prog=ps_prog,
                    vs_prog=vs_prog,
                    tex_bindings=bindings,
                    ps_cb_data=color_sub.ps_buffer_data,
                    ps_first_row=color_sub.ps_first_row,
                    ps_num_rows=color_sub.ps_num_rows,
                    vs_cb_data=color_sub.vs_buffer_data,
                    vs_first_row=color_sub.vs_first_row,
                    vs_num_rows=color_sub.vs_num_rows,
                )

        if family_name:
            mat["dxhr_shader_family"] = family_name

        if analyzed is not None:
            mat["dxhr_uses_uv2"] = bool(analyzed.uses_uv2)
            mat["dxhr_uses_color"] = bool(analyzed.uses_color)
            self._compile_analyzed_material(
                mat=mat,
                analyzed=analyzed,
                blend_mode=blend_mode,
                src_blend=src_blend,
                dst_blend=dst_blend,
                alpha_threshold=alpha_threshold,
                basename=basename,
                color_sub=color_sub,
            )
            return mat

        # Fallback for standalone DRM files lacking ShaderLibs
        mat["dxhr_uses_uv2"] = False
        self._build_fallback_material(
            mat=mat,
            color_sub=color_sub,
            normal_sub=normal_sub,
            blend_mode=blend_mode,
            dword18=dword18,
            alpha_threshold=alpha_threshold,
            basename=basename,
        )
        return mat

    def _compile_analyzed_material(
        self,
        *,
        mat: bpy.types.Material,
        analyzed: AnalyzedMaterial,
        blend_mode: str,
        src_blend: int,
        dst_blend: int,
        alpha_threshold: float,
        basename: str,
        color_sub: SubMaterialInfo | None,
    ) -> None:
        tree = mat.node_tree
        nodes = tree.nodes
        links = tree.links

        bsdf = nodes.get("Principled BSDF")
        out_node = nodes.get("Material Output")
        if out_node is None:
            out_node = nodes.new("ShaderNodeOutputMaterial")
            out_node.location = (520, 0)

        comp = _ExprNodeCompiler(nodes, links, self.tex_registry, basename)

        # --- MODULATE decals (`blendStateC` 0x47460461 / 0x47200201) ---
        if blend_mode == "MODULATE":
            if bsdf is not None:
                nodes.remove(bsdf)
            transp = nodes.new("ShaderNodeBsdfTransparent")
            transp.location = (220, 0)
            src_rgb = analyzed.emission or analyzed.base_color
            if src_rgb is not None:
                if src_blend == 6 and dst_blend == 4 and analyzed.alpha is not None:
                    # `dst * (src + srcA)` -> Transparent BSDF color = clamp(src + srcA, 0, 1)
                    mod_r = self._expr_add_clamp(src_rgb[0], analyzed.alpha)
                    mod_g = self._expr_add_clamp(src_rgb[1], analyzed.alpha)
                    mod_b = self._expr_add_clamp(src_rgb[2], analyzed.alpha)
                    rgb_val = comp.compile_rgb(mod_r, mod_g, mod_b, is_color_data=True)
                else:
                    rgb_val = comp.compile_rgb(*src_rgb, is_color_data=True)
                _wire_rgb_or_value(links, rgb_val, transp.inputs["Color"])
            else:
                transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            links.new(transp.outputs["BSDF"], out_node.inputs["Surface"])
            return

        # --- ADDITIVE glow / beam / particle materials ---
        if blend_mode == "ADDITIVE":
            if bsdf is not None:
                nodes.remove(bsdf)
            transp = nodes.new("ShaderNodeBsdfTransparent")
            transp.location = (60, 120)
            transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

            emit = nodes.new("ShaderNodeEmission")
            emit.location = (60, -80)
            src_rgb = analyzed.emission or analyzed.base_color
            if src_rgb is not None:
                rgb_val = comp.compile_rgb(*src_rgb, is_color_data=True)
                _wire_rgb_or_value(links, rgb_val, emit.inputs["Color"])
            if analyzed.alpha is not None:
                aval = comp.compile_scalar(analyzed.alpha, "Non-Color")
                _wire_scalar_or_value(links, aval, emit.inputs["Strength"])
            else:
                emit.inputs["Strength"].default_value = 1.0

            add_sh = nodes.new("ShaderNodeAddShader")
            add_sh.location = (300, 0)
            links.new(transp.outputs["BSDF"], add_sh.inputs[0])
            links.new(emit.outputs["Emission"], add_sh.inputs[1])
            links.new(add_sh.outputs["Shader"], out_node.inputs["Surface"])
            return

        # --- Standard Principled BSDF (OPAQUE, ALPHA_TEST, ALPHA_BLEND, GLASS) ---
        if bsdf is None:
            bsdf = nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (220, 0)

        is_glass_mode = analyzed.is_glass and blend_mode == "ALPHA_BLEND"

        if analyzed.base_color is not None:
            base_val = comp.compile_rgb(*analyzed.base_color, is_color_data=True)
            _wire_rgb_or_value(links, base_val, bsdf.inputs["Base Color"])
        elif analyzed.is_unlit:
            bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)

        if analyzed.emission is not None:
            emit_val = comp.compile_rgb(*analyzed.emission, is_color_data=True)
            _wire_rgb_or_value(links, emit_val, bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 1.0

        # Specular / roughness
        if is_glass_mode:
            bsdf.inputs["Roughness"].default_value = 0.06
            bsdf.inputs["IOR"].default_value = 1.45
            bsdf.inputs["Specular IOR Level"].default_value = 0.6
        elif analyzed.specular_tint is not None:
            # Phong exponent -> roughness: sqrt(2 / (p + 2)), clamped to [0.04, 0.95]
            rough = max(0.04, min(0.95, math.sqrt(2.0 / (max(analyzed.specular_power, 0.0) + 2.0))))
            bsdf.inputs["Roughness"].default_value = rough
            if analyzed.specular_power_expr is not None:
                from .shader_analysis import add as e_add
                from .shader_analysis import div as e_div
                from .shader_analysis import max_e as e_max
                from .shader_analysis import min_e as e_min
                from .shader_analysis import unop as e_unop

                p_safe = e_max(analyzed.specular_power_expr, Const(0.0))
                rough_expr = e_unop("sqrt", e_div(Const(2.0), e_add(p_safe, Const(2.0))))
                rough_expr = e_min(e_max(rough_expr, Const(0.04)), Const(0.95))
                rough_val = comp.compile_scalar(rough_expr, "Non-Color")
                _wire_scalar_or_value(links, rough_val, bsdf.inputs["Roughness"])
            spec_val = comp.compile_rgb(*analyzed.specular_tint, is_color_data=True)
            _wire_rgb_or_value(links, spec_val, bsdf.inputs["Specular Tint"])
            bsdf.inputs["Specular IOR Level"].default_value = 0.65
        else:
            bsdf.inputs["Roughness"].default_value = 0.72
            bsdf.inputs["Specular IOR Level"].default_value = 0.25

        # Clear coat for DXHR cubemap / wet-puddle reflections
        if analyzed.reflection_weight is not None:
            refl_val = comp.compile_rgb(*analyzed.reflection_weight, is_color_data=True)
            if refl_val[0] is not None:
                _wire_rgb_or_value(links, refl_val, bsdf.inputs["Coat Tint"])
                # Scalar coat weight from luminance of reflection color
                bw = nodes.new("ShaderNodeRGBToBW")
                bw.location = (0, -240)
                links.new(refl_val[0], bw.inputs["Color"])
                links.new(bw.outputs["Val"], bsdf.inputs["Coat Weight"])
            else:
                rgba = refl_val[1]
                lum = min(1.0, max(0.0, 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]))
                bsdf.inputs["Coat Weight"].default_value = lum
                bsdf.inputs["Coat Tint"].default_value = rgba
            bsdf.inputs["Coat Roughness"].default_value = 0.08
            if analyzed.specular_tint is None and not is_glass_mode:
                bsdf.inputs["Roughness"].default_value = 0.35

        # Tangent-space Normal
        if analyzed.normal is not None:
            from .shader_analysis import add as e_add
            from .shader_analysis import mul as e_mul
            from .shader_analysis import neg as e_neg

            nx, ny_dx, nz = analyzed.normal
            # Convert DX tangent-space vector [-1, 1] -> OpenGL [0, 1] with Y flipped for Blender UV
            r_n = e_add(e_mul(nx, Const(0.5)), Const(0.5))
            g_n = e_add(e_mul(e_neg(ny_dx), Const(0.5)), Const(0.5))
            b_n = e_add(e_mul(nz, Const(0.5)), Const(0.5))

            norm_rgb = comp.compile_rgb(r_n, g_n, b_n, is_color_data=False)
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.location = (20, -340)
            _wire_rgb_or_value(links, norm_rgb, nmap.inputs["Color"])
            links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        # Alpha (only wired for ALPHA_BLEND or ALPHA_TEST)
        if blend_mode == "ALPHA_TEST":
            if analyzed.alpha is not None:
                aval = comp.compile_scalar(analyzed.alpha, "Non-Color")
                clip = nodes.new("ShaderNodeMath")
                clip.operation = "GREATER_THAN"
                clip.location = (20, 140)
                clip.inputs[1].default_value = alpha_threshold if alpha_threshold > 0.0 else 0.5
                _wire_scalar_or_value(links, aval, clip.inputs[0])
                links.new(clip.outputs[0], bsdf.inputs["Alpha"])
        elif blend_mode == "ALPHA_BLEND":
            if analyzed.alpha is not None:
                aval = comp.compile_scalar(analyzed.alpha, "Non-Color")
                _wire_scalar_or_value(links, aval, bsdf.inputs["Alpha"])

        links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    @staticmethod
    def _expr_add_clamp(a: Expr, b: Expr) -> Expr:
        from .shader_analysis import add as e_add
        from .shader_analysis import sat as e_sat

        return e_sat(e_add(a, b))

    def _build_fallback_material(
        self,
        *,
        mat: bpy.types.Material,
        color_sub: SubMaterialInfo | None,
        normal_sub: SubMaterialInfo | None,
        blend_mode: str,
        dword18: int,
        alpha_threshold: float,
        basename: str,
    ) -> None:
        """Heuristic fallback when ShaderLibs are unavailable (standalone DRMs)."""
        candidates_2d: list[tuple[TexRefEntry, tuple[int, int, int, int]]] = []
        candidates_norm: list[tuple[TexRefEntry, tuple[int, int, int, int]]] = []
        all_unique_refs: list[TexRefEntry] = []
        seen_ids: set[int] = set()

        if color_sub:
            mat_refs = color_sub.tex_refs[: color_sub.ps_end_a] if color_sub.ps_end_a > 0 else color_sub.tex_refs
            for ref in mat_refs:
                if ref.tex_id not in seen_ids:
                    seen_ids.add(ref.tex_id)
                    all_unique_refs.append(ref)
                meta = self.tex_registry.get_meta(ref.tex_id)
                if meta is None:
                    continue
                _fmt, tclass, w, h = meta
                if w <= 4 and h <= 4:
                    continue
                if tclass == TEX_CLASS_NORMAL or (ref.fallback_index >> 5) == TEX_CLASS_NORMAL:
                    candidates_norm.append((ref, meta))
                elif tclass in (TEX_CLASS_2D, 0):
                    candidates_2d.append((ref, meta))

        norm_sub_ids: list[int] = []
        if normal_sub:
            for ref in normal_sub.tex_refs:
                if ref.tex_id not in seen_ids:
                    seen_ids.add(ref.tex_id)
                    all_unique_refs.append(ref)
                norm_sub_ids.append(ref.tex_id)
                meta = self.tex_registry.get_meta(ref.tex_id)
                if meta and meta[1] == TEX_CLASS_NORMAL:
                    if not any(r.tex_id == ref.tex_id for r, _ in candidates_norm):
                        candidates_norm.append((ref, meta))

        diffuse_ref: TexRefEntry | None = None
        if candidates_2d:
            norm_sub_set = set(norm_sub_ids)
            scored_2d = []
            for idx, (ref, (_fmt, _tc, w, h)) in enumerate(candidates_2d):
                area = w * h
                not_in_norm_pass = 1 if ref.tex_id not in norm_sub_set else 0
                slot_pref = 2 if ref.slot_index in (2, 5) else (0 if ref.slot_index == 3 else 1)
                scored_2d.append((not_in_norm_pass, area, slot_pref, -idx, ref))
            scored_2d.sort(reverse=True)
            diffuse_ref = scored_2d[0][4]

        normal_ref: TexRefEntry | None = None
        if candidates_norm:
            candidates_norm.sort(key=lambda item: (item[1][2] * item[1][3], item[0].slot_index), reverse=True)
            normal_ref = candidates_norm[0][0]

        spec_ref: TexRefEntry | None = None
        if normal_sub:
            for ref in normal_sub.tex_refs:
                meta = self.tex_registry.get_meta(ref.tex_id)
                if meta and meta[1] == TEX_CLASS_2D and (not diffuse_ref or ref.tex_id != diffuse_ref.tex_id):
                    if meta[2] >= 64 and meta[3] >= 64:
                        spec_ref = ref
                        break

        tree = mat.node_tree
        nodes = tree.nodes
        links = tree.links

        bsdf = nodes.get("Principled BSDF")
        if bsdf is None:
            bsdf = nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (200, 0)

        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-950, 0)
        uv_out = tex_coord.outputs["UV"]

        is_glow = bool(dword18 & 0x01) and blend_mode in ("ALPHA_BLEND", "ADDITIVE")

        if diffuse_ref is not None:
            loaded_diff = self.tex_registry.get_or_load(diffuse_ref.tex_id, basename, "sRGB")
            if loaded_diff and loaded_diff.image:
                tex_node = nodes.new("ShaderNodeTexImage")
                tex_node.image = loaded_diff.image
                tex_node.extension = "EXTEND" if (loaded_diff.wrap_flags & 3) == 0 else "REPEAT"
                tex_node.label = f"Diffuse (id=0x{diffuse_ref.tex_id:04x}, slot={diffuse_ref.slot_index})"
                tex_node.location = (-500, 320)
                links.new(uv_out, tex_node.inputs["Vector"])
                links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

                if blend_mode == "ALPHA_BLEND" and loaded_diff.tex_fmt != 0x31545844:
                    links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
                elif blend_mode == "ALPHA_TEST":
                    clip = nodes.new("ShaderNodeMath")
                    clip.operation = "GREATER_THAN"
                    clip.location = (-160, 200)
                    clip.inputs[1].default_value = alpha_threshold if alpha_threshold > 0.0 else 0.5
                    links.new(tex_node.outputs["Alpha"], clip.inputs[0])
                    links.new(clip.outputs["Value"], bsdf.inputs["Alpha"])

                if is_glow:
                    links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
                    bsdf.inputs["Emission Strength"].default_value = 1.0

        if spec_ref is not None:
            loaded_spec = self.tex_registry.get_or_load(spec_ref.tex_id, basename, "Non-Color")
            if loaded_spec and loaded_spec.image:
                spec_node = nodes.new("ShaderNodeTexImage")
                spec_node.image = loaded_spec.image
                spec_node.extension = "EXTEND" if (loaded_spec.wrap_flags & 3) == 0 else "REPEAT"
                spec_node.label = f"Specular/Mask (id=0x{spec_ref.tex_id:04x}, slot={spec_ref.slot_index})"
                spec_node.location = (-500, 0)
                links.new(uv_out, spec_node.inputs["Vector"])
                inv = nodes.new("ShaderNodeInvert")
                inv.location = (-180, 0)
                links.new(spec_node.outputs["Color"], inv.inputs["Color"])
                links.new(inv.outputs["Color"], bsdf.inputs["Roughness"])

        if normal_ref is not None:
            loaded_norm = self.tex_registry.get_or_load(normal_ref.tex_id, basename, "Non-Color")
            if loaded_norm and loaded_norm.image:
                norm_tex = nodes.new("ShaderNodeTexImage")
                norm_tex.image = loaded_norm.image
                norm_tex.extension = "EXTEND" if (loaded_norm.wrap_flags & 3) == 0 else "REPEAT"
                norm_tex.label = f"Normal (id=0x{normal_ref.tex_id:04x}, slot={normal_ref.slot_index})"
                norm_tex.location = (-560, -300)
                links.new(uv_out, norm_tex.inputs["Vector"])

                nmap = nodes.new("ShaderNodeNormalMap")
                nmap.location = (-40, -300)

                dec = nodes.new("ShaderNodeGroup")
                dec.node_tree = _get_or_create_normal_decode_nodegroup()
                dec.location = (-260, -300)
                links.new(norm_tex.outputs["Color"], dec.inputs["Color"])
                links.new(norm_tex.outputs["Alpha"], dec.inputs["Alpha"])
                links.new(dec.outputs["Normal"], nmap.inputs["Color"])
                links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
