"""CDC MaterialBlob (typeid 10) parser and DX11-shader-driven Blender material builder."""

from __future__ import annotations

from dataclasses import dataclass, field

import bpy
import numpy as np

from ..core.drm import DRMDatabase, MissingReference, Reference, Section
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
    add,
    analyze_pixel_shader,
    div,
    expr_to_float,
    max_e,
    min_e,
    sat,
    unop,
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
        self._synced_drms: set[str] = set()

    def sync_from_db(self, db: DRMDatabase) -> None:
        """Register the ShaderLibs of every DRM loaded since the last call."""
        if len(self._synced_drms) == len(db.drm_cache):
            return
        for drm_id, (sections, _root, _extra) in db.drm_cache.items():
            if drm_id in self._synced_drms:
                continue
            self._synced_drms.add(drm_id)
            for sec in sections:
                if sec.typeid == 9:
                    self.register_section(sec, db.shaderlib_names.get(sec.s_id, drm_id))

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


ScalarValue = tuple[bpy.types.NodeSocket | None, float]
VectorValue = tuple[bpy.types.NodeSocket | None, tuple[float, float, float]]

_SCALAR_UNARY = {
    "abs": "ABSOLUTE",
    "sqrt": "SQRT",
    "frc": "FRACT",
    "round_ni": "FLOOR",
    "round_pi": "CEIL",
    "round_z": "TRUNC",
    "round_ne": "ROUND",
    "sin": "SINE",
    "cos": "COSINE",
}
_VECTOR_UNARY = {
    "abs": "ABSOLUTE",
    "frc": "FRACTION",
    "round_ni": "FLOOR",
    "round_pi": "CEIL",
    "sin": "SINE",
    "cos": "COSINE",
}
_SCALAR_BINARY = {
    "add": "ADD",
    "mul": "MULTIPLY",
    "div": "DIVIDE",
    "min": "MINIMUM",
    "max": "MAXIMUM",
    "lt": "LESS_THAN",
}
_VECTOR_BINARY = {
    "add": "ADD",
    "mul": "MULTIPLY",
    "div": "DIVIDE",
    "min": "MINIMUM",
    "max": "MAXIMUM",
}
_COMMUTATIVE = frozenset({"add", "mul", "min", "max"})
_VERTEX_COLOR = ("COL_R", "COL_G", "COL_B")

Triplet = tuple[Expr, Expr, Expr]


def _same_kind(a: Expr, b: Expr) -> bool:
    """Whether two channels' expressions could compile into one vector node."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (UnOp, BinOp)):
        return a.op == b.op
    if isinstance(a, Tex2D):
        return a.tex_id == b.tex_id and a.u == b.u and a.v == b.v
    return True


def _split_operands(op: str, rgb: Triplet) -> tuple[Triplet, Triplet] | None:
    """Split `(a.r op b.r, a.g op b.g, a.b op b.b)` into the triplets `a` and `b`.

    Folding drops `1 * x` and `0 + x`, so a tint like (1.0, 0.8, 0.8) leaves one
    channel without the operation; such channels get the constant back.
    """
    pairs: list[tuple[Expr, Expr]] = []
    padded = False
    for e in rgb:
        if isinstance(e, BinOp) and e.op == op:
            pairs.append((e.a, e.b))
        elif op == "mul" and isinstance(e, UnOp) and e.op == "neg":
            pairs.append((Const(-1.0), e.a))
            padded = True
        elif op in ("add", "mul"):
            pairs.append((Const(1.0 if op == "mul" else 0.0), e))
            padded = True
        else:
            return None
    # Folding always puts a constant operand first.
    if padded and not all(isinstance(x, Const) for x, _ in pairs):
        return None
    first = pairs[0]
    if op in _COMMUTATIVE:
        for i in (1, 2):
            x, y = pairs[i]
            if not (_same_kind(first[0], x) and _same_kind(first[1], y)) and (
                _same_kind(first[0], y) and _same_kind(first[1], x)
            ):
                pairs[i] = (y, x)
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


class _ExprNodeCompiler:
    """Compiles symbolic `Expr` AST trees into compact Blender 5.2 shader nodes.

    Every node write re-runs the node tree update, whose cost grows with the tree, so
    fewer nodes is what makes this fast: RGB triplets go through vector nodes.
    """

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
        self._scalar_cache: dict[tuple[Expr, str], ScalarValue] = {}
        self._vector_cache: dict[tuple[Triplet, str], VectorValue] = {}
        self._uv_map_cache: dict[str, bpy.types.ShaderNodeUVMap] = {}
        self._uv_sep_cache: dict[str, tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]] = {}
        self._col_attr_node: bpy.types.ShaderNodeAttribute | None = None
        self._col_sep_node: bpy.types.ShaderNodeSeparateColor | None = None
        self._tex_cache: dict[tuple[int, Expr, Expr, str], bpy.types.ShaderNodeTexImage] = {}
        self._tex_sep_cache: dict[bpy.types.ShaderNodeTexImage, bpy.types.ShaderNodeSeparateColor] = {}
        self._ndotv_sock: bpy.types.NodeSocket | None = None

    def _wire(self, value: ScalarValue | VectorValue, dst: bpy.types.NodeSocket) -> None:
        if value[0] is not None:
            self.links.new(value[0], dst)
        elif dst.default_value != value[1]:
            dst.default_value = value[1]

    def _new_math(self, op: str, *args: ScalarValue, use_clamp: bool = False) -> ScalarValue:
        m = self.nodes.new("ShaderNodeMath")
        if op != "ADD":  # the default
            m.operation = op
        if use_clamp:
            m.use_clamp = True
        for value, dst in zip(args, m.inputs):
            self._wire(value, dst)
        return m.outputs[0], 0.0

    def new_vector_math(self, op: str, *args: VectorValue) -> VectorValue:
        m = self.nodes.new("ShaderNodeVectorMath")
        if op != "ADD":
            m.operation = op
        for value, dst in zip(args, m.inputs):
            self._wire(value, dst)
        return m.outputs[0], (0.0, 0.0, 0.0)

    def _get_uv_map(self, layer_name: str) -> bpy.types.ShaderNodeUVMap:
        uv = self._uv_map_cache.get(layer_name)
        if uv is None:
            uv = self._uv_map_cache[layer_name] = self.nodes.new("ShaderNodeUVMap")
            uv.uv_map = layer_name
        return uv

    def _get_uv_sep(self, layer_name: str) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
        cached = self._uv_sep_cache.get(layer_name)
        if cached is not None:
            return cached
        sep = self.nodes.new("ShaderNodeSeparateXYZ")
        self.links.new(self._get_uv_map(layer_name).outputs["UV"], sep.inputs["Vector"])
        # Note: mesh stores v_blender = 1 - v_dx, so v_dx = 1 - sep.Y
        inv_v, _ = self._new_math("SUBTRACT", (None, 1.0), (sep.outputs["Y"], 0.0))
        pair = (sep.outputs["X"], inv_v)
        self._uv_sep_cache[layer_name] = pair
        return pair

    def _get_col_attr(self) -> bpy.types.ShaderNodeAttribute:
        if self._col_attr_node is None:
            self._col_attr_node = self.nodes.new("ShaderNodeAttribute")
            self._col_attr_node.attribute_name = "Color1"
        return self._col_attr_node

    def _get_col_channel(self, name: str) -> bpy.types.NodeSocket:
        if name == "COL_A":
            return self._get_col_attr().outputs["Alpha"]
        if self._col_sep_node is None:
            self._col_sep_node = self.nodes.new("ShaderNodeSeparateColor")
            self.links.new(self._get_col_attr().outputs["Color"], self._col_sep_node.inputs["Color"])
        return self._col_sep_node.outputs[_VERTEX_COLOR.index(name)]

    def _get_ndotv(self) -> bpy.types.NodeSocket:
        if self._ndotv_sock is not None:
            return self._ndotv_sock
        geom = self.nodes.new("ShaderNodeNewGeometry")
        dot = self.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        self.links.new(geom.outputs["Normal"], dot.inputs[0])
        self.links.new(geom.outputs["Incoming"], dot.inputs[1])
        cl = self.nodes.new("ShaderNodeClamp")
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
        if (loaded.wrap_flags & 3) == 0:
            tnode.extension = "EXTEND"
        tnode.label = f"id=0x{tex.tex_id:04x} slot={tex.slot} ({colorspace})"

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
            uv_map = self._get_uv_map("TexCoord1" if au[0].startswith("UV1") else "TexCoord2")
            _, au_s, bu_o = au
            _, av_s, bv_o = av
            if abs(au_s - 1.0) < 1e-5 and abs(av_s - 1.0) < 1e-5 and abs(bu_o) < 1e-5 and abs(bv_o) < 1e-5:
                self.links.new(uv_map.outputs["UV"], tnode.inputs["Vector"])
            else:
                mapping = self.nodes.new("ShaderNodeMapping")
                mapping.inputs["Scale"].default_value = (au_s, av_s, 1.0)
                mapping.inputs["Location"].default_value = (bu_o, 1.0 - av_s - bv_o, 0.0)
                self.links.new(uv_map.outputs["UV"], mapping.inputs["Vector"])
                self.links.new(mapping.outputs["Vector"], tnode.inputs["Vector"])
        else:
            su = self.compile_scalar(tex.u, "Non-Color")
            sv = self.compile_scalar(tex.v, "Non-Color")
            # Convert DX V -> Blender V = 1 - sv
            sv_bl = self._new_math("SUBTRACT", (None, 1.0), sv)
            comb = self.nodes.new("ShaderNodeCombineXYZ")
            self._wire(su, comb.inputs["X"])
            self._wire(sv_bl, comb.inputs["Y"])
            self.links.new(comb.outputs["Vector"], tnode.inputs["Vector"])

        self._tex_cache[key] = tnode
        return tnode

    def compile_scalar(self, e: Expr, default_cs: str = "Non-Color") -> ScalarValue:
        ckey = (e, default_cs)
        cached = self._scalar_cache.get(ckey)
        if cached is not None:
            return cached

        res: ScalarValue
        if isinstance(e, Const):
            res = (None, e.val)
        elif isinstance(e, Sym):
            if e.name in ("UV1_U", "UV1_V", "UV2_U", "UV2_V"):
                layer_name = "TexCoord1" if e.name.startswith("UV1") else "TexCoord2"
                res = (self._get_uv_sep(layer_name)[e.name.endswith("_V")], 0.0)
            elif e.name in _VERTEX_COLOR or e.name == "COL_A":
                res = (self._get_col_channel(e.name), 0.0)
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
                    self.links.new(tnode.outputs["Color"], sep.inputs["Color"])
                    self._tex_sep_cache[tnode] = sep
                res = (sep.outputs[e.channel], 0.0)
        elif isinstance(e, UnOp):
            res = self._compile_unary(e, default_cs)
        elif isinstance(e, BinOp):
            res = self._compile_binary(e, default_cs)
        elif isinstance(e, Select):
            sc = self.compile_scalar(e.cond, default_cs)
            sa = self.compile_scalar(e.a, default_cs)
            sb = self.compile_scalar(e.b, default_cs)
            # FLOAT is the default data type; sockets: 0=Factor, 2=A (when 0), 3=B (when 1)
            mix = self.nodes.new("ShaderNodeMix")
            self._wire(sc, mix.inputs[0])
            self._wire(sb, mix.inputs[2])
            self._wire(sa, mix.inputs[3])
            res = (mix.outputs[0], 0.0)
        else:
            res = (None, 0.0)

        self._scalar_cache[ckey] = res
        return res

    def _is_new(self, e: Expr, cs: str) -> bool:
        return (e, cs) not in self._scalar_cache

    def _compile_unary(self, e: UnOp, cs: str) -> ScalarValue:
        if e.op == "sat" and isinstance(e.a, BinOp) and self._is_new(e.a, cs):
            return self._compile_binary(e.a, cs, use_clamp=True)
        sa = self.compile_scalar(e.a, cs)
        if e.op in _SCALAR_UNARY:
            return self._new_math(_SCALAR_UNARY[e.op], sa)
        if e.op == "neg":
            return self._new_math("MULTIPLY", sa, (None, -1.0))
        if e.op == "sat":
            cl = self.nodes.new("ShaderNodeClamp")
            self._wire(sa, cl.inputs["Value"])
            return cl.outputs["Result"], 0.0
        if e.op == "rsq":
            return self._new_math("INVERSE_SQRT", sa)
        if e.op == "exp":
            return self._new_math("POWER", (None, 2.0), sa)
        if e.op == "log":
            return self._new_math("LOGARITHM", sa, (None, 2.0))
        return sa

    def _compile_binary(self, e: BinOp, cs: str, *, use_clamp: bool = False) -> ScalarValue:
        if e.op == "add":
            for x, y in ((e.a, e.b), (e.b, e.a)):
                if isinstance(y, UnOp) and y.op == "neg" and self._is_new(y, cs):
                    sx, sy = self.compile_scalar(x, cs), self.compile_scalar(y.a, cs)
                    return self._new_math("SUBTRACT", sx, sy, use_clamp=use_clamp)
                if isinstance(y, BinOp) and y.op == "mul" and self._is_new(y, cs):
                    args = [self.compile_scalar(v, cs) for v in (y.a, y.b, x)]
                    return self._new_math("MULTIPLY_ADD", *args, use_clamp=use_clamp)

        sa = self.compile_scalar(e.a, cs)
        sb = self.compile_scalar(e.b, cs)
        if e.op in _SCALAR_BINARY:
            return self._new_math(_SCALAR_BINARY[e.op], sa, sb, use_clamp=use_clamp)
        if e.op == "ge":
            return self._new_math("SUBTRACT", (None, 1.0), self._new_math("LESS_THAN", sa, sb))
        if e.op in ("eq", "ne"):
            equal = self._new_math("COMPARE", sa, sb, (None, 1e-4))
            return equal if e.op == "eq" else self._new_math("SUBTRACT", (None, 1.0), equal)
        return sa

    def compile_vector(self, rgb: Triplet, cs: str) -> VectorValue:
        """Compile three channels into one socket, with vector nodes where they share a shape."""
        key = (rgb, cs)
        res = self._vector_cache.get(key)
        if res is None:
            res = self._vector_cache[key] = self._compile_vector(rgb, cs)
        return res

    def _compile_vector(self, rgb: Triplet, cs: str) -> VectorValue:
        r, g, b = rgb
        if isinstance(r, Const) and isinstance(g, Const) and isinstance(b, Const):
            return None, (r.val, g.val, b.val)
        if r == g == b:
            sock, val = self.compile_scalar(r, cs)  # a float socket feeds all three channels
            return sock, (val, val, val)

        if _same_kind(r, g) and _same_kind(r, b):
            if isinstance(r, Tex2D) and (r.channel, g.channel, b.channel) == (0, 1, 2):
                tnode = self._get_tex_node(r, "Non-Color" if r.is_normal else cs)
                return (tnode.outputs["Color"] if tnode is not None else None), (0.0, 0.0, 0.0)
            if isinstance(r, Sym) and (r.name, g.name, b.name) == _VERTEX_COLOR:
                return self._get_col_attr().outputs["Color"], (0.0, 0.0, 0.0)
            if isinstance(r, UnOp):
                res = self._compile_vector_unary(r.op, (r.a, g.a, b.a), cs)
                if res is not None:
                    return res
            if isinstance(r, Select) and r.cond == g.cond == b.cond:
                factor = self.compile_scalar(r.cond, cs)
                on = self.compile_vector((r.a, g.a, b.a), cs)
                off = self.compile_vector((r.b, g.b, b.b), cs)
                mix = self.nodes.new("ShaderNodeMix")
                mix.data_type = "VECTOR"  # sockets: 0=Factor, 4=A (when 0), 5=B (when 1)
                self._wire(factor, mix.inputs[0])
                self._wire(off, mix.inputs[4])
                self._wire(on, mix.inputs[5])
                return mix.outputs[1], (0.0, 0.0, 0.0)

        for op in dict.fromkeys(e.op for e in rgb if isinstance(e, BinOp)):
            if op in _VECTOR_BINARY:
                operands = _split_operands(op, rgb)
                if operands is not None:
                    return self._compile_vector_binary(op, *operands, cs)

        # Channels computed differently: build each one and join them.
        channels = [self.compile_scalar(e, cs) for e in rgb]
        if all(sock is None for sock, _ in channels):
            return None, tuple(val for _, val in channels)
        comb = self.nodes.new("ShaderNodeCombineXYZ")
        for value, dst in zip(channels, comb.inputs):
            self._wire(value, dst)
        return comb.outputs["Vector"], (0.0, 0.0, 0.0)

    def _compile_vector_unary(self, op: str, a: Triplet, cs: str) -> VectorValue | None:
        if op in _VECTOR_UNARY:
            return self.new_vector_math(_VECTOR_UNARY[op], self.compile_vector(a, cs))
        if op == "neg":
            return self.new_vector_math(
                "MULTIPLY", self.compile_vector(a, cs), (None, (-1.0, -1.0, -1.0))
            )
        if op == "exp":
            return self.new_vector_math("POWER", (None, (2.0, 2.0, 2.0)), self.compile_vector(a, cs))
        if op == "sat":
            va = self.compile_vector(a, cs)
            clamp = self.nodes.new("ShaderNodeMapRange")  # defaults map 0..1 to 0..1, clamped
            clamp.data_type = "FLOAT_VECTOR"
            self._wire(va, clamp.inputs[6])
            return clamp.outputs[1], (0.0, 0.0, 0.0)
        return None

    def _compile_vector_binary(self, op: str, a: Triplet, b: Triplet, cs: str) -> VectorValue:
        if op == "add":
            for x, y in ((a, b), (b, a)):
                if (y, cs) in self._vector_cache or y[0] == y[1] == y[2]:
                    continue
                if all(isinstance(e, UnOp) and e.op == "neg" for e in y):
                    negated = tuple(e.a for e in y)
                    vx, vy = self.compile_vector(x, cs), self.compile_vector(negated, cs)
                    return self.new_vector_math("SUBTRACT", vx, vy)
                if any(isinstance(e, BinOp) and e.op == "mul" for e in y):
                    factors = _split_operands("mul", y)
                    if factors is not None:
                        args = [self.compile_vector(v, cs) for v in (*factors, x)]
                        return self.new_vector_math("MULTIPLY_ADD", *args)
        return self.new_vector_math(
            _VECTOR_BINARY[op], self.compile_vector(a, cs), self.compile_vector(b, cs)
        )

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
                sock, _ = self.new_vector_math("MULTIPLY", (tnode.outputs["Color"], tl), (None, tl))
                return sock, (1.0, 1.0, 1.0, 1.0)

        if fr is None and fg is None and fb is None:
            sock, val = self.compile_vector((r, g, b), cs)
            return sock, (*(_srgb_to_linear(v) if is_color_data else v for v in val), 1.0)

        # Constant channels are authored colors, so they take the same sRGB conversion as
        # an all-constant triplet.
        comb = self.nodes.new("ShaderNodeCombineColor")
        for e, dst in zip((r, g, b), comb.inputs):
            sock, val = self.compile_scalar(e, cs)
            self._wire((sock, _srgb_to_linear(val) if is_color_data else val), dst)
        return comb.outputs["Color"], (1.0, 1.0, 1.0, 1.0)


# Rough on-screen heights, for spacing nodes in a column.
_NODE_HEIGHTS = {
    "ShaderNodeBsdfPrincipled": 720,
    "ShaderNodeTexImage": 300,
    "ShaderNodeMapping": 380,
    "ShaderNodeMix": 260,
    "ShaderNodeMapRange": 420,
    "ShaderNodeAttribute": 200,
    "ShaderNodeNewGeometry": 260,
}
_COLUMN_WIDTH = 300


def _layout_nodes(nodes: bpy.types.Nodes, links: bpy.types.NodeLinks) -> None:
    """Arrange a tree in columns by distance from the output, in a single write."""
    order = {node.name: i for i, node in enumerate(nodes)}
    sources: dict[int, list[int]] = {}
    for link in links:
        sources.setdefault(order[link.to_node.name], []).append(order[link.from_node.name])

    column = [0] * len(order)
    stack = [i for i, node in enumerate(nodes) if node.bl_idname == "ShaderNodeOutputMaterial"]
    while stack:
        i = stack.pop()
        for src in sources.get(i, ()):
            if column[src] < column[i] + 1:
                column[src] = column[i] + 1
                stack.append(src)

    locations = np.zeros(len(order) * 2, dtype=np.float32)
    next_y: dict[int, float] = {}
    for i, node in enumerate(nodes):
        y = next_y.get(column[i], 0.0)
        locations[i * 2] = -column[i] * _COLUMN_WIDTH
        locations[i * 2 + 1] = y
        next_y[column[i]] = y - _NODE_HEIGHTS.get(node.bl_idname, 200)
    nodes.foreach_set("location", locations)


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
    ) -> None:
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        # Node writes are cheaper while no output is connected, so it is added last.
        nodes.clear()
        comp = _ExprNodeCompiler(nodes, links, self.tex_registry, basename)
        shader = self._build_shader(
            comp=comp,
            analyzed=analyzed,
            blend_mode=blend_mode,
            src_blend=src_blend,
            dst_blend=dst_blend,
            alpha_threshold=alpha_threshold,
        )
        out_node = nodes.new("ShaderNodeOutputMaterial")
        links.new(shader, out_node.inputs["Surface"])
        _layout_nodes(nodes, links)

    def _build_shader(
        self,
        *,
        comp: _ExprNodeCompiler,
        analyzed: AnalyzedMaterial,
        blend_mode: str,
        src_blend: int,
        dst_blend: int,
        alpha_threshold: float,
    ) -> bpy.types.NodeSocket:
        """Build the material's shader nodes and return the socket for the output."""
        nodes, links = comp.nodes, comp.links

        # --- MODULATE decals (`blendStateC` 0x47460461 / 0x47200201) ---
        if blend_mode == "MODULATE":
            transp = nodes.new("ShaderNodeBsdfTransparent")
            src_rgb = analyzed.emission or analyzed.base_color
            if src_rgb is not None:
                if src_blend == 6 and dst_blend == 4 and analyzed.alpha is not None:
                    # `dst * (src + srcA)` -> Transparent BSDF color = clamp(src + srcA, 0, 1)
                    src_rgb = tuple(sat(add(c, analyzed.alpha)) for c in src_rgb)
                rgb_val = comp.compile_rgb(*src_rgb, is_color_data=True)
                _wire_rgb_or_value(links, rgb_val, transp.inputs["Color"])
            else:
                transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            return transp.outputs["BSDF"]

        # --- ADDITIVE glow / beam / particle materials ---
        if blend_mode == "ADDITIVE":
            transp = nodes.new("ShaderNodeBsdfTransparent")
            transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

            emit = nodes.new("ShaderNodeEmission")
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
            links.new(transp.outputs["BSDF"], add_sh.inputs[0])
            links.new(emit.outputs["Emission"], add_sh.inputs[1])
            return add_sh.outputs["Shader"]

        # --- Standard Principled BSDF (OPAQUE, ALPHA_TEST, ALPHA_BLEND, GLASS) ---
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")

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
            power = analyzed.specular_power_expr or Const(analyzed.specular_power)
            rough = unop("sqrt", div(Const(2.0), add(max_e(power, Const(0.0)), Const(2.0))))
            rough = min_e(max_e(rough, Const(0.04)), Const(0.95))
            rough_val = comp.compile_scalar(rough, "Non-Color")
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
            # DX tangent-space vector [-1, 1] -> OpenGL color [0, 1], Y flipped for Blender UVs
            normal = comp.compile_vector(analyzed.normal, "Non-Color")
            scale, offset = (0.5, -0.5, 0.5), (0.5, 0.5, 0.5)
            nmap = nodes.new("ShaderNodeNormalMap")
            if normal[0] is not None:
                color = comp.new_vector_math("MULTIPLY_ADD", normal, (None, scale), (None, offset))
                links.new(color[0], nmap.inputs["Color"])
            else:
                rgb = [v * s + o for v, s, o in zip(normal[1], scale, offset)]
                nmap.inputs["Color"].default_value = (*rgb, 1.0)
            links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        # Alpha (only wired for ALPHA_BLEND or ALPHA_TEST)
        if blend_mode == "ALPHA_TEST":
            if analyzed.alpha is not None:
                aval = comp.compile_scalar(analyzed.alpha, "Non-Color")
                clip = nodes.new("ShaderNodeMath")
                clip.operation = "GREATER_THAN"
                clip.inputs[1].default_value = alpha_threshold if alpha_threshold > 0.0 else 0.5
                _wire_scalar_or_value(links, aval, clip.inputs[0])
                links.new(clip.outputs[0], bsdf.inputs["Alpha"])
        elif blend_mode == "ALPHA_BLEND":
            if analyzed.alpha is not None:
                aval = comp.compile_scalar(analyzed.alpha, "Non-Color")
                _wire_scalar_or_value(links, aval, bsdf.inputs["Alpha"])

        return bsdf.outputs["BSDF"]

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
