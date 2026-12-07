"""Symbolic Direct3D 11 pixel/vertex shader analyzer for DXHR materials."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

from ..core.dxbc import (
    OP_CB,
    OP_ICB,
    OP_IMM32,
    OP_INPUT,
    OP_NULL,
    OP_OUTPUT,
    OP_RESOURCE,
    OP_TEMP,
    SRV_DIM_TEXTURECUBE,
    DXBCInsn,
    DXBCOperand,
    DXBCProgram,
)

# Provenance bits tracked alongside register expressions
_PROV_T = 1
_PROV_B = 2
_PROV_N = 4
_PROV_TBN = _PROV_T | _PROV_B | _PROV_N
_PROV_CAM = 8
_PROV_REFL = 16
_PROV_SPEC_DIR = 32


@dataclass(frozen=True)
class TexBinding:
    source: str  # "local", "global", "instance"
    tex_id: int  # Section ID for local/instance, fallbackIndex & 0x1F for global
    wrap_flags: int = 7
    is_cube: bool = False
    is_normal: bool = False


class Expr:
    """Immutable hashable expression AST node."""

    __slots__ = ("_hash",)


@dataclass(frozen=True, eq=False)
class Const(Expr):
    val: float

    def __post_init__(self) -> None:
        v = 0.0 if abs(self.val) < 1e-7 else float(self.val)
        object.__setattr__(self, "val", v)
        object.__setattr__(self, "_hash", hash((0, round(v, 6))))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Const) and abs(self.val - other.val) < 1e-6


@dataclass(frozen=True, eq=False)
class Sym(Expr):
    name: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((1, self.name)))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sym) and self.name == other.name


@dataclass(frozen=True, eq=False)
class Tex2D(Expr):
    slot: int
    tex_id: int
    channel: int
    u: Expr
    v: Expr
    wrap_flags: int = 7
    is_normal: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_hash",
            hash((2, self.slot, self.tex_id, self.channel, hash(self.u), hash(self.v), self.wrap_flags, self.is_normal)),
        )

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        return (
            isinstance(other, Tex2D)
            and self._hash == other._hash
            and self.slot == other.slot
            and self.tex_id == other.tex_id
            and self.channel == other.channel
            and self.wrap_flags == other.wrap_flags
            and self.is_normal == other.is_normal
            and self.u == other.u
            and self.v == other.v
        )


@dataclass(frozen=True, eq=False)
class TexCube(Expr):
    slot: int
    tex_id: int
    channel: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((3, self.slot, self.tex_id, self.channel)))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, TexCube)
            and self.slot == other.slot
            and self.tex_id == other.tex_id
            and self.channel == other.channel
        )


@dataclass(frozen=True, eq=False)
class UnOp(Expr):
    op: str
    a: Expr

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((4, self.op, hash(self.a))))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        return isinstance(other, UnOp) and self._hash == other._hash and self.op == other.op and self.a == other.a


@dataclass(frozen=True, eq=False)
class BinOp(Expr):
    op: str
    a: Expr
    b: Expr

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((5, self.op, hash(self.a), hash(self.b))))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        return (
            isinstance(other, BinOp)
            and self._hash == other._hash
            and self.op == other.op
            and self.a == other.a
            and self.b == other.b
        )


@dataclass(frozen=True, eq=False)
class Select(Expr):
    cond: Expr
    a: Expr
    b: Expr

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((6, hash(self.cond), hash(self.a), hash(self.b))))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        return (
            isinstance(other, Select)
            and self._hash == other._hash
            and self.cond == other.cond
            and self.a == other.a
            and self.b == other.b
        )


_ZERO = Const(0.0)
_ONE = Const(1.0)


def _is_zero(e: Expr) -> bool:
    return isinstance(e, Const) and abs(e.val) < 1e-6


def _is_one(e: Expr) -> bool:
    return isinstance(e, Const) and abs(e.val - 1.0) < 1e-6


def _is_neg_one(e: Expr) -> bool:
    return isinstance(e, Const) and abs(e.val + 1.0) < 1e-6


def neg(a: Expr) -> Expr:
    if isinstance(a, Const):
        return Const(-a.val)
    if isinstance(a, UnOp) and a.op == "neg":
        return a.a
    if isinstance(a, BinOp) and a.op == "mul" and isinstance(a.a, Const):
        return mul(Const(-a.a.val), a.b)
    return UnOp("neg", a)


def absv(a: Expr) -> Expr:
    if isinstance(a, Const):
        return Const(abs(a.val))
    if isinstance(a, UnOp) and a.op == "neg":
        return absv(a.a)
    if isinstance(a, UnOp) and a.op == "abs":
        return a
    return UnOp("abs", a)


def sat(a: Expr) -> Expr:
    if isinstance(a, Const):
        return Const(min(1.0, max(0.0, a.val)))
    if isinstance(a, UnOp) and a.op == "sat":
        return a
    if isinstance(a, BinOp) and a.op == "mul" and _is_zero(a.a):
        return _ZERO
    return UnOp("sat", a)


def add(a: Expr, b: Expr) -> Expr:
    if _is_zero(a):
        return b
    if _is_zero(b):
        return a
    if isinstance(a, Const) and isinstance(b, Const):
        return Const(a.val + b.val)
    if isinstance(b, Const) and not isinstance(a, Const):
        a, b = b, a
    if isinstance(a, Const) and isinstance(b, BinOp) and b.op == "add" and isinstance(b.a, Const):
        return add(Const(a.val + b.a.val), b.b)
    if b == neg(a) or a == neg(b):
        return _ZERO
    return BinOp("add", a, b)


def mul(a: Expr, b: Expr) -> Expr:
    if _is_zero(a) or _is_zero(b):
        return _ZERO
    if _is_one(a):
        return b
    if _is_one(b):
        return a
    if _is_neg_one(a):
        return neg(b)
    if _is_neg_one(b):
        return neg(a)
    if isinstance(a, Const) and isinstance(b, Const):
        return Const(a.val * b.val)
    if isinstance(b, Const) and not isinstance(a, Const):
        a, b = b, a
    if isinstance(a, Const) and isinstance(b, BinOp) and b.op == "mul" and isinstance(b.a, Const):
        return mul(Const(a.val * b.a.val), b.b)
    if isinstance(a, Const) and isinstance(b, UnOp) and b.op == "neg":
        return mul(Const(-a.val), b.a)
    return BinOp("mul", a, b)


def div(a: Expr, b: Expr) -> Expr:
    if _is_zero(a):
        return _ZERO
    if _is_zero(b):
        # Deadzone bypass: 1 / 0 in deadzone clamp shouldn't produce NaN/inf
        return _ZERO
    if _is_one(b):
        return a
    if isinstance(b, Const):
        return mul(a, Const(1.0 / b.val))
    return BinOp("div", a, b)


def min_e(a: Expr, b: Expr) -> Expr:
    if a == b:
        return a
    if isinstance(a, Const) and isinstance(b, Const):
        return Const(min(a.val, b.val))
    return BinOp("min", a, b)


def max_e(a: Expr, b: Expr) -> Expr:
    if a == b:
        return a
    if isinstance(a, Const) and isinstance(b, Const):
        return Const(max(a.val, b.val))
    return BinOp("max", a, b)


def unop(op: str, a: Expr) -> Expr:
    if op == "neg":
        return neg(a)
    if op == "abs":
        return absv(a)
    if op == "sat":
        return sat(a)
    if isinstance(a, Const):
        v = a.val
        if op == "sqrt":
            return Const(math.sqrt(max(0.0, v)))
        if op == "rsq":
            return Const(1.0 / math.sqrt(v)) if v > 1e-12 else Const(0.0)
        if op == "exp":
            return Const(math.pow(2.0, max(-30.0, min(30.0, v))))
        if op == "log":
            return Const(math.log2(v)) if v > 1e-12 else Const(-30.0)
        if op == "frc":
            return Const(v - math.floor(v))
        if op == "round_z":
            return Const(math.trunc(v))
        if op == "round_ni":
            return Const(math.floor(v))
        if op == "round_pi":
            return Const(math.ceil(v))
        if op == "round_ne":
            return Const(round(v))
    return UnOp(op, a)


def cmp_e(op: str, a: Expr, b: Expr) -> Expr:
    if isinstance(a, Const) and isinstance(b, Const):
        res = False
        if op == "lt":
            res = a.val < b.val
        elif op == "ge":
            res = a.val >= b.val
        elif op == "eq":
            res = abs(a.val - b.val) < 1e-6
        elif op == "ne":
            res = abs(a.val - b.val) >= 1e-6
        return _ONE if res else _ZERO
    return BinOp(op, a, b)


def select_e(cond: Expr, a: Expr, b: Expr) -> Expr:
    if isinstance(cond, Const):
        return a if abs(cond.val) >= 1e-6 else b
    if a == b:
        return a
    return Select(cond, a, b)


def expr_to_float(e: Expr) -> float | None:
    return e.val if isinstance(e, Const) else None


def expr_uses_sym(e: Expr, name_prefix: str) -> bool:
    seen: set[int] = set()
    stack: list[Expr] = [e]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        if isinstance(cur, Sym):
            if cur.name.startswith(name_prefix):
                return True
        elif isinstance(cur, Tex2D):
            stack.append(cur.u)
            stack.append(cur.v)
        elif isinstance(cur, UnOp):
            stack.append(cur.a)
        elif isinstance(cur, BinOp):
            stack.append(cur.a)
            stack.append(cur.b)
        elif isinstance(cur, Select):
            stack.append(cur.cond)
            stack.append(cur.a)
            stack.append(cur.b)
    return False


def _expr_has_cube(e: Expr) -> bool:
    stack: list[Expr] = [e]
    while stack:
        cur = stack.pop()
        if isinstance(cur, TexCube):
            return True
        if isinstance(cur, UnOp):
            stack.append(cur.a)
        elif isinstance(cur, BinOp):
            stack.extend((cur.a, cur.b))
        elif isinstance(cur, Select):
            stack.extend((cur.cond, cur.a, cur.b))
    return False


def _eval_with_tex(e: Expr, tex_val: float) -> float | None:
    """Numerically evaluate `e` with every Tex2D channel replaced by `tex_val`; None if not closed."""
    if isinstance(e, Const):
        return e.val
    if isinstance(e, Tex2D):
        return tex_val
    if isinstance(e, UnOp):
        a = _eval_with_tex(e.a, tex_val)
        if a is None:
            return None
        if e.op == "neg":
            return -a
        if e.op == "abs":
            return abs(a)
        if e.op == "sat":
            return min(1.0, max(0.0, a))
        if e.op == "sqrt":
            return math.sqrt(a) if a >= 0.0 else None
        return None
    if isinstance(e, BinOp):
        a = _eval_with_tex(e.a, tex_val)
        b = _eval_with_tex(e.b, tex_val)
        if a is None or b is None:
            return None
        if e.op == "add":
            return a + b
        if e.op == "mul":
            return a * b
        if e.op == "div":
            return a / b if abs(b) > 1e-12 else None
        if e.op == "min":
            return min(a, b)
        if e.op == "max":
            return max(a, b)
        return None
    return None


def partial_eval(
    e: Expr,
    env: dict[str, Expr],
    *,
    drop_light_sat: bool = False,
    memo: dict[int, Expr] | None = None,
) -> Expr:
    if memo is None:
        memo = {}
    eid = id(e)
    cached = memo.get(eid)
    if cached is not None:
        return cached

    res: Expr
    if isinstance(e, Const):
        res = e
    elif isinstance(e, Sym):
        res = env.get(e.name, e)
    elif isinstance(e, TexCube):
        res = env.get("ENV_CUBE", e)
    elif isinstance(e, Tex2D):
        nu = partial_eval(e.u, env, drop_light_sat=drop_light_sat, memo=memo)
        nv = partial_eval(e.v, env, drop_light_sat=drop_light_sat, memo=memo)
        if nu is e.u and nv is e.v:
            res = e
        else:
            res = Tex2D(e.slot, e.tex_id, e.channel, nu, nv, e.wrap_flags, e.is_normal)
    elif isinstance(e, UnOp):
        if drop_light_sat and e.op == "sat" and expr_uses_sym(e.a, "LIGHT"):
            res = partial_eval(e.a, env, drop_light_sat=True, memo=memo)
        else:
            na = partial_eval(e.a, env, drop_light_sat=drop_light_sat, memo=memo)
            res = unop(e.op, na)
    elif isinstance(e, BinOp):
        na = partial_eval(e.a, env, drop_light_sat=drop_light_sat, memo=memo)
        nb = partial_eval(e.b, env, drop_light_sat=drop_light_sat, memo=memo)
        if e.op == "add":
            res = add(na, nb)
        elif e.op == "mul":
            res = mul(na, nb)
        elif e.op == "div":
            res = div(na, nb)
        elif e.op == "min":
            res = min_e(na, nb)
        elif e.op == "max":
            res = max_e(na, nb)
        else:
            res = cmp_e(e.op, na, nb)
    elif isinstance(e, Select):
        nc = partial_eval(e.cond, env, drop_light_sat=drop_light_sat, memo=memo)
        if isinstance(nc, Const):
            branch = e.a if abs(nc.val) >= 1e-6 else e.b
            res = partial_eval(branch, env, drop_light_sat=drop_light_sat, memo=memo)
        else:
            na = partial_eval(e.a, env, drop_light_sat=drop_light_sat, memo=memo)
            nb = partial_eval(e.b, env, drop_light_sat=drop_light_sat, memo=memo)
            res = select_e(nc, na, nb)
    else:
        res = e

    memo[eid] = res
    return res


def unpack_cb_rows(buf: bytes) -> list[tuple[float, float, float, float]]:
    if not buf:
        return []
    n_rows = len(buf) // 16
    rows: list[tuple[float, float, float, float]] = []
    for i in range(n_rows):
        rows.append(struct.unpack_from("<4f", buf, i * 16))
    return rows


def detect_vs_uv2_info(vs_prog: DXBCProgram | None) -> tuple[bool, bool]:
    """Return `(uses_tc1, zw_is_swapped)` for how the VS packs `TEXCOORD0.zw`."""
    if vs_prog is None:
        return False, False
    tc0_out = [reg for reg, (name, si, _m, _sv) in vs_prog.osgn.items() if name == "TEXCOORD" and si == 0]
    if not tc0_out:
        return False, False
    oreg = tc0_out[0]

    tc1_in = {reg for reg, (name, si, _m, _sv) in vs_prog.isgn.items() if name == "TEXCOORD" and si == 1}
    tc0_in = {reg for reg, (name, si, _m, _sv) in vs_prog.isgn.items() if name == "TEXCOORD" and si == 0}

    uses_tc1 = False
    swapped = False
    for ins in vs_prog.insns:
        if not ins.operands:
            continue
        dst = ins.operands[0]
        if dst.otype == OP_OUTPUT and dst.indices == (oreg,) and (dst.mask & 0xC):
            for src in ins.operands[1:]:
                if src.otype == OP_INPUT and src.indices:
                    ireg = src.indices[0]
                    if ireg in tc1_in:
                        uses_tc1 = True
                        if src.swizzle[2] == 1 and src.swizzle[3] == 0:
                            swapped = True
                    elif ireg in tc0_in:
                        if src.swizzle[2] == 1 and src.swizzle[3] == 0:
                            swapped = True
    return uses_tc1, swapped


def _extract_vs_uv_scales(
    vs_prog: DXBCProgram | None,
    vs_cb_rows: list[tuple[float, float, float, float]],
    vs_first_row: int,
) -> tuple[float, float, float, float]:
    """Return `(scale_u1, scale_v1, scale_u2, scale_v2)` applied by the vertex shader to UV1/UV2."""
    # Default identity scaling
    s_u1, s_v1, s_u2, s_v2 = 1.0, 1.0, 1.0, 1.0
    if vs_prog is None or not vs_cb_rows:
        return s_u1, s_v1, s_u2, s_v2
    tc0_out = [reg for reg, (name, si, _m, _sv) in vs_prog.osgn.items() if name == "TEXCOORD" and si == 0]
    if not tc0_out:
        return s_u1, s_v1, s_u2, s_v2
    oreg = tc0_out[0]
    for ins in vs_prog.insns:
        if ins.opname != "mul" or len(ins.operands) < 3:
            continue
        dst, s0, s1 = ins.operands[0], ins.operands[1], ins.operands[2]
        if dst.otype != OP_OUTPUT or dst.indices != (oreg,):
            continue
        cb_op = s1 if s1.otype == OP_CB else (s0 if s0.otype == OP_CB else None)
        if cb_op is None or len(cb_op.indices) < 2 or cb_op.indices[0] != 3:
            continue
        ridx = cb_op.indices[1]
        if 0 <= ridx < len(vs_cb_rows):
            row = vs_cb_rows[ridx]
            vals = [row[cb_op.swizzle[c]] for c in range(4)]
            if dst.mask & 1:
                s_u1 = vals[0]
            if dst.mask & 2:
                s_v1 = vals[1]
            if dst.mask & 4:
                s_v2 = vals[2]
            if dst.mask & 8:
                s_u2 = vals[3]
    return s_u1, s_v1, s_u2, s_v2


@dataclass
class AnalyzedMaterial:
    base_color: tuple[Expr, Expr, Expr] | None = None
    emission: tuple[Expr, Expr, Expr] | None = None
    specular_tint: tuple[Expr, Expr, Expr] | None = None
    specular_power: float = 20.0
    # Set when the Phong exponent is texture-driven; `specular_power` then holds a mid-grey estimate
    specular_power_expr: Expr | None = None
    reflection_weight: tuple[Expr, Expr, Expr] | None = None
    normal: tuple[Expr, Expr, Expr] | None = None
    alpha: Expr | None = None
    uses_uv2: bool = False
    uses_color: bool = False
    uses_global_light: bool = False
    is_glass: bool = False
    is_unlit: bool = False
    has_symbolic_branch: bool = False
    sampled_tex_ids: set[int] = field(default_factory=set)


_V_SPEC_DIRS = (
    (-0.7746, -0.4472, 0.4472),
    (-0.4472, 0.4472, 0.7746),
    (0.8945, 0.4472, 0.0),
)


def _vec_is_zero(v: tuple[Expr, Expr, Expr]) -> bool:
    return _is_zero(v[0]) and _is_zero(v[1]) and _is_zero(v[2])


def _vec_max_diff(a: tuple[Expr, Expr, Expr], b: tuple[Expr, Expr, Expr]) -> tuple[Expr, Expr, Expr]:
    return (add(a[0], neg(b[0])), add(a[1], neg(b[1])), add(a[2], neg(b[2])))


def analyze_pixel_shader(
    ps_prog: DXBCProgram,
    vs_prog: DXBCProgram | None,
    tex_bindings: dict[int, TexBinding],
    ps_cb_data: bytes,
    ps_first_row: int = 0,
    ps_num_rows: int = 0,
    vs_cb_data: bytes = b"",
    vs_first_row: int = 0,
    vs_num_rows: int = 0,
) -> AnalyzedMaterial | None:
    """Symbolically execute DXBC PS and decompose color, specular, reflection, normal, and alpha."""
    if not ps_prog.insns:
        return None

    ps_rows = unpack_cb_rows(ps_cb_data)
    vs_rows = unpack_cb_rows(vs_cb_data)
    uses_tc1_vs, zw_swapped = detect_vs_uv2_info(vs_prog)
    su1, sv1, su2, sv2 = _extract_vs_uv_scales(vs_prog, vs_rows, vs_first_row)

    uv1_u: Expr = mul(Sym("UV1_U"), Const(su1))
    uv1_v: Expr = mul(Sym("UV1_V"), Const(sv1))
    if zw_swapped:
        uv2_z: Expr = mul(Sym("UV2_V" if uses_tc1_vs else "UV1_V"), Const(sv2))
        uv2_w: Expr = mul(Sym("UV2_U" if uses_tc1_vs else "UV1_U"), Const(su2))
    else:
        uv2_z = mul(Sym("UV2_U" if uses_tc1_vs else "UV1_U"), Const(su2))
        uv2_w = mul(Sym("UV2_V" if uses_tc1_vs else "UV1_V"), Const(sv2))

    # Build CB3 row lookup for PS (material rows start at 0; instance rows start at ps_first_row)
    ps_cb3: dict[int, tuple[float, float, float, float]] = {}
    for i, r in enumerate(ps_rows):
        ps_cb3[i] = r
    for i in range(ps_num_rows):
        ps_cb3.setdefault(ps_first_row + i, (1.0, 1.0, 1.0, 1.0))

    # Seed input registers v0..vN from PS ISGN
    inputs: dict[int, list[Expr]] = {}
    input_prov: dict[int, list[int]] = {}
    for reg, (sem_name, sem_idx, _mask, _sv) in ps_prog.isgn.items():
        if sem_name == "TEXCOORD" and sem_idx == 0:
            # o.xy = UV1, o.zw = UV2 (swapped if VS swapped)
            inputs[reg] = [uv1_u, uv1_v, uv2_z, uv2_w]
            input_prov[reg] = [0, 0, 0, 0]
        elif sem_name == "COLOR":
            inputs[reg] = [Sym("COL_R"), Sym("COL_G"), Sym("COL_B"), Sym("COL_A")]
            input_prov[reg] = [0, 0, 0, 0]
        elif sem_name == "TEXCOORD" and sem_idx == 2:
            inputs[reg] = [_ZERO, _ZERO, _ONE, _ZERO]
            input_prov[reg] = [_PROV_N, _PROV_N, _PROV_N, 0]
        elif sem_name == "TEXCOORD" and sem_idx == 3:
            inputs[reg] = [_ONE, _ZERO, _ZERO, _ZERO]
            input_prov[reg] = [_PROV_T, _PROV_T, _PROV_T, 0]
        elif sem_name == "TEXCOORD" and sem_idx == 4:
            inputs[reg] = [_ZERO, _ONE, _ZERO, _ZERO]
            input_prov[reg] = [_PROV_B, _PROV_B, _PROV_B, 0]
        elif sem_name == "TEXCOORD" and sem_idx in (5, 6):
            # View/world position: set to 0 so camPos - pos == V, fog factor w=0
            inputs[reg] = [_ZERO, _ZERO, _ZERO, _ZERO]
            input_prov[reg] = [0, 0, 0, 0]
        elif sem_name == "SV_Position":
            inputs[reg] = [Const(0.5), Const(0.5), _ZERO, _ONE]
            input_prov[reg] = [0, 0, 0, 0]
        elif sem_name == "SV_IsFrontFace":
            inputs[reg] = [_ONE, _ONE, _ONE, _ONE]
            input_prov[reg] = [0, 0, 0, 0]
        else:
            inputs[reg] = [_ZERO, _ZERO, _ZERO, _ZERO]
            input_prov[reg] = [0, 0, 0, 0]

    temps: dict[int, list[Expr]] = {}
    temp_prov: dict[int, list[int]] = {}
    outputs: dict[int, list[Expr]] = {}

    def get_cb(cb_idx: int, row: int) -> tuple[list[Expr], list[int]]:
        if cb_idx == 1:
            if row in (0, 2):
                # Instance tint color & alpha multiplier
                return [_ONE, _ONE, _ONE, _ONE], [0, 0, 0, 0]
            return [_ONE, _ONE, _ONE, _ONE], [0, 0, 0, 0]
        if cb_idx == 2:
            if row == 10:
                # Camera position in view/world space
                return [_ZERO, _ZERO, _ONE, _ONE], [_PROV_CAM, _PROV_CAM, _PROV_CAM, 0]
            if row in (27, 28, 29, 33):
                # Cancel hemisphere ambient (27/28), fog (29), augmentation highlight (33)
                return [_ZERO, _ZERO, _ZERO, _ZERO], [0, 0, 0, 0]
            if row == 43:
                return [_ONE, _ONE, _ONE, _ONE], [0, 0, 0, 0]
            if row == 44:
                return [_ZERO, _ZERO, _ONE, _ONE], [0, 0, 0, 0]
            if row == 24:
                # Time
                return [_ZERO, _ZERO, _ZERO, _ZERO], [0, 0, 0, 0]
            return [_ONE, _ONE, _ONE, _ONE], [0, 0, 0, 0]
        if cb_idx == 3:
            r = ps_cb3.get(row)
            if r is not None:
                return [Const(r[0]), Const(r[1]), Const(r[2]), Const(r[3])], [0, 0, 0, 0]
            return [_ZERO, _ZERO, _ZERO, _ZERO], [0, 0, 0, 0]
        if cb_idx == 4:
            # Skip all forward point/spot lights & deferred AO branch
            return [_ZERO, _ZERO, _ZERO, _ZERO], [0, 0, 0, 0]
        if cb_idx == 5:
            # Per-instance user color buffer (default white)
            return [_ONE, _ONE, _ONE, _ONE], [0, 0, 0, 0]
        return [_ZERO, _ZERO, _ZERO, _ZERO], [0, 0, 0, 0]

    def read_op(op: DXBCOperand) -> tuple[list[Expr], list[int]]:
        ot = op.otype
        vals: list[Expr]
        provs: list[int]
        if ot == OP_IMM32:
            f = op.imm_f or (0.0, 0.0, 0.0, 0.0)
            vals = [Const(f[0]), Const(f[1]), Const(f[2]), Const(f[3])]
            provs = [0, 0, 0, 0]
        elif ot == OP_TEMP:
            reg = op.indices[0] if op.indices else 0
            vals = temps.get(reg, [_ZERO, _ZERO, _ZERO, _ZERO])
            provs = temp_prov.get(reg, [0, 0, 0, 0])
        elif ot == OP_INPUT:
            reg = op.indices[0] if op.indices else 0
            vals = inputs.get(reg, [_ZERO, _ZERO, _ZERO, _ZERO])
            provs = input_prov.get(reg, [0, 0, 0, 0])
        elif ot == OP_CB:
            cb_idx = op.indices[0] if len(op.indices) > 0 else 0
            row = op.indices[1] if len(op.indices) > 1 else 0
            vals, provs = get_cb(cb_idx, row)
        elif ot == OP_ICB:
            row = op.indices[0] if op.indices else 0
            if 0 <= row < len(ps_prog.icb):
                r = ps_prog.icb[row]
                vals = [Const(r[0]), Const(r[1]), Const(r[2]), Const(r[3])]
            else:
                vals = [_ZERO, _ZERO, _ZERO, _ZERO]
            provs = [0, 0, 0, 0]
        else:
            vals = [_ZERO, _ZERO, _ZERO, _ZERO]
            provs = [0, 0, 0, 0]

        out_v: list[Expr] = []
        out_p: list[int] = []
        for c in range(4):
            sc = op.swizzle[c]
            v = vals[sc]
            p = provs[sc]
            if op.abs:
                v = absv(v)
            if op.neg:
                v = neg(v)
            out_v.append(v)
            out_p.append(p)
        return out_v, out_p

    def write_dst(op: DXBCOperand, vals: list[Expr], provs: list[int], saturate: bool = False) -> None:
        ot = op.otype
        if ot == OP_NULL:
            return
        mask = op.mask if op.mask else 0xF
        reg = op.indices[0] if op.indices else 0
        if ot == OP_TEMP:
            cur_v = temps.setdefault(reg, [_ZERO, _ZERO, _ZERO, _ZERO])
            cur_p = temp_prov.setdefault(reg, [0, 0, 0, 0])
        elif ot == OP_OUTPUT:
            cur_v = outputs.setdefault(reg, [_ZERO, _ZERO, _ZERO, _ZERO])
            cur_p = [0, 0, 0, 0]
        else:
            return

        for c in range(4):
            if mask & (1 << c):
                v = sat(vals[c]) if saturate else vals[c]
                cur_v[c] = v
                cur_p[c] = provs[c]

    captured_normal: tuple[Expr, Expr, Expr] | None = None
    captured_spec_powers: list[float] = []
    captured_spec_power_expr: Expr | None = None
    sampled_tex_ids: set[int] = set()
    has_symbolic_branch = False

    # Branch stack: list of (parent_active, branch_active, is_symbolic)
    branch_stack: list[tuple[bool, bool, bool]] = []

    def is_active() -> bool:
        return all(b[1] for b in branch_stack)

    for ins in ps_prog.insns:
        op = ins.opname
        n_ops = len(ins.operands)
        if op == "if":
            parent_act = is_active()
            if not parent_act or n_ops < 1:
                branch_stack.append((False, False, False))
                continue
            cond_v, _ = read_op(ins.operands[0])
            cf = expr_to_float(cond_v[0])
            if cf is not None:
                taken = (abs(cf) >= 1e-6) if ins.test_nz else (abs(cf) < 1e-6)
                branch_stack.append((True, taken, False))
            else:
                has_symbolic_branch = True
                branch_stack.append((True, True, True))
            continue
        if op == "else":
            if branch_stack:
                p_act, b_act, is_sym = branch_stack.pop()
                if not p_act:
                    branch_stack.append((False, False, False))
                elif is_sym and b_act:
                    branch_stack.append((p_act, False, True))
                else:
                    branch_stack.append((p_act, not b_act, is_sym))
            continue
        if op == "endif":
            if branch_stack:
                branch_stack.pop()
            continue
        if op in ("loop", "endloop", "break", "breakc", "discard", "retc"):
            continue
        if op == "ret":
            if is_active():
                break
            continue

        if not is_active():
            continue

        if op == "mov":
            if n_ops < 2:
                continue
            s, sp = read_op(ins.operands[1])
            write_dst(ins.operands[0], s, sp, ins.saturate)

        elif op == "movc":
            if n_ops < 4:
                continue
            c, _ = read_op(ins.operands[1])
            a, ap = read_op(ins.operands[2])
            b, bp = read_op(ins.operands[3])
            out_v = [select_e(c[i], a[i], b[i]) for i in range(4)]
            out_p = [
                (ap[i] if abs(c[i].val) >= 1e-6 else bp[i]) if isinstance(c[i], Const) else (ap[i] | bp[i])
                for i in range(4)
            ]
            write_dst(ins.operands[0], out_v, out_p, ins.saturate)

        elif op == "add":
            if n_ops < 3:
                continue
            a, ap = read_op(ins.operands[1])
            b, bp = read_op(ins.operands[2])
            out_v = [add(a[i], b[i]) for i in range(4)]
            out_p = [ap[i] | bp[i] for i in range(4)]
            dst = ins.operands[0]
            if not any((p & (_PROV_T | _PROV_B | _PROV_N)) == _PROV_TBN for p in ap[:3]) and (
                (out_p[0] & _PROV_TBN) == _PROV_TBN
                and (out_p[1] & _PROV_TBN) == _PROV_TBN
                and (out_p[2] & _PROV_TBN) == _PROV_TBN
            ):
                captured_normal = (out_v[0], out_v[1], out_v[2])
                out_v = [_ZERO, _ZERO, _ONE, out_v[3]]
                out_p = [_PROV_N, _PROV_N, _PROV_N, out_p[3]]
            write_dst(dst, out_v, out_p, ins.saturate)

        elif op == "mul":
            if n_ops < 3:
                continue
            a, ap = read_op(ins.operands[1])
            b, bp = read_op(ins.operands[2])
            out_v = [mul(a[i], b[i]) for i in range(4)]
            out_p = [ap[i] | bp[i] for i in range(4)]
            # Preserve view direction or normal provenance through uniform normalization scale
            for i in range(4):
                if (ap[i] & _PROV_CAM) or (bp[i] & _PROV_CAM):
                    out_p[i] = _PROV_CAM
                elif (ap[i] & _PROV_REFL) or (bp[i] & _PROV_REFL):
                    out_p[i] = _PROV_REFL
            write_dst(ins.operands[0], out_v, out_p, ins.saturate)

        elif op == "mad":
            if n_ops < 4:
                continue
            a, ap = read_op(ins.operands[1])
            b, bp = read_op(ins.operands[2])
            c, cp = read_op(ins.operands[3])

            # Check reflect vector: mad(N, -2*NDOTV, V)
            is_reflect = (
                ((ap[0] & _PROV_N) and (cp[0] & _PROV_CAM))
                or ((bp[0] & _PROV_N) and (cp[0] & _PROV_CAM))
                or ((ap[0] & _PROV_N) and any(isinstance(b[k], BinOp) and expr_uses_sym(b[k], "NDOTV") for k in range(3)))
                or ((bp[0] & _PROV_N) and any(isinstance(a[k], BinOp) and expr_uses_sym(a[k], "NDOTV") for k in range(3)))
            )
            out_v = [add(mul(a[i], b[i]), c[i]) for i in range(4)]
            out_p = [ap[i] | bp[i] | cp[i] for i in range(4)]

            if is_reflect:
                out_v = [_ZERO, _ZERO, Const(-1.0), out_v[3]]
                out_p = [_PROV_REFL, _PROV_REFL, _PROV_REFL, out_p[3]]
            elif (
                (out_p[0] & _PROV_TBN) == _PROV_TBN
                and (out_p[1] & _PROV_TBN) == _PROV_TBN
                and (out_p[2] & _PROV_TBN) == _PROV_TBN
                and not (ap[0] & _PROV_TBN == _PROV_TBN or bp[0] & _PROV_TBN == _PROV_TBN or cp[0] & _PROV_TBN == _PROV_TBN)
            ):
                captured_normal = (out_v[0], out_v[1], out_v[2])
                out_v = [_ZERO, _ZERO, _ONE, out_v[3]]
                out_p = [_PROV_N, _PROV_N, _PROV_N, out_p[3]]

            write_dst(ins.operands[0], out_v, out_p, ins.saturate)

        elif op == "div":
            if n_ops < 3:
                continue
            a, ap = read_op(ins.operands[1])
            b, bp = read_op(ins.operands[2])
            out_v = [
                (_ONE if (ins.saturate and _is_zero(b[i]) and not _is_zero(a[i])) else div(a[i], b[i]))
                for i in range(4)
            ]
            out_p = [ap[i] | bp[i] for i in range(4)]
            write_dst(ins.operands[0], out_v, out_p, ins.saturate)

        elif op in ("dp2", "dp3", "dp4"):
            if n_ops < 3:
                continue
            n = 2 if op == "dp2" else (3 if op == "dp3" else 4)
            a, ap = read_op(ins.operands[1])
            b, bp = read_op(ins.operands[2])
            p_a = 0
            p_b = 0
            for i in range(n):
                p_a |= ap[i]
                p_b |= bp[i]

            val: Expr | None = None
            out_flag = 0
            if (p_a == _PROV_N and p_b == _PROV_N) or (p_a == _PROV_CAM and p_b == _PROV_CAM) or (p_a == _PROV_REFL and p_b == _PROV_REFL):
                val = _ONE
            elif (p_a == _PROV_CAM and p_b == _PROV_N) or (p_a == _PROV_N and p_b == _PROV_CAM):
                val = Sym("NDOTV")
            elif (p_a == _PROV_REFL and all(isinstance(b[k], Const) for k in range(n))) or (
                p_b == _PROV_REFL and all(isinstance(a[k], Const) for k in range(n))
            ):
                val = Sym("SPEC_DIR_LOBE")
                out_flag = _PROV_SPEC_DIR
            elif op == "dp3" and (p_a & _PROV_SPEC_DIR or p_b & _PROV_SPEC_DIR):
                val = Sym("SPEC_LOBE")
                out_flag = _PROV_SPEC_DIR
            else:
                acc = mul(a[0], b[0])
                for i in range(1, n):
                    acc = add(acc, mul(a[i], b[i]))
                val = sat(acc) if ins.saturate else acc

            write_dst(ins.operands[0], [val, val, val, val], [out_flag] * 4, False)

        elif op == "min":
            if n_ops < 3:
                continue
            a, ap = read_op(ins.operands[1])
            b, bp = read_op(ins.operands[2])
            out_v: list[Expr] = []
            for i in range(4):
                if expr_uses_sym(a[i], "SPEC_LOBE") and isinstance(b[i], Const) and abs(b[i].val - 1.0) < 1e-5:
                    out_v.append(Sym("SPEC_LOBE"))
                elif expr_uses_sym(b[i], "SPEC_LOBE") and isinstance(a[i], Const) and abs(a[i].val - 1.0) < 1e-5:
                    out_v.append(Sym("SPEC_LOBE"))
                else:
                    out_v.append(min_e(a[i], b[i]))
            write_dst(ins.operands[0], out_v, [ap[i] | bp[i] for i in range(4)], ins.saturate)

        elif op == "max":
            if n_ops < 3:
                continue
            a, ap = read_op(ins.operands[1])
            b, bp = read_op(ins.operands[2])
            out_v = [max_e(a[i], b[i]) for i in range(4)]
            write_dst(ins.operands[0], out_v, [ap[i] | bp[i] for i in range(4)], ins.saturate)

        elif op == "log":
            if n_ops < 2:
                continue
            a, ap = read_op(ins.operands[1])
            out_v: list[Expr] = []
            for i in range(4):
                if isinstance(a[i], Sym) and a[i].name == "SPEC_DIR_LOBE":
                    out_v.append(Sym("SPEC_DIR_LOG"))
                else:
                    out_v.append(unop("log", a[i]))
            write_dst(ins.operands[0], out_v, ap, ins.saturate)

        elif op == "exp":
            if n_ops < 2:
                continue
            a, ap = read_op(ins.operands[1])
            out_v = []
            for i in range(4):
                if expr_uses_sym(a[i], "SPEC_DIR_LOG"):
                    # Capture exponent power when form is mul(Const(p), Sym("SPEC_DIR_LOG"))
                    if isinstance(a[i], BinOp) and a[i].op == "mul":
                        pf = expr_to_float(a[i].a) or expr_to_float(a[i].b)
                        if pf is not None and pf > 0.5:
                            captured_spec_powers.append(pf)
                        elif pf is None and captured_spec_power_expr is None:
                            # Texture-driven exponent, e.g. chr_cloth `lerp(cb3[7].w, cb3[1].w, mask)`
                            p_expr = a[i].b if expr_uses_sym(a[i].a, "SPEC_DIR_LOG") else a[i].a
                            if not any(
                                expr_uses_sym(p_expr, s) for s in ("SPEC_", "LIGHT", "NDOTV", "COL_")
                            ) and not _expr_has_cube(p_expr):
                                captured_spec_power_expr = p_expr
                    out_v.append(Sym("SPEC_LOBE"))
                else:
                    out_v.append(unop("exp", a[i]))
            write_dst(ins.operands[0], out_v, ap, ins.saturate)

        elif op in ("sqrt", "rsq", "frc", "round_z", "round_ni", "round_pi", "round_ne"):
            if n_ops < 2:
                continue
            a, ap = read_op(ins.operands[1])
            out_v = [unop(op, a[i]) for i in range(4)]
            write_dst(ins.operands[0], out_v, ap, ins.saturate)

        elif op == "sincos":
            if n_ops < 3:
                continue
            a, ap = read_op(ins.operands[2])
            if ins.operands[0].otype != OP_NULL:
                write_dst(ins.operands[0], [unop("sin", a[i]) for i in range(4)], ap, ins.saturate)
            if ins.operands[1].otype != OP_NULL:
                write_dst(ins.operands[1], [unop("cos", a[i]) for i in range(4)], ap, ins.saturate)

        elif op in ("lt", "ge", "eq", "ne", "ilt", "ige", "ieq", "ine", "ult", "uge"):
            if n_ops < 3:
                continue
            base_op = op[1:] if op[0] in ("i", "u") else op
            a, _ = read_op(ins.operands[1])
            b, _ = read_op(ins.operands[2])
            out_v = [cmp_e(base_op, a[i], b[i]) for i in range(4)]
            write_dst(ins.operands[0], out_v, [0, 0, 0, 0], False)

        elif op in ("deriv_rtx", "deriv_rty"):
            if n_ops < 1:
                continue
            write_dst(ins.operands[0], [_ZERO, _ZERO, _ZERO, _ZERO], [0, 0, 0, 0], False)

        elif op in ("sample", "sample_l", "sample_b", "sample_d", "sample_c", "sample_c_lz", "ld"):
            if n_ops < 3:
                continue
            uv, uv_prov = read_op(ins.operands[1])
            t_op = ins.operands[2]
            t_slot = t_op.indices[0] if t_op.indices else 0
            tb = tex_bindings.get(t_slot)
            rdef = ps_prog.rdef_textures.get(t_slot)
            is_cube = (tb is not None and tb.is_cube) or (rdef is not None and rdef[1] == SRV_DIM_TEXTURECUBE)

            if tb is not None and tb.source == "global":
                fi = tb.tex_id
                if fi == 12:
                    raw = [Sym("LIGHT"), Sym("LIGHT"), Sym("LIGHT"), Sym("LIGHT")]
                else:
                    raw = [_ONE, _ONE, _ONE, _ONE]
            elif tb is None and not is_cube and (
                t_slot == 15 or (rdef is not None and "AttenuationSampler" in rdef[0])
            ):
                raw = [_ZERO, _ZERO, _ZERO, _ZERO]
            elif is_cube:
                tid = tb.tex_id if tb is not None else 0
                raw = [TexCube(t_slot, tid, c) for c in range(4)]
            elif (
                ((uv_prov[0] & _PROV_N) or (uv_prov[1] & _PROV_N))
                and not expr_uses_sym(uv[0], "UV")
                and not expr_uses_sym(uv[1], "UV")
            ):
                tid = tb.tex_id if tb is not None else 0
                raw = [TexCube(t_slot, tid, c) for c in range(4)]
            else:
                tid = tb.tex_id if tb is not None else 0
                wflags = tb.wrap_flags if tb is not None else 7
                isn = tb.is_normal if tb is not None else False
                if tid != 0:
                    sampled_tex_ids.add(tid)
                u_expr = uv[0]
                v_expr = uv[1]
                raw = [Tex2D(t_slot, tid, c, u_expr, v_expr, wflags, isn) for c in range(4)]

            out_v = [raw[t_op.swizzle[c]] for c in range(4)]
            write_dst(ins.operands[0], out_v, [0, 0, 0, 0], ins.saturate)

        elif op in ("ftoi", "ftou", "itof", "ineg"):
            if n_ops < 2:
                continue
            a, ap = read_op(ins.operands[1])
            write_dst(ins.operands[0], a, ap, False)

    # Collapse sums/muls of SPEC_LOBE nicely: normalize any multiple SPEC_LOBE occurrences?
    # Note: in `add(SPEC_LOBE, SPEC_LOBE)`, keep `SYM("SPEC_LOBE")` via cleanup during partial eval!
    o0 = outputs.get(0)
    if o0 is None:
        return None

    def _collapse_spec(e: Expr, memo: dict[int, Expr] | None = None) -> Expr:
        if memo is None:
            memo = {}
        eid = id(e)
        if eid in memo:
            return memo[eid]
        r: Expr
        if isinstance(e, BinOp) and e.op == "add":
            la = _collapse_spec(e.a, memo)
            lb = _collapse_spec(e.b, memo)
            if isinstance(la, Sym) and la.name == "SPEC_LOBE" and isinstance(lb, Sym) and lb.name == "SPEC_LOBE":
                r = Sym("SPEC_LOBE")
            else:
                r = add(la, lb)
        elif isinstance(e, BinOp) and e.op == "min":
            la = _collapse_spec(e.a, memo)
            lb = _collapse_spec(e.b, memo)
            if isinstance(la, Sym) and la.name == "SPEC_LOBE" and isinstance(lb, Const):
                r = la
            elif isinstance(lb, Sym) and lb.name == "SPEC_LOBE" and isinstance(la, Const):
                r = lb
            else:
                r = min_e(la, lb)
        elif isinstance(e, BinOp) and e.op in ("mul", "div", "max", "lt", "ge", "eq", "ne"):
            la = _collapse_spec(e.a, memo)
            lb = _collapse_spec(e.b, memo)
            if e.op == "mul":
                r = mul(la, lb)
            elif e.op == "div":
                r = div(la, lb)
            elif e.op == "max":
                r = max_e(la, lb)
            else:
                r = cmp_e(e.op, la, lb)
        elif isinstance(e, UnOp):
            r = unop(e.op, _collapse_spec(e.a, memo))
        elif isinstance(e, Select):
            r = select_e(
                _collapse_spec(e.cond, memo),
                _collapse_spec(e.a, memo),
                _collapse_spec(e.b, memo),
            )
        else:
            r = e
        memo[eid] = r
        return r

    rgb_raw = (_collapse_spec(o0[0]), _collapse_spec(o0[1]), _collapse_spec(o0[2]))
    alpha_raw = _collapse_spec(o0[3])

    uses_light = any(expr_uses_sym(c, "LIGHT") for c in rgb_raw)
    uses_spec = any(expr_uses_sym(c, "SPEC_LOBE") for c in rgb_raw)

    def eval_rgb(env: dict[str, Expr]) -> tuple[Expr, Expr, Expr]:
        m: dict[int, Expr] = {}
        return (
            partial_eval(rgb_raw[0], env, drop_light_sat=True, memo=m),
            partial_eval(rgb_raw[1], env, drop_light_sat=True, memo=m),
            partial_eval(rgb_raw[2], env, drop_light_sat=True, memo=m),
        )

    ndotv_env = {"NDOTV": _ONE} if uses_light else {}
    unlit = eval_rgb({"LIGHT": _ZERO, "SPEC_LOBE": _ZERO, "ENV_CUBE": _ZERO, **ndotv_env})
    if uses_light:
        # Factor 2.0 on DeferredBufferTexture: LIGHT = 0.5 cancels the * 2.0
        with_diff = eval_rgb({"LIGHT": Const(0.5), "SPEC_LOBE": _ZERO, "ENV_CUBE": _ZERO, "NDOTV": _ONE})
        base_color = _vec_max_diff(with_diff, unlit)
    else:
        with_diff = unlit
        base_color = (_ZERO, _ZERO, _ZERO)

    if uses_spec:
        with_spec = eval_rgb(
            {
                "LIGHT": Const(0.5) if uses_light else _ONE,
                "SPEC_LOBE": _ONE,
                "ENV_CUBE": _ZERO,
                **ndotv_env,
            }
        )
        spec_tint = _vec_max_diff(with_spec, with_diff)
    else:
        spec_tint = (_ZERO, _ZERO, _ZERO)

    with_refl = eval_rgb(
        {
            "LIGHT": Const(0.5) if uses_light else _ONE,
            "SPEC_LOBE": _ZERO,
            "ENV_CUBE": _ONE,
        }
    )
    refl_weight = _vec_max_diff(with_refl, with_diff)

    alpha_clean = partial_eval(
        alpha_raw,
        {"LIGHT": Const(0.5) if uses_light else _ONE, "SPEC_LOBE": _ZERO, "ENV_CUBE": Const(0.3)},
        drop_light_sat=True,
    )

    is_glass = expr_uses_sym(alpha_clean, "NDOTV")
    all_roots: list[Expr] = [*rgb_raw, alpha_clean]
    if captured_normal is not None:
        all_roots.extend(captured_normal)

    uses_uv2 = any(expr_uses_sym(e, "UV2_") for e in all_roots)
    uses_color = any(expr_uses_sym(e, "COL_") for e in all_roots)

    spec_power_expr: Expr | None = None
    if captured_spec_powers:
        spec_power = max(captured_spec_powers)
    elif captured_spec_power_expr is not None:
        spec_power_expr = captured_spec_power_expr
        # Representative scalar: evaluate with every texture channel at mid-grey
        mid = _eval_with_tex(spec_power_expr, 0.5)
        spec_power = mid if mid is not None and mid > 0.0 else 20.0
    else:
        spec_power = 20.0

    return AnalyzedMaterial(
        base_color=base_color if not _vec_is_zero(base_color) else None,
        emission=unlit if not _vec_is_zero(unlit) else None,
        specular_tint=spec_tint if not _vec_is_zero(spec_tint) else None,
        specular_power=spec_power,
        specular_power_expr=spec_power_expr,
        reflection_weight=refl_weight if not _vec_is_zero(refl_weight) else None,
        normal=captured_normal,
        alpha=alpha_clean if not _is_one(alpha_clean) else None,
        uses_uv2=uses_uv2,
        uses_color=uses_color,
        uses_global_light=uses_light,
        is_glass=is_glass,
        is_unlit=(not uses_light) and (not _vec_is_zero(unlit)),
        has_symbolic_branch=has_symbolic_branch,
        sampled_tex_ids=sampled_tex_ids,
    )
