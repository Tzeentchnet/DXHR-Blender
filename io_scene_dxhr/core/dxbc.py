"""Pure-Python Direct3D 10/11 DXBC bytecode container & SM4/SM5 instruction parser."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

# Operand types (D3D10_SB_OPERAND_TYPE)
OP_TEMP = 0
OP_INPUT = 1
OP_OUTPUT = 2
OP_INDEXABLE_TEMP = 3
OP_IMM32 = 4
OP_IMM64 = 5
OP_SAMPLER = 6
OP_RESOURCE = 7
OP_CB = 8
OP_ICB = 9
OP_LABEL = 10
OP_INPUT_PRIMITIVEID = 11
OP_OUTPUT_DEPTH = 12
OP_NULL = 13

# RDEF resource dimension (D3D_SRV_DIMENSION)
SRV_DIM_TEXTURE2D = 4
SRV_DIM_TEXTURE2DMS = 6
SRV_DIM_TEXTURE3D = 8
SRV_DIM_TEXTURECUBE = 9

OP_NAMES: dict[int, str] = {
    0: "add",
    1: "and",
    2: "break",
    3: "breakc",
    11: "deriv_rtx",
    12: "deriv_rty",
    13: "discard",
    14: "div",
    15: "dp2",
    16: "dp3",
    17: "dp4",
    18: "else",
    21: "endif",
    22: "endloop",
    23: "endswitch",
    24: "eq",
    25: "exp",
    26: "frc",
    27: "ftoi",
    28: "ftou",
    29: "ge",
    30: "iadd",
    31: "if",
    32: "ieq",
    33: "ige",
    34: "ilt",
    35: "imad",
    36: "imax",
    37: "imin",
    38: "imul",
    39: "ine",
    40: "ineg",
    41: "ishl",
    43: "itof",
    44: "ishr",
    45: "ld",
    47: "log",
    48: "loop",
    49: "lt",
    50: "mad",
    51: "min",
    52: "max",
    53: "customdata",
    54: "mov",
    55: "movc",
    56: "mul",
    57: "ne",
    60: "or",
    62: "ret",
    63: "retc",
    64: "round_ne",
    65: "round_ni",
    66: "round_pi",
    67: "round_z",
    68: "rsq",
    69: "sample",
    70: "sample_c",
    71: "sample_c_lz",
    72: "sample_l",
    73: "sample_d",
    74: "sample_b",
    75: "sqrt",
    77: "sincos",
    78: "udiv",
    79: "uge",
    80: "ult",
    81: "umax",
    82: "umin",
    83: "umul",
    84: "ushr",
    88: "dcl_resource",
    89: "dcl_cb",
    90: "dcl_sampler",
    95: "dcl_input_ps",
    98: "dcl_input_ps_siv",
    100: "dcl_output",
    101: "dcl_output_siv",
    103: "dcl_temps",
    104: "dcl_indexableTemp",
    106: "dcl_globalFlags",
}


def _read_cstr(buf: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    z = buf.find(b"\x00", offset)
    if z == -1:
        z = len(buf)
    return buf[offset:z].decode("ascii", "replace")


@dataclass(frozen=True)
class DXBCOperand:
    otype: int
    indices: tuple[int, ...]
    mask: int
    swizzle: tuple[int, int, int, int]
    neg: bool = False
    abs: bool = False
    imm_f: tuple[float, float, float, float] | None = None
    imm_u: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class DXBCInsn:
    opcode: int
    opname: str
    saturate: bool
    test_nz: bool
    operands: tuple[DXBCOperand, ...]


@dataclass
class DXBCProgram:
    shader_type: int = 0  # 0=PS, 1=VS in SM4/SM5 version token
    rdef_textures: dict[int, tuple[str, int]] = field(default_factory=dict)
    isgn: dict[int, tuple[str, int, int, int]] = field(default_factory=dict)
    osgn: dict[int, tuple[str, int, int, int]] = field(default_factory=dict)
    icb: list[tuple[float, float, float, float]] = field(default_factory=list)
    insns: list[DXBCInsn] = field(default_factory=list)


def extract_dxbc_from_shaderlib(
    payload: bytes, shader_index: int = 0
) -> tuple[int, bytes] | None:
    """Extract `(lib_type, dxbc_bytes)` from a DXHR ShaderLib (`typeid == 9`) payload."""
    if len(payload) < 16:
        return None
    lib_type = struct.unpack_from("<I", payload, 0)[0]
    tb = 4
    num_shaders = struct.unpack_from("<I", payload, tb)[0] >> 2
    if num_shaders <= 0 or tb + 8 + 4 * num_shaders > len(payload):
        return None

    off = 0xFFFFFFFF
    if 0 <= shader_index < num_shaders:
        off = struct.unpack_from("<I", payload, tb + 8 + 4 * shader_index)[0]
    if off == 0xFFFFFFFF:
        for k in range(num_shaders):
            cand = struct.unpack_from("<I", payload, tb + 8 + 4 * k)[0]
            if cand != 0xFFFFFFFF:
                off = cand
                break
    if off == 0xFFFFFFFF:
        return None

    eo = tb + off
    if eo + 16 > len(payload):
        return None
    magic, wrap_size = struct.unpack_from("<II", payload, eo)
    if magic != 0xBAADF00D or wrap_size < 16 or eo + wrap_size > len(payload):
        return None
    dxbc = payload[eo + 16 : eo + wrap_size]
    if len(dxbc) < 32 or dxbc[:4] != b"DXBC":
        return None
    return lib_type, dxbc


def parse_dxbc(dxbc: bytes) -> DXBCProgram | None:
    """Parse a DXBC container into signatures, resource definitions, and instructions."""
    if len(dxbc) < 32 or dxbc[:4] != b"DXBC":
        return None

    chunk_count = struct.unpack_from("<I", dxbc, 28)[0]
    if 32 + 4 * chunk_count > len(dxbc):
        return None
    offsets = struct.unpack_from(f"<{chunk_count}I", dxbc, 32)

    prog = DXBCProgram()
    for co in offsets:
        if co + 8 > len(dxbc):
            continue
        tag = dxbc[co : co + 4]
        clen = struct.unpack_from("<I", dxbc, co + 4)[0]
        if co + 8 + clen > len(dxbc):
            continue
        body = dxbc[co + 8 : co + 8 + clen]

        if tag == b"RDEF" and len(body) >= 28:
            _cb_cnt, _cb_off, rb_cnt, rb_off = struct.unpack_from("<4I", body, 0)
            for i in range(rb_cnt):
                if rb_off + i * 32 + 32 > len(body):
                    break
                no, rtype, _ret, dim, _ns, bp, _bc, _fl = struct.unpack_from(
                    "<8I", body, rb_off + i * 32
                )
                if rtype == 2:  # D3D_SIT_TEXTURE
                    prog.rdef_textures[bp] = (_read_cstr(body, no), dim)

        elif tag in (b"ISGN", b"OSGN") and len(body) >= 8:
            elem_cnt = struct.unpack_from("<I", body, 0)[0]
            dst = prog.isgn if tag == b"ISGN" else prog.osgn
            for i in range(elem_cnt):
                if 8 + i * 24 + 24 > len(body):
                    break
                no, si, sv, _ct, reg, mask, _rw = struct.unpack_from(
                    "<5IBB", body, 8 + i * 24
                )
                dst[reg] = (_read_cstr(body, no), si, mask, sv)

        elif tag in (b"SHEX", b"SHDR") and len(body) >= 8:
            words = struct.unpack_from(f"<{clen // 4}I", body, 0)
            prog.shader_type = (words[0] >> 16) & 0xFFFF
            pos = 2
            nwords = len(words)
            while pos < nwords:
                tok = words[pos]
                op = tok & 0x7FF
                if op == 53:  # customdata
                    if pos + 1 >= nwords:
                        break
                    ilen = words[pos + 1]
                    if ilen < 2 or pos + ilen > nwords:
                        break
                    subtype = (tok >> 11) & 0x1FFFFF
                    if subtype == 3:  # IMMEDIATE_CONSTANT_BUFFER
                        for k in range(pos + 2, pos + ilen - 3, 4):
                            prog.icb.append(
                                struct.unpack_from(
                                    "<4f", struct.pack("<4I", *words[k : k + 4])
                                )
                            )
                    pos += ilen
                    continue

                ilen = (tok >> 24) & 0x7F
                if ilen == 0 or pos + ilen > nwords:
                    break
                end = pos + ilen
                sat = bool((tok >> 13) & 1)
                test_nz = bool((tok >> 18) & 1)

                cur = pos + 1
                ext = bool(tok & 0x80000000)
                while ext and cur < end:
                    et = words[cur]
                    ext = bool(et & 0x80000000)
                    cur += 1

                if op >= 88:  # dcl_*
                    pos = end
                    continue

                ops: list[DXBCOperand] = []
                while cur < end:
                    ot = words[cur]
                    cur += 1
                    num_c = ot & 3
                    sel_m = (ot >> 2) & 3
                    otype = (ot >> 12) & 0xFF
                    idx_dim = (ot >> 20) & 3
                    neg = False
                    absv = False
                    if ot & 0x80000000:
                        if cur >= end:
                            break
                        ext_o = words[cur]
                        cur += 1
                        if (ext_o & 0x3F) == 1:
                            mod = (ext_o >> 6) & 0xFF
                            neg = bool(mod & 1)
                            absv = bool(mod & 2)

                    if num_c == 2:
                        if sel_m == 0:
                            mask = (ot >> 4) & 0xF
                            swiz = (0, 1, 2, 3)
                        elif sel_m == 1:
                            mask = 0xF
                            swiz = (
                                (ot >> 4) & 3,
                                (ot >> 6) & 3,
                                (ot >> 8) & 3,
                                (ot >> 10) & 3,
                            )
                        else:
                            c0 = (ot >> 4) & 3
                            mask = 0xF
                            swiz = (c0, c0, c0, c0)
                    else:
                        mask = 0x1 if num_c == 1 else 0
                        swiz = (0, 0, 0, 0)

                    imm_f: tuple[float, float, float, float] | None = None
                    imm_u: tuple[int, int, int, int] | None = None
                    idxs: list[int] = []
                    if otype == OP_IMM32:
                        nc = 4 if num_c == 2 else 1
                        if cur + nc > end:
                            break
                        u_vals = tuple(words[cur + k] for k in range(nc))
                        f_vals = struct.unpack_from(
                            f"<{nc}f", struct.pack(f"<{nc}I", *u_vals)
                        )
                        cur += nc
                        if nc == 1:
                            imm_f = (f_vals[0], f_vals[0], f_vals[0], f_vals[0])
                            imm_u = (u_vals[0], u_vals[0], u_vals[0], u_vals[0])
                        else:
                            imm_f = (f_vals[0], f_vals[1], f_vals[2], f_vals[3])
                            imm_u = (u_vals[0], u_vals[1], u_vals[2], u_vals[3])
                    else:
                        aborted = False
                        for d in range(idx_dim):
                            rep = (ot >> (22 + 3 * d)) & 7
                            if rep == 0 and cur < end:
                                idxs.append(words[cur])
                                cur += 1
                            elif rep == 1 and cur + 1 < end:
                                idxs.append(words[cur])
                                cur += 2
                            elif rep in (2, 3):
                                if rep == 3 and cur < end:
                                    idxs.append(words[cur])
                                    cur += 1
                                cur = end
                                aborted = True
                                break
                        if aborted:
                            ops.append(
                                DXBCOperand(
                                    otype=otype,
                                    indices=tuple(idxs),
                                    mask=mask,
                                    swizzle=swiz,
                                    neg=neg,
                                    abs=absv,
                                    imm_f=imm_f,
                                    imm_u=imm_u,
                                )
                            )
                            break

                    ops.append(
                        DXBCOperand(
                            otype=otype,
                            indices=tuple(idxs),
                            mask=mask,
                            swizzle=swiz,
                            neg=neg,
                            abs=absv,
                            imm_f=imm_f,
                            imm_u=imm_u,
                        )
                    )

                prog.insns.append(
                    DXBCInsn(
                        opcode=op,
                        opname=OP_NAMES.get(op, f"op_{op}"),
                        saturate=sat,
                        test_nz=test_nz,
                        operands=tuple(ops),
                    )
                )
                pos = end

    return prog
