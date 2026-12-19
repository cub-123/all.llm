#!/usr/bin/env python3
"""Disassembla il firmware dello SMC delle GPU AMD Polaris (LatticeMico32, parole little-endian).

Uso: tools/lm32-dis.py polaris10_k_smc.bin DA A
     (indirizzi dello SMC, per esempio 0x20540 0x20610; il file è quello di
     /lib/firmware/amdgpu, decompresso, con l'intestazione di amdgpu)
"""
import struct
import sys

IMM = {0x00: "srui", 0x01: "nori", 0x02: "muli", 0x03: "sh", 0x04: "lb", 0x05: "sri", 0x06: "xori", 0x07: "lh",
       0x08: "andi", 0x09: "xnori", 0x0a: "lw", 0x0b: "lhu", 0x0c: "sb", 0x0d: "addi", 0x0e: "ori", 0x0f: "sli",
       0x10: "lbu", 0x11: "be", 0x12: "bg", 0x13: "bge", 0x14: "bgeu", 0x15: "bgu", 0x16: "sw", 0x17: "bne",
       0x18: "andhi", 0x19: "cmpei", 0x1a: "cmpgi", 0x1b: "cmpgei", 0x1c: "cmpgeui", 0x1d: "cmpgui", 0x1e: "orhi",
       0x1f: "cmpnei"}
REG = {0x20: "sru", 0x21: "nor", 0x22: "mul", 0x23: "divu", 0x25: "sr", 0x26: "xor", 0x27: "div", 0x28: "and",
       0x29: "xnor", 0x2d: "add", 0x2e: "or", 0x2f: "sl", 0x31: "modu", 0x32: "sub", 0x35: "mod", 0x39: "cmpe",
       0x3a: "cmpg", 0x3b: "cmpge", 0x3c: "cmpgeu", 0x3d: "cmpgu", 0x3f: "cmpne"}
NAMES = {26: "gp", 27: "fp", 28: "sp", 29: "ra", 30: "ea", 31: "ba"}


def r(n):
    return NAMES.get(n, f"r{n}")


def sext(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def dis(w, pc):
    op = w >> 26
    ry, rx, rz = (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
    imm = w & 0xffff
    if w == 0x34000000:
        return "nop"
    if w == 0xc3a00000:
        return "ret"
    if op in (0x38, 0x3e):
        t = (pc + 4 * sext(w & 0x3ffffff, 26)) & 0xffffffff
        return f"{'bi' if op == 0x38 else 'calli'} {t:#x}"
    if op in (0x30, 0x36):
        return f"{'b' if op == 0x30 else 'call'} {r(ry)}"
    if op in (0x11, 0x12, 0x13, 0x14, 0x15, 0x17):
        return f"{IMM[op]} {r(ry)}, {r(rx)}, {(pc + 4 * sext(imm, 16)) & 0xffffffff:#x}"
    if op in (0x04, 0x07, 0x0a, 0x0b, 0x10):
        return f"{IMM[op]} {r(rx)}, ({r(ry)}{sext(imm, 16):+#x})"
    if op in (0x03, 0x0c, 0x16):
        return f"{IMM[op]} ({r(ry)}{sext(imm, 16):+#x}), {r(rx)}"
    if op in (0x18, 0x1e):
        return f"{IMM[op]} {r(rx)}, {r(ry)}, {imm:#x}"
    if op in (0x0d, 0x19, 0x1a, 0x1b, 0x1f, 0x02):
        return f"{IMM[op]} {r(rx)}, {r(ry)}, {sext(imm, 16)}"
    if op in IMM:
        return f"{IMM[op]} {r(rx)}, {r(ry)}, {imm:#x}"
    if op == 0x24:
        return f"rcsr {r(rz)}, csr{ry}"
    if op == 0x34:
        return f"wcsr csr{ry}, {r(rx)}"
    if op == 0x2c:
        return f"sextb {r(rz)}, {r(ry)}"
    if op == 0x37:
        return f"sexth {r(rz)}, {r(ry)}"
    if op == 0x2b:
        return "break" if w & 0xffff == 2 else "scall"
    if op in REG:
        return f"{REG[op]} {r(rz)}, {r(ry)}, {r(rx)}"
    return f".word {w:#010x}"


def main():
    b = open(sys.argv[1], "rb").read()
    hdr = struct.unpack_from("<8I", b, 0)
    start = struct.unpack_from("<I", b, 32)[0]
    code = b[hdr[6]:hdr[6] + hdr[5]]
    lo, hi = int(sys.argv[2], 0), int(sys.argv[3], 0)
    for pc in range(lo & ~3, hi, 4):
        o = pc - start
        if 0 <= o < len(code) - 3:
            w = struct.unpack_from("<I", code, o)[0]
            print(f"{pc:#07x}: {w:08x}  {dis(w, pc)}")


if __name__ == "__main__":
    main()
