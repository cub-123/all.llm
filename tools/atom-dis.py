#!/usr/bin/env python3
"""Disassemblatore delle tabelle di comando ATOM di un VBIOS AMD.

Uso: tools/atom-dis.py vbios.rom INDICE [cartella_header]

Con la cartella degli header di amdgpu (riferimenti/amdgpu) mostra i nomi dei
registri. Segue la decodifica di atom.c di Linux e di kernel/src/atom.rs.
"""
import glob
import re
import struct
import sys

ARGS = ["REG", "PS", "WS", "FB", "ID", "IMM", "PLL", "MC"]
ALIGN = ["", ".w0", ".w8", ".w16", ".b0", ".b8", ".b16", ".b24"]
DST_TO_SRC = [[0, 0, 0, 0], [1, 2, 3, 0], [1, 2, 3, 0], [1, 2, 3, 0], [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7]]
DEF_DST = [0, 0, 1, 2, 0, 1, 2, 3]
ARGS6 = [0, 1, 2, 3, 6, 7]
WS_NAMES = {0x40: "QUOT", 0x41: "REM", 0x42: "DATAPTR", 0x43: "SHIFT", 0x44: "ORMASK", 0x45: "ANDMASK",
            0x46: "FBWIN", 0x47: "ATTR", 0x48: "REGPTR"}

GROUPS = [(1, "MOVE"), (7, "AND"), (13, "OR"), (19, "SHIFT_LEFT"), (25, "SHIFT_RIGHT"), (31, "MUL"), (37, "DIV"),
          (43, "ADD"), (49, "SUB"), (60, "COMPARE"), (74, "TEST"), (84, "CLEAR"), (92, "MASK"), (103, "XOR"),
          (109, "SHL"), (115, "SHR")]
JUMPS = {67: "JUMP", 68: "JUMP_EQ", 69: "JUMP_BELOW", 70: "JUMP_ABOVE", 71: "JUMP_BE", 72: "JUMP_AE", 73: "JUMP_NE"}


def load_regs(folder):
    regs = {}
    for f in glob.glob(folder + "/*_d.h"):
        for line in open(f, errors="ignore"):
            m = re.match(r"#define (mm\w+)\s+(0x[0-9a-fA-F]+)", line)
            if m:
                regs.setdefault(int(m.group(2), 16), m.group(1))
    return regs


class Dis:
    def __init__(self, b, regs):
        self.b, self.regs = b, regs
        hdr = self.u16(0x48)
        self.cmd = self.u16(hdr + 0x1e)
        self.data = self.u16(hdr + 0x20)

    def u8(self, o):
        return self.b[o]

    def u16(self, o):
        return struct.unpack_from("<H", self.b, o)[0]

    def u32(self, o):
        return struct.unpack_from("<I", self.b, o)[0]

    def src(self, attr, p):
        arg, align = attr & 7, (attr >> 3) & 7
        if arg == 0:
            idx = self.u16(p)
            return f"REG[{self.regs.get(idx, hex(idx))}]{ALIGN[align]}", p + 2
        if arg == 4:
            return f"ID[{self.u16(p):#x}]{ALIGN[align]}", p + 2
        if arg == 5:
            n = 4 if align == 0 else (2 if align <= 3 else 1)
            v = self.u32(p) if n == 4 else (self.u16(p) if n == 2 else self.u8(p))
            return f"{v:#x}", p + n
        idx = self.u8(p)
        name = WS_NAMES.get(idx, str(idx)) if arg == 2 else str(idx)
        return f"{ARGS[arg]}[{name}]{ALIGN[align]}", p + 1

    def dst(self, arg, attr, p):
        a = arg | (DST_TO_SRC[(attr >> 3) & 7][(attr >> 6) & 3] << 3)
        return self.src(a, p)

    def table(self, index):
        base = self.u16(self.cmd + 4 + 2 * index)
        if not base:
            print(f"tabella {index} assente")
            return
        size, ws, ps = self.u16(base), self.u8(base + 4), self.u8(base + 5) & 0x7f
        print(f"tabella {index} a {base:#x}: {size} byte, WS {ws} dword, PS {ps} byte")
        p, end = base + 6, base + size
        while p < end:
            at = p - base
            op = self.u8(p)
            p += 1
            text = None
            for g, name in GROUPS:
                if g <= op < g + 6:
                    arg = ARGS6[op - g]
                    attr = self.u8(p)
                    p += 1
                    if name in ("CLEAR", "SHIFT_LEFT", "SHIFT_RIGHT"):
                        attr = (attr & 0x38) | (DEF_DST[(attr & 0x38) >> 3] << 6)
                    d, p = self.dst(arg, attr, p)
                    if name == "CLEAR":
                        text = f"{name} {d}"
                    elif name in ("SHIFT_LEFT", "SHIFT_RIGHT"):
                        text = f"{name} {d}, {self.u8(p)}"
                        p += 1
                    elif name == "MASK":
                        al = (attr >> 3) & 7
                        n = 4 if al == 0 else (2 if al <= 3 else 1)
                        m = self.u32(p) if n == 4 else (self.u16(p) if n == 2 else self.u8(p))
                        p += n
                        s, p = self.src(attr, p)
                        text = f"MASK {d}, {m:#x}, {s}"
                    else:
                        s, p = self.src(attr, p)
                        text = f"{name} {d}, {s}"
                    break
            if text is None:
                if op in JUMPS:
                    text = f"{JUMPS[op]} {self.u16(p):#x}"
                    p += 2
                elif op == 55:
                    text = f"SET_PORT ATI {self.u16(p):#x}"
                    p += 2
                elif op in (56, 57):
                    text = "SET_PORT PCI/SYSIO"
                    p += 1
                elif op == 58:
                    text = f"SET_REG_BLOCK {self.u16(p):#x}"
                    p += 2
                elif op == 59:
                    attr = self.u8(p)
                    s, p = self.src(attr, p + 1)
                    text = f"SET_FB_BASE {s}"
                elif op == 66:
                    attr = self.u8(p)
                    s, p = self.src(attr, p + 1)
                    cases = []
                    while self.u16(p) != 0x5a5a and self.u8(p) == 0x63:
                        v, p = self.src((attr & 0x38) | 5, p + 1)
                        cases.append(f"{v}->{self.u16(p):#x}")
                        p += 2
                    p += 2
                    text = f"SWITCH {s} [{', '.join(cases)}]"
                elif op in (80, 81):
                    text = f"DELAY {self.u8(p)} {'ms' if op == 80 else 'us'}"
                    p += 1
                elif op == 82:
                    text = f"CALL_TABLE {self.u8(p)}"
                    p += 1
                elif op == 90:
                    text = "NOP"
                elif op == 91:
                    text = "EOT"
                elif op == 98:
                    text = f"POST_CARD {self.u8(p):#x}"
                    p += 1
                elif op == 102:
                    text = f"SET_DATA_BLOCK {self.u8(p)}"
                    p += 1
                elif op == 121:
                    text = f"DEBUG {self.u8(p):#x}"
                    p += 1
                elif op == 122:
                    n = self.u16(p)
                    text = f"PROCESS_DS ({n} byte)"
                    p += n + 2
                elif 123 <= op <= 126:
                    arg = 1 if op in (123, 125) else 2
                    attr = self.u8(p)
                    d, p = self.dst(arg, attr, p + 1)
                    s, p = self.src(attr, p)
                    text = f"{'MUL32' if op < 125 else 'DIV32'} {d}, {s}"
                else:
                    text = f"?? opcode {op}"
            print(f"  {at:04x}: {text}")


if __name__ == "__main__":
    rom = open(sys.argv[1], "rb").read()
    regs = load_regs(sys.argv[3]) if len(sys.argv) > 3 else {}
    Dis(rom, regs).table(int(sys.argv[2]))
