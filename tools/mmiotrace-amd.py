#!/usr/bin/env python3
"""Decodifica una traccia mmiotrace di amdgpu (GPU Polaris) in una sequenza leggibile.

    tools/mmiotrace-amd.py traccia.txt BASE_REGISTRI [riferimenti/amdgpu] > sequenza.txt

BASE_REGISTRI è l'indirizzo fisico del BAR dei registri della scheda (BAR5, per esempio
0xf7e00000). Gli accessi indiretti (MM_INDEX/MM_DATA, SMC_IND_INDEX_11/DATA_11,
PCIE_INDEX/DATA) diventano accessi allo spazio vero (mm, smc, pcie); i nomi vengono dagli
header *_d.h di Linux. Uscita: una riga per accesso: tempo, R/W, spazio, indirizzo, nome,
valore.
"""
import glob
import os
import re
import sys


def names(dirpath):
    mm, ix = {}, {}
    for f in glob.glob(os.path.join(dirpath, "*_d.h")):
        for line in open(f, errors="replace"):
            m = re.match(r"#define (mm|ix)(\w+)\s+(0x[0-9a-fA-F]+)", line)
            if m:
                (mm if m.group(1) == "mm" else ix).setdefault(int(m.group(3), 16), m.group(2))
    return mm, ix


def main():
    path, base = sys.argv[1], int(sys.argv[2], 16)
    hdr = sys.argv[3] if len(sys.argv) > 3 else "riferimenti/amdgpu"
    mm, ix = names(hdr)
    maps = {}
    smc_index = pcie_index = mm_index = 0
    for line in open(path, errors="replace"):
        p = line.split()
        if not p:
            continue
        if p[0] == "MAP":
            maps[p[2]] = (int(p[3], 16), int(p[5], 16))
            continue
        if p[0] not in ("R", "W"):
            continue
        addr, val, t = int(p[4], 16), int(p[5], 16), p[2]
        if not (base <= addr < base + 0x40000):
            continue
        reg = (addr - base) // 4
        if reg in (0x0, 0x6):  # MM_INDEX, MM_INDEX_HI: indirizzi oltre il BAR
            if p[0] == "W" and reg == 0:
                mm_index = val
            continue
        if reg == 0x1:  # MM_DATA
            r = mm_index // 4
            print(f"{t} {p[0]} mm {r:#07x} {mm.get(r, '?')} {val:#010x}")
            continue
        if reg == 0x1AC:  # SMC_IND_INDEX_11
            if p[0] == "W":
                smc_index = val
            continue
        if reg == 0x1AD:  # SMC_IND_DATA_11
            print(f"{t} {p[0]} smc {smc_index:#010x} {ix.get(smc_index, '?')} {val:#010x}")
            continue
        if reg == 0xE:  # PCIE_INDEX
            if p[0] == "W":
                pcie_index = val
            continue
        if reg == 0xF:  # PCIE_DATA
            print(f"{t} {p[0]} pcie {pcie_index:#010x} {ix.get(pcie_index, '?')} {val:#010x}")
            continue
        print(f"{t} {p[0]} mm {reg:#07x} {mm.get(reg, '?')} {val:#010x}")


if __name__ == "__main__":
    main()
