#!/usr/bin/env python3
"""Confronta due fotografie dello spazio di configurazione PCI di all.llm.

    curl http://IP/api/pci/config > prima.txt   (e poi dopo.txt)
    tools/pci-confronta.py prima.txt dopo.txt

Per ogni dispositivo mostra le parole (32 bit) diverse e, dentro la capability PCI
Express, il nome del registro e i campi che cambiano (DevCtl, DevCtl2, LnkCtl, ...).
"""
import sys


def load(path):
    devs = {}
    cur = None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("# "):
            cur = line[2:].split()[0]
            devs[cur] = {"titolo": line[2:], "cfg": bytearray()}
        elif cur and ":" in line:
            for w in line.split(":", 1)[1].split():
                devs[cur]["cfg"] += int(w, 16).to_bytes(4, "little")
    return devs


def u16(b, o):
    return b[o] | b[o + 1] << 8


def pcie_cap(b):
    """Offset della capability PCI Express (ID 0x10), se c'è."""
    if len(b) < 0x40 or not (u16(b, 6) & 0x10):
        return None
    p = b[0x34] & 0xFC
    seen = set()
    while p and p not in seen and p + 2 <= len(b):
        seen.add(p)
        if b[p] == 0x10:
            return p
        p = b[p + 1] & 0xFC
    return None


# Registri della capability PCI Express (offset, larghezza, nome, campi (bit, lunghezza, nome)).
PCIE = [
    (0x08, 2, "DevCtl", [(0, 1, "CorrErr"), (1, 1, "NonFatal"), (2, 1, "Fatal"), (3, 1, "UnsupReq"), (4, 1, "RelaxedOrd"),
                         (5, 3, "MaxPayload"), (8, 1, "ExtTag"), (9, 1, "PhantomFn"), (10, 1, "AuxPwr"), (11, 1, "NoSnoop"),
                         (12, 3, "MaxReadReq"), (15, 1, "FLR/BrConfRetry")]),
    (0x0A, 2, "DevSta", [(0, 1, "CorrErrDet"), (1, 1, "NonFatalDet"), (2, 1, "FatalDet"), (3, 1, "UnsupReqDet"), (5, 1, "TransPend")]),
    (0x10, 2, "LnkCtl", [(0, 2, "ASPM"), (3, 1, "RCB"), (4, 1, "LinkDisable"), (5, 1, "Retrain"), (6, 1, "CommClk"),
                         (7, 1, "ExtSynch"), (8, 1, "ClkPM"), (9, 1, "HwAutoWidthDis"), (10, 1, "BWMgmtInt"), (11, 1, "AutoBWInt")]),
    (0x12, 2, "LnkSta", [(0, 4, "Velocita"), (4, 6, "Larghezza"), (11, 1, "Training"), (12, 1, "SlotClk"), (13, 1, "DLActive"),
                         (14, 1, "BWMgmt"), (15, 1, "AutoBW")]),
    (0x18, 2, "SltCtl", []),
    (0x1C, 2, "RootCtl", [(0, 1, "SECorr"), (1, 1, "SENonFatal"), (2, 1, "SEFatal"), (3, 1, "PMEInt"), (4, 1, "CRSVis")]),
    (0x28, 2, "DevCtl2", [(0, 4, "ComplTimeout"), (4, 1, "ComplTimeoutDis"), (5, 1, "ARI"), (6, 1, "AtomicOpReq"),
                          (7, 1, "AtomicOpEgressBlock"), (8, 1, "IDOReq"), (9, 1, "IDOCompl"), (10, 1, "LTR"), (11, 1, "EmergPwr"),
                          (12, 1, "10BitTagReq"), (13, 2, "OBFF"), (15, 1, "EETLPPrefixBlock")]),
    (0x30, 2, "LnkCtl2", [(0, 4, "VelocitaObiettivo"), (4, 1, "EnterCompl"), (5, 1, "HwAutoSpeedDis"), (6, 1, "SelDeemph"),
                          (7, 3, "TxMargin"), (10, 1, "EnterModCompl"), (11, 1, "ComplSOS"), (12, 4, "ComplDeemph")]),
    (0x32, 2, "LnkSta2", [(0, 1, "Deemph"), (1, 1, "EqComplete"), (2, 1, "EqPh1"), (3, 1, "EqPh2"), (4, 1, "EqPh3"), (5, 1, "LinkEqReq")]),
]


def decode_pcie(cap, a, b):
    out = []
    for off, w, name, fields in PCIE:
        o = cap + off
        if o + w > len(a):
            continue
        va, vb = u16(a, o), u16(b, o)
        if va == vb:
            continue
        diff = [f"{fn} {(va >> bit) & ((1 << n) - 1)}->{(vb >> bit) & ((1 << n) - 1)}"
                for bit, n, fn in fields if (va >> bit) & ((1 << n) - 1) != (vb >> bit) & ((1 << n) - 1)]
        out.append(f"    PCIe {name} (+{off:#x}) {va:#06x} -> {vb:#06x}" + (f": {', '.join(diff)}" if diff else ""))
    return out


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    for dev in sorted(set(a) | set(b)):
        if dev not in a or dev not in b:
            print(f"{dev}: presente solo in {'prima' if dev in a else 'dopo'}")
            continue
        ca, cb = a[dev]["cfg"], b[dev]["cfg"]
        n = min(len(ca), len(cb))
        words = [o for o in range(0, n, 4) if ca[o:o + 4] != cb[o:o + 4]]
        if not words:
            continue
        print(f"{a[dev]['titolo']}: {len(words)} parole diverse")
        cap = pcie_cap(ca)
        if cap is not None:
            for l in decode_pcie(cap, ca, cb):
                print(l)
        for o in words[:40]:
            va = int.from_bytes(ca[o:o + 4], "little")
            vb = int.from_bytes(cb[o:o + 4], "little")
            where = f" (capability PCIe +{o - cap:#x})" if cap is not None and cap <= o < cap + 0x3C else ""
            print(f"    {o:03x}: {va:08x} -> {vb:08x}{where}")
        if len(words) > 40:
            print(f"    ... altre {len(words) - 40}")


if __name__ == "__main__":
    main()
