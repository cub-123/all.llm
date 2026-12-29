#!/usr/bin/env python3
"""Simboli del kernel per i rapporti della sorveglianza (blocchi del sistema).

Il rapporto di un blocco (registro dell'avvio successivo, o `ultimo_blocco` in
GET /api/sistema) contiene il GUID del file dei simboli (PDB) e gli indirizzi relativi
all'immagine (+0x...). Ogni `make` conserva kernel e simboli in build/simboli/<GUID>/.

Uso:
  tools/simboli.py archivia [build/allm.efi] [kernel/target/.../allm.pdb]
  tools/simboli.py risolvi GUID +0x1234 [+0x5678 ...]
  tools/simboli.py rapporto FILE     (testo del rapporto, anche il registro intero; - = stdin)
"""
import os
import re
import shutil
import struct
import subprocess
import sys
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVIO = os.path.join(ROOT, "build", "simboli")
PDB = os.path.join(ROOT, "kernel", "target", "x86_64-allm-uefi", "release", "allm.pdb")
TENERE = 40  # versioni conservate


def text_range(path):
    """RVA iniziale e finale della sezione .text."""
    d = open(path, "rb").read()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    nsec = struct.unpack_from("<H", d, pe + 6)[0]
    optsize = struct.unpack_from("<H", d, pe + 20)[0]
    for i in range(nsec):
        s = pe + 24 + optsize + 40 * i
        if d[s:s + 8].rstrip(b"\0") == b".text":
            vsize, va = struct.unpack_from("<II", d, s + 8)
            return va, va + vsize
    return 0, 1 << 62


def pe_info(path):
    """ImageBase e GUID ed età del record CodeView (RSDS) di un file PE."""
    d = open(path, "rb").read()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    nsec = struct.unpack_from("<H", d, pe + 6)[0]
    optsize = struct.unpack_from("<H", d, pe + 20)[0]
    opt = pe + 24
    base = struct.unpack_from("<Q", d, opt + 24)[0]
    dbg_rva, dbg_size = struct.unpack_from("<II", d, opt + 112 + 6 * 8)
    secs = []
    for i in range(nsec):
        s = opt + optsize + 40 * i
        vsize, va, rawsize, raw = struct.unpack_from("<IIII", d, s + 8)
        secs.append((va, max(vsize, rawsize), raw))

    def off(rva):
        for va, size, raw in secs:
            if va <= rva < va + size:
                return raw + rva - va
        raise ValueError("RVA fuori dalle sezioni")

    e = off(dbg_rva)
    for k in range(dbg_size // 28):
        typ, size, rva, ptr = struct.unpack_from("<IIII", d, e + 28 * k + 12)
        if typ == 2 and d[ptr:ptr + 4] == b"RSDS":
            g = uuid.UUID(bytes_le=d[ptr + 4:ptr + 20])
            age = struct.unpack_from("<I", d, ptr + 20)[0]
            return base, str(g).upper(), age
    raise ValueError("nessun record CodeView")


def archivia(efi, pdb):
    _, guid, _ = pe_info(efi)
    dest = os.path.join(ARCHIVIO, guid)
    os.makedirs(dest, exist_ok=True)
    shutil.copyfile(efi, os.path.join(dest, "allm.efi"))
    shutil.copyfile(pdb, os.path.join(dest, "allm.pdb"))
    # Le versioni più vecchie se ne vanno.
    dirs = sorted((os.path.getmtime(os.path.join(ARCHIVIO, x)), x) for x in os.listdir(ARCHIVIO))
    for _, x in dirs[:-TENERE]:
        shutil.rmtree(os.path.join(ARCHIVIO, x), ignore_errors=True)
    return guid


def risolvi(guid, offsets):
    dest = os.path.join(ARCHIVIO, guid.upper())
    efi = os.path.join(dest, "allm.efi")
    if not os.path.exists(efi):
        sys.exit(f"simboli {guid} non trovati in {ARCHIVIO} (kernel compilato su un altro PC o troppo vecchio)")
    base, _, _ = pe_info(efi)
    # Dalla pila arrivano anche costanti e dati: si tengono solo gli indirizzi del codice
    # (il primo, il RIP, sempre).
    lo, hi = text_range(efi)
    offsets = [o for k, o in enumerate(offsets) if k == 0 or lo <= int(o.lstrip("+"), 16) < hi]
    offsets = list(dict.fromkeys(offsets))
    addrs = [hex(base + int(o.lstrip("+"), 16)) for o in offsets]
    tool = shutil.which("llvm-symbolizer-20") or shutil.which("llvm-symbolizer")
    # Il kernel cita il file dei simboli come "allm.pdb": si cerca nella cartella corrente.
    out = subprocess.run([tool, "--obj=allm.efi", "--inlines", "--pretty-print", "--demangle"] + addrs,
                         cwd=dest, capture_output=True, text=True).stdout
    blocks = [b for b in out.strip().split("\n\n")]
    for o, b in zip(offsets, blocks):
        print(f"{o}:")
        for line in b.splitlines():
            print("   ", line.replace(ROOT + "/", ""))


def rapporto(text):
    m = re.search(r"simboli: ([0-9A-F-]{36})", text)
    if not m:
        sys.exit("nel testo non c'è il GUID dei simboli")
    rip = re.findall(r"RIP 0x[0-9a-f]+ \((\+0x[0-9a-f]+)\)", text)
    pila = re.search(r"pila \(\+indirizzi nell'immagine\):([^\n]*)", text)
    offs = rip + (["+" + x for x in pila.group(1).split()] if pila else [])
    if not offs:
        sys.exit("nel testo non ci sono indirizzi")
    risolvi(m.group(1), offs)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "archivia":
        efi = a[1] if len(a) > 1 else os.path.join(ROOT, "build", "allm.efi")
        pdb = a[2] if len(a) > 2 else PDB
        print(archivia(efi, pdb))
    elif a[0] == "risolvi" and len(a) > 2:
        risolvi(a[1], a[2:])
    elif a[0] == "rapporto" and len(a) > 1:
        rapporto(sys.stdin.read() if a[1] == "-" else open(a[1], encoding="utf-8", errors="replace").read())
    else:
        sys.exit(__doc__)
