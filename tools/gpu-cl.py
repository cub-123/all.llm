#!/usr/bin/env python3
"""Pacchetto dei programmi GPU compilati con clang (OpenCL C, amdgcn-amd-amdhsa).

Uso: tools/gpu-cl.py programmi.o uscita.bin

Dal file oggetto ELF prende la sezione .text e, per ogni kernel, il simbolo nel
codice e il descrittore (simbolo NOME.kd, 64 byte in .rodata). Formato:
  "ALLMGPU1", numero di kernel (u32), lunghezza del codice (u32),
  per ogni kernel 128 byte: nome (56), posizione nel codice (u32), 0 (u32), descrittore (64),
  poi il codice. Il codice non deve avere rilocazioni (niente chiamate né dati globali).
"""
import struct
import sys


def main():
    data = open(sys.argv[1], 'rb').read()
    assert data[:4] == b'\x7fELF' and data[4] == 2, 'non è un ELF a 64 bit'
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3a)
    secs = []
    for i in range(shnum):
        name, typ, flags, addr, off, size, link, info, align, entsize = struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize)
        secs.append(dict(name=name, type=typ, off=off, size=size, link=link, info=info, entsize=entsize))
    shstr = secs[shstrndx]
    def sname(s):
        o = shstr['off'] + s['name']
        return data[o:data.index(b'\0', o)].decode()
    by_name = {sname(s): (i, s) for i, s in enumerate(secs)}
    text_idx, text = by_name['.text']
    rodata_idx, rodata = by_name['.rodata']
    for s in secs:
        if s['type'] == 4 and s['info'] == text_idx and s['size'] > 0:
            sys.exit('rilocazioni nel codice GPU: niente chiamate a funzioni esterne né dati globali')
    _, symtab = by_name['.symtab']
    strtab = secs[symtab['link']]
    syms = {}
    for k in range(symtab['size'] // 24):
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from('<IBBHQQ', data, symtab['off'] + k * 24)
        o = strtab['off'] + st_name
        syms[data[o:data.index(b'\0', o)].decode()] = (st_shndx, st_value, st_size)
    kernels = []
    for name, (shndx, value, size) in sorted(syms.items()):
        if name.endswith('.kd') and shndx == rodata_idx and size == 64:
            k = name[:-3]
            kshndx, kvalue, _ = syms[k]
            assert kshndx == text_idx and kvalue % 256 == 0, k
            desc = data[rodata['off'] + value: rodata['off'] + value + 64]
            private, = struct.unpack_from('<I', desc, 4)
            if private:
                sys.exit(f'{k}: usa memoria privata (scratch), non gestita')
            assert len(k.encode()) < 56, k
            kernels.append((k, kvalue, desc))
    code = data[text['off']:text['off'] + text['size']]
    out = b'ALLMGPU1' + struct.pack('<II', len(kernels), len(code))
    for k, off, desc in kernels:
        out += k.encode().ljust(56, b'\0') + struct.pack('<II', off, 0) + desc
    out += code
    open(sys.argv[2], 'wb').write(out)
    for k, off, desc in kernels:
        lds, _, kernarg = struct.unpack_from('<III', desc, 0)
        rsrc1, rsrc2, props = struct.unpack_from('<IIH', desc, 0x30)
        print(f'  {k}: codice {off:#x}, argomenti {kernarg} byte, LDS {lds} byte, rsrc1 {rsrc1:#x} rsrc2 {rsrc2:#x} proprietà {props:#x}')


main()
