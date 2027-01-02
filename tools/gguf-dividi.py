#!/usr/bin/env python3
"""Divide un file GGUF in N pezzi nel formato di gguf-split di llama.cpp.

Come i modelli grandi di Hugging Face (file oltre 50 GB): i tensori, nel loro ordine, divisi
in N file di dimensioni simili chiamati NOME-0000k-of-0000N.gguf; il primo pezzo ha tutti i
metadati, gli altri solo split.no, split.count e split.tensors.count (anche il primo li ha).
Serve alle prove dei modelli divisi in più file (per esempio divisi fra i PC del cluster).

Uso: tools/gguf-dividi.py modello.gguf N cartella_di_uscita
"""
import os
import struct
import sys

# Dimensioni dei tipi scalari dei metadati GGUF (8 = stringa, 9 = array).
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# Blocco (valori, byte) dei tipi di tensore ggml.
BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
         8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 15: (256, 292), 20: (32, 18), 23: (256, 136)}


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack('<I', self.f.read(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.f.read(8))[0]

    def string(self):
        return self.f.read(self.u64())

    def skip_value(self, t):
        if t == 8:
            self.f.seek(self.u64(), 1)
        elif t == 9:
            et, n = self.u32(), self.u64()
            if et == 8:
                for _ in range(n):
                    self.f.seek(self.u64(), 1)
            elif et == 9:
                raise SystemExit('array di array non gestiti')
            else:
                self.f.seek(SCALAR[et] * n, 1)
        else:
            self.f.seek(SCALAR[t], 1)


def kv_bytes(key, t, payload):
    k = key.encode()
    return struct.pack('<Q', len(k)) + k + struct.pack('<I', t) + payload


def split_kvs(no, count, tensors):
    return [kv_bytes('split.no', 2, struct.pack('<H', no)),
            kv_bytes('split.count', 2, struct.pack('<H', count)),
            kv_bytes('split.tensors.count', 5, struct.pack('<i', tensors))]


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    src, n, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if not 2 <= n <= 99:
        raise SystemExit('N va da 2 a 99')
    with open(src, 'rb') as f:
        r = Reader(f)
        if f.read(4) != b'GGUF':
            raise SystemExit('non è un file GGUF')
        version, n_t, n_kv = r.u32(), r.u64(), r.u64()
        kv_start = f.tell()
        kvs, align = [], 32
        for _ in range(n_kv):
            a = f.tell()
            key = r.string().decode()
            t = r.u32()
            vpos = f.tell()
            r.skip_value(t)
            b = f.tell()
            if key.startswith('split.'):
                continue
            if key == 'general.alignment':
                f.seek(vpos)
                align = r.u32() if t == 4 else r.u64()
                f.seek(b)
            f.seek(a)
            kvs.append(f.read(b - a))
        assert f.tell() >= kv_start
        tensors = []
        for _ in range(n_t):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ty, off = r.u32(), r.u64()
            if ty not in BLOCK:
                raise SystemExit(f'tipo {ty} del tensore {name.decode()} non noto')
            elems = 1
            for d in dims:
                elems *= d
            bs, bb = BLOCK[ty]
            tensors.append((name, dims, ty, off, elems // bs * bb))
        data_start = (f.tell() + align - 1) // align * align
        # Pezzi di dimensioni simili, ai confini fra i tensori.
        total = sum(t[4] for t in tensors)
        groups, cur, acc = [], [], 0
        for t in tensors:
            if cur and acc >= total * (len(groups) + 1) / n and len(groups) < n - 1:
                groups.append(cur)
                cur = []
            cur.append(t)
            acc += t[4]
        groups.append(cur)
        stem = os.path.basename(src)[:-5] if src.endswith('.gguf') else os.path.basename(src)
        count = len(groups)
        for i, g in enumerate(groups):
            kv = (kvs if i == 0 else []) + split_kvs(i, count, n_t)
            head = b'GGUF' + struct.pack('<IQQ', version, len(g), len(kv)) + b''.join(kv)
            infos, off = [], 0
            for name, dims, ty, _, size in g:
                infos.append(struct.pack('<Q', len(name)) + name + struct.pack('<I', len(dims)) +
                             b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', ty, off))
                off = (off + size + align - 1) // align * align
            head += b''.join(infos)
            head += b'\0' * ((-len(head)) % align)
            path = os.path.join(out_dir, f'{stem}-{i + 1:05d}-of-{count:05d}.gguf')
            with open(path, 'wb') as o:
                o.write(head)
                written = 0
                for name, dims, ty, toff, size in g:
                    f.seek(data_start + toff)
                    left = size
                    while left:
                        chunk = f.read(min(left, 64 << 20))
                        if not chunk:
                            raise SystemExit('file troncato')
                        o.write(chunk)
                        left -= len(chunk)
                    pad = (-size) % align
                    o.write(b'\0' * pad)
                    written += size + pad
            print(f'{path}: {len(g)} tensori, {os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
