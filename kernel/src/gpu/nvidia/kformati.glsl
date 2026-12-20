// Formati Q2_K, Q3_K, IQ4_XS e Q5_K (blocchi da 256 valori, riferimento: ggml-quants.c) per i
// prodotti con x in Q8_K: incluso da inferenza.comp e qwen4.comp. I blocchi nella VRAM sono
// allungati a un multiplo di 16 byte (Q2_K 96, Q3_K 112, IQ4_XS 144: vedi nvidia_llm.rs),
// letti a uvec4. Ogni funzione dà il contributo di 64 valori (unità `pp` 0..3 del blocco che
// comincia all'uvec4 `b`) senza la scala di x del blocco; x: valori dall'uvec4 `x16`
// (16 valori per uvec4), somme per 16 valori da `xs16`.

uint kbyte(uvec4 v, uint i) {
    uint w = i < 4u ? v.x : i < 8u ? v.y : i < 12u ? v.z : v.w;
    return (w >> ((i & 3u) * 8u)) & 0xffu;
}

// Q2_K: scale (4 bit) e minimi (4 bit) per 16 valori nei byte 0..15, valori a 2 bit nei
// byte 16..79 (per metà da 128: 32 byte, 4 piani da 2 bit), d e dmin nei byte 80..83.
float q2k_unit(U4R w, uint b, uint pp, U4R xq, I32R xs, uint x16, uint xs16) {
    uint n = pp >> 1;
    uint j0 = 2u * (pp & 1u);
    uvec4 sc = w.v[b];
    vec2 dm = unpackHalf2x16(w.v[b + 5u].x);
    float part = 0.0;
    [[unroll]] for (uint jj = 0u; jj < 2u; jj++) {
        uint j = j0 + jj;
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            uvec4 q = w.v[b + 1u + 2u * n + h];
            uint k = n * 128u + j * 32u + h * 16u;
            uvec4 xv = xq.v[x16 + k / 16u];
            uint sh = 2u * j;
            int s = dotPacked4x8EXT(int((q.x >> sh) & 0x03030303u), int(xv.x)) +
                    dotPacked4x8EXT(int((q.y >> sh) & 0x03030303u), int(xv.y)) +
                    dotPacked4x8EXT(int((q.z >> sh) & 0x03030303u), int(xv.z)) +
                    dotPacked4x8EXT(int((q.w >> sh) & 0x03030303u), int(xv.w));
            uint s8 = kbyte(sc, n * 8u + j * 2u + h);
            part += dm.x * float(s8 & 0xfu) * float(s) - dm.y * float(s8 >> 4) * float(xs.v[xs16 + k / 16u]);
        }
    }
    return part;
}

// Scala a 6 bit numero `i` (0..15) di Q3_K, già meno 32: 4 bit bassi nei byte 0..7, 2 alti
// nei byte 8..11.
int q3k_scale(uvec4 s, uint i) {
    uint lo = i < 8u ? kbyte(s, i) & 0xfu : kbyte(s, i - 8u) >> 4;
    uint hi = (kbyte(s, 8u + (i & 3u)) >> (2u * (i >> 2))) & 3u;
    return int(lo | (hi << 4)) - 32;
}

// Q3_K: bit alti nei byte 0..31, 2 bit bassi nei byte 32..95, scale nei byte 96..107, d
// nei byte 108..109. Valore = bassi + 4 · alto - 4.
float q3k_unit(U4R w, uint b, uint pp, U4R xq, uint x16) {
    uint n = pp >> 1;
    uint j0 = 2u * (pp & 1u);
    uvec4 sc = w.v[b + 6u];
    float d = unpackHalf2x16(sc.w).x;
    float part = 0.0;
    const int ones = 0x01010101;
    [[unroll]] for (uint jj = 0u; jj < 2u; jj++) {
        uint j = j0 + jj;
        uint m = n * 4u + j;
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            uvec4 q = w.v[b + 2u + 2u * n + h];
            uvec4 hm = w.v[b + h];
            uint k = n * 128u + j * 32u + h * 16u;
            uvec4 xv = xq.v[x16 + k / 16u];
            uint sh = 2u * j;
            int s = 0;
            s += dotPacked4x8EXT(int((q.x >> sh) & 0x03030303u), int(xv.x)) + 4 * dotPacked4x8EXT(int((hm.x >> m) & 0x01010101u), int(xv.x)) - 4 * dotPacked4x8EXT(ones, int(xv.x));
            s += dotPacked4x8EXT(int((q.y >> sh) & 0x03030303u), int(xv.y)) + 4 * dotPacked4x8EXT(int((hm.y >> m) & 0x01010101u), int(xv.y)) - 4 * dotPacked4x8EXT(ones, int(xv.y));
            s += dotPacked4x8EXT(int((q.z >> sh) & 0x03030303u), int(xv.z)) + 4 * dotPacked4x8EXT(int((hm.z >> m) & 0x01010101u), int(xv.z)) - 4 * dotPacked4x8EXT(ones, int(xv.z));
            s += dotPacked4x8EXT(int((q.w >> sh) & 0x03030303u), int(xv.w)) + 4 * dotPacked4x8EXT(int((hm.w >> m) & 0x01010101u), int(xv.w)) - 4 * dotPacked4x8EXT(ones, int(xv.w));
            part += d * float(q3k_scale(sc, n * 8u + j * 2u + h)) * float(s);
        }
    }
    return part;
}

// I 16 valori di IQ4_NL / IQ4_XS (kvalues_iq4nl), 4 per parola, come int8.
const uvec4 KV_IQ4 = uvec4(0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);

// Quattro indici a 4 bit (i nibble `sh` dei 4 byte di `q`) -> quattro valori int8.
int iq4_pack(uint q, uint sh) {
    uint a = kbyte(KV_IQ4, (q >> sh) & 0xfu);
    uint b = kbyte(KV_IQ4, (q >> (sh + 8u)) & 0xfu);
    uint c = kbyte(KV_IQ4, (q >> (sh + 16u)) & 0xfu);
    uint d = kbyte(KV_IQ4, (q >> (sh + 24u)) & 0xfu);
    return int(a | (b << 8) | (c << 16) | (d << 24));
}

// IQ4_XS: d nei byte 0..1, 2 bit alti delle scale nei byte 2..3, 4 bassi nei byte 4..7,
// indici nei byte 8..135 (16 byte per gruppo da 32: bassi = valori 0..15, alti = 16..31).
float iq4xs_unit(U4R w, uint b, uint pp, U4R xq, uint x16) {
    uvec4 h0 = w.v[b];
    float d = unpackHalf2x16(h0.x).x;
    uint sh_ = h0.x >> 16;
    float part = 0.0;
    [[unroll]] for (uint t = 0u; t < 2u; t++) {
        uint ib = 2u * pp + t;
        uint ls = ((kbyte(h0, 4u + ib / 2u) >> (4u * (ib & 1u))) & 0xfu) | (((sh_ >> (2u * ib)) & 3u) << 4);
        // Byte 8 + 16 ib .. 23 + 16 ib: ultime due parole dell'uvec4 b + ib, prime due del successivo.
        uvec4 qa = w.v[b + ib];
        uvec4 qb = w.v[b + ib + 1u];
        uvec4 xl = xq.v[x16 + 2u * ib];
        uvec4 xh = xq.v[x16 + 2u * ib + 1u];
        int s = dotPacked4x8EXT(iq4_pack(qa.z, 0u), int(xl.x)) + dotPacked4x8EXT(iq4_pack(qa.w, 0u), int(xl.y)) +
                dotPacked4x8EXT(iq4_pack(qb.x, 0u), int(xl.z)) + dotPacked4x8EXT(iq4_pack(qb.y, 0u), int(xl.w)) +
                dotPacked4x8EXT(iq4_pack(qa.z, 4u), int(xh.x)) + dotPacked4x8EXT(iq4_pack(qa.w, 4u), int(xh.y)) +
                dotPacked4x8EXT(iq4_pack(qb.x, 4u), int(xh.z)) + dotPacked4x8EXT(iq4_pack(qb.y, 4u), int(xh.w));
        part += d * float(int(ls) - 32) * float(s);
    }
    return part;
}

// Q5_K (176 byte, già multiplo di 16): d e dmin, scale e minimi a 6 bit come Q4_K (byte
// 4..15), bit alti nei byte 16..47, 4 bit bassi nei byte 48..175 (32 byte per coppia di
// gruppi da 32: bassi = primo gruppo, alti = secondo). Valore = d·sc·q − dmin·m.
float q5k_unit(U4R w, uint b, uint pp, U4R xq, I32R xs, uint x16, uint xs16) {
    uvec4 h = w.v[b];
    vec2 dm = unpackHalf2x16(h.x);
    float sc0, m0, sc1, m1;
    scale_min_k4(h, 2u * pp, sc0, m0);
    scale_min_k4(h, 2u * pp + 1u, sc1, m1);
    int slo = 0, shi = 0;
    [[unroll]] for (uint hh = 0u; hh < 2u; hh++) {
        uvec4 q = w.v[b + 3u + 2u * pp + hh];
        uvec4 qh = w.v[b + 1u + hh];
        uvec4 xl = xq.v[x16 + 4u * pp + hh];
        uvec4 xh = xq.v[x16 + 4u * pp + 2u + hh];
        uint s0 = 2u * pp, s1 = 2u * pp + 1u;
        slo += dotPacked4x8EXT(int((q.x & 0x0f0f0f0fu) | (((qh.x >> s0) & 0x01010101u) << 4)), int(xl.x)) +
               dotPacked4x8EXT(int((q.y & 0x0f0f0f0fu) | (((qh.y >> s0) & 0x01010101u) << 4)), int(xl.y)) +
               dotPacked4x8EXT(int((q.z & 0x0f0f0f0fu) | (((qh.z >> s0) & 0x01010101u) << 4)), int(xl.z)) +
               dotPacked4x8EXT(int((q.w & 0x0f0f0f0fu) | (((qh.w >> s0) & 0x01010101u) << 4)), int(xl.w));
        shi += dotPacked4x8EXT(int(((q.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> s1) & 0x01010101u) << 4)), int(xh.x)) +
               dotPacked4x8EXT(int(((q.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> s1) & 0x01010101u) << 4)), int(xh.y)) +
               dotPacked4x8EXT(int(((q.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> s1) & 0x01010101u) << 4)), int(xh.z)) +
               dotPacked4x8EXT(int(((q.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> s1) & 0x01010101u) << 4)), int(xh.w));
    }
    float sx0 = float(xs.v[xs16 + 4u * pp] + xs.v[xs16 + 4u * pp + 1u]);
    float sx1 = float(xs.v[xs16 + 4u * pp + 2u] + xs.v[xs16 + 4u * pp + 3u]);
    return dm.x * (sc0 * float(slo) + sc1 * float(shi)) - dm.y * (m0 * sx0 + m1 * sx1);
}

// Formato scelto con -DFMT_Q2K / -DFMT_Q3K / -DFMT_IQ4XS / -DFMT_Q5K: uvec4 per blocco e funzione.
#if defined(FMT_Q2K)
#define KBLK 6u
#define KUNIT(w, b, pp, xq, xs, x16, xs16) q2k_unit(w, b, pp, xq, xs, x16, xs16)
#elif defined(FMT_Q3K)
#define KBLK 7u
#define KUNIT(w, b, pp, xq, xs, x16, xs16) q3k_unit(w, b, pp, xq, x16)
#elif defined(FMT_IQ4XS)
#define KBLK 9u
#define KUNIT(w, b, pp, xq, xs, x16, xs16) iq4xs_unit(w, b, pp, xq, x16)
#elif defined(FMT_Q5K)
#define KBLK 11u
#define KUNIT(w, b, pp, xq, xs, x16, xs16) q5k_unit(w, b, pp, xq, xs, x16, xs16)
#endif
