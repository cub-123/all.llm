// Attivazioni in Q8_K, come Q8K::quantize del motore della CPU (e llama.cpp): per ogni
// blocco di 256 valori il valore di modulo massimo (il primo, a parità), q = valore
// intero più vicino (pari a metà strada) di -127 * x / max, d = 1 / (-127 / max), somme
// dei q a gruppi di 16. Uscite: q (int8, 4 per parola), d, somme.
shared float wmax[WG / 32];
shared uint wfirst[WG / 32];
shared float bval[WG / 256];
shared int qv[WG];

// Quantizza il blocco `bi` (un valore per thread, 256 thread consecutivi per blocco).
// Tutti i thread del gruppo la chiamano insieme (barriere); `live` = blocco esistente.
void quant_block(uint bi, float v, bool live, U32W xq, F32W xd, I32W xs) {
    uint lid = gl_LocalInvocationID.x;
    uint j = lid & 255u;
    uint w0 = (lid >> 8) * 8u;
    float a = abs(v);
    float wm = subgroupMax(a);
    if (subgroupElect()) {
        wmax[gl_SubgroupID] = wm;
    }
    barrier();
    float amax = 0.0;
    for (uint k = 0u; k < 8u; k++) {
        amax = max(amax, wmax[w0 + k]);
    }
    uint cand = subgroupMin(a == amax ? j : 0xffffffffu);
    if (subgroupElect()) {
        wfirst[gl_SubgroupID] = cand;
    }
    barrier();
    uint first = 0xffffffffu;
    for (uint k = 0u; k < 8u; k++) {
        first = min(first, wfirst[w0 + k]);
    }
    if (j == first) {
        bval[lid >> 8] = v;
    }
    barrier();
    float mx = bval[lid >> 8];
    int q = 0;
    float dd = 0.0;
    if (amax != 0.0) {
        float iscale = -127.0 / mx;
        q = min(int(roundEven(iscale * v)), 127);
        dd = 1.0 / iscale;
    }
    qv[lid] = q;
    barrier();
    uint q0 = lid & ~255u;
    if (live && j < 64u) {
        uint w = (uint(qv[q0 + 4u * j]) & 0xffu) | ((uint(qv[q0 + 4u * j + 1u]) & 0xffu) << 8) |
                 ((uint(qv[q0 + 4u * j + 2u]) & 0xffu) << 16) | ((uint(qv[q0 + 4u * j + 3u]) & 0xffu) << 24);
        xq.v[bi * 64u + j] = w;
    }
    if (live && j < 16u) {
        int t = 0;
        for (uint k = 0u; k < 16u; k++) {
            t += qv[q0 + 16u * j + k];
        }
        xs.v[bi * 16u + j] = t;
    }
    if (live && j == 0u) {
        xd.v[bi] = dd;
    }
    barrier();
}
