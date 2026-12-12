// Programmi GPU dell'inferenza (OpenCL C, compilati con clang per gfx803:
// tools/gpu-programmi.sh). Gruppi da 256 thread; gli indirizzi sono quelli
// del controller di memoria della GPU (VRAM o RAM di sistema).

#define GID (__builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x())

// Copia di n blocchi da 16 byte.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void copia(__global const uint4 *src, __global uint4 *dst, uint n) {
    uint i = GID;
    if (i < n) dst[i] = src[i];
}

// Prova: scrive 0xC0DE0000 + indice.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void segna(__global uint *dst, uint n) {
    uint i = GID;
    if (i < n) dst[i] = 0xC0DE0000u + i;
}

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define LID __builtin_amdgcn_workitem_id_x()
#define GRP __builtin_amdgcn_workgroup_id_x()

// Somma sui 64 thread di una wave (scambi con ds_bpermute).
static inline float wave_sum(float v) {
    uint lane = LID & 63;
    for (uint off = 32; off > 0; off >>= 1)
        v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int)((lane ^ off) << 2), __builtin_bit_cast(int, v)));
    return v;
}

static inline float half_lo(uint w) { return (float)__builtin_bit_cast(half, (ushort)(w & 0xffff)); }
static inline float half_hi(uint w) { return (float)__builtin_bit_cast(half, (ushort)(w >> 16)); }

// Somma su tutto il gruppo da 256 thread (4 wave): LDS e barriera.
static inline float group_sum(float v, __local float *tmp) {
    v = wave_sum(v);
    uint w = LID >> 6;
    if ((LID & 63) == 0) tmp[w] = v;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    float s = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    return s;
}

static inline float group_max(float v, __local float *tmp) {
    uint lane = LID & 63;
    for (uint off = 32; off > 0; off >>= 1)
        v = fmax(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int)((lane ^ off) << 2), __builtin_bit_cast(int, v))));
    if (lane == 0) tmp[LID >> 6] = v;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    float m = fmax(fmax(tmp[0], tmp[1]), fmax(tmp[2], tmp[3]));
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    return m;
}

// out = x / sqrt(media(x^2) + eps) * w, un gruppo.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rmsnorm(__global const float *x, __global const float *w, __global float *out, uint n, float eps) {
    __local float tmp[4];
    float s = 0.0f;
    for (uint i = LID; i < n; i += 256) s += x[i] * x[i];
    s = group_sum(s, tmp);
    float scale = 1.0f / __builtin_sqrtf(s / (float)n + eps);
    for (uint i = LID; i < n; i += 256) out[i] = x[i] * scale * w[i];
}

// Per ogni testa (un gruppo per testa: prima le n_head di Q, poi le n_head_kv di K):
// RMSNorm della testa (se norm != 0), RoPE con la tabella cos/sin della posizione
// (p[0] = posizione), poi K e V nella cache in half alla posizione.
// rope: per posizione head_dim/2 coppie (cos, sin). neox: 1 = metà con metà, 0 = coppie adiacenti.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void qk_rope(__global float *q, __global float *k, __global const float *v,
                      __global const float *qn, __global const float *kn, __global const float *rope,
                      __global half *kc, __global half *vc, __global const uint *p,
                      uint n_head, uint n_head_kv, uint head_dim, uint neox, float eps) {
    __local float tmp[4];
    __local float hv[256];
    uint h = GRP;
    uint pos = p[0];
    bool is_k = h >= n_head;
    uint hh = is_k ? h - n_head : h;
    __global float *vec = (is_k ? k : q) + hh * head_dim;
    __global const float *nw = is_k ? kn : qn;
    uint i = LID;
    float val = i < head_dim ? vec[i] : 0.0f;
    if (nw) {
        float s = group_sum(val * val, tmp);
        val = val / __builtin_sqrtf(s / (float)head_dim + eps) * (i < head_dim ? nw[i] : 0.0f);
    }
    if (i < head_dim) hv[i] = val;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    uint half_dim = head_dim >> 1;
    if (i < head_dim) {
        uint pair, j;
        float x0, x1;
        bool first;
        if (neox) { pair = i % half_dim; first = i < half_dim; j = first ? i + half_dim : i - half_dim; }
        else { pair = i >> 1; first = (i & 1) == 0; j = first ? i + 1 : i - 1; }
        float c = rope[(ulong)pos * head_dim + 2 * pair];
        float s = rope[(ulong)pos * head_dim + 2 * pair + 1];
        x0 = first ? hv[i] : hv[j];
        x1 = first ? hv[j] : hv[i];
        float r = first ? x0 * c - x1 * s : x0 * s + x1 * c;
        vec[i] = r;
        if (is_k) {
            ulong o = (ulong)pos * n_head_kv * head_dim + hh * head_dim + i;
            kc[o] = (half)r;
            vc[o] = (half)v[hh * head_dim + i];
        }
    }
}

// Attenzione per un token, in due passi ("flash decoding").
// attn_part: un gruppo per (testa di Q, blocco di 256 posizioni); i blocchi oltre la
// posizione corrente (p[0]) escono subito. Ogni gruppo lascia massimo, somma degli
// esponenziali e somma pesata (non normalizzata) dei valori V del suo blocco.
// head_dim pari e al massimo 128; cache K e V in half.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void attn_part(__global const float *q, __global const uint4 *kc, __global const uint *vc,
                        __global float *part_o, __global float *part_ms, __global const uint *p,
                        uint n_head, uint n_head_kv, uint head_dim, uint nch, float scale) {
    __local float qs[128];
    __local float e[256];
    __local float acc[4][128];
    __local float tmp[4];
    uint h = GRP / nch, c = GRP % nch;
    uint pos = p[0];
    uint t0 = c * 256;
    if (t0 > pos) return;
    uint kvh = h / (n_head / n_head_kv);
    uint kv_dim = n_head_kv * head_dim;
    if (LID < head_dim) qs[LID] = q[h * head_dim + LID];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    uint t = t0 + LID;
    float s = -INFINITY;
    if (t <= pos) {
        __global const uint4 *kr = kc + ((ulong)t * kv_dim + kvh * head_dim) / 8;
        float d = 0.0f;
        for (uint i = 0; i < head_dim / 8; i++) {
            uint4 kk = kr[i];
            d += qs[8 * i] * half_lo(kk.x) + qs[8 * i + 1] * half_hi(kk.x) + qs[8 * i + 2] * half_lo(kk.y) + qs[8 * i + 3] * half_hi(kk.y) +
                 qs[8 * i + 4] * half_lo(kk.z) + qs[8 * i + 5] * half_hi(kk.z) + qs[8 * i + 6] * half_lo(kk.w) + qs[8 * i + 7] * half_hi(kk.w);
        }
        s = d * scale;
    }
    float m = group_max(s, tmp);
    float ev = t <= pos ? __builtin_expf(s - m) : 0.0f;
    float sum = group_sum(ev, tmp);
    e[LID] = ev;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    // Valori: ogni wave un quarto delle posizioni, ogni thread due dimensioni.
    uint d2 = LID & 63, qq = LID >> 6;
    float o0 = 0.0f, o1 = 0.0f;
    if (2 * d2 < head_dim) {
        uint last = pos - t0 < 255 ? pos - t0 : 255;
        for (uint j = qq; j <= last; j += 4) {
            uint vv = vc[((ulong)(t0 + j) * kv_dim + kvh * head_dim) / 2 + d2];
            o0 += e[j] * half_lo(vv);
            o1 += e[j] * half_hi(vv);
        }
        acc[qq][2 * d2] = o0;
        acc[qq][2 * d2 + 1] = o1;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    ulong slot = (ulong)h * nch + c;
    if (LID < head_dim) part_o[slot * head_dim + LID] = acc[0][LID] + acc[1][LID] + acc[2][LID] + acc[3][LID];
    if (LID == 0) {
        part_ms[2 * slot] = m;
        part_ms[2 * slot + 1] = sum;
    }
}

// attn_combine: un gruppo per testa, unisce i blocchi di attn_part.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void attn_combine(__global const float *part_o, __global const float *part_ms, __global float *out,
                           __global const uint *p, uint head_dim, uint nch) {
    uint h = GRP;
    uint nc = p[0] / 256 + 1;
    __global const float *ms = part_ms + (ulong)h * nch * 2;
    float mx = -INFINITY;
    for (uint c = 0; c < nc; c++) mx = fmax(mx, ms[2 * c]);
    float tot = 0.0f;
    for (uint c = 0; c < nc; c++) tot += __builtin_expf(ms[2 * c] - mx) * ms[2 * c + 1];
    for (uint d = LID; d < head_dim; d += 256) {
        float o = 0.0f;
        for (uint c = 0; c < nc; c++) o += __builtin_expf(ms[2 * c] - mx) * part_o[((ulong)h * nch + c) * head_dim + d];
        out[h * head_dim + d] = o / tot;
    }
}

// g = silu(g) * u
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void swiglu(__global float *g, __global const float *u, uint n) {
    uint i = GRP * 256 + LID;
    if (i < n) {
        float x = g[i];
        g[i] = x / (1.0f + __builtin_expf(-x)) * u[i];
    }
}

// x += y
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void add(__global float *x, __global const float *y, uint n) {
    uint i = GRP * 256 + LID;
    if (i < n) x[i] += y[i];
}

// y = W x con W Q8_0 riordinata dalla CPU per letture allineate: prima tutti i
// valori int8 (riga dopo riga), poi le scale in f32 (una ogni 32 valori).
// Una wave per riga, 4 righe per gruppo; ogni thread 16 valori per volta.
#define DOT4(Q, X) ((float)(char)(Q) * (X).x + (float)(char)((Q) >> 8) * (X).y + \
                    (float)(char)((Q) >> 16) * (X).z + (float)((Q) >> 24) * (X).w)
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void matvec_q8_0r(__global const int4 *qs, __global const float *sc, __global const float4 *x,
                           __global float *y, uint rows, uint cols) {
    uint lane = LID & 63;
    uint row = GRP * 4 + (LID >> 6);
    if (row >= rows) return;
    uint n16 = cols >> 4;
    __global const int4 *rq = qs + (ulong)row * n16;
    __global const float *rs = sc + (ulong)row * (cols >> 5);
    float acc = 0.0f;
    for (uint c = lane; c < n16; c += 64) {
        int4 q = rq[c];
        __global const float4 *xv = x + c * 4;
        float s = DOT4(q.x, xv[0]) + DOT4(q.y, xv[1]) + DOT4(q.z, xv[2]) + DOT4(q.w, xv[3]);
        acc += rs[c >> 1] * s;
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Prove di diagnosi: somma di 256 valori con la sola LDS e con ds_bpermute.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void riduci_lds(__global const float *x, __global float *out) {
    __local float t[256];
    t[LID] = x[LID];
    for (uint s = 128; s > 0; s >>= 1) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
        if (LID < s) t[LID] += t[LID + s];
    }
    if (LID == 0) out[0] = t[0];
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void riduci_perm(__global const float *x, __global float *out) {
    float v = wave_sum(x[LID]);
    if ((LID & 63) == 0) out[1 + (LID >> 6)] = v;
}

// x = riga p[1] (il token) della matrice di embedding Q8_0 riordinata.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void embed_q8_0r(__global const char *qs, __global const float *sc, __global float *x,
                          __global const uint *p, uint cols) {
    uint i = GRP * 256 + LID;
    ulong row = p[1];
    if (i < cols) x[i] = sc[row * (cols >> 5) + (i >> 5)] * (float)qs[row * cols + i];
}

// --- Quantizzazioni K (blocchi da 256 valori, come ggml) ---

static inline uint byte_of(uint4 v, uint i) {
    uint w = i < 4 ? v.x : i < 8 ? v.y : i < 12 ? v.z : v.w;
    return (w >> ((i & 3) * 8)) & 0xff;
}

// Somma su segmenti di `lpr` thread consecutivi (potenza di 2, al massimo 64).
static inline float seg_sum(float v, uint lpr) {
    uint lane = LID & 63;
    for (uint off = lpr >> 1; off > 0; off >>= 1)
        v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int)((lane ^ off) << 2), __builtin_bit_cast(int, v)));
    return v;
}

// Scala e minimo del sotto-blocco j (get_scale_min_k4 di ggml); s = byte 4..15 dell'intestazione.
static inline void scale_min_k4(uint4 h, uint j, float *sc, float *m) {
    if (j < 4) {
        *sc = (float)(byte_of(h, 4 + j) & 63);
        *m = (float)(byte_of(h, 8 + j) & 63);
    } else {
        *sc = (float)((byte_of(h, 8 + j) & 0xf) | ((byte_of(h, j) >> 6) << 4));
        *m = (float)((byte_of(h, 8 + j) >> 4) | ((byte_of(h, 4 + j) >> 6) << 4));
    }
}


#define NIB4(W, S, X, L) \
    (L += (float)(((W) >> (S)) & 0xf) * (X).x + (float)(((W) >> ((S) + 8)) & 0xf) * (X).y + \
          (float)(((W) >> ((S) + 16)) & 0xf) * (X).z + (float)(((W) >> ((S) + 24)) & 0xf) * (X).w)

// Embedding del token p[1] da una matrice Q4_K (formato GGUF).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void embed_q4_k(__global const uchar *w, __global float *x, __global const uint *p, uint cols) {
    uint i = GRP * 256 + LID;
    if (i >= cols) return;
    __global const uchar *blk = w + ((ulong)p[1] * (cols >> 8) + (i >> 8)) * 144;
    uint r = i & 255, j = r >> 6, l = r & 63;
    uint4 h = *(__global const uint4 *)blk;
    float sc, m;
    uint sb = 2 * j + (l >> 5);
    scale_min_k4(h, sb, &sc, &m);
    uint q = blk[16 + 32 * j + (l & 31)];
    q = l < 32 ? (q & 0xf) : (q >> 4);
    x[i] = half_lo(h.x) * sc * (float)q - half_hi(h.x) * m;
}

// Embedding del token p[1] da una matrice Q6_K con blocchi da 224 byte.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void embed_q6_k(__global const uchar *w, __global float *x, __global const uint *p, uint cols) {
    uint i = GRP * 256 + LID;
    if (i >= cols) return;
    __global const uchar *blk = w + ((ulong)p[1] * (cols >> 8) + (i >> 8)) * 224;
    uint r = i & 255, hf = r >> 7, rr = r & 127, q = rr >> 5, l = rr & 31;
    uint ql = blk[hf * 64 + l + (q & 1) * 32];
    uint lo = (ql >> ((q >> 1) * 4)) & 0xf;
    uint hi = (blk[128 + hf * 32 + l] >> (2 * q)) & 3;
    float sc = (float)(char)blk[192 + hf * 8 + (l >> 4) + 2 * q];
    float d = half_lo(*(__global const uint *)(blk + 208));
    x[i] = d * sc * (float)((int)(lo | (hi << 4)) - 32);
}

// y = W x con W in Q4_K (formato GGUF, blocchi da 144 byte allineati a 16).
// 4 thread per blocco (64 valori ciascuno); `lpr` thread per riga (potenza di 2:
// con matrici strette una wave lavora su più righe). Ogni thread calcola 4 righe
// con lo stesso pezzo di x, letto una volta sola (x pesava 8 volte i pesi).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void matvec_q4_k(__global const uint4 *w, __global const float4 *x, __global float *y,
                           uint rows, uint cols, uint lpr) {
    uint lane = LID & 63;
    uint rpw = 64 / lpr;
    uint row0 = ((GRP * 4 + (LID >> 6)) * rpw + lane / lpr) * 4;
    uint sub = lane & (lpr - 1);
    uint nb = cols >> 8;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row0 < rows) {
        uint nr = rows - row0 < 4 ? rows - row0 : 4;
        for (uint u = sub; u < nb * 4; u += lpr) {
            uint b = u >> 2, p = u & 3;
            __global const float4 *xv = x + b * 64 + p * 16;
            float4 xa[8], xc[8];
            float slo = 0.0f, shi = 0.0f;
            for (int k = 0; k < 8; k++) {
                xa[k] = xv[k];
                xc[k] = xv[8 + k];
                slo += xa[k].x + xa[k].y + xa[k].z + xa[k].w;
                shi += xc[k].x + xc[k].y + xc[k].z + xc[k].w;
            }
            for (uint r = 0; r < nr; r++) {
                __global const uint4 *blk = w + ((ulong)(row0 + r) * nb + b) * 9;
                uint4 h = blk[0];
                uint4 q0 = blk[1 + 2 * p], q1 = blk[2 + 2 * p];
                float sc1, m1, sc2, m2;
                scale_min_k4(h, 2 * p, &sc1, &m1);
                scale_min_k4(h, 2 * p + 1, &sc2, &m2);
                uint qq[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                float lo = 0.0f, hi = 0.0f;
                for (int k = 0; k < 8; k++) {
                    NIB4(qq[k], 0, xa[k], lo);
                    NIB4(qq[k], 4, xc[k], hi);
                }
                acc[r] += half_lo(h.x) * (sc1 * lo + sc2 * hi) - half_hi(h.x) * (m1 * slo + m2 * shi);
            }
        }
    }
    for (uint r = 0; r < 4; r++) {
        float v = seg_sum(acc[r], lpr);
        if (sub == 0 && row0 + r < rows) y[row0 + r] = v;
    }
}

// y = W x con W in Q6_K con blocchi allargati dalla CPU a 224 byte (14 x 16):
// ql[128], qh[64], scale[16] int8, d (half) e 14 byte vuoti. Come matvec_q4_k:
// 4 thread per blocco, 4 righe per thread con lo stesso pezzo di x.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void matvec_q6_k(__global const uint4 *w, __global const float4 *x, __global float *y,
                           uint rows, uint cols, uint lpr) {
    uint lane = LID & 63;
    uint rpw = 64 / lpr;
    uint row0 = ((GRP * 4 + (LID >> 6)) * rpw + lane / lpr) * 4;
    uint sub = lane & (lpr - 1);
    uint nb = cols >> 8;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row0 < rows) {
        uint nr = rows - row0 < 4 ? rows - row0 : 4;
        for (uint u = sub; u < nb * 4; u += lpr) {
            uint b = u >> 2, p = u & 3;
            uint hf = p >> 1, part = p & 1;
            __global const float4 *xv = x + b * 64 + hf * 32 + part * 4;
            float4 x0[4], x1[4], x2[4], x3[4];
            for (int k = 0; k < 4; k++) {
                x0[k] = xv[k];
                x1[k] = xv[8 + k];
                x2[k] = xv[16 + k];
                x3[k] = xv[24 + k];
            }
            for (uint r = 0; r < nr; r++) {
                __global const uint4 *blk = w + ((ulong)(row0 + r) * nb + b) * 14;
                uint4 qa = blk[hf * 4 + part], qb = blk[hf * 4 + 2 + part], qh = blk[8 + hf * 2 + part];
                uint4 sv = blk[12];
                float d = half_lo(blk[13].x);
                uint la[4] = {qa.x, qa.y, qa.z, qa.w}, lb[4] = {qb.x, qb.y, qb.z, qb.w}, lh[4] = {qh.x, qh.y, qh.z, qh.w};
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                for (int k = 0; k < 4; k++) {
                    float xs0[4] = {x0[k].x, x0[k].y, x0[k].z, x0[k].w};
                    float xs1[4] = {x1[k].x, x1[k].y, x1[k].z, x1[k].w};
                    float xs2[4] = {x2[k].x, x2[k].y, x2[k].z, x2[k].w};
                    float xs3[4] = {x3[k].x, x3[k].y, x3[k].z, x3[k].w};
                    for (int e = 0; e < 4; e++) {
                        uint sh = e * 8;
                        uint a = (la[k] >> sh) & 0xff, bq = (lb[k] >> sh) & 0xff, hh = (lh[k] >> sh) & 0xff;
                        t0 += (float)((int)((a & 0xf) | ((hh & 3) << 4)) - 32) * xs0[e];
                        t1 += (float)((int)((bq & 0xf) | (((hh >> 2) & 3) << 4)) - 32) * xs1[e];
                        t2 += (float)((int)((a >> 4) | (((hh >> 4) & 3) << 4)) - 32) * xs2[e];
                        t3 += (float)((int)((bq >> 4) | (((hh >> 6) & 3) << 4)) - 32) * xs3[e];
                    }
                }
                float s0 = (float)(char)byte_of(sv, hf * 8 + part), s1 = (float)(char)byte_of(sv, hf * 8 + part + 2);
                float s2 = (float)(char)byte_of(sv, hf * 8 + part + 4), s3 = (float)(char)byte_of(sv, hf * 8 + part + 6);
                acc[r] += d * (s0 * t0 + s1 * t1 + s2 * t2 + s3 * t3);
            }
        }
    }
    for (uint r = 0; r < 4; r++) {
        float v = seg_sum(acc[r], lpr);
        if (sub == 0 && row0 + r < rows) y[row0 + r] = v;
    }
}

// y = W x con W in F16 (formato GGUF, righe di half). 8 valori (16 byte) per
// lettura, `lpr` thread per riga, 4 righe per thread con lo stesso pezzo di x.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void matvec_f16(__global const uint4 *w, __global const float4 *x, __global float *y,
                         uint rows, uint cols, uint lpr) {
    uint lane = LID & 63;
    uint rpw = 64 / lpr;
    uint row0 = ((GRP * 4 + (LID >> 6)) * rpw + lane / lpr) * 4;
    uint sub = lane & (lpr - 1);
    uint nc = cols >> 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row0 < rows) {
        uint nr = rows - row0 < 4 ? rows - row0 : 4;
        for (uint u = sub; u < nc; u += lpr) {
            float4 xa = x[2 * u], xb = x[2 * u + 1];
            for (uint r = 0; r < nr; r++) {
                uint4 h = w[(ulong)(row0 + r) * nc + u];
                acc[r] += half_lo(h.x) * xa.x + half_hi(h.x) * xa.y + half_lo(h.y) * xa.z + half_hi(h.y) * xa.w +
                          half_lo(h.z) * xb.x + half_hi(h.z) * xb.y + half_lo(h.w) * xb.z + half_hi(h.w) * xb.w;
            }
        }
    }
    for (uint r = 0; r < 4; r++) {
        float v = seg_sum(acc[r], lpr);
        if (sub == 0 && row0 + r < rows) y[row0 + r] = v;
    }
}
