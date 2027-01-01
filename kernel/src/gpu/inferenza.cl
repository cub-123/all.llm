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
// (p[0] = posizione), poi K e V nella cache in half alla posizione. Cache per testa KV: il
// valore i della testa h alla posizione pos sta in (h · ctx + pos) · head_dim + i (con le
// posizioni una dopo l'altra le letture di una testa usano tutti i canali della memoria; con
// righe da 2048 byte per posizione finivano tutte sullo stesso canale).
// rope: per posizione head_dim/2 coppie (cos, sin). neox: 1 = metà con metà, 0 = coppie adiacenti.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void qk_rope(__global float *q, __global float *k, __global const float *v,
                      __global const float *qn, __global const float *kn, __global const float *rope,
                      __global half *kc, __global half *vc, __global const uint *p,
                      uint n_head, uint n_head_kv, uint head_dim, uint neox, float eps, uint ctx) {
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
            ulong o = ((ulong)hh * ctx + pos) * head_dim + i;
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
        __global const uint4 *kr = kc + ((ulong)kvh * nch * 256 + t) * head_dim / 8;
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
            uint vv = vc[((ulong)kvh * nch * 256 + t0 + j) * head_dim / 2 + d2];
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
// valori int8 (riga dopo riga, passo `rs` in blocchi da 16 byte), poi le scale in f32 (una
// ogni 32 valori, passo `ss`). Le righe sono allungate (amdgpu_llm.rs, `row_pad`): con un
// passo potenza di due le righe vicine finiscono sullo stesso canale della memoria.
// Una wave per riga, 4 righe per gruppo; ogni thread 16 valori per volta.
#define DOT4(Q, X) ((float)(char)(Q) * (X).x + (float)(char)((Q) >> 8) * (X).y + \
                    (float)(char)((Q) >> 16) * (X).z + (float)((Q) >> 24) * (X).w)
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void matvec_q8_0r(__global const int4 *qs, __global const float *sc, __global const float4 *x,
                           __global float *y, uint rows, uint cols, uint rs, uint ss) {
    uint lane = LID & 63;
    uint row = GRP * 4 + (LID >> 6);
    if (row >= rows) return;
    uint n16 = cols >> 4;
    __global const int4 *rq = qs + (ulong)row * rs;
    __global const float *rsc = sc + (ulong)row * ss;
    float acc = 0.0f;
    for (uint c = lane; c < n16; c += 64) {
        int4 q = rq[c];
        __global const float4 *xv = x + c * 4;
        float s = DOT4(q.x, xv[0]) + DOT4(q.y, xv[1]) + DOT4(q.z, xv[2]) + DOT4(q.w, xv[3]);
        acc += rsc[c >> 1] * s;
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
                          __global const uint *p, uint cols, uint rs, uint ss) {
    uint i = GRP * 256 + LID;
    ulong row = p[1];
    if (i < cols) x[i] = sc[row * ss + (i >> 5)] * (float)qs[row * rs * 16 + i];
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
__kernel void embed_q6_k(__global const uchar *w, __global float *x, __global const uint *p, uint cols, uint rs) {
    uint i = GRP * 256 + LID;
    if (i >= cols) return;
    __global const uchar *blk = w + (ulong)p[1] * rs * 16 + (i >> 8) * 224;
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
                           uint rows, uint cols, uint lpr, uint rs) {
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
                __global const uint4 *blk = w + (ulong)(row0 + r) * rs + b * 14;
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
                         uint rows, uint cols, uint lpr, uint rs) {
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
                uint4 h = w[(ulong)(row0 + r) * rs + u];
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

// --- Domanda a blocchi: NB token per lancio, pesi letti una volta per blocco ---
//
// Parametri del blocco (p): [0] posizione del primo token, [1] numero di token (al
// massimo NBT), [2] indice dell'ultimo, [4 + t] token t. I buffer del blocco sono
// disposti per dimensione: il valore i del token t sta in i · NBT + t (i NBT token di una
// dimensione vicini: una lettura scalare porta 16 token). Fa eccezione Q dopo la RoPE
// (`qr`, una riga per token) per l'attenzione. I token oltre p[1] hanno valori qualsiasi:
// nessun programma li mescola con gli altri e la cache KV non li riceve.

#define NBT 32

#define BARRIER() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); \
                       __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)

static inline float wave_max(float v) {
    uint lane = LID & 63;
    for (uint off = 32; off > 0; off >>= 1)
        v = fmax(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int)((lane ^ off) << 2), __builtin_bit_cast(int, v))));
    return v;
}

// Embedding dei token del blocco: gruppo t · (cols / 256) + pezzo di 256 colonne.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void embed_q8_0r_b(__global const char *qs, __global const float *sc, __global float *x,
                            __global const uint *p, uint cols, uint rs, uint ss) {
    uint ng = cols >> 8, t = GRP / ng, i = (GRP % ng) * 256 + LID;
    if (t >= p[1]) return;
    ulong row = p[4 + t];
    x[(ulong)i * NBT + t] = sc[row * ss + (i >> 5)] * (float)qs[row * rs * 16 + i];
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void embed_q4_k_b(__global const uchar *w, __global float *x, __global const uint *p, uint cols) {
    uint ng = cols >> 8, t = GRP / ng, i = (GRP % ng) * 256 + LID;
    if (t >= p[1]) return;
    __global const uchar *blk = w + ((ulong)p[4 + t] * (cols >> 8) + (i >> 8)) * 144;
    uint r = i & 255, j = r >> 6, l = r & 63;
    uint4 h = *(__global const uint4 *)blk;
    float sc, m;
    scale_min_k4(h, 2 * j + (l >> 5), &sc, &m);
    uint q = blk[16 + 32 * j + (l & 31)];
    q = l < 32 ? (q & 0xf) : (q >> 4);
    x[(ulong)i * NBT + t] = half_lo(h.x) * sc * (float)q - half_hi(h.x) * m;
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void embed_q6_k_b(__global const uchar *w, __global float *x, __global const uint *p, uint cols, uint rs) {
    uint ng = cols >> 8, t = GRP / ng, i = (GRP % ng) * 256 + LID;
    if (t >= p[1]) return;
    __global const uchar *blk = w + (ulong)p[4 + t] * rs * 16 + (i >> 8) * 224;
    uint r = i & 255, hf = r >> 7, rr = r & 127, q = rr >> 5, l = rr & 31;
    uint ql = blk[hf * 64 + l + (q & 1) * 32];
    uint lo = (ql >> ((q >> 1) * 4)) & 0xf;
    uint hi = (blk[128 + hf * 32 + l] >> (2 * q)) & 3;
    float sc = (float)(char)blk[192 + hf * 8 + (l >> 4) + 2 * q];
    float d = half_lo(*(__global const uint *)(blk + 208));
    x[(ulong)i * NBT + t] = d * sc * (float)((int)(lo | (hi << 4)) - 32);
}

// RMSNorm dei token del blocco, un gruppo: thread = (otto righe di dimensioni, token).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rmsnorm_b(__global const float *x, __global const float *w, __global float *out, uint n, float eps) {
    __local float tmp[8][NBT];
    uint t = LID % NBT, d = LID / NBT;
    float s = 0.0f;
    _Pragma("unroll 8") for (uint i = d; i < n; i += 8) {
        float v = x[(ulong)i * NBT + t];
        s += v * v;
    }
    tmp[d][t] = s;
    BARRIER();
    float tot = 0.0f;
    _Pragma("unroll") for (uint j = 0; j < 8; j++) tot += tmp[j][t];
    float scale = 1.0f / __builtin_sqrtf(tot / (float)n + eps);
    _Pragma("unroll 8") for (uint i = d; i < n; i += 8) out[(ulong)i * NBT + t] = x[(ulong)i * NBT + t] * scale * w[i];
}

// RMSNorm del solo ultimo token del blocco (p[2]) in un vettore, per l'uscita.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rmsnorm_last(__global const float *x, __global const float *w, __global float *out, uint n, float eps,
                           __global const uint *p) {
    __local float tmp[4];
    x += p[2];
    float s = 0.0f;
    for (uint i = LID; i < n; i += 256) s += x[(ulong)i * NBT] * x[(ulong)i * NBT];
    s = group_sum(s, tmp);
    float scale = 1.0f / __builtin_sqrtf(s / (float)n + eps);
    for (uint i = LID; i < n; i += 256) out[i] = x[(ulong)i * NBT] * scale * w[i];
}

// Bias (n valori) aggiunto a tutti i token: y[i] += b[i / NBT].
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void add_bias_b(__global float *y, __global const float *b, uint total) {
    uint i = GRP * 256 + LID;
    if (i < total) y[i] += b[i / NBT];
}

// Come qk_rope per ogni token del blocco: gruppo t · (n_head + n_head_kv) + testa. Q ruotato
// va in `qr` (una riga per token), K ruotato e V nella cache.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void qk_rope_b(__global const float *q, __global const float *k, __global const float *v, __global float *qr,
                        __global const float *qn, __global const float *kn, __global const float *rope,
                        __global half *kc, __global half *vc, __global const uint *p,
                        uint n_head, uint n_head_kv, uint head_dim, uint neox, float eps, uint ctx) {
    __local float tmp[4];
    __local float hv[256];
    uint nh = n_head + n_head_kv;
    uint t = GRP / nh, h = GRP % nh;
    if (t >= p[1]) return;
    uint pos = p[0] + t;
    bool is_k = h >= n_head;
    uint hh = is_k ? h - n_head : h;
    __global const float *vec = (is_k ? k : q) + (ulong)hh * head_dim * NBT + t;
    __global const float *nw = is_k ? kn : qn;
    uint i = LID;
    float val = i < head_dim ? vec[(ulong)i * NBT] : 0.0f;
    if (nw) {
        float s = group_sum(val * val, tmp);
        val = val / __builtin_sqrtf(s / (float)head_dim + eps) * (i < head_dim ? nw[i] : 0.0f);
    }
    if (i < head_dim) hv[i] = val;
    BARRIER();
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
        if (is_k) {
            ulong o = ((ulong)hh * ctx + pos) * head_dim + i;
            kc[o] = (half)r;
            vc[o] = (half)v[((ulong)hh * head_dim + i) * NBT + t];
        } else {
            qr[(ulong)t * n_head * head_dim + hh * head_dim + i] = r;
        }
    }
}

// Attenzione dei token del blocco (head_dim 128): un gruppo per (testa KV, token) con le G
// teste di Q della testa KV (K e V letti una volta per le G teste; con meno di G teste le
// ultime ripetono la prima e non scrivono), pezzi di 256 posizioni in sequenza con il
// softmax online (niente parziali né unione). Q (righe per token) con letture scalari.
// Ogni thread prende la riga di K della sua posizione a gruppi di 4 letture in volo; per V
// ogni wave prende le posizioni wv + 4k a gruppi di 8 letture. Le posizioni oltre `pos`
// hanno peso 0 e leggono la riga di `pos` (sempre scritta: niente valori qualsiasi
// moltiplicati per 0).
#define HDB 128
// Stato del softmax online di un gruppo (per le G teste) e zone della LDS.
#define ATTN_STATE(G)                                                                                          \
    __local float e[256 * G];                                                                                  \
    __local float red[G][4];                                                                                   \
    __local float acc[4][G][HDB];                                                                              \
    uint g = n_head / n_head_kv;                                                                               \
    uint lane = LID & 63, wv = __builtin_amdgcn_readfirstlane(LID >> 6);                                       \
    float m[G], ls[G], o0[G], o1[G];                                                                           \
    _Pragma("unroll") for (uint hh = 0; hh < G; hh++) { m[hh] = -INFINITY; ls[hh] = 0.0f; o0[hh] = 0.0f; o1[hh] = 0.0f; }

// Un pezzo c di 256 posizioni (fino a `pos`) della testa KV `kvh` per le G teste di Q in `qt`.
#define ATTN_CHUNK(G)                                                                                          \
    {                                                                                                          \
        uint tp = c * 256 + LID;                                                                               \
        bool valid = tp <= pos;                                                                                \
        __global const uint4 *kr = kc + ((ulong)kvh * ctx + (valid ? tp : pos)) * HDB / 8;                     \
        float s[G];                                                                                            \
        _Pragma("unroll") for (uint hh = 0; hh < G; hh++) s[hh] = 0.0f;                                        \
        _Pragma("unroll 1") for (uint i0 = 0; i0 < HDB / 8; i0 += 4) {                                         \
            uint4 kq[4] = {kr[i0], kr[i0 + 1], kr[i0 + 2], kr[i0 + 3]};                                        \
            /* Le 4 letture partono insieme (lo scheduler le avvicinerebbe ai loro usi). */              \
            __builtin_amdgcn_sched_barrier(0);                                                                 \
            _Pragma("unroll") for (uint i = 0; i < 4; i++) {                                                   \
                uint4 kk = kq[i];                                                                              \
                float k0 = half_lo(kk.x), k1 = half_hi(kk.x), k2 = half_lo(kk.y), k3 = half_hi(kk.y);          \
                float k4 = half_lo(kk.z), k5 = half_hi(kk.z), k6 = half_lo(kk.w), k7 = half_hi(kk.w);          \
                _Pragma("unroll") for (uint hh = 0; hh < G; hh++) {                                            \
                    __constant const float *qh = qt + (hh < g ? hh : 0) * HDB + 8 * (i0 + i);                  \
                    s[hh] += qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3 + qh[4] * k4 + qh[5] * k5 +     \
                             qh[6] * k6 + qh[7] * k7;                                                          \
                }                                                                                              \
            }                                                                                                  \
        }                                                                                                      \
        _Pragma("unroll") for (uint hh = 0; hh < G; hh++) {                                                    \
            s[hh] = valid ? s[hh] * scale : -INFINITY;                                                         \
            float mv = wave_max(s[hh]);                                                                        \
            if (lane == 0) red[hh][wv] = mv;                                                                   \
        }                                                                                                      \
        BARRIER();                                                                                             \
        _Pragma("unroll") for (uint hh = 0; hh < G; hh++) {                                                    \
            float cm = fmax(fmax(red[hh][0], red[hh][1]), fmax(red[hh][2], red[hh][3]));                       \
            float mn = fmax(m[hh], cm);                                                                        \
            float al = __builtin_expf(m[hh] - mn);                                                             \
            float ev = valid ? __builtin_expf(s[hh] - mn) : 0.0f;                                              \
            e[LID * G + hh] = ev;                                                                              \
            ls[hh] = ls[hh] * al + ev;                                                                         \
            o0[hh] *= al;                                                                                      \
            o1[hh] *= al;                                                                                      \
            m[hh] = mn;                                                                                        \
        }                                                                                                      \
        BARRIER();                                                                                             \
        uint last = pos - c * 256 < 255 ? pos - c * 256 : 255;                                                 \
        __global const uint *vr = vc + ((ulong)kvh * ctx + c * 256) * HDB / 2 + lane;                          \
        _Pragma("unroll 1") for (uint k0 = 0; k0 < 64; k0 += 8) {                                              \
            if (wv + 4 * k0 > last) break;                                                                     \
            uint vv[8];                                                                                        \
            _Pragma("unroll") for (uint k = 0; k < 8; k++) {                                                   \
                uint j = wv + 4 * (k0 + k);                                                                    \
                vv[k] = vr[(j <= last ? j : last) * (HDB / 2)];                                                \
            }                                                                                                  \
            _Pragma("unroll") for (uint k = 0; k < 8; k++) {                                                   \
                uint j = wv + 4 * (k0 + k);                                                                    \
                float vl = half_lo(vv[k]), vh = half_hi(vv[k]);                                                \
                _Pragma("unroll") for (uint hh = 0; hh < G; hh++) {                                            \
                    float ej = e[j * G + hh];                                                                  \
                    o0[hh] += ej * vl;                                                                         \
                    o1[hh] += ej * vh;                                                                         \
                }                                                                                              \
            }                                                                                                  \
        }                                                                                                      \
        BARRIER();                                                                                             \
    }

// Somme delle 4 wave nella LDS: red[h][·] = somme degli esponenziali, acc[·][h][d] = V pesati.
#define ATTN_REDUCE(G)                                                                                         \
    _Pragma("unroll") for (uint hh = 0; hh < G; hh++) {                                                        \
        float sv = wave_sum(ls[hh]);                                                                           \
        if (lane == 0) red[hh][wv] = sv;                                                                       \
        acc[wv][hh][2 * lane] = o0[hh];                                                                        \
        acc[wv][hh][2 * lane + 1] = o1[hh];                                                                    \
    }                                                                                                          \
    BARRIER();

#define ATTN_B(NAME, G)                                                                                        \
__attribute__((reqd_work_group_size(256, 1, 1)))                                                               \
__kernel void NAME(__constant const float *q, __global const uint4 *kc, __global const uint *vc,              \
                   __global float *out, __global const uint *p, uint n_head, uint n_head_kv, float scale,     \
                   uint ctx) {                                                                                 \
    ATTN_STATE(G)                                                                                              \
    uint kvh = GRP / NBT, t = GRP % NBT;                                                                       \
    if (t >= p[1]) return;                                                                                     \
    uint pos = p[0] + t;                                                                                       \
    uint q_dim = n_head * HDB;                                                                                 \
    __constant const float *qt = q + (ulong)t * q_dim + kvh * g * HDB;                                         \
    uint nc = pos / 256 + 1;                                                                                   \
    for (uint c = 0; c < nc; c++) ATTN_CHUNK(G)                                                                \
    ATTN_REDUCE(G)                                                                                             \
    if (LID < HDB) {                                                                                           \
        _Pragma("unroll") for (uint hh = 0; hh < G; hh++) {                                                    \
            if (hh < g) {                                                                                      \
                float tot = red[hh][0] + red[hh][1] + red[hh][2] + red[hh][3];                                 \
                float o = acc[0][hh][LID] + acc[1][hh][LID] + acc[2][hh][LID] + acc[3][hh][LID];               \
                out[((ulong)(kvh * g + hh) * HDB + LID) * NBT + t] = o / tot;                                  \
            }                                                                                                  \
        }                                                                                                      \
    }                                                                                                          \
}
ATTN_B(attn_b_g2, 2)
ATTN_B(attn_b_g4, 4)
ATTN_B(attn_b_g8, 8)

// Attenzione di un token (generazione) per testa KV: come attn_b, ma per leggere K e V una
// volta sola per le G teste di Q e avere abbastanza gruppi anche con 8 teste KV, ogni testa KV
// ha `nslot` gruppi (posti): il posto s fa i pezzi s, s + nslot, ... con il softmax online e
// lascia massimo, somma degli esponenziali e V pesati non normalizzati (come attn_part);
// attn_combine_s li unisce. Q (una riga, dopo qk_rope) con letture scalari.
#define ATTN_GQA(NAME, G)                                                                                      \
__attribute__((reqd_work_group_size(256, 1, 1)))                                                               \
__kernel void NAME(__constant const float *q, __global const uint4 *kc, __global const uint *vc,              \
                   __global float *part_o, __global float *part_ms, __global const uint *p, uint n_head,      \
                   uint n_head_kv, float scale, uint ctx, uint nslot) {                                        \
    ATTN_STATE(G)                                                                                              \
    uint kvh = GRP / nslot, slot = GRP % nslot;                                                                \
    uint pos = p[0];                                                                                           \
    uint nc = pos / 256 + 1;                                                                                   \
    if (slot >= nc) return;                                                                                    \
    __constant const float *qt = q + kvh * g * HDB;                                                            \
    for (uint c = slot; c < nc; c += nslot) ATTN_CHUNK(G)                                                      \
    ATTN_REDUCE(G)                                                                                             \
    if (LID < HDB) {                                                                                           \
        _Pragma("unroll") for (uint hh = 0; hh < G; hh++) {                                                    \
            if (hh < g) {                                                                                      \
                ulong sl = (ulong)(kvh * g + hh) * nslot + slot;                                               \
                part_o[sl * HDB + LID] = acc[0][hh][LID] + acc[1][hh][LID] + acc[2][hh][LID] + acc[3][hh][LID]; \
                if (LID == 0) {                                                                                \
                    part_ms[2 * sl] = m[hh];                                                                   \
                    part_ms[2 * sl + 1] = red[hh][0] + red[hh][1] + red[hh][2] + red[hh][3];                   \
                }                                                                                              \
            }                                                                                                  \
        }                                                                                                      \
    }                                                                                                          \
}
ATTN_GQA(attn_gqa_g2, 2)
ATTN_GQA(attn_gqa_g4, 4)
ATTN_GQA(attn_gqa_g8, 8)

// Unione dei posti di attn_gqa_gN: un gruppo per testa di Q.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void attn_combine_s(__global const float *part_o, __global const float *part_ms, __global float *out,
                             __global const uint *p, uint head_dim, uint nslot) {
    uint h = GRP;
    uint nc = p[0] / 256 + 1;
    nc = nc < nslot ? nc : nslot;
    __global const float *ms = part_ms + (ulong)h * nslot * 2;
    float mx = -INFINITY;
    for (uint c = 0; c < nc; c++) mx = fmax(mx, ms[2 * c]);
    float tot = 0.0f;
    for (uint c = 0; c < nc; c++) tot += __builtin_expf(ms[2 * c] - mx) * ms[2 * c + 1];
    for (uint d = LID; d < head_dim; d += 256) {
        float o = 0.0f;
        for (uint c = 0; c < nc; c++) o += __builtin_expf(ms[2 * c] - mx) * part_o[((ulong)h * nslot + c) * head_dim + d];
        out[h * head_dim + d] = o / tot;
    }
}

// Prodotti a blocchi: Y[riga][t] = Σ W[riga][k] · X[k][t] per i TT token. Ogni thread ha una
// riga (64 righe per gruppo) e i TT token: i pesi si spacchettano nei registri e servono a
// tutti i token; X (uguale per tutta la wave) arriva con letture scalari, 16 token per
// lettura con l'indirizzo base della colonna e spostamenti costanti. Le WV wave del gruppo
// (4 o 8: con poche righe più wave per riempire la GPU) si dividono le colonne a pezzi di
// 256 e sommano alla fine nella LDS, a giri di 64/WV token. Gruppi: (passo di TT token) ·
// ngr + gruppo di righe. `rs` = passo delle righe dei pesi in blocchi da 16 byte, `ss` = passo
// delle righe delle scale di Q8_0 in float (righe allungate: vedi amdgpu_llm.rs, `row_pad`).
#define TT 32
#define MM_HEAD                                                                                                \
    uint lane = LID & 63, wv = __builtin_amdgcn_readfirstlane(LID >> 6);                                       \
    uint rg = GRP % ngr, t0 = (GRP / ngr) * TT;                                                                \
    if (t0 >= p[1]) return;                                                                                    \
    uint row = rg * 64 + lane;                                                                                 \
    uint rr = row < rows ? row : rows - 1;                                                                     \
    uint nu = cols >> 8;                                                                                       \
    float acc[TT];                                                                                             \
    _Pragma("unroll") for (uint t = 0; t < TT; t++) acc[t] = 0.0f;

// 32 pesi W: i primi 16 per le colonne O1.., gli altri per O2...
#define MM_ACC(W, O1, O2)                                                                                      \
    {                                                                                                          \
        __constant const float *xa = x + (ulong)__builtin_amdgcn_readfirstlane(O1) * NBT + t0;                 \
        __constant const float *xb = x + (ulong)__builtin_amdgcn_readfirstlane(O2) * NBT + t0;                 \
        _Pragma("unroll") for (uint i = 0; i < 16; i++) {                                                      \
            _Pragma("unroll") for (uint t = 0; t < TT; t++) acc[t] += W[i] * xa[i * NBT + t];                  \
        }                                                                                                      \
        _Pragma("unroll") for (uint i = 0; i < 16; i++) {                                                      \
            _Pragma("unroll") for (uint t = 0; t < TT; t++) acc[t] += W[16 + i] * xb[i * NBT + t];             \
        }                                                                                                      \
    }

// Somma delle wave e scrittura: le 64 righe del gruppo × TT token sono contigue in Y.
#define MM_TAIL                                                                                                \
    _Pragma("unroll") for (uint r0 = 0; r0 < TT; r0 += 64 / WV) {                                              \
        if (r0) BARRIER();                                                                                     \
        _Pragma("unroll") for (uint t = 0; t < 64 / WV; t++) red[(wv * (64 / WV) + t) * 65 + lane] = acc[r0 + t]; \
        BARRIER();                                                                                             \
        for (uint i = LID; i < 64 * (64 / WV); i += 64 * WV) {                                                 \
            uint l = i / (64 / WV), t = i % (64 / WV), r = rg * 64 + l;                                        \
            float s = 0.0f;                                                                                    \
            _Pragma("unroll") for (uint w = 0; w < WV; w++) s += red[(w * (64 / WV) + t) * 65 + l];            \
            if (r < rows) y[(ulong)r * NBT + t0 + r0 + t] = s;                                                 \
        }                                                                                                      \
    }

#define MM_KERNEL(NAME, BODY, WV_, ...) MM_KERNEL_A(NAME, BODY, WV_, , __VA_ARGS__)
#define MM_KERNEL_A(NAME, BODY, WV_, ATTR, ...)                                                                \
__attribute__((reqd_work_group_size(64 * WV_, 1, 1))) ATTR                                                     \
__kernel void NAME(__VA_ARGS__, __constant const float *x, __global float *y, uint rows, uint cols, uint ngr,  \
                   uint rs, uint ss, __global const uint *p) {                                                 \
    __local float red[64 * 65];                                                                                \
    const uint WV = WV_;                                                                                       \
    BODY(WV)                                                                                                   \
}

// Spacchettamento di 32 pesi Q4_K (passo j, metà hl del blocco: 16 byte q) in W.
#define Q4K_W(W, h, q, j)                                                                                      \
    {                                                                                                          \
        float d_ = half_lo(h.x), dm_ = half_hi(h.x);                                                           \
        float sc1, m1, sc2, m2;                                                                                \
        scale_min_k4(h, 2 * j, &sc1, &m1);                                                                     \
        scale_min_k4(h, 2 * j + 1, &sc2, &m2);                                                                 \
        float a1 = d_ * sc1, b1 = dm_ * m1, a2 = d_ * sc2, b2 = dm_ * m2;                                      \
        uint qq[4] = {q.x, q.y, q.z, q.w};                                                                     \
        _Pragma("unroll") for (uint k = 0; k < 4; k++) {                                                       \
            _Pragma("unroll") for (uint e = 0; e < 4; e++) {                                                   \
                W[4 * k + e] = a1 * (float)((qq[k] >> (8 * e)) & 0xf) - b1;                                    \
                W[16 + 4 * k + e] = a2 * (float)((qq[k] >> (8 * e + 4)) & 0xf) - b2;                           \
            }                                                                                                  \
        }                                                                                                      \
    }

// 32 pesi Q6_K (metà hf, parte part, passo st) in W.
#define Q6K_W(W, sv, d, ql, qh, hf, part, st)                                                                  \
    {                                                                                                          \
        uint lh[4] = {qh.x, qh.y, qh.z, qh.w};                                                                 \
        uint la[4] = {ql.x, ql.y, ql.z, ql.w};                                                                 \
        float s0 = d * (float)(char)byte_of(sv, hf * 8 + part + 2 * st);                                       \
        float s1 = d * (float)(char)byte_of(sv, hf * 8 + part + 4 + 2 * st);                                   \
        _Pragma("unroll") for (uint k = 0; k < 4; k++) {                                                       \
            _Pragma("unroll") for (uint e = 0; e < 4; e++) {                                                   \
                uint b = (la[k] >> (8 * e)) & 0xff, hb = (lh[k] >> (8 * e + 2 * st)) & 0xff;                   \
                W[4 * k + e] = s0 * (float)((int)((b & 0xf) | ((hb & 3) << 4)) - 32);                          \
                W[16 + 4 * k + e] = s1 * (float)((int)((b >> 4) | (((hb >> 4) & 3) << 4)) - 32);               \
            }                                                                                                  \
        }                                                                                                      \
    }

#define MM_Q4K(WV)                                                                                             \
    MM_HEAD                                                                                                    \
    for (uint u = wv; u < nu; u += WV) {                                                                       \
        __global const uint4 *blk = w + (ulong)rr * rs + u * 9;                                                \
        uint4 h = blk[0];                                                                                      \
        _Pragma("unroll 1") for (uint j = 0; j < 4; j++) {                                                     \
            _Pragma("unroll 1") for (uint hl = 0; hl < 2; hl++) {                                              \
                uint4 q = blk[1 + 2 * j + hl];                                                                 \
                float W[32];                                                                                   \
                Q4K_W(W, h, q, j)                                                                              \
                uint base = u * 256 + j * 64 + hl * 16;                                                        \
                MM_ACC(W, base, base + 32)                                                                     \
            }                                                                                                  \
        }                                                                                                      \
    }                                                                                                          \
    MM_TAIL

// Q6_K con blocchi da 224 byte: per metà (128 valori) e parte (16 colonne l), due passi da
// 32 valori: quarti 0 e 2 (ql basso/alto, qh bit 0-1/4-5), poi quarti 1 e 3 (bit 2-3/6-7).
#define MM_Q6K(WV)                                                                                             \
    MM_HEAD                                                                                                    \
    for (uint u = wv; u < nu; u += WV) {                                                                       \
        __global const uint4 *blk = w + (ulong)rr * rs + u * 14;                                               \
        uint4 sv = blk[12];                                                                                    \
        float d = half_lo(blk[13].x);                                                                          \
        _Pragma("unroll 1") for (uint hp = 0; hp < 4; hp++) {                                                  \
            uint hf = hp >> 1, part = hp & 1;                                                                  \
            uint4 qh = blk[8 + hp];                                                                            \
            _Pragma("unroll 1") for (uint st = 0; st < 2; st++) {                                              \
                uint4 ql = blk[hf * 4 + 2 * st + part];                                                        \
                float W[32];                                                                                   \
                Q6K_W(W, sv, d, ql, qh, hf, part, st)                                                          \
                uint base = u * 256 + hf * 128 + st * 32 + part * 16;                                          \
                MM_ACC(W, base, base + 64)                                                                     \
            }                                                                                                  \
        }                                                                                                      \
    }                                                                                                          \
    MM_TAIL

// Q8_0 riordinata (int8 per righe, scale f32 ogni 32 valori).
#define MM_Q8(WV)                                                                                              \
    MM_HEAD                                                                                                    \
    __global const uint4 *rq = qs + (ulong)rr * rs;                                                            \
    __global const float *rsc = sc + (ulong)rr * ss;                                                           \
    for (uint u = wv; u < nu; u += WV) {                                                                       \
        _Pragma("unroll 1") for (uint j = 0; j < 8; j++) {                                                     \
            uint4 q0 = rq[u * 16 + 2 * j], q1 = rq[u * 16 + 2 * j + 1];                                        \
            float s = rsc[u * 8 + j];                                                                          \
            uint qa[4] = {q0.x, q0.y, q0.z, q0.w}, qb[4] = {q1.x, q1.y, q1.z, q1.w};                           \
            float W[32];                                                                                       \
            _Pragma("unroll") for (uint k = 0; k < 4; k++) {                                                   \
                _Pragma("unroll") for (uint e = 0; e < 4; e++) {                                               \
                    W[4 * k + e] = s * (float)(char)(qa[k] >> (8 * e));                                        \
                    W[16 + 4 * k + e] = s * (float)(char)(qb[k] >> (8 * e));                                   \
                }                                                                                              \
            }                                                                                                  \
            uint base = u * 256 + j * 32;                                                                      \
            MM_ACC(W, base, base + 16)                                                                         \
        }                                                                                                      \
    }                                                                                                          \
    MM_TAIL

// F16 (righe di half).
#define MM_F16(WV)                                                                                             \
    MM_HEAD                                                                                                    \
    __global const uint4 *rw = w + (ulong)rr * rs;                                                             \
    for (uint u = wv; u < nu; u += WV) {                                                                       \
        _Pragma("unroll 1") for (uint j = 0; j < 8; j++) {                                                     \
            float W[32];                                                                                       \
            _Pragma("unroll") for (uint k = 0; k < 4; k++) {                                                   \
                uint4 hq = rw[u * 32 + 4 * j + k];                                                             \
                W[8 * k] = half_lo(hq.x);                                                                      \
                W[8 * k + 1] = half_hi(hq.x);                                                                  \
                W[8 * k + 2] = half_lo(hq.y);                                                                  \
                W[8 * k + 3] = half_hi(hq.y);                                                                  \
                W[8 * k + 4] = half_lo(hq.z);                                                                  \
                W[8 * k + 5] = half_hi(hq.z);                                                                  \
                W[8 * k + 6] = half_lo(hq.w);                                                                  \
                W[8 * k + 7] = half_hi(hq.w);                                                                  \
            }                                                                                                  \
            uint base = u * 256 + j * 32;                                                                      \
            MM_ACC(W, base, base + 16)                                                                         \
        }                                                                                                      \
    }                                                                                                          \
    MM_TAIL

MM_KERNEL(matmul_q4_k_b, MM_Q4K, 4, __global const uint4 *w)
MM_KERNEL(matmul_q4_k_b8, MM_Q4K, 8, __global const uint4 *w)
MM_KERNEL(matmul_q6_k_b, MM_Q6K, 4, __global const uint4 *w)
MM_KERNEL(matmul_q6_k_b8, MM_Q6K, 8, __global const uint4 *w)
MM_KERNEL(matmul_q8_0r_b, MM_Q8, 4, __global const uint4 *qs, __global const float *sc)
MM_KERNEL(matmul_q8_0r_b8, MM_Q8, 8, __global const uint4 *qs, __global const float *sc)
MM_KERNEL(matmul_f16_b, MM_F16, 4, __global const uint4 *w)
MM_KERNEL(matmul_f16_b8, MM_F16, 8, __global const uint4 *w)
