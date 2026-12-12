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

// Attenzione per un token: un gruppo per testa di Q. punteggi in att (n_head x ctx).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void attention(__global const float *q, __global const half *kc, __global const half *vc,
                        __global float *att, __global float *out, __global const uint *p,
                        uint n_head, uint n_head_kv, uint head_dim, uint ctx, float scale) {
    __local float tmp[4];
    uint h = GRP;
    uint pos = p[0];
    uint kvh = h / (n_head / n_head_kv);
    uint kv_dim = n_head_kv * head_dim;
    __global const float *qh = q + h * head_dim;
    __global float *a = att + (ulong)h * ctx;
    float m = -INFINITY;
    for (uint t = LID; t <= pos; t += 256) {
        __global const half *kh = kc + (ulong)t * kv_dim + kvh * head_dim;
        float s = 0.0f;
        for (uint d = 0; d < head_dim; d++) s += qh[d] * (float)kh[d];
        s *= scale;
        a[t] = s;
        m = fmax(m, s);
    }
    m = group_max(m, tmp);
    float sum = 0.0f;
    for (uint t = LID; t <= pos; t += 256) {
        float e = __builtin_expf(a[t] - m);
        a[t] = e;
        sum += e;
    }
    sum = group_sum(sum, tmp);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    float inv = 1.0f / sum;
    for (uint d = LID; d < head_dim; d += 256) {
        float o = 0.0f;
        for (uint t = 0; t <= pos; t++) o += a[t] * (float)vc[(ulong)t * kv_dim + kvh * head_dim + d];
        out[h * head_dim + d] = o * inv;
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
