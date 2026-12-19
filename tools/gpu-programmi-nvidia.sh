#!/usr/bin/env bash
# Compila i programmi dell'inferenza per la GPU NVIDIA (SM 12.0) con NAK di Mesa:
# kernel/src/gpu/nvidia/inferenza.comp, un programma per -DPROG_<NOME>, più il
# prodotto Q8_0 (matvec_q8.comp, UNROLL=2). I .bin e i .qmd vanno committati.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=kernel/src/gpu/nvidia
for prog in attn_rope attn_combine swiglu add inc embed_q8 embed_q4k embed_q6k quant_q8k swiglu_q8k add_rmsnorm_q8k attn_combine_q8k matvec_q4k_q8 matvec_q6k_q8; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def" tools/nak-compila.sh "$dir/inferenza.comp" "$dir/$prog"
done

# Attenzione (con norma e RoPE di Q e K) con head_dim costante: 128 e 64; per le altre
# dimensioni "attn_rope" generico.
for hd in 128 64; do
    NAK_DEFINES="-DPROG_ATTN_ROPE -DHEAD_DIM=$hd" tools/nak-compila.sh "$dir/inferenza.comp" "$dir/attn_rope_h$hd"
done
# Prodotto F16 in f32 (4 righe per thread).
NAK_DEFINES="-DPROG_MATVEC_F16 -DROWS=4" tools/nak-compila.sh "$dir/inferenza.comp" "$dir/matvec_f16"
for u in 1 2 4; do
    NAK_DEFINES="-DUNROLL=$u" tools/nak-compila.sh "$dir/matvec_q8.comp" "$dir/matvec_q8_u$u"
done
