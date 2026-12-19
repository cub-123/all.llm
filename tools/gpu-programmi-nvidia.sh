#!/usr/bin/env bash
# Compila i programmi dell'inferenza per la GPU NVIDIA con NAK di Mesa:
# kernel/src/gpu/nvidia/inferenza.comp, un programma per -DPROG_<NOME>, più il
# prodotto Q8_0 (matvec_q8.comp), la lettura della banda e la prova. I .bin e i .qmd
# vanno committati.
#
# Uso: tools/gpu-programmi-nvidia.sh [sm]   (120 = Blackwell GB20x, in gpu/nvidia/;
#                                            89 = Ada AD10x, in gpu/nvidia/sm89/)
set -euo pipefail
cd "$(dirname "$0")/.."
sm="${1:-120}"
dir=kernel/src/gpu/nvidia
out=$dir
if [ "$sm" != 120 ]; then
    out=$dir/sm$sm
    mkdir -p "$out"
fi
nak() { tools/nak-compila.sh "$1" "$2" "$sm"; }
for prog in attn_rope attn_combine swiglu add inc embed_q8 embed_q4k embed_q6k quant_q8k swiglu_q8k add_rmsnorm_q8k attn_combine_q8k matvec_q4k_q8 matvec_q6k_q8; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def" nak "$dir/inferenza.comp" "$out/$prog"
done

# Attenzione (con norma e RoPE di Q e K) con head_dim costante: 128 e 64; per le altre
# dimensioni "attn_rope" generico.
for hd in 128 64; do
    NAK_DEFINES="-DPROG_ATTN_ROPE -DHEAD_DIM=$hd" nak "$dir/inferenza.comp" "$out/attn_rope_h$hd"
done
# Prodotto F16 in f32 (4 righe per thread).
NAK_DEFINES="-DPROG_MATVEC_F16 -DROWS=4" nak "$dir/inferenza.comp" "$out/matvec_f16"
for u in 1 2 4; do
    NAK_DEFINES="-DUNROLL=$u" nak "$dir/matvec_q8.comp" "$out/matvec_q8_u$u"
done

# Domanda a blocchi (-DBATCH: un token per gl_WorkGroupID.y), con il suffisso _b; prodotti
# nei formati K a piastrelle di 8 token (matmul_*).
for prog in embed_q8 embed_q4k embed_q6k add_rmsnorm_q8k swiglu_q8k swiglu attn_combine_q8k attn_combine add qk_rope attn_part; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def -DBATCH" nak "$dir/inferenza.comp" "$out/${prog}_b"
done
for hd in 128 64; do
    NAK_DEFINES="-DPROG_ATTN_PART -DBATCH -DHEAD_DIM=$hd" nak "$dir/inferenza.comp" "$out/attn_part_b_h$hd"
done
# Gruppi da 128 thread: con ~170 registri per thread ne entrano 3 per SM (12 warp).
for prog in matmul_q4k_q8 matmul_q6k_q8; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def -DWG=128" nak "$dir/inferenza.comp" "$out/$prog"
done
NAK_DEFINES="-DPROG_MATVEC_F16 -DROWS=4 -DBATCH" nak "$dir/inferenza.comp" "$out/matvec_f16_b"
NAK_DEFINES="-DUNROLL=2 -DBATCH" nak "$dir/matvec_q8.comp" "$out/matvec_q8_b"
for p in leggi prova; do
    nak "$dir/$p.comp" "$out/$p"
done
