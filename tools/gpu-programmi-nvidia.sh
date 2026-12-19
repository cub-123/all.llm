#!/usr/bin/env bash
# Compila i programmi dell'inferenza per la GPU NVIDIA (SM 12.0) con NAK di Mesa:
# kernel/src/gpu/nvidia/inferenza.comp, un programma per -DPROG_<NOME>, più il
# prodotto Q8_0 (matvec_q8.comp, UNROLL=2). I .bin e i .qmd vanno committati.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=kernel/src/gpu/nvidia
for prog in rmsnorm qk_rope attn_part attn_combine swiglu add embed_q8 embed_q4k embed_q6k matvec_q4k matvec_q6k matvec_f16; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def" tools/nak-compila.sh "$dir/inferenza.comp" "$dir/$prog"
done
for u in 1 2 4; do
    NAK_DEFINES="-DUNROLL=$u" tools/nak-compila.sh "$dir/matvec_q8.comp" "$dir/matvec_q8_u$u"
done
