#!/usr/bin/env bash
# Compila i programmi dell'inferenza per la GPU NVIDIA con NAK di Mesa:
# kernel/src/gpu/nvidia/inferenza.comp, un programma per -DPROG_<NOME>, più il
# prodotto Q8_0 (matvec_q8.comp), la lettura della banda e la prova. I .bin e i .qmd
# vanno committati. Qwen4 ha i suoi programmi in qwen4.comp.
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
for prog in attn_rope attn_combine rms_scale logit_cap swiglu add inc embed_q8 embed_q4k embed_q6k quant_q8k swiglu_q8k add_rmsnorm_q8k attn_combine_q8k matvec_q4k_q8 matvec_q6k_q8; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def" nak "$dir/inferenza.comp" "$out/$prog"
done

# Attenzione (con norma e RoPE di Q e K) con head_dim costante: 128 e 64; per le altre
# dimensioni "attn_rope" generico.
for hd in 128 64; do
    NAK_DEFINES="-DPROG_ATTN_ROPE -DHEAD_DIM=$hd" nak "$dir/inferenza.comp" "$out/attn_rope_h$hd"
    # Cache KV a 8 bit (contesti lunghi).
    NAK_DEFINES="-DPROG_ATTN_ROPE -DHEAD_DIM=$hd -DKV8" nak "$dir/inferenza.comp" "$out/attn_rope_h${hd}_kv8"
done
NAK_DEFINES="-DPROG_ATTN_ROPE -DKV8" nak "$dir/inferenza.comp" "$out/attn_rope_kv8"
# Attenzione di un token con le 16 teste di Q di una testa KV in un gruppo (K e V letti una
# volta per tutte: Muse-Glimmer).
NAK_DEFINES="-DPROG_ATTN_GQA -DGQA=16" nak "$dir/inferenza.comp" "$out/attn_gqa16_h128"
NAK_DEFINES="-DPROG_ATTN_GQA -DGQA=16 -DKV8" nak "$dir/inferenza.comp" "$out/attn_gqa16_h128_kv8"
# La stessa con le unità tensoriali (gruppi da 4 warp).
NAK_DEFINES="-DPROG_ATTN_GQA_TC -DWG=128" nak "$dir/inferenza.comp" "$out/attn_gqa16tc_h128"
NAK_DEFINES="-DPROG_ATTN_GQA_TC -DWG=128 -DKV8" nak "$dir/inferenza.comp" "$out/attn_gqa16tc_h128_kv8"
# Prodotto F16 in f32 (4 righe per thread).
NAK_DEFINES="-DPROG_MATVEC_F16 -DROWS=4" nak "$dir/inferenza.comp" "$out/matvec_f16"
for u in 1 2 4; do
    NAK_DEFINES="-DUNROLL=$u" nak "$dir/matvec_q8.comp" "$out/matvec_q8_u$u"
done

# Domanda a blocchi (-DBATCH: un token per gl_WorkGroupID.y), con il suffisso _b; prodotti
# nei formati K a piastrelle di 8 token (matmul_*).
for prog in embed_q8 embed_q4k embed_q6k add_rmsnorm_q8k swiglu_q8k swiglu attn_combine_q8k attn_combine add qk_rope attn_part rms_scale; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def -DBATCH" nak "$dir/inferenza.comp" "$out/${prog}_b"
done
for hd in 128 64; do
    NAK_DEFINES="-DPROG_ATTN_PART -DBATCH -DHEAD_DIM=$hd" nak "$dir/inferenza.comp" "$out/attn_part_b_h$hd"
    NAK_DEFINES="-DPROG_ATTN_PART -DBATCH -DHEAD_DIM=$hd -DKV8" nak "$dir/inferenza.comp" "$out/attn_part_b_h${hd}_kv8"
done
# Cache KV a 8 bit nella domanda a blocchi.
NAK_DEFINES="-DPROG_ATTN_PART -DBATCH -DKV8" nak "$dir/inferenza.comp" "$out/attn_part_b_kv8"
# Attenzione a piastrelle della domanda a blocchi: K e V letti una volta per 32 domande.
# (Il programma va anche con HEAD_DIM=64, ma nessun modello provato lo usa.)
NAK_DEFINES="-DPROG_ATTN_FLASH -DBATCH -DHEAD_DIM=128" nak "$dir/inferenza.comp" "$out/attn_flash_b_h128"
NAK_DEFINES="-DPROG_ATTN_FLASH -DBATCH -DHEAD_DIM=128 -DKV8" nak "$dir/inferenza.comp" "$out/attn_flash_b_h128_kv8"
# La stessa attenzione con le unità tensoriali (matrici cooperative): 16 domande per warp,
# gruppi da 128 thread (64 domande) o da 256 (128 domande).
NAK_DEFINES="-DPROG_ATTN_TC -DBATCH -DWG=128" nak "$dir/inferenza.comp" "$out/attn_tc_b_h128"
NAK_DEFINES="-DPROG_ATTN_TC -DBATCH -DWG=128 -DKV8" nak "$dir/inferenza.comp" "$out/attn_tc_b_h128_kv8"
NAK_DEFINES="-DPROG_ATTN_TC -DBATCH -DWG=256" nak "$dir/inferenza.comp" "$out/attn_tc_b_h128_w256"
NAK_DEFINES="-DPROG_ATTN_TC -DBATCH -DWG=256 -DKV8" nak "$dir/inferenza.comp" "$out/attn_tc_b_h128_kv8_w256"
NAK_DEFINES="-DPROG_QK_ROPE -DBATCH -DKV8" nak "$dir/inferenza.comp" "$out/qk_rope_b_kv8"
# Prodotti Q4_K della domanda a blocchi con le unità tensoriali intere (IMMA).
# Gruppi da 4 warp (64 righe): 16 token per gruppo, 32 (pesi letti una volta) per le
# matrici con molte righe. TC8: matrici int8 (sotto-blocchi da 32; Q6_K gruppi da 16 con le
# mma int8 m16n8k16), TC16: f16 (gruppi da 16).
for f in "TC8 q4k Q4K" "TC8 q5k Q5K" "TC8 iq4xs IQ4XS" "TC8 q8 Q8" "TC8 q6k Q6K" "TC16 q2k Q2K" "TC16 q3k Q3K"; do
    set -- $f
    NAK_DEFINES="-DPROG_MATMUL_$1 -DFMT_$3 -DWG=128" nak "$dir/inferenza.comp" "$out/matmul_$2_tc"
    NAK_DEFINES="-DPROG_MATMUL_$1 -DFMT_$3 -DWG=128 -DTT=32u" nak "$dir/inferenza.comp" "$out/matmul_$2_tc_t32"
done
# Gruppi da 128 thread: con ~170 registri per thread ne entrano 3 per SM (12 warp).
for prog in matmul_q4k_q8 matmul_q6k_q8; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def -DWG=128" nak "$dir/inferenza.comp" "$out/$prog"
done
NAK_DEFINES="-DPROG_MATVEC_F16 -DROWS=4 -DBATCH" nak "$dir/inferenza.comp" "$out/matvec_f16_b"
NAK_DEFINES="-DUNROLL=2 -DBATCH" nak "$dir/matvec_q8.comp" "$out/matvec_q8_b"
# Qwen4-35B-A3B (qwen4exp): gpu/nvidia/qwen4.comp; varianti _f32 con i pesi in f32 (dal BF16).
for prog in q4_embed hc_down hc_prep_b hc_up matvec_f32 gdn_step gdn_ring_b qsa_prep qsa_score qsa_attn qsa_combine moe_route matvec_q4k_sel moe_down ple_mix; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def" nak "$dir/qwen4.comp" "$out/$prog"
done
for prog in hc_down hc_up; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def -DWF32" nak "$dir/qwen4.comp" "$out/${prog}_f32"
done
NAK_DEFINES="-DPROG_QSA_SELECT -DWG=1024" nak "$dir/qwen4.comp" "$out/qsa_select"
# Formati Q2_K, Q3_K, IQ4_XS, Q5_K (kformati.glsl): prodotto dei modelli densi, esperti di Qwen4.
for f in q2k q3k iq4xs q5k; do
    F=$(tr '[:lower:]' '[:upper:]' <<<"$f")
    NAK_DEFINES="-DPROG_MATVEC_KX_Q8 -DFMT_$F" nak "$dir/inferenza.comp" "$out/matvec_${f}_q8"
    NAK_DEFINES="-DPROG_MATVEC_KX_SEL -DFMT_$F" nak "$dir/qwen4.comp" "$out/matvec_${f}_sel"
    NAK_DEFINES="-DPROG_MOE_DOWN_KX -DFMT_$F" nak "$dir/qwen4.comp" "$out/moe_down_${f}"
done
# Domanda a blocchi di Qwen4, esperti raggruppati: scelta per tutti i token, gruppi per
# esperto, gate/up e down letti una volta per blocco (un programma per formato), uscita.
NAK_DEFINES="-DPROG_MOE_ROUTE -DBATCH" nak "$dir/qwen4.comp" "$out/moe_route_b"
# Lettura HC, DeltaNet e preparazione QSA della domanda a blocchi.
for prog in hc_up_b gdn_scan_b gdn_out_b; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def" nak "$dir/qwen4.comp" "$out/$prog"
done
NAK_DEFINES="-DPROG_GDN_PREP_B -DWG=128" nak "$dir/qwen4.comp" "$out/gdn_prep_b"
NAK_DEFINES="-DPROG_QSA_PREP -DBATCH" nak "$dir/qwen4.comp" "$out/qsa_prep_b"
NAK_DEFINES="-DPROG_QSA_TAIL_B -DWG=128" nak "$dir/qwen4.comp" "$out/qsa_tail_b"
for prog in moe_group_b moe_fin_b moe_sel_b_q4k moe_down_b_q4k; do
    def=$(tr '[:lower:]' '[:upper:]' <<<"$prog")
    NAK_DEFINES="-DPROG_$def" nak "$dir/qwen4.comp" "$out/$prog"
done
for f in q2k q3k iq4xs q5k; do
    F=$(tr '[:lower:]' '[:upper:]' <<<"$f")
    NAK_DEFINES="-DPROG_MOE_SEL_B -DFMT_$F" nak "$dir/qwen4.comp" "$out/moe_sel_b_${f}"
    NAK_DEFINES="-DPROG_MOE_DOWN_B -DFMT_$F" nak "$dir/qwen4.comp" "$out/moe_down_b_${f}"
done
# Moduli visivi (mmproj): gpu/nvidia/visione.comp.
for f in f32 bf16 f16 q41 q80; do
    F=$(echo "$f" | tr a-z A-Z)
    NAK_DEFINES="-DPROG_V_GEMM -DW$F" nak "$dir/visione.comp" "$out/v_gemm_$f"
done
for prog in v_ln v_rope v_softmax v_gather; do
    def=$(echo "$prog" | tr a-z A-Z)
    NAK_DEFINES="-DPROG_$def" nak "$dir/visione.comp" "$out/$prog"
done
for p in leggi prova; do
    nak "$dir/$p.comp" "$out/$p"
done
