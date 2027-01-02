#!/usr/bin/env bash
# Driver GPU AMD (Polaris) di all.llm, comandato dalla rete passo per passo.
#
# Uso: tools/gpu-amd.sh http://IP firmware   invia i firmware AMD (da /lib/firmware/amdgpu,
#                                            pacchetto linux-firmware: restano fuori da git)
#      tools/gpu-amd.sh http://IP smc        avvia il firmware dello SMC
#      tools/gpu-amd.sh http://IP carica     fa caricare allo SMC i firmware di RLC, CP, MEC, SDMA
#      tools/gpu-amd.sh http://IP calcolo    prima coda di calcolo: un programma che scrive in VRAM
#      tools/gpu-amd.sh http://IP tabelle|clock|clock-memoria|misura   livelli del VBIOS, clock massimi, misure
#      tools/gpu-amd.sh http://IP ventola    la ventola segue la temperatura (lo fa anche clock)
#      tools/gpu-amd.sh http://IP carico     60 s di calcolo continuo: temperatura e ventola ogni 10 s
#      tools/gpu-amd.sh http://IP sistema    la GPU legge e scrive la RAM di sistema (apertura AGP), banda PCIe
#      tools/gpu-amd.sh http://IP matvec     prodotto matrice x vettore Q8_0 4096x4096 sulla GPU, confronto con la CPU
#      tools/gpu-amd.sh http://IP matvec-k   prodotti Q4_K e Q6_K su matrici casuali, confronto con la CPU e banda
#      tools/gpu-amd.sh http://IP matmul-b   prodotti a blocchi di 32 token (domanda a blocchi): confronto con la CPU, tempo e TFLOPS
#      tools/gpu-amd.sh http://IP attn-b     attenzione a blocchi di 32 token a 256, 1024 e 4096 posizioni: confronto con la CPU e tempo
#      tools/gpu-amd.sh http://IP gqa-0|gqa-1  attenzione di un token per testa di Q (attn_part) / per testa KV (attn_gqa, predefinita), dal prossimo caricamento
#      tools/gpu-amd.sh http://IP gqa-posti-N  posti per testa KV di attn_gqa (0 = predefinito), dal prossimo caricamento
#      tools/gpu-amd.sh http://IP attenzione attenzione in due passi su dati casuali, confronto con la CPU
#      tools/gpu-amd.sh http://IP modello    modello caricato anche sulla GPU: logit e generazione confrontati con la CPU
#      tools/gpu-amd.sh http://IP strati-N   al massimo N strati sulla GPU dal prossimo caricamento (0 = in base alla VRAM)
#      tools/gpu-amd.sh http://IP schede-N   al massimo N schede per l'inferenza dal prossimo caricamento (0 = tutte)
#      tools/gpu-amd.sh http://IP scheda-N   i passi successivi lavorano sulla scheda N (0 = la prima)
#      tools/gpu-amd.sh http://IP attiva     attiva nel comando PCI la scheda scelta (decodifica e bus mastering) e ne legge lo stato
#      tools/gpu-amd.sh http://IP post      inizializza la scheda scelta con la tabella ATOM ASIC_Init del suo VBIOS
#      tools/gpu-amd.sh http://IP hdp|golden|mc|vm   passi come Linux: registri surface dell'HDP, golden registers,
#                                            microcodice della memoria (polaris10_mc.bin), cache L2 della memoria virtuale
#      tools/gpu-amd.sh http://IP flat|riduci   prove di diagnosi (istruzioni flat, riduzioni LDS/ds_bpermute)
#      tools/gpu-amd.sh http://IP salva      firmware sull'SSD: all'avvio la GPU si prepara da sola
#                                            (succede da solo dopo "firmware" su un PC installato)
#      tools/gpu-amd.sh http://IP dimentica  toglie i firmware dall'SSD (niente avvio automatico)
#      tools/gpu-amd.sh http://IP vram       prova della VRAM raggiungibile dalla CPU (16–256 MiB)
#      tools/gpu-amd.sh http://IP grafica    avvia l'anello grafico con lo stato iniziale (clear state) come Linux
#      tools/gpu-amd.sh http://IP registri   fotografia dei registri (confronto con Linux) in build/remoto/amd-registri.txt
#      tools/gpu-amd.sh http://IP stato      rapporto del driver
#
# Le richieste sono firmate con la chiave degli aggiornamenti (come aggiorna-ssd.sh).
set -euo pipefail

api="${1:?uso: gpu-amd.sh http://IP firmware|smc|carica|stato}"
cmd="${2:?indica firmware, smc, carica o stato}"
source "$(dirname "$0")/accesso.sh"
allm_setup "$api"
api="$ALLM_API"
key_file="${ALLM_CHIAVE:-$HOME/.config/all.llm/chiave-aggiornamenti}"
port="${ALLM_SERVE_PORT:-18000}"
src="${ALLM_FIRMWARE_DIR:-/lib/firmware/amdgpu}"
files=(polaris10_k_smc.bin polaris10_smc_sk.bin polaris10_rlc.bin polaris10_ce_2.bin polaris10_pfp_2.bin
       polaris10_me_2.bin polaris10_mec_2.bin polaris10_sdma.bin polaris10_sdma1.bin polaris10_mc.bin)

nonce() { acurl -sf --max-time 5 "$api/api/sistema" | python3 -c "import json,sys; print(json.load(sys.stdin)['nonce'])"; }
firma() {
    python3 -c 'import hmac,hashlib,sys; print(hmac.new(bytes.fromhex(open(sys.argv[1]).read().strip()), sys.argv[2].encode(), hashlib.sha256).hexdigest())' \
        "$key_file" "$1"
}
rapporto() { acurl -sf --max-time 5 "$api/api/gpu"; }

case "$cmd" in
stato)
    rapporto
    ;;
firmware)
    dir=build/firmware
    mkdir -p "$dir"
    shas=()
    for f in "${files[@]}"; do
        if [ -f "$src/$f.zst" ]; then zstd -qdcf "$src/$f.zst" > "$dir/$f"; else cp "$src/$f" "$dir/$f"; fi
        shas+=("$(sha256sum "$dir/$f" | cut -d' ' -f1)")
    done
    host_ip="${api#*://}"; host_ip="${host_ip%%[:/]*}"
    bind="${ALLM_SERVE_BIND:-$(ip -4 route get "$host_ip" | sed -n 's/.* src \([0-9.]*\).*/\1/p')}"
    url="http://${ALLM_SERVE_HOST:-$bind}:$port/"
    python3 -m http.server "$port" --bind "$bind" --directory "$dir" >/dev/null 2>&1 &
    web=$!
    trap 'kill $web 2>/dev/null || true' EXIT
    sleep 1
    list=""
    for i in "${!files[@]}"; do list="${list:+$list,}${files[$i]}:${shas[$i]}"; done
    f=$(firma "gpu-firmware|$url|$list|$(nonce)")
    body=$(python3 -c 'import json,sys; n=sys.argv[3].split(","); print(json.dumps({"url":sys.argv[1],"firma":sys.argv[2],"file":[x.split(":")[0] for x in n],"sha256":[x.split(":")[1] for x in n]}))' "$url" "$f" "$list")
    r=$(acurl -s --max-time 10 -X POST -d "$body" "$api/api/gpu/firmware")
    grep -q '"ok":true' <<<"$r" || { echo "Rifiutato: $r" >&2; exit 1; }
    for _ in $(seq 1 60); do
        got=$(rapporto | sed -n 's/^firmware: //p')
        n=0; for f in "${files[@]}"; do grep -q "$f" <<<"$got" && n=$((n + 1)); done
        [ "$n" -eq "${#files[@]}" ] && break
        sleep 0.5
    done
    echo "Firmware in all.llm: $got"
    ;;
smc|carica|calcolo|tabelle|misura|clock|clock-memoria|ventola|carico|sistema|flat|matvec|matvec-k|matmul-b|attn-b|attenzione|riduci|modello|modello-bias|salva|dimentica|vram|sporca|vram-campioni|orologi|scratch-cp|registri|grafica|kiq|strati-*|schede-*|scheda-*|gqa-0|gqa-1|gqa-posti-*|sovrapponi-0|sovrapponi-1|staffetta-0|staffetta-1|riposo|riposo-*|sveglia|consumo|attiva|post|golden|hdp|mc|vm|cg-leggi|cg-voto|cg)
    before=$(rapporto | grep -c "^passo " || true)
    f=$(firma "gpu-passo|$cmd|$(nonce)")
    # La risposta arriva quando il ciclo principale riparte, cioè anche a passo finito.
    r=$(acurl -s --max-time 120 -X POST -d "{\"passo\":\"$cmd\",\"firma\":\"$f\"}" "$api/api/gpu/passo")
    grep -q '"ok":true' <<<"$r" || { echo "Rifiutato: $r" >&2; exit 1; }
    attese=40; case "$cmd" in carico|modello|modello-bias|vram|post) attese=360 ;; esac
    for _ in $(seq 1 "$attese"); do
        out=$(rapporto) || { sleep 0.5; continue; }
        [ "$(grep -c "^passo " <<<"$out" || true)" -gt "$before" ] && break
        sleep 0.5
    done
    grep "^passo " <<<"$out" | tail -1
    if [ "$cmd" = registri ]; then
        mkdir -p build/remoto
        acurl -sf --max-time 10 "$api/api/gpu/registri" > build/remoto/amd-registri.txt
        echo "Registri salvati in build/remoto/amd-registri.txt ($(wc -l < build/remoto/amd-registri.txt) righe)"
    fi
    ;;
*)
    echo "comando sconosciuto: $cmd" >&2
    exit 2
    ;;
esac
