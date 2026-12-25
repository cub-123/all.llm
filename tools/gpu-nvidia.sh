#!/usr/bin/env bash
# Driver GPU NVIDIA a tappe (Blackwell GB20x; Ada AD10x in corso): firmware e passi.
#
# Uso: tools/gpu-nvidia.sh http://IP firmware   fa scaricare ad all.llm i firmware GSP 570.144
#                                               (da /lib/firmware/nvidia, pacchetto linux-firmware:
#                                               restano fuori da git) e li controlla
#      tools/gpu-nvidia.sh http://IP PASSO      esegue un passo del driver (vedi nvidia::STEP_NAMES)
#      tools/gpu-nvidia.sh http://IP stato      rapporto del driver
#
# I firmware arrivano come i modelli (POST /api/scarica), dal server HTTP temporaneo
# di questo PC; li verifica la GPU stessa (firme NVIDIA).
set -euo pipefail

api="${1:?uso: gpu-nvidia.sh http://IP firmware|PASSO|stato}"
cmd="${2:?indica firmware, un passo o stato}"
source "$(dirname "$0")/accesso.sh"
allm_setup "$api"
api="$ALLM_API"
# Chip: dal rapporto di all.llm ("Chip AD102 ..."), oppure ALLM_NVIDIA_CHIP.
chip="${ALLM_NVIDIA_CHIP:-}"
if [ -z "$chip" ]; then
    rapporto=$(acurl -sf --max-time 10 "$api/api/nvidia" || true)
    chip=$(printf '%s\n' "$rapporto" | sed -n 's/.*[Cc]hip \([A-Z][A-Z]*[0-9][0-9]*\) .*/\1/p' | head -1 | tr 'A-Z' 'a-z')
    chip="${chip:-gb203}"
fi
ver="570.144"
src="${ALLM_FIRMWARE_DIR:-/lib/firmware/nvidia}"

passi() { acurl -sf --max-time 10 "$api/api/nvidia" | grep -c '^passo ' || true; }

# Esegue un passo e aspetta la sua riga nel rapporto.
passo() {
    local prima ora
    prima=$(passi)
    # La risposta arriva quando il ciclo principale riparte, cioè anche a passo finito.
    acurl -sf --max-time 900 -X POST --data "$1" "$api/api/nvidia/passo" >/dev/null ||
        { echo "passo $1: richiesta rifiutata"; return 1; }
    for _ in $(seq 1 "${ALLM_NVIDIA_ATTESA:-120}"); do
        ora=$(passi)
        if [ "${ora:-0}" -gt "${prima:-0}" ]; then
            acurl -sf --max-time 10 "$api/api/nvidia" | grep '^passo ' | tail -1
            return 0
        fi
        sleep 1
    done
    echo "passo $1: nessun esito entro il tempo di attesa"
    return 1
}

case "$cmd" in
firmware)
    tmp=$(mktemp -d)
    trap 'kill "${web:-}" 2>/dev/null || true; rm -rf "$tmp"' EXIT
    # Blackwell: l'FSP avvia il GSP (fmc). Da Turing ad Ada: il booter sul SEC2.
    case "$chip" in
    gb*|gh*) nomi="fmc bootloader gsp" ;;
    *) nomi="booter_load booter_unload bootloader scrubber gsp" ;;
    esac
    file=""
    for f in $nomi; do
        [ -e "$src/$chip/gsp/$f-$ver.bin.zst" ] || continue
        zstd -dqf "$(readlink -f "$src/$chip/gsp/$f-$ver.bin.zst")" -o "$tmp/$f-$ver.bin"
        file="$file $f-$ver.bin"
    done
    echo "Firmware per $chip:$file"
    host="${api#*://}"
    host="${host%%[:/]*}"
    myip=$(ip -4 route get "$host" | sed -n 's/.* src \([0-9.]*\).*/\1/p')
    python3 -m http.server 18001 --bind "$myip" --directory "$tmp" >/dev/null 2>&1 &
    web=$!
    sleep 1
    for f in $file; do
        acurl -sf --max-time 5 -X POST --data "http://$myip:18001/$f" "$api/api/scarica" >/dev/null ||
            { echo "$f: download rifiutato (file già presente?)"; continue; }
        stato=""
        for _ in $(seq 1 240); do
            stato=$(acurl -sf --max-time 5 "$api/api/stato" | python3 -c "
import json, sys
d = json.load(sys.stdin)['download']
print(d['stato'] if d and d['url'].endswith('/$f') else '')" 2>/dev/null || true)
            [ "$stato" = "completato" ] || [ "$stato" = "fallito" ] && break
            sleep 0.5
        done
        echo "$f: ${stato:-nessuna risposta}"
    done
    passo firmware
    ;;
stato)
    acurl -sf --max-time 10 "$api/api/nvidia"
    ;;
*)
    passo "$cmd"
    ;;
esac
