#!/usr/bin/env bash
# Prova in QEMU dell'installazione sull'SSD e degli aggiornamenti dalla rete:
#  1) avvio dalla chiavetta di installazione, conferma con "S", copia sull'SSD;
#  2) avvio dal solo SSD (kernel di base);
#  3) aggiornamento di prova firmato: avvio una volta dal posto B, poi riavvio automatico;
#  4) di nuovo il kernel di base; 5) aggiornamento definitivo: avvio dal posto A;
#  6) una firma sbagliata viene rifiutata; firmware della GPU salvati sull'SSD e ritrovati;
#  archivio dei modelli: un file .gguf scaricato va sull'SSD, resta dopo i riavvii, si
#  elimina (con build/modelli/Qwen3-0.6B-Q8_0.gguf, se c'è, anche caricamento dall'SSD e chat).
#
# Per provare un modello grande: ALLM_SSD_MODELLO=build/modelli/x.gguf ALLM_SSD_GB=48
# ALLM_SSD_MEM=32G ALLM_SSD_CPUS=16 (disco, RAM e processori della macchina virtuale).
set -euo pipefail

build=build
efi="$build/allm.efi"
here="$(cd "$(dirname "$0")" && pwd)"
api="http://127.0.0.1:${ALLM_HTTP_PORT:-18080}"
web_port="${ALLM_WEB_PORT:-18000}"
piccolo="${ALLM_SSD_MODELLO:-$here/../build/modelli/Qwen3-0.6B-Q8_0.gguf}"
piccolo_nome=$(basename "$piccolo")
# Attese proporzionali al modello (almeno 2 minuti; 20 MB/s per scaricarlo e leggerlo).
attesa=$(( $( [ -f "$piccolo" ] && stat -L -c %s "$piccolo" || echo 0) / 20000000 + 120 ))

find_first() { for f in "$@"; do [ -f "$f" ] && { echo "$f"; return; }; done; }
ovmf_code=$(find_first /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd /usr/share/edk2/x64/OVMF_CODE.4m.fd /usr/share/qemu/edk2-x86_64-code.fd)
ovmf_vars=$(find_first /usr/share/OVMF/OVMF_VARS_4M.fd /usr/share/OVMF/OVMF_VARS.fd /usr/share/edk2/x64/OVMF_VARS.4m.fd /usr/share/qemu/edk2-i386-vars.fd)
if [ -w /dev/kvm ] && [ -z "${ALLM_NO_KVM:-}" ]; then accel=(-enable-kvm -cpu host); else accel=(-cpu max); fi

key="$build/ssd-chiave"
[ -f "$key" ] || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$key"
ALLM_INSTALLA=1 ALLM_CHIAVE="$key" "$here/mkimage.sh" "$efi" "$build/installa.img" >/dev/null
rm -f "$build/ssd.img"
truncate -s "${ALLM_SSD_GB:-4}G" "$build/ssd.img"
cp "$ovmf_vars" "$build/ssd-vars.fd"

qpid=""
mon="$build/ssd-monitor.sock"
boot() { # boot NOME [chiavetta]
    local stick=()
    [ "${2:-}" = chiavetta ] && stick=(-drive if=none,id=usbstick,format=raw,file="$build/installa.img"
        -device usb-storage,bus=xhci.0,drive=usbstick,bootindex=0)
    log="$build/ssd-$1.log"
    rm -f "$log" "$mon"
    # IOMMU Intel VT-d emulata (make test prova AMD-Vi): all.llm la attiva dopo i dischi.
    qemu-system-x86_64 -machine q35 -device intel-iommu,intremap=off -m "${ALLM_SSD_MEM:-4G}" -smp "${ALLM_SSD_CPUS:-4}" "${accel[@]}" \
        -drive if=pflash,format=raw,readonly=on,file="$ovmf_code" \
        -drive if=pflash,format=raw,file="$build/ssd-vars.fd" \
        -device qemu-xhci,id=xhci "${stick[@]}" \
        -drive if=none,id=nvme0,format=raw,file="$build/ssd.img" -device nvme,serial=allm-ssd,drive=nvme0 \
        -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${ALLM_HTTP_PORT:-18080}-:80" -device e1000e,netdev=net0 \
        -display none -serial file:"$log" -monitor "unix:$mon,server,nowait" -no-reboot &
    qpid=$!
}
# Uscita per un errore imprevisto (set -e): niente QEMU né server web lasciati accesi.
trap 'st=$?; if [ "$st" -ne 0 ]; then echo "PROVA SSD interrotta (uscita $st)" >&2; kill "${qpid:-}" "${web:-}" 2>/dev/null || true; fi' EXIT
fail() {
    echo "PROVA SSD FALLITA: $1" >&2
    [ -n "${log:-}" ] && sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r' | grep -v '^$' | tail -25 >&2
    kill "$qpid" 2>/dev/null || true
    exit 1
}
wait_log() { # wait_log REGEX SECONDI
    for _ in $(seq 1 $(($2 * 2))); do
        grep -qE "$1" "$log" 2>/dev/null && return 0
        grep -qE "ERRORE FATALE|ECCEZIONE CPU" "$log" 2>/dev/null && fail "errore durante l'avvio"
        sleep 0.5
    done
    fail "non compare '$1' entro $2 s"
}
wait_exit() { # QEMU termina al riavvio (-no-reboot)
    for _ in $(seq 1 $(($1 * 2))); do kill -0 "$qpid" 2>/dev/null || return 0; sleep 0.5; done
    fail "la macchina non si è riavviata entro $1 s"
}
key_press() { echo "sendkey $1" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true; }
aggiorna() { ALLM_CHIAVE="$key" ALLM_SERVE_BIND=127.0.0.1 ALLM_SERVE_HOST=10.0.2.2 ALLM_VERSIONE="$3" "$here/aggiorna-ssd.sh" "$api" "$1" "$2"; }

# 1) Installazione.
boot installa chiavetta
wait_log "Premi .*S.* per confermare" 60
key_press s
wait_log "Installazione completata|Installazione non riuscita" 120
grep -q "Installazione completata" "$log" || fail "installazione non riuscita"
key_press ret
wait_exit 30
echo "OK installazione: partizioni create, copia verificata, voce di avvio"

# 2) Avvio dal solo SSD.
boot base
wait_log "Rete configurata via DHCP" 60
grep -q "Kernel di base dell'SSD" "$log" || fail "non avviato dal kernel di base dell'SSD"
grep -q "Aggiornamenti dalla rete abilitati" "$log" || fail "partizione sistema o chiave non trovate dal driver NVMe"
echo "OK avvio dall'SSD: kernel di base, driver NVMe e partizione sistema"

# 6) Firma sbagliata (prima dell'aggiornamento: il numero monouso non cambia).
bad=$(curl -s --max-time 5 -X POST -d '{"firma":"00"}' "$api/api/sistema/riavvia")
grep -q "firma non valida" <<<"$bad" || fail "firma sbagliata non rifiutata: $bad"
echo "OK firma sbagliata rifiutata"

# 6b) Firmware della GPU ricevuti dalla rete e salvati sull'SSD (file finti: in QEMU non c'è la GPU).
fw="$build/ssd-firmware"
rm -rf "$fw"; mkdir -p "$fw"
for f in polaris10_k_smc.bin polaris10_smc_sk.bin polaris10_rlc.bin polaris10_ce_2.bin polaris10_pfp_2.bin \
         polaris10_me_2.bin polaris10_mec_2.bin polaris10_sdma.bin polaris10_sdma1.bin polaris10_mc.bin; do
    head -c $((RANDOM * 4 + 1000)) /dev/urandom > "$fw/$f"
done
ALLM_CHIAVE="$key" ALLM_SERVE_BIND=127.0.0.1 ALLM_SERVE_HOST=10.0.2.2 ALLM_FIRMWARE_DIR="$fw" \
    "$here/gpu-amd.sh" "$api" firmware >/dev/null || fail "invio dei firmware non riuscito"
wait_log "passo salva: 10 firmware salvati sull'SSD" 30
echo "OK firmware della GPU salvati sull'SSD"

# 3) Aggiornamento di prova.
aggiorna prova 30 "prova-qemu" || fail "aggiornamento di prova non riuscito"
wait_exit 30
boot prova
wait_log "Rete configurata via DHCP" 60
grep -q "Kernel avviato dal posto B (prova)" "$log" || fail "il kernel di prova non è partito dal posto B"
grep -q "Firmware salvati sull'SSD: 10" "$log" || fail "firmware della GPU non ritrovati sull'SSD dopo il riavvio"
wait_exit 60
echo "OK kernel di prova: avviato una volta dal posto B, poi riavvio automatico"

# 4) Di nuovo il kernel di base (il flag "prova" è stato tolto).
boot base2
wait_log "Rete configurata via DHCP" 60
grep -q "Kernel di base dell'SSD" "$log" || fail "dopo la prova non è tornato il kernel di base"
echo "OK dopo la prova torna il kernel di base"

# 5) Aggiornamento definitivo.
aggiorna definitivo 0 "definitivo-qemu" || fail "aggiornamento definitivo non riuscito"
wait_exit 30
boot definitivo
wait_log "Rete configurata via DHCP" 60
grep -q "Kernel avviato dal posto A (definitivo)" "$log" || fail "il kernel definitivo non è partito dal posto A"
s=$(curl -sf --max-time 5 "$api/api/sistema") || fail "API /api/sistema"
grep -q '"avviato_da":"A"' <<<"$s" || fail "stato del sistema inatteso: $s"
wait_log "contatore dei tentativi del posto A azzerato" 90
echo "OK kernel definitivo avviato dal posto A, avvio confermato"

# 5a) IOMMU Intel VT-d: attiva con le tabelle delle pagine, USB bloccato, e la prova della
# protezione (l'SSD legge un blocco verso una pagina di costanti del kernel: scrittura rifiutata).
curl -sf --max-time 5 -X POST "$api/api/iommu/prova" >/dev/null || fail "POST /api/iommu/prova rifiutata"
iomres=""
for _ in $(seq 1 20); do
    sleep 0.5
    iom=$(curl -sf --max-time 5 "$api/api/iommu") || continue
    iomres=$(python3 -I -c '
import json, sys
j = json.load(sys.stdin)
if not j["prova"]:
    sys.exit(0)
try:
    assert j["tipo"] == "Intel VT-d" and j["modo"] == "protetto" and j["tabelle"], j
    assert any(u["attiva"] for u in j["unita"]), j["unita"]
    blocked = {d["classe_id"][:4] for d in j["dispositivi"] if not d["dma"]}
    free = {d["classe_id"][:4] for d in j["dispositivi"] if d["dma"]}
    assert {"0200", "0108"} <= free and "0c03" in blocked, (free, blocked)
    assert j["prova"].startswith("ok:"), j["prova"]
    print("ok")
except Exception as e:
    print("errore:", repr(e)[:300])
' <<<"$iom")
    [ -n "$iomres" ] && break
done
[ "$iomres" = "ok" ] || fail "IOMMU Intel VT-d: ${iomres:-nessun esito della prova}"
echo "OK IOMMU Intel VT-d attiva, scrittura dell'SSD nel codice del kernel rifiutata"

# 5b) Archivio dei modelli: i file .gguf scaricati vanno sull'SSD.
arc="$build/ssd-archivio"
rm -rf "$arc"; mkdir -p "$arc"
head -c $((48 * 1024 * 1024 + 12345)) /dev/urandom > "$arc/prova-archivio.gguf"
arc_sha=$(sha256sum "$arc/prova-archivio.gguf" | cut -d' ' -f1)
modelli=(prova-archivio.gguf)
if [ -f "$piccolo" ]; then ln -s "$(realpath "$piccolo")" "$arc/$piccolo_nome"; modelli+=("$piccolo_nome"); fi
python3 -m http.server "$web_port" --bind 127.0.0.1 --directory "$arc" >/dev/null 2>&1 &
web=$!
for _ in $(seq 1 20); do curl -sf --max-time 1 -o /dev/null "http://127.0.0.1:$web_port/" && break; sleep 0.25; done
stato_file() { # stato_file NOME -> "ssd sha" oppure vuoto
    curl -sf --max-time 5 "$api/api/stato" | python3 -c "import json,sys
for f in json.load(sys.stdin)['file']:
    if f['nome']==sys.argv[1]: print(f['ssd'], f['sha256'])" "$1"
}
for m in "${modelli[@]}"; do
    curl -sf --max-time 5 -X POST --data "http://10.0.2.2:$web_port/$m" "$api/api/scarica" >/dev/null || { kill $web; fail "download di $m rifiutato"; }
    for _ in $(seq 1 $((attesa * 2))); do grep -q "Scaricato $m\|Download fallito" "$log" && break; sleep 0.5; done
    grep -q "Scaricato $m .*salvato sull'SSD" "$log" || { kill $web; fail "$m non salvato sull'SSD"; }
done
kill $web 2>/dev/null || true
got=$(stato_file prova-archivio.gguf)
[ "$got" = "True $arc_sha" ] || fail "stato del file nell'archivio: '$got'"
stato_json=$(curl -sf --max-time 5 "$api/api/stato" || true)
grep -q '"archivio":{"byte"' <<<"$stato_json" || fail "archivio assente da /api/stato"
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
echo "OK archivio: ${#modelli[@]} file scaricati e scritti sull'SSD (SHA-256 verificato)"

# 7) Eccezione su un PC installato: riavvio automatico (riavvio senza UEFI).
echo prova > "$build/ssd-eccezione.tmp"
mcopy -o -i "$build/ssd.img@@1M" "$build/ssd-eccezione.tmp" ::/allm/test-eccezione
rm -f "$build/ssd-eccezione.tmp"
boot eccezione
wait_log "ECCEZIONE CPU" 60
# Il resto del messaggio (registri, poi il riavvio previsto) può arrivare un po' dopo sulla
# seriale: su una macchina lenta (CI) controllarlo subito falliva a caso.
for _ in $(seq 1 60); do
    grep -q "riavvio automatico tra" "$log" && break
    sleep 0.5
done
grep -q "riavvio automatico tra" "$log" || fail "dopo l'eccezione non è previsto il riavvio automatico"
wait_exit 60
echo "OK eccezione su PC installato: riavvio automatico"

# 8) Kernel definitivo che si blocca a ogni avvio: dopo 3 tentativi torna il kernel di base.
for n in 2 3; do
    boot "eccezione$n"
    wait_log "ECCEZIONE CPU" 60
    wait_exit 60
done
mdel -i "$build/ssd.img@@1M" ::/allm/test-eccezione
boot ripiego
wait_log "Rete configurata via DHCP" 60
grep -q "non ha completato l'avvio 3 volte" "$log" || fail "dopo 3 avvii falliti non è tornato il kernel di base"
grep -q "Kernel di base dell'SSD" "$log" || fail "kernel di base non avviato"
echo "OK kernel definitivo bloccato 3 volte: torna da solo il kernel di base"

# 9) L'archivio è sopravvissuto ai riavvii; caricamento dall'SSD; eliminazione.
grep -q "Archivio dei modelli sull'SSD: ${#modelli[@]} file" "$log" || fail "archivio non ritrovato dopo i riavvii"
got=$(stato_file prova-archivio.gguf)
[ "$got" = "True $arc_sha" ] || fail "file dell'archivio dopo i riavvii: '$got'"
if [ -f "$piccolo" ]; then
    curl -sf --max-time 5 -X POST --data "$piccolo_nome" "$api/api/carica" >/dev/null || fail "caricamento rifiutato"
    wait_log "Prova di generazione|Modello non caricato" "$attesa"
    grep -q "Letto dall'SSD" "$log" || fail "modello non letto dall'SSD"
    grep -q "Prova di generazione:" "$log" || fail "modello dall'SSD non caricato"
    r=$(curl -sf --max-time 300 -X POST -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Qual è la capitale della Francia? Rispondi in una frase."}],"max_tokens":32,"temperature":0}' "$api/v1/chat/completions") || fail "chat con il modello dall'SSD"
    grep -q "Parigi\|Paris" <<<"$r" || fail "risposta inattesa: $r"
    echo "   risposta: $(python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' <<<"$r" | tr '\n' ' ')"
    echo "OK modello caricato dall'SSD: $(sed -n "s/.*Letto dall'SSD: //p" "$log" | head -1 | tr -d '\r')"
fi
curl -sf --max-time 5 -X POST --data prova-archivio.gguf "$api/api/elimina" >/dev/null || fail "eliminazione rifiutata"
wait_log "File prova-archivio.gguf eliminato dall'SSD" 30
[ -z "$(stato_file prova-archivio.gguf)" ] || fail "file eliminato ancora in elenco"
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
boot archivio2
wait_log "Rete configurata via DHCP" 60
grep -q "Archivio dei modelli sull'SSD: $(( ${#modelli[@]} - 1 )) file" "$log" || fail "eliminazione non salvata sull'SSD"
if [ -f "$piccolo" ]; then
    wait_log "Prova di generazione|Modello non caricato" "$attesa"
    grep -q "Ultimo modello usato: $piccolo_nome" "$log" || fail "ultimo modello non ricaricato all'avvio"
    grep -q "Prova di generazione:" "$log" || fail "ultimo modello non caricato all'avvio"
    echo "OK all'avvio ricaricato da solo l'ultimo modello usato ($piccolo_nome)"
fi
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
echo "OK archivio dopo i riavvii: file ritrovati, eliminazione salvata"
echo "PROVA SSD SUPERATA"
