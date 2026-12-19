#!/usr/bin/env bash
# Prova in QEMU dell'installazione sull'SSD e degli aggiornamenti dalla rete:
#  1) avvio dalla chiavetta di installazione, conferma con "S", copia sull'SSD;
#  2) avvio dal solo SSD (kernel di base);
#  3) aggiornamento di prova firmato: avvio una volta dal posto B, poi riavvio automatico;
#  4) di nuovo il kernel di base; 5) aggiornamento definitivo: avvio dal posto A;
#  6) una firma sbagliata viene rifiutata; firmware della GPU salvati sull'SSD e ritrovati.
set -euo pipefail

build=build
efi="$build/allm.efi"
here="$(cd "$(dirname "$0")" && pwd)"
api="http://127.0.0.1:${ALLM_HTTP_PORT:-18080}"

find_first() { for f in "$@"; do [ -f "$f" ] && { echo "$f"; return; }; done; }
ovmf_code=$(find_first /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd /usr/share/edk2/x64/OVMF_CODE.4m.fd /usr/share/qemu/edk2-x86_64-code.fd)
ovmf_vars=$(find_first /usr/share/OVMF/OVMF_VARS_4M.fd /usr/share/OVMF/OVMF_VARS.fd /usr/share/edk2/x64/OVMF_VARS.4m.fd /usr/share/qemu/edk2-i386-vars.fd)
if [ -w /dev/kvm ] && [ -z "${ALLM_NO_KVM:-}" ]; then accel=(-enable-kvm -cpu host); else accel=(-cpu max); fi

key="$build/ssd-chiave"
[ -f "$key" ] || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$key"
ALLM_INSTALLA=1 ALLM_CHIAVE="$key" "$here/mkimage.sh" "$efi" "$build/installa.img" >/dev/null
rm -f "$build/ssd.img"
truncate -s 4G "$build/ssd.img"
cp "$ovmf_vars" "$build/ssd-vars.fd"

qpid=""
mon="$build/ssd-monitor.sock"
boot() { # boot NOME [chiavetta]
    local stick=()
    [ "${2:-}" = chiavetta ] && stick=(-drive if=none,id=usbstick,format=raw,file="$build/installa.img"
        -device usb-storage,bus=xhci.0,drive=usbstick,bootindex=0)
    log="$build/ssd-$1.log"
    rm -f "$log" "$mon"
    qemu-system-x86_64 -machine q35 -m 4G -smp 4 "${accel[@]}" \
        -drive if=pflash,format=raw,readonly=on,file="$ovmf_code" \
        -drive if=pflash,format=raw,file="$build/ssd-vars.fd" \
        -device qemu-xhci,id=xhci "${stick[@]}" \
        -drive if=none,id=nvme0,format=raw,file="$build/ssd.img" -device nvme,serial=allm-ssd,drive=nvme0 \
        -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${ALLM_HTTP_PORT:-18080}-:80" -device e1000e,netdev=net0 \
        -display none -serial file:"$log" -monitor "unix:$mon,server,nowait" -no-reboot &
    qpid=$!
}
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
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
echo "OK kernel definitivo avviato dal posto A, avvio confermato"

# 7) Eccezione su un PC installato: riavvio automatico (riavvio senza UEFI).
echo prova > "$build/ssd-eccezione.tmp"
mcopy -o -i "$build/ssd.img@@1M" "$build/ssd-eccezione.tmp" ::/allm/test-eccezione
rm -f "$build/ssd-eccezione.tmp"
boot eccezione
wait_log "ECCEZIONE CPU" 60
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
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
echo "OK kernel definitivo bloccato 3 volte: torna da solo il kernel di base"
echo "PROVA SSD SUPERATA"
