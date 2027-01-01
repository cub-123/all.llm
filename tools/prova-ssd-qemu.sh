#!/usr/bin/env bash
# Prova in QEMU dell'installazione sull'SSD e degli aggiornamenti dalla rete:
#  1) avvio dalla chiavetta di installazione, conferma con "S", copia sull'SSD;
#  2) avvio dal solo SSD (kernel di base);
#  3) aggiornamento di prova firmato: avvio una volta dal posto B, poi riavvio automatico;
#  4) di nuovo il kernel di base; 5) aggiornamento definitivo: avvio dal posto A;
#  6) una firma sbagliata viene rifiutata; firmware della GPU salvati sull'SSD e ritrovati;
#  archivio dei modelli: un file .gguf scaricato va sull'SSD, resta dopo i riavvii, si
#  elimina (con build/modelli/Qwen3-0.6B-Q8_0.gguf, se c'è, anche caricamento dall'SSD e chat,
#  e la cache della conversazione salvata sull'SSD e riletta dopo il riavvio);
#  kernel di base aggiornato dalla rete (riletto con mtools).
#  Con sbsign (sbsigntool) e virt-fw-vars (virt-firmware) tutto con Secure Boot attivo: chiavi
#  Microsoft più il certificato di una chiave di avvio usa e getta, kernel firmati con quella;
#  un kernel non firmato non parte e un aggiornamento non firmato viene rifiutato.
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

# Secure Boot: firmware OVMF con SMM e variabili con le chiavi Microsoft, più il certificato
# della chiave di avvio della prova (usa e getta, in build/).
fwvars=$(command -v virt-fw-vars || true)
if [ -z "$fwvars" ] && [ -x "$here/../build/strumenti/python/bin/virt-fw-vars" ]; then
    fwvars="$here/../build/strumenti/python/bin/virt-fw-vars"
    export PYTHONPATH="$here/../build/strumenti/python${PYTHONPATH:+:$PYTHONPATH}"
fi
sb_code=$(find_first /usr/share/OVMF/OVMF_CODE_4M.secboot.fd /usr/share/OVMF/OVMF_CODE_4M.ms.fd)
sb_vars=$(find_first /usr/share/OVMF/OVMF_VARS_4M.ms.fd)
machine=(-machine q35)
sb=""
if [ -z "${ALLM_NO_SB:-}" ] && command -v sbsign >/dev/null && [ -n "$fwvars" ] && [ -n "$sb_code" ] && [ -n "$sb_vars" ]; then
    sb=1
    export ALLM_AVVIO="$build/avvio-prova"
    rm -rf "$ALLM_AVVIO"
    "$here/firma-avvio.sh" crea >/dev/null
    unsigned="$build/ssd-allm-nofirma.efi"
    cp "$efi" "$unsigned"
    sigs=$(sbverify --list "$unsigned" 2>/dev/null || true)
    if [[ "$sigs" == *signature* ]]; then sbattach --remove "$unsigned" >/dev/null; fi
    cp "$unsigned" "$build/ssd-allm.efi"
    efi="$build/ssd-allm.efi"
    "$here/firma-avvio.sh" firma "$efi" >/dev/null
    ovmf_code="$sb_code"
    machine=(-machine q35,smm=on -global driver=cfi.pflash01,property=secure,value=on)
    echo "Secure Boot attivo nella prova (chiave usa e getta in $ALLM_AVVIO)"
else
    echo "Secure Boot non provato: ALLM_NO_SB, oppure mancano sbsign (sbsigntool) o virt-fw-vars (virt-firmware)"
fi

key="$build/ssd-chiave"
[ -f "$key" ] || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$key"
ALLM_INSTALLA=1 ALLM_CHIAVE="$key" "$here/mkimage.sh" "$efi" "$build/installa.img" >/dev/null
rm -f "$build/ssd.img"
truncate -s "${ALLM_SSD_GB:-4}G" "$build/ssd.img"
if [ -n "$sb" ]; then
    "$fwvars" -i "$sb_vars" --add-db 1a11ab0e-5ec0-4b00-8a11-000000000001 "$ALLM_AVVIO/avvio.crt" --sb -o "$build/ssd-vars.fd" >/dev/null 2>&1
else
    cp "$ovmf_vars" "$build/ssd-vars.fd"
fi

qpid=""
mon="$build/ssd-monitor.sock"
boot() { # boot NOME [chiavetta]
    local stick=()
    [ -n "${2:-}" ] && stick=(-drive if=none,id=usbstick,format=raw,file="$([ "$2" = chiavetta ] && echo "$build/installa.img" || echo "$2")"
        -device usb-storage,bus=xhci.0,drive=usbstick,bootindex=0)
    log="$build/ssd-$1.log"
    rm -f "$log" "$mon"
    # IOMMU Intel VT-d emulata (make test prova AMD-Vi): all.llm la attiva dopo i dischi.
    qemu-system-x86_64 "${machine[@]}" -device intel-iommu,intremap=off -m "${ALLM_SSD_MEM:-4G}" -smp "${ALLM_SSD_CPUS:-4}" "${accel[@]}" \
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
aggiorna() { ALLM_EFI="${efi_agg:-$efi}" ALLM_CHIAVE="$key" ALLM_SERVE_BIND=127.0.0.1 ALLM_SERVE_HOST=10.0.2.2 ALLM_VERSIONE="$3" "$here/aggiorna-ssd.sh" "$api" "$1" "$2"; }

# 0) Con Secure Boot: una chiavetta con il kernel non firmato non deve partire.
if [ -n "$sb" ]; then
    "$here/mkimage.sh" "$unsigned" "$build/nofirma.img" >/dev/null
    cp "$build/ssd-vars.fd" "$build/ssd-vars-nofirma.fd"
    vars_salvate="$build/ssd-vars.fd"
    cp "$build/ssd-vars-nofirma.fd" "$build/ssd-vars.fd"
    boot nofirma "$build/nofirma.img"
    sleep 25
    kill "$qpid" 2>/dev/null || true
    wait "$qpid" 2>/dev/null || true
    grep -qa "sistema operativo AI" "$log" && fail "con Secure Boot il firmware ha avviato un kernel non firmato"
    cp "$build/ssd-vars-nofirma.fd" "$vars_salvate"
    echo "OK Secure Boot: il firmware non avvia un kernel non firmato"
fi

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
if [ -n "$sb" ]; then
    grep -q "Secure Boot attivo: il firmware ha verificato" "$log" || fail "Secure Boot non risulta attivo"
fi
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

# 5b2) Download interrotto da un riavvio: il server tace dopo 300 MiB, la QEMU si chiude di colpo
# (corrente tolta); all'avvio dopo all.llm riprende dal punto salvato sull'SSD a 256 MiB con una
# richiesta Range e il file finisce con lo SHA-256 giusto.
head -c $((400 * 1024 * 1024 + 777)) /dev/urandom > "$arc/prova-ripresa.gguf"
ripresa_sha=$(sha256sum "$arc/prova-ripresa.gguf" | cut -d' ' -f1)
boot ripresa-1
wait_log "Rete configurata via DHCP" 60
dl_log="$build/ssd-server-download.log"
rm -f "$dl_log"
python3 "$(dirname "$0")/server-download.py" "$web_port" "$arc" --pausa $((300 << 20)) --registro "$dl_log" 2>/dev/null &
web=$!
for _ in $(seq 1 20); do curl -s --max-time 1 -o /dev/null "http://127.0.0.1:$web_port/pronto" && break; sleep 0.25; done
curl -sf --max-time 5 -X POST --data "http://10.0.2.2:$web_port/prova-ripresa.gguf" "$api/api/scarica" >/dev/null || { kill $web; fail "download di prova-ripresa.gguf rifiutato"; }
byte=0
for _ in $(seq 1 240); do
    byte=$(curl -sf --max-time 5 "$api/api/stato" | python3 -c "import json,sys; d=json.load(sys.stdin)['download']; print(d['byte'] if d else 0)" 2>/dev/null) || byte=0
    [ "${byte:-0}" -ge $((300 << 20)) ] && break
    sleep 0.5
done
[ "${byte:-0}" -ge $((300 << 20)) ] || { kill $web; fail "download di prova-ripresa.gguf fermo a ${byte:-0} byte"; }
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
boot ripresa-2
wait_log "Download interrotto dal riavvio: riprendo prova-ripresa.gguf da 256 MiB su 400" 90
wait_log "Scaricato prova-ripresa.gguf|Download fallito" 180
kill $web 2>/dev/null || true
grep -q "Scaricato prova-ripresa.gguf .*salvato sull'SSD" "$log" || fail "prova-ripresa.gguf non finito dopo la ripresa"
grep -q "range=bytes=268435456- 206" "$dl_log" || fail "nessuna richiesta Range da 256 MiB: $(tr '\n' ';' < "$dl_log")"
got=$(stato_file prova-ripresa.gguf)
[ "$got" = "True $ripresa_sha" ] || fail "file ripreso dopo il riavvio: '$got' invece di 'True $ripresa_sha'"
curl -sf --max-time 5 -X POST --data prova-ripresa.gguf "$api/api/elimina" >/dev/null || fail "eliminazione di prova-ripresa.gguf rifiutata"
wait_log "File prova-ripresa.gguf eliminato dall'SSD" 30
# Avvio confermato (60 s): i due avvii chiusi di colpo non devono contare come tentativi
# falliti del posto A per le prove dopo.
wait_log "contatore dei tentativi del posto A azzerato" 90
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
rm -f "$arc/prova-ripresa.gguf"
echo "OK download interrotto da un riavvio a 300 MiB: ripreso dal punto salvato a 256 MiB (Range), SHA-256 giusto"

# 5c) Kernel di base aggiornato dalla rete (sostituzione del file nella partizione EFI): con
# Secure Boot prima un aggiornamento non firmato, che va rifiutato senza scrivere niente.
boot base-agg
wait_log "Rete configurata via DHCP" 60
if [ -n "$sb" ]; then
    if efi_agg="$unsigned" aggiorna definitivo 0 "senza-firma" >/dev/null 2>&1; then
        fail "con Secure Boot un kernel non firmato è stato accettato"
    fi
    st=$(curl -sf --max-time 5 "$api/api/sistema") || fail "API /api/sistema"
    grep -q "senza firma Secure Boot" <<<"$st" || fail "rifiuto del kernel non firmato senza il motivo: $st"
    echo "OK Secure Boot: aggiornamento non firmato rifiutato prima di scriverlo"
fi
aggiorna base 0 "base-qemu" || fail "aggiornamento del kernel di base non riuscito"
wait_exit 30
# Il file riletto da un'altra implementazione di FAT (mtools) è identico al kernel inviato.
mcopy -o -i "$build/ssd.img@@1M" ::/EFI/BOOT/BOOTX64.EFI "$build/ssd-base-letto.efi" || fail "kernel di base non leggibile con mtools"
cmp -s "$build/ssd-base-letto.efi" "$efi" || fail "il kernel di base nella partizione EFI non è quello inviato"
# E la partizione EFI resta coerente per fsck.fat (dosfstools), se c'è.
if command -v fsck.fat >/dev/null; then
    esp_sec=$(sgdisk -i 1 "$build/ssd.img" | sed -n 's/^Partition size: \([0-9]*\) sectors.*/\1/p')
    dd if="$build/ssd.img" of="$build/ssd-esp.img" bs=512 skip=2048 count="$esp_sec" status=none
    esp_check=$(fsck.fat -n "$build/ssd-esp.img" 2>&1) || fail "partizione EFI non coerente dopo l'aggiornamento: $esp_check"
fi
boot base-nuova
wait_log "Rete configurata via DHCP" 60
grep -q "Kernel avviato dal posto A (definitivo)" "$log" || fail "dopo il nuovo kernel di base non è partito il posto A"
if [ -n "$sb" ]; then
    st=$(curl -sf --max-time 5 "$api/api/sistema") || fail "API /api/sistema"
    grep -q '"pronti":true' <<<"$st" || fail "firme dei kernel installati non coerenti: $st"
    grep -q '"nella_db":true' <<<"$st" || fail "certificato del kernel di base non trovato nella db del firmware: $st"
fi
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
echo "OK kernel di base aggiornato dalla rete: riletto identico con mtools, avvio dal posto A"

# 7) Eccezione su un PC installato: riavvio automatico (riavvio senza UEFI).
echo prova > "$build/ssd-eccezione.tmp"
mcopy -o -i "$build/ssd.img@@1M" "$build/ssd-eccezione.tmp" ::/allm/test-eccezione
rm -f "$build/ssd-eccezione.tmp"
boot eccezione
wait_log "ECCEZIONE CPU" 60
# Segno "vivo": l'avvio prima (chiuso con quit dal monitor, come una corrente tolta) è finito
# all'improvviso.
grep -q "Avvio precedente finito all'improvviso" "$log" || fail "avvio precedente chiuso di colpo non riconosciuto"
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
    # Il motivo dell'ultimo riavvio (l'eccezione) è sull'SSD.
    grep -q "Avvio precedente: eccezione" "$log" || fail "motivo del riavvio dopo l'eccezione non ritrovato"
    wait_exit 60
done
echo "OK segno \"vivo\": fine improvvisa e riavvio dopo un'eccezione riconosciuti all'avvio dopo"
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
    # Cache della conversazione sull'SSD (solo i modelli del motore principale, non Qwen4):
    # una domanda lunga si salva dopo la risposta; dopo il riavvio la stessa domanda la rilegge
    # e deve dare la stessa risposta.
    if [[ "$piccolo_nome" != Qwen4* ]]; then
        lunga=$(python3 -c '
import json
testo = " ".join(f"Frase numero {i}: il gatto numero {i} dorme sul divano numero {i % 7}." for i in range(220))
print(json.dumps({"messages": [{"role": "user", "content": testo + "\nQuante frasi ci sono? Rispondi con un numero."}], "max_tokens": 16, "temperature": 0}))')
        r1=$(curl -sf --max-time 900 -X POST -H 'Content-Type: application/json' -d "$lunga" "$api/v1/chat/completions") || fail "domanda lunga"
        wait_log "cache sull'SSD: conversazione di" 120
        echo "   $(grep -a -o "cache sull'SSD: conversazione di[^]]*" "$log" | head -1)"
    fi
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
    if [[ "$piccolo_nome" != Qwen4* ]]; then
        r2=$(curl -sf --max-time 900 -X POST -H 'Content-Type: application/json' -d "$lunga" "$api/v1/chat/completions") || fail "domanda lunga dopo il riavvio"
        grep -q "cache sull'SSD: riletta" "$log" || fail "cache della conversazione non riletta dall'SSD"
        esito=$(python3 -c '
import json, sys
a, b = json.loads(sys.argv[1]), json.loads(sys.argv[2])
ta, tb = a["choices"][0]["message"]["content"], b["choices"][0]["message"]["content"]
riuso = b["usage"]["prompt_tokens_details"]["cached_tokens"]
n = b["usage"]["prompt_tokens"]
if ta != tb:
    print(f"risposte diverse: {ta!r} / {tb!r}")
elif riuso < n - 1:
    print(f"riusati {riuso} token su {n}")
else:
    print(f"ok {riuso} token riusati su {n}, risposta {tb!r}")' "$r1" "$r2")
        [[ "$esito" == ok* ]] || fail "cache riletta dall'SSD: $esito"
        echo "   $(grep -a -o "cache sull'SSD: riletta[^]]*" "$log" | head -1)"
        echo "OK cache della conversazione salvata sull'SSD e riletta dopo il riavvio (${esito#ok }, stessa risposta)"
        # Un'altra conversazione più lunga prende il posto di quella salvata (riletta al
        # prossimo avvio, nel passo 10).
        lunga2=$(python3 -c '
import json
testo = " ".join(f"Riga {i}: il cane numero {i} corre nel prato numero {i % 5}." for i in range(300))
print(json.dumps({"messages": [{"role": "user", "content": testo + "\nQuante righe ci sono? Rispondi con un numero."}], "max_tokens": 16, "temperature": 0}))')
        r3=$(curl -sf --max-time 900 -X POST -H 'Content-Type: application/json' -d "$lunga2" "$api/v1/chat/completions") || fail "seconda domanda lunga"
        wait_log "cache sull'SSD: conversazione di [0-9]+ token al posto di quella salvata" 120
        echo "OK conversazione più lunga al posto di quella salvata: $(grep -a -o "cache sull'SSD: conversazione di [0-9]* token al posto[^]]*" "$log" | head -1)"
    fi
fi
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
echo "OK archivio dopo i riavvii: file ritrovati, eliminazione salvata"

# 10) Sorveglianza del sistema: il ciclo principale si ferma di proposito; la CPU di
# sorveglianza se ne accorge (5 s), annota con un NMI dove si trova la CPU principale, salva il
# rapporto sull'SSD e riavvia il PC; all'avvio dopo il rapporto è nel registro e in /api/sistema.
boot blocco
wait_log "Rete configurata via DHCP" 60
if [ -f "$piccolo" ] && [[ "$piccolo_nome" != Qwen4* ]]; then
    wait_log "Prova di generazione|Modello non caricato" "$attesa"
    r4=$(curl -sf --max-time 900 -X POST -H 'Content-Type: application/json' -d "$lunga2" "$api/v1/chat/completions") || fail "seconda domanda lunga dopo il riavvio"
    grep -q "cache sull'SSD: riletta" "$log" || fail "conversazione sostituita non riletta dall'SSD"
    [ "$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["choices"][0]["message"]["content"] == json.loads(sys.argv[2])["choices"][0]["message"]["content"])' "$r3" "$r4")" = True ] \
        || fail "risposta diversa con la conversazione sostituita riletta dall'SSD"
    echo "OK conversazione sostituita riletta all'avvio dopo: $(grep -a -o "cache sull'SSD: riletta[^]]*" "$log" | head -1)"
fi
grep -q "Sorveglianza del sistema: CPU" "$log" || fail "sorveglianza del sistema non avviata"
curl -sf --max-time 5 -X POST "$api/api/prova/blocco" >/dev/null || fail "prova del blocco rifiutata"
wait_log "BLOCCO DEL SISTEMA" 30
for _ in $(seq 1 30); do
    grep -q "Riavvio automatico tra" "$log" && break
    sleep 0.5
done
grep -q "CPU principale: RIP" "$log" || fail "la CPU principale non ha risposto all'NMI"
grep -q "Rapporto salvato sull'SSD" "$log" || fail "rapporto del blocco non salvato sull'SSD"
wait_exit 60
boot dopo-blocco
wait_log "Rete configurata via DHCP" 60
grep -q "Blocco precedente del sistema" "$log" || fail "rapporto del blocco non ritrovato all'avvio"
grep -q "Avvio precedente: sorveglianza" "$log" || fail "motivo del riavvio della sorveglianza non ritrovato"
st=$(curl -sf --max-time 5 "$api/api/sistema") || fail "API /api/sistema"
rapporto=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["ultimo_blocco"])' <<<"$st")
grep -q "prova della sorveglianza" <<<"$rapporto" || fail "ultimo_blocco in /api/sistema: $rapporto"
prec=$(python3 -c 'import json, sys; p = json.load(sys.stdin)["avvio_precedente"]; print(p["inatteso"], p["fine"])' <<<"$st")
[[ "$prec" == "False sorveglianza"* ]] || fail "avvio_precedente in /api/sistema: $prec"
# Con llvm-symbolizer il punto del blocco si traduce nel sorgente: deve essere la prova.
if command -v llvm-symbolizer-20 >/dev/null || command -v llvm-symbolizer >/dev/null; then
    dove=$("$here/simboli.py" rapporto - <<<"$rapporto" 2>&1 | head -12)
    grep -q "test_hang" <<<"$dove" || fail "punto del blocco tradotto male: $dove"
    echo "   punto del blocco: $(grep -m1 "test_hang" <<<"$dove" | sed 's/^ *//')"
fi
echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
wait "$qpid" 2>/dev/null || true
echo "OK sorveglianza del sistema: blocco annotato con l'NMI, rapporto sull'SSD, riavvio, rapporto all'avvio dopo"
echo "PROVA SSD SUPERATA"
