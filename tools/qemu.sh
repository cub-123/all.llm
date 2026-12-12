#!/usr/bin/env bash
# Avvia all.llm in una macchina virtuale QEMU con firmware UEFI (OVMF).
#
# Uso:
#   tools/qemu.sh run  <immagine.img>   finestra grafica + seriale sul terminale
#   tools/qemu.sh test <immagine.img>   prova automatica senza finestra: attende
#                                       la fine dell'avvio, salva uno screenshot
#                                       e verifica il registro scritto sul disco.
#
# La chiavetta è emulata come disco USB, come su un PC reale.
set -euo pipefail

mode="${1:?uso: qemu.sh run|test immagine.img}"
img="${2:?manca il file immagine}"
build="$(dirname "$img")"
timeout_s="${ALLM_TEST_TIMEOUT:-120}"

find_first() { for f in "$@"; do [ -f "$f" ] && { echo "$f"; return; }; done; }

ovmf_code=$(find_first \
    /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd \
    /usr/share/edk2/x64/OVMF_CODE.4m.fd /usr/share/edk2/ovmf/OVMF_CODE.fd \
    /usr/share/edk2-ovmf/x64/OVMF_CODE.fd /usr/share/qemu/edk2-x86_64-code.fd)
ovmf_vars=$(find_first \
    /usr/share/OVMF/OVMF_VARS_4M.fd /usr/share/OVMF/OVMF_VARS.fd \
    /usr/share/edk2/x64/OVMF_VARS.4m.fd /usr/share/edk2/ovmf/OVMF_VARS.fd \
    /usr/share/edk2-ovmf/x64/OVMF_VARS.fd /usr/share/qemu/edk2-i386-vars.fd)
[ -n "$ovmf_code" ] && [ -n "$ovmf_vars" ] || { echo "Firmware OVMF non trovato (pacchetto: ovmf)" >&2; exit 1; }
cp "$ovmf_vars" "$build/ovmf_vars.fd"

if [ -w /dev/kvm ] && [ -z "${ALLM_NO_KVM:-}" ]; then
    accel=(-enable-kvm -cpu host)
else
    echo "(KVM non disponibile: emulazione software, più lenta)"
    accel=(-cpu max)
fi

# Disco NVMe vuoto, solo per verificare che venga rilevato.
[ -f "$build/nvme.img" ] || truncate -s 64M "$build/nvme.img"

args=(
    -machine q35 -m "${ALLM_QEMU_MEM:-4G}" -smp "${ALLM_QEMU_CPUS:-4}" "${accel[@]}"
    -drive if=pflash,format=raw,readonly=on,file="$ovmf_code"
    -drive if=pflash,format=raw,file="$build/ovmf_vars.fd"
    -device qemu-xhci,id=xhci
    -drive if=none,id=usbstick,format=raw,file="$img"
    -device usb-storage,bus=xhci.0,drive=usbstick,bootindex=0
    -drive if=none,id=nvme0,format=raw,file="$build/nvme.img"
    -device nvme,serial=allm-test,drive=nvme0
    -netdev user,id=net0 -device e1000e,netdev=net0
    -netdev user,id=net1 -device virtio-net-pci,netdev=net1
    -device isa-debug-exit,iobase=0xf4,iosize=0x04
)

case "$mode" in
run)
    exec qemu-system-x86_64 "${args[@]}" -serial stdio
    ;;
test)
    log="$build/serial.log"
    mon="$build/monitor.sock"
    rm -f "$log" "$mon" "$build/screen.ppm" "$build/screen.png"
    qemu-system-x86_64 "${args[@]}" -display none -vga std -serial "file:$log" \
        -monitor "unix:$mon,server,nowait" -no-reboot &
    qpid=$!
    trap 'kill $qpid 2>/dev/null || true' EXIT
    result=timeout
    for _ in $(seq 1 $((timeout_s * 2))); do
        if grep -q "ALLM-BOOT-OK" "$log" 2>/dev/null; then result=ok; break; fi
        if grep -qE "ERRORE FATALE|ECCEZIONE CPU" "$log" 2>/dev/null; then result=crash; break; fi
        kill -0 $qpid 2>/dev/null || { result=exited; break; }
        sleep 0.5
    done
    sleep 1.5 # lascia aggiornare la barra di stato prima dello screenshot
    if [ -S "$mon" ]; then
        echo "screendump $build/screen.ppm" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
        sleep 0.5
        echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
    fi
    wait $qpid 2>/dev/null || true
    trap - EXIT
    if [ -f "$build/screen.ppm" ] && command -v pnmtopng >/dev/null; then
        pnmtopng "$build/screen.ppm" > "$build/screen.png" 2>/dev/null && rm -f "$build/screen.ppm"
    fi
    echo "----- uscita seriale -----"
    sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r' | grep -v '^$' | tail -n 80
    echo "--------------------------"
    if [ "$result" != ok ]; then
        echo "PROVA FALLITA: $result" >&2
        exit 1
    fi
    # Il registro di avvio deve essere stato scritto sulla chiavetta.
    if ! mcopy -n -i "$img@@1M" ::/allm/boot-log.txt "$build/boot-log.txt" 2>/dev/null; then
        echo "PROVA FALLITA: boot-log.txt non trovato sulla chiavetta" >&2
        exit 1
    fi
    for needle in "Processore" "Dispositivi PCI" "Mappa di memoria UEFI" "GFLOPS (risultato corretto)"; do
        grep -q "$needle" "$build/boot-log.txt" || { echo "PROVA FALLITA: manca '$needle' nel registro" >&2; exit 1; }
    done
    echo "PROVA SUPERATA: avvio completo, registro salvato ($build/boot-log.txt), schermata in $build/screen.png"
    ;;
*)
    echo "modalità sconosciuta: $mode" >&2
    exit 2
    ;;
esac
