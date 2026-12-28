#!/usr/bin/env bash
# Crea un'immagine disco GPT avviabile via UEFI, con una partizione EFI (FAT32)
# che contiene all.llm come \EFI\BOOT\BOOTX64.EFI.
#
# Uso: tools/mkimage.sh <allm.efi> <immagine.img> [dimensione_MiB]
#
# Non servono permessi di root: si lavora su un file, con sgdisk e mtools.
set -euo pipefail

efi="$1"
out="$2"
size_mib="${3:-128}"

for t in sgdisk mformat mmd mcopy; do
    command -v "$t" >/dev/null || { echo "Manca '$t' (pacchetti: gdisk, mtools)" >&2; exit 1; }
done

rm -f "$out"
truncate -s "${size_mib}M" "$out"
# Partizione 1 da 1 MiB fino alla fine (lasciando spazio alla GPT di riserva).
sgdisk -o -n 1:2048:0 -t 1:ef00 -c 1:"ALLM-EFI" "$out" >/dev/null
sectors=$(sgdisk -i 1 "$out" | awk '/Partition size:/ {print $3}')
# FAT32 con cluster da 512 byte: sopra i 65525 cluster richiesti dalla specifica.
mformat -i "$out@@1M" -F -c 1 -T "$sectors" -v ALLM ::
mmd -i "$out@@1M" ::/EFI ::/EFI/BOOT ::/allm
mcopy -i "$out@@1M" "$efi" ::/EFI/BOOT/BOOTX64.EFI
cat > "$out.leggimi.tmp" <<'EOF'
all.llm - chiavetta di avvio

Questa cartella contiene i file di all.llm:
  boot-log.txt  registro dell'ultimo avvio (CPU, memoria, ACPI, dispositivi PCI).
                Se qualcosa non funziona sul tuo PC, invialo insieme a una foto
                dello schermo.
EOF
mcopy -i "$out@@1M" "$out.leggimi.tmp" ::/allm/LEGGIMI.txt
rm -f "$out.leggimi.tmp"
# Chiavetta di installazione: all.llm si copia sul disco interno (chiede conferma).
if [ -n "${ALLM_INSTALLA:-}" ]; then
    echo "installa" > "$out.installa.tmp"
    mcopy -i "$out@@1M" "$out.installa.tmp" ::/allm/installa
    rm -f "$out.installa.tmp"
fi
# Certificato della chiave di avvio (Secure Boot), se c'è: da aggiungere alla lista "db" del
# BIOS prendendolo dalla chiavetta.
cer=$("$(dirname "$0")/firma-avvio.sh" certificato)
if [ -f "$cer" ]; then
    mcopy -i "$out@@1M" "$cer" ::/allm/allm-avvio.cer
fi
# Chiave per gli aggiornamenti dalla rete (resta sul disco installato).
if [ -n "${ALLM_CHIAVE:-}" ]; then
    # L'immagine contiene la chiave: leggibile solo dal proprietario.
    chmod 600 "$out"
    mcopy -i "$out@@1M" "$ALLM_CHIAVE" ::/allm/chiave
fi
echo "Immagine creata: $out (${size_mib} MiB, partizione EFI FAT32 di $((sectors / 2048)) MiB)"
