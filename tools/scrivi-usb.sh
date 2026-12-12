#!/usr/bin/env bash
# Scrive l'immagine di all.llm su una chiavetta USB.
#
# ATTENZIONE: tutto il contenuto della chiavetta viene cancellato.
# Lo script accetta solo dispositivi USB rimovibili e chiede conferma
# scrivendo il nome del dispositivo.
#
# Uso: tools/scrivi-usb.sh build/allm.img /dev/sdX
set -euo pipefail

img="${1:?uso: scrivi-usb.sh immagine.img /dev/sdX}"
dev="${2:-}"

if [ -z "$dev" ]; then
    echo "Indica la chiavetta, per esempio: make usb DEV=/dev/sdX"
    echo
    echo "Dispositivi USB rimovibili collegati:"
    lsblk -d -o NAME,SIZE,MODEL,TRAN,RM | awk 'NR==1 || ($4=="usb" && $5=="1")'
    exit 1
fi

[ -b "$dev" ] || { echo "$dev non è un dispositivo a blocchi" >&2; exit 1; }
read -r type tran rm size model < <(lsblk -d -n -o TYPE,TRAN,RM,SIZE,MODEL "$dev")
if [ "$type" != "disk" ]; then
    echo "$dev è una partizione: indica il disco intero (es. /dev/sdb, non /dev/sdb1)" >&2
    exit 1
fi
if [ "$tran" != "usb" ] || [ "$rm" != "1" ]; then
    echo "$dev non risulta una chiavetta USB rimovibile (trasporto=$tran, rimovibile=$rm): mi fermo per sicurezza." >&2
    exit 1
fi
mounts=$(lsblk -n -o MOUNTPOINT "$dev")
if grep -qE '^/(boot|home)?$' <<<"$mounts"; then
    echo "$dev contiene un file system di sistema montato: mi fermo." >&2
    exit 1
fi

echo "Chiavetta: $dev - $size - $model"
echo "TUTTI I DATI SU $dev VERRANNO CANCELLATI."
read -r -p "Per confermare scrivi il nome del dispositivo ($dev): " answer
[ "$answer" = "$dev" ] || { echo "Annullato."; exit 1; }

for part in $(lsblk -n -l -o NAME "$dev" | tail -n +2); do
    sudo umount "/dev/$part" 2>/dev/null || true
done
sudo dd if="$img" of="$dev" bs=4M conv=fsync status=progress
sync
echo "Fatto. Ora puoi avviare il PC dalla chiavetta (vedi docs/PROVA-SU-HARDWARE.md)."
