#!/usr/bin/env bash
# Firma per Secure Boot (Authenticode, quella che controlla il firmware UEFI) dei file EFI di
# all.llm con la chiave di avvio di questo PC. Chi compila all.llm usa la propria chiave e
# aggiunge il proprio certificato alla lista "db" del BIOS (accanto a quelli di Microsoft).
#
# Uso: tools/firma-avvio.sh crea          crea la chiave se manca
#      tools/firma-avvio.sh firma FILE    firma FILE (se la chiave c'è; altrimenti lo lascia com'è)
#      tools/firma-avvio.sh certificato   percorso del certificato DER da dare al BIOS
#
# La chiave sta in ~/.config/all.llm/avvio/ (o ALLM_AVVIO, per le prove: una chiave usa e
# getta) e non va mai su GitHub: con quella si fanno kernel che il PC avvia con Secure Boot.
set -euo pipefail
dir="${ALLM_AVVIO:-$HOME/.config/all.llm/avvio}"
key="$dir/avvio.key"
crt="$dir/avvio.crt"
cer="$dir/allm-avvio.cer"
case "${1:-}" in
crea)
    if [ ! -f "$key" ]; then
        mkdir -p "$dir"
        chmod 700 "$dir"
        # RSA-2048 e SHA-256: quello che tutti i firmware UEFI accettano. Nome generico.
        (umask 077 && openssl req -new -x509 -newkey rsa:2048 -sha256 -nodes -days 36500 \
            -subj "/CN=all.llm Secure Boot/" -keyout "$key" -out "$crt" 2>/dev/null)
        openssl x509 -in "$crt" -outform DER -out "$cer"
        echo "Chiave di avvio creata in $dir (certificato per il BIOS: $cer)"
    fi
    ;;
firma)
    f="${2:?indica il file da firmare}"
    [ -f "$key" ] || exit 0
    if ! command -v sbsign >/dev/null; then
        echo "Manca sbsign (sudo apt install sbsigntool): $f resta senza firma" >&2
        exit 0
    fi
    # Già firmato con questa chiave: niente da fare. Firmato con un'altra: la firma si toglie.
    if sbverify --cert "$crt" "$f" >/dev/null 2>&1; then
        exit 0
    fi
    sigs=$(sbverify --list "$f" 2>/dev/null || true)
    if [[ "$sigs" == *signature* ]]; then
        sbattach --remove "$f" >/dev/null 2>&1 || { echo "Firma precedente di $f non rimossa" >&2; exit 1; }
    fi
    sbsign --key "$key" --cert "$crt" --output "$f.firmato" "$f" >/dev/null 2>&1 || { rm -f "$f.firmato"; echo "Firma di $f non riuscita" >&2; exit 1; }
    mv "$f.firmato" "$f"
    echo "Firmato per Secure Boot: $f"
    ;;
certificato)
    echo "$cer"
    ;;
*)
    echo "uso: $0 crea | firma FILE | certificato" >&2
    exit 2
    ;;
esac
