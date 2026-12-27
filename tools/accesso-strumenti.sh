#!/usr/bin/env bash
# Chiave API da amministratore per gli strumenti di questo PC su un all.llm con l'accesso
# configurato (gpu-nvidia.sh, gpu-amd.sh, modello-remoto.sh, acpi-tabelle.sh la usano da soli).
#
# Uso: tools/accesso-strumenti.sh http://IP [nome]
#
# Scarica il certificato dell'autorità di all.llm (impronta da confrontare con il registro),
# poi chiede in HTTPS una chiave del primo amministratore con una richiesta firmata con la
# chiave degli aggiornamenti (~/.config/all.llm/chiave-aggiornamenti, o ALLM_CHIAVE). La chiave
# finisce in ~/.config/all.llm/strumenti/<IP>/ (solo per questo utente; MAI su GitHub). Una
# richiesta nuova con lo stesso nome sostituisce la chiave precedente.
set -euo pipefail
api="${1:?uso: accesso-strumenti.sh http://IP [nome]}"
name="${2:-$(hostname)}"
key_file="${ALLM_CHIAVE:-$HOME/.config/all.llm/chiave-aggiornamenti}"
host="${api#*://}"; host="${host%%[:/]*}"
d="$HOME/.config/all.llm/strumenti/$host"
umask 077
mkdir -p "$d"
curl -sf --max-time 10 -o "$d/ca.pem.nuovo" "http://$host/ca.pem" || { echo "certificato non scaricabile da http://$host/ca.pem" >&2; exit 1; }
fp() { openssl x509 -in "$1" -noout -fingerprint -sha256 | cut -d= -f2; }
# Il certificato arriva in chiaro: se ce n'era già uno per questo indirizzo deve essere lo
# stesso (altrimenti qualcuno nella rete potrebbe dare il suo). Dopo una reinstallazione di
# all.llm: ALLM_NUOVA_AUTORITA=1.
if [ -f "$d/ca.pem" ] && [ "$(fp "$d/ca.pem")" != "$(fp "$d/ca.pem.nuovo")" ] && [ "${ALLM_NUOVA_AUTORITA:-0}" != 1 ]; then
    rm -f "$d/ca.pem.nuovo"
    echo "ATTENZIONE: l'autorità di $host è cambiata (prima $(fp "$d/ca.pem")). Se all.llm è stato reinstallato" >&2
    echo "controlla l'impronta nel suo registro e riprova con ALLM_NUOVA_AUTORITA=1." >&2
    exit 1
fi
mv "$d/ca.pem.nuovo" "$d/ca.pem"
echo "Autorità: $(openssl x509 -in "$d/ca.pem" -noout -subject | sed 's/^subject=//')"
echo "Impronta SHA-256: $(fp "$d/ca.pem") (deve coincidere con quella nel registro di all.llm)"
# La firma comprende l'impronta: all.llm la rifiuta se non è quella della sua autorità.
ca_hex=$(fp "$d/ca.pem" | tr -d ':' | tr 'A-F' 'a-f')
tls=(--cacert "$d/ca.pem")
nonce=$(curl -sf --max-time 10 "${tls[@]}" "https://$host/api/sistema" | python3 -c "import json,sys; print(json.load(sys.stdin)['nonce'])")
firma=$(python3 -c 'import hmac,hashlib,sys; print(hmac.new(bytes.fromhex(open(sys.argv[1]).read().strip()), sys.argv[2].encode(), hashlib.sha256).hexdigest())' \
    "$key_file" "chiave-api|$name|$ca_hex|$nonce")
body=$(python3 -c 'import json,sys; print(json.dumps({"nome": sys.argv[1], "firma": sys.argv[2]}))' "$name" "$firma")
r=$(curl -s --max-time 10 "${tls[@]}" -X POST -H 'Content-Type: application/json' -d "$body" "https://$host/api/accesso/chiave-firmata")
key=$(printf '%s' "$r" | python3 -c "import json,sys; print(json.load(sys.stdin).get('chiave', ''))" 2>/dev/null || true)
if [ -z "$key" ]; then
    echo "chiave non ottenuta: $r" >&2
    exit 1
fi
printf 'Authorization: Bearer %s\n' "$key" > "$d/intestazione"
echo "Chiave \"strumenti: $name\" salvata in $d/intestazione (account $(printf '%s' "$r" | python3 -c "import json,sys; print(json.load(sys.stdin)['utente'])"))"
