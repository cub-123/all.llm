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
mv "$d/ca.pem.nuovo" "$d/ca.pem"
echo "Autorità: $(openssl x509 -in "$d/ca.pem" -noout -subject | sed 's/^subject=//')"
echo "Impronta SHA-256: $(openssl x509 -in "$d/ca.pem" -noout -fingerprint -sha256 | cut -d= -f2)"
tls=(--cacert "$d/ca.pem")
nonce=$(curl -sf --max-time 10 "${tls[@]}" "https://$host/api/sistema" | python3 -c "import json,sys; print(json.load(sys.stdin)['nonce'])")
firma=$(python3 -c 'import hmac,hashlib,sys; print(hmac.new(bytes.fromhex(open(sys.argv[1]).read().strip()), sys.argv[2].encode(), hashlib.sha256).hexdigest())' \
    "$key_file" "chiave-api|$name|$nonce")
body=$(python3 -c 'import json,sys; print(json.dumps({"nome": sys.argv[1], "firma": sys.argv[2]}))' "$name" "$firma")
r=$(curl -s --max-time 10 "${tls[@]}" -X POST -H 'Content-Type: application/json' -d "$body" "https://$host/api/accesso/chiave-firmata")
key=$(printf '%s' "$r" | python3 -c "import json,sys; print(json.load(sys.stdin).get('chiave', ''))" 2>/dev/null || true)
if [ -z "$key" ]; then
    echo "chiave non ottenuta: $r" >&2
    exit 1
fi
printf 'Authorization: Bearer %s\n' "$key" > "$d/intestazione"
echo "Chiave \"strumenti: $name\" salvata in $d/intestazione (account $(printf '%s' "$r" | python3 -c "import json,sys; print(json.load(sys.stdin)['utente'])"))"
