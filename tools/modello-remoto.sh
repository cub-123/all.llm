#!/usr/bin/env bash
# Manda un modello GGUF dal PC di sviluppo a un PC con all.llm (rete locale) e lo carica.
#
# Uso: tools/modello-remoto.sh http://IP build/modelli/modello.gguf
#      SOLO_INVIO=1 tools/modello-remoto.sh http://IP build/modelli/mmproj-x.gguf (senza caricarlo)
#
# Il file viene servito da un server HTTP temporaneo sul PC di sviluppo; all.llm lo
# scarica nell'archivio dell'SSD (o nella RAM, se non è installato), ne verifica lo SHA-256
# e lo carica (anche sulla GPU, se pronta). Se il file c'è già, lo carica soltanto.
set -euo pipefail
api="${1:?uso: modello-remoto.sh http://IP percorso/modello.gguf}"
file="${2:?indica il file .gguf}"
port="${ALLM_SERVE_PORT:-18001}"
name=$(basename "$file")
host_ip="${api#*://}"; host_ip="${host_ip%%[:/]*}"
bind=$(ip -4 route get "$host_ip" | sed -n 's/.* src \([0-9.]*\).*/\1/p')
source "$(dirname "$0")/accesso.sh"
allm_setup "$api"
api="$ALLM_API"
sha=$(sha256sum "$file" | cut -d' ' -f1)
# Una cartella temporanea con il solo modello: la cartella del file può contenere altro
# (in build/ anche l'immagine della chiavetta con la chiave degli aggiornamenti).
dir=$(mktemp -d)
ln -s "$(cd "$(dirname "$file")" && pwd)/$name" "$dir/"
python3 -m http.server "$port" --bind "$bind" --directory "$dir" >/dev/null 2>&1 &
web=$!
trap 'kill $web 2>/dev/null || true; rm -rf "$dir"' EXIT
sleep 1
stato() { acurl -s --max-time 5 "$api/api/stato" || true; }
if ! grep -q "\"nome\":\"$name\"" <<<"$(stato)"; then
    body=$(python3 -c 'import json,sys; print(json.dumps({"url":sys.argv[1],"sha256":sys.argv[2],"nome":sys.argv[3]}))' "http://$bind:$port/$name" "$sha" "$name")
    acurl -s --max-time 10 -X POST -d "$body" "$api/api/scarica" >/dev/null
    echo "Download di $name ($(($(stat -c %s "$file") >> 20)) MiB)..."
    # Attesa proporzionale al file (almeno 10 minuti, poi 20 MB/s).
    for _ in $(seq 1 $(( $(stat -L -c %s "$file") / 20000000 + 600 ))); do
        s=$(stato)
        grep -q "\"nome\":\"$name\"" <<<"$s" && break
        grep -q '"stato":"fallito"' <<<"$s" && { echo "Download fallito: $s" >&2; exit 1; }
        sleep 1
    done
fi
kill $web 2>/dev/null || true
# SOLO_INVIO=1: solo nell'archivio, senza caricarlo (per esempio un modulo visivo mmproj).
[ "${SOLO_INVIO:-0}" = 1 ] && { echo "$name nell'archivio"; exit 0; }
# Contesto facoltativo: CONTESTO=32768 tools/modello-remoto.sh ... (0 = automatico).
# IMMAGINI=0: senza il modulo visivo (più VRAM per il contesto); IMMAGINI=1: con.
ctx="${CONTESTO:-0}"
modello() { python3 -c 'import json,sys; print(json.dumps(json.loads(sys.argv[1]).get("modello")))' "$1"; }
prima=$(modello "$(stato)")
body=$(python3 -c 'import json,sys; d={"file":sys.argv[1],"contesto":int(sys.argv[2])}; d.update({} if sys.argv[3]=="" else {"immagini":sys.argv[3]=="1"}); print(json.dumps(d))' "$name" "$ctx" "${IMMAGINI:-}")
acurl -s --max-time 10 -X POST --data "$body" "$api/api/carica" >/dev/null
for _ in $(seq 1 600); do
    s=$(stato)
    if grep -q "\"file\":\"$name\"" <<<"$s" && [ "$(modello "$s")" != "$prima" ]; then break; fi
    sleep 1
done
python3 -c 'import json,sys; m=json.loads(sys.argv[1]).get("modello") or {}; print("Caricato:", m.get("nome"), "su", m.get("dispositivo"), "- contesto", m.get("contesto"))' "$s"
