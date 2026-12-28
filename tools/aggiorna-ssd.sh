#!/usr/bin/env bash
# Aggiorna dalla rete il kernel di un PC con all.llm installato sull'SSD.
#
# Uso: tools/aggiorna-ssd.sh http://IP prova [SECONDI]   kernel di prova: avviato una
#                                                        volta sola, poi riavvio automatico
#      tools/aggiorna-ssd.sh http://IP definitivo        kernel definitivo (posto A)
#      tools/aggiorna-ssd.sh http://IP base              kernel di base (partizione EFI, quello
#                                                        che avvia il firmware): solo un kernel
#                                                        già provato come definitivo
#      tools/aggiorna-ssd.sh http://IP riavvia
#      tools/aggiorna-ssd.sh http://IP stato
#
# Le richieste sono firmate (HMAC-SHA256) con la chiave scritta sulla chiavetta
# di installazione: ~/.config/all.llm/chiave-aggiornamenti (o ALLM_CHIAVE).
# all.llm scarica build/allm.efi da questo PC (server HTTP temporaneo), ne
# verifica lo SHA-256, lo scrive sull'SSD, lo rilegge e si riavvia.
set -euo pipefail

api="${1:?uso: aggiorna-ssd.sh http://IP prova|definitivo|riavvia|stato [secondi]}"
mode="${2:?indica prova, definitivo, base, riavvia o stato}"
secs="${3:-150}"
key_file="${ALLM_CHIAVE:-$HOME/.config/all.llm/chiave-aggiornamenti}"
efi="${ALLM_EFI:-build/allm.efi}"
port="${ALLM_SERVE_PORT:-18000}"

stato() { curl -sf --max-time 5 "$api/api/sistema"; }
campo() { python3 -c "import json,sys; print(json.load(sys.stdin).get(sys.argv[1], ''))" "$1"; }
firma() {
    python3 -c 'import hmac,hashlib,sys; print(hmac.new(bytes.fromhex(open(sys.argv[1]).read().strip()), sys.argv[2].encode(), hashlib.sha256).hexdigest())' \
        "$key_file" "$1"
}

s=$(stato) || { echo "all.llm non risponde a $api" >&2; exit 1; }
if [ "$mode" = stato ]; then
    python3 -m json.tool <<<"$s"
    exit 0
fi
[ "$(campo installato <<<"$s")" = True ] || { echo "Su $api all.llm non risulta installato su un SSD" >&2; exit 1; }
[ "$(campo aggiornamenti <<<"$s")" = True ] || { echo "Aggiornamenti dalla rete non abilitati (manca la chiave sull'SSD)" >&2; exit 1; }
[ -f "$key_file" ] || { echo "Manca la chiave $key_file" >&2; exit 1; }
nonce=$(campo nonce <<<"$s")

if [ "$mode" = riavvia ]; then
    f=$(firma "riavvia|$nonce")
    curl -sf --max-time 5 -X POST -d "{\"firma\":\"$f\"}" "$api/api/sistema/riavvia" >/dev/null
    echo "Riavvio richiesto"
    exit 0
fi
case "$mode" in
    prova) ;;
    definitivo | base) secs=0 ;;
    *) echo "modalità sconosciuta: $mode" >&2; exit 2 ;;
esac
[ -f "$efi" ] || { echo "Manca $efi: esegui prima 'make'" >&2; exit 1; }

# Indirizzo con cui all.llm raggiunge questo PC (in QEMU: ALLM_SERVE_HOST=10.0.2.2).
host_ip="${api#*://}"; host_ip="${host_ip%%[:/]*}"
bind="${ALLM_SERVE_BIND:-$(ip -4 route get "$host_ip" | sed -n 's/.* src \([0-9.]*\).*/\1/p')}"
url_host="${ALLM_SERVE_HOST:-$bind}"
sha=$(sha256sum "$efi" | cut -d' ' -f1)
version="${ALLM_VERSIONE:-$(git describe --always --dirty 2>/dev/null || echo locale) $(date +%d/%m\ %H:%M)}"
version="${version:0:31}"
# Si serve una cartella temporanea con il solo kernel: build/ contiene anche l'immagine della
# chiavetta di installazione, con la chiave degli aggiornamenti.
dir=$(mktemp -d)
ln -s "$(cd "$(dirname "$efi")" && pwd)/$(basename "$efi")" "$dir/"
python3 -m http.server "$port" --bind "$bind" --directory "$dir" >/dev/null 2>&1 &
web=$!
trap 'kill $web 2>/dev/null || true; rm -rf "$dir"' EXIT
sleep 1

f=$(firma "aggiorna|$mode|$secs|$version|$sha|$nonce")
body=$(python3 -c 'import json,sys; print(json.dumps({"url":sys.argv[1],"sha256":sys.argv[2],"posto":sys.argv[3],"secondi":int(sys.argv[4]),"versione":sys.argv[5],"firma":sys.argv[6]}))' \
    "http://$url_host:$port/$(basename "$efi")" "$sha" "$mode" "$secs" "$version" "$f")
r=$(curl -s --max-time 10 -X POST -d "$body" "$api/api/sistema/aggiorna")
grep -q '"ok":true' <<<"$r" || { echo "Aggiornamento rifiutato: $r" >&2; exit 1; }
echo "Kernel $version ($(stat -c %s "$efi") byte) inviato come $mode..."
last=""
for _ in $(seq 1 240); do
    st=$(stato | campo stato 2>/dev/null) || st="(nessuna risposta: riavvio in corso?)"
    [ "$st" != "$last" ] && echo "  $st" && last="$st"
    case "$st" in
        scritto*) exit 0 ;;
        errore*) exit 1 ;;
        "(nessuna risposta"*) exit 0 ;;
    esac
    sleep 0.5
done
echo "Nessuna conferma di scrittura entro 2 minuti" >&2
exit 1
