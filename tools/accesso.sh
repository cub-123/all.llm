# Accesso alle API di all.llm dagli strumenti del PC di sviluppo (da includere con "source").
#
# Se per l'indirizzo c'è la chiave degli strumenti (~/.config/all.llm/strumenti/<IP>/, creata
# da tools/accesso-strumenti.sh), le richieste vanno in HTTPS con il certificato dell'autorità
# di all.llm e la chiave API; altrimenti (accesso non configurato) restano come prima.
#
#   source "$(dirname "$0")/accesso.sh"; allm_setup "$api"; api="$ALLM_API"
#   acurl -sf "$api/api/stato"
ALLM_CURL=()
allm_setup() {
    local host="${1#*://}"
    host="${host%%[:/]*}"
    local d="$HOME/.config/all.llm/strumenti/$host"
    ALLM_API="$1"
    ALLM_CURL=()
    if [ -s "$d/intestazione" ] && [ -s "$d/ca.pem" ]; then
        ALLM_API="https://$host"
        # La chiave si legge dal file (-H @file): non compare nella riga di comando.
        ALLM_CURL=(--cacert "$d/ca.pem" -H "@$d/intestazione")
    fi
}
acurl() { curl "${ALLM_CURL[@]}" "$@"; }
