#!/usr/bin/env bash
# Prova del cluster (smistamento delle richieste) con due macchine virtuali QEMU.
#
# Le due macchine hanno ognuna la sua rete utente della QEMU e si raggiungono attraverso il PC
# che le ospita (10.0.2.2:PORTA → 127.0.0.1:PORTA inoltrata all'altra macchina). La seconda
# ha un modello: con build/modelli/Qwen3-0.6B-Q8_0.gguf una risposta vera, altrimenti un file
# finto che la seconda macchina prova a caricare (il suo errore deve tornare attraverso la
# prima). Controlla: abbinamento (codice sbagliato rifiutato, impronta giusta), stato,
# elenco unito dei modelli, inoltro (anche a flusso), richiesta fatta dalla prima macchina
# quando la seconda non risponde, rimozione del PC (anche dalla parte dell'altro).
#
# Uso: tools/prova-cluster.sh build/allm.img
set -euo pipefail

img="${1:?manca il file immagine}"
build="$(dirname "$img")"
dir="$build/cluster"
rm -rf "$dir"
mkdir -p "$dir"
modello_vero="${ALLM_CLUSTER_MODELLO:-$build/modelli/Qwen3-0.6B-Q8_0.gguf}"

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
if [ -w /dev/kvm ] && [ -z "${ALLM_NO_KVM:-}" ]; then accel=(-enable-kvm -cpu host); else accel=(-cpu max); fi

pids=()
web=""
fine() {
    for p in "${pids[@]}" $web; do kill "$p" 2>/dev/null || true; done
}
trap fine EXIT
fail() {
    echo "PROVA CLUSTER FALLITA: $1" >&2
    for n in 1 2 3; do
        [ -f "$dir/vm$n.log" ] && { echo "--- macchina $n:" >&2; sed 's/\x1b\[[0-9;]*m//g' "$dir/vm$n.log" | tr -d '\r' | grep -v '^$' | tail -12 >&2; }
    done
    exit 1
}

# avvia N PORTA_HTTP PORTA_HTTPS MAC
avvia() {
    local n="$1" http="$2" https="$3" mac="$4"
    cp "$img" "$dir/vm$n.img"
    cp "$ovmf_vars" "$dir/vars$n.fd"
    qemu-system-x86_64 -machine q35 -m "${ALLM_QEMU_MEM:-4G}" -smp 4 "${accel[@]}" \
        -drive if=pflash,format=raw,readonly=on,file="$ovmf_code" \
        -drive if=pflash,format=raw,file="$dir/vars$n.fd" \
        -device qemu-xhci,id=xhci \
        -drive if=none,id=usbstick,format=raw,file="$dir/vm$n.img" \
        -device usb-storage,bus=xhci.0,drive=usbstick,bootindex=0 \
        -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:$http-:80,hostfwd=tcp:127.0.0.1:$https-:443" \
        -device "e1000e,netdev=net0,mac=$mac" \
        -display none -vga std -serial "file:$dir/vm$n.log" -no-reboot &
    pids+=($!)
}
attendi() { # attendi FILE REGEX SECONDI
    for _ in $(seq 1 $(($3 * 2))); do grep -qaE "$2" "$1" 2>/dev/null && return 0; sleep 0.5; done
    return 1
}
conta() { grep -acE "$2" "$1" 2>/dev/null || true; }
attendi_dopo() { # attendi_dopo FILE REGEX SECONDI QUANTE_PRIMA: una riga nuova
    for _ in $(seq 1 $(($3 * 2))); do [ "$(conta "$1" "$2")" -gt "$4" ] && return 0; sleep 0.5; done
    return 1
}

a1="http://127.0.0.1:38080"
a2="http://127.0.0.1:39080"
s1="https://127.0.0.1:38443"
s2="https://127.0.0.1:39443"
# Accesso configurato su tutte e due (come sui PC veri): HTTPS con l'autorità della macchina
# e la chiave API del suo amministratore; le chiavi fra le macchine si controllano davvero.
key1=""
key2=""
k1() { curl --cacert "$dir/ca1.pem" -H "Authorization: Bearer $key1" "$@"; }
k2() { curl --cacert "$dir/ca2.pem" -H "Authorization: Bearer $key2" "$@"; }
configura() { # configura N URL_HTTP URL_HTTPS
    local n="$1" h="$2" s="$3" cod key
    curl -sf --max-time 5 "$h/ca.pem" > "$dir/ca$n.pem" || fail "autorità della macchina $n non letta"
    cod=$(python3 -I -c 'import re, sys; t = open(sys.argv[1], "rb").read().decode("utf-8", "replace"); print(re.findall(r"il codice \x1b\[1;97m(\d{4}-\d{4})", t)[-1])' "$dir/vm$n.log")
    curl -sf --max-time 20 --cacert "$dir/ca$n.pem" -c "$dir/jar$n" -H 'Content-Type: application/json' \
        -d "{\"codice\":\"$cod\",\"utente\":\"admin\",\"nome\":\"Ada\",\"cognome\":\"Lovelace\",\"password\":\"password-di-prova\"}" \
        "$s/api/accesso/configura" >/dev/null || fail "accesso non configurato sulla macchina $n"
    key=$(curl -sf --max-time 20 --cacert "$dir/ca$n.pem" -b "$dir/jar$n" -H 'Content-Type: application/json' -d '{"nome":"prova"}' \
        "$s/api/utente/chiavi" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["chiave"])') || fail "chiave API non creata sulla macchina $n"
    eval "key$n=$key"
}
avvia 1 38080 38443 52:54:00:c1:00:01
avvia 2 39080 39443 52:54:00:c1:00:02
attendi "$dir/vm1.log" "HTTPS attivo" 120 || fail "la macchina 1 non ha attivato l'HTTPS"
attendi "$dir/vm2.log" "HTTPS attivo" 120 || fail "la macchina 2 non ha attivato l'HTTPS"
configura 1 "$a1" "$s1"
configura 2 "$a2" "$s2"

# Un modello sulla seconda macchina (nella sua RAM: niente SSD).
mkdir -p "$dir/web"
if [ -f "$modello_vero" ]; then
    ln -s "$(realpath "$modello_vero")" "$dir/web/$(basename "$modello_vero")"
    modello="$(basename "$modello_vero" .gguf)"
    vero=1
else
    head -c $((1 << 20)) /dev/urandom > "$dir/web/prova-nodo.gguf"
    modello="prova-nodo"
    vero=0
fi
python3 -m http.server 38000 --bind 127.0.0.1 --directory "$dir/web" >/dev/null 2>&1 &
web=$!
for _ in $(seq 1 20); do curl -s --max-time 1 -o /dev/null "http://127.0.0.1:38000/" && break; sleep 0.25; done
k2 -sf --max-time 5 -X POST --data "http://10.0.2.2:38000/$modello.gguf" "$s2/api/scarica" >/dev/null || fail "download del modello sulla macchina 2 rifiutato"
attendi "$dir/vm2.log" "Scaricato $modello.gguf|Download fallito" 300 || fail "modello non scaricato sulla macchina 2"
grep -qa "Scaricato $modello.gguf" "$dir/vm2.log" || fail "download del modello sulla macchina 2 fallito"
if [ "$vero" = 1 ]; then
    k2 -sf --max-time 5 -X POST -d "{\"file\":\"$modello.gguf\"}" "$s2/api/carica" >/dev/null || fail "caricamento rifiutato sulla macchina 2"
    attendi "$dir/vm2.log" "Prova di generazione|Modello non caricato" 300 || fail "modello non caricato sulla macchina 2"
fi
nome2=$(k2 -sf --max-time 5 "$s2/api/cluster" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["nome"])')
nome1=$(k1 -sf --max-time 5 "$s1/api/cluster" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["nome"])')
[ "$nome1" != "$nome2" ] || fail "le due macchine hanno lo stesso nome nel cluster: $nome1"

# Abbinamento dalla macchina 1: impronta della 2, codice sbagliato, poi quello giusto.
r=$(k1 -sf --max-time 30 -X POST -d '{"indirizzo":"10.0.2.2:39443","mio":"10.0.2.2:38443"}' "$s1/api/cluster/aggiungi") || fail "aggiunta del PC rifiutata"
impronta=$(python3 -I -c 'import json,sys; print(json.load(sys.stdin)["impronta"])' <<<"$r")
vera=$(curl -sf --max-time 5 "$a2/ca.pem" | openssl x509 -noout -fingerprint -sha256 | cut -d= -f2)
[ "$impronta" = "$vera" ] || fail "impronta mostrata $impronta invece di $vera"
attendi "$dir/vm2.log" "Abbinamento al cluster" 10 || fail "la macchina 2 non ha mostrato il codice"
codice=$(python3 -I - "$dir/vm2.log" <<'EOF'
import re, sys
t = open(sys.argv[1], "rb").read().decode("utf-8", "replace")
t = re.sub(r"\x1b\[[0-9;]*m", "", t)
print(re.findall(r"Abbinamento al cluster[^\n]*Codice (\d{4}-\d{4})", t)[-1])
EOF
)
r=$(k1 -s --max-time 30 -X POST -d '{"codice":"0000-0000"}' "$s1/api/cluster/conferma")
grep -q "codice di abbinamento sbagliato" <<<"$r" || fail "codice sbagliato non rifiutato: $r"
r=$(k1 -sf --max-time 30 -X POST -d "{\"codice\":\"$codice\"}" "$s1/api/cluster/conferma") || fail "abbinamento rifiutato"
grep -q "\"nome\":\"$nome2\"" <<<"$r" || fail "abbinamento: risposta inattesa $r"

# Stato: ognuna vede l'altra raggiungibile (richieste ogni 5 s).
stato() { "k$1" -sf --max-time 5 "$(eval echo "\$s$1")/api/cluster" | python3 -I -c 'import json,sys; n=json.load(sys.stdin)["nodi"]; print(" ".join(x["nome"] + ":" + str(x["raggiungibile"]) + ":" + str(x["modelli"]) for x in n))'; }
for _ in $(seq 1 30); do st1=$(stato 1); st2=$(stato 2); [[ "$st1" == "$nome2:True:1" && "$st2" == "$nome1:True:0" ]] && break; sleep 0.5; done
[ "$st1" = "$nome2:True:1" ] || fail "stato del cluster sulla macchina 1: '$st1'"
[ "$st2" = "$nome1:True:0" ] || fail "stato del cluster sulla macchina 2: '$st2'"

# Una chiave del cluster sconosciuta si rifiuta.
r=$(curl -s --max-time 5 --cacert "$dir/ca2.pem" -H "Authorization: Bearer allmn-000000" "$s2/api/cluster/nodo")
grep -q "chiave del cluster sconosciuta" <<<"$r" || fail "chiave del cluster sconosciuta accettata: $r"

# Elenco unito: il modello della 2 compare nella 1 (OpenAI e Ollama).
k1 -sf --max-time 5 "$s1/v1/models" | grep -q "\"id\":\"$modello\",\"object\":\"model\",\"owned_by\":\"all.llm ($nome2)\"" || fail "modello della macchina 2 assente da /v1/models della 1"
k1 -sf --max-time 5 "$s1/api/tags" | grep -q "\"name\":\"$modello\"" || fail "modello della macchina 2 assente da /api/tags della 1"

# Inoltro: la richiesta alla 1 per il modello della 2 la esegue la 2.
chat='{"model":"'"$modello"'","messages":[{"role":"user","content":"Qual è la capitale della Francia? Rispondi in una frase."}],"max_tokens":24,"temperature":0}'
r=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$chat" "$s1/v1/chat/completions")
if [ "$vero" = 1 ]; then
    grep -q "Parigi\|Paris" <<<"$r" || fail "risposta inoltrata inattesa: $r"
    # A flusso (SSE) e con l'API di Ollama.
    rs=$(k1 -sN --max-time 300 -X POST -H 'Content-Type: application/json' -d "${chat%\}},\"stream\":true}" "$s1/v1/chat/completions")
    grep -q "data: \[DONE\]" <<<"$rs" || fail "risposta a flusso inoltrata senza la fine: $(tail -c 300 <<<"$rs")"
    ro=$(k1 -s --max-time 300 -X POST -d '{"model":"'"$modello"'","messages":[{"role":"user","content":"Ciao"}],"stream":false,"options":{"num_predict":8}}' "$s1/api/chat")
    grep -q '"done":true' <<<"$ro" || fail "risposta Ollama inoltrata inattesa: $ro"
    nota="risposta vera di $modello dalla macchina 2 (anche a flusso e con l'API di Ollama)"
else
    attendi "$dir/vm2.log" "Caricamento di $modello.gguf chiesto da un client" 30 || fail "la richiesta non è arrivata alla macchina 2 (risposta: $r)"
    grep -q '"error"' <<<"$r" || fail "l'errore della macchina 2 non è tornato: $r"
    nota="richiesta arrivata alla macchina 2, errore del file finto tornato attraverso la 1"
fi
grep -qa "Cluster:.*non risponde" "$dir/vm1.log" && fail "la macchina 1 ha fatto da sola una richiesta da inoltrare"

# Modello diviso fra le due macchine (solo con il modello vero): la 1 fa gli strati 0-13, la 2
# gli altri e l'uscita. Stessi conti del modello intero: stessa risposta della 2 da sola.
divisa=""
if [ "$vero" = 1 ]; then
    domanda='{"model":"'"$modello"'","messages":[{"role":"user","content":"Scrivi una frase sul mare."}],"max_tokens":40,"temperature":0}'
    testo() { python3 -I -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'; }
    rif=$(k2 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$domanda" "$s2/v1/chat/completions" | testo) || fail "risposta di riferimento della macchina 2"
    # Anche una domanda di più blocchi (i blocchi prima dell'ultimo tornano senza logit).
    lunga=$(python3 -I -c 'import json,sys; t=" ".join(f"Frase {i}: il gatto {i} dorme sul divano {i % 5}." for i in range(12)); print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":t+" Quanti gatti ci sono?"}],"max_tokens":24,"temperature":0}))' "$modello")
    rif2=$(k2 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$lunga" "$s2/v1/chat/completions" | testo) || fail "risposta di riferimento lunga della macchina 2"
    k1 -sf --max-time 5 -X POST --data "http://10.0.2.2:38000/$modello.gguf" "$s1/api/scarica" >/dev/null || fail "download del modello sulla macchina 1 rifiutato"
    attendi "$dir/vm1.log" "Scaricato $modello.gguf|Download fallito" 300 || fail "modello non scaricato sulla macchina 1"
    k1 -sf --max-time 5 -X POST -d "{\"file\":\"$modello.gguf\",\"cluster\":\"$nome2\",\"primo\":14}" "$s1/api/carica" >/dev/null || fail "caricamento diviso rifiutato"
    attendi "$dir/vm1.log" "Prova di generazione|Modello non caricato" 300 || fail "modello diviso non caricato sulla macchina 1"
    grep -qa "Modello non caricato" "$dir/vm1.log" && fail "modello diviso non caricato: $(grep -a 'Modello non caricato' "$dir/vm1.log" | tail -1)"
    grep -qa "Parte di $modello.gguf per $nome1" "$dir/vm2.log" || fail "la macchina 2 non ha caricato la sua parte"
    div=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$domanda" "$s1/v1/chat/completions" | testo) || fail "risposta del modello diviso"
    [ "$div" = "$rif" ] || fail "modello diviso: '$div' invece di '$rif'"
    div2=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$lunga" "$s1/v1/chat/completions" | testo) || fail "risposta lunga del modello diviso"
    [ "$div2" = "$rif2" ] || fail "modello diviso, domanda di più blocchi: '$div2' invece di '$rif2'"
    # Una richiesta alla 2 la smista il cluster alla 1 (ha il modello); una già inoltrata la
    # 2 la rifiuta, perché sta calcolando la parte.
    r=$(k2 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$domanda" "$s2/v1/chat/completions" | testo) || fail "richiesta alla macchina 2 non smistata"
    [ "$r" = "$rif" ] || fail "richiesta alla macchina 2 smistata alla 1: '$r' invece di '$rif'"
    r=$(k2 -s --max-time 30 -X POST -H 'X-Allm-Inoltro: prova' -H 'Content-Type: application/json' -d "$domanda" "$s2/v1/chat/completions")
    grep -q "sta calcolando una parte" <<<"$r" || fail "la macchina 2 con la parte ha accettato una richiesta: $r"
    # Tre macchine: la 3 con l'accesso aperto (come un PC di prova avviato dalla rete: il codice
    # di abbinamento va anche nel registro). La 1 fa gli strati 0-8, la 2 gli strati 9-18 (in
    # mezzo: restituisce gli stati residui), la 3 il resto e l'uscita.
    avvia 3 40080 40443 52:54:00:c1:00:03
    a3="http://127.0.0.1:40080"
    attendi "$dir/vm3.log" "HTTPS attivo" 120 || fail "la macchina 3 non ha attivato l'HTTPS"
    curl -sf --max-time 5 -X POST --data "http://10.0.2.2:38000/$modello.gguf" "$a3/api/scarica" >/dev/null || fail "download del modello sulla macchina 3 rifiutato"
    attendi "$dir/vm3.log" "Scaricato $modello.gguf|Download fallito" 300 || fail "modello non scaricato sulla macchina 3"
    nome3=$(curl -sf --max-time 5 "$a3/api/cluster" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["nome"])')
    k1 -sf --max-time 30 -X POST -d '{"indirizzo":"10.0.2.2:40443","mio":"10.0.2.2:38443"}' "$s1/api/cluster/aggiungi" >/dev/null || fail "aggiunta della macchina 3 rifiutata"
    codice3=""
    for _ in $(seq 1 20); do
        codice3=$(curl -s --max-time 5 "$a3/api/registro" | python3 -I -c 'import re,sys; t=re.sub(r"\x1b\[[0-9;]*m","",sys.stdin.read()); c=re.findall(r"Codice (\d{4}-\d{4})",t); print(c[-1] if c else "")')
        [ -n "$codice3" ] && break
        sleep 0.5
    done
    [ -n "$codice3" ] || fail "con l'accesso aperto il codice di abbinamento non è nel registro della macchina 3"
    k1 -sf --max-time 30 -X POST -d "{\"codice\":\"$codice3\"}" "$s1/api/cluster/conferma" >/dev/null || fail "abbinamento della macchina 3 rifiutato"
    vede3() { k1 -sf --max-time 5 "$s1/api/cluster" | python3 -I -c 'import json,sys; print(int(any(n["nome"]==sys.argv[1] and n["raggiungibile"] and n["modelli"]==1 for n in json.load(sys.stdin)["nodi"])))' "$nome3"; }
    for _ in $(seq 1 30); do [ "$(vede3)" = 1 ] && break; sleep 0.5; done
    [ "$(vede3)" = 1 ] || fail "la macchina 1 non vede il modello della 3"
    carica3() { # carica3 JSON: caricamento diviso dalla 1, attesa della fine
        local prima
        prima=$(conta "$dir/vm1.log" "Prova di generazione|Modello non caricato")
        k1 -sf --max-time 5 -X POST -d "$1" "$s1/api/carica" >/dev/null || fail "caricamento diviso rifiutato: $1"
        attendi_dopo "$dir/vm1.log" "Prova di generazione|Modello non caricato" 300 "$prima" || fail "modello diviso non caricato: $1"
        [ "$(conta "$dir/vm1.log" "Modello non caricato")" = 0 ] || fail "modello diviso non caricato: $(grep -a 'Modello non caricato' "$dir/vm1.log" | tail -1)"
    }
    carica3 "{\"file\":\"$modello.gguf\",\"cluster\":[\"$nome2\",\"$nome3\"],\"confini\":[9,19]}"
    grep -qa "per $nome1: CPU strati 9-18, contesto" "$dir/vm2.log" || fail "la macchina 2 non ha caricato gli strati 9-18"
    grep -qa "per $nome1: CPU strati 19-27 e l'uscita" "$dir/vm3.log" || fail "la macchina 3 non ha caricato gli strati 19-27"
    div=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$domanda" "$s1/v1/chat/completions" | testo) || fail "risposta del modello diviso fra tre"
    [ "$div" = "$rif" ] || fail "modello diviso fra tre: '$div' invece di '$rif'"
    div2=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$lunga" "$s1/v1/chat/completions" | testo) || fail "risposta lunga del modello diviso fra tre"
    [ "$div2" = "$rif2" ] || fail "modello diviso fra tre, domanda di più blocchi: '$div2' invece di '$rif2'"
    # Confini scelti dalla 1: senza GPU tutto alla sua CPU, tranne l'ultimo strato e l'uscita
    # alla 3; la 2 non serve e torna al suo modello dopo la preparazione.
    prima=$(conta "$dir/vm2.log" "Preparazione di $modello.gguf per $nome1 tolta")
    carica3 "{\"file\":\"$modello.gguf\",\"cluster\":[\"$nome2\",\"$nome3\"]}"
    attendi_dopo "$dir/vm2.log" "Preparazione di $modello.gguf per $nome1 tolta" 30 "$prima" || fail "la macchina 2 non è stata liberata"
    grep -qa "per $nome1: CPU strati 27-27 e l'uscita" "$dir/vm3.log" || fail "la macchina 3 non ha caricato l'ultimo strato"
    div=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "$domanda" "$s1/v1/chat/completions" | testo) || fail "risposta con i confini automatici"
    [ "$div" = "$rif" ] || fail "confini automatici: '$div' invece di '$rif'"
    # Modello in tre file (come quelli oltre 50 GB di Hugging Face), diviso fra le tre macchine:
    # ogni macchina ha tutti i pezzi; le parti la 2 e la 3 le leggono da pezzi diversi.
    python3 "$(dirname "$0")/gguf-dividi.py" "$modello_vero" 3 "$dir/web" >/dev/null || fail "modello non diviso in pezzi"
    pezzo() { echo "$modello-0000$1-of-00003.gguf"; }
    for k in 1 2 3; do
        p=$(pezzo $k)
        for n in 1 2 3; do
            case $n in 1) c="k1"; u="$s1";; 2) c="k2"; u="$s2";; 3) c="curl"; u="$a3";; esac
            $c -sf --max-time 5 -X POST --data "http://10.0.2.2:38000/$p" "$u/api/scarica" >/dev/null || fail "download di $p sulla macchina $n rifiutato"
            attendi "$dir/vm$n.log" "Scaricato $p|Download fallito" 300 || fail "$p non scaricato sulla macchina $n"
        done
    done
    # La 1 deve vedere i pezzi nuovi delle altre due (stato ogni 5 s): due modelli (il file intero
    # e il primo pezzo) e due pezzi dopo il primo per macchina.
    vedono() { k1 -sf --max-time 5 "$s1/api/cluster" | python3 -I -c 'import json,sys; print(int(all(n["modelli"]==2 and n["pezzi"]==2 for n in json.load(sys.stdin)["nodi"] if n["nome"] in sys.argv[1:])))' "$nome2" "$nome3"; }
    for _ in $(seq 1 30); do [ "$(vedono)" = 1 ] && break; sleep 0.5; done
    carica3 "{\"file\":\"$(pezzo 1)\",\"cluster\":[\"$nome2\",\"$nome3\"],\"confini\":[9,19]}"
    grep -qa "Parte di $(pezzo 1) per $nome1: CPU strati 9-18, contesto" "$dir/vm2.log" || fail "la macchina 2 non ha caricato gli strati 9-18 del modello in pezzi"
    # Il modello in pezzi si chiama come il primo pezzo (senza .gguf).
    id_p="${modello}-00001-of-00003"
    prima=$(conta "$dir/vm1.log" "Caricamento di")
    div=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "${domanda/\"$modello\"/\"$id_p\"}" "$s1/v1/chat/completions" | testo) || fail "risposta del modello in pezzi diviso fra tre"
    [ "$div" = "$rif" ] || fail "modello in pezzi diviso fra tre: '$div' invece di '$rif'"
    div2=$(k1 -s --max-time 300 -X POST -H 'Content-Type: application/json' -d "${lunga/\"$modello\"/\"$id_p\"}" "$s1/v1/chat/completions" | testo) || fail "risposta lunga del modello in pezzi"
    [ "$div2" = "$rif2" ] || fail "modello in pezzi, domanda di più blocchi: '$div2' invece di '$rif2'"
    [ "$(conta "$dir/vm1.log" "Caricamento di")" = "$prima" ] || fail "la macchina 1 ha caricato un altro modello durante le domande al modello in pezzi"
    grep -qa "Prova di generazione.*allm-0002, allm-0003" "$dir/vm1.log" || fail "il modello in pezzi non è diviso fra le tre macchine"
    # Tolto il modello dalla 1, le altre liberano le loro parti; poi la 3 esce dal cluster.
    prima=$(conta "$dir/vm3.log" "Parte di $(pezzo 1) per $nome1 \(strati 19-27\) tolta")
    k1 -sf --max-time 30 -X POST --data "$(pezzo 1)" "$s1/api/elimina" >/dev/null || fail "eliminazione del modello in pezzi sulla macchina 1 rifiutata"
    attendi_dopo "$dir/vm3.log" "Parte di $(pezzo 1) per $nome1 \(strati 19-27\) tolta" 30 "$prima" || fail "la macchina 3 non ha tolto la sua parte"
    attendi "$dir/vm3.log" "Parte di $modello.gguf per $nome1 \(strati 27-27\) tolta" 5 || fail "la macchina 3 non ha tolto la parte dei confini automatici"
    # Come prima delle prove seguenti: la 1 senza il modello (eliminato il primo pezzo, anche gli
    # altri pezzi non ci sono più).
    k1 -sf --max-time 5 "$s1/api/stato" | grep -q "$(pezzo 2)" && fail "eliminato il primo pezzo, gli altri sono rimasti sulla macchina 1"
    k1 -sf --max-time 30 -X POST --data "$modello.gguf" "$s1/api/elimina" >/dev/null || fail "eliminazione di $modello.gguf sulla macchina 1 rifiutata"
    attendi "$dir/vm2.log" "Parte di $modello.gguf per $nome1 \(strati 14-27\) tolta" 5 || fail "la macchina 2 non ha tolto la parte della prova con due"
    k1 -sf --max-time 30 -X POST -d "{\"nome\":\"$nome3\"}" "$s1/api/cluster/togli" >/dev/null || fail "macchina 3 non tolta dal cluster"
    kill "${pids[2]}"
    wait "${pids[2]}" 2>/dev/null || true
    divisa=", modello diviso fra due (strati 0-13 sulla 1, 14-27 sulla 2) e fra tre (0-8, 9-18, 19-27 e confini automatici, anche con il modello in tre file) con le stesse risposte della 2 da sola (anche una domanda di più blocchi), parti liberate, codice di abbinamento nel registro con l'accesso aperto"
fi

# Richiesta già inoltrata: non si inoltra di nuovo (la 1 non ha il modello: risponde lei).
r=$(k1 -s --max-time 30 -X POST -H 'X-Allm-Inoltro: prova' -d "$chat" "$s1/v1/chat/completions")
grep -q '"error"' <<<"$r" || fail "richiesta già inoltrata inoltrata di nuovo: $r"

# La 2 sparisce: la richiesta la fa la 1 (e lo annota). Prima la 1 deve vedere la 2 libera
# (con la parte caricata lo smistamento la salta) e appena controllata: lo stato si chiede ogni
# 5 s, e un controllo fallito fra lo spegnimento e la richiesta la segnerebbe irraggiungibile
# (la 1 servirebbe la richiesta da sola, senza passare dal ripiego che si vuole provare).
libera() { k1 -sf --max-time 5 "$s1/api/cluster" | python3 -I -c 'import json,sys; n=json.load(sys.stdin)["nodi"]; print(int(bool(n) and n[0]["raggiungibile"] and n[0]["parte"] is None and n[0]["visto_s"] == 0))'; }
for _ in $(seq 1 100); do [ "$(libera)" = 1 ] && break; sleep 0.2; done
kill "${pids[1]}"
wait "${pids[1]}" 2>/dev/null || true
k1 -s --max-time 60 -X POST -d "$chat" "$s1/v1/chat/completions" >/dev/null
attendi "$dir/vm1.log" "Cluster: $nome2 non risponde" 20 || fail "nessun ripiego sulla macchina 1 con la 2 spenta (stato del cluster sulla 1: $(k1 -s --max-time 5 "$s1/api/cluster"))"

# Rimozione: riaccesa la 2 (stesso disco, la RAM è vuota), la 1 la toglie e la 2 toglie la 1.
# Il registro di prima si sposta: altrimenti l'attesa qui sotto lo trova ancora pieno.
mv "$dir/vm2.log" "$dir/vm2-prima.log"
avvia 2 39080 39443 52:54:00:c1:00:02
attendi "$dir/vm2.log" "HTTPS attivo" 120 || fail "la macchina 2 riaccesa non ha attivato l'HTTPS"
configura 2 "$a2" "$s2"
# Senza SSD la 2 ha perso l'abbinamento: si rifà, poi si toglie.
r=$(k1 -sf --max-time 30 -X POST -d '{"indirizzo":"10.0.2.2:39443","mio":"10.0.2.2:38443"}' "$s1/api/cluster/aggiungi") || fail "seconda aggiunta rifiutata"
attendi "$dir/vm2.log" "Abbinamento al cluster" 10 || fail "la macchina 2 riaccesa non ha mostrato il codice"
codice=$(python3 -I - "$dir/vm2.log" <<'EOF'
import re, sys
t = open(sys.argv[1], "rb").read().decode("utf-8", "replace")
t = re.sub(r"\x1b\[[0-9;]*m", "", t)
print(re.findall(r"Abbinamento al cluster[^\n]*Codice (\d{4}-\d{4})", t)[-1])
EOF
)
k1 -sf --max-time 30 -X POST -d "{\"codice\":\"$codice\"}" "$s1/api/cluster/conferma" >/dev/null || fail "secondo abbinamento rifiutato"
[ -n "$(stato 2)" ] || fail "la macchina 2 non ha la 1 nell'elenco"
k1 -sf --max-time 5 -X POST -d "{\"nome\":\"$nome2\"}" "$s1/api/cluster/togli" >/dev/null || fail "rimozione rifiutata"
for _ in $(seq 1 20); do st2=$(stato 2); [ -z "$st2" ] && break; sleep 0.5; done
[ -z "$(stato 1)" ] || fail "la macchina 1 ha ancora la 2"
[ -z "$st2" ] || fail "la macchina 2 non ha tolto la 1 ('$st2')"

echo "OK cluster: accesso configurato su tutte e due, abbinamento con codice e impronta (codice sbagliato rifiutato), stato reciproco, chiave sconosciuta rifiutata, elenco unito dei modelli, $nota, nessun doppio inoltro, ripiego con l'altra macchina spenta, rimozione da tutte e due le parti$divisa"
