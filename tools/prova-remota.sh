#!/usr/bin/env bash
# Prova all.llm su un PC remoto con Linux, via SSH, senza chiavetta.
#
# Il PC remoto deve avere `allm-prova` installato (vedi docs/HARDWARE-TESTING.it.md).
# Lo script copia build/allm.efi, fa riavviare il PC remoto in all.llm, attende
# che torni su Linux e scarica il registro di avvio in build/remoto/.
#
# Uso: tools/prova-remota.sh utente@host [secondi]
#
# Mentre all.llm è in esecuzione il PC di sviluppo prova il catalogo dei modelli
# (HTTPS verso Hugging Face). Con ALLM_HTTPS_DOWNLOAD=1 gli fa anche scaricare
# Qwen3-0.6B Q8_0 da Hugging Face, con verifica SHA-256.
#
# Con ALLM_MODELLO=percorso/modello.gguf gli fa scaricare il modello dal PC di
# sviluppo, lo fa caricare e gli pone una domanda tramite l'API compatibile OpenAI.
#
# Con ALLM_NVIDIA="passo1 passo2" gli manda i firmware GSP della GPU NVIDIA e
# fa eseguire quei passi del driver (tools/gpu-nvidia.sh).
#
# Con ALLM_IOMMU=1 salva lo stato dell'IOMMU (build/remoto/iommu.json) e ne prova la
# protezione: un SSD legge un blocco verso una pagina di sola lettura del kernel.
set -euo pipefail

host="${1:?uso: prova-remota.sh utente@host [secondi]}"
secs="${2:-30}"
if { [ -n "${ALLM_MODELLO:-}" ] || [ -n "${ALLM_HTTPS_DOWNLOAD:-}" ] || [ -n "${ALLM_NVIDIA:-}" ]; } && [ "$secs" -lt 150 ]; then
    secs=150 # tempo per download, caricamento e risposta
fi
efi="build/allm.efi"
out="build/remoto"
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=2 -o ServerAliveCountMax=2)
rssh() { ssh "${ssh_opts[@]}" "$host" "$@"; }

[ -f "$efi" ] || { echo "Manca $efi: esegui prima 'make'" >&2; exit 1; }
mkdir -p "$out"
rm -f "$out/boot-log.txt"

rssh 'command -v allm-prova >/dev/null || test -x /usr/local/sbin/allm-prova' ||
    { echo "allm-prova non è installato su $host" >&2; exit 1; }
rssh 'sudo -n /usr/local/sbin/allm-prova stato >/dev/null' ||
    { echo "Su $host manca l'autorizzazione sudo senza password per allm-prova" >&2; exit 1; }

# Ricevitore della console di rete: registra tutto quello che all.llm trasmette.
rm -f "$out/console-rete.txt"
python3 "$(dirname "$0")/console-rete.py" --silenzioso --file "$out/console-rete.txt" &
listener=$!
trap 'kill $listener 2>/dev/null || true' EXIT

boot_id=$(rssh 'cat /proc/sys/kernel/random/boot_id')
rssh 'mkdir -p ~/allm-prova'
scp -q "${ssh_opts[@]}" "$efi" "$host:allm-prova/allm.efi"
# La connessione può chiudersi durante lo spegnimento: conta il messaggio, non il codice d'uscita.
avvio=$(rssh "sudo -n /usr/local/sbin/allm-prova avvia $secs" 2>&1) || true
echo "$avvio"
if ! grep -q "Prossimo avvio (una sola volta)" <<<"$avvio" || grep -qE "Riavvio (rifiutato|non eseguito)" <<<"$avvio"; then
    echo "PROVA NON AVVIATA: il PC remoto non si è riavviato." >&2
    exit 1
fi
t0=$(date +%s)
echo "Il PC remoto si riavvia in all.llm (ritorno automatico dopo $secs s)..."

# Indirizzo di all.llm, letto dalla console di rete.
aip=""
wait_ip() {
    for _ in $(seq 1 120); do
        aip=$(sed -n 's/.*Rete configurata via DHCP: indirizzo IP \([0-9.]*\).*/\1/p' "$out/console-rete.txt" 2>/dev/null | tail -1)
        [ -n "$aip" ] && return 0
        sleep 1
    done
    echo "all.llm non ha ottenuto un indirizzo DHCP"
    return 1
}

# HTTPS: catalogo di Hugging Face e, a richiesta, download con SHA-256.
https_test() {
    local r stato
    if r=$(curl -sf --max-time 60 "http://$aip/api/catalogo/hf?q=qwen3"); then
        echo "HTTPS: catalogo Hugging Face OK ($(grep -o '"repo"' <<<"$r" | wc -l) repository)"
    else
        echo "HTTPS: catalogo Hugging Face NON riuscito: $(curl -s --max-time 60 "http://$aip/api/catalogo/hf?q=qwen3")"
    fi
    [ -n "${ALLM_HTTPS_DOWNLOAD:-}" ] || return 0
    curl -sf --max-time 5 -X POST -d '{"fonte":"hf","repo":"Qwen/Qwen3-0.6B-GGUF","file":"Qwen3-0.6B-Q8_0.gguf","sha256":"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"}' \
        "http://$aip/api/scarica" >/dev/null || true
    for _ in $(seq 1 240); do
        stato=$(curl -sf --max-time 5 "http://$aip/api/stato" | python3 -c "import json,sys; d=json.load(sys.stdin)['download']; print(d['stato'] if d else '')" 2>/dev/null || true)
        [ "$stato" = "completato" ] || [ "$stato" = "fallito" ] && break
        sleep 0.5
    done
    echo "HTTPS: download da Hugging Face: ${stato:-nessuna risposta}"
    grep -E "Scaricato Qwen3|Download fallito" "$out/console-rete.txt" | tail -1 || true
}

# GPU NVIDIA (driver a tappe): rapporto e VBIOS in build/remoto/; ricerca nel registro Ollama.
extra_test() {
    if curl -sf --max-time 10 "http://$aip/api/nvidia" -o "$out/nvidia.txt" && [ -s "$out/nvidia.txt" ]; then
        echo "GPU NVIDIA: rapporto in $out/nvidia.txt"
        sed 's/^/  /' "$out/nvidia.txt"
        curl -sf --max-time 30 "http://$aip/api/nvidia/vbios" -o "$out/nvidia-vbios.rom" &&
            echo "GPU NVIDIA: VBIOS di $(stat -c %s "$out/nvidia-vbios.rom") byte in $out/nvidia-vbios.rom"
    fi
    local r
    r=$(curl -s --max-time 60 "http://$aip/api/catalogo/ollama/cerca?modello=qwen3&tag=8b")
    echo "Ricerca Ollama: $(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["modello"]+":"+d["tag"], d["famiglia"], d["formato"], len(d["versioni"]), "versioni -", d["motivo"])' "$r" 2>/dev/null || echo "NON riuscita: $r")"
}

# Prova del modello mentre all.llm è in esecuzione.
model_test() {
    local remote_ip="${host#*@}" myip name dir web stato
    myip=$(ip -4 route get "$remote_ip" | sed -n 's/.* src \([0-9.]*\).*/\1/p')
    name=$(basename "$ALLM_MODELLO")
    # Cartella temporanea con il solo modello (build/ contiene anche la chiave degli
    # aggiornamenti nell'immagine della chiavetta di installazione).
    dir=$(mktemp -d)
    ln -s "$(cd "$(dirname "$ALLM_MODELLO")" && pwd)/$name" "$dir/"
    echo "all.llm è raggiungibile a http://$aip/ - invio del modello $name da $myip"
    python3 -m http.server 18000 --bind "$myip" --directory "$dir" >/dev/null 2>&1 &
    web=$!
    sleep 1
    curl -sf --max-time 5 -X POST --data "http://$myip:18000/$name" "http://$aip/api/scarica" >/dev/null || true
    # Attese proporzionali al modello (almeno 2 minuti; 20 MB/s per scaricarlo e caricarlo).
    local attesa=$(( $(stat -L -c %s "$ALLM_MODELLO") / 20000000 + 120 ))
    for _ in $(seq 1 $((attesa * 2))); do
        stato=$(curl -sf --max-time 5 "http://$aip/api/stato" | python3 -c "import json,sys; d=json.load(sys.stdin)['download']; print(d['stato'] if d else '')" 2>/dev/null || true)
        [ "$stato" = "completato" ] || [ "$stato" = "fallito" ] && break
        sleep 0.5
    done
    kill $web 2>/dev/null || true
    rm -rf "$dir"
    echo "Download: ${stato:-nessuna risposta da all.llm} ($(curl -sf --max-time 5 "http://$aip/api/stato" | python3 -c "import json,sys; d=json.load(sys.stdin)['download']; print(round(d.get('media_bps',0)/1e6), 'MB/s in', d.get('secondi'), 's')" 2>/dev/null))"
    [ "$stato" = "completato" ] || return 0
    curl -sf --max-time 5 -X POST --data "$name" "http://$aip/api/carica" >/dev/null || true
    for _ in $(seq 1 "$attesa"); do grep -qE "Prova di generazione|Modello non caricato" "$out/console-rete.txt" && break; sleep 1; done
    python3 "$(dirname "$0")/verifica-api.py" --openai "http://$aip" --ollama "http://$aip:11434" \
        --modello "${name%.gguf}" 2>&1 | tee "$out/verifica-api.txt" || true
}
if wait_ip; then
    echo "all.llm è raggiungibile a http://$aip/"
    extra_test
    if [ -n "${ALLM_ACPI:-}" ]; then
        "$(dirname "$0")/acpi-tabelle.sh" "http://$aip" || echo "tabelle ACPI non scaricate"
    fi
    # IOMMU: stato e prova della protezione (un SSD scrive in una pagina di sola lettura).
    if [ -n "${ALLM_IOMMU:-}" ]; then
        curl -sf --max-time 5 -X POST "http://$aip/api/iommu/prova" >/dev/null || true
        sleep 2
        curl -sf --max-time 10 "http://$aip/api/iommu" -o "$out/iommu.json" || true
        python3 -c '
import json, sys
j = json.load(open(sys.argv[1]))
print("IOMMU:", j.get("tipo"), j.get("modo"), "- tabelle:", j.get("tabelle"))
print("  prova:", j.get("prova"))
for u in j.get("unita", []):
    print("  unità", u["dispositivo"], u["descrizione"], "attiva" if u["attiva"] else "spenta", "-", u["eventi"], "eventi", u["ultimi"][-3:])
' "$out/iommu.json" 2>/dev/null || echo "IOMMU: stato non letto"
    fi
    if [ -n "${ALLM_NVIDIA:-}" ]; then
        "$(dirname "$0")/gpu-nvidia.sh" "http://$aip" firmware || true
        for p in $ALLM_NVIDIA; do
            # I passi "modello*" usano il modello caricato: dopo model_test.
            case "$p" in firmware|modello*) continue ;; esac
            "$(dirname "$0")/gpu-nvidia.sh" "http://$aip" "$p" || true
        done
        curl -sf --max-time 10 "http://$aip/api/nvidia" -o "$out/nvidia.txt" || true
    fi
    https_test
    if [ -n "${ALLM_MODELLO:-}" ]; then
        model_test
        for p in ${ALLM_NVIDIA:-}; do
            case "$p" in modello*) "$(dirname "$0")/gpu-nvidia.sh" "http://$aip" "$p" || true ;; esac
        done
        [ -z "${ALLM_NVIDIA:-}" ] || curl -sf --max-time 10 "http://$aip/api/nvidia" -o "$out/nvidia.txt" || true
    fi
    # Stato come lo vede la pagina (GPU con VRAM usata e sensori).
    curl -sf --max-time 10 "http://$aip/api/stato" -o "$out/stato.json" || true
    # Prove finite: all.llm si riavvia subito invece di aspettare tutti i secondi.
    curl -sf --max-time 5 -X POST "http://$aip/api/prova/fine" >/dev/null &&
        echo "Prove finite dopo $(($(date +%s) - t0)) s: all.llm si riavvia."
fi

# Attende lo spegnimento...
for _ in $(seq 1 60); do
    rssh true 2>/dev/null || break
    sleep 1
done
# ...e il ritorno su Linux.
deadline=$((secs + 300))
while :; do
    if new_id=$(rssh 'cat /proc/sys/kernel/random/boot_id' 2>/dev/null) && [ "$new_id" != "$boot_id" ]; then
        break
    fi
    if [ $(($(date +%s) - t0)) -gt "$deadline" ]; then
        echo "Il PC non è tornato su Linux entro $deadline s: all.llm si è probabilmente fermato." >&2
        echo "Guarda lo schermo (foto), poi spegni tenendo premuto il pulsante di accensione." >&2
        exit 1
    fi
    sleep 5
done
echo "Di nuovo su Linux dopo $(($(date +%s) - t0)) s."
kill $listener 2>/dev/null || true
trap - EXIT
if [ -s "$out/console-rete.txt" ]; then
    echo "Console di rete: $(wc -l < "$out/console-rete.txt") righe ricevute ($out/console-rete.txt). Dopo l'uscita dal firmware:"
    echo "------------------------------------------------------------"
    sed -n '/Servizi di boot chiusi/,$p' "$out/console-rete.txt"
    echo "------------------------------------------------------------"
else
    echo "Console di rete: nessun messaggio ricevuto."
fi

if ! rssh 'sudo -n /usr/local/sbin/allm-prova registro' > "$out/boot-log.txt" 2>/dev/null || [ ! -s "$out/boot-log.txt" ]; then
    echo "PROVA FALLITA: registro di avvio assente (all.llm non è partito? il firmware ha ignorato BootNext?)" >&2
    exit 1
fi
echo "Registro: $out/boot-log.txt"
echo "------------------------------------------------------------"
grep -E '^\s+\[ (ok|!!) \]' "$out/boot-log.txt" || true
echo "------------------------------------------------------------"
missing=0
for needle in "Processore" "Dispositivi PCI" "GFLOPS (risultato corretto)" "Modalità prova"; do
    grep -q "$needle" "$out/boot-log.txt" || { echo "manca: $needle" >&2; missing=1; }
done
if grep -q "risultato ERRATO" "$out/boot-log.txt"; then missing=1; fi
[ "$missing" -eq 0 ] || { echo "PROVA FALLITA: registro incompleto o con errori" >&2; exit 1; }
if grep -q "ALLM-BOOT-OK" "$out/console-rete.txt" 2>/dev/null; then
    echo "PROVA REMOTA SUPERATA: avvio, rilevamento, uscita dal firmware, console di rete e riavvio automatico riusciti."
else
    echo "PROVA REMOTA SUPERATA (senza console di rete): avvio, rilevamento, uscita dal firmware e riavvio automatico riusciti."
fi
