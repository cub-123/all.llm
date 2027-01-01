#!/usr/bin/env bash
# Avvia all.llm in una macchina virtuale QEMU con firmware UEFI (OVMF).
#
# Uso:
#   tools/qemu.sh run  <immagine.img>   finestra grafica + seriale sul terminale
#   tools/qemu.sh test <immagine.img>   prova automatica senza finestra: attende
#                                       la fine dell'avvio, salva uno screenshot
#                                       e verifica il registro scritto sul disco.
#
# La chiavetta è emulata come disco USB, come su un PC reale.
set -euo pipefail

mode="${1:?uso: qemu.sh run|test immagine.img}"
img="${2:?manca il file immagine}"
build="$(dirname "$img")"
timeout_s="${ALLM_TEST_TIMEOUT:-120}"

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
cp "$ovmf_vars" "$build/ovmf_vars.fd"

if [ -w /dev/kvm ] && [ -z "${ALLM_NO_KVM:-}" ]; then
    accel=(-enable-kvm -cpu host)
else
    echo "(KVM non disponibile: emulazione software, più lenta)"
    accel=(-cpu max)
fi

# Disco NVMe vuoto, solo per verificare che venga rilevato. Code dichiarate da 65 536 posti
# (MQES = 0xffff, come alcuni SSD veri): il driver non deve fare il conto in 16 bit. La
# proprietà mqes c'è solo nelle QEMU recenti (non in quella di Ubuntu 24.04 della CI).
nvme_opts=""
nvme_help=$(qemu-system-x86_64 -device nvme,help 2>/dev/null || true)
if [[ "$nvme_help" == *mqes* ]]; then
    nvme_opts=",mqes=65535"
fi
[ -f "$build/nvme.img" ] || truncate -s 64M "$build/nvme.img"
# IOMMU AMD-Vi emulata: all.llm la attiva (DMA libero per rete, NVMe e video, bloccato per
# gli altri) e tutto il DMA delle prove passa di lì. Le QEMU recenti traducono il DMA dei
# dispositivi emulati solo con dma-remap=on; quella della CI non ha la proprietà.
iommu_help=$(qemu-system-x86_64 -device amd-iommu,help 2>/dev/null || true)
iommu=()
if [[ "$iommu_help" == *dma-remap* ]]; then
    iommu=(-device amd-iommu,dma-remap=on)
elif [[ "$iommu_help" == *amd-iommu* ]]; then
    iommu=(-device amd-iommu)
fi

args=(
    -machine q35 "${iommu[@]}" -m "${ALLM_QEMU_MEM:-4G}" -smp "${ALLM_QEMU_CPUS:-4}" "${accel[@]}"
    -drive if=pflash,format=raw,readonly=on,file="$ovmf_code"
    -drive if=pflash,format=raw,file="$build/ovmf_vars.fd"
    -device qemu-xhci,id=xhci
    -drive if=none,id=usbstick,format=raw,file="$img"
    -device usb-storage,bus=xhci.0,drive=usbstick,bootindex=0
    -drive if=none,id=nvme0,format=raw,file="$build/nvme.img"
    -device "nvme,serial=allm-test,drive=nvme0$nvme_opts"
    -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${ALLM_HTTP_PORT:-18080}-:80,hostfwd=tcp:127.0.0.1:${ALLM_OLLAMA_PORT:-18434}-:11434,hostfwd=tcp:127.0.0.1:${ALLM_HTTPS_PORT:-18443}-:443" -device e1000e,netdev=net0
    -netdev user,id=net1 -device virtio-net-pci,netdev=net1
    -device isa-debug-exit,iobase=0xf4,iosize=0x04
)

http_port="${ALLM_HTTP_PORT:-18080}"
web_port="${ALLM_WEB_PORT:-18000}"
# Prove di rete a sistema avviato: DHCP, pagina web, API, download con SHA-256.
net_checks() {
    local log="$1" api="http://127.0.0.1:$http_port"
    for _ in $(seq 1 60); do grep -q "Rete configurata via DHCP" "$log" && break; sleep 0.5; done
    grep -q "Rete configurata via DHCP" "$log" || { net_result="DHCP non riuscito"; return; }
    curl -sf --max-time 5 "$api/api/stato" > "$build/stato.json" || { net_result="API /api/stato non raggiungibile"; return; }
    # Prima si salva la pagina, poi la si controlla: con "curl | grep -q" e
    # pipefail, grep può chiudere il canale mentre curl scrive ancora.
    local page
    page=$(curl -sf --max-time 5 "$api/") || { net_result="pagina web non raggiungibile"; return; }
    grep -q "all<span>.llm" <<<"$page" || { net_result="pagina web non valida"; return; }
    page=$(curl -sf --max-time 5 "http://127.0.0.1:${ALLM_OLLAMA_PORT:-18434}/") || { net_result="porta Ollama non raggiungibile"; return; }
    grep -q "Ollama is running" <<<"$page" || { net_result="porta Ollama: risposta non valida"; return; }
    page=$(curl -sf --max-time 5 "http://127.0.0.1:${ALLM_OLLAMA_PORT:-18434}/api/tags") || { net_result="Ollama /api/tags non raggiungibile"; return; }
    grep -q '"models"' <<<"$page" || { net_result="Ollama /api/tags non valido"; return; }
    # App create dall'AI (senza modello: codice già scritto): creazione, dati, nuova
    # versione, annullamento, eliminazione.
    local appres
    appres=$(python3 -I - "$api" <<'PY'
import json, sys, urllib.request
api = sys.argv[1]
def call(path, body=None):
    req = urllib.request.Request(api + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)
try:
    a = call("/api/app", {"descrizione": "prova", "codice": "<!DOCTYPE html><html><head><title>Prova QEMU</title></head><body>v1</body></html>"})["app"]
    assert a["id"] == "prova-qemu" and a["versione"] == 1, a
    call("/api/app/prova-qemu/dati", {"chiave": "conteggio", "valore": {"n": 3, "testo": "è ok"}})
    assert call("/api/app/prova-qemu/dati?chiave=conteggio")["valore"] == {"n": 3, "testo": "è ok"}
    assert call("/api/app/prova-qemu/dati")["chiavi"] == ["conteggio"]
    assert call("/api/app/prova-qemu/codice", {"codice": "<html><body>v2</body></html>"})["app"]["versione"] == 2
    assert call("/api/app/prova-qemu/annulla", {})["app"]["versione"] == 1
    assert "v1" in call("/api/app/prova-qemu")["codice"]
    call("/api/app/prova-qemu/elimina", {})
    assert call("/api/app")["app"] == []
    print("ok")
except Exception as e:
    print("errore:", repr(e)[:300])
PY
)
    [ "$appres" = "ok" ] || { net_result="API delle app: $appres"; return; }
    # Programmi che girano nel sistema (senza modello: codice già scritto in WAT): errore
    # dell'assemblatore con la riga, creazione, tre esecuzioni con i dati salvati, carburante
    # esaurito, eliminazione.
    local progres
    progres=$(python3 -I - "$api" <<'PY'
import json, sys, time, urllib.request, urllib.error
api = sys.argv[1]
def call(path, body=None):
    req = urllib.request.Request(api + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)
conta = """;; name: Contatore QEMU
(data (i32.const 1024) "n\00")
(data (i32.const 1040) "volte: \00")
(func (export "run") (local $c i32) (local $p i32)
  (if (i32.lt_s (call $get (i32.const 1024) (i32.const 1) (i32.const 2048) (i32.const 4)) (i32.const 0))
    (then (i32.store (i32.const 2048) (i32.const 0))))
  (local.set $c (i32.add (i32.load (i32.const 2048)) (i32.const 1)))
  (i32.store (i32.const 2048) (local.get $c))
  (drop (call $set (i32.const 1024) (i32.const 1) (i32.const 2048) (i32.const 4)))
  (local.set $p (call $copy (i32.const 4096) (i32.const 1040) (call $strlen (i32.const 1040))))
  (local.set $p (call $itoa (i64.extend_i32_u (local.get $c)) (local.get $p)))
  (call $result (i32.const 4096) (i32.sub (local.get $p) (i32.const 4096))))"""
try:
    st, j = call("/api/programmi/codice", {"sorgente": "(func (export \"run\")\n  i32.addd)"})
    assert st == 400 and j["errore"].startswith("riga 2,"), (st, j)
    st, j = call("/api/programmi/codice", {"sorgente": conta, "piano": {"tipo": "ogni", "minuti": 30}})
    assert st == 200 and j["id"] == "contatore-qemu", j
    for _ in range(3):
        assert call("/api/programmi/contatore-qemu/esegui", {})[0] == 202
        time.sleep(1.2)
    st, j = call("/api/programmi/contatore-qemu")
    u = j["programma"]["ultimo"]
    assert u and u["ok"] and u["risultato"] == "volte: 3", u
    assert j["programma"]["prossimo"] > 0 and j["programma"]["piano"] == {"tipo": "ogni", "minuti": 30}, j["programma"]
    st, j = call("/api/programmi/codice", {"sorgente": '(func (export "run") (loop $l (br $l)))'})
    pid = j["id"]
    call("/api/programmi/" + pid + "/esegui", {})
    time.sleep(3)
    u = call("/api/programmi/" + pid)[1]["programma"]["ultimo"]
    assert u and not u["ok"] and "limite di calcolo" in u["errore"], u
    for p in ("contatore-qemu", pid):
        call("/api/programmi/" + p + "/elimina", {})
    assert call("/api/programmi")[1]["programmi"] == []
    print("ok")
except Exception as e:
    print("errore:", repr(e)[:300])
PY
)
    [ "$progres" = "ok" ] || { net_result="API dei programmi: $progres"; return; }
    # IOMMU AMD-Vi: attiva, DMA libero per rete, NVMe e video, bloccato per l'USB, nessun
    # accesso rifiutato (la rete ha già funzionato attraverso l'IOMMU).
    if [ ${#iommu[@]} -gt 0 ]; then
        local iom iomres
        iom=$(curl -sf --max-time 5 "$api/api/iommu") || { net_result="GET /api/iommu non raggiungibile"; return; }
        iomres=$(python3 -I -c '
import json, sys
j = json.load(sys.stdin)
try:
    assert j["modo"] == "protetto" and j["unita"] and all(u["attiva"] for u in j["unita"]), j
    free = {d["classe_id"][:4] for d in j["dispositivi"] if d["dma"]}
    blocked = {d["classe_id"][:4] for d in j["dispositivi"] if not d["dma"]}
    assert {"0200", "0108", "0300"} <= free and "0c03" in blocked, (free, blocked)
    assert all(u["eventi"] == 0 for u in j["unita"]), j["unita"]
    print("ok")
except Exception as e:
    print("errore:", repr(e)[:300])
' <<<"$iom")
        [ "$iomres" = "ok" ] || { net_result="IOMMU AMD-Vi: $iomres"; return; }
        # Protezione (solo dove la QEMU traduce davvero il DMA dei dispositivi emulati): l'SSD
        # legge un blocco scrivendolo in una pagina di costanti del kernel, l'IOMMU lo rifiuta.
        if [[ "${iommu[*]}" == *dma-remap=on* ]]; then
            curl -sf --max-time 5 -X POST "$api/api/iommu/prova" >/dev/null || { net_result="POST /api/iommu/prova rifiutata"; return; }
            local prova=""
            for _ in $(seq 1 20); do
                sleep 0.5
                iom=$(curl -sf --max-time 5 "$api/api/iommu") || continue
                prova=$(python3 -I -c 'import json, sys; print(json.load(sys.stdin)["prova"])' <<<"$iom")
                [ -n "$prova" ] && break
            done
            [[ "$prova" == ok:* ]] || { net_result="prova della protezione dell'IOMMU: ${prova:-nessun esito}"; return; }
        fi
    fi
    # Sorveglianza della rete: la scheda principale smette di ricevere di proposito; entro ~20 s
    # (15 s senza trame, poi 3 s per la risposta ARP del gateway) va reinizializzata da sola.
    curl -sf --max-time 5 -X POST "$api/api/rete/prova-sorda" >/dev/null || { net_result="POST /api/rete/prova-sorda rifiutata"; return; }
    local riavvii=0 t_sorda=$SECONDS
    for _ in $(seq 1 60); do
        sleep 1
        riavvii=$(curl -sf --max-time 2 "$api/api/rete" | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["principale"]["riavvii"])' 2>/dev/null) || riavvii=0
        [ "${riavvii:-0}" -ge 1 ] && break
    done
    [ "${riavvii:-0}" -ge 1 ] || { net_result="sorveglianza della rete: scheda sorda non reinizializzata entro 60 s"; return; }
    deaf_note="scheda sorda reinizializzata dalla sorveglianza in $((SECONDS - t_sorda)) s"
    mkdir -p "$build/web"
    [ -f "$build/web/prova.bin" ] || head -c $((64 * 1024 * 1024)) /dev/urandom > "$build/web/prova.bin"
    local want; want=$(sha256sum "$build/web/prova.bin" | cut -d' ' -f1)
    # Download interrotto dalla rete: il server chiude la prima connessione dopo 20 MiB; all.llm
    # deve riprendere da solo da lì (Range) e finire con lo SHA-256 giusto.
    local dl_log="$build/server-download.log"
    rm -f "$dl_log"
    python3 "$(dirname "$0")/server-download.py" "$web_port" "$build/web" --taglia $((20 << 20)) --registro "$dl_log" 2>/dev/null &
    local web=$!
    for _ in $(seq 1 20); do curl -s --max-time 1 -o /dev/null "http://127.0.0.1:$web_port/pronto" && break; sleep 0.25; done
    rm -f "$dl_log"
    curl -sf --max-time 5 -X POST --data "http://10.0.2.2:$web_port/prova.bin" "$api/api/scarica" >/dev/null \
        || { kill $web; net_result="richiesta di download rifiutata"; return; }
    local stato=""
    for _ in $(seq 1 120); do
        curl -sf --max-time 5 "$api/api/stato" > "$build/stato.json" || true
        stato=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1]))['download']; print(d['stato'] if d else '')" "$build/stato.json" 2>/dev/null)
        [ "$stato" = "completato" ] || [ "$stato" = "fallito" ] && break
        sleep 0.5
    done
    kill $web 2>/dev/null || true
    local got; got=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['download']['sha256'])" "$build/stato.json" 2>/dev/null)
    if [ "$stato" != "completato" ] || [ "$got" != "$want" ]; then
        net_result="download: stato '$stato', SHA-256 '$got' invece di '$want'"
        return
    fi
    grep -q "Download interrotto (connessione chiusa dopo 20971520 byte" "$log" || { net_result="download: interruzione non annotata nel registro"; return; }
    grep -q "Download ripreso da 20 MiB" "$log" || { net_result="download: ripresa non annotata nel registro"; return; }
    grep -q "range=bytes=20971520- 206" "$dl_log" || { net_result="download: nessuna richiesta Range da 20 MiB ($(tr '\n' ';' < "$dl_log"))"; return; }
    # Annullamento: il server tace dopo 1 MiB; il download si annulla dalla pagina e se ne può
    # chiedere subito un altro.
    head -c $((8 << 20)) /dev/urandom > "$build/web/prova-annulla.bin"
    python3 "$(dirname "$0")/server-download.py" "$web_port" "$build/web" --pausa $((1 << 20)) 2>/dev/null &
    web=$!
    for _ in $(seq 1 20); do curl -s --max-time 1 -o /dev/null "http://127.0.0.1:$web_port/pronto" && break; sleep 0.25; done
    curl -sf --max-time 5 -X POST --data "http://10.0.2.2:$web_port/prova-annulla.bin" "$api/api/scarica" >/dev/null \
        || { kill $web; net_result="richiesta di download da annullare rifiutata"; return; }
    local byte=0
    for _ in $(seq 1 40); do
        byte=$(curl -sf --max-time 5 "$api/api/stato" | python3 -c "import json,sys; d=json.load(sys.stdin)['download']; print(d['byte'] if d else 0)" 2>/dev/null) || byte=0
        [ "${byte:-0}" -ge $((1 << 20)) ] && break
        sleep 0.25
    done
    curl -sf --max-time 5 -X POST "$api/api/scarica/annulla" >/dev/null || { kill $web; net_result="POST /api/scarica/annulla rifiutata"; return; }
    sleep 1
    curl -sf --max-time 5 "$api/api/stato" > "$build/stato.json" || true
    kill $web 2>/dev/null || true
    local annullato; annullato=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1]))['download']; print(d['stato'], d['errore'])" "$build/stato.json" 2>/dev/null)
    [ "$annullato" = "fallito download annullato" ] || { net_result="download annullato: stato '$annullato'"; return; }
    grep -q "Download annullato: http://10.0.2.2:$web_port/prova-annulla.bin" "$log" || { net_result="annullamento del download non annotato nel registro"; return; }
    curl -sf --max-time 5 -X POST --data "http://10.0.2.2:$web_port/inesistente.bin" "$api/api/scarica" >/dev/null \
        || { net_result="dopo l'annullamento un nuovo download è rifiutato"; return; }
    rm -f "$build/web/prova-annulla.bin"
    sleep 1
    # Prova della RAM (8 s): la rete deve rispondere anche mentre gira, poi 0 errori.
    local mt
    mt=$(curl -s --max-time 5 -X POST --data '{"secondi":8}' "$api/api/prova/memoria")
    grep -q '"ok":true' <<<"$mt" || { net_result="prova della memoria rifiutata: $mt"; return; }
    sleep 3
    mt=$(curl -sf --max-time 5 "$api/api/prova/memoria") || { net_result="rete ferma durante la prova della memoria"; return; }
    grep -q "in corso" <<<"$mt" || { net_result="prova della memoria non in corso dopo 3 s: $mt"; return; }
    for _ in $(seq 1 60); do
        mt=$(curl -sf --max-time 5 "$api/api/prova/memoria" || true)
        grep -q "^finita" <<<"$mt" && break
        sleep 0.5
    done
    grep -q "^finita: .* 0 errori" <<<"$mt" || { net_result="prova della memoria: $mt"; return; }
    memtest_note="${mt#finita: }"
    # HTTPS di all.llm: certificato dell'autorità scaricato in HTTP, poi catena e indirizzo IP
    # verificati da curl (--connect-to: si raggiunge la macchina virtuale col suo IP nel nome).
    local ip https_port="${ALLM_HTTPS_PORT:-18443}" ollama_port="${ALLM_OLLAMA_PORT:-18434}"
    ip=$(sed -n 's/.*Rete configurata via DHCP: indirizzo IP \([0-9.]*\).*/\1/p' "$log" | tr -d '\r' | head -1)
    for _ in $(seq 1 60); do grep -q "HTTPS attivo" "$log" && break; sleep 0.5; done
    grep -q "HTTPS attivo" "$log" || { net_result="HTTPS non attivato"; return; }
    curl -sf --max-time 5 -o "$build/ca.pem" "$api/ca.pem" || { net_result="certificato dell'autorità non scaricabile"; return; }
    local tls=(--cacert "$build/ca.pem" --connect-to "$ip:443:127.0.0.1:$https_port" --connect-to "$ip:11434:127.0.0.1:$ollama_port")
    curl -sf --max-time 10 "${tls[@]}" "https://$ip/api/stato" > "$build/stato-https.json" \
        || { net_result="HTTPS: /api/stato non raggiungibile ($(curl -s --max-time 10 "${tls[@]}" "https://$ip/api/stato" 2>&1 | tail -1))"; return; }
    curl -sf --max-time 10 "${tls[@]}" -o "$build/pagina-https.html" "https://$ip/" || { net_result="HTTPS: pagina non raggiungibile"; return; }
    curl -sf --max-time 10 -o "$build/pagina-http.html" "$api/" || { net_result="pagina in HTTP non raggiungibile"; return; }
    cmp -s "$build/pagina-https.html" "$build/pagina-http.html" || { net_result="HTTPS: pagina diversa da quella in HTTP"; return; }
    page=$(curl -sf --max-time 10 "${tls[@]}" "https://$ip:11434/api/tags") || { net_result="HTTPS: porta Ollama non raggiungibile"; return; }
    grep -q '"models"' <<<"$page" || { net_result="HTTPS: Ollama /api/tags non valido"; return; }
    https_all="HTTPS verificato con l'autorità di all.llm ($(stat -c %s "$build/pagina-https.html") byte di pagina, porte 443 e 11434)"
    # HTTPS (TLS, DNS, certificati): ricerca nel catalogo di Hugging Face.
    # Si prova solo se il PC che lancia la prova raggiunge Internet.
    if curl -sf --max-time 10 -o /dev/null https://huggingface.co/api/models?limit=1; then
        local cat
        cat=$(curl -sf --max-time 60 "$api/api/catalogo/hf?q=qwen3") || { net_result="catalogo Hugging Face (HTTPS) non riuscito: $(curl -s --max-time 60 "$api/api/catalogo/hf?q=qwen3")"; return; }
        grep -q '"repo"' <<<"$cat" || { net_result="catalogo Hugging Face: risposta non valida"; return; }
        https_note=" e HTTPS verso Hugging Face"
    else
        https_note=" (HTTPS non provato: Internet non raggiungibile)"
    fi
    # Rinnovo del certificato del server: l'orologio avanti di 370 giorni (scadenza a meno di 30
    # giorni) e poi indietro (prima dell'inizio della validità); ogni volta un certificato nuovo.
    local fine0 fine1 fine2 nome
    cert_end() { openssl s_client -connect "127.0.0.1:$https_port" -servername allm.local </dev/null 2>/dev/null | openssl x509 -noout -enddate 2>/dev/null | cut -d= -f2; }
    fine0=$(cert_end)
    [ -n "$fine0" ] || { net_result="rinnovo del certificato: certificato del server non letto"; return; }
    # Nome nella rete (mDNS): allm.local, o allm-xxxx.local se allm.local è già di un altro all.llm
    # della rete locale del PC di sviluppo (la rete utente della QEMU fa uscire le domande e
    # tornare le risposte dirette).
    nome=$(curl -sf --max-time 5 "$api/api/stato" | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["nome_rete"])') || nome=""
    [[ "$nome" == allm.local || ( "$nome" =~ ^allm-[0-9a-f]{4}\.local$ && $(grep -c "allm.local è già usato" "$log") -ge 1 ) ]] \
        || { net_result="mDNS: nome nella rete inatteso: '$nome'"; return; }
    curl -sf --max-time 5 -X POST -d "{\"secondi\":$((370 * 86400))}" "$api/api/prova/orologio" >/dev/null || { net_result="POST /api/prova/orologio rifiutata"; return; }
    for _ in $(seq 1 20); do sleep 0.5; fine1=$(cert_end); [ -n "$fine1" ] && [ "$fine1" != "$fine0" ] && break; done
    [ -n "$fine1" ] || { net_result="rinnovo del certificato: certificato non letto dopo lo spostamento dell'orologio"; return; }
    local d1=$(( ($(date -d "$fine1" +%s) - $(date -d "$fine0" +%s)) / 86400 ))
    [ "$d1" -ge 369 ] && [ "$d1" -le 371 ] || { net_result="rinnovo del certificato vicino alla scadenza: fine $fine0 -> ${fine1:-?}"; return; }
    curl -sf --max-time 5 -X POST -d "{\"secondi\":$((-370 * 86400))}" "$api/api/prova/orologio" >/dev/null || { net_result="POST /api/prova/orologio rifiutata"; return; }
    for _ in $(seq 1 20); do sleep 0.5; fine2=$(cert_end); [ -n "$fine2" ] && [ "$fine2" != "$fine1" ] && break; done
    [ -n "$fine2" ] || { net_result="rinnovo del certificato: certificato non letto dopo lo spostamento dell'orologio"; return; }
    local d2=$(( ($(date -d "$fine2" +%s) - $(date -d "$fine0" +%s)) / 86400 ))
    [ "$d2" -ge -1 ] && [ "$d2" -le 1 ] || { net_result="rinnovo del certificato con l'orologio indietro: fine $fine1 -> ${fine2:-?}"; return; }
    curl -sf --max-time 10 "${tls[@]}" "https://$ip/api/version" >/dev/null || { net_result="HTTPS dopo il rinnovo del certificato non riuscito"; return; }
    renew_note="certificato rinnovato vicino alla scadenza e con l'orologio indietro; nome nella rete $nome"
    # Accesso sicuro (per ultimo: da qui la macchina chiede l'accesso).
    rm -rf "$build/accesso"
    access_note=$(python3 "$(dirname "$0")/prova-accesso.py" --log "$log" --ip "$ip" --http "127.0.0.1:$http_port" \
        --https "127.0.0.1:$https_port" --ollama "127.0.0.1:$ollama_port" --ca "$build/ca.pem" --dir "$build/accesso" 2>&1) \
        || { net_result="${access_note#PROVA FALLITA (accesso): }"; return; }
    net_result=ok
}

# boot_and_wait IMMAGINE LOG SCREENSHOT REGEX_SUCCESSO REGEX_FALLIMENTO [FUNZIONE_DOPO_AVVIO]
boot_and_wait() {
    local disk="$1" log="$2" shot="$3" ok_re="$4" fail_re="$5" after="${6:-}"
    local mon="$build/monitor.sock"
    rm -f "$log" "$mon" "$shot" "${shot%.png}.ppm"
    local qargs=("${args[@]}")
    qargs=("${qargs[@]/file=$img/file=$disk}")
    rm -f "${log%.log}.pcap"
    # Traffico registrato solo per la prova principale (console di rete in UDP): con un modello
    # vero il file conterrebbe tutto il download (decine di GB).
    local dump=()
    if [ "$log" = "$build/serial.log" ]; then
        dump=(-object "filter-dump,id=dump0,netdev=net0,file=${log%.log}.pcap")
    fi
    qemu-system-x86_64 "${qargs[@]}" -display none -vga std -serial "file:$log" \
        "${dump[@]}" \
        -monitor "unix:$mon,server,nowait" -no-reboot &
    local qpid=$!
    result=timeout
    for _ in $(seq 1 $((timeout_s * 2))); do
        if grep -qE "$ok_re" "$log" 2>/dev/null; then result=ok; break; fi
        if grep -qE "$fail_re" "$log" 2>/dev/null; then result=crash; break; fi
        kill -0 $qpid 2>/dev/null || { result=exited; break; }
        sleep 0.5
    done
    if [ "$result" = ok ] && [ -n "$after" ]; then
        "$after" "$log"
    fi
    sleep 1.5 # lascia aggiornare lo schermo prima dello screenshot
    if [ -S "$mon" ]; then
        echo "screendump ${shot%.png}.ppm" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
        sleep 0.5
        echo "quit" | socat - "UNIX-CONNECT:$mon" >/dev/null 2>&1 || true
    fi
    sleep 1
    kill $qpid 2>/dev/null || true
    wait $qpid 2>/dev/null || true
    if [ -f "${shot%.png}.ppm" ] && command -v pnmtopng >/dev/null; then
        pnmtopng "${shot%.png}.ppm" > "$shot" 2>/dev/null && rm -f "${shot%.png}.ppm"
    fi
}
show_log() {
    echo "----- uscita seriale ($1) -----"
    sed 's/\x1b\[[0-9;]*m//g' "$1" | tr -d '\r' | grep -v '^$' | tail -n "${2:-80}"
    echo "--------------------------"
}

# Spegnimento dalla pagina: POST /api/spegni, poi QEMU deve terminare (ACPI S5).
shutdown_checks() {
    local log="$1" api="http://127.0.0.1:$http_port"
    for _ in $(seq 1 60); do grep -q "Rete configurata via DHCP" "$log" && break; sleep 0.5; done
    local r
    r=$(curl -s --max-time 5 -X POST "$api/api/spegni")
    grep -q '"ok":true' <<<"$r" || { shutdown_result="richiesta rifiutata: $r"; return; }
    for _ in $(seq 1 30); do
        pgrep -f "file:$log" >/dev/null || { shutdown_result=ok; return; }
        sleep 0.5
    done
    shutdown_result="la macchina non si è spenta"
}

# Riavvio dalla pagina: POST /api/riavvia, poi QEMU deve terminare (gira con -no-reboot).
reboot_checks() {
    local log="$1" api="http://127.0.0.1:$http_port"
    for _ in $(seq 1 60); do grep -q "Rete configurata via DHCP" "$log" && break; sleep 0.5; done
    local r
    r=$(curl -s --max-time 5 -X POST "$api/api/riavvia")
    grep -q '"ok":true' <<<"$r" || { reboot_result="richiesta rifiutata: $r"; return; }
    for _ in $(seq 1 30); do
        pgrep -f "file:$log" >/dev/null || { reboot_result=ok; return; }
        sleep 0.5
    done
    reboot_result="la macchina non si è riavviata"
}

# Prova con un modello vero: download dal PC di sviluppo, caricamento, chat OpenAI.
model_checks() {
    local log="$1" api="http://127.0.0.1:$http_port" name
    name=$(basename "$ALLM_MODEL")
    for _ in $(seq 1 60); do grep -q "Rete configurata via DHCP" "$log" && break; sleep 0.5; done
    python3 -m http.server "$web_port" --bind 127.0.0.1 --directory "$(dirname "$ALLM_MODEL")" >/dev/null 2>&1 &
    local web=$!
    sleep 1
    curl -sf --max-time 5 -X POST --data "http://10.0.2.2:$web_port/$name" "$api/api/scarica" >/dev/null || { kill $web; model_result="download rifiutato"; return; }
    local stato=""
    # Attese proporzionali al tempo della prova (i modelli grandi si scaricano in minuti).
    local giri=$(( ${ALLM_TEST_TIMEOUT:-900} * 2 ))
    for _ in $(seq 1 "$giri"); do
        stato=$(curl -sf --max-time 5 "$api/api/stato" | python3 -c "import json,sys; d=json.load(sys.stdin)['download']; print(d['stato'] if d else '')" 2>/dev/null)
        [ "$stato" = "completato" ] || [ "$stato" = "fallito" ] && break
        sleep 0.5
    done
    kill $web 2>/dev/null || true
    [ "$stato" = "completato" ] || { model_result="download: $stato"; return; }
    curl -sf --max-time 5 -X POST --data "$name" "$api/api/carica" >/dev/null || { model_result="caricamento rifiutato"; return; }
    for _ in $(seq 1 "$giri"); do grep -qE "Prova di generazione|Modello non caricato" "$log" && break; sleep 0.5; done
    grep -q "Prova di generazione:" "$log" || { model_result="modello non caricato o prova fallita"; return; }
    if python3 "$(dirname "$0")/verifica-api.py" --openai "$api" --ollama "http://127.0.0.1:${ALLM_OLLAMA_PORT:-18434}" \
        --modello "${name%.gguf}" > "$build/verifica-api.txt" 2>&1; then
        model_result=ok
    else
        model_result="verifica delle API fallita (vedi $build/verifica-api.txt)"
    fi
    chat_text=$(sed -n "s/.*OpenAI risposta unica[^:]*: //p" "$build/verifica-api.txt")
}

case "$mode" in
run)
    exec qemu-system-x86_64 "${args[@]}" -serial stdio
    ;;
test)
    # 1) Avvio normale.
    net_result="non eseguita"
    boot_and_wait "$img" "$build/serial.log" "$build/screen.png" "ALLM-BOOT-OK" "ERRORE FATALE|ECCEZIONE CPU" net_checks
    show_log "$build/serial.log"
    [ "$result" = ok ] || { echo "PROVA FALLITA (avvio): $result" >&2; exit 1; }
    [ "$net_result" = ok ] || { echo "PROVA FALLITA (rete): $net_result" >&2; exit 1; }
    echo "OK rete: DHCP, pagina web, API (anche delle app e dei programmi WebAssembly) e download di 64 MiB con SHA-256 corretto, interrotto a 20 MiB e ripreso da lì, download annullato${https_note:-}"
    echo "OK ${https_all:-}"
    echo "OK ${renew_note:-}"
    echo "${access_note:-}"
    echo "OK prova della memoria con la rete attiva: ${memtest_note:-}"
    echo "OK sorveglianza della rete: ${deaf_note:-}"
    grep -q "Sorveglianza del sistema: CPU" "$build/serial.log" || { echo "PROVA FALLITA: sorveglianza del sistema non avviata" >&2; exit 1; }
    # Il registro di avvio deve essere stato scritto sulla chiavetta.
    if ! mcopy -n -i "$img@@1M" ::/allm/boot-log.txt "$build/boot-log.txt" 2>/dev/null; then
        echo "PROVA FALLITA: boot-log.txt non trovato sulla chiavetta" >&2
        exit 1
    fi
    for needle in "Processore" "Dispositivi PCI" "Mappa di memoria UEFI" "GFLOPS (risultato corretto)"; do
        grep -q "$needle" "$build/boot-log.txt" || { echo "PROVA FALLITA: manca '$needle' nel registro" >&2; exit 1; }
    done
    echo "OK avvio: registro salvato ($build/boot-log.txt), schermata in $build/screen.png"
    # La console di rete (e1000e) deve aver trasmesso anche dopo l'uscita dal firmware.
    python3 "$(dirname "$0")/console-rete.py" --pcap "$build/serial.pcap" --silenzioso --file "$build/console-rete.txt.tmp"
    mv "$build/console-rete.txt.tmp" "$build/console-rete.txt"
    cpus="${ALLM_QEMU_CPUS:-4}"
    for needle in "Console di rete attiva" "dopo l'uscita dal firmware:" "$cpus CPU attive su $cpus" "Calcolo in parallelo" "ALLM-BOOT-OK"; do
        grep -q "$needle" "$build/console-rete.txt" || {
            echo "PROVA FALLITA: console di rete senza '$needle' ($build/console-rete.txt)" >&2
            exit 1
        }
    done
    # Il codice per configurare l'accesso resta sullo schermo: mai nella console di rete.
    if [ -s "$build/accesso/codice.txt" ] && grep -qF "$(cat "$build/accesso/codice.txt")" "$build/console-rete.txt"; then
        echo "PROVA FALLITA: il codice di configurazione dell'accesso è nella console di rete" >&2
        exit 1
    fi
    echo "OK console di rete: $(wc -l < "$build/console-rete.txt") righe ricevute via UDP, anche dopo l'uscita dal firmware"

    # 2) Gestore delle eccezioni: con il file segnale il kernel esegue ud2 dopo l'avvio.
    cp "$img" "$build/test-eccezione.img"
    echo "prova" > "$build/test-eccezione.tmp"
    mcopy -o -i "$build/test-eccezione.img@@1M" "$build/test-eccezione.tmp" ::/allm/test-eccezione
    rm -f "$build/test-eccezione.tmp"
    boot_and_wait "$build/test-eccezione.img" "$build/serial-eccezione.log" "$build/screen-eccezione.png" \
        "Sistema fermo" "ERRORE FATALE"
    rm -f "$build/test-eccezione.img"
    if [ "$result" != ok ] || ! grep -q "ECCEZIONE CPU: istruzione non valida (#UD)" "$build/serial-eccezione.log"; then
        show_log "$build/serial-eccezione.log" 30
        echo "PROVA FALLITA (gestore eccezioni): $result" >&2
        exit 1
    fi
    show_log "$build/serial-eccezione.log" 12
    echo "OK eccezioni: #UD intercettata dalla IDT di all.llm (schermata in $build/screen-eccezione.png)"

    # 3) Modalità prova: con \allm\riavvio-automatico il sistema si riavvia da solo.
    #    QEMU gira con -no-reboot, quindi al riavvio termina.
    cp "$img" "$build/test-riavvio.img"
    echo 2 > "$build/test-riavvio.tmp"
    mcopy -o -i "$build/test-riavvio.img@@1M" "$build/test-riavvio.tmp" ::/allm/riavvio-automatico
    rm -f "$build/test-riavvio.tmp"
    boot_and_wait "$build/test-riavvio.img" "$build/serial-riavvio.log" "$build/screen-riavvio.png" \
        "CONDIZIONE-MAI-VERA" "ERRORE FATALE|ECCEZIONE CPU"
    rm -f "$build/test-riavvio.img" "$build/screen-riavvio.png"
    if [ "$result" != exited ] || ! grep -q "Riavvio in corso" "$build/serial-riavvio.log"; then
        show_log "$build/serial-riavvio.log" 20
        echo "PROVA FALLITA (riavvio automatico): $result" >&2
        exit 1
    fi
    echo "OK riavvio automatico: la macchina si è riavviata da sola dopo l'avvio"
    # 3b) Riavvio chiesto dalla pagina web.
    reboot_result="non eseguita"
    boot_and_wait "$img" "$build/serial-riavvia.log" "$build/screen-riavvia.png" "ALLM-BOOT-OK" \
        "ERRORE FATALE|ECCEZIONE CPU" reboot_checks
    rm -f "$build/screen-riavvia.png"
    if [ "$reboot_result" != ok ] || ! grep -q "Riavvio richiesto dalla rete" "$build/serial-riavvia.log"; then
        show_log "$build/serial-riavvia.log" 20
        echo "PROVA FALLITA (riavvio dalla pagina): $reboot_result" >&2
        exit 1
    fi
    echo "OK riavvio dalla pagina: POST /api/riavvia riavvia la macchina"
    # 4) Spegnimento chiesto dalla pagina web.
    shutdown_result="non eseguita"
    boot_and_wait "$img" "$build/serial-spegni.log" "$build/screen-spegni.png" "ALLM-BOOT-OK" \
        "ERRORE FATALE|ECCEZIONE CPU" shutdown_checks
    rm -f "$build/screen-spegni.png"
    if [ "$shutdown_result" != ok ] || ! grep -q "Spegnimento richiesto dalla pagina" "$build/serial-spegni.log" ||
        grep -q "Spegnimento non riuscito" "$build/serial-spegni.log"; then
        show_log "$build/serial-spegni.log" 20
        echo "PROVA FALLITA (spegnimento): $shutdown_result" >&2
        exit 1
    fi
    echo "OK spegnimento: POST /api/spegni spegne la macchina (ACPI S5, $(sed -n 's/.*Spegnimento ACPI: //p' "$build/serial-spegni.log" | head -1 | tr -d '\r'))"
    echo "PROVA SUPERATA"
    ;;
test-modello)
    : "${ALLM_MODEL:?indica il modello: ALLM_MODEL=percorso/modello.gguf}"
    model_result="non eseguita"
    chat_text=""
    boot_and_wait "$img" "$build/serial-modello.log" "$build/screen-modello.png" "ALLM-BOOT-OK" \
        "ERRORE FATALE|ECCEZIONE CPU" model_checks
    sed 's/\x1b\[[0-9;]*m//g' "$build/serial-modello.log" | tr -d '\r' | sed -n '/== Modello ==/,$p' | head -30
    if [ "$result" != ok ] || [ "$model_result" != ok ]; then
        [ -f "$build/verifica-api.txt" ] && cat "$build/verifica-api.txt"
        echo "PROVA FALLITA (modello): $result / $model_result" >&2
        exit 1
    fi
    cat "$build/verifica-api.txt"
    echo "PROVA MODELLO SUPERATA"
    ;;
*)
    echo "modalità sconosciuta: $mode" >&2
    exit 2
    ;;
esac
