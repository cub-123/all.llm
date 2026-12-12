#!/usr/bin/env bash
# Prova all.llm su un PC remoto con Linux, via SSH, senza chiavetta.
#
# Il PC remoto deve avere `allm-prova` installato (vedi docs/PROVA-SU-HARDWARE.md).
# Lo script copia build/allm.efi, fa riavviare il PC remoto in all.llm, attende
# che torni su Linux e scarica il registro di avvio in build/remoto/.
#
# Uso: tools/prova-remota.sh utente@host [secondi]
set -euo pipefail

host="${1:?uso: prova-remota.sh utente@host [secondi]}"
secs="${2:-30}"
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
