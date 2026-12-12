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
echo "PROVA REMOTA SUPERATA: avvio, rilevamento, uscita dal firmware e riavvio automatico riusciti."
