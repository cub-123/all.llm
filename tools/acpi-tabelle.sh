#!/usr/bin/env bash
# Scarica le tabelle ACPI di un PC con all.llm (GET /api/acpi) in build/remoto/acpi/:
# un file per tabella (FIRMA.dat, FIRMA2.dat, ...) e l'elenco in elenco.txt.
#   tools/acpi-tabelle.sh http://IP
set -euo pipefail
api="${1:?uso: tools/acpi-tabelle.sh http://IP}"
out="build/remoto/acpi"
mkdir -p "$out"
curl -sf --max-time 10 "$api/api/acpi" > "$out/elenco.txt"
declare -A seen
while read -r i sig addr len; do
    # MSDM (licenza di Windows): all.llm non la esporta.
    [ "$sig" = MSDM ] && continue
    n=${seen[$sig]:-0}
    seen[$sig]=$((n + 1))
    name="$sig"
    [ "$n" -gt 0 ] && name="$sig$((n + 1))"
    curl -sf --max-time 10 "$api/api/acpi/tabella?i=$i" -o "$out/$name.dat"
    echo "$name: $len byte (a $addr)"
done < "$out/elenco.txt"
