#!/usr/bin/env bash
# Assembla i programmi per la GPU AMD (GCN 4, gfx803) in kernel/src/gpu/*.s.
# I .bin generati sono nel repository: la compilazione del kernel non richiede LLVM.
set -euo pipefail
mc=$(command -v llvm-mc-20 || command -v llvm-mc-19 || command -v llvm-mc) || { echo "Serve llvm-mc (pacchetto llvm)" >&2; exit 1; }
objcopy=$(command -v llvm-objcopy-20 || command -v llvm-objcopy-19 || command -v llvm-objcopy) || { echo "Serve llvm-objcopy" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for s in kernel/src/gpu/*.s; do
    "$mc" -triple=amdgcn -mcpu=gfx803 -filetype=obj "$s" -o "$tmp/p.o"
    "$objcopy" -O binary --only-section=.text "$tmp/p.o" "${s%.s}.bin"
    echo "${s%.s}.bin: $(stat -c %s "${s%.s}.bin") byte"
done
