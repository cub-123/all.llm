#!/usr/bin/env bash
# Assembla i programmi per la GPU AMD (GCN 4, gfx803) in kernel/src/gpu/*.s e
# compila con clang quelli in OpenCL C (kernel/src/gpu/*.cl, pacchetto con tools/gpu-cl.py).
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
clang=$(command -v clang-20 || command -v clang) || { echo "Serve clang (pacchetto clang)" >&2; exit 1; }
for c in kernel/src/gpu/*.cl; do
    [ -e "$c" ] || continue
    # Niente accessi disallineati (prudenza: i pesi sono comunque riordinati dalla CPU).
    "$clang" -target amdgcn-amd-amdhsa -mcpu=gfx803 -Xclang -target-feature -Xclang -unaligned-access-mode \
        -nogpulib -O3 -cl-std=CL2.0 -c "$c" -o "$tmp/c.o"
    echo "${c%.cl}.bin:"
    python3 -I tools/gpu-cl.py "$tmp/c.o" "${c%.cl}.bin"
done
