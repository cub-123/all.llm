#!/usr/bin/env bash
# Compila vk-banda (programma di misura per il confronto fra driver; vedi vk-banda.c).
set -euo pipefail
cd "$(dirname "$0")"
glslangValidator -V --target-env vulkan1.2 -o leggi.spv leggi.comp >/dev/null
xxd -i leggi.spv | sed 's/unsigned char/static const unsigned char/' > leggi.spv.h
rm -f leggi.spv
cc -O2 -I ../../riferimenti/mesa/include vk-banda.c -o ../../build/vk-banda /usr/lib/x86_64-linux-gnu/libvulkan.so.1
echo "build/vk-banda pronto"
