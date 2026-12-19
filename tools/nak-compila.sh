#!/usr/bin/env bash
# Compila lo strumento nak_compila (compilatore offline dei programmi NVIDIA con NAK di
# Mesa) e lo usa: GLSL -> SPIR-V (glslangValidator) -> SASS (NAK).
#
# Uso: tools/nak-compila.sh programma.comp uscita [sm]
# Richiede una build di Mesa con NVK in $MESA/build-nak (vedi CLAUDE.md, locale).
set -euo pipefail
cd "$(dirname "$0")/.."
MESA="${MESA:-riferimenti/mesa}"
B="$MESA/build-nak"
TOOL=build/nak_compila
SRC=tools/nak-compila/nak_compila.c
if [ ! -x "$TOOL" ] || [ "$SRC" -nt "$TOOL" ]; then
    mkdir -p build
    inc=(-I"$MESA/include" -I"$MESA/src" -I"$B/src" -I"$MESA/src/compiler" -I"$B/src/compiler"
         -I"$MESA/src/compiler/nir" -I"$B/src/compiler/nir" -I"$MESA/src/compiler/spirv"
         -I"$B/src/compiler/spirv" -I"$MESA/src/nouveau/compiler" -I"$MESA/src/nouveau/headers"
         -I"$B/src/nouveau/headers" -I"$MESA/src/util" -I"$B/src/util" -I"$MESA/src/mesa" -I"$MESA/src/gallium/include")
    libs=("$B/src/nouveau/compiler/libnak.a" "$B/src/nouveau/compiler/libnak_rs.a"
          "$B/src/nouveau/headers/libnvidia_headers_c.a"
          "$B/src/compiler/spirv/libvtn.a" "$B/src/compiler/nir/libnir.a" "$B/src/compiler/libcompiler.a"
          "$B/src/compiler/rust/libcompiler_c_helpers.a" "$B/src/compiler/rust/libcompiler_bindings.a"
          "$B/src/util/rust/libutil_rust_bindgen_c.a"
          "$B/src/util/libmesa_util.a" "$B/src/util/libmesa_util_simd.a" "$B/src/util/libmesa_util_clflush.a"
          "$B/src/util/libmesa_util_clflushopt.a" "$B/src/util/blake3/libblake3.a" "$B/src/c11/impl/libmesa_util_c11.a")
    # Le stesse definizioni con cui meson ha compilato NAK (ordine dei byte, funzioni presenti...).
    mapfile -t defs < <(python3 -I -c '
import json, shlex, sys
for e in json.load(open(sys.argv[1])):
    if e["file"].endswith("src/nouveau/compiler/nak_nir.c"):
        print("\n".join(a for a in shlex.split(e["command"]) if a.startswith("-D") or a.startswith("-std")))
        break' "$B/compile_commands.json")
    cc -O2 "${defs[@]}" "${inc[@]}" "$SRC" -o "$TOOL" \
        -Wl,--start-group "${libs[@]}" -Wl,--end-group -lSPIRV-Tools -lzstd -lz -lm -lpthread -ldl -lstdc++
fi
[ $# -ge 2 ] || { echo "uso: tools/nak-compila.sh programma.comp uscita [sm]" >&2; exit 2; }
# Definizioni del preprocessore facoltative: NAK_DEFINES="-DUNROLL=2 ..."
# shellcheck disable=SC2086
# glslang scrive gli errori sull'uscita normale: mostrarli solo se la compilazione fallisce.
if ! msg=$(glslangValidator -V --target-env vulkan1.3 -S comp ${NAK_DEFINES:-} -o "$2.spv" "$1" 2>&1); then
    echo "$msg" >&2
    exit 1
fi
"$TOOL" "$2.spv" "$2" "${3:-120}"
rm -f "$2.spv"
