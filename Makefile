# all.llm - comandi principali
#
#   make            compila il kernel (build/allm.efi)
#   make image      crea l'immagine disco avviabile (build/allm.img)
#   make run        avvia in QEMU con finestra grafica
#   make test       prova automatica in QEMU (usata anche dalla CI)
#   make test-llm   prove del motore di inferenza su Linux
#   make test-modello MODELLO=build/modelli/x.gguf [QEMU_MEM=12G]   prova in QEMU con un modello vero
#   make usb DEV=/dev/sdX   scrive l'immagine su una chiavetta USB (chiede conferma)
#   make prova-remota HOST=utente@host [SECONDI=30] [HTTPS=1]
#                   prova su un PC con Linux via SSH, senza chiavetta
#                   (richiede allm-prova sul PC remoto, vedi docs/PROVA-SU-HARDWARE.md)
#                   con MODELLO_REMOTO=build/modelli/x.gguf prova anche download e chat
#   make sessione HOST=utente@host MODELLO_REMOTO=build/modelli/x.gguf [MINUTI=20]
#                   come sopra, ma all.llm resta acceso MINUTI minuti per provare la chat dal browser
#   make clean

BUILD   := build
EFI_OUT := kernel/target/x86_64-allm-uefi/release/allm.efi
IMG     := $(BUILD)/allm.img

.PHONY: all kernel image run test test-llm test-modello usb prova-remota sessione clean

all: kernel

kernel:
	cd kernel && cargo build --release
	@mkdir -p $(BUILD)
	cp $(EFI_OUT) $(BUILD)/allm.efi
	@echo "Kernel: $(BUILD)/allm.efi ($$(stat -c %s $(BUILD)/allm.efi) byte)"

image: kernel
	tools/mkimage.sh $(BUILD)/allm.efi $(IMG)

run: image
	tools/qemu.sh run $(IMG)

test: image
	tools/qemu.sh test $(IMG)

MODELLO ?= build/modelli/Qwen3-0.6B-Q8_0.gguf
QEMU_MEM ?= 6G
test-modello: image
	ALLM_MODEL=$(abspath $(MODELLO)) ALLM_QEMU_MEM=$(QEMU_MEM) ALLM_TEST_TIMEOUT=900 tools/qemu.sh test-modello $(IMG)

test-llm:
	cd llm && cargo test --release

usb: image
	tools/scrivi-usb.sh $(IMG) $(DEV)

SECONDI ?= 30
prova-remota: kernel
	@test -n "$(HOST)" || { echo "Indica il PC: make prova-remota HOST=utente@indirizzo"; exit 1; }
	ALLM_HTTPS_DOWNLOAD=$(HTTPS) ALLM_MODELLO=$(if $(MODELLO_REMOTO),$(abspath $(MODELLO_REMOTO)),) tools/prova-remota.sh $(HOST) $(SECONDI)

MINUTI ?= 20
sessione: kernel
	@test -n "$(HOST)" && test -n "$(MODELLO_REMOTO)" || { echo "Uso: make sessione HOST=utente@indirizzo MODELLO_REMOTO=build/modelli/x.gguf [MINUTI=20]"; exit 1; }
	ALLM_MODELLO=$(abspath $(MODELLO_REMOTO)) tools/prova-remota.sh $(HOST) $$(( $(MINUTI) * 60 ))

clean:
	cd kernel && cargo clean
	rm -rf $(BUILD)
