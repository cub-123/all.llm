# all.llm - comandi principali
#
#   make            compila il kernel (build/allm.efi)
#   make image      crea l'immagine disco avviabile (build/allm.img)
#   make run        avvia in QEMU con finestra grafica
#   make test       prova automatica in QEMU (usata anche dalla CI)
#   make test-llm   prove del motore di inferenza su Linux
#   make test-modello MODELLO=build/modelli/x.gguf [QEMU_MEM=12G] [QEMU_CPUS=4] [TEST_TIMEOUT=900]   prova in QEMU con un modello vero
#   make usb DEV=/dev/sdX   scrive l'immagine su una chiavetta USB (chiede conferma)
#   make usb-installa DEV=/dev/sdX   chiavetta che installa all.llm sul disco interno (conferma con S)
#   make prova-ssd HOST=ip [SECONDI=150]   kernel di prova su un PC installato (poi torna quello buono)
#   make aggiorna-ssd HOST=ip   kernel definitivo su un PC installato
#   make test-ssd   prova in QEMU di installazione e aggiornamenti
#   make prova-remota HOST=utente@host [SECONDI=30] [HTTPS=1] [NVIDIA="passi"]
#                   prova su un PC con Linux via SSH, senza chiavetta
#                   (richiede allm-prova sul PC remoto, vedi docs/HARDWARE-TESTING.it.md)
#                   con MODELLO_REMOTO=build/modelli/x.gguf prova anche download e chat
#   make sessione HOST=utente@host MODELLO_REMOTO=build/modelli/x.gguf [MINUTI=20]
#                   come sopra, ma all.llm resta acceso MINUTI minuti per provare la chat dal browser
#   make clean

BUILD   := build
EFI_OUT := kernel/target/x86_64-allm-uefi/release/allm.efi
IMG     := $(BUILD)/allm.img

.PHONY: all kernel image run test test-llm test-modello test-ssd test-cluster usb usb-installa prova-ssd aggiorna-ssd prova-remota sessione clean

all: kernel

kernel:
	cd kernel && cargo build --release
	@mkdir -p $(BUILD)
	cp $(EFI_OUT) $(BUILD)/allm.efi
	@tools/firma-avvio.sh firma $(BUILD)/allm.efi
	@echo "Kernel: $(BUILD)/allm.efi ($$(stat -c %s $(BUILD)/allm.efi) byte), simboli in $(BUILD)/simboli/$$(python3 tools/simboli.py archivia)"

image: kernel
	tools/mkimage.sh $(BUILD)/allm.efi $(IMG)

run: image
	tools/qemu.sh run $(IMG)

test: image
	tools/qemu.sh test $(IMG)

MODELLO ?= build/modelli/Qwen3-0.6B-Q8_0.gguf
QEMU_MEM ?= 6G
test-modello: image
	ALLM_MODEL=$(abspath $(MODELLO)) ALLM_QEMU_MEM=$(QEMU_MEM) ALLM_QEMU_CPUS=$(or $(QEMU_CPUS),4) ALLM_TEST_TIMEOUT=$(or $(TEST_TIMEOUT),900) tools/qemu.sh test-modello $(IMG)

test-llm:
	cd llm && cargo test --release

# Installazione sull'SSD e aggiornamenti dalla rete, in QEMU.
test-ssd: kernel
	tools/prova-ssd-qemu.sh

test-cluster: image
	tools/prova-cluster.sh $(IMG)

usb: image
	tools/scrivi-usb.sh $(IMG) $(DEV)

# Chiavetta di installazione sull'SSD, con la chiave per gli aggiornamenti dalla rete.
CHIAVE := $(HOME)/.config/all.llm/chiave-aggiornamenti
usb-installa: kernel
	@test -f $(CHIAVE) || { mkdir -p $(dir $(CHIAVE)) && umask 077 && head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > $(CHIAVE) && echo "Chiave per gli aggiornamenti creata: $(CHIAVE)"; }
	@tools/firma-avvio.sh crea
	@tools/firma-avvio.sh firma $(BUILD)/allm.efi
	ALLM_INSTALLA=1 ALLM_CHIAVE=$(CHIAVE) tools/mkimage.sh $(BUILD)/allm.efi $(BUILD)/allm-installa.img
	tools/scrivi-usb.sh $(BUILD)/allm-installa.img $(DEV)

# PC con all.llm sull'SSD: kernel di prova (una volta sola, poi torna quello buono) o definitivo.
prova-ssd: kernel
	@test -n "$(HOST)" || { echo "Uso: make prova-ssd HOST=indirizzo [SECONDI=150]"; exit 1; }
	tools/aggiorna-ssd.sh http://$(HOST) prova $(if $(filter 30,$(SECONDI)),150,$(SECONDI))
aggiorna-ssd: kernel
	@test -n "$(HOST)" || { echo "Uso: make aggiorna-ssd HOST=indirizzo"; exit 1; }
	tools/aggiorna-ssd.sh http://$(HOST) definitivo
# Kernel di base nella partizione EFI (per esempio firmato per Secure Boot): solo dopo
# averlo provato come definitivo.
aggiorna-base: kernel
	@test -n "$(HOST)" || { echo "Uso: make aggiorna-base HOST=indirizzo"; exit 1; }
	tools/aggiorna-ssd.sh http://$(HOST) base

SECONDI ?= 30
prova-remota: kernel
	@test -n "$(HOST)" || { echo "Indica il PC: make prova-remota HOST=utente@indirizzo"; exit 1; }
	ALLM_HTTPS_DOWNLOAD=$(HTTPS) ALLM_ACPI=$(ACPI) ALLM_IOMMU=$(IOMMU) ALLM_NVIDIA="$(NVIDIA)" ALLM_MODELLO=$(if $(MODELLO_REMOTO),$(abspath $(MODELLO_REMOTO)),) tools/prova-remota.sh $(HOST) $(SECONDI)

MINUTI ?= 20
sessione: kernel
	@test -n "$(HOST)" && test -n "$(MODELLO_REMOTO)" || { echo "Uso: make sessione HOST=utente@indirizzo MODELLO_REMOTO=build/modelli/x.gguf [MINUTI=20]"; exit 1; }
	ALLM_MODELLO=$(abspath $(MODELLO_REMOTO)) tools/prova-remota.sh $(HOST) $$(( $(MINUTI) * 60 ))

clean:
	cd kernel && cargo clean
	rm -rf $(BUILD)
