# all.llm - comandi principali
#
#   make            compila il kernel (build/allm.efi)
#   make image      crea l'immagine disco avviabile (build/allm.img)
#   make run        avvia in QEMU con finestra grafica
#   make test       prova automatica in QEMU (usata anche dalla CI)
#   make usb DEV=/dev/sdX   scrive l'immagine su una chiavetta USB (chiede conferma)
#   make clean

BUILD   := build
EFI_OUT := kernel/target/x86_64-allm-uefi/release/allm.efi
IMG     := $(BUILD)/allm.img

.PHONY: all kernel image run test usb clean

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

usb: image
	tools/scrivi-usb.sh $(IMG) $(DEV)

clean:
	cd kernel && cargo clean
	rm -rf $(BUILD)
