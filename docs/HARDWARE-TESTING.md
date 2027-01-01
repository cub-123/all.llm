# Trying all.llm on a real PC

**English** · [Italiano](HARDWARE-TESTING.it.md)

Booted from a USB stick, all.llm installs nothing: at the next reboot without the stick the
PC goes back to its operating system. It writes to an internal disk only when you start an
installation from an installation stick and confirm it on the keyboard.

## Project test machines

| PC | CPU | RAM | GPU | Network |
|---|---|---|---|---|
| HP OMEN MAX 16 laptop | Intel Core Ultra 9 275HX (8P + 16E, AVX2, AVX-VNNI) | 64 GB | NVIDIA RTX 5080 Laptop 16 GB (Blackwell) + Intel Arc integrated | Realtek RTL8125 |
| Desktop (ASUS Maximus XI Hero, Z390) | Intel Core i9-9900K | 48 GB DDR4 at 2133 MT/s | two AMD Radeon RX 580 8 GB (Polaris); RTX 4090 until December 2026 | Realtek RTL8125B |
| Desktop (ASUS ROG Strix X670E-E, AM5) | AMD Ryzen 9 7950X3D (16 cores, AVX-512) | 128 GB DDR5 | NVIDIA RTX 4090 24 GB (Ada) + AMD integrated | Intel I225-V, Realtek RTL8125B |
| Same desktop until 25 December 2026 (MSI Z97) | Intel Core i7-4790K | 32 GB | two AMD Radeon RX 580 8 GB (Polaris) | Realtek RTL8125B |
| QEMU with OVMF | | | | Intel e1000/e1000e |

The desktop has no operating system: all.llm is installed on its SSD and updated over the
network.

## 1. Prepare the USB stick

You need a USB stick of at least 256 MB. **Its content will be erased.**

```sh
make usb            # lists the connected USB sticks
make usb DEV=/dev/sdX
```

The script accepts only removable USB devices and asks you to type the device name again to
confirm. If the stick is mounted, the boot log of its last boot is first saved to
`build/registri/`.

**Without erasing the stick**: if it is already formatted as FAT32, copy `build/allm.efi`
to it as `EFI/BOOT/BOOTX64.EFI` and create an empty `allm` folder.

## 2. Firmware (BIOS/UEFI) settings

- Boot in **UEFI** mode (CSM/Legacy disabled, or at least "UEFI first").
- **Secure Boot disabled**, unless you added your own all.llm certificate to the firmware
  (README, "Secure Boot").
- Choose the stick from the boot menu. The key depends on the motherboard: usually F11
  (MSI, ASRock), F8 (ASUS), F12 (Gigabyte, Dell, Lenovo) or Esc. Pick the entry that starts
  with "UEFI:".
- RAM above its default speed (XMP or manual settings): check it with the CPU and the GPUs
  working together, not only with a memory test. On the Z390 desktop four DDR4 modules from
  two kits passed 20 minutes of all.llm's memory test at 3000 MT/s, yet the PC froze (black
  screen, no network, not even the watchdog could reboot it) every four or five long prompts
  of a model split between the CPU and two RX 580, at 3000 and at 2666 MT/s; at 2133 MT/s
  thirty in a row went through.

## 3. What to expect

Within seconds the screen shows the CPU and its vector units, the usable RAM, the PCI
devices (GPUs, network cards, NVMe disks, USB controllers), a compute test with "correct
result", the GPU preparation and finally the network address:
`all.llm è raggiungibile a http://…/` ("all.llm is reachable at …"). Open that address from
any device on the network to chat and download a model.

There is no keyboard input after boot: the web page has a "Restart the PC" button
(`POST /api/riavvia`); to leave all.llm, use its "Shut down the PC" button
(`POST /api/spegni`), press reset, or hold the power button.

## 4. What to send back

After booting your usual system again, open the stick: the `allm` folder contains
`boot-log.txt` with all the details (including the memory map). The same log is available
while all.llm runs at `http://<address>/api/registro`. Send it with a photo of the screen,
especially if:

- a red "ECCEZIONE CPU" (CPU exception) or "ERRORE FATALE" (fatal error) screen appears;
- the screen stays black;
- a device is not recognized.

## If the screen stays black

- Try another video output of the graphics card (the one used during POST).
- If there is a serial port, connect it: all.llm writes the same text there at 115200 baud.
- If `boot-log.txt` was written, the boot got at least as far as leaving the firmware.
- all.llm also sends its log as UDP broadcasts on port 6666: `tools/console-rete.py` on
  another PC of the same network receives it.

## Remote test without a USB stick (PC running Linux)

If the test PC already runs Linux and is reachable over SSH from the development PC,
all.llm can boot directly from its disk, **once**:

1. `allm-prova` copies all.llm to Linux's EFI partition (`/boot/efi/EFI/allm`) and creates a
   boot entry "all.llm" **without changing the boot order**;
2. it sets all.llm as the *next* boot (the UEFI variable `BootNext`, used once by the
   firmware) and reboots;
3. all.llm runs its checks, saves its log and reboots by itself after N seconds: the PC goes
   back to Linux and the development PC downloads the log over SSH.

If all.llm hangs, power the PC off with the power button: at the next boot Linux starts as
always.

### Installing allm-prova on the test PC (once)

Copy the script from the development PC (`scp tools/allm-prova user@host:allm-prova/`), then
**on the test PC**:

```sh
sudo install -m 0755 ~/allm-prova/allm-prova /usr/local/sbin/allm-prova
echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/allm-prova" | sudo tee /etc/sudoers.d/allm-prova
sudo chmod 0440 /etc/sudoers.d/allm-prova && sudo visudo -c
```

The password-less permission applies only to `allm-prova`, owned by root and not writable
by the user. It does boot the file `~/allm-prova/allm.efi`, which the user can change:
whoever gets into your account can make an EFI program of their choice start at the next
reboot (with Secure Boot off they could do it anyway, knowing your sudo password).

### Use

```sh
make prova-remota HOST=user@address            # back to Linux after at most 30 s
make prova-remota HOST=user@address HTTPS=1    # also downloads Qwen3-0.6B from Hugging Face
make prova-remota HOST=user@address IOMMU=1    # IOMMU state and self-test (build/remoto/iommu.json)
make prova-remota HOST=user@address NVIDIA="gsp info calcolo modello" \
     MODELLO_REMOTO=build/modelli/Qwen3-8B-Q4_K_M.gguf SECONDI=900
```

While all.llm runs, the test queries the model catalog (HTTPS to Hugging Face: DNS, TLS and
certificate verification on real hardware); with `HTTPS=1` it also downloads a model and
checks its SHA-256; with `NVIDIA=…` and `MODELLO_REMOTO=…` it sends a model, loads it on the
GPU and compares GPU and CPU. When it is done, the script asks all.llm to reboot at once
(`POST /api/prova/fine`, accepted only in test mode): `SECONDI` is only the upper limit.

To try the chat from a browser for a while:

```sh
make sessione HOST=user@address MODELLO_REMOTO=build/modelli/Qwen3-8B-Q4_K_M.gguf MINUTI=20
```

The script prints all.llm's address; open it from any device of the network. When the
minutes are over, the PC goes back to Linux by itself.

To remove everything from the test PC: `sudo allm-prova rimuovi`, then
`sudo rm /usr/local/sbin/allm-prova /etc/sudoers.d/allm-prova`.

## NVIDIA GPU

all.llm needs NVIDIA's GSP firmware, version 570.144, from the linux-firmware package
(`/lib/firmware/nvidia/<chip>/gsp/` on Linux). It can arrive in three ways:

- **over the network**: `tools/gpu-nvidia.sh http://<address> firmware` sends the files and
  runs the driver steps; `tools/gpu-nvidia.sh http://<address> salva` keeps them on the SSD
  of an installed PC, which then prepares the GPU by itself at every boot (about 1 s);
- **on the boot drive**: decompressed in `allm/firmware/nvidia/` (`fmc-570.144.bin`,
  `bootloader-570.144.bin`, `gsp-570.144.bin` and `chip.txt` with the chip name, for Blackwell),
  where `sudo allm-prova firmware gb203` puts them on a remote test PC;
- **step by step** for debugging: `tools/gpu-nvidia.sh http://<address> gsp|info|calcolo|stato`.

Useful checks once a model is loaded:

```sh
tools/gpu-nvidia.sh http://<address> modello          # GPU against CPU: logits, greedy text, speed
tools/gpu-nvidia.sh http://<address> modello-profilo  # GPU time of every program
tools/gpu-nvidia.sh http://<address> formati          # every product format against the CPU
tools/gpu-nvidia.sh http://<address> riavvia-gsp      # Ada: restart GSP-RM without rebooting the PC
```

## Installation on the SSD (PC without an operating system)

A PC dedicated to all.llm keeps it on its internal disk: it then boots by itself and is
updated over the network.

1. `make usb-installa DEV=/dev/sdX` creates (the first time) the update key in
   `~/.config/all.llm/chiave-aggiornamenti` and writes the installation stick. **Never publish
   this key.**
2. Boot the PC from the stick. all.llm lists the internal disks seen by the firmware and asks
   for confirmation with **S**: the whole content of the chosen disk is erased.
3. When the installation is done, remove the stick: the PC reboots from the SSD.

If the NVMe SSD does not appear in the list, the firmware has no NVMe driver: some 2014
motherboards (Intel 9 series) need a BIOS update with NVMe support.

Updates from the development PC:

```sh
make prova-ssd HOST=<address> [SECONDI=150]   # booted once, then the good kernel comes back
make aggiorna-ssd HOST=<address>              # becomes the stable kernel
tools/aggiorna-ssd.sh http://<address> stato  # slots, versions, kernel in use
tools/aggiorna-ssd.sh http://<address> riavvia
```

If a test kernel hangs, press reset: the stable one comes back at the next boot.

If all.llm stops answering (not even ping), the system watchdog reboots the PC by itself within
about two and a half minutes. The next boot log then shows `Blocco precedente del sistema` with
the report, also in `curl http://<address>/api/sistema` (`ultimo_blocco`); on the development
PC that built the kernel, `tools/simboli.py rapporto FILE` turns it into functions and source
lines. To see the screen, the monitor must be connected before the PC is switched on: all.llm
draws on the screen the firmware set up at boot. Holding Esc
during boot starts the base kernel of the EFI partition.

When accounts are configured, the developer tools need an administrator key:
`tools/accesso-strumenti.sh http://<address>` gets one with a request signed by the update key
and saves it in `~/.config/all.llm/strumenti/<address>/`; the GPU and model tools use it by
themselves.

## AMD GPU (Polaris), step by step

The driver is controlled over the network with signed requests; on an installed PC the
firmware is sent once and then the GPU is prepared by itself at every boot.

```sh
tools/gpu-amd.sh http://<address> firmware   # sends the AMD firmware from /lib/firmware/amdgpu
tools/gpu-amd.sh http://<address> smc        # starts the SMC
tools/gpu-amd.sh http://<address> carica     # the SMC loads RLC, CP, MEC, SDMA
tools/gpu-amd.sh http://<address> calcolo    # compute queue and a test program
tools/gpu-amd.sh http://<address> tabelle    # PowerPlay levels and EVV voltages (read only)
tools/gpu-amd.sh http://<address> clock      # engine at the highest level (after "tabelle")
tools/gpu-amd.sh http://<address> ventola    # fan driven by the temperature
tools/gpu-amd.sh http://<address> modello    # loaded model on the GPU against the CPU
tools/gpu-amd.sh http://<address> stato      # report (also: curl http://<address>/api/gpu)
```

Try GPU changes with a test kernel (`make prova-ssd HOST=<address> SECONDI=900`): if the GPU
hangs, the PC goes back to the good kernel by itself when the time is over.

To try a model on an installed PC (sent over the local network and loaded, on the GPU if it is
ready) and check the APIs:

```sh
tools/modello-remoto.sh http://<address> build/modelli/Qwen3-0.6B-Q8_0.gguf
tools/verifica-api.py --openai http://<address> --ollama http://<address>:11434
```
