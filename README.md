# all.llm

**Oltre Linux. Oltre CUDA. Oltre il sistema operativo.**

all.llm è un sistema per l'inferenza AI che si avvia direttamente dal firmware
UEFI della scheda madre: niente Linux, niente Windows, niente CUDA, niente
driver del produttore, niente libc. Il PC si accende, carica all.llm da una
chiavetta USB e da quel momento CPU, memoria, schede di rete e GPU sono gestite
solo da all.llm.

all.llm esegue i modelli di linguaggio direttamente sull'hardware, senza
sistema operativo. È un progetto
indipendente, scritto da zero in Rust, con driver
separati dal resto del sistema e codice portabile, così da supportare molto
hardware diverso:

- **molto hardware supportato**: qualsiasi PC x86-64 con UEFI, GPU NVIDIA *e* AMD;
- **più GPU insieme** (anche di marche diverse) per i modelli più grandi;
- **accesso dalla rete**: gli altri dispositivi usano un'API compatibile con
  OpenAI e Ollama, quindi funzionano i client esistenti;
- **modelli scaricati da più fonti** (Hugging Face, registro Ollama, ...);
- **un'unica interfaccia web** sia per la chat sia per la configurazione;
- **app create dall'AI** che girano dentro il sistema.

> Stato: **fase 0 completata** (avvio, rilevamento hardware, presa in carico
> della macchina), **fase 1 in corso** (console di rete e uso di tutti i core
> già funzionanti su hardware reale). L'inferenza vera arriva con le fasi
> successive: vedi [docs/ROADMAP.md](docs/ROADMAP.md).

## Cosa fa oggi

All'avvio all.llm:

1. prende il framebuffer dal firmware e apre una console grafica (font Terminus,
   colori, barra di stato) più una console seriale, se c'è;
2. riconosce la CPU (AVX2, AVX-512, ...) e attiva le unità vettoriali;
3. legge la mappa di memoria, le tabelle ACPI (CPU, controller degli interrupt,
   PCI Express) ed elenca tutti i dispositivi PCI, indicando GPU NVIDIA/AMD,
   schede di rete, NVMe e USB;
4. misura la velocità di calcolo di un core (SSE2, AVX2, AVX-512) e ne verifica
   i risultati;
5. salva un registro completo su `\allm\boot-log.txt` nella chiavetta;
6. chiude i servizi del firmware (`ExitBootServices`) e installa le proprie
   tabelle GDT/IDT: da qui gira da solo sull'hardware;
7. avvia tutti i core della CPU e misura calcolo in parallelo e banda di memoria;
8. invia il proprio registro in rete (UDP) con i driver Realtek RTL8125 e Intel
   e1000/e1000e: dal PC di sviluppo lo si legge con `tools/console-rete.py`.

![Schermata in QEMU](docs/img/fase0-qemu.png)

## Compilare e provare

Servono Linux, `rustup`, `qemu-system-x86`, `ovmf`, `mtools`, `gdisk`, `socat` e
`netpbm` (su Ubuntu: `sudo apt install qemu-system-x86 ovmf mtools gdisk socat netpbm`).
La versione di Rust (nightly fissata) viene scaricata da sola grazie a
`rust-toolchain.toml`.

```sh
make            # compila build/allm.efi
make image      # crea l'immagine avviabile build/allm.img
make run        # avvia in una macchina virtuale con finestra
make test       # prova automatica in QEMU (la stessa della CI)
```

## Provarlo su un PC vero

Vedi [docs/PROVA-SU-HARDWARE.md](docs/PROVA-SU-HARDWARE.md). In breve:

```sh
make usb DEV=/dev/sdX    # cancella la chiavetta e ci scrive all.llm
```

poi si avvia il PC dalla chiavetta, con il boot UEFI e Secure Boot disattivato.

## Struttura

| Percorso | Contenuto |
|---|---|
| `kernel/` | il sistema (Rust `no_std`, target UEFI personalizzato) |
| `kernel/src/efi.rs` | interfacce UEFI usate solo durante l'avvio |
| `kernel/src/arch/` | CPU, porte I/O, GDT/IDT ed eccezioni |
| `kernel/src/acpi.rs`, `pci.rs` | tabelle ACPI ed enumerazione PCI Express |
| `kernel/src/drivers/` | seriale, framebuffer, font |
| `kernel/src/simd.rs` | primitive di calcolo SSE2/AVX2/AVX-512 |
| `tools/` | creazione dell'immagine, QEMU, scrittura della chiavetta |
| `docs/` | roadmap, architettura, guida alle prove |

## Licenze

Il font incorporato è *Terminus Font* (SIL Open Font License 1.1,
`kernel/assets/fonts/LICENSE-Terminus-OFL.txt`). La licenza di all.llm sarà
scelta prima di rendere pubblico il repository.
