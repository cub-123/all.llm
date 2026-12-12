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

> Stato: **i modelli girano senza sistema operativo.** Sul portatile di prova
> all.llm scarica un modello GGUF dalla rete locale (Qwen3-8B Q4_K_M, 4,8 GB,
> in 18 s), lo carica e risponde tramite un'API compatibile OpenAI:
> **Qwen3-8B a 13,5 token/s, Qwen3-0.6B a 107 token/s su 24 CPU**. Formati
> Q8_0, Q6_K, Q5_K_M, Q4_K_M; risultati confrontati con llama.cpp. Dalla pagina
> web si sceglie il modello da **Hugging Face** o dal **registro Ollama** (HTTPS
> con verifica dei certificati) vedendo subito quali sono compatibili con la
> macchina. **Prima GPU al lavoro**: sulla Radeon RX 580 del PC di prova all.llm
> avvia da solo il processore di gestione (SMC), carica i motori di calcolo e
> esegue programmi GCN compilati con LLVM, senza driver AMD; con le tabelle del
> VBIOS porta i clock al massimo: **6,2 TFLOPS e 203 GB/s** di banda della VRAM,
> con la ventola governata dalla temperatura; sul PC installato la GPU si
> prepara da sola a ogni avvio. I programmi per la GPU sono scritti in OpenCL C
> e compilati con LLVM: **Qwen3-8B Q4_K_M gira interamente sulla GPU a 28,5
> token/s** (5,6 sulla CPU dello stesso PC) e Qwen3-0.6B a 149 token/s; i modelli
> più grandi della VRAM si dividono fra GPU e CPU (qwen3:14b a 6 token/s, 2,4 sulla
> sola CPU).
> L'inferenza sulla GPU è la prossima tappa: vedi [docs/ROADMAP.md](docs/ROADMAP.md).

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
   e1000/e1000e: dal PC di sviluppo lo si legge con `tools/console-rete.py`;
9. ottiene un indirizzo via DHCP e pubblica su `http://<indirizzo>/` la sua
   interfaccia web: **chat** con le risposte che compaiono man mano, **catalogo
   dei modelli** (Hugging Face, Ollama o un indirizzo qualsiasi) con la
   compatibilità calcolata sull'hardware (formato, architettura, memoria
   libera, velocità stimata), download con velocità e tempo mancante, modelli
   in memoria da caricare o eliminare, stato del sistema con CPU, memoria, GPU
   (VRAM usata, temperatura, ventola) e rete, pulsante per spegnere il PC;
10. offre le API **compatibili OpenAI** (`http://<indirizzo>/v1`) e **Ollama**
    (`http://<indirizzo>:11434`), con risposte anche a flusso: funzionano i
    programmi che già parlano con questi servizi (Open WebUI, plugin per editor, ...).

### Installazione sull'SSD e aggiornamenti dalla rete

Un PC dedicato può tenere all.llm sul disco interno, senza chiavetta:

```sh
make usb-installa DEV=/dev/sdX     # chiavetta di installazione (con la chiave degli aggiornamenti)
# avvio del PC dalla chiavetta: all.llm elenca i dischi e chiede conferma (tasto S)
make prova-ssd HOST=<ip>           # kernel nuovo, avviato una volta sola: se si blocca torna quello buono
make aggiorna-ssd HOST=<ip>        # kernel nuovo come definitivo
```

Sul disco: partizione EFI (kernel di base), partizione «all.llm sistema» con due
posti per il kernel (definitivo e prova) e partizione «all.llm dati» per i
modelli. Gli aggiornamenti sono firmati (HMAC-SHA256 con una chiave creata sul
PC di sviluppo e scritta sulla chiavetta di installazione); all.llm li scrive
sull'SSD con un proprio driver NVMe e li verifica prima di riavviarsi.

Esempio, dal PC di sviluppo:

```sh
# da Hugging Face (con verifica SHA-256), dal registro Ollama o da un PC della rete locale
curl -X POST -d '{"fonte":"hf","repo":"Qwen/Qwen3-0.6B-GGUF","file":"Qwen3-0.6B-Q8_0.gguf"}' http://<ip-allm>/api/scarica
curl -X POST -d '{"fonte":"ollama","modello":"qwen3","tag":"0.6b"}' http://<ip-allm>/api/scarica
curl -X POST --data "http://<ip-pc>:8000/Qwen3-0.6B-Q8_0.gguf" http://<ip-allm>/api/scarica
curl -X POST --data "Qwen3-0.6B-Q8_0.gguf" http://<ip-allm>/api/carica
curl http://<ip-allm>/v1/chat/completions -d '{"messages":[{"role":"user","content":"Ciao!"}]}'
curl http://<ip-allm>:11434/api/chat -d '{"model":"Qwen3-0.6B-Q8_0","messages":[{"role":"user","content":"Ciao!"}]}'
```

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
| `kernel/src/net/` | driver di rete in uso, TCP/IP, DHCP, server e client HTTP |
| `kernel/src/ai.rs` | inferenza nel kernel e API OpenAI |
| `llm/` | motore di inferenza (GGUF, tokenizer, transformer), provabile su Linux |
| `tools/` | creazione dell'immagine, QEMU, scrittura della chiavetta |
| `docs/` | roadmap, architettura, guida alle prove |

## Licenze

Il font incorporato è *Terminus Font* (SIL Open Font License 1.1,
`kernel/assets/fonts/LICENSE-Terminus-OFL.txt`). Per l'HTTPS all.llm usa
[rustls](https://github.com/rustls/rustls) (Apache-2.0/MIT/ISC), la crittografia
[RustCrypto](https://github.com/RustCrypto) tramite `rustls-rustcrypto`
(Apache-2.0/MIT) e i certificati radice di Mozilla da `webpki-roots`
(CDLA-Permissive-2.0). Gli indirizzi dei registri delle GPU AMD vengono dai
file di intestazione del driver amdgpu di Linux (licenza MIT); i firmware AMD
(pacchetto linux-firmware) non sono nel repository: si inviano dalla rete
(`tools/gpu-amd.sh`). La licenza di all.llm sarà
scelta prima di rendere pubblico il repository.
