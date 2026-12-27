# all.llm

**Oltre Linux. Oltre CUDA. Oltre il sistema operativo.**

all.llm è un sistema per l'inferenza AI che si avvia direttamente dal firmware
UEFI della scheda madre: niente Linux, niente Windows, niente CUDA, niente
driver del produttore, niente libc. Il PC si accende, carica all.llm da una
chiavetta USB o dal proprio disco interno e da quel momento CPU, memoria, dischi,
schede di rete e GPU sono gestiti solo da all.llm.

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

> **Stato (dicembre 2026): i modelli girano senza sistema operativo, su CPU, su GPU AMD e su GPU NVIDIA.**
>
> - **CPU**: sul portatile di prova (24 CPU) Qwen3-8B Q4_K_M a 13,5 token/s e
>   Qwen3-0.6B a 107 token/s, con risultati confrontati con llama.cpp.
> - **GPU AMD senza driver AMD**: sulla Radeon RX 580 del PC di prova all.llm
>   avvia da solo il processore di gestione (SMC) e i motori di calcolo, porta i
>   clock al massimo con le tabelle del VBIOS (6,2 TFLOPS, 203 GB/s) e governa la
>   ventola. I programmi di calcolo sono scritti in OpenCL C e compilati con LLVM.
>   **Qwen3-8B Q4_K_M gira sulla GPU a 28,5 token/s** (5,6 sulla CPU dello stesso
>   PC), Qwen3-0.6B a 149 token/s; i modelli più grandi della VRAM si dividono fra
>   GPU e CPU (qwen3:14b a 6 token/s, 2,4 sulla sola CPU).
> - **GPU NVIDIA senza driver NVIDIA**: sulla RTX 5080 Laptop (Blackwell) del
>   portatile di prova all.llm avvia il firmware GSP di NVIDIA (quello pubblico di
>   linux-firmware) e fa da solo il resto: memoria e tabelle delle pagine della
>   GPU, canale di calcolo, copy engine (45 GB/s dalla RAM alla VRAM). I programmi
>   sono scritti in GLSL e compilati in SASS con NAK, il compilatore libero di Mesa.
>   **Qwen3-8B Q4_K_M gira sulla GPU a 105 token/s** (11 sulla CPU dello stesso
>   portatile), Qwen3-0.6B a 325 token/s, qwen3:14b a 57,4; i modelli più grandi
>   della VRAM si dividono fra GPU e CPU (qwen3:32b a 6,8 token/s, 2,5 sulla sola
>   CPU). Stesse risposte della CPU, anche tramite le API. Come fa sotto Linux il
>   demone `nvidia-powerd`, all.llm alza il limite di potenza della GPU del
>   portatile solo mentre lavora (la memoria va alla frequenza massima) e lo
>   riabbassa a riposo; consumo, temperatura e frequenze si vedono nella pagina.
>   La domanda (e nella chat tutta la conversazione) si elabora a blocchi di 32
>   token con le unità tensoriali (prodotti int8 e f16, attenzione in f16): 993
>   token/s con Qwen3-8B sul portatile, 907 con Muse-Glimmer sulla RTX 4090 (746 su
>   una domanda di 122 000 token, 597 su una di 400 000). Qwen4-35B-A3B (MoE con
>   DeltaNet) elabora la domanda a blocchi di 128 token con i token raggruppati per
>   esperto (ogni esperto usato si legge una volta per blocco) e lettura HC, DeltaNet e
>   attenzione preparate per tutto il blocco: su un testo vario 1900 token/s sulla RTX 4090
>   con una domanda di 13 000 token, 1250 con una di 50 000.
>   Con i firmware GSP sul disco di avvio la GPU è pronta da sola all'accensione.
> - **Modelli**: dalla pagina web si sceglie il modello da **Hugging Face** o dal
>   **registro Ollama** (HTTPS con verifica dei certificati), vedendo prima se è
>   compatibile con la macchina e quanto andrà veloce. Formati: Q2_K, Q3_K, Q4_K,
>   Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q4_0/Q4_1/Q5_0/Q5_1, F16, BF16 sulla CPU; Q2_K,
>   Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, F16 sulla GPU NVIDIA (tutti tranne F16 anche
>   con la domanda a blocchi sulle unità tensoriali).
>   Architetture: Llama, Qwen2/Qwen2.5, Qwen3.
> - **App create dall'AI**: nella pagina si descrive un'app («una lista della spesa che
>   suggerisce ricette») e il modello caricato la scrive (una pagina HTML con CSS e
>   JavaScript); si modifica chiedendolo al modello, con l'annullamento dell'ultima
>   modifica. Le app girano nel browser in un riquadro isolato (niente internet, cookie o
>   sessione) e usano all.llm solo con l'oggetto `allm`: `allm.chat` (il modello) e
>   `allm.storage` (dati propri, salvati sull'SSD).
>
> Prossime tappe (più conversazioni insieme, velocità sulla GPU NVIDIA, più GPU insieme,
> nuove architetture): vedi [docs/ROADMAP.md](docs/ROADMAP.md).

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
5. salva un registro completo su `\allm\boot-log.txt` nel disco di avvio
   (chiavetta o partizione EFI dell'SSD; leggibile anche con `GET /api/registro`);
6. chiude i servizi del firmware (`ExitBootServices`) e installa le proprie
   tabelle GDT/IDT: da qui gira da solo sull'hardware;
7. avvia tutti i core della CPU e misura calcolo in parallelo e banda di memoria;
8. se è installato sul disco interno, lo legge con il proprio driver NVMe;
9. prepara la GPU AMD (Polaris), se c'è e se i firmware sono stati salvati sul
   disco: processore di gestione, motori di calcolo, ventola, clock;
10. invia il proprio registro in rete (UDP) con i driver Realtek RTL8125 e Intel
    e1000/e1000e: dal PC di sviluppo lo si legge con `tools/console-rete.py`;
11. ottiene un indirizzo via DHCP e l'ora esatta via NTP, e pubblica su
    `http://<indirizzo>/` la sua interfaccia web: **chat** con le risposte che
    compaiono man mano, **catalogo dei modelli** (Hugging Face, Ollama o un
    indirizzo qualsiasi) con la compatibilità calcolata sull'hardware (formato,
    architettura, memoria libera, velocità stimata), download con velocità e
    tempo mancante, modelli in memoria da caricare o eliminare, stato del sistema
    con CPU, memoria, GPU (VRAM usata, temperatura, ventola) e rete, pulsante per
    spegnere il PC;
12. offre le API **compatibili OpenAI** (`http://<indirizzo>/v1`) e **Ollama**
    (`http://<indirizzo>:11434`), con risposte anche a flusso: funzionano i
    programmi che già parlano con questi servizi (Open WebUI, plugin per editor, ...).
    I modelli girano sulla GPU AMD quando c'è, altrimenti sulla CPU;
13. pubblica le stesse cose anche in **HTTPS** (porta 443, e 11434 per Ollama): all.llm
    è l'autorità di certificazione di sé stesso (chiave ECDSA P-256 creata al primo
    avvio e salvata sull'SSD) e a ogni avvio rilascia il certificato del server con il
    suo indirizzo IP. Sui PC che lo usano si installa una volta il certificato
    dell'autorità, da `http://<indirizzo>/ca.crt` (o `/ca.pem`); l'impronta SHA-256 da
    confrontare è nel registro e in `/api/stato`;
14. protegge l'accesso con **account** (amministratore e utenti), **chiavi API per
    utente** e **chiavi Ollama** (vedi «Accesso sicuro» qui sotto).

### Accesso sicuro (HTTPS, account e chiavi API)

Finché non c'è un amministratore, all.llm resta aperto a tutta la rete (la pagina lo
segnala). Per configurare l'accesso:

1. si installa sul proprio PC il certificato dell'autorità di all.llm (vedi sotto);
2. si apre `https://<indirizzo>/#configura` e si crea l'amministratore (nome, cognome,
   nome utente e password) con il **codice
   che compare sullo schermo del PC di all.llm** (e nella sua barra di stato: non passa
   mai dalla rete, né dalla console di rete né dal registro; cambia dopo 5 tentativi
   sbagliati).

Da quel momento:

- tutto passa in **HTTPS**: in chiaro la pagina rimanda all'HTTPS e le API rispondono
  con un errore (restano in chiaro solo il certificato, `/ca.crt` e `/ca.pem`, e le
  richieste firmate con la chiave degli aggiornamenti);
- la pagina chiede nome utente e password (PBKDF2-HMAC-SHA256, sessione in un cookie
  `Secure`/`HttpOnly`/`SameSite=Strict`, 7 giorni); l'amministratore crea gli utenti dal
  pannello **Account** (nome, cognome, nome utente e password), e ogni utente crea lì le sue **chiavi API** (`allm-…`, mostrate
  una volta sola, conservate solo come SHA-256) e registra le sue **chiavi Ollama**;
- gli utenti usano chat e modelli; scaricamenti, eliminazioni, GPU, sistema e account
  degli altri sono dell'amministratore.

Il **manuale** per configurare un altro PC (certificato, client ollama, OpenCode, con i
comandi per Windows, Linux e macOS) lo serve all.llm stesso: `http://<indirizzo>/manuale`
(link anche nel pannello Account e nel modulo di accesso), con l'indirizzo, l'impronta del
certificato e una configurazione di OpenCode pronta con i modelli scaricati.

**Certificato dell'autorità** (`http://<indirizzo>/ca.crt`, una volta per PC; l'impronta
SHA-256 deve coincidere con quella nel registro di all.llm):

| Sistema | Comando |
|---|---|
| Windows (PowerShell) | `Import-Certificate -FilePath .\allm-ca.crt -CertStoreLocation Cert:\CurrentUser\Root` (o doppio clic sul file → Installa certificato → Autorità di certificazione radice attendibili) |
| Ubuntu/Debian | `sudo cp allm-ca.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates` (il file deve essere PEM: lo sono sia `/ca.crt` sia `/ca.pem`) |
| Fedora | `sudo cp allm-ca.crt /etc/pki/ca-trust/source/anchors/ && sudo update-ca-trust` |
| macOS | `sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain allm-ca.crt` |

Il client ollama (Go), curl e i browser su Windows e macOS usano l'archivio del
sistema. Python (`requests`, `httpx`, la libreria openai) e Node.js/Bun (Continue,
OpenCode) hanno il proprio: `SSL_CERT_FILE=/percorso/allm-ca.pem` (Python; attenzione: per
OpenSSL questa variabile *sostituisce* i certificati del sistema, quindi va impostata solo
per il programma) e `NODE_EXTRA_CA_CERTS=/percorso/allm-ca.pem` (Node e Bun, si aggiunge ai
loro). OpenCode 2 lo imposta per il suo servizio con
`opencode service set env NODE_EXTRA_CA_CERTS /percorso/allm-ca.pem` e `opencode service restart`. Firefox e Chrome su Linux: importare il
file tra le autorità nelle impostazioni dei certificati.

**Chiavi API** (pannello Account → Chiavi API):

```sh
curl https://<indirizzo>/v1/chat/completions -H "Authorization: Bearer allm-…" \
  -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Ciao!"}]}'
# programmi compatibili OpenAI (Aider, OpenCode, Continue, librerie openai)
export OPENAI_BASE_URL=https://<indirizzo>/v1 OPENAI_API_KEY=allm-…
```

La stessa chiave vale sulla porta Ollama per i programmi che mandano l'intestazione
`Authorization` (`https://<indirizzo>:11434`).

**OpenCode 2** (provato con la 2.6.7, anche con le chiamate agli strumenti): la chiave in un
file leggibile solo dall'utente (per esempio `~/.config/all.llm/opencode-chiave`), il
certificato per il servizio di OpenCode come sopra, e in `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "allm": {
      "name": "all.llm",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "https://<indirizzo>/v1", "apiKey": "{file:~/.config/all.llm/opencode-chiave}" },
      "models": {
        "Muse-Glimmer-1.5-30B-INT4-Q4_K": { "name": "Muse Glimmer 1.5 30B", "limit": { "context": 32768, "output": 8192 } }
      }
    }
  },
  "model": "allm/Muse-Glimmer-1.5-30B-INT4-Q4_K"
}
```

I nomi dei modelli sono quelli dei file senza `.gguf`; `limit.context` non deve superare il
contesto con cui all.llm ha caricato il modello (`ollama ps` o la pagina): le istruzioni di
OpenCode occupano già circa 10 000 token. all.llm manda i token usati alla fine delle
risposte a flusso (anche con `stream_options.include_usage`), così OpenCode sa quando
riassumere la conversazione. A ogni passo all.llm riusa la parte della conversazione già
elaborata (`cached_tokens` nelle risposte), anche quando OpenCode riscrive in modo diverso la
risposta precedente o chiede in mezzo il titolo della sessione: solo i token nuovi si
elaborano. Più client possono lavorare insieme (per esempio due sessioni di OpenCode e la
pagina): la conversazione che non serve in quel momento va nella RAM di sistema e torna
nella cache quando il suo client riprende (con Muse circa 90 MB e 7 ms per 5600 token).

**App create dall'AI dagli agenti**: oltre alla pagina, un programma può creare un'app con
il codice già scritto (`POST /api/app` con `{"nome": "...", "descrizione": "...", "codice":
"<!DOCTYPE html>..."}`), chiederla al modello (`{"descrizione": "..."}`), modificarla
(`POST /api/app/<id>/modifica` con `{"richiesta": "..."}` o `/codice` con il codice nuovo),
annullare l'ultima modifica (`/annulla`) ed eliminarla (`/elimina`); `GET /api/app` dà
l'elenco e lo stato del lavoro del modello, `GET /api/app/<id>` il codice.

**Aider** (provato con la 0.86.2, formati di modifica `whole` e `diff`, a flusso e no):

```sh
OPENAI_API_BASE=https://IP-RETE-LOCALE/v1 OPENAI_API_KEY=allm-... \
  aider --model openai/Muse-Glimmer-1.5-30B-INT4-Q4_K --edit-format diff
```

Aider è in Python (httpx): se non usa i certificati del sistema, si aggiunge
`SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` (o il file dell'autorità di all.llm) al
comando. Le richieste di Aider per i messaggi di commit non tolgono la conversazione dalla
cache (domande di passaggio).

**Codex CLI** (provato con la 0.180.0, API Responses `POST /v1/responses`, anche a flusso,
con chiamate agli strumenti e ragionamento): in `~/.codex/config.toml`

```toml
model = "Muse-Glimmer-1.5-30B-INT4-Q4_K"
model_provider = "allm"
model_context_window = 817408

[model_providers.allm]
name = "all.llm"
base_url = "https://IP-RETE-LOCALE/v1"
env_key = "ALLM_API_KEY"
wire_api = "responses"
```

poi `ALLM_API_KEY=allm-... codex` (o `codex exec "..." < /dev/null` senza interfaccia). Il
certificato dell'autorità di all.llm deve essere fra quelli del sistema. `previous_response_id`
non c'è: Codex manda sempre tutta la conversazione e all.llm riusa la parte già elaborata.

**Client ollama da terminale**: si registra nel pannello Account (Chiavi Ollama) il
contenuto di `~/.ollama/id_ed25519.pub` (Windows: `%USERPROFILE%\.ollama\id_ed25519.pub`;
se manca: `ssh-keygen -t ed25519 -N "" -f ~/.ollama/id_ed25519`), poi:

```sh
export OLLAMA_AUTH=1 OLLAMA_HOST=https://<indirizzo>:11434      # Windows: setx OLLAMA_AUTH 1 e setx OLLAMA_HOST ...
ollama list
ollama run <modello>
```

Con `OLLAMA_AUTH=1` il client firma ogni richiesta con la sua chiave ed25519; all.llm
verifica la firma (valida 10 minuti) con la chiave registrata (provato con i client 0.9.2 e
0.40.25). Con Ollama installato come snap (Ubuntu) lo snap sostituisce `OLLAMA_HOST` con la
sua impostazione e tiene la chiave in `~/snap/ollama/current/.ollama/`: crearla lì con
`ssh-keygen`, registrarla e usare il programma dello snap direttamente:
`alias ollama-allm='HOME=$HOME/snap/ollama/current OLLAMA_AUTH=1 OLLAMA_HOST=https://<indirizzo>:11434 /snap/ollama/current/bin/ollama'`.

**Strumenti del PC di sviluppo**: `tools/accesso-strumenti.sh http://<indirizzo>` ottiene
in HTTPS una chiave dell'amministratore con una richiesta firmata con la chiave degli
aggiornamenti e la salva in `~/.config/all.llm/strumenti/<indirizzo>/` (mai su GitHub);
da lì `gpu-nvidia.sh`, `gpu-amd.sh`, `modello-remoto.sh` e `acpi-tabelle.sh` la usano da
soli. Serve anche se l'amministratore dimentica la password: con quella chiave si
reimposta (`POST /api/utenti/modifica` con `{"utente":…,"password":…}`).

### Modelli e API, dal PC di sviluppo

Gli esempi sono per un all.llm senza accesso configurato; con l'accesso si usa
`https://` e si aggiunge `-H "Authorization: Bearer allm-…"` (chiave di un amministratore
per scaricare ed eliminare modelli).

```sh
# da Hugging Face (con verifica SHA-256), dal registro Ollama o da un PC della rete locale
curl -X POST -d '{"fonte":"hf","repo":"Qwen/Qwen3-0.6B-GGUF","file":"Qwen3-0.6B-Q8_0.gguf"}' http://<ip-allm>/api/scarica
curl -X POST -d '{"fonte":"ollama","modello":"qwen3","tag":"0.6b"}' http://<ip-allm>/api/scarica
tools/modello-remoto.sh http://<ip-allm> build/modelli/Qwen3-0.6B-Q8_0.gguf   # file locale, scaricato e caricato
curl -X POST --data "Qwen3-0.6B-Q8_0.gguf" http://<ip-allm>/api/carica
# contesto scelto (0 = il più grande che entra) e senza il modulo visivo: niente immagini,
# ma la sua VRAM va al contesto (Muse-Glimmer sulla RTX 4090: 1 048 576 token, con il modulo visivo 817 408)
curl -X POST -d '{"file":"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf","contesto":0,"immagini":false}' http://<ip-allm>/api/carica
curl http://<ip-allm>/v1/chat/completions -d '{"messages":[{"role":"user","content":"Ciao!"}]}'
curl http://<ip-allm>:11434/api/chat -d '{"model":"Qwen3-0.6B-Q8_0","messages":[{"role":"user","content":"Ciao!"}]}'
```

Prova della RAM (per esempio dopo aver attivato XMP nel BIOS): scrive e rilegge
schemi su tutta la memoria libera con tutte le CPU, mentre la rete resta servita;
con `"tutta":true` toglie prima il modello e alla fine lo ricarica. L'esito è
anche nel registro, con la temperatura della CPU (Intel).

```sh
curl -X POST -d '{"secondi":900,"tutta":true}' http://<ip-allm>/api/prova/memoria
curl http://<ip-allm>/api/prova/memoria     # in corso / finita: GiB, passaggi, errori, temperatura
```

I modelli scaricati restano nella RAM: dopo un riavvio vanno scaricati di nuovo
(l'archivio su disco è una delle prossime tappe).

### Installazione sull'SSD e aggiornamenti dalla rete

Un PC dedicato può tenere all.llm sul disco interno, senza chiavetta:

```sh
make usb-installa DEV=/dev/sdX     # chiavetta di installazione (con la chiave degli aggiornamenti)
# avvio del PC dalla chiavetta: all.llm elenca i dischi e chiede conferma (tasto S)
make prova-ssd HOST=<ip>           # kernel nuovo, avviato una volta sola: se si blocca torna quello buono
make aggiorna-ssd HOST=<ip>        # kernel nuovo come definitivo
```

Sul disco: partizione EFI (kernel di base), partizione «all.llm sistema» con due
posti per il kernel (definitivo e prova) e i firmware della GPU, e partizione
«all.llm dati» riservata all'archivio dei modelli (non ancora usata). Gli
aggiornamenti sono firmati (HMAC-SHA256 con una chiave creata sul PC di
sviluppo e scritta sulla chiavetta di installazione); all.llm li scrive sull'SSD
con un proprio driver NVMe e li verifica prima di riavviarsi. Se il kernel di
prova si blocca, al riavvio torna quello buono.

La GPU AMD si prepara la prima volta dalla rete (`tools/gpu-amd.sh http://<ip>
firmware`: i firmware AMD vengono dal pacchetto linux-firmware del PC di
sviluppo); su un PC installato restano sul disco e la GPU si prepara da sola a
ogni avvio.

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
make test       # prova automatica in QEMU: avvio, rete, API, eccezioni, riavvio, spegnimento
make test-llm   # prove del motore di inferenza su Linux
make test-ssd   # QEMU: installazione sull'SSD e aggiornamenti firmati
```

I programmi per la GPU (`kernel/src/gpu/`) sono già compilati nel repository;
per rigenerarli servono `llvm-mc` e `clang` (LLVM 20) per la GPU AMD
(`tools/gpu-programmi.sh`) e una build di Mesa con NAK per la GPU NVIDIA
(`tools/gpu-programmi-nvidia.sh`, vedi `tools/nak-compila.sh`).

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
| `kernel/src/acpi.rs`, `pci.rs`, `power.rs` | tabelle ACPI, enumerazione PCI Express, riavvio e spegnimento |
| `kernel/src/drivers/` | seriale, framebuffer, font, rete (RTL8125, e1000/e1000e), NVMe |
| `kernel/src/disco.rs` | installazione sull'SSD, posti del kernel, aggiornamenti firmati |
| `kernel/src/simd.rs` | primitive di calcolo SSE2/AVX2/AVX-512 |
| `kernel/src/net/` | TCP/IP, DHCP, DNS, NTP, server HTTP con la pagina web e le API, client HTTP/HTTPS, catalogo |
| `kernel/src/ai.rs` | inferenza nel kernel (CPU o GPU) |
| `kernel/src/amdgpu.rs`, `atom.rs` | driver GPU AMD Polaris, interprete delle tabelle ATOM del VBIOS |
| `kernel/src/amdgpu_llm.rs`, `gpu/` | inferenza sulla GPU AMD, programmi OpenCL e GCN |
| `kernel/src/nvidia*.rs`, `gpu/nvidia/` | driver GPU NVIDIA (GSP-RM, memoria, canali) e inferenza, programmi GLSL compilati con NAK |
| `llm/` | motore di inferenza (GGUF, tokenizer, transformer), provabile su Linux |
| `tools/` | immagine, QEMU, chiavetta, prove remote, aggiornamenti, GPU, modelli |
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
(`tools/gpu-amd.sh`) e restano sul disco del PC installato. I programmi per la
GPU si compilano con LLVM (Apache-2.0 con eccezione LLVM), usato solo come
strumento. La licenza di all.llm sarà scelta prima di rendere pubblico il
repository.
