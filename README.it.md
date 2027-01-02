# all.llm

[English](README.md) · **Italiano**

**Oltre Linux. Oltre CUDA. Oltre il sistema operativo.**

all.llm è un sistema per l'inferenza AI che si avvia direttamente dal firmware UEFI della
scheda madre: niente Linux, niente Windows, niente CUDA, niente driver del produttore,
niente libc. Il PC si accende, carica all.llm da una chiavetta USB o dal proprio SSD
interno e da quel momento CPU, memoria, dischi, schede di rete e GPU sono gestiti solo da
all.llm. Gli altri dispositivi della rete lo usano con **API compatibili OpenAI e Ollama**
e con un'interfaccia web integrata.

all.llm è un progetto indipendente, scritto da zero in Rust (`no_std`): esegue i modelli di
linguaggio direttamente sull'hardware, senza sistema operativo, con driver propri separati
dal resto del sistema, così da supportare molto hardware diverso:

- qualsiasi PC x86-64 con UEFI, GPU NVIDIA **e** AMD, e la CPU come ripiego;
- i modelli troppo grandi per una GPU divisi fra GPU di marche diverse e la CPU;
- accesso dalla rete con le API che i client esistenti già usano;
- modelli scaricati da Hugging Face, dal registro Ollama o dalla rete locale;
- un'unica interfaccia web per chat e configurazione;
- app e programmi scritti dall'AI che girano dentro il sistema.

> **Stato (dicembre 2026).** Tutto quello che segue gira su hardware vero ed è misurato,
> non stimato. Il progetto è giovane e lo sviluppa una persona con l'aiuto dell'AI: ci sono
> ancora limiti (vedi [Limiti](#limiti)). L'interfaccia web e il suo manuale sono in inglese
> e in italiano; i messaggi dell'avvio sono in italiano.

## Cosa fa

| Area | Dettagli |
|---|---|
| **Avvio** | Applicazione UEFI (`BOOTX64.EFI`) da chiavetta USB o installata su un SSD NVMe interno con due posti per il kernel (definitivo e di prova) e ritorno automatico a quello buono. Dopo `ExitBootServices` gira da sola su tutti i core della CPU con tabelle delle pagine, GDT/IDT e driver propri. |
| **GPU NVIDIA** | Driver proprio: avvia il firmware GSP-RM firmato da NVIDIA (quello pubblico di linux-firmware, versione 570.144) e fa da sé il resto: memoria e tabelle delle pagine della GPU, canali di calcolo e di copia, limite di potenza e sensori. I programmi per la GPU sono scritti in GLSL e compilati in anticipo in SASS con NAK, il compilatore libero di Mesa; per elaborare le domande usa le unità tensoriali (int8 e f16). |
| **GPU AMD** | Driver proprio per Polaris (RX 470/480/570/580): avvia lo SMC con il firmware AMD, carica i motori di calcolo, alza i clock con le tabelle del VBIOS (contiene un interprete ATOM) e governa la ventola. I programmi sono scritti in OpenCL C e compilati in anticipo con LLVM. Più schede AMD lavorano insieme. |
| **CPU** | Inferenza con AVX2 (e AVX-512 dove c'è) su tutti i core; usata anche per gli strati che non entrano nella VRAM. |
| **Modelli** | File GGUF. Architetture: Llama 3.x, Qwen2/Qwen2.5, Qwen3, Qwen4-35B-A3B (MoE con Gated DeltaNet e attenzione sparsa), Muse-Glimmer 1.5. Immagini per Qwen4 e Muse-Glimmer con i loro moduli visivi (mmproj). Chiamate agli strumenti e ragionamento nel formato proprio di ogni modello. |
| **Formati** | CPU: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, F16, BF16, F32. GPU NVIDIA: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, F16. GPU AMD: Q4_K, Q6_K, Q8_0, F16. |
| **Contesti lunghi** | Cache KV a 8 bit e anelli per gli strati a finestra: Muse-Glimmer gira con tutto il suo contesto nativo di 1 048 576 token su una RTX 4090. |
| **Rete** | Driver propri per Realtek RTL8125/8126/8127 (2,5/5 GbE), Intel I225/I226 (2,5 GbE) e Intel e1000/e1000e (82540/82545/82574); con più schede il traffico passa dalla prima collegata; TCP/IP con [smoltcp](https://github.com/smoltcp-rs/smoltcp), DHCP, DNS, NTP, il nome `allm.local` nella rete locale (mDNS); client HTTP e HTTPS (TLS 1.2/1.3 con [rustls](https://github.com/rustls/rustls)) per scaricare i modelli. |
| **API** | OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/responses` (a flusso, strumenti, immagini, ragionamento, token usati). Ollama sulla porta 11434: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`. |
| **Interfaccia web** | In inglese o in italiano (scelta nella pagina, o la lingua del browser). Chat con le risposte che compaiono man mano e le immagini, catalogo dei modelli da Hugging Face e dal registro Ollama con la compatibilità e la velocità stimata per questa macchina, download sull'SSD, caricamento dei modelli con il contesto scelto, stato del sistema (CPU, RAM, GPU con VRAM, temperatura, consumo, frequenze), account e chiavi API, app. |
| **Archivio dei modelli** | I modelli scaricati restano sull'SSD interno (verificati con SHA-256) e l'ultimo modello caricato si ricarica da solo all'avvio. Un download interrotto riprende da dove si era fermato, sia dopo un guasto della rete sia dopo un riavvio. La tabella a n-grammi di Qwen4 (13 GiB) resta sull'SSD e si legge riga per riga con l'NVMe. |
| **Conversazioni** | La cache KV si riusa fra le richieste, quindi si elaborano solo i token nuovi, anche quando gli agenti riscrivono i turni precedenti o fanno domande di passaggio (titoli, messaggi di commit). Più conversazioni possono essere attive insieme: quelle ferme vanno nella RAM di sistema e tornano quando il loro client riprende. La conversazione lunga si salva anche sull'SSD dopo ogni risposta, così dopo un riavvio si rilegge in pochi secondi invece di essere elaborata di nuovo. |
| **Cluster** | Più PC con all.llm lavorano come uno: dopo un abbinamento fatto una volta sola (un codice sullo schermo dell'altro PC, impronta controllata a occhio), ognuno elenca i modelli di tutti e manda ogni richiesta al PC che ha quel modello, anche a flusso. |
| **Sicurezza** | HTTPS con un'autorità di certificazione propria, account (password con PBKDF2, cookie di sessione sicuri), chiavi API per utente, chiavi dei client Ollama (firme ed25519), aggiornamenti del kernel firmati. L'IOMMU (AMD-Vi o Intel VT-d) è attiva: i dispositivi senza driver non possono fare DMA e quelli che all.llm usa vedono la RAM attraverso tabelle delle pagine che lasciano il codice del kernel in sola lettura e le tabelle delle pagine fuori portata (`GET /api/iommu`, modo `protetto`/`passthrough`/`spento` con `POST /api/iommu`). |
| **Sorveglianza** | Con almeno 4 CPU un core controlla il ciclo principale: se resta fermo per più di due minuti, annota dove si trova la CPU principale (NMI), salva il rapporto sull'SSD e riavvia il PC; all'avvio successivo il rapporto compare nel registro (`GET /api/sistema` → `ultimo_blocco`, `tools/simboli.py` lo traduce in righe del sorgente). Un segno sull'SSD, riscritto ogni 30 s, dice all'avvio dopo se il precedente è finito all'improvviso o perché è stato riavviato (`avvio_precedente`). Una scheda di rete che smette di ricevere o di trasmettere si reinizializza da sola (`GET /api/rete`). |
| **App** | Si descrive un'app nell'interfaccia web («una lista della spesa che suggerisce ricette») e il modello caricato la scrive come pagina HTML. Gira isolata nel browser (niente rete, cookie o sessione) e parla con all.llm solo con `allm.chat` e `allm.storage` (dati salvati sull'SSD). |
| **Programmi** | Si descrive un'attività («ogni mattina chiedi al modello tre idee per la giornata», «conta le esecuzioni») e il modello caricato la scrive in WebAssembly in formato testo; all.llm la traduce con il proprio assemblatore WAT e la esegue con l'interprete [wasmi](https://github.com/wasmi-labs/wasmi), a richiesta, ogni N minuti o ogni giorno a un'ora, anche con la pagina chiusa. Un programma vede solo `allm.chat`, i propri dati (`get`/`set`), l'ora, un registro e un risultato; calcolo, memoria e domande al modello per esecuzione sono limitati. Se il codice non si traduce, l'errore torna al modello (fino a tre tentativi). API: `/api/programmi`. |

## Prestazioni misurate

| Hardware | Modello | Generazione | Elaborazione della domanda |
|---|---|---|---|
| RTX 4090 (Ada) | Qwen4-35B-A3B Q4_K_S | 110 token/s | 2315 token/s (556 token), 1899 (13 000), 1252 (50 000) |
| RTX 4090 | Muse-Glimmer 1.5 30B INT4 | 50 token/s | 907 token/s (512 token) |
| RTX 4090 | Muse-Glimmer 1.5 30B Q4_K_M, contesto di 902 144 token | 46 token/s; 37,7 a 524 288 token di profondità, 33,9 a 901 888 | 998 token/s (un blocco di 64 token); 273 190 token in 341 s |
| RTX 4090 | qwen3:32b Q4_K_M | 39,8 token/s | 531 token/s |
| RTX 4090 | Qwen3-8B Q4_K_M | 145 token/s | 2995 token/s (512 token) |
| RTX 5080 Laptop (Blackwell) | Qwen3-8B Q4_K_M | 105 token/s | 993 token/s |
| RTX 5080 Laptop | qwen3:14b | 57,4 token/s | |
| Radeon RX 580 (Polaris) | Qwen3-8B Q4_K_M | 28,5 token/s | |
| Due RX 580 + Core i9-9900K | Qwen3-8B Q4_K_M, contesto di 40 960 token | 28 token/s; 21,6 a 10 429 token di profondità, 13,7 a 38 758 | 177 token/s (512 token), 155 (1621); 38 758 token in circa 11 minuti |
| Due RX 580 + Core i9-9900K | qwen3:32b Q4_K_M, 43 strati su 64 sulle GPU | 3,2 token/s | 16 token/s (1621 token) |
| Core Ultra 9 275HX, solo CPU (24 thread) | Qwen3-8B Q4_K_M | 13,5 token/s | |
| Ryzen 9 7950X3D, solo CPU (AVX-512, DDR5 a 3600) | Qwen3-8B Q4_K_M | 8,8 token/s | 100 token/s (117 token), 97 (632), 92 (1293) |
| RTX 4090 + Ryzen 9 7950X3D | qwen3:32b Q4_K_M, 40 strati su 64 sulla GPU | 5,2 token/s | 57 token/s (632 token) |

I risultati si confrontano con il motore della CPU (e il motore della CPU con llama.cpp):
stessi token più probabili e stesso testo greedy. Le velocità della domanda di Qwen4 sono
misurate tramite le API su un testo vario (codice sorgente e documentazione).

**A riposo** le GPU scendono alle frequenze più basse dopo 1 minuto senza lavori (si sceglie
nella pagina, «GPU a riposo dopo», oppure con `POST /api/riposo {"secondi": N}`, 0 = mai): il
modello resta caricato e la prima richiesta le riporta su in pochi millisecondi. RTX 4090 a
riposo 4,1 W invece di 47 W (P8 invece di P0), RTX 5080 del portatile 6,8 W invece di 17,5; le
due RX 580 a 300 MHz (motore e memoria) invece di 1366 e 2000 MHz, e da 65 e 49 °C a 43 e
28 °C (il loro consumo non si misura). Riposa anche la CPU: senza niente da fare il core
principale si ferma 1 ms alla volta invece di interrogare la rete senza sosta (una richiesta
aspetta al più 1 ms in più), e i core abbassano la preferenza di prestazioni fino al lavoro
successivo. Pacchetto della CPU a riposo: Ryzen 9 7950X3D 23 W invece di 39, Core i9-9900K
15 W invece di 23,8. Alla presa il PC di prova con l'i9-9900K e due RX 580 consuma a riposo
88-90 W invece di 260 W (con il riposo spento nello stesso avvio; quasi tutta la differenza
sono le due schede).

## Hardware supportato

| Componente | Supportato | Provato su |
|---|---|---|
| PC | x86-64 con UEFI (Secure Boot spento, o acceso con una chiave propria aggiunta al firmware) | portatile HP OMEN MAX 16; ASUS Maximus XI Hero (Z390, i9-9900K); MSI Z97 (i7-4790K); QEMU con OVMF |
| GPU NVIDIA | da Turing (RTX 20) a Blackwell (RTX 50), con il firmware GSP 570.144 | RTX 4090 (AD102), RTX 5080 Laptop (GB203). Turing e Ampere usano lo stesso percorso di avvio di Ada ma non sono state provate. Le GPU più vecchie (GTX 900/1000) sono riconosciute ma non supportate. |
| GPU AMD | Polaris (RX 470/480/570/580) | due RX 580 da 8 GB |
| Rete | Realtek RTL8125/8126/8127, Intel I225/I226, Intel e1000 (82540/82545) ed e1000e (82574) | RTL8125B (2,5 GbE), I225-V (2,5 GbE, 297 MB/s nella rete locale), e1000/e1000e di QEMU |
| Dischi | NVMe | diversi SSD NVMe (installazione e archivio dei modelli) |
| Configurazioni miste | strati divisi fra schede AMD, una scheda NVIDIA e la CPU | qwen3:32b su RTX 4090 + RX 580 + CPU |

## Usarlo dagli altri computer

L'API OpenAI è a `http(s)://<indirizzo>/v1`, quella Ollama a `http(s)://<indirizzo>:11434`.
Come `<indirizzo>` va bene `allm.local`, il nome che all.llm annuncia nella rete locale (mDNS):
resta lo stesso anche se il router gli dà un altro indirizzo IP.
Client provati, anche con le chiamate agli strumenti:

- **OpenCode 2** (2.6.7): fornitore `openai-compatible` con una chiave API di all.llm;
- **Codex CLI** (0.180.0): API Responses (`wire_api = "responses"`);
- **Aider** (0.86.2): formati di modifica `whole` e `diff`;
- **client ollama** da terminale (0.9.2 e 0.40.25): `list`, `run`, `show`, `ps`, con la sua
  chiave ed25519 registrata in all.llm;
- **curl**; `tools/verifica-api.py` controlla le due API, a flusso e no, una contro l'altra.

```sh
curl https://<indirizzo>/v1/chat/completions -H "Authorization: Bearer allm-…" \
  -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Ciao!"}]}'
export OPENAI_BASE_URL=https://<indirizzo>/v1 OPENAI_API_KEY=allm-…   # programmi compatibili OpenAI
```

all.llm serve un manuale per configurare gli altri computer (certificato, ollama, OpenCode,
con i comandi per Windows, Linux e macOS) a `http://<indirizzo>/manuale`, già compilato con
il suo indirizzo, l'impronta del certificato e una configurazione di OpenCode per i modelli
scaricati.

<details>
<summary>Configurazione di OpenCode, Codex CLI, Aider e ollama</summary>

**OpenCode 2**: la chiave API in un file leggibile solo da te (per esempio
`~/.config/all.llm/opencode-chiave`), il certificato per il servizio di OpenCode
(`opencode service set env NODE_EXTRA_CA_CERTS /percorso/allm-ca.pem` e `opencode service
restart`), poi in `~/.config/opencode/opencode.json`:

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
contesto con cui all.llm ha caricato il modello (lo mostrano `ollama ps` e la pagina web).

**Codex CLI**, in `~/.codex/config.toml`, poi `ALLM_API_KEY=allm-… codex`:

```toml
model = "Muse-Glimmer-1.5-30B-INT4-Q4_K"
model_provider = "allm"
model_context_window = 817408

[model_providers.allm]
name = "all.llm"
base_url = "https://<indirizzo>/v1"
env_key = "ALLM_API_KEY"
wire_api = "responses"
```

**Aider**:

```sh
OPENAI_API_BASE=https://<indirizzo>/v1 OPENAI_API_KEY=allm-… \
  aider --model openai/Muse-Glimmer-1.5-30B-INT4-Q4_K --edit-format diff
```

Aider usa httpx di Python: se non usa i certificati del sistema, si aggiunge
`SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` (o il file dell'autorità di all.llm) al
comando.

**Client ollama**: si registra nell'interfaccia web (Account → Chiavi Ollama) il contenuto
di `~/.ollama/id_ed25519.pub` (se manca: `ssh-keygen -t ed25519 -N "" -f
~/.ollama/id_ed25519`), poi:

```sh
export OLLAMA_AUTH=1 OLLAMA_HOST=https://<indirizzo>:11434
ollama list
ollama run <modello>
```

</details>

### Più PC (cluster)

I PC con all.llm nella stessa rete si possono abbinare dalla pagina di uno qualsiasi
(amministratore, sezione «Cluster»): si inserisce l'indirizzo IP dell'altro PC, che mostra
sul suo schermo un codice e l'impronta della sua autorità di certificazione. Si controlla
che la pagina mostri la stessa impronta, poi si inserisce il codice. Da lì i due PC si fidano
solo dell'autorità l'uno dell'altro e si chiamano con una chiave loro, che permette solo le
API dei modelli.

Poi ogni PC risponde per tutto il cluster: `/v1/models` e `/api/tags` elencano i modelli di
tutti e ogni richiesta va al PC che ha il modello caricato, altrimenti a uno che lo ha
nell'archivio (prima quello che ha ricevuto la richiesta, poi gli altri). La risposta torna
man mano che viene prodotta, anche a flusso, e una conversazione resta sempre sullo stesso
PC, dove c'è la sua cache. Se quel PC non risponde, la richiesta la fa il PC che l'ha
ricevuta. Così un client configurato con un solo indirizzo (per esempio `allm.local`)
raggiunge tutti i modelli.

Un modello si può anche dividere a strati fra più PC del cluster che hanno lo stesso file
(«dividi con» accanto al contesto al caricamento, oppure `"cluster": ["<PC>", ...]` in
`POST /api/carica`, con `"confini": [N, ...]` per scegliere i confini): questo PC calcola i
primi strati, gli altri PC i successivi nell'ordine dell'elenco, l'ultimo anche l'uscita.
Questo PC chiede a ogni altro PC quanti strati entrano nelle sue GPU (leggendo solo
l'intestazione del file), poi riempie prima le GPU NVIDIA, poi le schede AMD, e il resto lo
dà alla sua CPU. Ogni PC legge dal suo SSD solo gli strati che calcola. Fra i PC viaggia solo
lo stato residuo di ogni token (20-30 KB).

Llama 3.3 70B Instruct Q4_K_M (42,5 GB) sui PC di prova, stessa risposta greedy con due e con
tre PC:

| Divisione | Generazione | Domanda |
|---|---|---|
| PC con la RTX 4090 (CPU strati 0-11, RTX 4090 12-54) + due RX 580 (55-79) | 3,5 token/s | 1653 token in 54 s |
| RTX 4090 (0-42) + una RX 580 (43-52) + RTX 5080 del portatile (53-79) | 8,6 token/s | 1653 token in 24 s |

qwen3:32b su due PC (stessa risposta, token per token, della sola RTX 4090):

| Divisione | Generazione | Domanda |
|---|---|---|
| solo PC con le RX 580 (strati 0-20 sulla CPU) | 3,2 token/s | 1962 token in 102 s |
| RX 580 strati 0-39, RTX 4090 40-63 | 8,4 token/s | 1962 token in 34 s |
| RTX 4090 strati 0-39, RX 580 40-63 | 11,1 token/s | 1700 token in 20,3 s |
| automatica dal PC con le RX 580: RTX 4090 strati 1-63 | 25 token/s | 2174 token in 7,9 s |
| automatica dal PC con la RTX 4090: RTX 4090 strati 0-62 | 23,5 token/s | 1700 token in 6,3 s |

La divisione serve per i modelli che non entrano in un solo PC: un modello che entra in una
GPU va più veloce lì (qwen3:32b sulla sola RTX 4090: 39 token/s).

## Accesso sicuro

Finché non c'è un amministratore, all.llm è aperto a tutta la rete locale (la pagina web lo
segnala). Per proteggerlo:

1. si installa sul proprio computer l'autorità di certificazione di all.llm, da
   `http://<indirizzo>/ca.crt` (o `/ca.pem`); la sua impronta SHA-256 è nel registro
   dell'avvio e in `/api/stato`;
2. si apre `https://<indirizzo>/#configura` e si crea l'amministratore con il **codice
   mostrato sullo schermo del PC di all.llm** (non passa mai dalla rete e cambia dopo 5
   tentativi sbagliati).

Da quel momento tutto passa in HTTPS. In chiaro restano solo il certificato, il manuale e
le richieste di aggiornamento firmate con la chiave degli aggiornamenti. Gli utenti entrano
con la password; ognuno crea le sue chiavi API (`allm-…`, mostrate una volta sola e
conservate solo come SHA-256) e registra le sue chiavi Ollama. Gli utenti usano la chat e
caricano i modelli; scaricamenti, eliminazioni, GPU, sistema e account degli altri sono
dell'amministratore.

L'autorità di certificazione la crea il PC stesso al primo avvio e oltre agli indirizzi IP
può firmare solo i nomi locali `allm`, `allm.local` e `localhost` (vincoli sui nomi X.509):
non può firmare il nome di nessun sito di Internet, nemmeno se la sua chiave privata,
conservata in chiaro sull'SSD, venisse letta da chi ha accesso al disco. Gli indirizzi IP
non hanno vincoli perché BoringSSL (usato da Bun, quindi dal servizio di OpenCode) rifiuta
le catene con vincoli sugli indirizzi IP. Il certificato del server (395 giorni) si rifà a
ogni avvio, quando cambia l'indirizzo IP, 30 giorni prima della scadenza e quando l'orologio
esce dalla validità (ora dell'NTP arrivata dopo un certificato fatto con l'orologio del
firmware): un PC acceso per anni ha sempre un certificato valido, senza niente da fare sui
client.

L'amministratore può sostituire l'autorità (per esempio una creata da una versione
precedente senza vincoli sui nomi, o una la cui chiave potrebbe essere stata letta) con
`POST /api/accesso/autorita`: all.llm ne crea una nuova entro pochi secondi, la salva
sull'SSD al posto della vecchia e rilascia un nuovo certificato del server. Poi ogni client
deve installare di nuovo `/ca.crt`; chiavi API e account restano validi.

| Sistema | Installare l'autorità di certificazione |
|---|---|
| Windows (PowerShell) | `Import-Certificate -FilePath .\allm-ca.crt -CertStoreLocation Cert:\CurrentUser\Root` |
| Ubuntu/Debian | `sudo cp allm-ca.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates` |
| Fedora | `sudo cp allm-ca.crt /etc/pki/ca-trust/source/anchors/ && sudo update-ca-trust` |
| macOS | `sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain allm-ca.crt` |

I programmi in Python e Node.js hanno un proprio elenco di certificati: per un programma
Python `SSL_CERT_FILE=/percorso/allm-ca.pem` (per OpenSSL *sostituisce* i certificati del
sistema), per Node e Bun `NODE_EXTRA_CA_CERTS=/percorso/allm-ca.pem`.

## Modelli e API da terminale

Esempi per un all.llm senza account; con gli account si usa `https://` e si aggiunge
`-H "Authorization: Bearer allm-…"` (una chiave di un amministratore per scaricare ed
eliminare modelli).

```sh
# da Hugging Face (con verifica SHA-256), dal registro Ollama, o un file locale
curl -X POST -d '{"fonte":"hf","repo":"Qwen/Qwen3-0.6B-GGUF","file":"Qwen3-0.6B-Q8_0.gguf"}' http://<indirizzo>/api/scarica
curl -X POST -d '{"fonte":"ollama","modello":"qwen3","tag":"0.6b"}' http://<indirizzo>/api/scarica
tools/modello-remoto.sh http://<indirizzo> build/modelli/Qwen3-0.6B-Q8_0.gguf
# caricamento con il contesto più grande che entra (0) e senza il modulo visivo
curl -X POST -d '{"file":"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf","contesto":0,"immagini":false}' http://<indirizzo>/api/carica
# solo sulla CPU, anche se c'è una GPU (per i confronti)
curl -X POST -d '{"file":"Qwen3-8B-Q4_K_M.gguf","gpu":false}' http://<indirizzo>/api/carica
curl http://<indirizzo>/v1/chat/completions -d '{"messages":[{"role":"user","content":"Ciao!"}]}'
curl http://<indirizzo>:11434/api/chat -d '{"model":"Qwen3-0.6B-Q8_0","messages":[{"role":"user","content":"Ciao!"}]}'
```

La prova della RAM (per esempio dopo aver attivato XMP nel BIOS) scrive e rilegge schemi su
tutta la memoria libera con tutte le CPU, mentre la rete resta servita:

```sh
curl -X POST -d '{"secondi":900,"tutta":true}' http://<indirizzo>/api/prova/memoria
curl http://<indirizzo>/api/prova/memoria
```

## Installazione sull'SSD e aggiornamenti dalla rete

Un PC dedicato può tenere all.llm sul disco interno:

```sh
make usb-installa DEV=/dev/sdX     # chiavetta di installazione (la prima volta crea la chiave degli aggiornamenti)
# avvio del PC dalla chiavetta: all.llm elenca i dischi e chiede conferma (tasto S)
make prova-ssd HOST=<indirizzo>    # kernel nuovo, avviato una volta: se si blocca torna quello buono
make aggiorna-ssd HOST=<indirizzo> # kernel nuovo come definitivo
make aggiorna-base HOST=<indirizzo> # lo stesso kernel anche come kernel di base nella partizione EFI
```

Sul disco: una partizione EFI con il kernel di base, una partizione «all.llm sistema» con due
posti per il kernel e i firmware delle GPU, una partizione «all.llm dati» con l'archivio dei
modelli. Gli aggiornamenti sono firmati (HMAC-SHA256 con una chiave creata sul PC di sviluppo
e scritta sulla chiavetta di installazione); all.llm li scrive con il proprio driver NVMe e li
verifica prima di riavviarsi. Un kernel di prova che si blocca viene sostituito da quello
definitivo al riavvio successivo. Anche il kernel di base (`\EFI\BOOT\BOOTX64.EFI`, quello
che avvia il firmware) si sostituisce dalla rete: il file nuovo si scrive prima in cluster
liberi e si scambia con una sola scrittura della voce della cartella, così se la corrente manca
resta quello vecchio o quello nuovo. I firmware NVIDIA e AMD si inviano una volta dalla rete e
restano sull'SSD: poi la GPU è pronta da sola a ogni avvio (circa 1 secondo per una RTX 4090).

### Secure Boot

all.llm può partire con Secure Boot acceso, firmato con una chiave propria (senza firme di
Microsoft): `make usb-installa` la crea in `~/.config/all.llm/avvio/` (mai su GitHub) e da lì
in poi `make` firma `build/allm.efi` con `sbsign` (`sudo apt install sbsigntool`). La
chiavetta contiene il certificato come `allm/allm-avvio.cer`.

1. Installare o aggiornare con kernel firmati: `make aggiorna-ssd HOST=<indirizzo>` e poi
   `make aggiorna-base HOST=<indirizzo>`; `GET /api/sistema` deve dire `"pronti":true` sotto
   `firme`.
2. Nel firmware, aggiungere `allm-avvio.cer` alle firme autorizzate (`db`) tenendo le chiavi
   di Microsoft (sulle schede ASUS: Boot → Secure Boot → Key Management → Authorized
   Signatures → Append, da una chiavetta FAT32, lasciando «Secure Boot Mode» su Custom:
   Standard rimette le chiavi di fabbrica e toglie il certificato). Windows continua ad
   avviarsi come prima. Con BitLocker attivo, Windows chiede una volta la chiave di
   ripristino, perché cambiano le misure di Secure Boot.
3. Avviare ancora all.llm con Secure Boot spento: `GET /api/sistema` deve dire
   `"nella_db":true` (il registro di avvio elenca i certificati della `db`).
4. Accendere Secure Boot. Il registro di avvio e la pagina web mostrano «Secure Boot attivo».

Con Secure Boot attivo all.llm accetta gli aggiornamenti solo se firmati con lo stesso
certificato del kernel di base in uso, così non scrive mai un kernel che il firmware
rifiuterebbe.

## Compilare e provare

Servono Linux, `rustup`, `qemu-system-x86`, `ovmf`, `mtools`, `gdisk`, `socat` e `netpbm`
(Ubuntu: `sudo apt install qemu-system-x86 ovmf mtools gdisk socat netpbm`). La versione
nightly di Rust fissata si installa da sola da `rust-toolchain.toml`.

```sh
make            # compila build/allm.efi
make image      # immagine del disco avviabile build/allm.img
make run        # avvia in QEMU con una finestra
make test       # prova automatica in QEMU: avvio, rete, API, HTTPS, account, eccezioni, riavvio, spegnimento
make test-llm   # prove del motore di inferenza su Linux
make test-ssd   # QEMU: installazione sull'SSD, aggiornamenti firmati, archivio dei modelli, Secure Boot, VT-d
make test-cluster  # macchine QEMU: abbinamento, smistamento delle richieste, ripiego, rimozione,
                   # un modello diviso fra due e tre macchine (anche in più file: tools/gguf-dividi.py)
```

I programmi per la GPU (`kernel/src/gpu/`) sono già compilati nel repository. Per
rigenerarli servono LLVM 20 (`llvm-mc`, `clang`) per AMD (`tools/gpu-programmi.sh`) e una
build di Mesa con NAK per NVIDIA (`tools/gpu-programmi-nvidia.sh`, vedi
`tools/nak-compila.sh`).

Il motore della CPU si prova anche su Linux, senza avviare nulla:

```sh
cd llm && cargo run --release --features std --bin allm-cli -- modello.gguf "Ciao!"
```

## Provarlo su un PC vero

```sh
make usb DEV=/dev/sdX    # cancella la chiavetta e ci scrive all.llm
```

Poi si avvia il PC dalla chiavetta in modalità UEFI con Secure Boot disattivato (o attivo con
il proprio certificato, vedi sotto). all.llm non
tocca i dischi interni a meno che non gli si chieda di installarsi. Dettagli, prove a
distanza via SSH e preparazione delle GPU in
[docs/HARDWARE-TESTING.it.md](docs/HARDWARE-TESTING.it.md).

![all.llm che si avvia in QEMU](docs/img/fase0-qemu.png)

## Limiti

- Secure Boot funziona solo con una chiave propria aggiunta alla lista `db` del firmware (vedi
  «Secure Boot» qui sotto); altrimenti va disattivato.
- Tutto gira in ring 0: un errore in un driver può corrompere la memoria. L'IOMMU tiene codice
  del kernel e tabelle delle pagine fuori dalla portata dei dispositivi, non il resto della
  memoria. all.llm va esposto solo su una rete di cui ci si fida.
- L'hardware supportato è solo quello elencato sopra; le altre schede di rete (per esempio
  Intel I210/I211 o Realtek RTL8111) sono riconosciute ma non hanno ancora un driver. Niente
  Wi-Fi.
- Solo le architetture di modello elencate sopra, solo file GGUF.
- Niente tastiera dopo l'avvio: la configurazione passa dall'interfaccia web e dalle API.
- I messaggi e il registro dell'avvio sono in italiano, come alcuni rari messaggi del server
  (passi diagnostici, alcuni dettagli degli errori) anche nella pagina in inglese. I messaggi
  d'errore delle API per i client esterni (formati OpenAI e Ollama) sono in italiano.

## Struttura

| Percorso | Contenuto |
|---|---|
| `kernel/` | il sistema (Rust `no_std`, target UEFI personalizzato con la virgola mobile hardware) |
| `kernel/src/efi.rs`, `arch/`, `acpi.rs`, `pci.rs`, `paging.rs`, `mem.rs` | avvio, CPU, interrupt, memoria |
| `kernel/src/drivers/` | seriale, framebuffer, rete (RTL8125, I225/I226, e1000/e1000e), NVMe |
| `kernel/src/disco.rs` | installazione sull'SSD, posti del kernel, aggiornamenti firmati, archivio dei modelli |
| `kernel/src/net/` | TCP/IP, DHCP, DNS, NTP, server e client HTTP/HTTPS, pagina web, catalogo |
| `kernel/src/accessi.rs` | account, sessioni, chiavi API, richieste firmate |
| `kernel/src/ai*.rs` | inferenza nel kernel: API, chat, riuso della cache, immagini, Qwen4 |
| `kernel/src/nvidia*.rs`, `gpu/nvidia/` | driver NVIDIA e inferenza, programmi GLSL |
| `kernel/src/amdgpu*.rs`, `atom.rs`, `gpu/` | driver AMD, interprete ATOM e inferenza, programmi OpenCL |
| `kernel/src/app.rs` | app scritte dall'AI |
| `kernel/src/iommu/` | IOMMU: AMD-Vi (IVRS, tabella dei dispositivi, buffer dei comandi), Intel VT-d (DMAR, root e context table), tabelle delle pagine comuni, registro degli eventi e prova |
| `kernel/src/programmi.rs`, `llm/src/wat.rs`, `llm/src/programma.rs` | programmi che girano nel sistema: archivio e pianificazione, assemblatore WAT, esecuzione WebAssembly |
| `llm/` | motore di inferenza (GGUF, tokenizer, quantizzazioni, modelli, immagini), provabile su Linux |
| `tools/` | immagini del disco, prove in QEMU, chiavette, prove a distanza, aggiornamenti, GPU |
| `docs/` | [architettura](docs/ARCHITECTURE.it.md), [prove su hardware](docs/HARDWARE-TESTING.it.md), [roadmap](docs/ROADMAP.it.md) |

I commenti nel codice sorgente sono in italiano.

## Licenza

all.llm è distribuito con doppia licenza, a scelta: [MIT](LICENSE-MIT) o
[Apache License 2.0](LICENSE-APACHE).

Componenti di terzi:

- [Terminus Font](https://terminus-font.sourceforge.net/), incorporato per la console (SIL
  Open Font License 1.1, `kernel/assets/fonts/LICENSE-Terminus-OFL.txt`);
- crate Rust: rustls (Apache-2.0/MIT/ISC), RustCrypto tramite `rustls-rustcrypto`, `p256` ed
  `ed25519-dalek` (Apache-2.0/MIT e BSD-3-Clause), smoltcp (0BSD), spin (MIT),
  wasmi (Apache-2.0/MIT), linked_list_allocator (Apache-2.0/MIT), getrandom (Apache-2.0/MIT), webpki-roots con i
  certificati radice di Mozilla (CDLA-Permissive-2.0);
- gli indirizzi dei registri e le strutture dei dati vengono dai driver liberi di Linux amdgpu
  e nouveau e dai moduli del kernel aperti di NVIDIA (MIT);
- i programmi per la GPU si compilano con LLVM (Apache-2.0 con eccezione LLVM) e NAK di Mesa
  (MIT), usati solo come strumenti; la firma per Secure Boot usa sbsigntool (GPL-3.0) e le
  prove virt-firmware (GPL-2.0), anch'essi solo come strumenti.

I firmware NVIDIA e AMD **non** fanno parte del repository: all.llm li carica durante
l'esecuzione dai file del pacchetto linux-firmware, inviati dalla rete o copiati sul disco di
avvio.
