# Roadmap

[English](ROADMAP.md) · **Italiano**

Il progetto procede a fasi. Ogni fase termina con qualcosa che si può provare, prima in QEMU
(in automatico, anche nella CI) e poi su hardware reale. L'ordine segue la scelta fatta
all'inizio: prima un sistema completo sulla CPU con rete e interfaccia web, poi le GPU.

Legenda: ✅ fatto · 🔨 in corso · ⏳ da fare

## Fase 0 — Avvio e rilevamento hardware ✅

- ✅ Applicazione UEFI in Rust `no_std` con la virgola mobile hardware (target personalizzato).
- ✅ Console grafica (GOP, font Terminus, barra di stato) e console seriale; registro
  dell'avvio salvato sul disco di avvio e leggibile dalla rete (`/api/registro`).
- ✅ Riconoscimento della CPU (CPUID, SSE/AVX/AVX-512, TSC), mappa della memoria UEFI, ACPI
  (MADT, MCFG, FADT, DMAR), enumerazione PCI Express con GPU NVIDIA/AMD, schede di rete, NVMe
  e USB.
- ✅ `ExitBootServices` con GDT/TSS/IDT proprie e gestione delle eccezioni; riavvio con ACPI,
  0xCF9, 8042 o triple fault (mai il servizio UEFI dopo l'uscita dal firmware).
- ✅ Prova automatica in QEMU e CI su GitHub; modalità prova con ritorno automatico; prova a
  distanza via SSH su un PC con Linux, senza chiavetta.
- ✅ Hardware reale: portatile HP OMEN MAX 16 (Core Ultra 9 275HX, firmware INSYDE), schede
  madri MSI Z97 e ASUS Maximus XI Hero (firmware AMI).

## Fase 1 — Fondamenta del kernel ✅

- ✅ Tabelle delle pagine proprie (pagine da 1 GiB/2 MiB, framebuffer write-combining, MMIO
  non in cache) e allocatore di pagine fisiche per grandi blocchi contigui; heap del kernel
  con liste libere per classe di dimensione.
- ✅ Avvio di tutti i core (INIT-SIPI-SIPI, xAPIC/x2APIC), lavoro in parallelo con attese
  MWAIT a basso consumo, riconoscimento dei core P/E, prestazioni massime chieste su ogni
  core (HWP/EPP, stati P). Portatile: 24/24 CPU, 660 GFLOPS, 80,5 GB/s di banda di memoria.
- ✅ Console di rete (UDP) e registro completo dell'avvio in rete.
- ✅ Spegnimento ACPI (S5) e riavvio dalla pagina web.
- ✅ Server HTTPS (TLS 1.2/1.3 con rustls) con un'autorità di certificazione propria (ECDSA
  P-256, salvata sull'SSD) e certificato del server rifatto a ogni avvio.
- ✅ Accesso sicuro: amministratore e utenti (PBKDF2-HMAC-SHA256), primo amministratore creato
  con un codice mostrato solo sullo schermo locale, sessioni, chiavi API per utente, chiavi
  dei client Ollama (firme ed25519), permessi utente/amministratore.
- ✅ Prova della RAM su tutta la memoria libera con tutte le CPU, con la rete sempre servita.
- ⏳ I/O con gli interrupt (oggi i driver interrogano), tastiera e shell locale.
- ✅ Protezione del DMA dei dispositivi con l'IOMMU, AMD-Vi e Intel VT-d: dispositivi senza
  driver bloccati, codice del kernel in sola lettura e tabelle delle pagine irraggiungibili per
  gli altri, registro degli eventi, prova automatica.

## Fase 2 — Inferenza sulla CPU ✅

- ✅ Lettura dei file GGUF (anche divisi in più file e con tensori lasciati sul disco),
  tokenizer BPE a livello di byte identico a quello di llama.cpp per Qwen, Llama 3, Qwen4 e
  Muse-Glimmer.
- ✅ Formati: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q4_0/Q4_1/Q5_0/Q5_1, F16,
  BF16, F32 con attivazioni Q8_K/Q8_0 come llama.cpp, prodotti AVX2 su tutti i core.
- ✅ Architetture: Llama 3.x, Qwen2/Qwen2.5 (con i bias di Q/K/V), Qwen3, Qwen4-35B-A3B
  (iper-connessioni a quattro flussi, Gated DeltaNet, attenzione sparsa con indicizzatore,
  MoE con 256 esperti, embedding a n-grammi per strato letti dall'SSD), Muse-Glimmer 1.5
  (finestra scorrevole, gate dell'attenzione, softcap dei logit).
- ✅ Immagini: decodificatori PNG e JPEG scritti da zero (pixel identici a PIL), codificatori
  visivi di Qwen4 e Muse-Glimmer dai loro file mmproj.
- ✅ Chiamate agli strumenti e ragionamento nel formato di conversazione di ogni modello
  (Hermes, XML di Qwen4, destinatari di Muse-Glimmer, Llama 3.1).
- ✅ Correttezza confrontata con llama.cpp (stessi token, stesso testo greedy, perplessità
  entro lo 0,5 %).
- ✅ Domanda a blocchi sulla CPU con prodotti AVX-512 VNNI (Ryzen 9 7950X3D, Qwen3-8B: da 8,6
  a 97 token/s su 632 token), anche per gli strati della CPU dei modelli divisi con la GPU
  (qwen3:32b con 24 strati sulla CPU: da 5,1 a 57 token/s).
- ⏳ AVX-VNNI (Intel senza AVX-512), domanda a blocchi di Qwen4 sulla CPU.
- ⏳ Altre architetture (Gemma, Mistral, Phi) e tokenizer SentencePiece.

## Fase 3 — Rete e interfaccia web ✅

- ✅ Driver per Realtek RTL8125/8126/8127 e Intel e1000/e1000e; TCP/IP (smoltcp), DHCP, DNS,
  NTP; finestra di ricezione dimensionata sull'anello della scheda (portatile: 102 MB/s da
  Hugging Face, 266 MB/s nella rete locale).
- ✅ API compatibile OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) e Ollama
  (porta 11434), a flusso e no, con strumenti, immagini, ragionamento e token usati; provate
  con OpenCode, Codex CLI, Aider e il client ollama.
- ✅ Interfaccia web: chat, catalogo dei modelli, download, caricamento dei modelli, stato del
  sistema e delle GPU, account, app; manuale per configurare gli altri computer
  (`/manuale`).
- ✅ Cache KV riusata fra le richieste (anche quando gli agenti riscrivono i turni precedenti
  o fanno domande di passaggio) e più conversazioni insieme, con quelle ferme nella RAM di
  sistema; la conversazione lunga si salva anche sull'SSD e si rilegge dopo un riavvio.
- ✅ Nome `allm.local` (mDNS), con `allm-xxxx.local` per un secondo all.llm nella stessa rete.
- ✅ Intel I225/I226 (2,5 GbE, alla velocità della linea nella rete locale); il traffico passa
  dalla prima scheda collegata, le altre restano accese per le prove (`/api/rete`).
- ⏳ Altri driver di rete (Intel I210/I211, Realtek r8169, virtio-net).
- ✅ Interfaccia web e manuale in inglese e in italiano (scelta nella pagina o lingua del
  browser; i testi prodotti dal kernel hanno la variante inglese nei campi "_en").

## Fase 4 — Archivio dei modelli e download ✅

- ✅ Client HTTPS con verifica dei certificati (radici di Mozilla), redirect e codifica
  chunked; download da Hugging Face, dal registro Ollama o da un indirizzo qualsiasi,
  verificati con SHA-256 durante lo scaricamento.
- ✅ Catalogo con la verifica di compatibilità per questa macchina (architettura, formato,
  memoria e VRAM libere) e la velocità stimata.
- ✅ Archivio dei modelli nella partizione dati dell'SSD (due copie della tabella, file
  registrati solo quando completi e verificati); modelli divisi in più file; l'ultimo
  modello caricato si ricarica da solo all'avvio.
- ✅ Installazione sull'SSD con due posti per il kernel, aggiornamenti firmati dalla rete e
  ritorno automatico al kernel buono.
- ✅ Ripresa dei download interrotti (dopo un guasto della rete e dopo un riavvio).
- ⏳ Chiavette USB dopo l'avvio.

## Fase 5 — GPU NVIDIA ✅

- ✅ Avvio di GSP-RM senza il driver NVIDIA: tramite l'FSP sulle Blackwell (RTX 50) e tramite
  FWSEC e il booter sulle Ada (RTX 40), con il sequencer della GSP, le code degli RPC e gli
  RPC grandi.
- ✅ Allocatore della VRAM, tabelle delle pagine (MMU v2 e v3), invalidazione del TLB, canali
  di calcolo e di copia (45 GB/s dalla RAM alla VRAM), limite di potenza (Dynamic Boost sui
  portatili) e sensori.
- ✅ Motore di inferenza con programmi GLSL compilati da NAK di Mesa: tutti i formati, cache
  KV a 8 bit, anelli per gli strati a finestra, contesti fino a 1 048 576 token, modelli
  divisi fra GPU e CPU.
- ✅ Domanda a blocchi con le unità tensoriali (matrici cooperative int8 e f16, attenzione in
  stile FlashAttention-2): Muse-Glimmer 907 token/s, Qwen3-8B 993 token/s.
- ✅ Motore di Qwen4-35B-A3B: una lista di lanci per token, domanda a blocchi di 128 token,
  esperti raggruppati in modo che ognuno si legga una volta per blocco: 1899 token/s su
  13 000 token di testo vario, 110 token/s in generazione.
- ✅ Codificatori visivi sulla GPU (Qwen4: 300 token d'immagine in 137 ms).
- ✅ Riavvio di GSP-RM senza riavviare il PC sulle Ada (1,5 s); firmware sull'SSD, così la GPU
  è pronta da sola all'avvio.
- ✅ Più schede NVIDIA nello stesso PC: il driver usa la prima supportata, le più vecchie sono
  solo elencate.
- ⏳ Prove su Turing e Ampere; riavvio della GSP sulle Blackwell; F16 con le unità
  tensoriali; più GPU NVIDIA che lavorano insieme.

## Fase 6 — GPU AMD ✅ (Polaris)

- ✅ Driver per Polaris (RX 470/480/570/580) costruito a tappe come amdgpu di Linux: firmware
  dello SMC, firmware dei motori tramite lo SMC, coda di calcolo, interprete ATOM per le
  tabelle del VBIOS, clock al livello massimo, ventola con protezione termica, avvio a
  freddo di una seconda scheda non inizializzata dal firmware.
- ✅ Motore di inferenza con programmi OpenCL C compilati da LLVM: Q4_K, Q6_K, Q8_0, F16,
  modelli divisi fra GPU e CPU, più schede insieme. RX 580: Qwen3-8B a 28,5 token/s.
- ✅ Domanda a blocchi di 32 token (pesi letti una volta per blocco, attenzione per testa KV,
  cache KV per testa): Qwen3-8B su due RX 580 177 token/s su 512 token invece di 27.
- ✅ Attenzione della generazione per testa KV e righe dei pesi allungate: Qwen3-8B 13,7
  token/s a 38 758 token di profondità (prima 4,7).
- ✅ Modelli divisi con la CPU: CPU e GPU lavorano su blocchi diversi della domanda nello
  stesso momento (qwen3:32b su due RX 580, 1913 token in 104 s invece di 120).
- ✅ Nei modelli divisi con la CPU ogni scheda AMD lavora mentre la CPU calcola il blocco dopo
  (la CPU avvia ogni scheda appena la precedente ha finito): qwen3:32b su due RX 580, 1913
  token in 85 s.
- ⏳ Generazioni AMD più recenti (Vega, RDNA), meno barriere e prodotti fusi, gestione
  dell'energia dinamica con lo SMC.

## Fase 7 — Più GPU 🔨

- ✅ Modello diviso per strati fra più schede AMD e fra schede AMD, una scheda NVIDIA e la CPU
  (prova con la RTX 4090 limitata a 40 strati di qwen3:32b: 9,1 token/s con una RX 580 che
  prende 22 strati, 2,1 con la sola CPU al suo posto).
- ⏳ Più GPU NVIDIA insieme; parallelismo tensoriale con trasferimenti PCIe peer-to-peer.
- ✅ Cluster di PC, primo passo: abbinamento con un codice e il controllo dell'impronta, e
  smistamento delle richieste dei modelli al PC che ha il modello, da qualsiasi PC del cluster.
- ✅ Un modello diviso per strati fra più PC del cluster (stato residuo attraverso la rete):
  confini secondo le GPU di ogni PC (prima le NVIDIA, poi le AMD, il resto alla CPU del primo
  PC), ogni PC legge dal suo SSD solo i suoi strati, AMD e NVIDIA insieme nello stesso PC.
  Anche i modelli divisi in più file (come Hugging Face tiene quelli oltre 50 GB). Llama 3.3
  70B su tre PC (RTX 4090, RX 580, RTX 5080 del portatile): 8,6 token/s.
- ⏳ Una connessione fissa fra i PC (oggi circa 15 ms per passaggio per una connessione HTTPS
  nuova), le parti degli altri PC caricate in parallelo, anche il primo PC che legge solo i
  suoi strati (oggi gli serve la RAM per tutto il file), e Qwen4. AMD e NVIDIA nello stesso PC non sono
  ancora provate sull'hardware (nessun PC di prova le ha insieme adesso).

## Fase 8 — App scritte dall'AI ✅

- ✅ Un'app è una pagina HTML (con CSS e JavaScript) scritta dal modello caricato a partire da
  una descrizione e modificata chiedendolo al modello (con l'annullamento). Tutte le app
  stanno in un file dell'archivio sull'SSD.
- ✅ Isolamento con il browser: iframe con `sandbox` senza `allow-same-origin` e una regola
  CSP senza accesso alla rete; l'app parla con la pagina solo con `postMessage`
  (`allm.chat`, `allm.storage`, `allm.info`).
- ✅ Le app si possono creare anche dagli agenti (`POST /api/app`).
- ✅ Programmi che girano nel sistema senza il browser: il modello li scrive in WebAssembly in
  formato testo da una descrizione (l'errore dell'assemblatore gli torna indietro, fino a tre
  tentativi), all.llm li traduce (`llm/src/wat.rs`) e li esegue con wasmi, a richiesta, ogni
  N minuti o ogni giorno a un'ora; vedono solo `allm.chat`, i propri dati, l'ora, un registro
  e un risultato. Si possono caricare programmi scritti altrove (`POST /api/programmi/codice`).

## Trasversali

- ✅ IOMMU (AMD-Vi e Intel VT-d), avvio firmato (Secure Boot con una chiave propria), rinnovo
  automatico del certificato del server.
- ⏳ Port su ARM64 (UEFI aarch64).
- ⏳ Prove su altro hardware (PC fisso con Ryzen 9 5950X, altre GPU e schede di rete).
