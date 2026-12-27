# Roadmap

Il progetto procede a fasi. Ogni fase termina con qualcosa che si può provare,
prima in QEMU (in automatico, anche nella CI) e poi su hardware reale.
L'ordine segue la scelta fatta all'inizio: prima un sistema completo su CPU,
con rete e interfaccia web, poi le GPU.

Legenda: ✅ fatto · 🔨 in corso · ⏳ da fare

## Fase 0 — Avvio e rilevamento hardware ✅

- ✅ Applicazione UEFI in Rust `no_std` con FPU hardware (target personalizzato).
- ✅ Console grafica (GOP) + seriale, registro di avvio salvato su file.
- ✅ CPU: CPUID, attivazione SSE/AVX/AVX-512, misura del TSC.
- ✅ Memoria: mappa UEFI, heap del kernel.
- ✅ ACPI: MADT (CPU, IOAPIC), MCFG (PCIe), FADT.
- ✅ PCI Express: enumerazione, riconoscimento GPU NVIDIA/AMD, rete, NVMe, USB.
- ✅ Prova di calcolo SIMD con verifica del risultato.
- ✅ ExitBootServices, GDT/TSS/IDT proprie, gestione delle eccezioni.
- ✅ Prova automatica in QEMU + CI su GitHub (avvio, eccezioni, riavvio).
- ✅ Riavvio (UEFI, ACPI, 0xCF9, 8042) e modalità prova con ritorno automatico.
- ✅ Prova a distanza via SSH su un PC con Linux, senza chiavetta.
- ✅ Verifica su hardware reale: portatile HP OMEN MAX 16 (Core Ultra 9 275HX,
  firmware INSYDE), prova a distanza riuscita il 12/12/2026
  ([registro](hardware/hp-omen-max-16-fase0.txt)).
- ⏳ Verifica sul PC fisso (Ryzen 9 5950X, firmware AMI) e sul secondo PC.

## Fase 1 — Fondamenta del kernel ⏳

- ✅ Console di rete: driver Realtek RTL8125 (provato sul portatile, 2,5 Gbit/s)
  e Intel e1000/e1000e (QEMU), solo trasmissione; il registro completo arriva
  in UDP al PC di sviluppo (`tools/console-rete.py`), anche dopo l'uscita dal
  firmware ([esempio](hardware/hp-omen-max-16-console-rete.txt)).
- ✅ IOMMU Intel VT-d: stato letto dalla tabella DMAR. Il firmware HP la tiene
  attiva fino a ExitBootServices: la console di rete parte dopo.
- ✅ Tabelle delle pagine proprie: memoria in pagine da 1 GiB/2 MiB,
  framebuffer write-combining, MMIO non in cache (portatile: 4 TiB mappati).
- ✅ Allocatore di pagine fisiche per grandi blocchi (portatile: 62 GiB liberi,
  blocco contiguo da 60 GiB); le allocazioni grandi del kernel lo usano.
- ✅ Multiprocessore: avvio di tutti i core (INIT-SIPI-SIPI, xAPIC/x2APIC),
  GDT/TSS e pila per core, lavoro in parallelo con attesa MWAIT a basso
  consumo, riconoscimento dei core P/E. Sul portatile: 24/24 CPU,
  660 GFLOPS in parallelo, 80,5 GB/s di banda di memoria.
- Interrupt: APIC locale e IOAPIC/MSI, timer.
- Tastiera: PS/2 e USB (driver xHCI + HID), shell locale minima.
- File di configurazione `\allm\config.toml` sulla chiavetta.
- Lettura dei file del modello dalla chiavetta/ESP prima di lasciare il firmware.
- ✅ Spegnimento ACPI (S5: registri PM1 della FADT, SLP_TYP da `_S5_` del DSDT)
  dal pulsante della pagina web (`POST /api/spegni`), provato in `make test`;
  riavvio via ACPI, 0xCF9, 8042.
- ✅ HTTPS (TLS 1.2/1.3 con rustls senza buffer, lato server): autorità di certificazione
  di all.llm (ECDSA P-256, salvata sull'SSD) e certificato del server con l'IP rifatto a
  ogni avvio; porte 443 e 11434 (TLS riconosciuto dal primo byte). Verificato con curl,
  OpenSSL e Python in modalità rigorosa e con il client ollama (vecchio PC: 4 ms di handshake).
- ✅ Accesso sicuro: account (amministratore e utenti, PBKDF2-HMAC-SHA256), primo
  amministratore con un codice mostrato solo sullo schermo del PC, sessioni della pagina,
  chiavi API per utente, chiavi Ollama (firma ed25519 del client ollama con
  `OLLAMA_AUTH=1`), porta 80 che rimanda all'HTTPS, permessi utente/amministratore;
  chiave degli strumenti firmata con la chiave degli aggiornamenti. Provato in `make test`
  (anche le firme ed25519) e con il vero client ollama.
- ✅ GPU NVIDIA Ada riavviata senza riavviare il PC: GSP-RM scaricato in modo ordinato come
  il driver NVIDIA prima di un reset (UNLOADING_GUEST_DRIVER con FAST_UNLOAD, GSP ferma,
  FWSEC-SB, booter_unload che spegne WPR2), poi di nuovo FWSEC-FRTS, booter_load, GSP-RM,
  canale di calcolo. Passo `riavvia-gsp` (1,5 s, il modello si ricarica da solo) e
  all'avvio, se GSP-RM non parte, nuovo tentativo prima del riavvio del PC (2,4 s invece di
  ~30). Il reset del bus (SBR) provato il 25/12 non bastava.
- ✅ Qwen4 più veloce nelle domande (blocchi di 64 token): DeltaNet di tutto il blocco in
  un lancio (`gdn_step_b`, stato 128 × 128 della testa nei registri, letto e scritto una
  volta), prodotti Q8_0 densi e proiezioni giù della lettura HC con le unità tensoriali
  (pesi letti una volta per 32 token), righe della tabella a n-grammi di tutto il blocco
  in una lettura dall'SSD, CPU che prepara il blocco successivo mentre la GPU calcola.
  RTX 4090: 512 token 1122 token/s (prima 386), ago nel pagliaio a 2844, 11 984 e
  39 340 token (12 000 token in 13 s). Nei prodotti tensoriali l'ultimo
  gruppo somma i pezzi delle colonne con le letture in parallelo (prima una dopo
  l'altra: ~8 · pezzi latenze della L2), stessi risultati al bit; codice dei programmi
  letto in anticipo all'avvio dei lanci (campi PROGRAM_PREFETCH del QMD). Resta il MoE
  (47 % del blocco): ogni token legge i suoi 8 esperti; raggrupparli per esperto
  dimezzerebbe la lettura.
- ✅ MoE di Qwen4 raggruppato per esperto nella domanda a blocchi, ora da 128 token: scelta
  degli esperti di tutti i token in un lancio, token raggruppati per esperto
  (`moe_group_b`), gate/up e down di ogni esperto usato letti una volta per blocco, con i
  pesi di 4 righe per warp nei registri e x dei suoi token nella memoria condivisa
  (`moe_sel_b_q4k`, `moe_down_b_q4k`; programmi generici per Q2_K, Q3_K, IQ4_XS, Q5_K);
  esperto condiviso con un prodotto tensoriale di tutti i token (prima ogni warp
  ricalcolava silu · u). Il MoE scende dal 47 % al 20 % del blocco. RTX 4090 con un testo
  vario (sorgenti e documentazione): 556 token 1720 token/s (prima 1090), 13 000 token
  1500 (952), 50 000 token 1063 (761); domanda di 78 token in 0,07 s (0,10); ago nel
  pagliaio a 2844, 11 984 e 39 340 token (39 340 in 34 s, prima 49).
- ✅ Qwen4, il resto del blocco per tutti i token insieme: lettura HC (`hc_up_b`: righe di
  W_up nella memoria condivisa, a in Q8_0 come la CPU, un token per lane), DeltaNet in tre
  parti (`gdn_prep_b` conv e norme in parallelo, `gdn_scan_b` ricorrenza con 4 gruppi per
  testa senza barriere nel ciclo, `gdn_out_b` norma d'uscita già in Q8_K per il prodotto),
  preparazione QSA (`qsa_prep_b`, chiavi dell'indicizzatore per blocco da 4 celle,
  `qsa_tail_b` per la coda), metà dei prodotti tensoriali oltre l'ultimo token non
  inviate. Blocco da 128 token 59 → 41,5 ms di GPU; differenza dei logit con la CPU 2,95
  → 2,11. Testo vario: 556 token 1745 → 2315 token/s, 13 000 token 1496 → 1899, 50 000
  token 1064 → 1252; domanda di 78 token 0,07 → 0,05 s; ago a 39 340 token in 28 s.
- ✅ Domanda a blocchi con le unità tensoriali per tutti i formati tranne F16: due
  programmi generici (int8 16×16×32 per Q4_K, Q5_K, IQ4_XS, Q8_0; f16 16×16×16, esatto, per
  Q6_K, Q2_K, Q3_K), confrontati con la CPU nella prova `formati` (errore ~1e-7, anche
  con le colonne divise). Q2_K, Q3_K, IQ4_XS e Q5_K prima avevano solo la domanda un
  token alla volta: Qwen3-0.6B a 512 token 6700-7700 token/s invece di ~600.
- ✅ Domanda a blocchi con le unità tensoriali (matrici cooperative di Vulkan compilate da
  NAK: hmma/imma come le mma di NVIDIA). Attenzione `attn_tc_b` (FlashAttention-2: 16
  domande per warp, Q·Kᵀ e P·V in f16 con somme in f32, softmax nei registri) e prodotti
  `matmul_q4k_tc` (int8, le stesse somme intere di dp4a) / `matmul_q6k_tc` (f16, esatto per
  gruppi da 16), con le colonne divise fra più gruppi quando le righe sono poche (somma
  dei pezzi in ordine fisso). RTX 4090, Muse-Glimmer: 512 token 907 token/s (prima 430),
  122 206 token in 164 s (prima 385), 397 587 in 666 s (prima 1897); qwen3-32b 531 token/s
  (prima 322); portatile, Qwen3-8B: 993 token/s (prima 684).
- ✅ Riuso della cache KV con gli agenti (OpenCode): alla fine di ogni domanda gli anelli
  degli strati a finestra (Muse-Glimmer, 52 MB) si copiano nella RAM di sistema; se il
  client riscrive la risposta precedente si riparte da lì invece che da capo. Una domanda
  breve e diversa in mezzo (il titolo della sessione) salva prima le posizioni che
  sovrascrive e le rimette a posto dopo. Compito di OpenCode in quattro passi: dal
  secondo passo riusati 10 843 token su 10 976, 11 638 su 11 665 (prima: da capo a ogni
  passo).
- ✅ Contesti fino a un milione di posizioni con la domanda a blocchi: i risultati parziali
  dell'attenzione dei 32 token stanno in 256 posti per testa (il pezzo da 256 posizioni c
  nel posto c % 256; oltre 65 536 posizioni ogni gruppo unisce più pezzi con il softmax
  "online"). RTX 4090, Muse-Glimmer: 1 048 576 token senza modulo visivo (prima 893 184),
  817 408 con (prima 663 552); ago nel pagliaio trovato a 122 206 e 397 587 token; fino a
  65 536 posizioni risultati identici al bit a prima.
- ✅ Prova della RAM dalla rete (`POST /api/prova/memoria`): schemi pseudocasuali e
  di indirizzo su tutta la memoria libera con tutte le CPU, temperatura della CPU;
  vecchio PC (Z390, 48 GB a 3000 MT/s): 46,5 GiB provati.

## Fase 2 — Inferenza su CPU 🔨

Primo modello funzionante: **Qwen3-0.6B Q8_0 sul portatile, 75 token/s su
24 CPU**, testo identico a llama.cpp in 5 domande su 6 (libreria `llm/`).

- ✅ Lettura dei file GGUF; F32, F16, BF16, Q8_0 (prodotto Q8_0 x Q8_0 AVX2).
- ✅ Quantizzazioni K: Q4_K, Q5_K, Q6_K (file Q4_K_M, Q5_K_M, Q6_K), con
  attivazioni Q8_K come llama.cpp; perplessità entro lo 0,5% di llama.cpp
  (la stessa variazione che llama.cpp ha fra le sue opzioni di calcolo).
  Sul portatile: Qwen3-0.6B Q4_K_M 106,7 token/s; **Qwen3-8B Q4_K_M
  13,5 token/s** (80% del limite dato dalla banda di memoria).
- ✅ Tokenizer BPE a livello di byte (Qwen, Llama 3), identico a llama.cpp.
- ✅ Transformer Llama/Qwen3 con GQA, RoPE, cache KV f16, tutti i core.
- ✅ Campionamento greedy, temperatura, top-k, top-p.
- ⏳ Altre quantizzazioni (Q2_K, Q3_K, Q4_0, IQ*), altre architetture (MoE, Gemma).
- ⏳ Prompt elaborato a blocchi (oggi un token per volta), AVX-512/AVX-VNNI.

- Lettura dei file GGUF (metadati, tensori, quantizzazioni).
- Tokenizer BPE/SentencePiece dai metadati GGUF, template di chat.
- Architetture: Llama 3.x, Qwen 2.5/3, Mistral, Gemma; poi i modelli MoE.
- Quantizzazioni: F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K (poi IQ*).
- Kernel AVX2/AVX-512 multi-core, cache KV, campionamento (temperatura, top-k/p).
- Verifica di correttezza: confronto dei logit con llama.cpp sugli stessi pesi.

## Fase 3 — Rete e interfaccia web 🔨

- ✅ Ricezione nei driver RTL8125 ed e1000/e1000e, TCP/IP (smoltcp), DHCP.
- ✅ Server HTTP: pagina di stato, `/api/stato`, `/api/scarica`, `/api/carica`.
- ✅ API compatibile OpenAI: `/v1/models`, `/v1/chat/completions`, anche a
  flusso (SSE) token per token.
- ✅ API compatibile Ollama sulla porta 11434: `/api/tags`, `/api/chat`,
  `/api/generate` (NDJSON a flusso), `/api/version`, `/api/ps`, `/api/show`.
- ✅ Chat nella pagina web, con le risposte che compaiono man mano; CORS aperto.
- ✅ Il modello chiesto da un client viene caricato da solo, se già scaricato.
- ✅ Autenticazione, HTTPS per l'interfaccia (account, chiavi API, chiavi Ollama).
- ✅ Più conversazioni insieme (GPU NVIDIA, modello tutto sulla GPU): quando arriva una
  conversazione diversa, quella in cache si mette da parte nella RAM di sistema (strati
  senza anello fino alla sua lunghezza e anelli, con il copy engine) e torna nella cache
  quando il suo client riprende; fino a 16 GiB (e al massimo un terzo della RAM libera),
  le meno recenti lasciano il posto. Muse: 5572 token, 89 MiB in 6-7 ms; qwen3-32b: 6505
  token, 914 MiB in 72 ms; tre conversazioni alternate riprese con risposte identiche.
- ⏳ Nome `allm.local` (mDNS).

- Driver di rete: virtio-net, Intel e1000/e1000e, igb (I210/I211), igc
  (I225/I226), Realtek r8169/r8125.
- Stack TCP/IP (smoltcp), DHCP, nome `allm.local` (mDNS).
- Server HTTP con API compatibile **OpenAI** (`/v1/chat/completions`, streaming)
  e **Ollama** (`/api/chat`, `/api/generate`, `/api/tags`): funzionano Open WebUI,
  i plugin per editor e gli altri client esistenti.
- Interfaccia web integrata: chat + pannello di configurazione (modelli, GPU,
  rete, utenti) in un'unica pagina.
- Accesso protetto da token; TLS per l'interfaccia.

## Fase 4 — Archivio modelli e download 🔨

- ✅ Download HTTP dalla rete locale direttamente nella memoria per i modelli,
  con SHA-256 (portatile: 609 MiB in 2,4 s, 269 MB/s).

- ✅ Client HTTPS (TLS 1.2/1.3 con rustls e RustCrypto, certificati radice di
  Mozilla, numeri casuali da RDSEED/RDRAND, ora dal firmware), DNS, redirect,
  codifica chunked.
- ✅ Catalogo nella pagina web: ricerca su **Hugging Face** (repository GGUF con
  architettura, poi i file con quantizzazione, dimensione e SHA-256) e modelli
  del **registro Ollama** (manifest → blob GGUF, SHA-256 dal digest), più un
  indirizzo qualsiasi. Per ogni modello: compatibile o no, e perché (formato,
  architettura, memoria libera in un blocco unico), con la velocità stimata
  dalla banda della memoria. Portatile: 609 MiB da Hugging Face in 6,3 s
  (102 MB/s, SHA-256 verificato); dalla rete locale 266 MB/s.
- ✅ Caricamento ed eliminazione dei modelli dal browser.
- ✅ Ora dalla rete (NTP) dopo il DHCP: con l'orologio del firmware sbagliato
  (batteria della CMOS scarica) i certificati HTTPS risulterebbero non validi.
- ✅ Installazione sul disco interno dalla chiavetta (`make usb-installa`):
  partizioni EFI, «all.llm sistema» (posti A/B per il kernel) e «all.llm dati»;
  voce di avvio del firmware. Aggiornamenti dalla rete firmati (`make prova-ssd`,
  `make aggiorna-ssd`), scritti con un driver NVMe proprio; il kernel di prova si
  avvia una volta sola. Provato in QEMU (`make test-ssd`, anche nella CI) e sul
  vecchio PC di prova (i7-4790K, Samsung 980 PRO): installazione, avvio
  dall'SSD, aggiornamento di prova dalla rete. Registro dell'avvio via rete
  (`GET /api/registro`).
- Partizione dati per l'archivio dei modelli; driver USB mass storage.
- Ripresa dei download interrotti; modelli divisi in più file; certificati
  radice aggiornabili senza ricompilare.
- Altre architetture (Qwen3.5/3.8, Gemma 3, Phi, MoE) e tokenizer SentencePiece:
  oggi sono le famiglie più scaricate su Hugging Face.

## Fase 5 — GPU NVIDIA 🔨 (modelli funzionanti sulla RTX 5080)

Prima scheda: RTX 5080 Laptop (Blackwell GB203, 16 GB) del portatile di prova;
poi la RTX 2080 (Turing) del PC di sviluppo, Ampere e Ada.

- ✅ Esplorazione: identificazione (BOOT_0/BOOT_42), VRAM, collegamento PCIe,
  stato dell'FSP e del GSP, VBIOS (immagini e tabella BIT).
- ✅ Canale dei messaggi con l'FSP (EMEM, pacchetti MCTP/NVDM): l'FSP risponde.
- ✅ Firmware GSP 570.144 di linux-firmware (FMC, bootloader, GSP-RM) mandati in
  memoria dal PC di sviluppo (`tools/gpu-nvidia.sh`).
- ✅ Avvio di GSP-RM tramite l'FSP (messaggio COT): ELF in tabelle radix3,
  argomenti di LibOS, code dei messaggi, RPC iniziali; GSP-RM pronto (INIT_DONE)
  in circa 1 s (13/12/2026).
- ✅ RPC sincroni con GSP-RM: informazioni statiche (nome, VRAM e regioni,
  UUID), oggetti RM nostri (client, device, subdevice), controlli: versione del
  firmware, VBIOS, P-state, unità di calcolo (50 SM, 7680 core, 240 tensor
  core), L2 da 48 MiB (13/12/2026).
- ✅ Primo lavoro sulla GPU (13/12/2026): tabelle delle pagine MMU ver3 nostre
  (RAM di sistema o VRAM), spazio di indirizzamento esterno, instance block in
  VRAM, canale GPFIFO con copy engine asincrono (CE4; i GRCE da soli non
  funzionano), campanello, pushbuffer con semafori: copia di 64 KiB in 22 µs,
  dati identici.
- ✅ Canale di calcolo (13/12/2026): buffer di contesto di GR (dimensioni da
  GSP-RM, 115 MiB in VRAM) mappati come privilegiati e promossi a GSP-RM,
  canale sulla runlist di GR, oggetto BLACKWELL_COMPUTE_B sul sottocanale 1;
  il motore di calcolo esegue i comandi (semaforo dopo l'attesa di GR inattivo
  in 62 µs).
- ✅ Primo programma eseguito sulla GPU (13/12/2026): programma in GLSL
  compilato offline in SASS per SM 12.0 con NAK, il compilatore libero di Mesa
  (`tools/nak-compila.sh`, che usa una build di Mesa senza modificarla), QMD
  generato da NAK e completato da all.llm, lancio con SEND_PCAS: 4096 valori
  giusti su 4096 in 21 µs.
- ✅ Memoria della GPU (19/12/2026): allocatore della VRAM (15,6 GiB
  utilizzabili), tutta la VRAM mappata con pagine da 2 MiB, RAM di sistema
  mappata quando serve, invalidazione del TLB (4 µs; senza, la GPU continua a
  usare la vecchia traduzione), canale di calcolo sempre pronto con lavori in
  sequenza: programma con i risultati nella VRAM, 100 lanci in un solo lavoro
  in 77 µs, tutti i valori giusti.
- ✅ Copia veloce (19/12/2026): il copy engine della grafica (CE0, GRCE)
  lavora nello stesso canale del calcolo, sul sottocanale 4: 256 MiB dalla RAM
  di sistema alla VRAM in 6 ms (45 GB/s), ritorno a 36,5 GB/s, riempimento
  della VRAM a 90 GB/s, dati identici (la finestra PRAMIN fa ~5 MB/s).
- ✅ Primo programma di inferenza (19/12/2026): prodotto matrice-vettore con
  pesi Q8_0 (riordinati come per la GPU AMD) in GLSL compilato con NAK,
  uguale alla CPU (errore 2·10⁻⁶); barriera fra lanci dipendenti (senza, i
  lanci si sovrappongono e metà dei valori è sbagliata); 540 GB/s, quanto la
  sola lettura della VRAM con la GPU nello stato P4 (poi P0, vedi sotto).
- ✅ **Modelli sulla GPU NVIDIA (19/12/2026)**: `nvidia_llm.rs` con tutti i
  programmi del modello in GLSL (`gpu/nvidia/inferenza.comp`: RMSNorm, RoPE con
  la norma per testa, attenzione in due passi, SwiGLU, embedding e prodotti
  Q8_0/Q4_K/Q6_K/F16), pesi copiati nella VRAM dal copy engine, lista dei lanci
  di un token preparata una volta sola. Qwen3-0.6B Q8_0 a 83,5 token/s,
  **Qwen3-8B Q4_K_M a 44,7 token/s** (CPU 11,2), 6 GB nella VRAM in 0,8 s,
  stesse risposte della CPU; chat e API OpenAI/Ollama sulla GPU.
- ✅ Velocità (19/12/2026): profilo di un token con i timestamp della GPU
  (passo `modello-profilo`), attivazioni quantizzate in Q8_K e prodotti
  interi (dp4a) per i formati K come la CPU e llama.cpp, somma residua +
  RMSNorm + quantizzazione e SwiGLU + quantizzazione in un lancio, logit
  nella VRAM copiati in blocco dal copy engine, niente barriere fra lanci
  indipendenti: Qwen3-8B Q4_K_M da 44,7 a **72,9 token/s**, Qwen3-0.6B Q8_0
  da 83,5 a **205,6 token/s**, 32 token identici alla CPU. Ogni barriera
  costa ~7 µs qualunque sia il tipo (passo `barriere`).
- ✅ Modelli divisi fra GPU NVIDIA e CPU (19/12/2026): se il modello non entra
  nella VRAM la GPU prende gli ultimi strati e l'uscita, la CPU l'embedding e i
  primi strati (stessa scelta automatica della GPU AMD; passo `strati-N` per le
  prove). Qwen3-8B con 20 strati su 36 sulla GPU: 26,1 token/s (sola CPU 13,8),
  stesso testo della CPU. qwen3:14b (9,3 GB, con `attn_v` in F16) entra tutto
  nei 16 GB: **40,8 token/s** (CPU 5,5). qwen3:32b (20 GB) diviso in
  automatico, 46 strati su 64 sulla GPU (15,3 GB in 2 s): 6,8 token/s (sola
  CPU 2,5), stessa risposta della CPU.
- ✅ Altra velocità (19/12/2026): griglia dell'attenzione aggiornata a ogni
  token sulla posizione, attn_combine + quantizzazione in un lancio,
  RMSNorm su 16 gruppi con il residuo a turno fra due buffer, cicli
  srotolati: Qwen3-8B **80 token/s**, Qwen3-0.6B Q8_0 **241,6 token/s**. Il
  costo lato CPU di un token è ~85 µs; i prodotti grandi sono al limite della
  memoria nello stato attuale della GPU, che parte con frequenze basse e le
  alza sotto carico.
- ✅ **Stato P0 sulla GPU del portatile (19/12/2026)**: la GPU restava in P4
  (memoria a 9001 MHz, ~560 GB/s). Con nouveau e NVK (stesso firmware GSP)
  succede lo stesso, e anche con il driver NVIDIA se si ferma `nvidia-powerd`:
  è il demone del Dynamic Boost a sbloccare P0. Le sue chiamate al driver,
  registrate con `tools/rmtrace` (libreria LD_PRELOAD che scrive i controlli
  RM), mostrano un controllo PMGR non documentato (0x2080e634) con il limite
  di potenza: 80 W a riposo, 150 W sotto carico. all.llm lo manda a 150 W
  all'apertura del canale: P0, memoria a 14001 MHz, prodotti a 797 GB/s.
  Qwen3-8B Q4_K_M da 80 a **103 token/s**, qwen3:14b da 40,8 a **56,5**,
  Qwen3-0.6B Q8_0 da 241,6 a **304,6**, stesse risposte della CPU. Strumenti: passo `pstato` (banda dopo ogni
  tentativo), `tools/vk-banda` (stessa misura con Vulkan sotto Linux, per il
  confronto fra driver), `tools/acpi-tabelle.sh` (tabelle ACPI da `GET /api/acpi`).
- ✅ Energia della GPU NVIDIA (19/12/2026): sensori come il Kernel RM, con
  una pagina della RAM di sistema che GSP-RM aggiorna da sola ogni 500 ms
  (consumo, temperatura, stato P, frequenze, utilizzo, limite applicato:
  riga `energia` in `GET /api/nvidia`). Limite di potenza variabile come
  `nvidia-powerd`: 80 W a riposo (17 W di consumo, P4), 150 W dal primo
  lavoro (P0 in ~50 ms), di nuovo 80 W dopo 10 s senza lavori (a riposo con
  150 W si consumano 25 W). Qwen3-8B resta a 103 token/s. Il passo `potenza`
  misura tutto e prova i limiti intermedi: 110-120 W danno P2 (memoria a
  11001 MHz), da 130 W P0; sotto carico a 150 W la GPU consuma ~140 W.
- ✅ Sensori nella pagina e scelta del limite (19/12/2026): la scheda GPU
  della pagina mostra VRAM usata, temperatura, consumo, stato P, frequenze,
  utilizzo e limite (NVIDIA), temperatura e ventola (RX 580). RPC più
  grandi di 64 KiB con i record di continuazione, come il Kernel RM; con
  questi, il blocco della frequenza della grafica (controllo registrato da
  `nvidia-smi -lgc`). Il passo `modello-energia` misura l'inferenza vera:
  Qwen3-8B a 150 W 102 token/s, 138 W, 1,35 J/token; a 130 W 97 token/s,
  1,30 J/token; grafica bloccata a 2100 MHz 93 token/s, 1,31 J/token, a
  1800 MHz 84 token/s, 1,26 J/token. Anche l'inferenza dipende dalla
  frequenza della grafica e a 150 W la GPU è già al tetto di potenza:
  limiti più bassi tolgono velocità quasi quanto consumo, quindi resta
  150 W con la grafica libera.
- ✅ Norma e RoPE dentro l'attenzione (19/12/2026): `attn_rope` fa in un
  lancio quello che facevano `qk_rope` + barriera + `attn_part`. Ogni gruppo
  calcola norma e RoPE della sua testa di Q; i gruppi del blocco della
  posizione corrente calcolano K e V della posizione (in f16 come nella
  cache) e uno per testa KV li scrive nella cache, così nessun gruppo
  aspetta un altro. 36 lanci e 36 barriere in meno per token con Qwen3-8B:
  da 103,3 a **105,0 token/s**, qwen3:14b da 56,5 a **57,4**, Qwen3-0.6B
  da 304,6 a **325,1**; 32 token greedy uguali alla CPU per tutti e tre.
- ✅ Domanda a blocchi sulla GPU NVIDIA (19/12/2026): la domanda (e nella
  chat tutta la conversazione) passa in blocchi di 32 token, ognuno in un
  lavoro con la stessa struttura del passo di un token. Prodotti Q4_K e Q6_K
  a piastrelle (`matmul_*`: 4 righe per warp e 8 token per thread, dp4a
  senza saturazione: con la saturazione NAK genera 3-4 istruzioni per dp4a),
  Q8_0 e F16 con un token per `gl_WorkGroupID.y`, programmi piccoli con la
  variante `-DBATCH`; dentro un blocco `qk_rope_b` scrive K e V di tutti i
  token nella cache e `attn_part_b` legge da lì. I token di un blocco non
  pieno stanno negli ultimi posti, così i logit (solo nell'ultimo blocco)
  vengono sempre dall'ultimo posto. Domanda di 512 token: Qwen3-8B da 104 a
  **652 token/s**, qwen3:14b da 58 a **306**, Qwen3-0.6B da 333 a **1675**;
  stesse risposte, logit vicini alla CPU quanto un token alla volta.
- ✅ GPU NVIDIA pronta da sola all'accensione (19/12/2026): con i firmware
  GSP sul volume di avvio (`allm/firmware/nvidia`, letti prima dell'uscita
  dal firmware UEFI; sul portatile li copia `sudo allm-prova firmware gb203`)
  all.llm esegue da solo i passi firmware, gsp, info e calcolo: GPU pronta
  in 1,7 s e modelli subito sulla GPU. I passi si possono chiedere di nuovo
  (rispondono "già fatto").
- Prossimi passi: prodotti della domanda con i tensor core (oggi ~15% dei
  dp4a possibili), RTX 2080 (Turing)
  del PC di sviluppo. La memoria locale degli shader servirà
  solo per programmi che riversano i registri: `nak-compila.sh` oggi li rifiuta.

## Fase 6 — GPU AMD 🔨

Prima scheda: Radeon RX 580 8 GB (Polaris, GCN 4, gfx803) del vecchio PC di prova.

- ✅ Esplorazione: VBIOS (tabelle ATOM) e BAR dal firmware, registri del
  controller di memoria e dei motori, stato dello SMC, prova della VRAM
  attraverso la finestra BAR0 e dal lato GPU (MM_INDEX/MM_DATA).
- ✅ SMC: firmware `polaris10_k_smc.bin` caricato e avviato in modalità protetta
  (verificato dallo SMC stesso).
- ✅ Motori: lo SMC carica RLC, CE, PFP, ME, MEC (con le tabelle di salto) e
  SDMA dall'elenco (TOC) preparato in VRAM; MEC e RLC partono.
- ✅ Prima coda di calcolo: registri HQD programmati direttamente, comandi PM4
  (WRITE_DATA, SET_SH_REG, DISPATCH_DIRECT, RELEASE_MEM), programma GCN
  assemblato con LLVM: 256 thread, risultati corretti (12/12/2026).
- ✅ Interprete delle tabelle di comando ATOM del VBIOS (`atom.rs`) e livelli
  della tabella PowerPlay con le tensioni EVV specifiche del chip.
- ✅ Clock con le tabelle del VBIOS (SetVoltage, SetEngineClock,
  SetMemoryClock con addestramento della GDDR5): motore 1380 MHz a 1150 mV,
  memoria 2000 MHz. Misure sulla RX 580: calcolo da 1353 a **6220 GFLOPS**,
  banda della VRAM da 31 a **203 GB/s** (la CPU i7-4790K ha 31,6 GB/s).
- I passi si comandano dalla rete con richieste firmate (`tools/gpu-amd.sh`);
  i firmware AMD (linux-firmware) non sono nel repository.
- ✅ Ventola governata dal driver con la curva del produttore (tabella
  PowerPlay) più un margine, e protezione termica: sopra 90 °C il motore scende
  a 300 MHz finché non torna sotto 75 °C. Prova di 60 s a pieno carico
  (6277 GFLOPS): da 45 a 70 °C, ventola da 45% a 61% (2193 giri/min).
- ✅ Avvio automatico: sui PC installati i firmware ricevuti dalla rete si
  salvano nella partizione sistema dell'SSD; a ogni avvio la GPU si prepara da
  sola (SMC, motori, ventola, clock massimi, prova e misura) in 1,3 s.
- ✅ Programmi in OpenCL C compilati con il clang locale (backend AMDGPU di
  LLVM, gfx803, senza librerie ROCm) e caricati dal driver con l'ABI HSA
  (descrittore del kernel, registri utente, argomenti in VRAM).
- ✅ RAM di sistema vista dalla GPU con l'apertura AGP del controller di
  memoria: copie RAM → VRAM a 11,6 GB/s e VRAM → RAM a 11,4 GB/s (PCIe 3.0 x16).
  La GPU non avvisa le cache della CPU: prima `wbinvd`, dopo `clflush`.
- ✅ Primo calcolo dell'inferenza: prodotto matrice × vettore Q8_0 4096×4096
  con i pesi riordinati dalla CPU (letture allineate), risultati uguali alla
  CPU, **124 GB/s** con la cache NC della GPU.
- ✅ **Primo modello sulla GPU** (12/12/2026): Qwen3-0.6B Q8_0 con pesi e
  cache KV nella VRAM (1540 MiB caricati in 0,54 s), passo del transformer
  come 395 programmi OpenCL in un indirect buffer, logit scritti nella RAM di
  sistema. **137 token/s** contro i 39,7 della CPU i7-4790K; 32 token greedy
  identici alla CPU.
- ✅ Chat dalla pagina web e API OpenAI/Ollama sulla GPU: al caricamento di un
  modello Q8_0, se la GPU è pronta, i pesi vanno anche nella VRAM
  (`tools/verifica-api.py` superata). Risposte lunghe: 74–99 token/s di media
  (l'attenzione rallenta con la lunghezza).
- ✅ Q4_K e Q6_K sulla GPU (Q4_K copiato direttamente dal file, Q6_K con
  blocchi allargati a 224 byte), 4 righe per thread con lo stesso pezzo di x
  (110–120 GB/s). **Qwen3-8B Q4_K_M: 28,5 token/s sulla GPU contro 5,6 della
  CPU**; contesto ridotto se la VRAM non basta.
- ✅ Attenzione in due passi (blocchi da 256 posizioni, poi combinazione): le
  risposte lunghe non rallentano più (800 token a 26,8 token/s con l'8B).
- ✅ Modelli più grandi della VRAM divisi fra GPU e CPU: la CPU calcola
  embedding e primi strati, la GPU gli ultimi strati e l'uscita (lo stato
  passa dalla RAM). Divisione scelta in base alla VRAM libera. Qwen3-8B con 20
  strati su 36 sulla GPU: 10,9 token/s (sola CPU 5,7), testo identico alla CPU.
  **qwen3:14b dal registro Ollama: 29 strati su 40 sulla GPU, 6,0 token/s
  (sola CPU 2,4)**, testo identico alla CPU. Prodotto F16 (attn_v di Ollama).
- ✅ Bias Q/K/V di Qwen2/Qwen2.5 (CPU e GPU): prima mancavano e Qwen2.5
  rispondeva con testo senza senso. Formati Q4_0, Q4_1, Q5_0, Q5_1 sulla CPU
  (percorso generico, lento: qwen2.5:0.5b ha tensori Q5_0 perché 896 non è
  multiplo di 256). qwen2.5:1.5b sulla GPU: 97,8 token/s (CPU 24,4), testo
  identico alla CPU.
- Da fare: meno barriere e prodotti fusi (Q/K/V, gate/up), elaborazione della
  domanda a blocchi, Q5_K, gestione dinamica dell'energia (DPM) con le tabelle
  dello SMC.

## Fase 7 — Multi-GPU ⏳

- Divisione del modello per strati tra più GPU (anche NVIDIA + AMD + CPU).
- Poi parallelismo tensoriale con trasferimenti PCIe peer-to-peer, se supportati.

## Fase 8 — App create dall'AI ✅

- ✅ Un'app è una pagina HTML (CSS e JavaScript nel file) scritta dal modello caricato a
  partire da una descrizione, e modificata chiedendolo al modello (riscrive tutto il file;
  la versione precedente resta per annullare). Tutte le app in un file dell'archivio
  dell'SSD (`impostazioni/app`), il lavoro del modello nel ciclo principale (`app.rs`).
- ✅ Ambiente isolato: il browser. L'app gira in un iframe con `sandbox` senza
  `allow-same-origin` e una regola CSP senza connessioni: niente internet, cookie,
  sessione, `localStorage` né pagina principale (provato in Chrome). Con all.llm parla solo
  con `postMessage` verso la pagina, che esegue le richieste con la sessione dell'utente:
  oggetto `allm` con `chat` (il modello, anche a pezzi), `storage` (dati dell'app, al
  massimo 1 MiB, sull'SSD) e `info`.
- ✅ Le app compaiono nella pagina (sezione «App create dall'AI», collegamento diretto
  `#app=id`) e si possono creare anche dagli agenti (`POST /api/app`).
- Provato con Muse-Glimmer sul vecchio PC: lista della spesa con ricette dal modello
  (5190 token in 107 s), modifica «aggiungi una nota a ogni prodotto» (119 s), dati e app
  ritrovati dopo un riavvio.
- Da fare: programmi che girano nel sistema senza il browser (attività pianificate), per
  esempio con un interprete WebAssembly.

## Trasversali

- Sicurezza: IOMMU, autenticazione, aggiornamenti dei certificati.
- Port su ARM64 (UEFI aarch64).
- Prove su hardware reale a ogni fase (PC di sviluppo, secondo PC, GPU AMD).
