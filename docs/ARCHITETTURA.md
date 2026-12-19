# Architettura e scelte tecniche

## Linguaggio: Rust `no_std`

Il sistema è scritto in Rust senza libreria standard: nessuna libc, nessun
sistema operativo sotto. Rispetto all'assembly lo sviluppo è
molto più rapido e l'aggiunta di driver per hardware diverso è più semplice.
La sicurezza della memoria conta per un server esposto in rete che gira con il
massimo dei privilegi. Le parti critiche per la velocità restano scritte a basso
livello: intrinseche SIMD sulla CPU, kernel GPU nell'ISA nativa.

### Target personalizzato con FPU hardware

Il target UEFI standard di Rust (`x86_64-unknown-uefi`) usa la virgola mobile
emulata in software: niente istruzioni SSE/AVX, prestazioni inaccettabili per
l'inferenza. Usiamo quindi `kernel/x86_64-allm-uefi.json`, identico ma con SSE2
abilitato (garantito dalla specifica UEFI su x86-64) e senza il vincolo a un
solo thread, compilato con `build-std` su una nightly fissata.

Il codice di base resta x86-64 "generico", così parte su qualsiasi PC a 64 bit.
Le versioni AVX2/AVX-512 delle funzioni di calcolo sono scelte a runtime
(`#[target_feature]`), dopo aver abilitato l'AVX in CR4/XCR0.

## Avvio

1. Il firmware UEFI carica `\EFI\BOOT\BOOTX64.EFI` dalla chiavetta.
2. Con i servizi del firmware ancora attivi: heap, framebuffer (GOP), CPU, ACPI,
   PCI, salvataggio del registro su file. In seguito qui si caricheranno anche
   configurazione e modelli.
3. `ExitBootServices`: il firmware si fa da parte. Si passa a una pila propria,
   si installano GDT/TSS/IDT e da qui ogni dispositivo è gestito dai nostri driver.

Le runtime services UEFI (orologio, riavvio) restano utilizzabili perché
manteniamo la mappatura identità della memoria.

## Driver e hardware

- **Prestazioni della CPU** (`arch/perf.rs`): il firmware lascia la CPU nello
  stato che preferisce (sul portatile di prova a volte quasi al minimo: 112
  GFLOPS invece di 839). All'avvio, su ogni CPU, all.llm attiva HWP sulle Intel
  con la preferenza per le prestazioni (EPP 0), o chiede il rapporto massimo
  senza HWP, o lo stato P0 sulle AMD; nelle macchine virtuali non tocca nulla.
  La frequenza effettiva si misura con APERF/MPERF e finisce nel registro.
- **Rete**: driver propri a polling per le schede più diffuse (vedi roadmap),
  stack TCP/IP `smoltcp` (Rust, `no_std`, maturo).
- **Dischi**: NVMe e USB mass storage, con una partizione dati dove all.llm tiene
  i modelli scaricati.
- **GPU NVIDIA**: dalla serie RTX 20 (Turing) la GPU si inizializza caricando il
  firmware GSP firmato da NVIDIA (incluso in linux-firmware). "Zero driver"
  significa zero driver Linux/CUDA, non zero firmware. I kernel di calcolo vanno scritti nell'ISA SASS di ogni architettura.
  `nvidia.rs`: esplorazione (identificazione, VRAM, stato di FSP e GSP, VBIOS)
  e canale dei messaggi con l'FSP. Sulle Blackwell consumer (GB20x) il GSP lo
  avvia l'FSP: `nvidia_gsp.rs` prepara nella RAM di sistema il bootloader,
  l'ELF di GSP-RM (tabelle radix3) e la sua firma, gli argomenti di LibOS, le
  code dei messaggi con i primi RPC, poi manda all'FSP il messaggio "COT" con
  l'immagine GSP-FMC firmata; GSP-FMC crea la zona protetta WPR2 nella VRAM e
  avvia GSP-RM, che risponde con l'evento INIT_DONE. Dopo l'avvio all.llm fa
  la parte che su Linux fa "Kernel RM": RPC sincroni nelle stesse code
  (informazioni statiche, allocazione di oggetti RM, controlli); memoria,
  tabelle delle pagine e canali restano a carico di all.llm, GSP-RM programma
  l'hardware privilegiato. `nvidia_canale.rs` crea il primo canale: tabelle
  MMU ver3 (PD4..PT) e buffer in RAM di sistema o in VRAM (finestra PRAMIN),
  VA space "esterno" con la radice data da all.llm, instance block in VRAM
  compilato da GSP-RM, canale GPFIFO legato a un copy engine asincrono,
  lavoro avviato dal campanello della regione usermode. Per il motore di
  calcolo (GR) all.llm alloca anche i buffer di contesto che GSP-RM indica, li
  mappa e glieli "promuove"; poi crea l'oggetto della classe di calcolo. I
  programmi sono scritti in GLSL (`kernel/src/gpu/nvidia/*.comp`) e compilati
  sul PC di sviluppo in SASS con NAK, il compilatore libero di Mesa
  (`tools/nak-compila.sh`): ne escono il codice (`.bin`) e un QMD di
  riferimento (`.qmd`) che all.llm completa con indirizzi e griglia al lancio.
  `nvidia_mem.rs` gestisce la memoria: un allocatore della VRAM (regione
  utilizzabile data da GSP-RM, primi 256 MiB lasciati al firmware della
  scheda) e indirizzi virtuali fissi, base di una finestra + indirizzo fisico,
  quindi senza un allocatore di indirizzi: tutta la VRAM a `VA_VRAM` con pagine
  da 2 MiB, la RAM di sistema a `VA_SYS` con pagine da 4 KiB mappate quando
  servono, i buffer di contesto a `VA_PRIV` (tutto sotto 1 TiB, il limite delle
  voci del GPFIFO). Quando una voce cambia dopo che la GPU ha già lavorato, il
  TLB si invalida dai registri NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE prima
  del lavoro successivo. Il canale di calcolo resta pronto dopo il passo
  "calcolo": i lavori sono pezzi di un anello di pushbuffer chiusi da un
  semaforo con il numero di sequenza. Nello stesso canale lavora il copy
  engine della grafica (GRCE, sottocanale 4): copia i pesi dalla RAM di
  sistema alla VRAM a velocità PCIe e riempie la VRAM. `nvidia_llm.rs` è
  il motore di inferenza sulla GPU NVIDIA, con la stessa struttura di quello
  AMD: i pesi vanno nella VRAM nel formato adatto (Q8_0 riordinata, Q6_K con
  blocchi da 224 byte, Q4_K e F16 come nel file) attraverso il copy engine; la
  lista dei lanci di un token (ognuno con il suo QMD e il suo cbuf 0, seguito
  da una barriera) si prepara una volta sola, e per ogni token la CPU scrive
  solo posizione e numero del token. I programmi sono in
  `gpu/nvidia/inferenza.comp` (uno per `-DPROG_<NOME>`). L'attenzione
  (`attn_rope`) comprende norma per testa e RoPE di Q e K: i gruppi del blocco
  della posizione corrente calcolano da sé K e V della posizione e uno per
  testa KV li scrive nella cache, senza un lancio e una barriera a parte.
  La domanda va a blocchi di 32 token (`forward_batch`, seconda lista di
  lanci preparata al caricamento): prodotti nei formati K a piastrelle
  (`matmul_q4k_q8`, `matmul_q6k_q8`: ogni thread usa i suoi pesi per 8
  token e le sue attivazioni per 4 righe), gli altri programmi con il token
  in `gl_WorkGroupID.y` (`-DBATCH`); norma, RoPE e cache in un lancio
  (`qk_rope_b`), poi una barriera e l'attenzione di tutti i token del blocco
  (`attn_part_b`). Solo l'ultimo blocco calcola i logit, dell'ultimo token.
  All'accensione, prima di uscire dal firmware UEFI, `nvidia::capture` legge
  i firmware GSP dal volume di avvio (`allm/firmware/nvidia`, in pagine
  LoaderData che restano di all.llm); dopo l'esplorazione `nvidia::auto_start`
  controlla il chip (`chip.txt`), li registra fra i file in memoria ed esegue
  i passi firmware, gsp, info e calcolo. `ai.rs` usa la GPU
  pronta, AMD o NVIDIA, con lo stesso confronto con la CPU. Un modello più
  grande della VRAM si divide come sulla GPU AMD: la CPU calcola embedding e
  primi strati (`Model::forward_head`), il copy engine porta lo stato residuo
  nella VRAM e la GPU fa gli strati che restano e l'uscita. Sui portatili la
  GPU resta nello stato P4 finché nessuno alza il limite di potenza del Dynamic
  Boost (sotto Linux lo fa il demone `nvidia-powerd`). `nvidia_potenza.rs`
  manda lo stesso controllo (PMGR 0x2080e634): 80 W a riposo, 150 W appena la
  GPU riceve un lavoro (la memoria va a piena frequenza in ~50 ms), di nuovo
  80 W dopo 10 s senza lavori. I sensori (consumo, temperatura, stato P,
  frequenze) arrivano senza RPC: come il Kernel RM, all.llm dà a GSP-RM una
  pagina della RAM di sistema che GSP-RM aggiorna ogni 500 ms, e la pagina web
  li mostra. Gli RPC più grandi di un elemento della coda (64 KiB) partono a
  pezzi con i record di continuazione, e la risposta torna allo stesso modo.
- **GPU AMD**: il firmware (PSP, SMU, RLC, MEC, SDMA) è in linux-firmware, i
  registri sono documentati nel driver libero amdgpu, e i kernel di calcolo si
  compilano in anticipo con LLVM (backend AMDGPU).

### Driver GPU AMD (Polaris)

`amdgpu.rs`, a tappe come il driver Linux amdgpu (da cui vengono gli indirizzi
dei registri, file di intestazione con licenza MIT):

1. prima di ExitBootServices: VBIOS e dimensioni dei BAR dai servizi PCI del firmware;
2. dopo: esplorazione dei registri e prova della VRAM;
3. `smc`: firmware dello SMC caricato nella sua SRAM (accesso indiretto
   SMC_IND_INDEX_11/DATA_11) e avviato; in modalità protetta lo SMC verifica la
   firma del firmware;
4. `carica`: i firmware di RLC, CP (CE/PFP/ME/MEC) e SDMA copiati in VRAM, un
   elenco (TOC) passato allo SMC con i messaggi DRV_DRAM_ADDR e LoadUcodes;
5. `calcolo`: coda di calcolo ME1/pipe 0/coda 0 programmata direttamente
   (registri CP_HQD_*), anello di comandi PM4 in VRAM, programma GCN.

Le zone usate sono tutte in VRAM (indirizzi del controller di memoria nello
spazio FB): per ora non serve la tabella delle pagine della GPU.

Clock: `atom.rs` è un interprete delle tabelle di comando ATOM (bytecode del
VBIOS, come atom.c di Linux). Il passo `tabelle` legge la tabella PowerPlay
(livelli SCLK/MCLK) e calcola le tensioni EVV eseguendo GetVoltageInfo; i
passi `clock` e `clock-memoria` eseguono SetVoltage (regolatore SVI2),
SetEngineClock e SetMemoryClock (con l'addestramento della memoria) del VBIOS,
prima di attivare la gestione dinamica dello SMC. `tools/atom-dis.py`
disassembla le tabelle di un VBIOS (`GET /api/gpu/vbios`).

Raffreddamento: senza la gestione dell'energia dello SMC la ventola resta al
valore lasciato dal VBIOS. Il driver la mette in modalità statica (registri FDO
come smu7_thermal.c) e una volta al secondo, dal ciclo principale, la regola
con la curva del produttore (tabella della ventola PowerPlay) più un margine;
sopra 90 °C il motore scende al livello più basso finché non si torna sotto
75 °C. Il passo `clock` attiva sempre prima la ventola.

Programmi per l'inferenza: `kernel/src/gpu/inferenza.cl` (OpenCL C) si
compila con il clang locale (`tools/gpu-programmi.sh`: `-target
amdgcn-amd-amdhsa -mcpu=gfx803 -nogpulib`); `tools/gpu-cl.py` mette in un
pacchetto (`inferenza.bin`, nel repository: la compilazione del sistema non
richiede LLVM) il codice e il descrittore di ogni kernel. Il driver
(`cl_dispatch`) ricava dal descrittore RSRC1/RSRC2 e i registri utente
dell'ABI HSA (segmento privato, puntatore agli argomenti) e lancia il kernel
con i pacchetti PM4. Le istruzioni flat usate da clang funzionano nel contesto
0 solo con SH_MEM_CONFIG in modalità GPUVM64; la cache "CC" blocca le
scritture, si usano UC o NC. Prima di ogni lavoro ACQUIRE_MEM invalida le
cache della GPU (istruzioni, costanti, L1, L2).

RAM di sistema: l'apertura AGP del controller di memoria (MC_VM_AGP_BOT/TOP/BASE)
fa corrispondere gli indirizzi GPU da 0 a 64 GiB agli indirizzi fisici della
RAM, con il bus mastering attivo. Le scritture e letture della GPU non
passano dalle cache della CPU: la CPU le svuota (`wbinvd`) prima che la GPU
legga e invalida le righe (`clflush`) prima di leggere ciò che la GPU ha scritto.

Motore di inferenza sulla GPU (`amdgpu_llm.rs`): la CPU riordina i pesi Q8_0
(valori int8 allineati, scale in f32) e Q6_K (blocchi da 210 byte allargati a
224) in un buffer di appoggio da 64 MiB nella RAM e la GPU li copia nella VRAM
(programma "copia" attraverso l'apertura AGP); i blocchi Q4_K (144 byte, già
allineati) la GPU li copia direttamente dal file. I prodotti Q4_K/Q6_K usano 4
thread per blocco e 4 righe per thread con lo stesso pezzo di x; con matrici
strette una wave lavora su più righe. L'attenzione è in due programmi:
`attn_part` (un gruppo per testa e blocco di 256 posizioni) e `attn_combine`.
La cache KV è la più lunga che entra nella VRAM dopo i pesi.

Modelli più grandi della VRAM: se pesi e cache KV (almeno 4096 posizioni) non
ci stanno, la GPU prende gli ultimi strati e l'uscita, contando a ritroso
finché c'è spazio (cache KV per 8192 posizioni); la CPU fa l'embedding e i
primi strati con `Model::forward_head`, scrive lo stato residuo in un buffer
della RAM e la GPU lo copia nella VRAM come primo lancio dell'indirect buffer.
Il passo `strati-N` di `tools/gpu-amd.sh` limita gli strati sulla GPU (prove). Il passo per un token (embedding, poi per ogni strato RMSNorm, prodotti
Q/K/V, normalizzazione per testa + RoPE + scrittura nella cache KV in half,
attenzione, prodotto di uscita, somma, RMSNorm, gate/up, SwiGLU, down, somma;
infine RMSNorm e logit) è scritto una volta sola come indirect buffer nella
VRAM: per ogni lancio i registri SH, il DISPATCH_DIRECT e una barriera
(EVENT_WRITE CS_PARTIAL_FLUSH + invalidazione della L1 e della cache scalare
K$: clang legge con istruzioni scalari i dati con indirizzo uniforme, e senza
invalidarla un lancio vedrebbe i dati del lancio precedente). Per ogni token la CPU
scrive posizione e token nella zona di controllo e lancia l'indirect buffer;
i logit arrivano nella RAM di sistema (la CPU invalida le righe di cache prima
di leggerli). Cache NC della GPU durante il passo. Il passo `modello` di
`tools/gpu-amd.sh` confronta logit e generazione con la CPU.

Avvio automatico: i firmware ricevuti dalla rete (`POST /api/gpu/firmware`)
si salvano nella partizione sistema dell'SSD, dopo i due posti del kernel
(65 MiB, intestazione con nomi, lunghezze e SHA-256, poi i dati). A ogni avvio,
se ci sono, il driver esegue da solo tabelle, smc, carica, calcolo, ventola,
clock, clock-memoria e misura; un errore lascia l'inferenza sulla CPU.

## Rete e interfacce

Un solo servizio HTTP espone:
- l'API compatibile OpenAI e Ollama, per gli altri dispositivi e programmi;
- l'interfaccia web con chat e configurazione, il punto unico per front end e back end;
- lo stato del sistema (CPU, GPU, memoria, modelli).

Sullo schermo collegato al PC resta una console locale con lo stato e, dalla
fase 1, una shell con la tastiera.

### Download e catalogo dei modelli

`net/fetch.rs` è il client HTTP/HTTPS: una macchina a stati (DNS → TCP → TLS →
intestazioni → corpo) fatta avanzare dal ciclo di rete, con redirect (Hugging
Face e Ollama rimandano ai loro CDN) e codifica chunked. Il corpo va in memoria
(risposte delle API) oppure direttamente nella memoria per i modelli, con
SHA-256 calcolato durante il download e confrontato con quello atteso. La
finestra TCP dei download dipende dall'anello di ricezione della scheda (una
trama per descrittore: RTL8125 4096, Intel 1024): non deve superarlo, ma con i
20 ms di latenza verso i CDN serve grande (velocità massima = finestra /
latenza; 4 MiB bastano per circa 200 MB/s).

`net/tls.rs` usa l'API "unbuffered" di rustls, l'unica disponibile senza
`std`: i byte cifrati passano tra il socket TCP di smoltcp e rustls senza
thread né I/O bloccante. I numeri casuali vengono da RDSEED/RDRAND (backend
`custom` di `getrandom`). L'ora per la validità dei certificati è quella del
firmware più il TSC, corretta dopo il DHCP con un server NTP (`net/ntp.rs`):
sui PC con l'orologio sbagliato le connessioni HTTPS aspettano l'NTP.

`net/catalogo.rs` interroga l'API di Hugging Face (`/api/models` con
l'architettura dal GGUF, `/api/models/<repo>/tree/main` per file, dimensioni e
SHA-256) e i manifest del registro Ollama, e valuta la compatibilità con la
macchina: architettura e formato supportati dal motore, memoria (file + cache
KV + margine) rispetto al blocco libero più grande, velocità stimata dalla banda
di memoria misurata all'avvio.

Ricerca nel registro Ollama (`GET /api/catalogo/ollama/cerca?modello=&tag=`):
tre richieste in catena prima di qualsiasi download: il manifest (dimensione
del GGUF, file d'origine, proiettore per le immagini), il config (famiglia,
parametri, formato) e la pagina dei tag di ollama.com (le altre versioni con
la dimensione). La pagina mostra la compatibilità di ogni versione; il download
parte solo da un pulsante. `#ol=nome` nell'indirizzo apre subito la ricerca.

### Installazione sull'SSD e aggiornamenti

`disco.rs` gestisce un disco interno dedicato ad all.llm (GPT con tre
partizioni: EFI con il kernel di base, «all.llm sistema» con un'intestazione e
due posti da 32 MiB per il kernel, «all.llm dati»).

- **Installazione** (prima di ExitBootServices, con i servizi Block I/O del
  firmware): parte se sulla chiavetta c'è `\allm\installa`; collega tutti i
  driver del firmware (con l'avvio rapido l'NVMe può non essere collegato),
  elenca i dischi, chiede conferma da tastiera, copia la partizione EFI della
  chiavetta e la verifica con SHA-256, scrive la GPT e una voce di avvio
  `Boot####` «all.llm» in cima a `BootOrder`.
- **Avvio**: il kernel di base legge l'intestazione della partizione sistema;
  se è chiesto un kernel di prova toglie il flag e avvia il posto B (una volta
  sola), altrimenti avvia il posto A se c'è, dopo averne verificato lo SHA-256
  (`LoadImage` dalla memoria, con l'opzione `allm-catena`). Esc durante l'avvio
  forza il kernel di base.
- **Aggiornamento** (dopo ExitBootServices): `POST /api/sistema/aggiorna` con
  firma HMAC-SHA256 di `aggiorna|posto|secondi|versione|sha256|nonce` (chiave
  in `\allm\chiave`, numero monouso da `GET /api/sistema`). all.llm scarica il
  kernel, ne verifica lo SHA-256, lo scrive con il driver NVMe
  (`drivers/nvme.rs`, a polling, una coda di I/O), lo rilegge, aggiorna
  l'intestazione e si riavvia.

## Sicurezza

Il sistema gira tutto in ring 0 e i driver usano il DMA. Per questo:
- il codice è in Rust, con `unsafe` confinato nei driver;
- l'API richiede un token;
- l'IOMMU verrà configurata per limitare il DMA dei dispositivi;
- le app create dall'AI gireranno in un ambiente isolato (WebAssembly o
  linguaggio di scripting), mai come codice nativo.
