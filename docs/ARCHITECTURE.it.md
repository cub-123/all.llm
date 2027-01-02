# Architettura e scelte tecniche

[English](ARCHITECTURE.md) · **Italiano**

## Linguaggio: Rust `no_std`

Il sistema è scritto in Rust senza libreria standard: niente libc, niente sistema operativo
sotto. Rispetto all'assembly lo sviluppo è molto più rapido e aggiungere
driver per hardware diverso è più semplice. La sicurezza della memoria conta per un server
esposto in rete che gira con il massimo dei privilegi. Le parti critiche per la velocità
restano a basso livello: intrinseche SIMD sulla CPU, programmi per la GPU nell'insieme di
istruzioni nativo di ogni GPU.

Il target UEFI standard di Rust (`x86_64-unknown-uefi`) usa la virgola mobile emulata in
software: niente SSE/AVX, prestazioni inaccettabili per l'inferenza. all.llm usa
`kernel/x86_64-allm-uefi.json`, lo stesso target con SSE2 abilitato (garantito dalla
specifica UEFI su x86-64) e senza il vincolo a un solo thread, compilato con `build-std` su
una nightly fissata. Il codice di base resta x86-64 generico; le versioni AVX2 e AVX-512
delle funzioni di calcolo si scelgono durante l'esecuzione (`#[target_feature]`) dopo aver
abilitato l'AVX in CR4/XCR0 su ogni CPU.

Il motore di inferenza (`llm/`) è un crate `no_std` separato che si compila anche su Linux
con `--features std`: i modelli si provano e si confrontano con llama.cpp senza avviare
nulla.

## Avvio

1. Il firmware UEFI carica `\EFI\BOOT\BOOTX64.EFI` dalla chiavetta o, su un PC installato, il
   kernel di base dalla partizione EFI dell'SSD, che avvia a catena il posto del kernel
   scelto nella partizione sistema (il definitivo A, oppure una volta il B di prova).
2. Con i servizi del firmware ancora attivi: heap, framebuffer (GOP), CPU, ACPI, PCI, SMBIOS,
   le ROM delle GPU e le dimensioni dei BAR, i firmware GSP di NVIDIA dal disco di avvio
   (tenuti in pagine LoaderData), l'installazione sull'SSD se chiesta, il file del registro.
3. `ExitBootServices`: interrupt mascherati, GDT/TSS/IDT proprie, controller NVMe fermati (le
   loro code stanno nella memoria del firmware). Poi, in quest'ordine: tabelle delle pagine
   proprie, avvio degli altri core, recupero della memoria dei servizi di avvio.
4. Driver: rete (prima la console in UDP, poi il TCP/IP), NVMe, GPU (avvio automatico dei
   driver NVIDIA e AMD se i loro firmware sono sull'SSD), archivio dei modelli, ricaricamento
   dell'ultimo modello.
5. Il ciclo principale interroga tutto: rete, ventola ed energia delle GPU, lavori in
   sottofondo (download, scrittura delle app, salvataggio degli account). Non ci sono ancora
   interrupt dei dispositivi; dopo 50 ms senza trame di rete né lavori il core principale si
   ferma con `hlt` per 1 ms alla volta, svegliato dal timer del suo APIC locale; gli altri core
   dormono con MWAIT e si svegliano per il lavoro in parallelo.

Dopo `ExitBootServices` non si usano mai i servizi runtime di UEFI per riavviare (su alcuni
firmware AMI vanno in errore perché usano memoria già recuperata): all.llm usa il registro di
reset ACPI, la porta 0xCF9, il controller 8042 o un triple fault. Su un PC installato
un'eccezione porta al riavvio automatico dopo 30 s, e il posto A ha un contatore dei
tentativi di avvio.

## Memoria e CPU

- Tabelle delle pagine proprie: tutta la memoria mappata a identità con pagine da 1 GiB/2 MiB,
  framebuffer write-combining, MMIO non in cache.
- `phys.rs` assegna grandi blocchi contigui di memoria fisica (pesi dei modelli, cache KV,
  buffer DMA); `mem.rs` è l'heap del kernel, con liste libere per classe di dimensione per le
  allocazioni fino a 2 KiB (liberare centinaia di migliaia di oggetti piccoli in ordine
  sparso richiedeva secondi con un semplice allocatore a lista).
- `arch/smp.rs` avvia gli altri core con INIT-SIPI-SIPI (xAPIC o x2APIC) e dà a ognuno GDT,
  TSS e pila; il lavoro in parallelo esegue la stessa funzione su ogni core, ognuno sulla sua
  parte. `arch/perf.rs`
  chiede a ogni core le prestazioni massime (HWP con EPP 0, il rapporto più alto, o P0 sulle
  AMD), perché il firmware a volte lascia le CPU quasi al minimo; a riposo (nessun lavoro per
  il tempo di riposo delle GPU, `crate::riposo`) abbassa la preferenza (EPP 0x80, o lo stato P
  più basso sulle AMD) e la rimette prima del lavoro successivo.
- CPU a riposo (`riposo.rs`, `arch/apic.rs`): gli interrupt restano spenti in tutto il kernel e
  si accendono solo fra `sti` e `hlt` in `apic::sleep_us`; l'unica sorgente attesa è il timer
  dell'APIC locale (TSC-deadline, o a un colpo tarato sul TSC), le altre sorgenti locali sono
  mascherate, gli interrupt spuri si ignorano e ogni altro vettore riceve l'EOI e si conta
  (con più di 500 in un secondo il riposo si spegne). Il ciclo principale aspetta 1 ms alla
  volta dopo 50 ms senza trame di rete né lavori: un trasferimento non aspetta mai e una
  richiesta nuova al più 1 ms. L'energia del pacchetto viene da RAPL (Intel da Sandy Bridge,
  AMD Zen), in `/api/stato` → `cpu_energia` e nella pagina. Misure: Ryzen 9 7950X3D 39 W →
  23 W (31 W con il core principale a riposo, 23 W aggiungendo lo stato P più basso), Core
  i9-9900K 23,8 W → 15 W; latenza HTTP +0,06 e +0,8 ms, download in LAN alla stessa velocità
  (297 e 263 MB/s), stessi token al secondo.
- Sorveglianza del sistema (`sorveglianza.rs`): con almeno 4 CPU l'ultima esce dal lavoro in
  parallelo e controlla il ciclo principale, che batte a ogni giro della rete. Dopo 120 s
  senza battiti (di più mentre si carica un modello o gira un passo di prova delle GPU) manda
  un NMI alla CPU principale, che annota il RIP e i possibili indirizzi di ritorno della sua
  pila e si ferma; la CPU di sorveglianza scrive il rapporto sullo schermo e, se la CPU ferma
  non tiene né l'heap né il disco, nell'archivio dell'SSD, poi riavvia dopo 30 s. All'avvio
  successivo il rapporto compare nel registro e in `GET /api/sistema` (`ultimo_blocco`);
  `tools/simboli.py rapporto` lo traduce in funzioni e righe del sorgente (ogni `make` conserva
  il kernel e il suo PDB, con le righe, in `build/simboli/<GUID>/`). Fra un controllo e l'altro
  il core dorme con MWAITX (AMD), TPAUSE (Intel) o, senza tutti e due (Intel fino a Comet
  Lake, macchine virtuali), `hlt` con il timer del suo APIC locale. Le pause oltre 20 s finiscono nel registro;
  `POST /api/prova/blocco` ferma il ciclo principale di proposito.
- Segno "vivo" (`vivo.rs`): un blocco da 4 KiB nell'archivio dell'SSD (due copie alternate con
  sequenza e CRC) con l'ora dell'avvio, il kernel, l'ultimo momento in cui il sistema era vivo
  e il lavoro del ciclo principale, riscritto ogni 30 s e quando cambia il lavoro (anche dal
  giro della rete durante una chat lunga). Ogni riavvio o spegnimento ordinato (aggiornamento,
  richiesta dalla rete, eccezione, sorveglianza, fine del kernel di prova) scrive prima il suo
  motivo. All'avvio dopo, un segno senza motivo vuol dire che l'avvio precedente è finito
  all'improvviso (reset della CPU come un triple fault, corrente, tasto di accensione): il
  registro lo dice con l'ultimo lavoro, e `GET /api/sistema` lo riporta in `avvio_precedente`.

## Rete

- Nome nella rete locale (`net/mdns.rs`, RFC 6762): all.llm risponde alle domande mDNS per
  `allm.local` con il suo indirizzo IPv4, così i client non dipendono dall'indirizzo dato dal
  router; il certificato HTTPS contiene già il nome. Prima di usarlo, tre domande a 250 ms
  controllano che nessun altro lo abbia; se uno risponde (un secondo all.llm nella stessa rete)
  il PC prende `allm-xxxx.local` con le ultime cifre del suo MAC. Poi due annunci, e gli stessi
  passi a ogni cambio di indirizzo. Alle domande da una porta diversa da 5353 (client semplici)
  si risponde direttamente, ripetendo la domanda.
- Driver propri a interrogazione per Realtek RTL8125/8126/8127, Intel I225/I226 (descrittori
  avanzati, reset del PHY interno e nuova negoziazione) e Intel e1000/e1000e. Con più schede
  il traffico passa dalla prima collegata entro 6 s; le altre restano accese e si controllano
  con `GET /api/rete` e `POST /api/rete/prova` (una sonda ARP verso il gateway). La
  finestra di ricezione TCP non supera quello che l'anello di ricezione può tenere (i
  pacchetti in eccesso si perderebbero e smoltcp, senza SACK, recupera male), ma è grande
  abbastanza per la latenza di internet: con 4096 descrittori sulla RTL8125 si scarica a
  102 MB/s da Hugging Face.
- Sorveglianza della rete: se la scheda principale non riceve nulla per 15 s, all.llm chiede al
  gateway il suo indirizzo MAC (ARP); se entro 3 s non arriva niente, o se la scheda rifiuta 20
  trame di fila, la scheda si reinizializza e i suoi registri finiscono nel registro e in
  `GET /api/rete` (`principale`); se un riavvio non basta, il successivo aspetta il doppio
  (fino a 15 minuti). `POST /api/rete/prova-sorda` spegne la ricezione di proposito.
- TCP/IP con smoltcp (`no_std`), DHCP, DNS, NTP (l'orologio del firmware può sbagliare di
  anni e i certificati TLS vogliono l'ora giusta): di nuovo ogni 24 ore, e ogni 10 minuti
  finché nessun server risponde, così un PC avviato senza Internet prende l'ora giusta
  appena la rete esce. Il certificato del server si rinnova 30 giorni prima della scadenza e
  quando l'orologio esce dalla validità (`certificati::tick`).
- `net/http.rs` serve le porte 80, 443 e 11434; sulla 443 e sulla 11434 il TLS si riconosce
  dal primo byte. Le risposte possono essere rimandate (aspettano il motore di inferenza) o a
  flusso; ognuna arriva alla connessione giusta grazie a un'epoca della connessione. Il
  gestore HTTP gira con il lock della rete preso: non stampa mai e usa solo `try_lock`, così
  la pagina risponde anche mentre il motore lavora.
- `net/tls.rs` usa l'API "unbuffered" di rustls, l'unica disponibile senza `std`: i byte
  cifrati passano fra i socket di smoltcp e rustls senza thread né I/O bloccante. I numeri
  casuali vengono da RDSEED/RDRAND. Lo stesso codice fa da client HTTPS (`net/fetch.rs`: una
  macchina a stati DNS → TCP → TLS → intestazioni → corpo, con redirect e codifica chunked) e
  da server HTTPS con l'autorità di certificazione di all.llm (`net/certificati.rs`).
- `net/catalogo.rs` interroga Hugging Face e il registro Ollama e stima se un modello entra in
  questa macchina (architettura, formato, blocco di memoria libera più grande, VRAM) e quanto
  andrà veloce (dalla banda di memoria misurata all'avvio).

## Cluster

- `net/cluster.rs`: PC con all.llm abbinati una volta sola (elenco nell'archivio,
  `impostazioni/cluster`). Abbinamento: il PC A legge in HTTPS, senza verificarla, l'autorità
  del PC B e gli chiede un codice, che B mostra solo sul suo schermo insieme all'impronta della
  sua autorità; l'amministratore controlla che la pagina di A mostri la stessa impronta e
  inserisce il codice. A lo manda a B fidandosi solo di quell'autorità (`tls::pinned_config`,
  nome `allm`, che c'è nel certificato del server di ogni all.llm), insieme alla propria
  autorità e alla chiave con cui B lo chiamerà; B risponde con la chiave con cui lo chiamerà
  A. Le chiavi (`allmn-…`) chi le riceve le tiene solo come SHA-256; `accessi::identify` le
  trasforma in un'identità di nodo che può usare solo le API dei modelli e quelle del cluster.
  Cinque codici sbagliati lo annullano.
- Ogni 5 s ogni PC chiede agli altri il modello caricato e l'archivio
  (`GET /api/cluster/nodo`). `route` sceglie il PC per il modello chiesto: quello che lo ha
  caricato (prima questo), poi uno che lo ha nell'archivio (prima questo), altrimenti questo PC
  come senza cluster. La richiesta parte con la chiave del nodo e l'intestazione
  `X-Allm-Inoltro` (una richiesta inoltrata non si inoltra mai di nuovo); dato che il server di
  all.llm chiude la connessione dopo ogni risposta, i byte della risposta passano al client man
  mano che arrivano (`fetch::Target::Relay`), anche a flusso; se il client se ne va si chiude
  anche la richiesta inoltrata. Se l'altro PC non risponde prima del primo byte la richiesta la
  fa questo PC. `/v1/models` e `/api/tags` aggiungono i modelli degli altri PC. Togliere un PC
  lo avvisa, e lui toglie questo. `make test-cluster` avvia due macchine QEMU con l'accesso
  configurato su tutte e due.
- Un modello diviso a strati fra più PC (`Gpu::Remote` con i suoi `Hop`, `ai_parte.rs`). Il
  primo PC (quello che carica il modello) chiede a ogni altro PC quanti strati entrano nelle
  sue GPU con il contesto comune (`POST /api/cluster/parte/prepara`: quel PC legge solo
  l'intestazione del file, `Model::load_range` con un intervallo vuoto dà tensori con forma e
  formato senza dati, e i pianificatori veri contano gli strati: `nvidia_llm::capacity`,
  `amdgpu_llm::capacity`, come tappa in mezzo e come ultimo PC). `assign_layers` riempie prima
  le GPU NVIDIA, poi le schede AMD, nell'ordine dei PC, e dà il resto alla CPU del primo PC,
  che ha tutto il file; il primo PC e l'ultimo hanno almeno uno strato, i PC rimasti senza
  strati vengono liberati. Ogni altro PC carica poi `first..end`
  (`POST /api/cluster/parte/carica`): legge dall'SSD solo quegli strati
  (`model::skip_ranges_keep`, `ai_file::read_model_range`: una parte con 27 strati di un
  modello da 70B legge 12,9 GiB su 39,6; un modello diviso in più file si legge pezzo per
  pezzo, con il numero di strati dal primo pezzo e l'uscita legata decisa dalle intestazioni di
  tutti i pezzi, e l'altro PC deve avere ogni pezzo con lo stesso SHA-256, annunciato in
  `pezzi` da `GET /api/cluster/nodo`), le sue GPU prendono gli ultimi strati dell'intervallo
  che entrano, mai prima di `first` (`MIN_FIRST` dei pianificatori), schede AMD prima della
  NVIDIA come nel modello misto, la sua CPU gli strati fra `first` e le GPU con la cache KV
  solo per quelli (`State::with_range`, `Model::forward_layers_in`, `forward_batch_range`: gli
  stessi conti del modello intero, logit identici al bit, prove automatiche per ogni confine e
  per una divisione in tre con letture parziali). Un PC in mezzo restituisce gli stati residui
  dopo il suo ultimo strato, l'ultimo PC i logit. Sul primo PC la tappa in mezzo è `ai::Mid`:
  schede AMD con lo stato lasciato nella RAM di sistema (anche a blocchi: `batch_states`) e/o
  la GPU NVIDIA con una lista di lanci senza l'uscita (`nvidia_llm::load_range`: l'ultimo lancio
  somma il residuo dell'ultimo strato, il copy engine porta lo stato di un token o del blocco
  nella RAM di sistema; `forward_state`, `batch_states`). Al caricamento controlla lo stato
  della NVIDIA al confine con la CPU per un token. Per ogni token o blocco manda gli stati
  residui al primo degli altri PC (`POST /api/cluster/parte/passo`, f32 in binario), passa la
  sua risposta al successivo e riceve dall'ultimo i logit dell'ultimo token. Le chiamate
  partono dal ciclo principale e fanno girare la rete finché arriva la risposta
  (`cluster::call`). Finché tiene una parte un PC rifiuta le altre richieste e lo smistamento
  salta i suoi modelli; togliere o cambiare il modello sul primo PC lo libera (si libera anche
  da solo dopo 30 minuti senza richieste, o 5 minuti dopo un `prepara` senza `carica`) e lui
  ricarica il suo ultimo modello. Il contesto comune scende se la CPU del primo PC non tiene la
  cache KV dei suoi strati. Con i modelli con strati a finestra il riuso della cache KV riparte
  solo da un punto nelle ultime 2048 posizioni (gli altri PC tengono sulle GPU solo un anello di
  quegli strati).
- Le matrici nei formati senza programmi AMD (Q5_K, che i file Q4_K_M usano per `attn_v` in
  metà degli strati, Q2_K, Q3_K, IQ4_XS, ...) vanno nella VRAM delle schede AMD come copia in
  Q8_0 (`Tensor::to_q8_0`, la stessa conversione che la GPU NVIDIA usa per quegli embedding).
- Con l'accesso aperto (nessun amministratore, per esempio un PC di prova avviato dalla rete)
  il codice di abbinamento va anche nel registro e nella console di rete; con l'accesso
  configurato compare solo sullo schermo di quel PC.

## Dischi: installazione, aggiornamenti, archivio dei modelli

`disco.rs` gestisce un disco interno dedicato ad all.llm: GPT con una partizione EFI (kernel
di base), una partizione «all.llm sistema» (un'intestazione, due posti da 32 MiB per il
kernel, i firmware delle GPU) e una partizione «all.llm dati» (l'archivio dei modelli). Il
driver NVMe lavora a interrogazione con fino a 32 comandi in volo.

- **Installazione** (prima di `ExitBootServices`, con il Block I/O del firmware): parte se
  sulla chiavetta c'è `\allm\installa`; collega tutti i driver del firmware (con l'avvio
  rapido l'NVMe può non essere collegato), elenca i dischi, chiede conferma da tastiera,
  copia e verifica la partizione EFI, scrive la GPT e una voce `Boot####` in cima a
  `BootOrder`.
- **Aggiornamenti**: `POST /api/sistema/aggiorna` firmato con HMAC-SHA256 su posto, versione,
  SHA-256 del kernel e un numero monouso. all.llm scarica il kernel, lo verifica, lo scrive,
  lo rilegge e si riavvia. Un kernel di prova si avvia una volta sola: se si blocca, al
  riavvio successivo parte quello definitivo. Con `"posto":"base"` il kernel sostituisce il
  kernel di base nella partizione EFI (`fat32.rs`: dati nei cluster liberi, poi la catena
  nella FAT, poi la voce della cartella con una sola scrittura, infine i cluster vecchi
  liberati); `make test-ssd` rilegge il risultato con mtools e controlla la partizione con
  `fsck.fat`.
- **Archivio dei modelli**: due copie di una tabella da 64 KiB all'inizio della partizione dati
  (vale quella integra con la sequenza più alta, ogni modifica scrive l'altra), file da 1 MiB
  in poi, contigui e allineati a 1 MiB, registrati nella tabella solo quando completi e
  verificati. I download dei file `.gguf` vanno direttamente sull'SSD attraverso buffer DMA
  da 4 MiB. Il loro spazio entra subito nella tabella con un nome segnaposto nascosto
  (nascosto anche per i kernel più vecchi), seguito da due copie alternate di un punto di
  ripresa riscritto ogni 256 MiB dopo aver atteso che i dati siano sull'SSD: indirizzo, nome,
  SHA-256 atteso, dimensione, byte scritti, stato dello SHA-256 a quel punto e pezzi
  successivi di un modello diviso (`net/ripresa.rs`). Dopo un riavvio il download continua da
  lì con una richiesta HTTP `Range`; a download finito il file vero prende il posto del
  segnaposto. Un download interrotto dalla rete (connessione chiusa, server muto, 5xx) riprova
  dall'indirizzo di partenza (i redirect firmati di Hugging Face scadono) con `Range` dal byte
  raggiunto, con attese che crescono da 5 a 60 s, fino a dieci tentativi di fila senza
  progressi; se il server risponde 200 invece di 206 si legge da capo scartando i byte già
  ricevuti. `POST /api/scarica/annulla` (il pulsante Annulla della pagina) lo ferma e libera
  lo spazio. Il caricamento legge il file nella RAM a pezzi da 64 MiB mentre la rete continua
  a funzionare. La tabella degli embedding a n-grammi di Qwen4 (13 GiB) resta sull'SSD: le 16
  righe che servono a un token si leggono con un comando NVMe ciascuna, tutti in volo insieme.

## Motore di inferenza

- `llm/src/gguf.rs` legge i file GGUF (anche divisi in più file e con tensori lasciati sul
  disco); `quant.rs` e `kquant.rs` implementano i formati con gli stessi conti interi di
  llama.cpp (attivazioni quantizzate in Q8_K o Q8_0); `model.rs` è il transformer denso
  (Llama, Qwen2/2.5/3, Muse-Glimmer); `qwen4.rs` è Qwen4-35B-A3B;
  `visione.rs` e `immagine.rs` sono i codificatori visivi e i decodificatori PNG/JPEG;
  `strumenti.rs` scrive le chiamate agli strumenti e le rilegge dal testo del modello, per il
  formato di conversazione di ogni modello; `tokenizer.rs` è un BPE a livello di byte identico
  a quello di llama.cpp.
- Sulla CPU la domanda si elabora a blocchi di 32 token (`Model::forward_batch`): ogni riga di
  pesi si legge dalla memoria una volta per blocco e si moltiplica per tutti i token
  (`quant::matmul_tokens`), e i logit si calcolano solo per l'ultimo token. I prodotti
  decodificano un blocco di pesi una volta per 4 token (AVX2, oppure AVX-512 con VNNI:
  `vpdpwssd` applica le scale dei sotto-blocchi e somma in un'istruzione, `vpdpbusd` per
  Q8_0); l'attenzione converte K e V da f16 con F16C, una volta per tutte le teste di Q che
  condividono una testa KV. Ogni token fa gli stessi conti in qualunque blocco: a blocchi e un
  token alla volta i logit sono identici al bit (lo controllano le prove e `allm-cli
  --blocchi`). All'avvio i prodotti AVX-512 si confrontano con quelli scalari; se non
  coincidono si usa AVX2. Nei modelli divisi con una GPU gli strati della CPU vanno a
  blocchi e quelli della GPU continuano a blocchi dagli stati residui (`forward_batch_x`); la
  GPU lavora sul blocco b mentre la CPU calcola il blocco b + 1 (`ai::split_prompt`). Con più
  schede AMD la CPU principale, alla fine della sua parte di ogni passo parallelo dei suoi
  calcoli, controlla la scheda al lavoro (una lettura della VRAM) e avvia la seguente appena
  ha finito (`smp::IDLE_HOOK`, la "staffetta"): gli anelli delle schede restano quelli di
  sempre. qwen3:32b su due RX 580 con 21 strati su un i9-9900K: 1913 token in 85 s, 104 con
  la sola prima scheda sovrapposta, 120 senza sovrapposizione. Provata e scartata una catena
  sulla GPU (la scheda dopo che aspetta con WAIT_REG_MEM un segnale nella RAM di sistema): con
  la memoria NC l'attesa legge la parola una volta nella L2 e non vede mai la scrittura
  dell'altra scheda, e in UC la prima scheda si è poi fermata a metà dei suoi ultimi comandi.
- `kernel/src/ai.rs` collega il motore alle API: sceglie dove gira il modello (GPU NVIDIA, poi
  GPU AMD, altrimenti CPU; strati divisi con la CPU o fra marche diverse quando il modello non
  entra), sceglie il contesto in base alla VRAM libera e tiene la cache KV fra le richieste.
  Ogni posizione elaborata si ricorda con il suo token (o con l'hash di un'immagine); una
  richiesta nuova riparte dalla prima posizione diversa. Con gli strati a finestra gli anelli
  si copiano nella RAM di sistema alla fine di ogni domanda, così una risposta precedente
  riscritta non costringe a rifare tutto; le domande brevi di passaggio (titoli, messaggi di
  commit) salvano e rimettono a posto le posizioni che sovrascrivono. Una conversazione
  lasciata va nella RAM di sistema e torna quando il suo client riprende.
- `kernel/src/ai_cache.rs` salva la cache KV della conversazione sull'SSD, in un file nascosto
  dell'archivio per modello (`cache/<file del modello>.kv`, grande quanto la cache del contesto
  intero). Dopo ogni risposta si scrivono solo le posizioni nuove e gli anelli, poi
  l'intestazione (due copie con un numero di sequenza: un riavvio a metà lascia valido il
  salvataggio precedente). Quando una richiesta continua la conversazione salvata molto più
  avanti di quella in memoria (dopo un riavvio la memoria è vuota), le posizioni si rileggono
  invece di ricalcolarle. Le conversazioni più corte di 2048 token non si salvano; una
  conversazione diversa e più corta sostituisce quella salvata solo se questa non si usa da 10
  minuti. Il salvataggio vale per il file del modello, la disposizione della cache e i
  programmi della GPU: se uno cambia, si ignora.

## Driver NVIDIA

all.llm non usa il driver del kernel di NVIDIA né CUDA, ma usa il firmware GSP-RM firmato da
NVIDIA (quello distribuito in linux-firmware): "niente driver del produttore" vuol dire
niente driver Linux o CUDA, non niente firmware.

- **Avvio di GSP-RM** (`nvidia_gsp.rs`, `nvidia_fwsec.rs`). Sulle Blackwell (RTX 50) la GSP la
  avvia l'FSP: all.llm prepara nella RAM di sistema il bootloader, l'immagine ELF di GSP-RM
  (tabelle radix3), la sua firma, gli argomenti di LibOS e le code dei messaggi, poi manda
  all'FSP un messaggio "COT" con l'immagine GSP-FMC firmata. Sulle Ada (RTX 40, e per la stessa
  strada Turing e Ampere) all.llm esegue FWSEC-FRTS dal VBIOS sul falcon GSP, avvia la GSP in
  modalità RISC-V e il booter sul falcon SEC2, calcola da sé la disposizione della VRAM e
  risponde alle richieste del sequencer della GSP (reset dei falcon, avvio, attese
  dell'arresto). In tutti e due i casi GSP-RM risponde con INIT_DONE. Sulle Ada GSP-RM si può
  scaricare in modo ordinato (FWSEC-SB, booter_unload) e riavviare senza riavviare il PC.
- **RPC**: dopo l'avvio all.llm fa la parte che su Linux fa il "Kernel RM": RPC sincroni nelle
  stesse code (informazioni statiche, allocazione degli oggetti RM, controlli), con record di
  continuazione per i messaggi più grandi di 64 KiB.
- **Memoria** (`nvidia_mem.rs`): un allocatore della VRAM sulla regione utilizzabile indicata
  da GSP-RM e indirizzi virtuali fissi (tutta la VRAM a `VA_VRAM` con pagine da 2 MiB, la RAM
  di sistema a `VA_SYS` con pagine da 4 KiB mappate quando servono), tabelle delle pagine MMU
  v2 sulle Ada e v3 sulle Blackwell. Quando una voce cambia dopo che la GPU ha lavorato, il TLB
  si invalida prima del lavoro successivo.
- **Canali** (`nvidia_canale.rs`): un canale GPFIFO con un anello di pushbuffer, la classe di
  calcolo sul sottocanale 1 e un copy engine sul sottocanale 4 (45 GB/s dalla RAM alla VRAM);
  i buffer di contesto chiesti da GSP-RM li alloca, mappa e promuove all.llm. I lavori finiscono
  con un semaforo che porta il loro numero di sequenza.
- **Energia e sensori** (`nvidia_potenza.rs`): sui portatili la GPU resta in P4 finché nessuno
  alza il limite di potenza del Dynamic Boost (sotto Linux lo fa `nvidia-powerd`): all.llm
  manda lo stesso controllo, 80 W a riposo e 150 W appena arriva un lavoro. Alla preparazione
  del canale all.llm chiede a GSP-RM le prestazioni massime (`PERF_BOOST` al massimo senza
  scadenza, come un contesto CUDA aperto): senza lavori la GPU resterebbe in P0 alle frequenze
  più alte (RTX 4090: 47 W). **A riposo** (`crate::riposo`, lo stesso tempo delle schede AMD)
  il boost si toglie e GSP-RM porta da solo la GPU in P8 (RTX 4090: 4,1 W, grafica 210 MHz,
  memoria 405 MHz; RTX 5080 del portatile: 6,8 W); il lavoro successivo (`Gpu::submit_raw`) lo
  rimette in 8 ms. I sensori (consumo, temperatura, stato P, frequenze) arrivano da una pagina
  della RAM di sistema che GSP-RM aggiorna ogni 500 ms.
- **Più schede NVIDIA**: il driver lavora sulla prima scheda di una famiglia supportata (da
  Turing in poi); le più vecchie sono solo elencate.

## Inferenza sulle GPU NVIDIA

- I programmi per la GPU sono scritti in GLSL (`kernel/src/gpu/nvidia/*.comp`) e compilati sul
  PC di sviluppo in SASS con NAK, il compilatore libero di Mesa (`tools/nak-compila.sh`): ne
  escono il codice (`.bin`) e un QMD di riferimento (`.qmd`) che all.llm completa con indirizzi
  e griglia al lancio. I programmi per Ada sono in `gpu/nvidia/sm89/`, quelli per Blackwell in
  `gpu/nvidia/`.
- I pesi vanno nella VRAM con il copy engine, nella disposizione adatta a ogni programma (Q8_0
  riordinata, blocchi Q6_K/Q2_K/Q3_K allungati a multipli di 16 byte, Q4_K e F16 come nel
  file). La lista dei lanci di un token (ognuno con il suo QMD e il suo buffer delle costanti,
  barriere fra lanci dipendenti) si prepara una volta al caricamento; per ogni token la CPU
  scrive solo posizione e token. I prodotti nei formati K quantizzano le attivazioni in Q8_K e
  usano gli stessi prodotti interi della CPU.
- Le domande si elaborano a blocchi (64 token per i modelli densi: i pesi si leggono una volta
  per blocco) con una seconda lista di lanci: prodotti con le unità tensoriali (matrici
  cooperative di Vulkan che NAK compila in istruzioni MMA int8 e f16; Q6_K sulle MMA int8 con
  k = 16), attenzione in stile FlashAttention-2, colonne divise fra più gruppi quando una
  matrice ha poche righe. Con la cache a 8 bit Q·Kᵀ va sulle MMA int8 (Q quantizzata con una
  scala ogni 32 valori, come K) e i gruppi di domande che leggono le stesse posizioni di K e
  V si lanciano uno accanto all'altro, così K e V arrivano dalla L2 per tutti tranne il
  primo.
- Contesti lunghi: cache KV a 8 bit (int8 con una scala f32 ogni 32 valori), anelli per gli
  strati a finestra (la finestra più 2048 posizioni di scorta, così una richiesta riparte
  dalla cache anche se il client ha riscritto gli ultimi ~2000 token di quella precedente,
  come fanno i client agenti dopo una chiamata a uno strumento), risultati parziali dell'attenzione in un numero fisso di posti per testa,
  così la loro dimensione non cresce con il contesto: Muse-Glimmer gira a 1 048 576 token in
  24 GB. Quando si genera in profondità in un contesto lungo, gli strati senza finestra
  passano (da 4096 posizioni) a un programma dell'attenzione con un gruppo per testa KV: le
  16 teste di Q che la condividono leggono K e V una volta sola invece di 16 e sono le 16 righe
  delle matrici delle unità tensoriali (Q·Kᵀ e P·V), così il programma va circa alla banda
  della VRAM (Muse-Glimmer a 524 288 posizioni: 37,7 token/s invece di 17,6).
- Qwen4-35B-A3B (`nvidia_qwen4.rs`, `gpu/nvidia/qwen4.comp`): circa 750 lanci per token per
  iper-connessioni, Gated DeltaNet, attenzione sparsa con l'indicizzatore e MoE. Le domande vanno
  a blocchi di 128 token costruiti da prototipi di lancio (replicati per token o lanciati una
  volta per tutto il blocco): gli esperti scelti dai token di un blocco si raggruppano, così i
  pesi di ogni esperto si leggono una volta per blocco; la ricorrenza di DeltaNet usa quattro
  gruppi per testa con lo stato nei registri.

## Driver AMD (Polaris)

`amdgpu.rs` segue passo per passo amdgpu di Linux (gli indirizzi dei registri vengono dai suoi
file di intestazione con licenza MIT):

1. prima di `ExitBootServices`: VBIOS e dimensioni dei BAR dai servizi PCI del firmware;
2. `smc`: il firmware dello SMC si carica nella sua SRAM e si avvia (in modalità protetta lo
   SMC verifica la firma del firmware);
3. `carica`: i firmware di RLC, CP (CE/PFP/ME/MEC) e SDMA si copiano nella VRAM e li carica lo
   SMC;
4. `calcolo`: coda di calcolo programmata direttamente (registri CP_HQD_*), anello dei comandi
   PM4 nella VRAM.

`atom.rs` interpreta le tabelle di comando ATOM del VBIOS, come atom.c di Linux: legge la
tabella PowerPlay, calcola le tensioni EVV ed esegue SetVoltage, SetEngineClock e
SetMemoryClock per portare i clock al livello più alto; esegue anche ASIC_Init per avviare una
seconda scheda lasciata non inizializzata dal firmware. Senza la gestione dell'energia dello SMC
la ventola resterebbe al valore del VBIOS: il driver la governa ogni secondo con la curva del
produttore e abbassa il clock del motore sopra 90 °C (al livello più basso che dà ancora la
tensione chiesta dalla memoria alla sua frequenza di lavoro). **A riposo** (`crate::riposo`:
dopo 1 minuto senza lavori di base, si sceglie dalla pagina e si salva sull'SSD) motore e
memoria di ogni scheda scendono al livello più basso della tabella PowerPlay (300 MHz, 750 mV
sulle RX 580: prima la memoria, che a 2000 MHz vuole una tensione più alta), e il primo lavoro
(`ring_start`) li riporta su in circa 6 ms per due schede; il modello resta nella VRAM (20
cicli riposo/risveglio, stessa risposta greedy di un caricamento nuovo). A riposo le due RX 580
del PC di prova sono passate da 65 e 49 °C a 43 e 28 °C, e tutto il PC (i9-9900K, due RX 580)
da 260 W a 88-90 W alla presa, riposo della CPU compreso. Lo SMC non dà il consumo senza la sua
gestione dell'energia (passo `consumo`: 0 W).

I programmi per l'inferenza sono scritti in OpenCL C (`kernel/src/gpu/inferenza.cl`) e
compilati con il backend AMDGPU di LLVM; gli indirizzi della GPU corrispondono alla RAM fisica
attraverso l'apertura AGP del controller di memoria. La GPU non vede le cache della CPU,
quindi la CPU le svuota prima che la GPU legga e invalida le righe prima di leggere ciò che la
GPU ha scritto. Un modello si divide per strati fra le schede (e con una scheda NVIDIA o con la
CPU quando non entra).

La generazione va un token per indirect buffer; la domanda va a blocchi di 32 token con un
secondo indirect buffer (`amdgpu_llm.rs`, programmi `*_b`). I buffer del blocco sono disposti
per dimensione (valore i del token t in i · 32 + t), così una lettura scalare porta 16 token.
In `matmul_*_b` ogni thread ha una riga dei pesi e tutti i 32 token: i pesi si spacchettano una
volta nei registri e servono a ogni token, gli ingressi dei token arrivano dalla cache scalare
e le 4 wave del gruppo (8 per le matrici piccole, Q8_0 e F16) si dividono le colonne e sommano
nella LDS. Q4_K arriva a circa 3,5 TFLOPS su una RX 580 (passo `matmul-b`). `attn_b_gN` usa un
gruppo per testa KV e token con le N teste di Q insieme, pezzi di 256 posizioni con il softmax
online. La cache KV sta per testa KV (posizioni consecutive dentro una testa): con una riga da
2048 byte per posizione tutte le letture di una testa finivano sullo stesso canale della
memoria e l'attenzione in profondità era circa quattro volte più lenta (passo `attn-b`). Un
modello diviso con la CPU riceve gli stati residui dal passaggio a blocchi della CPU.

La generazione usa lo stesso codice dell'attenzione per testa KV (`attn_gqa_gN`): K e V si
leggono una volta per tutte le teste di Q della testa KV, e ogni testa KV ha 32 gruppi che
prendono un pezzo da 256 posizioni ogni 32 con il softmax online; `attn_combine_s` li unisce.
Per lo stesso motivo della cache KV, le righe dei pesi lunghe una potenza di due (o quasi) si
allungano al caricamento: 64 byte per Q8_0 e Q6_K, 16 per F16 (prodotti a blocchi: F16 1,16 →
2,52 TFLOPS, Q6_K 1,78 → 2,22, Q8_0 1,88 → 2,08; il passo delle righe è un argomento dei
programmi).

## Sicurezza

- Secure Boot (`secureboot.rs`): ogni utente firma `allm.efi` (Authenticode, con `sbsign`) con
  una chiave propria e ne aggiunge il certificato alla `db` del firmware; non c'è una chiave
  comune. Il kernel di base avvia i kernel dei posti con `LoadImage`, che il firmware
  verifica a sua volta: la chiamata riceve un percorso del dispositivo (con Secure Boot
  attivo EDK2 rifiuta un percorso assente). Con Secure Boot attivo un aggiornamento si accetta
  solo se il certificato del firmatario (letto dal PKCS#7 nella tabella dei certificati del
  PE) è quello del kernel di base, così non si scrive mai un kernel che il firmware
  rifiuterebbe. `make test-ssd` gira con Secure Boot e una chiave usa e getta: OVMF con le
  chiavi di Microsoft più il certificato della prova (virt-firmware); una chiavetta non
  firmata non parte e un aggiornamento non firmato viene rifiutato.

- Tutto gira in ring 0 e i driver usano il DMA. Il codice è in Rust, con `unsafe` limitato ai
  driver e all'accesso all'hardware.
- IOMMU (`iommu/`): AMD-Vi dalla tabella IVRS (`amd.rs`) o Intel VT-d dalla tabella DMAR
  (`intel.rs`), attivata dopo i dischi, perché il modo è un'impostazione nell'archivio
  dell'SSD. Nel modo predefinito `protetto` i dispositivi senza driver sono bloccati (AMD-Vi:
  voce senza permessi e con una tabella delle pagine vuota; VT-d: nessuna voce nella context
  table), quindi ogni accesso è un errore registrato; GPU, schede di rete con driver,
  controller NVMe (e con AMD-Vi le sorgenti degli interrupt della IVRS) hanno tabelle delle
  pagine che mappano tutta la RAM
  (e il framebuffer) a identità, con pagine da 1 GiB e 2 MiB dove possibile. Eccezioni da
  4 KiB: le sezioni di sola lettura dell'immagine del kernel (codice e costanti: le GPU
  leggono i programmi incorporati) sono in sola lettura, le tabelle delle pagine della CPU
  (trovate percorrendo CR3) e la memoria dell'IOMMU non sono mappate. Registro degli eventi
  letto dal ciclo principale; `POST /api/iommu/prova` fa leggere a un SSD un blocco verso una
  pagina di sola lettura e controlla che la scrittura sia stata scartata e registrata (solo
  l'SSD di all.llm o uno vuoto, mai un disco con delle partizioni). Il costruttore delle tabelle
  è comune: le voci AMD v1 e Intel second-level differiscono solo nei bit. La VT-d lavora nel
  modo legacy con le invalidazioni fatte dai registri; le unità dedicate alla grafica integrata
  restano spente (il framebuffer della console sta nella sua memoria rubata); le regioni RMRR
  restano mappate; le tabelle si tolgono dalle cache della CPU quando l'unità non le legge
  attraverso le cache. I firmware che tengono la VT-d attiva durante l'avvio (HP) sono gestiti:
  dopo ExitBootServices la traduzione si spegne e si riaccende con le tabelle di all.llm. Nelle
  macchine virtuali AMD-Vi usa solo pagine da 4 KiB: la QEMU 10.2 traduce le pagine grandi di
  AMD-Vi con la maschera da 4 KiB.
- Finché non c'è un amministratore all.llm è aperto alla rete locale, come prima. Dopo, in HTTP
  in chiaro si servono solo il certificato dell'autorità, il manuale e le richieste di
  aggiornamento firmate; tutto il resto vuole l'HTTPS e una sessione o una chiave API. Il
  primo amministratore richiede un codice mostrato solo sullo schermo locale. Le password usano
  PBKDF2-HMAC-SHA256; le chiavi API si conservano come SHA-256; i client Ollama firmano le
  richieste con ed25519.
- Gli aggiornamenti del kernel e le richieste di chiave degli strumenti di sviluppo sono
  firmati con una chiave creata sul PC di sviluppo e scritta sulla chiavetta di installazione.
- Le app scritte dall'AI non girano mai come codice nativo: girano nel browser, in un iframe
  isolato senza accesso alla rete, e raggiungono all.llm solo con `postMessage`.
- Nemmeno i programmi scritti dall'AI girano come codice nativo: sono moduli WebAssembly
  eseguiti dall'interprete wasmi dentro il kernel. Possono importare solo il modulo `allm`
  (`log`, `now`, `chat`, `get`, `set`, `result`); ogni esecuzione ha un limite di calcolo
  (carburante, circa 300 milioni di istruzioni), 16 MiB di memoria, al massimo 8 domande al
  modello e 1 MiB di dati salvati. Gli accessi alla memoria li controlla l'interprete: un
  programma non può toccare niente fuori dalla propria memoria lineare.
