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

- **Rete**: driver propri a polling per le schede più diffuse (vedi roadmap),
  stack TCP/IP `smoltcp` (Rust, `no_std`, maturo).
- **Dischi**: NVMe e USB mass storage, con una partizione dati dove all.llm tiene
  i modelli scaricati.
- **GPU NVIDIA**: dalla serie RTX 20 (Turing) la GPU si inizializza caricando il
  firmware GSP firmato da NVIDIA (incluso in linux-firmware). "Zero driver"
  significa zero driver Linux/CUDA, non zero firmware. I kernel di calcolo vanno scritti nell'ISA SASS di ogni architettura.
- **GPU AMD**: il firmware (PSP, SMU, RLC, MEC, SDMA) è in linux-firmware, i
  registri sono documentati nel driver libero amdgpu, e i kernel di calcolo si
  compilano in anticipo con LLVM (backend AMDGPU).

## Rete e interfacce

Un solo servizio HTTP espone:
- l'API compatibile OpenAI e Ollama, per gli altri dispositivi e programmi;
- l'interfaccia web con chat e configurazione, il punto unico per front end e back end;
- lo stato del sistema (CPU, GPU, memoria, modelli).

Sullo schermo collegato al PC resta una console locale con lo stato e, dalla
fase 1, una shell con la tastiera.

## Sicurezza

Il sistema gira tutto in ring 0 e i driver usano il DMA. Per questo:
- il codice è in Rust, con `unsafe` confinato nei driver;
- l'API richiede un token;
- l'IOMMU verrà configurata per limitare il DMA dei dispositivi;
- le app create dall'AI gireranno in un ambiente isolato (WebAssembly o
  linguaggio di scripting), mai come codice nativo.
