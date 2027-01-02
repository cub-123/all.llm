# Architecture and technical choices

**English** · [Italiano](ARCHITECTURE.it.md)

## Language: Rust `no_std`

The system is written in Rust without the standard library: no libc, no operating system
underneath. Compared with assembly, development is much faster and adding
drivers for different hardware is simpler. Memory safety matters for a network server that
runs with full privileges. Speed-critical parts stay low level: SIMD intrinsics on the CPU,
GPU programs in each GPU's native instruction set.

Rust's standard UEFI target (`x86_64-unknown-uefi`) uses software floating point: no
SSE/AVX, unacceptable for inference. all.llm uses `kernel/x86_64-allm-uefi.json`, the same
target with SSE2 enabled (guaranteed by the UEFI specification on x86-64) and without the
single-thread constraint, built with `build-std` on a pinned nightly. The base code stays
generic x86-64; AVX2 and AVX-512 versions of the compute functions are chosen at run time
(`#[target_feature]`) after AVX is enabled in CR4/XCR0 on every CPU.

The inference engine (`llm/`) is a separate `no_std` crate that also builds on Linux with
`--features std`, so models can be tested and compared with llama.cpp without booting.

## Boot

1. The UEFI firmware loads `\EFI\BOOT\BOOTX64.EFI` from the USB stick or, on an installed
   PC, the base kernel from the SSD's EFI partition, which chain-loads the kernel slot chosen
   in the system partition (stable slot A, or test slot B once).
2. While the firmware services are still available: heap, framebuffer (GOP), CPU, ACPI,
   PCI, SMBIOS, the GPU ROMs and BAR sizes, the NVIDIA GSP firmware from the boot drive
   (kept in LoaderData pages), the SSD installation if requested, the boot log file.
3. `ExitBootServices`: interrupts masked, own GDT/TSS/IDT, NVMe controllers stopped (their
   queues live in firmware memory). Then, in this order: own page tables, start of all the
   other CPU cores, recovery of the boot-services memory.
4. Drivers: network (console over UDP first, then TCP/IP), NVMe, GPUs (automatic start of the
   NVIDIA and AMD drivers when their firmware is on the SSD), model archive, the last model
   is reloaded.
5. The main loop polls everything: network, GPU fan and power management, background jobs
   (downloads, app writing, account saving). There are no device interrupts yet; after 50 ms
   without network frames or jobs the main core stops with `hlt` for 1 ms at a time, woken
   by its local APIC timer; the other cores sleep with MWAIT and wake up for parallel work.

After `ExitBootServices` the UEFI runtime services are never used to reboot (on some AMI
firmware they fault because they use memory already reclaimed): all.llm uses the ACPI reset
register, port 0xCF9, the 8042 controller or a triple fault. On an installed PC an exception
leads to an automatic reboot after 30 s, and slot A has a boot-attempt counter.

## Memory and CPUs

- Own page tables: all memory identity-mapped with 1 GiB/2 MiB pages, the framebuffer
  write-combining, MMIO uncached.
- `phys.rs` hands out large contiguous blocks of physical memory (model weights, KV caches,
  DMA buffers); `mem.rs` is the kernel heap, with size-class free lists for allocations up to
  2 KiB (freeing hundreds of thousands of small objects in random order used to take
  seconds with a plain linked-list allocator).
- `arch/smp.rs` starts the other cores with INIT-SIPI-SIPI (xAPIC or x2APIC) and gives each
  one its GDT, TSS and stack; parallel work runs the same function on every core, each on its
  own share.
  `arch/perf.rs` asks every core for maximum performance (HWP with EPP 0, the highest ratio,
  or P0 on AMD), because firmware sometimes leaves CPUs almost idle; at rest (no job for the
  GPU rest delay, `crate::riposo`) it lowers the preference (EPP 0x80, or the lowest P-state
  on AMD) and puts it back before the next job.
- CPU at rest (`riposo.rs`, `arch/apic.rs`): interrupts stay off in the whole kernel and are
  turned on only between `sti` and `hlt` in `apic::sleep_us`; the local APIC timer
  (TSC-deadline, or one-shot calibrated on the TSC) is the only source expected, other LVT
  sources are masked, spurious interrupts are ignored and any other vector gets its EOI and is
  counted (with more than 500 in a second the rest is turned off). The main loop waits 1 ms at
  a time after 50 ms without network frames or jobs, so a transfer never waits and a new
  request waits at most 1 ms. The package energy comes from RAPL (Intel from Sandy Bridge,
  AMD Zen), in `/api/stato` → `cpu_energia` and on the page. Measured: Ryzen 9 7950X3D
  39 W → 23 W (31 W with the main core at rest, 23 W adding the lowest P-state), Core
  i9-9900K 23.8 W → 15 W; HTTP latency +0.06 and +0.8 ms, LAN downloads at the same speed
  (297 and 263 MB/s), same tokens per second.
- System watchdog (`sorveglianza.rs`): with at least 4 CPUs the last one leaves the parallel
  pool and watches the main loop, which beats at every network poll. After 120 s without a
  beat (longer while a model loads or a GPU test step runs) it sends an NMI to the main CPU,
  which records RIP and the candidate return addresses on its stack and halts; the watchdog
  CPU writes the report on the screen and, if the stopped CPU holds neither the heap nor the
  disk, to the SSD archive, then reboots after 30 s. The next boot shows the report in the
  log and in `GET /api/sistema` (`ultimo_blocco`); `tools/simboli.py rapporto` turns it into
  functions and source lines (every `make` keeps the kernel and its PDB, with line tables, in
  `build/simboli/<GUID>/`). Between checks the core sleeps with MWAITX (AMD), TPAUSE (Intel)
  or, without both (Intel up to Comet Lake, virtual machines), `hlt` with its local APIC
  timer. Pauses over 20 s are logged; `POST /api/prova/blocco` stops the main loop on
  purpose.
- Boot mark (`vivo.rs`): a 4 KiB block in the SSD archive (two alternating copies with a
  sequence number and CRC) holds the boot time, the kernel, the last moment seen alive and the
  main-loop job, rewritten every 30 s and whenever the job changes (also from the network
  poll during a long chat). Every ordered reboot or shutdown (update, network request,
  exception, watchdog, test kernel timeout) writes its reason first. At the next boot a mark
  without a reason means the previous boot ended abruptly (CPU reset such as a triple fault,
  power, power button): the log says so with the last job, and `GET /api/sistema` has it
  in `avvio_precedente`.

## Network

- Local name (`net/mdns.rs`, RFC 6762): all.llm answers mDNS queries for `allm.local` with its
  IPv4 address, so clients do not depend on the address the router hands out; the HTTPS
  certificate already contains the name. Before using it, three probes 250 ms apart check
  that no other host has it; if one answers (a second all.llm on the same network) the PC
  takes `allm-xxxx.local` from the last digits of its MAC. Then two announcements, and the
  same steps again whenever the address changes. Legacy queries from a port other than 5353
  get a direct answer with the question echoed.
- Own polling drivers for Realtek RTL8125/8126/8127, Intel I225/I226 (advanced descriptors,
  internal PHY reset and autonegotiation restart) and Intel e1000/e1000e. With several cards
  the first one with a link within 6 s carries the traffic; the others stay on and can be
  checked with `GET /api/rete` and `POST /api/rete/prova` (an ARP probe to the gateway). The TCP receive
  window is limited to what the receive ring can hold (packets beyond it would be lost and
  smoltcp, without SACK, recovers poorly), but sized for the latency of the internet:
  4096 descriptors on the RTL8125 give 102 MB/s from Hugging Face.
- Network watchdog: when the primary card has received nothing for 15 s, all.llm asks the
  gateway for its MAC address (ARP); if nothing arrives within 3 s, or if the card refuses 20
  frames in a row, the card is reinitialized and its registers go to the log and to
  `GET /api/rete` (`principale`); if a reset does not help, the next one waits twice as long
  (up to 15 minutes). `POST /api/rete/prova-sorda` turns reception off on purpose.
- TCP/IP with smoltcp (`no_std`), DHCP, DNS, NTP (the firmware clock can be years off and
  TLS certificates need the right time): again every 24 hours, and every 10 minutes while
  no server answers, so a PC started without Internet gets the right time as soon as the
  network reaches out. The server certificate is renewed 30 days before it expires and when
  the clock moves outside its validity (`certificati::tick`).
- `net/http.rs` serves ports 80, 443 and 11434; on 443 and 11434 TLS is recognized from the
  first byte. Responses can be deferred (they wait for the inference engine) or streamed;
  each one is delivered to the right connection through a connection epoch. The HTTP handler
  runs with the network lock held: it never prints and only uses `try_lock`, so the web page
  keeps answering while the engine works.
- `net/tls.rs` uses rustls' unbuffered API, the only one available without `std`: encrypted
  bytes move between smoltcp's sockets and rustls without threads or blocking I/O. Randomness
  comes from RDSEED/RDRAND. The same code is the HTTPS client (`net/fetch.rs`: a state
  machine DNS → TCP → TLS → headers → body, with redirects and chunked encoding) and the
  HTTPS server with all.llm's own certificate authority (`net/certificati.rs`).
- `net/catalogo.rs` queries Hugging Face and the Ollama registry and estimates whether a
  model fits this machine (architecture, format, largest free memory block, VRAM) and how
  fast it will run (from the memory bandwidth measured at boot).

## Cluster

- `net/cluster.rs`: PCs with all.llm paired once (list in the archive, `impostazioni/cluster`).
  Pairing: PC A reads the authority of PC B over HTTPS without verifying it and asks B for a
  code, which B shows only on its own screen together with its authority's fingerprint; the
  administrator checks that A's page shows the same fingerprint and enters the code. A sends
  it to B trusting only that authority (`tls::pinned_config`, name `allm`, which every
  all.llm server certificate contains), together with its own authority and the key B will
  use to call it; B answers with the key A will use. Keys (`allmn-…`) are stored by the
  receiving side only as SHA-256; `accessi::identify` turns them into a node identity that
  may use only the model APIs and the cluster endpoints. Five wrong codes invalidate it.
- Every 5 s each PC asks the others for their loaded model and archive
  (`GET /api/cluster/nodo`). `route` picks the PC for a requested model: the one that has it
  loaded (this one first), then one that has it in its archive (this one first), else this
  PC as without a cluster. The request goes out with the node key and an `X-Allm-Inoltro`
  header (a forwarded request is never forwarded again); since the all.llm server closes the
  connection after every response, the answer bytes are passed to the client as they arrive
  (`fetch::Target::Relay`), streaming included; a client that goes away closes the forwarded
  request too. If the other PC does not answer before the first byte, the request is served
  locally. `/v1/models` and `/api/tags` add the other PCs' models. Removing a PC tells it to
  remove this one too. `make test-cluster` runs two QEMU machines with access configured on
  both.
- One model split by layers across several PCs (`Gpu::Remote` with its `Hop`s, `ai_parte.rs`).
  The first PC (the one that loads the model) asks every other PC how many layers fit in its
  GPUs with the common context (`POST /api/cluster/parte/prepara`: that PC reads only the file
  header, `Model::load_range` with an empty range gives tensors with shape and format but no
  data, and the real planners count the layers: `nvidia_llm::capacity`,
  `amdgpu_llm::capacity`, as a middle stage and as the last PC). `assign_layers` fills the
  NVIDIA GPUs first, then the AMD cards, in the order of the PCs, and gives what is left to the
  CPU of the first PC, which holds the whole file; the first PC and the last one get at least
  one layer, PCs left without layers are released. Each other PC then loads `first..end`
  (`POST /api/cluster/parte/carica`): it reads from the SSD only those layers
  (`model::skip_ranges_keep`, `ai_file::read_model_range`: a part with 27 layers of a 70B model
  reads 12.9 GiB of 39.6; a model split in several files is read piece by piece, with the
  number of layers from the first piece and the tied output decided from the headers of all
  pieces, and the other PC must have every piece with the same SHA-256, announced in `pezzi`
  by `GET /api/cluster/nodo`), its GPUs take the last layers of the range that fit, never before
  `first` (`MIN_FIRST` of the planners), AMD cards before the NVIDIA as in the mixed model, its
  CPU the layers between `first` and the GPUs with a KV cache for those only
  (`State::with_range`, `Model::forward_layers_in`, `forward_batch_range`: the same operations
  as the whole model, identical logits bit for bit, unit tests check every border and a split
  in three with partial reads). A middle PC returns the residual states after its last layer,
  the last PC the logits. On the first PC the middle stage is `ai::Mid`: AMD cards with the
  state left in system RAM (blocks included: `batch_states`) and/or the NVIDIA GPU with a list
  of launches without the output (`nvidia_llm::load_range`: the last launch adds the residual
  of the last layer, the copy engine brings the state of one token or of the block into system
  RAM; `forward_state`, `batch_states`). At load time it checks the NVIDIA state at the border
  against the CPU for one token. For each token or block it sends the residual states to the
  first other PC (`POST /api/cluster/parte/passo`, f32 in binary), passes its answer to the
  next one and gets the logits of the last token from the last one. The calls leave from the
  main loop and spin the network until the answer arrives (`cluster::call`). While it holds a
  part, a PC refuses other requests and its models are skipped by the routing; removing or
  changing the model on the first PC frees it (it also frees itself after 30 minutes without
  requests, or 5 minutes after a `prepara` without `carica`) and it reloads its own last
  model. The common context goes down if the CPU of the first PC cannot hold the KV cache of
  its layers. For models with sliding-window layers the KV reuse restarts only from a point
  within the last 2048 positions (the other PCs keep only a ring of those layers on their
  GPUs).
- Matrices in formats without AMD programs (Q5_K, which Q4_K_M files use for `attn_v` in half
  the layers, Q2_K, Q3_K, IQ4_XS, ...) go into the AMD VRAM as a Q8_0 copy (`Tensor::to_q8_0`,
  the same conversion the NVIDIA GPU uses for such embeddings).
- With the access open (no administrator, for example a test PC booted from the network) the
  pairing code also goes to the log and the network console; with the access configured it is
  shown only on the screen of that PC.

## Storage: installation, updates, model archive

`disco.rs` manages an internal disk dedicated to all.llm: GPT with an EFI partition (base
kernel), an "all.llm system" partition (a header, two 32 MiB kernel slots, the GPU firmware)
and an "all.llm data" partition (the model archive). The NVMe driver works by polling with
up to 32 commands in flight.

- **Installation** (before `ExitBootServices`, with the firmware's Block I/O): starts when
  the stick contains `\allm\installa`; connects all firmware drivers (fast boot may leave the
  NVMe disconnected), lists the disks, asks for confirmation on the keyboard, copies and
  verifies the EFI partition, writes the GPT and a `Boot####` entry at the top of
  `BootOrder`.
- **Updates**: `POST /api/sistema/aggiorna` signed with HMAC-SHA256 over the slot, the
  version, the SHA-256 of the kernel and a one-time nonce. all.llm downloads the kernel,
  verifies it, writes it, reads it back and reboots. A test kernel boots once: if it hangs,
  the next reboot starts the stable one. With `"posto":"base"` the kernel replaces the base
  kernel in the EFI partition (`fat32.rs`: data in free clusters, then the FAT chain, then
  the directory entry in a single write, then the old clusters freed); `make test-ssd`
  reads the result back with mtools and checks the partition with `fsck.fat`.
- **Model archive**: two copies of a 64 KiB table at the start of the data partition (the
  intact one with the highest sequence number wins, every change writes the other), files
  from 1 MiB on, contiguous and 1 MiB aligned, entered in the table only when complete and
  verified. Downloads of `.gguf` files go straight to the SSD through 4 MiB DMA buffers.
  Their space enters the table at once under a hidden placeholder name (hidden for older
  kernels too), followed by two alternating copies of a resume point rewritten every
  256 MiB once the data is flushed: address, name, expected SHA-256, size, bytes written,
  the SHA-256 state at that point and the remaining parts of a split model
  (`net/ripresa.rs`). After a reboot the download continues from there with an HTTP `Range`
  request; when it completes the real file replaces the placeholder. A download cut by the
  network (connection closed, silent server, 5xx) retries from the original address (Hugging
  Face's signed redirects expire) with `Range` from the byte it reached, with waits growing
  from 5 to 60 s, up to ten attempts in a row without progress; a server that answers 200
  instead of 206 is read from the start and the bytes already received are skipped.
  `POST /api/scarica/annulla` (the page's Cancel button) stops it and frees the space.
  Loading reads the file into RAM in 64 MiB pieces while the network keeps running. Qwen4's
  n-gram embedding table (13 GiB) stays on the SSD: the 16 rows a token needs are read with
  one NVMe command each, all in flight together.

## Inference engine

- `llm/src/gguf.rs` reads GGUF files (also split into several files, and with tensors left
  on disk); `quant.rs` and `kquant.rs` implement the formats with the same integer math as
  llama.cpp (activations quantized to Q8_K or Q8_0); `model.rs` is the dense transformer
  (Llama, Qwen2/2.5/3, Muse-Glimmer); `qwen4.rs` is Qwen4-35B-A3B;
  `visione.rs` and `immagine.rs` are the vision encoders and the PNG/JPEG decoders;
  `strumenti.rs` renders tool calls and parses them back from the model output, for each
  model's chat format; `tokenizer.rs` is a byte-level BPE identical to llama.cpp's.
- On the CPU the prompt is processed in blocks of 32 tokens (`Model::forward_batch`): every
  weight row is read from memory once per block and multiplied by all the tokens
  (`quant::matmul_tokens`), and only the last token gets logits. The dot products decode a
  weight block once for 4 tokens (AVX2, or AVX-512 with VNNI: `vpdpwssd` applies the
  sub-block scales and sums in one instruction, `vpdpbusd` for Q8_0); attention converts K
  and V from f16 with F16C, once for all the query heads that share a KV head. Each token
  follows the same arithmetic whatever the block, so blocks and one token at a time give
  bit-identical logits (checked by the tests and by `allm-cli --blocchi`). At boot the
  AVX-512 products are checked against the scalar ones; if they differ, AVX2 is used. In
  models split with a GPU the CPU layers run in blocks and the GPU layers continue in blocks
  from the residual states (`forward_batch_x`); the GPU works on block b while the CPU
  computes block b + 1 (`ai::split_prompt`). With several AMD cards the main CPU, at the end
  of its share of every parallel step of its own computation, checks the card at work (one
  VRAM read) and starts the next one as soon as it has finished (`smp::IDLE_HOOK`, the
  "relay"): the card rings stay the usual ones. qwen3:32b on two RX 580 with 21 layers on an
  i9-9900K: 1913 tokens in 85 s, 104 with only the first card overlapping, 120 without
  overlap. A GPU-side chain (the next card waiting with WAIT_REG_MEM on a signal in system
  RAM) was tried and dropped: with NC memory the wait reads the word once into the L2 and
  never sees the other card's write, and in UC the first card later stopped halfway through
  its last commands.
- `kernel/src/ai.rs` connects the engine to the APIs: it chooses where the model runs
  (NVIDIA GPU, then AMD GPU, otherwise CPU; layers split with the CPU or between vendors
  when the model does not fit), plans the context size against the free VRAM, and keeps
  the KV cache between requests. Every processed position is remembered by its token (or by
  the hash of an image); a new request resumes from the first position that differs. With
  sliding-window layers the rings are copied to system RAM at the end of every prompt, so
  that a rewritten previous answer does not force a full recomputation; short side
  questions (titles, commit messages) save and restore the positions they overwrite. A
  conversation that is left moves to system RAM and comes back when its client resumes.
- `kernel/src/ai_cache.rs` saves the KV cache of the conversation on the SSD, in a hidden
  archive file per model (`cache/<model file>.kv`, as large as the cache for the whole
  context). After every answer only the new positions and the rings are written, then the
  header (two copies with a sequence number: a restart halfway leaves the previous save
  valid). When a request continues the saved conversation much further than what is in
  memory (after a restart memory is empty), the positions are read back instead of being
  recomputed. Conversations shorter than 2048 tokens are not saved; a different, shorter
  conversation replaces the saved one only after it has been unused for 10 minutes. The
  save is tied to the model file, the cache layout and the GPU programs: if any of them
  changes, it is ignored.

## NVIDIA driver

all.llm does not use NVIDIA's kernel driver or CUDA, but it does use NVIDIA's signed GSP-RM
firmware (the one distributed in linux-firmware): "no vendor drivers" means no Linux or
CUDA drivers, not no firmware.

- **GSP-RM boot** (`nvidia_gsp.rs`, `nvidia_fwsec.rs`). On Blackwell (RTX 50) the FSP starts
  the GSP: all.llm prepares the bootloader, the GSP-RM ELF image (radix3 tables), its
  signature, the LibOS arguments and the message queues in system RAM, then sends the FSP a
  "COT" message with the signed GSP-FMC image. On Ada (RTX 40, and Turing/Ampere by the same
  path) all.llm runs FWSEC-FRTS from the VBIOS on the GSP falcon, starts the GSP in RISC-V
  mode and the booter on the SEC2 falcon, computes the VRAM layout itself, and answers the
  GSP's sequencer requests (falcon resets, start, halt waits). In both cases GSP-RM answers
  with INIT_DONE. On Ada GSP-RM can be unloaded in order (FWSEC-SB, booter_unload) and started
  again without rebooting the PC.
- **RPC**: after the boot all.llm plays the part that Linux's "Kernel RM" plays: synchronous
  RPCs in the same queues (static information, RM object allocation, controls), with
  continuation records for messages larger than 64 KiB.
- **Memory** (`nvidia_mem.rs`): a VRAM allocator over the usable region reported by GSP-RM,
  and fixed virtual addresses (all VRAM at `VA_VRAM` with 2 MiB pages, system RAM at
  `VA_SYS` with 4 KiB pages mapped on demand), MMU v2 page tables on Ada and v3 on Blackwell.
  When an entry changes after the GPU has worked, the TLB is invalidated before the next
  job.
- **Channels** (`nvidia_canale.rs`): a GPFIFO channel with a pushbuffer ring, the compute
  class on subchannel 1 and a copy engine on subchannel 4 (45 GB/s from RAM to VRAM); the
  context buffers GSP-RM asks for are allocated, mapped and promoted by all.llm. Jobs end with
  a semaphore carrying their sequence number.
- **Power and sensors** (`nvidia_potenza.rs`): on laptops the GPU stays in P4 until someone
  raises the Dynamic Boost power limit (Linux's `nvidia-powerd` does it): all.llm sends the
  same control, 80 W at rest and 150 W as soon as a job arrives. At channel setup all.llm asks
  GSP-RM for maximum performance (`PERF_BOOST` to max with no end, as an open CUDA context
  does): without work the GPU would stay in P0 at the highest clocks (RTX 4090: 47 W).
  **At rest** (`crate::riposo`, same delay as the AMD cards) the boost is cleared and GSP-RM
  takes the GPU down to P8 by itself (RTX 4090: 4.1 W, 210 MHz graphics, 405 MHz memory;
  laptop RTX 5080: 6.8 W); the next job (`Gpu::submit_raw`) sets it again in 8 ms. Sensors
  (power, temperature, P-state, clocks) come from a page of system RAM that GSP-RM refreshes
  every 500 ms.
- **Several NVIDIA cards**: the driver works on the first card of a supported family
  (Turing or newer); older cards are only listed.

## Inference on NVIDIA GPUs

- GPU programs are written in GLSL (`kernel/src/gpu/nvidia/*.comp`) and compiled on the
  development PC to SASS with NAK, Mesa's open-source compiler (`tools/nak-compila.sh`):
  the result is the code (`.bin`) and a reference QMD (`.qmd`) that all.llm completes with
  addresses and grid at launch. Programs for Ada are in `gpu/nvidia/sm89/`, for Blackwell in
  `gpu/nvidia/`.
- Weights go into VRAM through the copy engine, in a layout suited to each program (Q8_0
  reordered, Q6_K/Q2_K/Q3_K blocks padded to multiples of 16 bytes, Q4_K and F16 as in the
  file). The launch list of one token (each launch with its QMD and its constant buffer,
  barriers between dependent launches) is built once at load time; per token the CPU only
  writes the position and the token. Products in the K formats quantize activations to
  Q8_K and use the same integer dot products as the CPU.
- Prompts are processed in blocks (64 tokens for dense models: weights are read once per
  block) with a second launch list: products with tensor cores (Vulkan cooperative matrices
  compiled by NAK into int8 and f16 MMA instructions; Q6_K on int8 MMA with k = 16),
  attention in FlashAttention-2 style, columns split across workgroups when a matrix has few
  rows. With the 8-bit cache Q·Kᵀ runs on int8 MMA (Q quantized with one scale every 32
  values, like K) and the query groups that read the same K and V positions are launched
  next to each other, so K and V come from L2 for all but the first.
- Long contexts: 8-bit KV cache (int8 with one f32 scale every 32 values), ring buffers for
  sliding-window layers (the window plus 2048 spare positions, so a request can resume from
  the cache even if the client rewrote the last ~2000 tokens of the previous one, as agent
  clients do after a tool call), partial attention results in a fixed number of slots per head so
  that their size does not grow with the context: Muse-Glimmer runs at 1 048 576 tokens on
  24 GB. When generating deep into a long context, layers without a window switch (from
  4096 positions) to an attention program with one workgroup per KV head: the 16 query
  heads that share it read K and V once instead of 16 times, and they are the 16 rows of the
  tensor-core matrices (Q·Kᵀ and P·V), so the program runs at about the VRAM bandwidth
  (Muse-Glimmer at 524 288 positions: 37.7 tokens/s instead of 17.6).
- Qwen4-35B-A3B (`nvidia_qwen4.rs`, `gpu/nvidia/qwen4.comp`): about 750 launches per token
  for hyper-connections, Gated DeltaNet, sparse attention with the indexer and MoE. Prompts
  go in 128-token blocks built from launch prototypes (replicated per token or launched once
  for the whole block): the experts chosen by the tokens of a block are grouped so that
  each expert's weights are read once per block; DeltaNet's recurrence runs four
  workgroups per head with the state in registers.

## AMD driver (Polaris)

`amdgpu.rs` follows Linux's amdgpu step by step (register offsets come from its MIT-licensed
headers):

1. before `ExitBootServices`: VBIOS and BAR sizes from the firmware's PCI services;
2. `smc`: the SMC firmware is loaded into its SRAM and started (in protected mode the SMC
   verifies the firmware signature);
3. `carica`: RLC, CP (CE/PFP/ME/MEC) and SDMA firmware copied to VRAM and loaded by the SMC;
4. `calcolo`: compute queue programmed directly (CP_HQD_* registers), PM4 command ring in
   VRAM.

`atom.rs` interprets the VBIOS ATOM command tables, like Linux's atom.c: it reads the
PowerPlay table, computes EVV voltages and runs SetVoltage, SetEngineClock and
SetMemoryClock to bring the clocks to their highest level; it also runs ASIC_Init to start
a second card that the firmware left uninitialized. Without the SMC's power management the
fan would stay at the VBIOS value: the driver drives it every second with the manufacturer's
curve and drops the engine clock above 90 °C (to the lowest level that still gives the voltage
the memory needs at its working clock). **At rest** (`crate::riposo`: after 1 minute without
jobs by default, chosen on the page and saved on the SSD) engine and memory of every card go
to the lowest PowerPlay level (300 MHz, 750 mV on the RX 580: memory first, because at
2000 MHz it needs a higher voltage), and the first job (`ring_start`) brings them back in about
6 ms for two cards; the model stays in the VRAM (20 rest/wake cycles, same greedy answer as a
fresh load). At rest the two RX 580 of the test PC went from 65 and 49 °C to 43 and 28 °C, and the whole
PC (i9-9900K, two RX 580) from 260 W to 88-90 W at the wall, CPU rest included. The SMC does
not report the power without its power management (`consumo` step: 0 W).

The inference programs are written in OpenCL C (`kernel/src/gpu/inferenza.cl`) and compiled
with LLVM's AMDGPU backend; GPU addresses map to physical RAM through the memory
controller's AGP aperture. The GPU does not snoop CPU caches, so the CPU writes back caches
before the GPU reads and invalidates lines before reading what the GPU wrote. A model is
split by layers across cards (and with an NVIDIA card or the CPU when it does not fit).

Generation runs one token per indirect buffer; the prompt runs in blocks of 32 tokens with a
second indirect buffer (`amdgpu_llm.rs`, programs `*_b`). Block buffers are laid out by
dimension (value i of token t at i · 32 + t) so that one scalar load brings 16 tokens. In
`matmul_*_b` each thread owns one weight row and all 32 tokens: weights are unpacked once
into registers and used for every token, the tokens' inputs come from the scalar cache, and
the 4 (or 8, for small matrices, Q8_0 and F16) waves of a group split the columns and sum in
LDS. Q4_K reaches about 3.5 TFLOPS on an RX 580 (step `matmul-b`). `attn_b_gN` runs one
group per KV head and token with the N query heads together, 256-position chunks with an
online softmax. The KV cache is stored per KV head (position-major within a head): with one
2048-byte row per position all reads of a head landed on the same memory channel, and
attention deep in the context was about four times slower (step `attn-b`). A model split
with the CPU gets its residual states from the CPU's own block pass.

Generation uses the same attention code per KV head (`attn_gqa_gN`): K and V are read once
for all the query heads of a KV head, and each KV head has 32 groups that take every 32nd
256-position chunk with an online softmax; `attn_combine_s` merges them. For the same reason
as the KV cache, weight rows whose length is a power of two (or close to one) are padded when
they are uploaded: 64 bytes for Q8_0 and Q6_K, 16 for F16 (block products: F16 1.16 → 2.52
TFLOPS, Q6_K 1.78 → 2.22, Q8_0 1.88 → 2.08; the row stride is a kernel argument).

## Security

- Secure Boot (`secureboot.rs`): each user signs `allm.efi` (Authenticode, with `sbsign`) with
  a key of their own and adds its certificate to the firmware's `db`; there is no shared
  key. The base kernel starts the slot kernels with `LoadImage`, which the firmware verifies
  too: the call gets a device path (EDK2 refuses a missing one with Secure Boot on). With
  Secure Boot on, updates are accepted only if their signing certificate (read from the
  PKCS#7 in the PE certificate table) equals the one of the base kernel, so a kernel the
  firmware would refuse is never written. `make test-ssd` runs under Secure Boot with a
  throwaway key: OVMF with the Microsoft keys plus the test certificate (virt-firmware); an
  unsigned stick does not boot and an unsigned update is refused.

- Everything runs in ring 0 and the drivers use DMA. The code is Rust with `unsafe` confined
  to drivers and hardware access.
- IOMMU (`iommu/`): AMD-Vi from the IVRS table (`amd.rs`) or Intel VT-d from the DMAR table
  (`intel.rs`), enabled after the disks, because the mode is a setting in the SSD archive. In
  the default `protetto` mode devices without a driver are blocked (AMD-Vi: an entry without
  permissions and with an empty page table; VT-d: no context entry), so every access is a
  logged fault; GPUs, network cards with a driver, NVMe controllers (and on AMD-Vi the
  interrupt sources of the IVRS) get page tables that map all RAM (and the framebuffer) one to one, with
  1 GiB and 2 MiB pages where possible. Exceptions at 4 KiB: the read-only sections of the
  kernel image (code and constants: GPUs read the programs embedded in it) are read-only, the
  CPU page tables (found by walking CR3) and the IOMMU's own memory are not mapped. Event log
  read by the main loop; `POST /api/iommu/prova` has an SSD read a block into a read-only
  page and checks that the write was dropped and logged (only the all.llm SSD or an empty one,
  never a disk with partitions). The page-table builder is shared: AMD v1 and Intel
  second-level entries differ only in their bits. VT-d runs in legacy mode with register-based
  invalidation; units dedicated to the integrated graphics stay off (the console framebuffer
  is in its stolen memory); RMRR regions stay mapped; tables are flushed from the CPU caches
  when the unit does not snoop them. Firmware that keeps VT-d on during boot (HP) is handled:
  translation is turned off after ExitBootServices and turned on again with all.llm's tables.
  Inside virtual machines AMD-Vi uses only 4 KiB pages: QEMU 10.2 translates large AMD-Vi
  pages with a 4 KiB mask.
- Until an administrator is configured all.llm is open to the local network, as before.
  After that, plain HTTP serves only the CA certificate, the manual and signed update
  requests; everything else needs HTTPS and a session or an API key. The first
  administrator needs a code shown only on the local screen. Passwords use PBKDF2-HMAC-
  SHA256; API keys are stored as SHA-256; Ollama clients sign requests with ed25519.
- Kernel updates and the developer tools' key requests are signed with a key created on the
  development PC and written to the installation stick.
- Apps written by the AI never run as native code: they run in the browser, in a sandboxed
  iframe without network access, and reach all.llm only through `postMessage`.
- Programs written by the AI never run as native code either: they are WebAssembly modules
  run by the wasmi interpreter inside the kernel. They can import only the `allm` module
  (`log`, `now`, `chat`, `get`, `set`, `result`); every run has a compute budget (fuel,
  about 300 million instructions), 16 MiB of memory, at most 8 model questions and 1 MiB of
  saved data. Memory accesses are checked by the interpreter, so a program cannot touch
  anything outside its own linear memory.
