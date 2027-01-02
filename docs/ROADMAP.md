# Roadmap

**English** · [Italiano](ROADMAP.it.md)

The project moves in phases. Every phase ends with something that can be tried, first in
QEMU (automatically, also in the CI) and then on real hardware. The order follows the choice
made at the start: first a complete system on the CPU with network and web interface, then
the GPUs.

Legend: ✅ done · 🔨 in progress · ⏳ to do

## Phase 0 — Boot and hardware detection ✅

- ✅ UEFI application in Rust `no_std` with hardware floating point (custom target).
- ✅ Graphical console (GOP, Terminus font, status bar) and serial console; boot log saved to
  the boot drive and readable over the network (`/api/registro`).
- ✅ CPU detection (CPUID, SSE/AVX/AVX-512, TSC), UEFI memory map, ACPI (MADT, MCFG, FADT,
  DMAR), PCI Express enumeration with NVIDIA/AMD GPUs, network cards, NVMe and USB.
- ✅ `ExitBootServices` with own GDT/TSS/IDT and exception handling; reboot through ACPI,
  0xCF9, 8042 or triple fault (never the UEFI service after leaving the firmware).
- ✅ Automatic QEMU test and GitHub CI; test mode with automatic return; remote test over
  SSH on a PC that runs Linux, without a USB stick.
- ✅ Real hardware: HP OMEN MAX 16 laptop (Core Ultra 9 275HX, INSYDE firmware), MSI Z97 and
  ASUS Maximus XI Hero desktop boards (AMI firmware).

## Phase 1 — Kernel foundations ✅

- ✅ Own page tables (1 GiB/2 MiB pages, write-combining framebuffer, uncached MMIO) and a
  physical page allocator for large contiguous blocks; kernel heap with size-class free
  lists.
- ✅ All CPU cores started (INIT-SIPI-SIPI, xAPIC/x2APIC), parallel work with low-power
  MWAIT waits, P/E core detection, maximum performance requested on every core (HWP/EPP,
  P-states). Laptop: 24/24 CPUs, 660 GFLOPS, 80.5 GB/s of memory bandwidth.
- ✅ Network console (UDP) and full boot log over the network.
- ✅ ACPI power off (S5) and reboot from the web page.
- ✅ HTTPS server (TLS 1.2/1.3 with rustls) with its own certificate authority (ECDSA
  P-256, stored on the SSD) and a server certificate re-issued at every boot.
- ✅ Secure access: administrator and users (PBKDF2-HMAC-SHA256), first administrator
  created with a code shown only on the local screen, sessions, per-user API keys, Ollama
  client keys (ed25519 signatures), user/administrator permissions.
- ✅ RAM test on all free memory with every CPU, while the network keeps being served.
- ⏳ Interrupt-driven I/O (today drivers poll), keyboard and a local shell.
- ✅ IOMMU protection for device DMA, AMD-Vi and Intel VT-d: devices without a driver blocked,
  kernel code read-only and page tables unreachable for the others, event log, self-test.

## Phase 2 — Inference on the CPU ✅

- ✅ GGUF reader (also split files and tensors left on disk), byte-level BPE tokenizer
  identical to llama.cpp's for Qwen, Llama 3, Qwen4 and Muse-Glimmer.
- ✅ Formats: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q4_0/Q4_1/Q5_0/Q5_1, F16,
  BF16, F32 with Q8_K/Q8_0 activations as in llama.cpp, AVX2 kernels on all cores.
- ✅ Architectures: Llama 3.x, Qwen2/Qwen2.5 (with Q/K/V biases), Qwen3, Qwen4-35B-A3B
  (four-stream hyper-connections, Gated DeltaNet, sparse attention with an indexer, MoE with
  256 experts, per-layer n-gram embeddings read from the SSD), Muse-Glimmer 1.5 (sliding
  window, attention gate, logit softcap).
- ✅ Images: PNG and JPEG decoders written from scratch (pixels identical to PIL), vision
  encoders of Qwen4 and Muse-Glimmer from their mmproj files.
- ✅ Tool calling and reasoning in each model's native chat format (Hermes, Qwen4 XML,
  Muse-Glimmer recipients, Llama 3.1).
- ✅ Correctness checked against llama.cpp (same tokens, same greedy text, perplexity within
  0.5 %).
- ✅ Prompt processing in blocks on the CPU with AVX-512 VNNI kernels (Ryzen 9 7950X3D,
  Qwen3-8B: from 8.6 to 97 tokens/s on 632 tokens), also for the CPU layers of models split
  with the GPU (qwen3:32b with 24 layers on the CPU: from 5.1 to 57 tokens/s).
- ⏳ AVX-VNNI (Intel without AVX-512), prompt processing in blocks for Qwen4 on the CPU.
- ⏳ More architectures (Gemma, Mistral, Phi) and SentencePiece tokenizers.

## Phase 3 — Network and web interface ✅

- ✅ Drivers for Realtek RTL8125/8126/8127 and Intel e1000/e1000e; TCP/IP (smoltcp), DHCP,
  DNS, NTP; receive window sized to the NIC ring (laptop: 102 MB/s from Hugging Face,
  266 MB/s on the LAN).
- ✅ OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) and
  Ollama-compatible API (port 11434), streamed and not, with tools, images, reasoning and
  token usage; tested with OpenCode, Codex CLI, Aider and the ollama client.
- ✅ Web interface: chat, model catalog, downloads, model loading, system and GPU status,
  accounts, apps; a manual for setting up other computers (`/manuale`).
- ✅ KV cache reused between requests (also when agents rewrite earlier turns or ask side
  questions) and several conversations at once, with the idle ones in system RAM; the long
  conversation is also saved on the SSD and read back after a restart.
- ✅ `allm.local` name (mDNS), with `allm-xxxx.local` for a second all.llm on the same network.
- ✅ Intel I225/I226 (2.5 GbE, line rate on the LAN); the first card with a link carries the
  traffic, the others stay on for tests (`/api/rete`).
- ⏳ More network drivers (Intel I210/I211, Realtek r8169, virtio-net).
- ✅ Web interface and manual in English and Italian (language selector or the browser's
  language; texts produced by the kernel carry an English variant in "_en" fields).

## Phase 4 — Model archive and downloads ✅

- ✅ HTTPS client with certificate verification (Mozilla roots), redirects and chunked
  encoding; downloads from Hugging Face, the Ollama registry or any address, verified with
  SHA-256 while downloading.
- ✅ Catalog with a compatibility check for this machine (architecture, format, free
  memory and VRAM) and an estimated speed.
- ✅ Model archive on the SSD's data partition (two copies of the table, files written only
  when complete and verified); models split in several files; the last loaded model
  reloads by itself at boot.
- ✅ SSD installation with two kernel slots, signed updates over the network and automatic
  fallback to the good kernel.
- ✅ Resuming interrupted downloads (after a network failure and after a reboot).
- ⏳ USB mass storage after boot.

## Phase 5 — NVIDIA GPUs ✅

- ✅ GSP-RM boot without NVIDIA's driver: through the FSP on Blackwell (RTX 50) and through
  FWSEC and the booter on Ada (RTX 40), with the GSP sequencer, RPC queues and large RPCs.
- ✅ GPU memory allocator, page tables (MMU v2 and v3), TLB invalidation, compute and copy
  channels (45 GB/s from RAM to VRAM), power limit (Dynamic Boost on laptops) and sensors.
- ✅ Inference engine with GLSL programs compiled by Mesa's NAK: all formats, 8-bit KV cache,
  ring buffers for sliding-window layers, contexts up to 1 048 576 tokens, models split
  between GPU and CPU.
- ✅ Prompt processing in blocks with tensor cores (int8 and f16 cooperative matrices,
  FlashAttention-2 style attention): Muse-Glimmer 907 tokens/s, Qwen3-8B 993 tokens/s.
- ✅ Qwen4-35B-A3B engine: one launch list per token, 128-token prompt blocks, experts
  grouped by expert so that each one is read once per block: 1899 tokens/s on 13 000
  tokens of varied text, 110 tokens/s generation.
- ✅ Vision encoders on the GPU (Qwen4: 300 image tokens in 137 ms).
- ✅ GSP-RM restart without rebooting the PC on Ada (1.5 s); firmware on the SSD so that the
  GPU is ready by itself at boot.
- ✅ Several NVIDIA cards in one PC: the driver uses the first supported one, older ones are
  only listed.
- ⏳ Tests on Turing and Ampere; GSP restart on Blackwell; F16 with tensor cores; several
  NVIDIA GPUs working together.

## Phase 6 — AMD GPUs ✅ (Polaris)

- ✅ Driver for Polaris (RX 470/480/570/580) built step by step like Linux's amdgpu: SMC
  firmware, engine firmware through the SMC, compute queue, ATOM interpreter for the VBIOS
  tables, clocks to the maximum level, fan control with thermal protection, cold boot of a
  second card that the firmware did not initialize.
- ✅ Inference engine with OpenCL C programs compiled by LLVM: Q4_K, Q6_K, Q8_0, F16, models
  split between GPU and CPU, several cards together. RX 580: Qwen3-8B 28.5 tokens/s.
- ✅ Prompt in blocks of 32 tokens (weights read once per block, attention per KV head, KV
  cache stored per head): Qwen3-8B on two RX 580 177 tokens/s on 512 tokens instead of 27.
- ✅ Generation attention per KV head and padded weight rows: Qwen3-8B 13.7 tokens/s at
  38 758 tokens deep (4.7 before).
- ✅ Models split with the CPU: CPU and GPU work on different prompt blocks at the same time
  (qwen3:32b on two RX 580, 1913 tokens in 104 s instead of 120).
- ✅ In models split with the CPU every AMD card works while the CPU computes the next block
  (the CPU starts each card as soon as the previous one finishes): qwen3:32b on two RX 580,
  1913 tokens in 85 s.
- ⏳ Newer AMD generations (Vega, RDNA), fewer barriers and fused products, dynamic power
  management with the SMC.

## Phase 7 — Several GPUs 🔨

- ✅ Model split by layers across several AMD cards and between AMD cards, an NVIDIA card and
  the CPU (test with the RTX 4090 limited to 40 layers of qwen3:32b: 9.1 tokens/s with an
  RX 580 taking 22 layers, 2.1 with the CPU alone taking them).
- ⏳ Several NVIDIA GPUs together; tensor parallelism with PCIe peer-to-peer transfers.
- ✅ Cluster of PCs, first step: pairing with a code and a fingerprint check, and routing of
  model requests to the PC that has the model, from any PC of the cluster.
- ✅ One model split by layers across several PCs of the cluster (residual state over the
  network): borders from the GPU capacity of every PC (NVIDIA first, then AMD, the rest on the
  CPU of the first PC), each PC reads from its SSD only its layers, AMD and NVIDIA together
  in the same PC, models split in several files (as Hugging Face stores those over 50 GB).
  Llama 3.3 70B on three PCs (RTX 4090, RX 580, laptop RTX 5080): 8.6 tokens/s.
- ⏳ A persistent connection between the PCs (today about 15 ms per hop for a new HTTPS
  connection), the parts of the other PCs loaded in parallel, the first PC reading only its
  layers too (today it needs RAM for the whole file), and Qwen4. AMD and NVIDIA in the same PC are
  not yet tested on hardware (no test PC has both right now).

## Phase 8 — Apps written by the AI ✅

- ✅ An app is an HTML page (CSS and JavaScript included) written by the loaded model from
  a description, and changed by asking the model (with undo). All apps live in one file of
  the SSD archive.
- ✅ Isolation by the browser: iframe sandbox without `allow-same-origin` and a CSP without
  network access; the app talks to the page only through `postMessage` (`allm.chat`,
  `allm.storage`, `allm.info`).
- ✅ Apps can also be created by agents (`POST /api/app`).
- ✅ Programs that run inside the system without a browser: the model writes them in
  WebAssembly text format from a description (the assembler error goes back to it, up to
  three attempts), all.llm assembles them (`llm/src/wat.rs`) and runs them with wasmi, on
  request, every N minutes or every day at a set time; they see only `allm.chat`, their
  own data, the time, a log and a result. Programs written elsewhere can be uploaded
  (`POST /api/programmi/codice`).

## Cross-cutting

- ✅ IOMMU (AMD-Vi and Intel VT-d), signed boot (Secure Boot with a key of your own), automatic
  renewal of the server certificate.
- ⏳ ARM64 port (UEFI aarch64).
- ⏳ Tests on more hardware (Ryzen 9 5950X desktop, other GPUs and network cards).
