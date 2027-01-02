# all.llm

**English** · [Italiano](README.it.md)

**Beyond Linux. Beyond CUDA. Beyond the operating system.**

all.llm is an AI inference system that boots straight from the motherboard's UEFI
firmware: no Linux, no Windows, no CUDA, no vendor drivers, no libc. The PC powers on,
loads all.llm from a USB stick or from its own internal SSD, and from then on the CPU,
memory, disks, network cards and GPUs are driven only by all.llm. Other devices on the
network talk to it through **OpenAI- and Ollama-compatible APIs** and a built-in web
interface.

all.llm is an independent project written from scratch in Rust (`no_std`): it runs
language models directly on the hardware, without an operating system, with its own
drivers kept separate from the rest of the system, so that it can support a wide range of
hardware:

- any x86-64 PC with UEFI, NVIDIA **and** AMD GPUs, and the CPU as a fallback;
- models too large for one GPU split across GPUs of different vendors and the CPU;
- access from the network with the APIs that existing clients already speak;
- models downloaded from Hugging Face, the Ollama registry or the local network;
- one web interface for chat and configuration;
- apps and programs written by the AI that run inside the system.

> **Status (December 2026).** Everything below runs on real hardware and is measured,
> not estimated. The project is young and developed by one person with AI assistance;
> expect rough edges (see [Limitations](#limitations)). The web interface and its manual
> are in English and Italian; the boot messages are in Italian.

## What it does

| Area | Details |
|---|---|
| **Boot** | UEFI application (`BOOTX64.EFI`) from a USB stick or installed on an internal NVMe SSD with two kernel slots (stable and test) and automatic fallback. After `ExitBootServices` it runs alone on all CPU cores with its own page tables, GDT/IDT and drivers. |
| **NVIDIA GPUs** | Its own driver: it boots NVIDIA's signed GSP-RM firmware (the public one from linux-firmware, version 570.144) and does the rest itself: GPU memory and page tables, compute and copy channels, power limit and sensors. GPU programs are written in GLSL and compiled offline to SASS with NAK, Mesa's open-source compiler; tensor cores (int8 and f16) are used for prompt processing. |
| **AMD GPUs** | Its own driver for Polaris (RX 470/480/570/580): it starts the SMC with AMD's firmware, loads the compute engines, raises the clocks with the VBIOS tables (it contains an ATOM interpreter) and drives the fan. Programs are written in OpenCL C and compiled offline with LLVM. Several AMD cards can be used together. |
| **CPU** | Inference with AVX2 (and AVX-512 where available) on all cores; also used for the layers that do not fit in VRAM. |
| **Models** | GGUF files. Architectures: Llama 3.x, Qwen2/Qwen2.5, Qwen3, Qwen4-35B-A3B (MoE with Gated DeltaNet and sparse attention), Muse-Glimmer 1.5. Images for Qwen4 and Muse-Glimmer through their vision modules (mmproj). Tool calling and reasoning in the native format of each model. |
| **Formats** | CPU: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, F16, BF16, F32. NVIDIA GPU: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, F16. AMD GPU: Q4_K, Q6_K, Q8_0, F16. |
| **Long context** | 8-bit KV cache and ring buffers for sliding-window layers: Muse-Glimmer runs with its full native context of 1 048 576 tokens on an RTX 4090. |
| **Network** | Own drivers for Realtek RTL8125/8126/8127 (2.5/5 GbE), Intel I225/I226 (2.5 GbE) and Intel e1000/e1000e (82540/82545/82574); with several cards the first one with a link carries the traffic; TCP/IP with [smoltcp](https://github.com/smoltcp-rs/smoltcp), DHCP, DNS, NTP, the name `allm.local` on the local network (mDNS); HTTP and HTTPS client (TLS 1.2/1.3 with [rustls](https://github.com/rustls/rustls)) for model downloads. |
| **APIs** | OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/responses` (streaming, tools, images, reasoning, usage). Ollama on port 11434: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`. |
| **Web interface** | In English or Italian (language selector, or the browser's language). Chat with streamed answers and images, model catalog from Hugging Face and the Ollama registry with a compatibility and speed estimate for this machine, downloads to the SSD, model loading with a chosen context size, system status (CPU, RAM, GPUs with VRAM, temperature, power, clocks), user accounts and API keys, apps. |
| **Model archive** | Downloaded models are stored on the internal SSD (verified with SHA-256) and the last loaded model reloads by itself at boot. An interrupted download resumes where it stopped, both after a network failure and after a reboot. Qwen4's 13 GiB n-gram table stays on the SSD and is read row by row with NVMe. |
| **Conversations** | The KV cache is reused between requests, so only new tokens are processed, also when agents rewrite earlier turns or ask side questions (titles, commit messages). Several conversations can be active together: the idle ones move to system RAM and come back when their client resumes. The long conversation is also saved on the SSD after every answer, so after a restart it is read back in seconds instead of being processed again. |
| **Cluster** | Several PCs with all.llm work as one: after a one-time pairing (a code on the other PC's screen, fingerprint checked by eye), any of them lists the models of all and sends each request to the PC that has that model, streaming included. |
| **Security** | HTTPS with its own certificate authority, user accounts (PBKDF2 passwords, secure session cookies), per-user API keys, Ollama client keys (ed25519 signatures), signed kernel updates. The IOMMU (AMD-Vi or Intel VT-d) is enabled: devices without a driver cannot do DMA, and the devices all.llm uses see RAM through page tables that keep kernel code read-only and the page tables out of reach (`GET /api/iommu`, mode `protetto`/`passthrough`/`spento` with `POST /api/iommu`). |
| **Watchdogs** | With 4 or more CPUs one core watches the main loop: if it stops for more than two minutes, the core records where the main CPU is (NMI), saves the report on the SSD and reboots the PC; the next boot shows the report (`GET /api/sistema` → `ultimo_blocco`, `tools/simboli.py` turns it into source lines). A mark on the SSD, rewritten every 30 s, tells at the next boot whether the previous one ended abruptly or why it was rebooted (`avvio_precedente`). A network card that stops receiving or sending is reset by itself (`GET /api/rete`). |
| **Apps** | Describe an app in the web interface ("a shopping list that suggests recipes") and the loaded model writes it as an HTML page. It runs sandboxed in the browser (no network, cookies or session) and talks to all.llm only through `allm.chat` and `allm.storage` (data saved on the SSD). |
| **Programs** | Describe a task ("every morning ask the model for three ideas for the day", "count the runs") and the loaded model writes it in WebAssembly text format; all.llm assembles it with its own WAT assembler and runs it with the [wasmi](https://github.com/wasmi-labs/wasmi) interpreter, on request, every N minutes or every day at a set time, with or without the page open. A program only sees `allm.chat`, its own data (`get`/`set`), the time, a log and a result; compute, memory and model calls per run are limited. If the code does not assemble, the error goes back to the model (up to three attempts). API: `/api/programmi`. |

## Measured performance

| Hardware | Model | Generation | Prompt processing |
|---|---|---|---|
| RTX 4090 (Ada) | Qwen4-35B-A3B Q4_K_S | 110 tokens/s | 2315 tokens/s (556 tokens), 1899 (13 000), 1252 (50 000) |
| RTX 4090 | Muse-Glimmer 1.5 30B INT4 | 50 tokens/s | 907 tokens/s (512 tokens) |
| RTX 4090 | Muse-Glimmer 1.5 30B Q4_K_M, 902 144-token context | 46 tokens/s; 37.7 at 524 288 tokens deep, 33.9 at 901 888 | 998 tokens/s (one 64-token block); 273 190 tokens in 341 s |
| RTX 4090 | qwen3:32b Q4_K_M | 39.8 tokens/s | 531 tokens/s |
| RTX 4090 | Qwen3-8B Q4_K_M | 145 tokens/s | 2995 tokens/s (512 tokens) |
| RTX 5080 Laptop (Blackwell) | Qwen3-8B Q4_K_M | 105 tokens/s | 993 tokens/s |
| RTX 5080 Laptop | qwen3:14b | 57.4 tokens/s | |
| Radeon RX 580 (Polaris) | Qwen3-8B Q4_K_M | 28.5 tokens/s | |
| Two RX 580 + Core i9-9900K | Qwen3-8B Q4_K_M, 40 960-token context | 28 tokens/s; 21.6 at 10 429 tokens deep, 13.7 at 38 758 | 177 tokens/s (512 tokens), 155 (1621); 38 758 tokens in about 11 minutes |
| Two RX 580 + Core i9-9900K | qwen3:32b Q4_K_M, 43 of 64 layers on the GPUs | 3.2 tokens/s | 16 tokens/s (1621 tokens) |
| Core Ultra 9 275HX, CPU only (24 threads) | Qwen3-8B Q4_K_M | 13.5 tokens/s | |
| Ryzen 9 7950X3D, CPU only (AVX-512, DDR5 at 3600) | Qwen3-8B Q4_K_M | 8.8 tokens/s | 100 tokens/s (117 tokens), 97 (632), 92 (1293) |
| RTX 4090 + Ryzen 9 7950X3D | qwen3:32b Q4_K_M, 40 of 64 layers on the GPU | 5.2 tokens/s | 57 tokens/s (632 tokens) |

Results are checked against the CPU engine (and the CPU engine against llama.cpp): same
most likely tokens and the same greedy text. Prompt speeds for Qwen4 were measured on
varied text (source code and documentation) through the API.

**At rest** the GPUs go down to their lowest clocks after 1 minute without work (chosen on the
page, "GPUs at rest after", or with `POST /api/riposo {"secondi": N}`, 0 = never): the model
stays loaded and the first request brings them back in a few milliseconds. RTX 4090 at rest
4.1 W instead of 47 W (P8 instead of P0), laptop RTX 5080 6.8 W instead of 17.5; the two RX 580
at 300 MHz (engine and memory) instead of 1366 and 2000 MHz, and from 65 and 49 °C to 43 and
28 °C (their power is not measured). The CPU rests too: with nothing to do the main core
stops for 1 ms at a time instead of polling the network without pause (a request waits at
most 1 ms more), and the cores drop their performance preference until the next job. CPU
package at rest: Ryzen 9 7950X3D 23 W instead of 39, Core i9-9900K 15 W instead of 23.8.
At the wall, the test PC with the i9-9900K and two RX 580 draws 88-90 W at rest instead of
260 W (with the rest turned off on the same boot; most of the difference is the two cards).

## Supported hardware

| Component | Supported | Tested on |
|---|---|---|
| PC | x86-64 with UEFI (Secure Boot off, or on with your own key added to the firmware) | HP OMEN MAX 16 laptop; ASUS Maximus XI Hero (Z390, i9-9900K); MSI Z97 (i7-4790K); QEMU with OVMF |
| NVIDIA GPU | Turing (RTX 20) to Blackwell (RTX 50), with the GSP firmware 570.144 | RTX 4090 (AD102), RTX 5080 Laptop (GB203). Turing and Ampere use the same boot path as Ada but have not been tested. Older GPUs (GTX 900/1000) are detected but not supported. |
| AMD GPU | Polaris (RX 470/480/570/580) | Two RX 580 8 GB |
| Network | Realtek RTL8125/8126/8127, Intel I225/I226, Intel e1000 (82540/82545) and e1000e (82574) | RTL8125B (2.5 GbE), I225-V (2.5 GbE, 297 MB/s on the LAN), QEMU e1000/e1000e |
| Storage | NVMe | Several NVMe SSDs (installation and model archive) |
| Mixed setups | Layers split between AMD cards, an NVIDIA card and the CPU | qwen3:32b on RTX 4090 + RX 580 + CPU |

## Using it from other computers

The OpenAI API is at `http(s)://<address>/v1`, the Ollama API at
`http(s)://<address>:11434`. `allm.local`, the name all.llm announces on the local network
(mDNS), works as `<address>` and stays the same when the router hands out another IP
address. Clients tested with tool calling:

- **OpenCode 2** (2.6.7): `openai-compatible` provider with an all.llm API key;
- **Codex CLI** (0.180.0): Responses API (`wire_api = "responses"`);
- **Aider** (0.86.2): `whole` and `diff` edit formats;
- **ollama** command-line client (0.9.2 and 0.40.25): `list`, `run`, `show`, `ps`, with
  its ed25519 key registered in all.llm;
- **curl**; `tools/verifica-api.py` checks both APIs, streamed and not, against each other.

```sh
curl https://<address>/v1/chat/completions -H "Authorization: Bearer allm-…" \
  -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello!"}]}'
export OPENAI_BASE_URL=https://<address>/v1 OPENAI_API_KEY=allm-…   # OpenAI-compatible tools
```

all.llm serves a manual for setting up other computers (certificate, ollama, OpenCode, with
commands for Windows, Linux and macOS) at `http://<address>/manuale`, filled in with its
address, its certificate fingerprint and an OpenCode configuration for the downloaded
models.

<details>
<summary>OpenCode, Codex CLI, Aider and ollama configuration</summary>

**OpenCode 2**: put the API key in a file readable only by you (for example
`~/.config/all.llm/opencode-key`), make the certificate available to OpenCode's service
(`opencode service set env NODE_EXTRA_CA_CERTS /path/allm-ca.pem` and `opencode service
restart`), then in `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "allm": {
      "name": "all.llm",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "https://<address>/v1", "apiKey": "{file:~/.config/all.llm/opencode-key}" },
      "models": {
        "Muse-Glimmer-1.5-30B-INT4-Q4_K": { "name": "Muse Glimmer 1.5 30B", "limit": { "context": 32768, "output": 8192 } }
      }
    }
  },
  "model": "allm/Muse-Glimmer-1.5-30B-INT4-Q4_K"
}
```

Model names are the file names without `.gguf`; `limit.context` must not exceed the
context all.llm loaded the model with (shown by `ollama ps` and the web page).

**Codex CLI**, in `~/.codex/config.toml`, then `ALLM_API_KEY=allm-… codex`:

```toml
model = "Muse-Glimmer-1.5-30B-INT4-Q4_K"
model_provider = "allm"
model_context_window = 817408

[model_providers.allm]
name = "all.llm"
base_url = "https://<address>/v1"
env_key = "ALLM_API_KEY"
wire_api = "responses"
```

**Aider**:

```sh
OPENAI_API_BASE=https://<address>/v1 OPENAI_API_KEY=allm-… \
  aider --model openai/Muse-Glimmer-1.5-30B-INT4-Q4_K --edit-format diff
```

Aider uses Python's httpx: if it does not use the system certificates, add
`SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` (or all.llm's CA file) to the command.

**ollama client**: register the content of `~/.ollama/id_ed25519.pub` in the web interface
(Account → Ollama keys; create it with `ssh-keygen -t ed25519 -N "" -f
~/.ollama/id_ed25519` if missing), then:

```sh
export OLLAMA_AUTH=1 OLLAMA_HOST=https://<address>:11434
ollama list
ollama run <model>
```

</details>

### Several PCs (cluster)

PCs with all.llm on the same network can be paired, in the web interface of any of them
(administrator, "Cluster" section): enter the IP address of the other PC; it shows a code
and the fingerprint of its certificate authority on its screen. Check that the page shows
the same fingerprint, then enter the code. From then on the two PCs trust only each other's
authority and call each other with a key of their own, which gives access to the model APIs
only.

Every PC then answers for the whole cluster: `/v1/models` and `/api/tags` list the models of
all of them, and each request goes to the PC that has the model loaded, otherwise to one that
has it in its archive (the PC that received the request first, then the others). The answer
comes back as it is produced, streaming included, and a conversation always stays on the
same PC, where its cache is. If that PC does not answer, the receiving PC serves the request
itself. So a client configured for one address (for example `allm.local`) reaches every
model.

A model can also be split by layers across several PCs of the cluster that have the same
file ("split with" next to the context when loading, or `"cluster": ["<PC>", ...]` in
`POST /api/carica`, with `"confini": [N, ...]` to choose the borders): this PC computes the
first layers, the other PCs the next ones in the order of the list, the last one also the
output. This PC asks every other PC how many layers fit in its GPUs (reading only the file
header), then fills the NVIDIA GPUs first, then the AMD cards, and gives what is left to its
own CPU. Each PC reads from its SSD only the layers it computes. Only the residual state of
each token travels between the PCs (20-30 KB).

Llama 3.3 70B Instruct Q4_K_M (42.5 GB) on the test PCs, same greedy answer with two and
three PCs:

| Split | Generation | Prompt |
|---|---|---|
| RTX 4090 PC (CPU layers 0-11, RTX 4090 12-54) + two RX 580 (55-79) | 3.5 tokens/s | 1653 tokens in 54 s |
| RTX 4090 (0-42) + one RX 580 (43-52) + laptop RTX 5080 (53-79) | 8.6 tokens/s | 1653 tokens in 24 s |

qwen3:32b on two PCs (same answer, token for token, as the RTX 4090 alone):

| Split | Generation | Prompt |
|---|---|---|
| RX 580 PC alone (layers 0-20 on the CPU) | 3.2 tokens/s | 1962 tokens in 102 s |
| RX 580 layers 0-39, RTX 4090 40-63 | 8.4 tokens/s | 1962 tokens in 34 s |
| RTX 4090 layers 0-39, RX 580 40-63 | 11.1 tokens/s | 1700 tokens in 20.3 s |
| automatic from the RX 580 PC: RTX 4090 layers 1-63 | 25 tokens/s | 2174 tokens in 7.9 s |
| automatic from the RTX 4090 PC: RTX 4090 layers 0-62 | 23.5 tokens/s | 1700 tokens in 6.3 s |

The split is meant for models that do not fit in one PC: a model that fits in one GPU is
faster there (qwen3:32b on the RTX 4090 alone: 39 tokens/s).

## Secure access

Until an administrator exists, all.llm is open to the whole local network (the web page
says so). To secure it:

1. install all.llm's certificate authority on your computer, from
   `http://<address>/ca.crt` (or `/ca.pem`); its SHA-256 fingerprint is shown in the boot
   log and in `/api/stato`;
2. open `https://<address>/#configura` and create the administrator with the **code shown
   on the screen of the all.llm PC** (it never travels over the network and changes after
   5 wrong attempts).

From then on everything goes through HTTPS. Plain HTTP only serves the certificate, the
manual and update requests signed with the update key. Users log in with a password;
each user creates API keys (`allm-…`, shown once and stored only as SHA-256) and
registers Ollama keys. Users can chat and load models; downloads, deletions, GPU and
system settings and other users' accounts belong to the administrator.

The certificate authority is created by the PC itself on first boot and can only sign
the local names `allm`, `allm.local` and `localhost` besides IP addresses (X.509 name
constraints): it cannot sign the domain name of any Internet site, even if its private
key, stored unencrypted on the SSD, were read by someone with access to the disk. IP
addresses are not constrained because BoringSSL (used by Bun, and therefore by the
OpenCode service) rejects certificate chains with IP address constraints. The server
certificate (395 days) is issued again at every boot, when the IP address changes, 30 days
before it expires and when the clock moves outside its validity (time from NTP arriving
after a certificate made with the firmware clock): a PC that stays on for years keeps a
valid certificate, with nothing to do on the clients.

An administrator can replace the authority (for example one created by an older version
without name constraints, or one whose key may have been read) with
`POST /api/accesso/autorita`: all.llm creates a new one within a few seconds, stores it on
the SSD in place of the old one and issues a new server certificate. Every client then has
to install the new `/ca.crt`; API keys and accounts stay valid.

| System | Install the certificate authority |
|---|---|
| Windows (PowerShell) | `Import-Certificate -FilePath .\allm-ca.crt -CertStoreLocation Cert:\CurrentUser\Root` |
| Ubuntu/Debian | `sudo cp allm-ca.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates` |
| Fedora | `sudo cp allm-ca.crt /etc/pki/ca-trust/source/anchors/ && sudo update-ca-trust` |
| macOS | `sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain allm-ca.crt` |

Python and Node.js programs keep their own certificate lists: use
`SSL_CERT_FILE=/path/allm-ca.pem` for one Python program (for OpenSSL it *replaces* the
system certificates) and `NODE_EXTRA_CA_CERTS=/path/allm-ca.pem` for Node and Bun.

## Models and the API from a terminal

Examples for an all.llm without accounts; with accounts use `https://` and add
`-H "Authorization: Bearer allm-…"` (an administrator key to download and delete models).

```sh
# download from Hugging Face (SHA-256 verified), the Ollama registry, or send a local file
curl -X POST -d '{"fonte":"hf","repo":"Qwen/Qwen3-0.6B-GGUF","file":"Qwen3-0.6B-Q8_0.gguf"}' http://<address>/api/scarica
curl -X POST -d '{"fonte":"ollama","modello":"qwen3","tag":"0.6b"}' http://<address>/api/scarica
tools/modello-remoto.sh http://<address> build/modelli/Qwen3-0.6B-Q8_0.gguf
# load with the largest context that fits (0) and without the vision module
curl -X POST -d '{"file":"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf","contesto":0,"immagini":false}' http://<address>/api/carica
# on the CPU only, even with a GPU (for comparisons)
curl -X POST -d '{"file":"Qwen3-8B-Q4_K_M.gguf","gpu":false}' http://<address>/api/carica
curl http://<address>/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello!"}]}'
curl http://<address>:11434/api/chat -d '{"model":"Qwen3-0.6B-Q8_0","messages":[{"role":"user","content":"Hello!"}]}'
```

A RAM test (for example after enabling XMP in the BIOS) writes and reads back patterns on
all free memory with every CPU while the network keeps being served:

```sh
curl -X POST -d '{"secondi":900,"tutta":true}' http://<address>/api/prova/memoria
curl http://<address>/api/prova/memoria
```

## Installing on the SSD and updating over the network

A dedicated PC can keep all.llm on its internal disk:

```sh
make usb-installa DEV=/dev/sdX   # installation stick (creates the update key on first use)
# boot the PC from the stick: all.llm lists the disks and asks for confirmation (key S)
make prova-ssd HOST=<address>    # new kernel, booted once: if it hangs, the good one comes back
make aggiorna-ssd HOST=<address> # new kernel as the stable one
make aggiorna-base HOST=<address> # the same kernel also as the base kernel in the EFI partition
```

The disk gets an EFI partition with the base kernel, an "all.llm system" partition with
two kernel slots and the GPU firmware, and an "all.llm data" partition with the model
archive. Updates are signed (HMAC-SHA256 with a key created on the development PC and
written to the installation stick); all.llm writes them with its own NVMe driver and
verifies them before rebooting. A test kernel that hangs is replaced by the stable one at
the next reboot. The base kernel (`\EFI\BOOT\BOOTX64.EFI`, the one the firmware starts) can
also be replaced over the network: the new file is written to free clusters first and
switched with a single directory-entry write, so a power cut leaves either the old or the
new one. The NVIDIA and AMD firmware is sent once over the network and kept on
the SSD; then the GPU is ready by itself at every boot (about 1 second for an RTX 4090).

### Secure Boot

all.llm can boot with Secure Boot on, signed with a key of your own (no Microsoft signature
involved): `make usb-installa` creates it in `~/.config/all.llm/avvio/` (never commit it) and
from then on `make` signs `build/allm.efi` with `sbsign` (`sudo apt install sbsigntool`).
The stick carries the certificate as `allm/allm-avvio.cer`.

1. Install or update with signed kernels: `make aggiorna-ssd HOST=<address>` and then
   `make aggiorna-base HOST=<address>`; `GET /api/sistema` must report `"pronti":true`
   under `firme`.
2. In the firmware, add `allm-avvio.cer` to the authorized signatures (`db`), keeping the
   Microsoft keys (on ASUS boards: Boot → Secure Boot → Key Management → Authorized
   Signatures → Append, from a FAT32 USB stick, and leave "Secure Boot Mode" on Custom:
   Standard puts the factory keys back and drops the certificate). Windows keeps booting as
   before. With BitLocker on, Windows will ask for the recovery key once, because the
   Secure Boot measurements change.
3. Boot all.llm once more with Secure Boot still off: `GET /api/sistema` must now report
   `"nella_db":true` (the boot log lists the certificates in `db`).
4. Enable Secure Boot. The boot log and the web page then show "Secure Boot on".

With Secure Boot on, all.llm accepts updates only if they are signed with the same
certificate as the running base kernel, so it never writes a kernel the firmware would
refuse.

## Building and testing

You need Linux, `rustup`, `qemu-system-x86`, `ovmf`, `mtools`, `gdisk`, `socat` and
`netpbm` (Ubuntu: `sudo apt install qemu-system-x86 ovmf mtools gdisk socat netpbm`). The
pinned Rust nightly is installed automatically from `rust-toolchain.toml`. `make test-ssd`
also tests Secure Boot when `sbsigntool` is installed and `virt-firmware` is available
(`python3 -m pip install --target build/strumenti/python virt-firmware`).

```sh
make            # builds build/allm.efi
make image      # bootable disk image build/allm.img
make run        # runs it in QEMU with a window
make test       # automatic QEMU test: boot, network, APIs, HTTPS, accounts, exceptions, reboot, power off
make test-llm   # inference engine tests on Linux
make test-ssd   # QEMU: SSD installation, signed updates, model archive, Secure Boot, VT-d
make test-cluster  # QEMU machines: pairing, request routing, fallback, removal, a model split
                   # across two and three machines (also in several files: tools/gguf-dividi.py)
```

The GPU programs (`kernel/src/gpu/`) are committed already compiled. Regenerating them
needs LLVM 20 (`llvm-mc`, `clang`) for AMD (`tools/gpu-programmi.sh`) and a Mesa build with
NAK for NVIDIA (`tools/gpu-programmi-nvidia.sh`, see `tools/nak-compila.sh`).

The CPU engine can be tried on Linux without booting anything:

```sh
cd llm && cargo run --release --features std --bin allm-cli -- model.gguf "Hello!"
```

## Trying it on a real PC

```sh
make usb DEV=/dev/sdX    # erases the USB stick and writes all.llm to it
```

Then boot the PC from the stick in UEFI mode with Secure Boot disabled (or enabled with your
own certificate, see below). all.llm does not
touch the internal disks unless you ask it to install itself. See
[docs/HARDWARE-TESTING.md](docs/HARDWARE-TESTING.md) for the details, remote testing over
SSH and GPU setup.

![all.llm booting in QEMU](docs/img/fase0-qemu.png)

## Limitations

- Secure Boot works only with your own key added to the firmware's `db` list (see "Secure
  Boot" below); otherwise it must be disabled.
- Everything runs in ring 0: a driver bug can corrupt memory. The IOMMU keeps kernel code and
  page tables out of reach of the devices, not the rest of the memory. Expose all.llm only on
  a network you trust.
- Hardware support is limited to the devices listed above; other network cards (for
  example Intel I210/I211 or Realtek RTL8111) are detected but have no driver yet. There is
  no Wi-Fi.
- Only the model architectures listed above, only GGUF files.
- No keyboard input after boot: configuration goes through the web interface and the API.
- The boot messages and the boot log are in Italian, and so are a few rare server messages
  (diagnostic steps, some error details) also in the English web interface. API error
  messages for external clients (OpenAI and Ollama formats) are in Italian.

## Project layout

| Path | Contents |
|---|---|
| `kernel/` | the system (Rust `no_std`, custom UEFI target with hardware floating point) |
| `kernel/src/efi.rs`, `arch/`, `acpi.rs`, `pci.rs`, `paging.rs`, `mem.rs` | boot, CPUs, interrupts, memory |
| `kernel/src/drivers/` | serial, framebuffer, network (RTL8125, I225/I226, e1000/e1000e), NVMe |
| `kernel/src/disco.rs` | SSD installation, kernel slots, signed updates, model archive |
| `kernel/src/net/` | TCP/IP, DHCP, DNS, NTP, HTTP/HTTPS server and client, web page, catalog |
| `kernel/src/accessi.rs` | accounts, sessions, API keys, signed requests |
| `kernel/src/ai*.rs` | inference glue: APIs, chat, cache reuse, images, Qwen4 |
| `kernel/src/nvidia*.rs`, `gpu/nvidia/` | NVIDIA driver and inference, GLSL programs |
| `kernel/src/amdgpu*.rs`, `atom.rs`, `gpu/` | AMD driver, ATOM interpreter and inference, OpenCL programs |
| `kernel/src/app.rs` | apps written by the AI |
| `kernel/src/iommu/` | IOMMU: AMD-Vi (IVRS, device table, command buffer), Intel VT-d (DMAR, root and context tables), shared page tables, event log and self-test |
| `kernel/src/programmi.rs`, `llm/src/wat.rs`, `llm/src/programma.rs` | programs running in the system: storage and schedule, WAT assembler, WebAssembly runtime |
| `llm/` | inference engine (GGUF, tokenizer, quantizations, models, images), testable on Linux |
| `tools/` | disk images, QEMU tests, USB sticks, remote tests, updates, GPU tools |
| `docs/` | [architecture](docs/ARCHITECTURE.md), [hardware testing](docs/HARDWARE-TESTING.md), [roadmap](docs/ROADMAP.md) |

Source code comments are in Italian.

## License

all.llm is dual-licensed under the [MIT license](LICENSE-MIT) or the
[Apache License 2.0](LICENSE-APACHE), at your option.

Third-party components:

- [Terminus Font](https://terminus-font.sourceforge.net/), embedded for the console (SIL
  Open Font License 1.1, `kernel/assets/fonts/LICENSE-Terminus-OFL.txt`);
- Rust crates: rustls (Apache-2.0/MIT/ISC), RustCrypto through `rustls-rustcrypto`, `p256`
  and `ed25519-dalek` (Apache-2.0/MIT and BSD-3-Clause), smoltcp (0BSD), spin (MIT),
  wasmi (Apache-2.0/MIT), linked_list_allocator (Apache-2.0/MIT), getrandom (Apache-2.0/MIT), webpki-roots with
  Mozilla's root certificates (CDLA-Permissive-2.0);
- register offsets and data layouts were taken from the open-source Linux drivers amdgpu and
  nouveau and from NVIDIA's open GPU kernel modules (MIT);
- GPU programs are compiled with LLVM (Apache-2.0 with LLVM exception) and Mesa's NAK (MIT),
  used only as tools; Secure Boot signing uses sbsigntool (GPL-3.0) and the tests use
  virt-firmware (GPL-2.0), also only as tools.

NVIDIA and AMD firmware is **not** part of this repository: all.llm loads it at run time
from the files of the linux-firmware package, sent over the network or copied to the boot
drive.
