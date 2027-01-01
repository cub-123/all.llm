# Provare all.llm su un PC vero

[English](HARDWARE-TESTING.md) · **Italiano**

Avviato da una chiavetta, all.llm non installa nulla: al riavvio successivo senza chiavetta il
PC torna al suo sistema operativo. Scrive su un disco interno solo se si avvia
un'installazione da una chiavetta di installazione e la si conferma da tastiera.

## PC di prova del progetto

| PC | CPU | RAM | GPU | Rete |
|---|---|---|---|---|
| Portatile HP OMEN MAX 16 | Intel Core Ultra 9 275HX (8P + 16E, AVX2, AVX-VNNI) | 64 GB | NVIDIA RTX 5080 Laptop 16 GB (Blackwell) + Intel Arc integrata | Realtek RTL8125 |
| PC fisso (ASUS Maximus XI Hero, Z390) | Intel Core i9-9900K | 48 GB DDR4 a 2133 MT/s | due AMD Radeon RX 580 da 8 GB (Polaris); RTX 4090 fino a dicembre 2026 | Realtek RTL8125B |
| PC fisso (ASUS ROG Strix X670E-E, AM5) | AMD Ryzen 9 7950X3D (16 core, AVX-512) | 128 GB DDR5 | NVIDIA RTX 4090 24 GB (Ada) + AMD integrata | Intel I225-V, Realtek RTL8125B |
| Lo stesso PC fino al 25 dicembre 2026 (MSI Z97) | Intel Core i7-4790K | 32 GB | due AMD Radeon RX 580 da 8 GB (Polaris) | Realtek RTL8125B |
| QEMU con OVMF | | | | Intel e1000/e1000e |

Il PC fisso non ha un sistema operativo: all.llm è installato sul suo SSD e si aggiorna dalla
rete.

## 1. Preparare la chiavetta

Serve una chiavetta USB da almeno 256 MB. **Il suo contenuto verrà cancellato.**

```sh
make usb            # elenca le chiavette collegate
make usb DEV=/dev/sdX
```

Lo script accetta solo dispositivi USB rimovibili e chiede di riscrivere il nome del
dispositivo per conferma. Se la chiavetta è montata, il registro del suo ultimo avvio viene
prima salvato in `build/registri/`.

**Senza cancellare la chiavetta**: se è già formattata FAT32, basta copiarci `build/allm.efi`
come `EFI/BOOT/BOOTX64.EFI` e creare una cartella `allm` vuota.

## 2. Impostazioni del firmware (BIOS/UEFI)

- Avvio in modalità **UEFI** (CSM/Legacy disattivato o almeno "UEFI first").
- **Secure Boot disattivato**, a meno di aver aggiunto al firmware il proprio certificato di
  all.llm (README, «Secure Boot»).
- La chiavetta si sceglie dal menu di avvio. Il tasto dipende dalla scheda madre: di solito
  F11 (MSI, ASRock), F8 (ASUS), F12 (Gigabyte, Dell, Lenovo) oppure Esc. Scegli la voce che
  inizia con "UEFI:".
- RAM sopra la sua velocità predefinita (XMP o impostazioni manuali): va verificata con la CPU
  e le GPU al lavoro insieme, non solo con una prova della memoria. Sul PC fisso Z390 quattro
  moduli DDR4 di due kit superavano 20 minuti della prova della memoria di all.llm a
  3000 MT/s, eppure il PC si bloccava (schermo nero, niente rete, nemmeno la sorveglianza
  riusciva a riavviarlo) ogni quattro o cinque domande lunghe di un modello diviso fra la CPU
  e due RX 580, a 3000 e a 2666 MT/s; a 2133 MT/s ne sono passate trenta di fila.

## 3. Cosa aspettarsi

In pochi secondi lo schermo mostra la CPU e le sue unità vettoriali, la RAM utilizzabile, i
dispositivi PCI (GPU, schede di rete, dischi NVMe, controller USB), una prova di calcolo con
"risultato corretto", la preparazione delle GPU e infine l'indirizzo di rete:
`all.llm è raggiungibile a http://…/`. Apri quell'indirizzo da qualsiasi dispositivo della
rete per usare la chat e scaricare un modello.

Dopo l'avvio la tastiera non serve: per riavviare c'è il pulsante "Riavvia il PC" della pagina
web (`POST /api/riavvia`); per uscire da all.llm si usa il pulsante "Spegni il PC"
della pagina web (`POST /api/spegni`), il tasto di reset o il pulsante di accensione tenuto
premuto.

## 4. Cosa mandare indietro

Riavviato il sistema di sempre, apri la chiavetta: nella cartella `allm` c'è `boot-log.txt`
con tutti i dettagli (compresa la mappa della memoria). Lo stesso registro, mentre all.llm è
acceso, è a `http://<indirizzo>/api/registro`. Mandalo con una foto dello schermo, soprattutto
se:

- compare una schermata rossa "ECCEZIONE CPU" o "ERRORE FATALE";
- lo schermo resta nero;
- qualche dispositivo non viene riconosciuto.

## Se lo schermo resta nero

- Prova un'altra uscita video della scheda (quella usata durante il POST).
- Se c'è una porta seriale, collegala: all.llm scrive lì lo stesso testo a 115200 baud.
- Se `boot-log.txt` è stato scritto, l'avvio è arrivato almeno fino all'uscita dal firmware.
- all.llm manda il suo registro anche in UDP broadcast sulla porta 6666: lo riceve
  `tools/console-rete.py` su un altro PC della stessa rete.

## Prova a distanza senza chiavetta (PC con Linux)

Se il PC di prova ha già Linux ed è raggiungibile via SSH dal PC di sviluppo, all.llm si può
avviare direttamente dal suo disco, **una sola volta**:

1. `allm-prova` copia all.llm nella partizione EFI di Linux (`/boot/efi/EFI/allm`) e crea una
   voce di avvio "all.llm" **senza cambiare l'ordine di avvio**;
2. imposta all.llm come *prossimo* avvio (variabile UEFI `BootNext`, che il firmware usa una
   volta sola) e riavvia;
3. all.llm fa le sue verifiche, salva il registro e dopo N secondi riavvia da solo: il PC
   torna a Linux e il PC di sviluppo scarica il registro via SSH.

Se all.llm si blocca, basta spegnere il PC con il pulsante di accensione: al riavvio
successivo parte Linux, come sempre.

### Installazione di allm-prova sul PC di prova (una volta sola)

Dal PC di sviluppo si copia lo script (`scp tools/allm-prova utente@host:allm-prova/`), poi
**sul PC di prova**:

```sh
sudo install -m 0755 ~/allm-prova/allm-prova /usr/local/sbin/allm-prova
echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/allm-prova" | sudo tee /etc/sudoers.d/allm-prova
sudo chmod 0440 /etc/sudoers.d/allm-prova && sudo visudo -c
```

L'autorizzazione senza password vale solo per `allm-prova`, che è di root e non modificabile
dall'utente. Avvia però il file `~/allm-prova/allm.efi`, che l'utente può cambiare: chi entra
nel tuo account può far partire un programma EFI a sua scelta al riavvio successivo (con
Secure Boot spento lo potrebbe fare comunque, se conosce la tua password di sudo).

### Uso

```sh
make prova-remota HOST=utente@indirizzo            # ritorno a Linux dopo al massimo 30 s
make prova-remota HOST=utente@indirizzo HTTPS=1    # scarica anche Qwen3-0.6B da Hugging Face
make prova-remota HOST=utente@indirizzo IOMMU=1    # stato e prova dell'IOMMU (build/remoto/iommu.json)
make prova-remota HOST=utente@indirizzo NVIDIA="gsp info calcolo modello" \
     MODELLO_REMOTO=build/modelli/Qwen3-8B-Q4_K_M.gguf SECONDI=900
```

Mentre all.llm è acceso, la prova interroga il catalogo dei modelli (HTTPS verso Hugging Face:
DNS, TLS e verifica dei certificati sull'hardware vero); con `HTTPS=1` scarica anche un modello
e ne verifica lo SHA-256; con `NVIDIA=…` e `MODELLO_REMOTO=…` invia un modello, lo carica sulla
GPU e confronta GPU e CPU. Finite le prove, lo script chiede ad all.llm di riavviarsi subito
(`POST /api/prova/fine`, accettato solo in modalità prova): `SECONDI` è solo il limite
massimo.

Per provare la chat dal browser per un po' di tempo:

```sh
make sessione HOST=utente@indirizzo MODELLO_REMOTO=build/modelli/Qwen3-8B-Q4_K_M.gguf MINUTI=20
```

Lo script mostra l'indirizzo di all.llm: aprilo da qualsiasi dispositivo della rete. Allo
scadere dei minuti il PC torna a Linux da solo.

Per eliminare tutto dal PC di prova: `sudo allm-prova rimuovi`, poi
`sudo rm /usr/local/sbin/allm-prova /etc/sudoers.d/allm-prova`.

## GPU NVIDIA

all.llm ha bisogno dei firmware GSP di NVIDIA, versione 570.144, del pacchetto linux-firmware
(`/lib/firmware/nvidia/<chip>/gsp/` su Linux). Possono arrivare in tre modi:

- **dalla rete**: `tools/gpu-nvidia.sh http://<indirizzo> firmware` invia i file ed esegue i
  passi del driver; `tools/gpu-nvidia.sh http://<indirizzo> salva` li tiene sull'SSD di un PC
  installato, che poi prepara la GPU da solo a ogni avvio (circa 1 s);
- **sul disco di avvio**: decompressi in `allm/firmware/nvidia/` (`fmc-570.144.bin`,
  `bootloader-570.144.bin`, `gsp-570.144.bin` e `chip.txt` con il nome del chip, per le
  Blackwell), dove li mette `sudo allm-prova firmware gb203` su un PC di prova a distanza;
- **passo per passo**, per le indagini: `tools/gpu-nvidia.sh http://<indirizzo> gsp|info|calcolo|stato`.

Controlli utili con un modello caricato:

```sh
tools/gpu-nvidia.sh http://<indirizzo> modello          # GPU contro CPU: logit, testo greedy, velocità
tools/gpu-nvidia.sh http://<indirizzo> modello-profilo  # tempo di GPU di ogni programma
tools/gpu-nvidia.sh http://<indirizzo> formati          # ogni formato dei prodotti contro la CPU
tools/gpu-nvidia.sh http://<indirizzo> riavvia-gsp      # Ada: GSP-RM riavviato senza riavviare il PC
```

## Installazione sull'SSD (PC senza sistema operativo)

Un PC dedicato ad all.llm lo tiene sul disco interno: poi si accende da solo e si aggiorna
dalla rete.

1. `make usb-installa DEV=/dev/sdX` crea (la prima volta) la chiave degli aggiornamenti in
   `~/.config/all.llm/chiave-aggiornamenti` e scrive la chiavetta di installazione. **Non
   pubblicare mai questa chiave.**
2. Avvia il PC dalla chiavetta. all.llm elenca i dischi interni visti dal firmware e chiede
   conferma con **S**: tutto il contenuto del disco scelto viene cancellato.
3. A installazione finita togli la chiavetta: il PC si riavvia dall'SSD.

Se l'SSD NVMe non compare nell'elenco, il firmware non ha il driver NVMe: alcune schede madri
del 2014 (Intel serie 9) richiedono un BIOS aggiornato con il supporto NVMe.

Aggiornamenti dal PC di sviluppo:

```sh
make prova-ssd HOST=<indirizzo> [SECONDI=150]   # avviato una volta sola, poi torna il kernel buono
make aggiorna-ssd HOST=<indirizzo>              # diventa il kernel definitivo
tools/aggiorna-ssd.sh http://<indirizzo> stato  # posti, versioni, kernel in uso
tools/aggiorna-ssd.sh http://<indirizzo> riavvia
```

Se un kernel di prova si blocca basta premere reset: al riavvio torna quello definitivo.

Se all.llm smette di rispondere (nemmeno al ping), la sorveglianza del sistema riavvia il PC da
sola entro circa due minuti e mezzo. Il registro dell'avvio successivo mostra allora `Blocco
precedente del sistema` con il rapporto, anche in `curl http://<indirizzo>/api/sistema`
(`ultimo_blocco`); sul PC di sviluppo che ha compilato il kernel, `tools/simboli.py rapporto
FILE` lo traduce in funzioni e righe del sorgente. Per vedere lo schermo il monitor deve essere
collegato prima di accendere il PC: all.llm disegna sullo schermo preparato dal firmware
all'avvio.
Tenendo premuto Esc durante l'avvio parte il kernel di base della partizione EFI.

Con gli account configurati, gli strumenti di sviluppo hanno bisogno di una chiave
dell'amministratore: `tools/accesso-strumenti.sh http://<indirizzo>` la ottiene con una
richiesta firmata dalla chiave degli aggiornamenti e la salva in
`~/.config/all.llm/strumenti/<indirizzo>/`; gli strumenti per GPU e modelli la usano da soli.

## GPU AMD (Polaris), passo per passo

Il driver si comanda dalla rete con richieste firmate; su un PC installato i firmware si
inviano una volta e poi la GPU si prepara da sola a ogni avvio.

```sh
tools/gpu-amd.sh http://<indirizzo> firmware   # invia i firmware AMD da /lib/firmware/amdgpu
tools/gpu-amd.sh http://<indirizzo> smc        # avvia lo SMC
tools/gpu-amd.sh http://<indirizzo> carica     # lo SMC carica RLC, CP, MEC, SDMA
tools/gpu-amd.sh http://<indirizzo> calcolo    # coda di calcolo e programma di prova
tools/gpu-amd.sh http://<indirizzo> tabelle    # livelli PowerPlay e tensioni EVV (sola lettura)
tools/gpu-amd.sh http://<indirizzo> clock      # motore al livello massimo (dopo "tabelle")
tools/gpu-amd.sh http://<indirizzo> ventola    # ventola governata dalla temperatura
tools/gpu-amd.sh http://<indirizzo> modello    # modello caricato sulla GPU contro la CPU
tools/gpu-amd.sh http://<indirizzo> stato      # rapporto (anche: curl http://<indirizzo>/api/gpu)
```

Conviene provare le modifiche alla GPU con un kernel di prova (`make prova-ssd
HOST=<indirizzo> SECONDI=900`): se la GPU si blocca, allo scadere del tempo il PC torna da solo
al kernel buono.

Per provare un modello su un PC installato (inviato dalla rete locale e caricato, sulla GPU se
è pronta) e controllare le API:

```sh
tools/modello-remoto.sh http://<indirizzo> build/modelli/Qwen3-0.6B-Q8_0.gguf
tools/verifica-api.py --openai http://<indirizzo> --ollama http://<indirizzo>:11434
```
