# Provare all.llm su un PC vero

all.llm non installa nulla sul disco del PC: si avvia dalla chiavetta e, al
riavvio successivo senza chiavetta, il PC torna al suo sistema operativo.
In questa fase non scrive sui dischi interni e non tocca la GPU (la scansione
PCI è in sola lettura).

## PC di prova del progetto

| PC | CPU | RAM | GPU | Rete |
|---|---|---|---|---|
| PC fisso | AMD Ryzen 9 5950X (16 core / 32 thread, AVX2) | 128 GB | NVIDIA RTX 2080 8 GB (Turing) | Realtek RTL8125, Intel I211 |
| Portatile HP OMEN MAX 16 | Intel Core Ultra 9 275HX (8P + 16E, AVX2, AVX-VNNI) | 64 GB | NVIDIA RTX 5080 Laptop 16 GB (Blackwell) + Intel Arc integrata | Realtek RTL8125, Wi-Fi Intel |
| Secondo PC | da definire | | | |
| GPU AMD | da definire | | | |

## 1. Preparare la chiavetta

Serve una chiavetta USB da almeno 256 MB, **il cui contenuto verrà cancellato**.

```sh
make usb            # elenca le chiavette collegate
make usb DEV=/dev/sdX
```

Lo script accetta solo dispositivi USB rimovibili e chiede di riscrivere il nome
del dispositivo per conferma.

**In alternativa, senza cancellare la chiavetta**: se è già formattata FAT32,
basta copiarci `build/allm.efi` come `EFI/BOOT/BOOTX64.EFI` e creare una cartella
`allm` vuota.

## 2. Impostazioni del firmware (BIOS/UEFI)

- Avvio in modalità **UEFI** (CSM/Legacy disattivato o almeno "UEFI first").
- **Secure Boot disattivato**: all.llm non è firmato.
- Per scegliere la chiavetta si usa il menu di avvio. Il tasto dipende dalla
  scheda madre: di solito F11 (MSI, ASRock), F8 (ASUS), F12 (Gigabyte, Dell,
  Lenovo) oppure Esc. Scegli la voce che inizia con "UEFI:".

## 3. Cosa aspettarsi

Lo schermo mostra in pochi secondi:
- il modello della CPU e le unità vettoriali attivate (AVX2 sul Ryzen 9 5950X);
- la RAM utilizzabile;
- il numero di CPU logiche (32 sul 5950X);
- l'elenco dei dispositivi PCI: la RTX 2080 deve comparire come "Turing", poi
  le schede di rete RTL8125 e I211, i dischi NVMe e i controller USB;
- la prova di calcolo con "risultato corretto";
- "all.llm è in esecuzione sull'hardware, senza sistema operativo." e, in alto
  a destra, il tempo di attività che avanza.

La tastiera non funziona ancora (arriva nella fase 1): per tornare a Linux premi
il tasto reset oppure tieni premuto il pulsante di accensione.

## 4. Cosa mandare indietro

Riavviato Linux, inserisci la chiavetta: nella cartella `allm` trovi
`boot-log.txt` con tutti i dettagli (compresa la mappa della memoria).
Mandalo insieme a una foto dello schermo, soprattutto se:
- compare una schermata rossa "ECCEZIONE CPU" o "ERRORE FATALE";
- lo schermo resta nero;
- qualche dispositivo non viene riconosciuto.

## Prova a distanza, senza chiavetta (PC con Linux)

Se il PC di prova ha già Linux ed è raggiungibile via SSH dal PC di sviluppo,
all.llm si può avviare direttamente dal suo disco, **una sola volta**:

1. `allm-prova` copia all.llm nella partizione EFI di Linux (`/boot/efi/EFI/allm`)
   e crea una voce di avvio "all.llm" **senza cambiare l'ordine di avvio**;
2. imposta all.llm come *prossimo* avvio (variabile UEFI `BootNext`, che il
   firmware usa una volta sola) e riavvia;
3. all.llm fa le sue verifiche, salva il registro e dopo N secondi riavvia da solo:
   il PC torna a Linux e il PC di sviluppo scarica il registro via SSH.

Se all.llm si blocca, basta spegnere il PC tenendo premuto il pulsante di
accensione: al riavvio successivo parte Linux, come sempre.

### Installazione sul PC di prova (una volta sola)

Dal PC di sviluppo si copia lo script (`scp tools/allm-prova utente@host:allm-prova/`),
poi **sul PC di prova** si esegue:

```sh
sudo install -m 0755 ~/allm-prova/allm-prova /usr/local/sbin/allm-prova
echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/allm-prova" | sudo tee /etc/sudoers.d/allm-prova
sudo chmod 0440 /etc/sudoers.d/allm-prova && sudo visudo -c
```

L'autorizzazione senza password vale solo per `allm-prova`, che è di root e non
modificabile dall'utente. Avvia però il file `~/allm-prova/allm.efi`, che invece
l'utente può cambiare: chi entra nel tuo account può far partire un programma
EFI a sua scelta al riavvio successivo (con Secure Boot spento lo potrebbe fare
comunque, se conosce la tua password di sudo).

### Uso

```sh
make prova-remota HOST=utente@indirizzo            # ritorno dopo 30 s
make prova-remota HOST=utente@indirizzo SECONDI=60
make prova-remota HOST=utente@indirizzo HTTPS=1    # scarica anche Qwen3-0.6B da Hugging Face
```

Mentre all.llm è acceso, la prova interroga il catalogo dei modelli (HTTPS
verso Hugging Face: DNS, TLS e verifica dei certificati sull'hardware vero);
con `HTTPS=1` scarica anche un modello da Hugging Face e ne verifica lo SHA-256.
Finite le prove, lo script chiede ad all.llm di riavviarsi subito
(`POST /api/prova/fine`, accettato solo in modalità prova): `SECONDI` è solo il
tempo massimo, se lo script non arriva in fondo.

Per provare la chat dal browser per un po' di tempo:

```sh
make sessione HOST=utente@indirizzo MODELLO_REMOTO=build/modelli/Qwen3-8B-Q4_K_M.gguf MINUTI=20
```

Lo script mostra l'indirizzo di all.llm (`all.llm è raggiungibile a http://…/`):
aprilo da qualsiasi dispositivo della rete. Allo scadere dei minuti il PC torna
a Linux da solo.

### GPU NVIDIA pronta da sola

Con i firmware GSP sul volume di avvio, all.llm prepara la GPU NVIDIA da solo
all'accensione (meno di 2 secondi) e i modelli caricati girano subito sulla GPU,
senza i passi di `tools/gpu-nvidia.sh`. Sul PC di prova li copia `allm-prova`,
prendendoli da `/lib/firmware/nvidia` di Linux e decomprimendoli nella
partizione EFI (`allm/firmware/nvidia`, con `chip.txt` per il controllo del chip):

```sh
sudo allm-prova firmware gb203          # chip della GPU (gb203: RTX 5080 Laptop), versione 570.144
```

Sulla chiavetta basta copiare gli stessi file in `allm/firmware/nvidia/`
(`fmc-570.144.bin`, `bootloader-570.144.bin`, `gsp-570.144.bin`, `chip.txt`).

Per eliminare tutto dal PC di prova: `sudo allm-prova rimuovi`, poi
`sudo rm /usr/local/sbin/allm-prova /etc/sudoers.d/allm-prova`.

## Se lo schermo resta nero

- Prova un'altra uscita video della scheda (quella usata durante il POST).
- Se c'è una porta seriale, collegala: all.llm scrive lì lo stesso testo a
  115200 baud.
- Se `boot-log.txt` è stato scritto, l'avvio è arrivato almeno fino all'uscita
  dal firmware.

## PC senza sistema operativo: installazione sull'SSD

Per un PC dedicato alle prove (come il vecchio PC con la RX 580) all.llm si
installa sul disco interno: poi si accende da solo e si aggiorna dalla rete.

1. `make usb-installa DEV=/dev/sdX`: crea (la prima volta) la chiave degli
   aggiornamenti in `~/.config/all.llm/chiave-aggiornamenti` e scrive la
   chiavetta di installazione. Se la chiavetta è montata, il suo registro
   dell'ultimo avvio viene prima salvato in `build/registri/`.
2. Avvio del PC dalla chiavetta (F11 sulle schede MSI, voce «UEFI: ...»).
   all.llm elenca i dischi interni visti dal firmware e chiede conferma con
   **S**: tutto il contenuto del disco viene cancellato.
3. A installazione finita togli la chiavetta: il PC si riavvia dall'SSD.

Se l'SSD NVMe non compare nell'elenco, il firmware non ha il driver NVMe: sulle
schede del 2014 (Intel serie 9) serve un BIOS aggiornato con il supporto NVMe.

Aggiornamenti dal PC di sviluppo:

```sh
make prova-ssd HOST=<ip> [SECONDI=150]   # avviato una volta sola, poi torna il kernel buono
make aggiorna-ssd HOST=<ip>              # diventa il kernel definitivo
tools/aggiorna-ssd.sh http://<ip> stato  # posti, versioni, kernel in uso
tools/aggiorna-ssd.sh http://<ip> riavvia
curl http://<ip>/api/registro              # registro completo dell'avvio in corso
```

Se un kernel di prova si blocca basta premere reset: al riavvio torna quello
definitivo. Tenendo premuto Esc all'avvio si usa il kernel di base della
partizione EFI.

## GPU AMD (Polaris): driver passo per passo

Sul vecchio PC (RX 580) il driver si comanda dalla rete, con richieste firmate:

```sh
tools/gpu-amd.sh http://<ip> firmware   # invia i firmware AMD da /lib/firmware/amdgpu
tools/gpu-amd.sh http://<ip> smc        # avvia lo SMC
tools/gpu-amd.sh http://<ip> carica     # lo SMC carica RLC, CP, MEC, SDMA
tools/gpu-amd.sh http://<ip> calcolo    # coda di calcolo e programma di prova
tools/gpu-amd.sh http://<ip> tabelle    # livelli PowerPlay e tensioni EVV (sola lettura)
tools/gpu-amd.sh http://<ip> misura     # banda della VRAM e GFLOPS, temperatura
tools/gpu-amd.sh http://<ip> clock      # motore al livello massimo (dopo "tabelle")
tools/gpu-amd.sh http://<ip> clock-memoria   # memoria al livello massimo
tools/gpu-amd.sh http://<ip> ventola    # ventola governata dalla temperatura (la attiva anche clock)
tools/gpu-amd.sh http://<ip> carico     # 60 s di calcolo continuo: temperatura e ventola ogni 10 s
tools/gpu-amd.sh http://<ip> sistema    # la GPU legge e scrive la RAM di sistema: banda PCIe e verifica
tools/gpu-amd.sh http://<ip> matvec     # prodotto matrice x vettore Q8_0 sulla GPU, confronto con la CPU
tools/gpu-amd.sh http://<ip> matvec-k   # prodotti Q4_K e Q6_K su matrici casuali, confronto con la CPU e banda
tools/gpu-amd.sh http://<ip> attenzione # attenzione in due passi su dati casuali, confronto con la CPU
tools/gpu-amd.sh http://<ip> modello    # modello caricato anche sulla GPU: logit e generazione contro la CPU
tools/gpu-amd.sh http://<ip> strati-20  # al prossimo caricamento al massimo 20 strati sulla GPU (strati-0: automatico)
tools/gpu-amd.sh http://<ip> salva      # firmware sull'SSD (automatico dopo "firmware" su un PC installato)
tools/gpu-amd.sh http://<ip> dimentica  # toglie i firmware dall'SSD: niente avvio automatico della GPU
tools/gpu-amd.sh http://<ip> stato      # rapporto (anche: curl http://<ip>/api/gpu)
curl -o vbios.rom http://<ip>/api/gpu/vbios && tools/atom-dis.py vbios.rom 10 riferimenti/amdgpu
```

Per provare un modello su un PC installato (download in rete locale e
caricamento, anche sulla GPU se pronta):

```sh
tools/modello-remoto.sh http://<ip> build/modelli/Qwen3-0.6B-Q8_0.gguf
tools/verifica-api.py --openai http://<ip> --ollama http://<ip>:11434
```

Su un PC installato basta inviare i firmware una volta: si salvano sull'SSD e
a ogni avvio la GPU si prepara da sola (registro: `curl http://<ip>/api/registro`).

Conviene provare con un kernel di prova (`make prova-ssd HOST=<ip> SECONDI=900`):
se la GPU si blocca, alla fine del tempo il PC torna da solo al kernel buono.
I programmi per la GPU sono in `kernel/src/gpu/*.s`; `tools/gpu-programmi.sh`
li assembla con LLVM (backend AMDGPU).
