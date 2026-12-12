# Provare all.llm su un PC vero

all.llm non installa nulla sul disco del PC: si avvia dalla chiavetta e, al
riavvio successivo senza chiavetta, il PC torna al suo sistema operativo.
In questa fase non scrive sui dischi interni e non tocca la GPU (la scansione
PCI è in sola lettura).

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

## Se lo schermo resta nero

- Prova un'altra uscita video della scheda (quella usata durante il POST).
- Se c'è una porta seriale, collegala: all.llm scrive lì lo stesso testo a
  115200 baud.
- Se `boot-log.txt` è stato scritto, l'avvio è arrivato almeno fino all'uscita
  dal firmware.
