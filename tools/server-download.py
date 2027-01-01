#!/usr/bin/env python3
"""Server HTTP per le prove degli scaricamenti (make test, make test-ssd).

Serve i file di una cartella con le richieste Range ("bytes=N-", risposta 206) e può
interrompere di proposito la prima richiesta completa di ogni file:

  --taglia N   dopo N byte del corpo chiude la connessione (rete caduta)
  --pausa N    dopo N byte smette di mandare e tiene la connessione aperta (server muto,
               oppure il PC che si riavvia a metà)
  --senza-range  ignora Range e risponde sempre 200 con tutto il file
  --registro F   una riga per richiesta: percorso, Range chiesto, risposta

Uso: server-download.py PORTA CARTELLA [opzioni]
"""

import argparse
import http.server
import os
import re
import socketserver
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("porta", type=int)
ap.add_argument("cartella")
ap.add_argument("--taglia", type=int, default=0)
ap.add_argument("--pausa", type=int, default=0)
ap.add_argument("--senza-range", action="store_true")
ap.add_argument("--registro", default="")
args = ap.parse_args()

base = os.path.realpath(args.cartella)
lock = threading.Lock()
interrotti = set()


def annota(riga):
    if not args.registro:
        return
    with lock, open(args.registro, "a") as f:
        f.write(riga + "\n")


class Gestore(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        nome = self.path.split("?")[0].lstrip("/")
        percorso = os.path.realpath(os.path.join(base, nome))
        if not percorso.startswith(base + os.sep) or not os.path.isfile(percorso):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            annota(f"/{nome} range=- 404")
            return
        totale = os.path.getsize(percorso)
        rng = self.headers.get("Range", "")
        m = re.fullmatch(r"bytes=(\d+)-", rng.strip())
        inizio = int(m.group(1)) if m and not args.senza_range else 0
        if inizio >= totale and totale > 0:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{totale}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            annota(f"/{nome} range={rng or '-'} 416")
            return
        if inizio > 0:
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {inizio}-{totale - 1}/{totale}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(totale - inizio))
        self.send_header("Accept-Ranges", "none" if args.senza_range else "bytes")
        self.send_header("Connection", "close")
        self.end_headers()
        # Interruzione solo alla prima richiesta completa del file.
        limite = None
        with lock:
            if inizio == 0 and (args.taglia or args.pausa) and nome not in interrotti:
                interrotti.add(nome)
                limite = args.taglia or args.pausa
        annota(f"/{nome} range={rng or '-'} {206 if inizio else 200} interrotta={'sì' if limite else 'no'}")
        inviati = 0
        with open(percorso, "rb") as f:
            f.seek(inizio)
            while True:
                n = 1 << 20
                if limite is not None:
                    n = min(n, limite - inviati)
                    if n <= 0:
                        break
                b = f.read(n)
                if not b:
                    break
                try:
                    self.wfile.write(b)
                except OSError:
                    return
                inviati += len(b)
        if limite is not None:
            if args.pausa:
                # Server muto: la connessione resta aperta finché il client non la chiude.
                fine = time.time() + 600
                while time.time() < fine:
                    time.sleep(1)
                    try:
                        self.connection.send(b"")
                    except OSError:
                        break
            self.close_connection = True
            try:
                self.connection.shutdown(2)
            except OSError:
                pass


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


print(f"server-download: porta {args.porta}, cartella {base}", file=sys.stderr)
Server(("127.0.0.1", args.porta), Gestore).serve_forever()
