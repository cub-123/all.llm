#!/usr/bin/env python3
"""Prova dell'accesso sicuro di all.llm su una macchina appena avviata e senza account
(make test in QEMU): configurazione con il codice dello schermo, accesso, chiavi API,
utente senza permessi da amministratore, chiave Ollama (firma ed25519 come il client
ollama con OLLAMA_AUTH=1), uscita.

Le richieste passano da curl (--connect-to: il certificato del server ha l'IP della
macchina, la si raggiunge dalle porte inoltrate). Le firme ed25519 le fa openssl.

Uso: prova-accesso.py --log serial.log --ip 10.0.2.15 --http 127.0.0.1:18080 \\
       --https 127.0.0.1:18443 --ollama 127.0.0.1:18434 --ca ca.pem --dir cartella
"""
import argparse
import base64
import json
import os
import re
import struct
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    for a in ("--log", "--ip", "--http", "--https", "--ollama", "--ca", "--dir"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    ip = a.ip

    def curl(url, method="GET", data=None, headers=(), jar=None, save_jar=None, ca=None):
        cmd = ["curl", "-s", "--max-time", "20", "--cacert", ca or a.ca,
               "--connect-to", f"{ip}:443:{a.https}", "--connect-to", f"{ip}:11434:{a.ollama}",
               "--connect-to", f"{ip}:80:{a.http}", "-X", method, "-w", "\n%{http_code}"]
        for h in headers:
            cmd += ["-H", h]
        if data is not None:
            cmd += ["-H", "Content-Type: application/json", "--data-binary", json.dumps(data)]
        if jar:
            cmd += ["-b", jar]
        if save_jar:
            cmd += ["-c", save_jar]
        out = subprocess.run(cmd + [url], capture_output=True, text=True).stdout
        body, _, code = out.rpartition("\n")
        try:
            j = json.loads(body) if body.strip().startswith(("{", "[")) else None
        except ValueError:
            j = None
        return int(code or 0), body, j

    def fail(msg):
        print(f"PROVA FALLITA (accesso): {msg}", file=sys.stderr)
        sys.exit(1)

    def expect(what, got, want):
        if got != want:
            fail(f"{what}: risposta {got} invece di {want}")

    H, S = f"http://{ip}", f"https://{ip}"
    code, _, j = curl(f"{S}/api/accesso")
    expect("stato dell'accesso", code, 200)
    if j.get("configurato"):
        fail("la macchina risulta già configurata")

    # Codice sullo schermo (seriale): non deve finire nella console di rete né nel registro.
    log = open(a.log, encoding="utf-8", errors="replace").read()
    m = re.search(r"il codice \x1b\[1;97m(\d{4}-\d{4})", log)
    if not m:
        fail("codice di configurazione non trovato sulla seriale")
    codice = m.group(1)
    code, registro, _ = curl(f"{H}/api/registro")
    if codice in registro:
        fail("il codice di configurazione è nel registro")
    # La console di rete si ricava dopo la prova (dalla cattura): qemu.sh cerca lì questo codice.
    open(os.path.join(a.dir, "codice.txt"), "w").write(codice)

    admin = {"nome": "Ada", "cognome": "Lovelace", "utente": "admin", "password": "password-di-prova"}
    code, _, _ = curl(f"{H}/api/accesso/configura", "POST", dict(admin, codice=codice))
    expect("configurazione in chiaro (va rifiutata)", code, 403)
    code, _, _ = curl(f"{S}/api/accesso/configura", "POST", dict(admin, codice="0000-0000" if codice != "0000-0000" else "1111-1111"))
    expect("configurazione con un codice sbagliato", code, 403)
    code, _, _ = curl(f"{S}/api/accesso/configura", "POST", {"codice": codice, "utente": "admin", "password": "password-di-prova"})
    expect("configurazione senza nome e cognome (va rifiutata)", code, 400)
    jar = os.path.join(a.dir, "admin.txt")
    code, body, j = curl(f"{S}/api/accesso/configura", "POST", dict(admin, codice=codice), save_jar=jar)
    expect(f"configurazione ({body})", code, 200)

    # Da qui serve l'accesso: in chiaro la pagina rimanda all'HTTPS, il resto si rifiuta.
    code, _, _ = curl(f"{H}/")
    expect("pagina in chiaro (rinvio all'HTTPS)", code, 301)
    code, _, _ = curl(f"{H}/api/stato")
    expect("API in chiaro", code, 403)
    code, _, _ = curl(f"{H}/ca.pem")
    expect("certificato in chiaro", code, 200)
    code, body, _ = curl(f"{H}/manuale")
    expect("manuale in chiaro", code, 200)
    if "__IMPRONTA__" in body or "__MODELLI__" in body or not re.search(r"([0-9A-F]{2}:){31}[0-9A-F]{2}", body):
        fail("manuale senza l'impronta dell'autorità o con i segnaposto non sostituiti")
    code, body, _ = curl(f"{H}/ca.crt")
    expect("certificato .crt in chiaro", code, 200)
    if "-----BEGIN CERTIFICATE-----" not in body:
        fail("/ca.crt non è in PEM (update-ca-certificates di Ubuntu ignora i file DER)")
    code, _, _ = curl(f"{S}/api/stato")
    expect("stato senza accesso", code, 401)
    code, _, _ = curl(f"{S}/v1/models")
    expect("modelli senza chiave", code, 401)
    code, _, j = curl(f"{S}:11434/api/tags")
    expect("porta Ollama senza chiave", code, 401)
    if "OLLAMA_AUTH" not in (j or {}).get("status", ""):
        fail(f"401 della porta Ollama senza il campo status letto dal client ollama: {j}")
    code, _, j = curl(f"{S}/api/accesso", jar=jar)
    expect("stato con la sessione", code, 200)
    u = j.get("utente") or {}
    if not u.get("admin") or (u.get("utente"), u.get("nome"), u.get("cognome")) != ("admin", "Ada", "Lovelace"):
        fail(f"sessione dell'amministratore non riconosciuta: {j}")
    code, _, _ = curl(f"{S}/api/stato", jar=jar)
    expect("stato con la sessione", code, 200)
    code, _, _ = curl(f"{S}/api/accesso", "POST", {"utente": "admin", "password": "sbagliata"})
    expect("password sbagliata", code, 401)

    # Chiave API.
    code, _, j = curl(f"{S}/api/utente/chiavi", "POST", {"nome": "prova"}, jar=jar)
    expect("creazione della chiave API", code, 200)
    key = j["chiave"]
    auth = f"Authorization: Bearer {key}"
    code, _, _ = curl(f"{S}/v1/models", headers=[auth])
    expect("modelli con la chiave API", code, 200)
    code, _, _ = curl(f"{S}:11434/api/tags", headers=[auth])
    expect("porta Ollama con la chiave API", code, 200)
    code, _, j = curl(f"{S}/v1/models", headers=["Authorization: Bearer allm-" + "0" * 48])
    expect("chiave API sconosciuta", code, 401)
    if "error" not in (j or {}) or not isinstance(j["error"], dict):
        fail(f"errore non nel formato OpenAI: {j}")

    # Utente senza permessi da amministratore.
    code, _, _ = curl(f"{S}/api/utenti", "POST", {"nome": "Mario", "utente": "mario", "password": "password-di-mario"}, jar=jar)
    expect("creazione di un utente senza cognome (va rifiutata)", code, 400)
    code, _, _ = curl(f"{S}/api/utenti", "POST", {"nome": "Mario", "cognome": "D'Alessandro", "utente": "mario",
                                                    "password": "password-di-mario", "admin": False}, jar=jar)
    expect("creazione di un utente", code, 200)
    code, _, j = curl(f"{S}/api/utenti", jar=jar)
    m = [u for u in (j or {}).get("utenti", []) if u.get("utente") == "mario"]
    if not m or (m[0]["nome"], m[0]["cognome"], m[0]["admin"]) != ("Mario", "D'Alessandro", False):
        fail(f"utente creato con dati sbagliati: {j}")
    jar2 = os.path.join(a.dir, "mario.txt")
    code, _, _ = curl(f"{S}/api/accesso", "POST", {"utente": "mario", "password": "password-di-mario"}, save_jar=jar2)
    expect("accesso dell'utente", code, 200)
    code, _, _ = curl(f"{S}/api/stato", jar=jar2)
    expect("stato per l'utente", code, 200)
    code, _, _ = curl(f"{S}/api/registro", jar=jar2)
    expect("registro per l'utente (solo amministratore)", code, 403)
    code, _, _ = curl(f"{S}/api/utenti", jar=jar2)
    expect("elenco degli utenti per l'utente", code, 403)
    code, _, _ = curl(f"{S}/api/utente/profilo", "POST", {"nome": "Mario Luigi", "cognome": "D'Alessandro"}, jar=jar2)
    expect("profilo dell'utente", code, 200)
    code, _, j = curl(f"{S}/api/utente", jar=jar2)
    if (j or {}).get("utente", {}).get("nome") != "Mario Luigi":
        fail(f"profilo non salvato: {j}")

    # Chiave Ollama: firma ed25519 di "METODO,PERCORSO?ts=N" come il client ollama.
    pem = os.path.join(a.dir, "ollama.pem")
    subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", pem], check=True, capture_output=True)
    der = subprocess.run(["openssl", "pkey", "-in", pem, "-pubout", "-outform", "DER"], check=True, capture_output=True).stdout
    raw = der[-32:]
    blob = base64.b64encode(struct.pack(">I", 11) + b"ssh-ed25519" + struct.pack(">I", 32) + raw).decode()
    code, body, _ = curl(f"{S}/api/utente/ollama", "POST", {"chiave": f"ssh-ed25519 {blob} prova@pc"}, jar=jar2)
    expect(f"registrazione della chiave Ollama ({body})", code, 200)

    def signed(method, path, ts, tamper=False):
        msg = os.path.join(a.dir, "msg.bin")
        open(msg, "wb").write(f"{method},{path}?ts={ts}".encode())
        sig = subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", pem, "-rawin", "-in", msg], check=True, capture_output=True).stdout
        if tamper:
            sig = bytes([sig[0] ^ 1]) + sig[1:]
        return f"Authorization: {blob}:{base64.b64encode(sig).decode()}"

    ts = str(int(time.time()))
    code, _, _ = curl(f"{S}:11434/api/tags?ts={ts}", headers=[signed("GET", "/api/tags", ts)])
    expect("porta Ollama con la firma ed25519", code, 200)
    code, _, _ = curl(f"{S}:11434/api/tags?ts={ts}", headers=[signed("GET", "/api/tags", ts, tamper=True)])
    expect("firma ed25519 alterata", code, 401)
    code, _, _ = curl(f"{S}:11434/api/ps?ts={ts}", headers=[signed("GET", "/api/tags", ts)])
    expect("firma ed25519 di un altro percorso", code, 401)

    # Utente disattivato: la sua chiave non vale più. Poi l'uscita chiude la sessione.
    code, _, _ = curl(f"{S}/api/utenti/modifica", "POST", {"utente": "mario", "attivo": False}, jar=jar)
    expect("disattivazione dell'utente", code, 200)
    code, _, _ = curl(f"{S}:11434/api/tags?ts={ts}", headers=[signed("GET", "/api/tags", ts)])
    expect("chiave Ollama di un utente disattivato", code, 401)
    code, _, _ = curl(f"{S}/api/utenti/modifica", "POST", {"utente": "admin", "admin": False}, jar=jar)
    expect("togliere l'ultimo amministratore (va rifiutato)", code, 409)
    code, _, _ = curl(f"{S}/api/esci", "POST", jar=jar)
    expect("uscita", code, 200)
    code, _, _ = curl(f"{S}/api/stato", jar=jar)
    expect("stato dopo l'uscita", code, 401)
    code, _, _ = curl(f"{S}/v1/models", headers=[auth])
    expect("chiave API dopo l'uscita della sessione", code, 200)

    # Autorità: vincoli sui nomi; nuova autorità chiesta dall'amministratore (la vecchia non
    # vale più, la chiave API sì).
    def constraints(pem):
        r = subprocess.run(["openssl", "x509", "-in", pem, "-noout", "-ext", "nameConstraints"], capture_output=True, text=True)
        return r.stdout
    c = constraints(a.ca)
    # Solo nomi DNS: con vincoli sugli IP BoringSSL (Bun, servizio di OpenCode) rifiuta la catena.
    if "Permitted" not in c or "DNS:allm.local" not in c or "DNS:localhost" not in c or "IP:" in c:
        fail(f"autorità senza i vincoli sui nomi previsti (solo DNS): {c!r}")
    old_pem = open(a.ca).read().strip()
    code, _, _ = curl(f"{S}/api/accesso/autorita", "POST", {}, headers=["Authorization: Bearer allm-" + "0" * 48])
    expect("nuova autorità con una chiave sconosciuta", code, 401)
    code, _, _ = curl(f"{S}/api/accesso/autorita", "POST", {}, headers=[auth])
    expect("nuova autorità chiesta dall'amministratore", code, 202)
    new_ca = os.path.join(a.dir, "ca-nuova.pem")
    for _ in range(40):
        time.sleep(0.5)
        code, body, _ = curl(f"{H}/ca.pem")
        if code == 200 and "BEGIN CERTIFICATE" in body and body.strip() != old_pem:
            open(new_ca, "w").write(body.strip() + "\n")
            break
    else:
        fail("l'autorità non è cambiata entro 20 s")
    if "DNS:allm" not in constraints(new_ca) or "IP:" in constraints(new_ca):
        fail("nuova autorità senza i vincoli sui nomi")
    for _ in range(20):
        code, _, _ = curl(f"{S}/v1/models", headers=[auth], ca=new_ca)
        if code == 200:
            break
        time.sleep(0.5)
    expect("HTTPS con la nuova autorità", code, 200)
    code, _, _ = curl(f"{S}/v1/models", headers=[auth])
    expect("HTTPS con la vecchia autorità (va rifiutato)", code, 0)
    # Facoltativo: un eseguibile Bun (ALLM_BUN, anche quello del servizio di OpenCode con
    # BUN_BE_BUN=1) verifica la catena con BoringSSL, più severo di OpenSSL sui vincoli.
    bun = os.environ.get("ALLM_BUN")
    if bun:
        js = f"fetch('https://{a.https}/ca.pem').then(r => console.log('stato', r.status)).catch(e => console.log('errore', e.code || e.message))"
        r = subprocess.run([bun, "-e", js], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, BUN_BE_BUN="1", NODE_EXTRA_CA_CERTS=new_ca))
        if "stato 200" not in r.stdout:
            fail(f"Bun (BoringSSL) rifiuta la nuova autorità: {r.stdout.strip()} {r.stderr.strip()[:200]}")
    print("OK accesso: configurazione con il codice dello schermo (solo HTTPS, nome, cognome, nome utente), sessioni, chiave API, "
          "permessi dell'utente, chiave Ollama ed25519, rinvio all'HTTPS e rifiuto in chiaro, autorità con vincoli sui nomi e sostituibile")


if __name__ == "__main__":
    main()
