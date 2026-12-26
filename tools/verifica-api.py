#!/usr/bin/env python3
"""Verifica le API di all.llm (OpenAI Chat Completions e Responses, Ollama), con risposta
unica e a flusso.

La stessa domanda, con scelta greedy (temperatura 0), deve dare lo stesso
testo in tutti i formati.

Uso: tools/verifica-api.py --openai http://IP --ollama http://IP:11434 [--modello NOME]
     con l'accesso configurato: --openai https://IP --ollama https://IP:11434 \
       --ca allm-ca.pem --chiave allm-... (o ALLM_CHIAVE_API)
"""
import argparse
import json
import os
import ssl
import sys
import time
import urllib.request

DOMANDA = "Qual è la capitale d'Italia? Rispondi in una frase."


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai", required=True)
    ap.add_argument("--ollama", required=True)
    ap.add_argument("--modello", default="")
    ap.add_argument("--chiave", default=os.environ.get("ALLM_CHIAVE_API", ""), help="chiave API (Authorization: Bearer)")
    ap.add_argument("--ca", default="", help="certificato dell'autorità di all.llm (PEM)")
    a = ap.parse_args()
    # Chiave e certificato valgono per tutte le richieste.
    handlers = [urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=a.ca))] if a.ca else []
    opener = urllib.request.build_opener(*handlers)
    if a.chiave:
        opener.addheaders = [("Authorization", "Bearer " + a.chiave)]
    urllib.request.install_opener(opener)
    errori = []

    def check(cond, msg):
        print(("  ok   " if cond else "  ERR  ") + msg)
        if not cond:
            errori.append(msg)

    # Ollama: presenza, versione, elenco modelli.
    with urllib.request.urlopen(a.ollama + "/", timeout=30) as r:
        check(b"Ollama is running" in r.read(), "porta Ollama: 'Ollama is running'")
    check("version" in get_json(a.ollama + "/api/version"), "Ollama /api/version")
    tags = get_json(a.ollama + "/api/tags")
    nomi = [m["name"] for m in tags.get("models", [])]
    if a.modello:
        check(a.modello in nomi, f"Ollama /api/tags contiene {a.modello} ({nomi})")
    models = get_json(a.openai + "/v1/models")
    check(models.get("object") == "list", "OpenAI /v1/models")

    # CORS: richiesta preliminare del browser.
    req = urllib.request.Request(a.openai + "/v1/chat/completions", method="OPTIONS")
    with urllib.request.urlopen(req, timeout=30) as r:
        check(r.headers.get("Access-Control-Allow-Origin") == "*", "CORS su OPTIONS")

    msgs = [{"role": "user", "content": DOMANDA}]
    model = a.modello

    # 1) OpenAI, risposta unica.
    t0 = time.time()
    with post(a.openai + "/v1/chat/completions", {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 40}) as r:
        d = json.load(r)
    testo = d["choices"][0]["message"]["content"]
    check(bool(testo), f"OpenAI risposta unica ({time.time() - t0:.1f} s): {testo!r}")

    # 2) OpenAI a flusso (SSE).
    pezzi, fine, usi, solo_uso = [], False, [], False
    with post(a.openai + "/v1/chat/completions",
              {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 40, "stream": True,
               "stream_options": {"include_usage": True}}) as r:
        check(r.headers.get("Content-Type", "").startswith("text/event-stream"), "OpenAI a flusso: Content-Type SSE")
        for riga in r:
            riga = riga.decode().strip()
            if not riga.startswith("data: "):
                continue
            dati = riga[6:]
            if dati == "[DONE]":
                fine = True
                continue
            j = json.loads(dati)
            if j.get("usage"):
                usi.append(j["usage"])
            if not j["choices"]:
                solo_uso = True
                continue
            c = j["choices"][0]["delta"].get("content")
            if c:
                pezzi.append(c)
    check(fine and len(pezzi) >= 3, f"OpenAI a flusso: {len(pezzi)} pezzi e [DONE]")
    check(solo_uso and usi and usi[-1].get("prompt_tokens", 0) > 0 and usi[-1].get("completion_tokens", 0) > 0,
          f"OpenAI a flusso: token nell'ultimo pezzo (stream_options.include_usage): {usi[-1] if usi else 'mancanti'}")
    check("".join(pezzi) == testo, "OpenAI a flusso: stesso testo della risposta unica")

    # 3) Ollama /api/chat (a flusso per impostazione predefinita, NDJSON).
    righe = []
    with post(a.ollama + "/api/chat",
              {"model": model, "messages": msgs, "options": {"temperature": 0, "num_predict": 40}}) as r:
        for riga in r:
            if riga.strip():
                righe.append(json.loads(riga))
    testo_o = "".join(x.get("message", {}).get("content", "") for x in righe)
    check(len(righe) >= 4 and righe[-1].get("done") is True, f"Ollama /api/chat: {len(righe)} righe, l'ultima con done=true")
    check(testo_o == testo, "Ollama /api/chat: stesso testo")
    check(righe[-1].get("eval_count", 0) > 0, f"Ollama /api/chat: statistiche (eval_count={righe[-1].get('eval_count')})")

    # 4) Ollama /api/generate, risposta unica.
    with post(a.ollama + "/api/generate",
              {"model": model, "prompt": DOMANDA, "stream": False, "options": {"temperature": 0, "num_predict": 40}}) as r:
        g = json.load(r)
    check(g.get("done") is True and g.get("response") == testo, f"Ollama /api/generate: {g.get('response')!r}")

    # 5) OpenAI Responses (Codex CLI), risposta unica e a flusso (eventi response.*).
    with post(a.openai + "/v1/responses", {"model": model, "input": DOMANDA, "temperature": 0, "max_output_tokens": 40}) as r:
        d = json.load(r)
    testo_r = "".join(c.get("text", "") for it in d.get("output", []) if it.get("type") == "message" for c in it.get("content", []))
    check(d.get("object") == "response" and d.get("status") == "completed" and testo_r == testo,
          f"OpenAI Responses risposta unica: {testo_r!r}")
    eventi, pezzi_r, fatto, evento = [], [], None, ""
    with post(a.openai + "/v1/responses",
              {"model": model, "input": [{"role": "user", "content": [{"type": "input_text", "text": DOMANDA}]}],
               "temperature": 0, "max_output_tokens": 40, "stream": True}) as r:
        for riga in r:
            riga = riga.decode().strip()
            if riga.startswith("event: "):
                evento = riga[7:]
            elif riga.startswith("data: "):
                j = json.loads(riga[6:])
                eventi.append(j["type"])
                if j["type"] != evento:
                    errori.append(f"evento {evento} con tipo {j['type']}")
                if j["type"] == "response.output_text.delta":
                    pezzi_r.append(j["delta"])
                elif j["type"] == "response.output_item.done" and j["item"]["type"] == "message":
                    fatto = j["item"]["content"][0]["text"]
                elif j["type"] == "response.completed":
                    uso_r = j["response"].get("usage", {})
    check(eventi[:2] == ["response.created", "response.in_progress"] and eventi[-1] == "response.completed"
          and [j for j in eventi if j == "response.output_text.delta"] and eventi == sorted(eventi, key=lambda e: 0) ,
          f"OpenAI Responses a flusso: {len(eventi)} eventi, da created a completed")
    check("".join(pezzi_r) == testo and fatto == testo, "OpenAI Responses a flusso: stesso testo")
    check(uso_r.get("input_tokens", 0) > 0 and uso_r.get("output_tokens", 0) > 0, f"OpenAI Responses a flusso: token {uso_r}")

    if errori:
        print(f"VERIFICA API FALLITA: {len(errori)} errori")
        sys.exit(1)
    print("VERIFICA API SUPERATA")


if __name__ == "__main__":
    main()
