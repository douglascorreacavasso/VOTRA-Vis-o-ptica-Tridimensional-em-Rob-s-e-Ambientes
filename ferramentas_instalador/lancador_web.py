# -*- coding: utf-8 -*-
"""Lançador de programas web (HTML/JS) instalados no Windows.

Serve a pasta web/ só em 127.0.0.1 e abre numa janela própria (Edge/Chrome em modo app);
sem Edge/Chrome, usa o navegador padrão. Porta fixa por programa, então abrir de novo
reaproveita o servidor que já está no ar.

  <programa>.exe           abre
  <programa>.exe --teste   sobe o servidor, confere a página inicial e sai (0 = ok)
"""
import functools
import hashlib
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

BASE = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
CFG = {"nome": "Programa", "app_id": "programa", "pasta": "programa", "indice": "index.html"}
try:
    with open(os.path.join(BASE, "lancador.json"), encoding="utf-8") as f:
        CFG.update(json.load(f))
except (OSError, ValueError):
    pass
WEB = os.path.join(BASE, "web")
PORTA = 20000 + int(hashlib.sha256(CFG["app_id"].encode("utf-8")).hexdigest(), 16) % 9000
URL = f"http://127.0.0.1:{PORTA}/"
MARCA = "/__lancador__/" + CFG["app_id"]
OCIOSO_SEGUNDOS = 600


class Manipulador(http.server.SimpleHTTPRequestHandler):
    ultimo_acesso = time.monotonic()

    def do_GET(self):
        Manipulador.ultimo_acesso = time.monotonic()
        if self.path == MARCA:
            corpo = b"ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)
            return
        if self.path in ("/", ""):
            self.path = "/" + CFG["indice"]
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def ja_no_ar():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORTA}{MARCA}", timeout=1.5) as r:
            return r.status == 200 and r.read() == b"ok"
    except Exception:
        return False


def subir():
    handler = functools.partial(Manipulador, directory=WEB)
    servidor = http.server.ThreadingHTTPServer(("127.0.0.1", PORTA), handler)
    servidor.daemon_threads = True
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    return servidor


def navegador_app():
    candidatos = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    return next((c for c in candidatos if os.path.isfile(c)), None)


def abrir_janela():
    exe = navegador_app()
    if not exe:
        webbrowser.open(URL)
        return None
    perfil = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), CFG["pasta"], "perfil-janela")
    os.makedirs(perfil, exist_ok=True)
    return subprocess.Popen([exe, "--app=" + URL, "--user-data-dir=" + perfil, "--no-first-run",
                             "--no-default-browser-check", "--window-size=1280,860"])


def teste():
    if not os.path.isfile(os.path.join(WEB, CFG["indice"])):
        print("FALHA: índice ausente")
        return 1
    if ja_no_ar():
        print("FALHA: já existe uma instância usando a porta")
        return 1
    servidor = subir()
    try:
        with urllib.request.urlopen(URL, timeout=10) as r:
            corpo = r.read()
        ok = r.status == 200 and len(corpo) > 0
        print(("OK" if ok else "FALHA") + f": {URL} {r.status} {len(corpo)} bytes")
        return 0 if ok else 1
    finally:
        servidor.shutdown()


def principal():
    if "--teste" in sys.argv:
        return teste()
    if ja_no_ar():
        abrir_janela()
        return 0
    try:
        servidor = subir()
    except OSError:
        webbrowser.open(URL)
        return 0
    inicio = time.monotonic()
    janela = abrir_janela()
    if janela is not None:
        janela.wait()
        if time.monotonic() - inicio > 5:
            servidor.shutdown()
            return 0
    # Navegador padrão (ou janela entregue a um processo já aberto): fica no ar enquanto houver uso.
    while time.monotonic() - Manipulador.ultimo_acesso < OCIOSO_SEGUNDOS:
        time.sleep(5)
    servidor.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(principal())
