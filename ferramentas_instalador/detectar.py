# -*- coding: utf-8 -*-
"""Cria o instalador.json de um projeto olhando a própria pasta (só quando ainda não existe).

  python detectar.py <pasta do projeto>

Regras, na ordem:
  1. Programa Python com tela: desktop.py, main.py, app.py, iniciar*.py, run_*.py, servidor.py, server.py
     -> modo "python" (PyInstaller), levando junto pastas de interface comuns (ui, web, interface...).
  2. Site/aplicativo HTML (index.html na raiz ou em PROGRAMA/web, web, app)
     -> modo "web" (servidor local + janela do Edge).
  3. Nada disso -> não cria; explica o que editar.
A versão vem de VERSION / versao.txt / version.txt / package.json quando existirem.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

ENTRADAS = ["desktop.py", "main.py", "app.py", "servidor.py", "server.py"]
PASTAS_DADOS = ["ui", "web", "interface", "static", "templates", "assets", "dados", "data", "PROGRAMA", "programa"]
RAIZES_WEB = [".", "PROGRAMA/web", "web", "app", "public", "site"]


def slug(texto, sep="-"):
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    t = re.sub(r"[^A-Za-z0-9]+", sep, t).strip(sep)
    return t or "Programa"


def achar_versao(pasta):
    for nome in ("VERSION", "versao.txt", "version.txt", "instaladores/versao.txt"):
        f = pasta / nome
        if f.is_file() and re.search(r"\d+\.\d+\.\d+", f.read_text(encoding="utf-8-sig", errors="ignore")):
            return {"versao_arquivo": nome}
    pkg = pasta / "package.json"
    if pkg.is_file():
        try:
            v = json.loads(pkg.read_text(encoding="utf-8-sig")).get("version", "")
            if re.fullmatch(r"\d+\.\d+\.\d+", v or "") and v != "0.0.0":
                return {"versao": v}
        except (ValueError, AttributeError):
            pass
    return {"versao": "1.0.0"}


def achar_icone(pasta):
    for padrao in ("*.ico", "packaging/*.ico", "assets/*.ico", "PROGRAMA/*.ico", "icone/*.ico"):
        for f in sorted(pasta.glob(padrao)):
            return f.relative_to(pasta).as_posix()
    return ""


def achar_entrada(pasta):
    for nome in ENTRADAS:
        if (pasta / nome).is_file():
            return nome
    for padrao in ("iniciar*.py", "run_*.py", "PROGRAMA/desktop.py", "PROGRAMA/main.py", "PROGRAMA_V1/desktop.py"):
        achados = sorted(pasta.glob(padrao))
        if achados:
            return achados[0].relative_to(pasta).as_posix()
    return None


def detectar(pasta):
    pasta = Path(pasta).resolve()
    nome = re.sub(r"[^A-Za-z0-9À-ÿ ._-]+", " ", pasta.name).strip()[:60] or "Programa"
    exe = slug(pasta.name, "_")[:50] + ".exe"
    base = {"app_id": "DouglasCorreaCavasso." + slug(pasta.name, "-")[:60], "nome": nome,
            "executavel": exe, "icone": achar_icone(pasta)}
    base.update(achar_versao(pasta))
    entrada = achar_entrada(pasta)
    if entrada:
        raiz_entrada = (pasta / entrada).parent
        dados = []
        for d in PASTAS_DADOS:
            alvo = raiz_entrada / d
            if alvo.is_dir():
                rel = alvo.relative_to(pasta).as_posix()
                dados.append(f"{rel};{alvo.relative_to(raiz_entrada).as_posix()}")
        req = "requirements.txt" if (pasta / "requirements.txt").is_file() else (
            (raiz_entrada / "requirements.txt").relative_to(pasta).as_posix() if (raiz_entrada / "requirements.txt").is_file() else "requirements.txt")
        reqf = pasta / req
        usa_webview = reqf.is_file() and "pywebview" in reqf.read_text(encoding="utf-8-sig", errors="ignore").lower()
        base.update({"modo": "python", "webview2": usa_webview,
                     "python": {"entrada": entrada, "requirements": req, "janela": True, "dados": dados}})
        return base, f"Programa Python ({entrada})"
    for raiz in RAIZES_WEB:
        if (pasta / raiz / "index.html").is_file():
            base.update({"modo": "web", "web": {"raiz": raiz, "indice": "index.html",
                                                "excluir": ["instalador_gerado", "_build_instalador", "ferramentas_instalador"]}})
            return base, f"Aplicativo HTML ({raiz}/index.html)"
    return None, "Não achei entrada Python nem index.html."


def main(argv):
    pasta = Path(argv[0] if argv else ".").resolve()
    destino = pasta / "instalador.json"
    if destino.is_file():
        print("instalador.json já existe; mantido.")
        return 0
    cfg, motivo = detectar(pasta)
    if not cfg:
        print("NAO_DETECTADO: " + motivo)
        print("Crie instalador.json manualmente (veja ferramentas_instalador/LEIA-ME.md).")
        return 3
    destino.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"instalador.json criado: {motivo} · modo {cfg['modo']} · executável {cfg['executavel']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
