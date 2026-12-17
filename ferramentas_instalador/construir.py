# -*- coding: utf-8 -*-
"""Gera a pasta do programa (payload) que o Inno Setup vai empacotar.

  python construir.py --projeto <pasta com instalador.json> --saida <pasta build>

Modos:
  python  PyInstaller onedir (conteúdo na mesma pasta do .exe, então __file__ continua apontando
          para a pasta do programa, como quando roda pelo .bat).
  web     copia o site e empacota o lancador_web (servidor local 127.0.0.1 + janela Edge/Chrome).
  pronto  roda o comando de build do próprio repositório e usa a pasta de saída dele.
Imprime no fim a linha PAYLOAD=<caminho>.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import configuracao  # noqa: E402

PYINSTALLER = "pyinstaller>=6.16"
IGNORAR_WEB = {".git", ".github", ".gitattributes", ".gitignore", "__pycache__", ".venv", "venv", "node_modules"}


def rodar(cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if r.returncode != 0:
        raise SystemExit(f"Falhou ({r.returncode}): {cmd[0]}")


def pip(*pacotes):
    rodar([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *pacotes])


def pyinstaller(nome, entrada, saida, janela, extras):
    trabalho = saida / "_pyinstaller"
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
           "--contents-directory", ".", "--name", nome,
           "--distpath", trabalho / "dist", "--workpath", trabalho / "work", "--specpath", trabalho / "spec"]
    cmd.append("--windowed" if janela else "--console")
    cmd += extras
    cmd.append(entrada)
    rodar(cmd)
    pasta = trabalho / "dist" / nome
    if not (pasta / f"{nome}.exe").is_file():
        raise SystemExit(f"PyInstaller não gerou {nome}.exe")
    return pasta


def modo_python(cfg, projeto, saida):
    py = cfg["python"]
    req = projeto / py["requirements"]
    if req.is_file():
        pip("-r", req)
    else:
        print(f"Aviso: {req.name} não existe; seguindo sem dependências extras.")
    pip(PYINSTALLER)
    entrada = (projeto / py["entrada"]).resolve()
    if not entrada.is_file():
        raise SystemExit(f"Entrada não encontrada: {entrada}")
    extras = ["--paths", projeto, "--paths", entrada.parent]
    for c in py["caminhos"]:
        extras += ["--paths", (projeto / c).resolve()]
    for item in py["dados"]:
        origem, destino = item.split(";", 1)
        origem_abs = (projeto / origem).resolve()
        if not origem_abs.exists():
            raise SystemExit(f"python.dados: origem inexistente {origem}")
        extras += ["--add-data", f"{origem_abs}{os.pathsep}{destino}"]
    for m in py["coletar"]:
        extras += ["--collect-all", m]
    for m in py["coletar_dados"]:
        extras += ["--collect-data", m]
    for m in py["ocultos"]:
        extras += ["--hidden-import", m]
    if cfg["icone"]:
        extras += ["--icon", (projeto / cfg["icone"]).resolve()]
    return pyinstaller(Path(cfg["executavel"]).stem, entrada, saida, bool(py["janela"]), extras)


def modo_web(cfg, projeto, saida):
    web = cfg["web"]
    raiz = (projeto / web["raiz"]).resolve()
    if not (raiz / web["indice"]).is_file():
        raise SystemExit(f"web.indice não encontrado: {raiz / web['indice']}")
    pip(PYINSTALLER)
    extras = []
    if cfg["icone"]:
        extras += ["--icon", (projeto / cfg["icone"]).resolve()]
    pasta = pyinstaller(Path(cfg["executavel"]).stem, AQUI / "lancador_web.py", saida, True, extras)
    excluir = IGNORAR_WEB | set(web["excluir"])
    saida_resolvida = saida.resolve()

    def ignorar(diretorio, nomes):
        d = Path(diretorio).resolve()
        return [n for n in nomes if n in excluir or (d / n).resolve() == saida_resolvida]

    shutil.copytree(raiz, pasta / "web", ignore=ignorar)
    (pasta / "lancador.json").write_text(json.dumps(
        {"nome": cfg["nome"], "app_id": cfg["app_id"], "pasta": cfg["pasta"], "indice": web["indice"]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return pasta


def modo_pronto(cfg, projeto, saida):
    pronto = cfg["pronto"]
    shell = "pwsh" if shutil.which("pwsh") else "powershell"
    rodar([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", pronto["comando"]], cwd=projeto)
    pasta = (projeto / pronto["pasta_saida"]).resolve()
    if not (pasta / cfg["executavel"]).is_file():
        raise SystemExit(f"pronto.pasta_saida não contém {cfg['executavel']}: {pasta}")
    return pasta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projeto", required=True)
    ap.add_argument("--saida", required=True)
    a = ap.parse_args()
    projeto = Path(a.projeto).resolve()
    saida = Path(a.saida).resolve()
    saida.mkdir(parents=True, exist_ok=True)
    cfg = configuracao.carregar(projeto / "instalador.json")
    payload = {"python": modo_python, "web": modo_web, "pronto": modo_pronto}[cfg["modo"]](cfg, projeto, saida)
    if not (payload / cfg["executavel"]).is_file():
        raise SystemExit(f"Executável ausente no pacote: {cfg['executavel']}")
    (payload / "versao.txt").write_text(cfg["versao"] + "\n", encoding="ascii")
    print(f"PAYLOAD={payload}")
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a", encoding="utf-8") as f:
            f.write(f"payload={payload}\n")


if __name__ == "__main__":
    main()
