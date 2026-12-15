"""Auditoria estática local de organização — PTSA v1.0 + protocolo universal.

Ferramenta de manutenção; NÃO é instalador nem homologação.
Normas:
https://github.com/douglascorreacavasso/DOCUMENTA-O-BASE/blob/e28f1954999204e15f9242a1191fd387f0b0a67b/PROTOCOLO.md
https://github.com/douglascorreacavasso/DOCUMENTA-O-BASE/blob/52d7f741465ec755c2386f749639404910f4e2e6/PTSA_PROTOCOLO_V1.0.md

Execute com Python 3.9+ em cópia de desenvolvimento:
    python scripts/auditar_protocolos.py --perfil desktop
Perfis: desktop, web, hibrido, tecnico, indefinido. Não adivinha modalidade.
Sem rede, sem execução de binários, sem alterações no produto, sem coleta de dados.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

PROFILES = ("desktop", "web", "hibrido", "tecnico", "indefinido")
DOCS = ("documentos", "docs", "DOCUMENTACAO")
TESTS = ("testes", "tests", "test")
INSTALLER = re.compile(r"(?i)(?:instal|setup|install|update|atualiz).*\.(?:exe|msi)$")

def audit(root, profile="indefinido"):
    root = Path(root)
    checks = []
    def record(id_, state, evidence):
        checks.append({"id": id_, "estado": state, "evidencia": evidence})
    def file(name):
        p = root / name
        return p.is_file() and not p.is_symlink()
    def folder(name):
        p = root / name
        return p.is_dir() and not p.is_symlink()
    record("perfil", "observado" if profile != "indefinido" else "pendente", profile)
    record("index", "observado" if file("index.html") else "ausente", "index.html")
    record("readme", "observado" if file("README.md") else "ausente", "README.md")
    docs = [d for d in DOCS if folder(d)]
    record("documentacao", "observado" if docs else "pendente", docs)
    tests = [d for d in TESTS if folder(d)]
    record("testes", "observado" if tests else "pendente", tests)
    release = file("release.json")
    record("manifesto_release", "observado" if release else "pendente", "release.json; formatos equivalentes precisam de revisão")
    candidates = sorted(p.name for p in root.iterdir()
                        if p.is_file() and not p.is_symlink() and INSTALLER.search(p.name))
    if profile in ("web", "tecnico"):
        state = "nao_aplicavel_se_justificado"
    elif profile == "indefinido":
        state = "pendente"
    elif len(candidates) > 1:
        state = "revisar_variantes_ou_duplicacao"
    elif candidates:
        state = "candidato_nao_testado"
    else:
        state = "verificar_release_ou_instalador_ausente"
    record("instalador_windows_raiz", state, candidates)
    for check in ("instalacao_nativa", "atualizacao_mesmo_produto", "preservacao_dados",
                  "rollback", "links_e_integridade", "regressao", "auditoria_independente"):
        record(check, "nao_testado", "requer evidência de execução; inventário não aprova")
    return {"schema": 1, "perfil": profile, "homologado": False,
            "normas": ["PTSA v1.0", "Universal 2026-12-15"],
            "checks": checks}

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a = audit(root, "desktop")
        assert a["homologado"] is False
        assert next(c for c in a["checks"] if c["id"] == "index")["estado"] == "ausente"
        (root / "index.html").write_text("<html></html>", encoding="utf-8")
        (root / "Instalar_Windows.exe").write_bytes(b"fixture-not-an-installer")
        a = audit(root, "desktop")
        assert next(c for c in a["checks"] if c["id"] == "instalador_windows_raiz")["estado"] == "candidato_nao_testado"
        (root / "Atualizar.exe").write_bytes(b"fixture")
        a = audit(root, "desktop")
        assert next(c for c in a["checks"] if c["id"] == "instalador_windows_raiz")["estado"] == "revisar_variantes_ou_duplicacao"
        a = audit(root, "web")
        assert next(c for c in a["checks"] if c["id"] == "instalador_windows_raiz")["estado"] == "nao_aplicavel_se_justificado"
        assert a["homologado"] is False
    print("Autoteste estático OK (fixtures; não é teste de instalador)")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raiz", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--perfil", choices=PROFILES, default="indefinido")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    print(json.dumps(audit(args.raiz, args.perfil), ensure_ascii=True, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
