"""Build/install a versioned source desktop distribution; no administrator rights."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv
import zipfile

ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/"vision-desktop.json").read_text(encoding="utf-8"))
FILES=["vision-desktop.json","vision_install.py","launch_vision.py","requirements-vision-desktop.txt",
       "requirements-vision-full.txt","install_vision.bat","install_vision.sh","USO-VISION-DESKTOP.md"]

def sources():
    for name in FILES:
        yield ROOT/name
    for rel in CONFIG["code_dirs"]:
        p=ROOT/rel
        for f in sorted(p.rglob("*.py")):
            if "__pycache__" not in f.parts and f.is_file() and not f.is_symlink():yield f

def package(out):
    out=Path(out).resolve()
    with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sources():z.write(p,p.relative_to(ROOT).as_posix())

def install(dest,profile):
    dest=Path(dest).expanduser().resolve()
    if dest.exists():raise FileExistsError("Use a new installation directory: "+str(dest))
    if sys.version_info[:2]<(3,11):raise RuntimeError("Python 3.11+ required")
    dest.mkdir(parents=True,exist_ok=False)
    try:
        for p in sources():
            q=dest/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
        venv.EnvBuilder(with_pip=True).create(dest/".venv")
        python=dest/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
        req="requirements-vision-full.txt" if profile=="full" else "requirements-vision-desktop.txt"
        subprocess.run([str(python),"-m","pip","install","-r",str(dest/req)],check=True,cwd=dest)
        subprocess.run([str(python),str(dest/"launch_vision.py"),"--smoke-tools"],check=True,cwd=dest)
        (dest/"Abrir.bat").write_text('@echo off\n"%~dp0.venv\\Scripts\\python.exe" "%~dp0launch_vision.py" %*\n',encoding="utf-8")
        sh='#!/bin/sh\ncd -- "$(dirname -- "$0")" || exit 1\nexec ./.venv/bin/python ./launch_vision.py "$@"\n'
        for name in ("Abrir.sh","Abrir.command"):
            p=dest/name;p.write_text(sh,encoding="utf-8");p.chmod(0o755)
        (dest/"installation.json").write_text(json.dumps(dict(project=CONFIG["project"],profile=profile,
            source_distribution=True,tool_smoke_passed=True,physical_hardware_homologated=False),indent=2),encoding="utf-8")
        print("Instalado:",dest,flush=True)
    except BaseException:
        # This directory was created by this invocation; never erase an existing install.
        shutil.rmtree(dest,ignore_errors=True);raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",default=str(Path.home()/(CONFIG["project"]+"-Vision-Candidate")))
    p.add_argument("--profile",choices=["cpu","full"],default="full");p.add_argument("--package")
    a=p.parse_args()
    if a.package:package(a.package)
    else:install(a.dest,a.profile)
if __name__=="__main__":main()
