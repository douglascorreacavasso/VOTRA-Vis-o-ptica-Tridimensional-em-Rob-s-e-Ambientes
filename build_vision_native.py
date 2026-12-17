"""Build a standalone CPU candidate and platform installer without replacing prior releases."""
import json
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"vision-desktop.json").read_text(encoding="utf-8"))
NAME=CFG["project"]+"-Vision-CPU"

def run(args):
    subprocess.run([str(x) for x in args],check=True,cwd=ROOT)

def build():
    work=ROOT/"native-build";work.mkdir(exist_ok=True)
    config=dict(CFG,tools=CFG["native_tools"])
    cfg=work/"native-config.json";cfg.write_text(json.dumps(config,ensure_ascii=False),encoding="utf-8")
    sys.path[:0]=[str(ROOT/p) for p in CFG["python_paths"]]
    from vision_common.branding import install_icon
    icon=work/"project.ico";install_icon(CFG["project"],icon)
    args=[sys.executable,"-m","PyInstaller","--noconfirm","--clean","--onedir","--console","--name",NAME,
          "--workpath",str(work/"work"),"--specpath",str(work),"--distpath",str(ROOT/"dist-native"),
          "--add-data",str(cfg)+os.pathsep+".","--icon",str(icon),
          "--exclude-module","torch","--exclude-module","torchvision","--exclude-module","transformers",
          "--exclude-module","timm","--exclude-module","matplotlib","--collect-submodules","vision_common",
          "--collect-all","faster_whisper","--collect-all","ctranslate2","--collect-all","av","--collect-all","docx","--collect-all","onnxruntime"]
    if importlib.util.find_spec("_sounddevice_data") is not None:
        args.extend(["--collect-all","_sounddevice_data"])
    args.extend(["--hidden-import","sounddevice"])
    for path in CFG["python_paths"]:args.extend(["--paths",str(ROOT/path)])
    for module in sorted(set(config["tools"].values())|set(config.get("native_extra",[]))):
        args.extend(["--hidden-import",module])
    run([*args,ROOT/"vision_native.py"])
    payload=ROOT/"dist-native"/NAME
    executable=payload/(NAME+(".exe" if os.name=="nt" else ""))
    if not executable.is_file():raise RuntimeError("Frozen executable missing")
    shutil.copy2(ROOT/"USO-VISION-DESKTOP.md",payload/"LEIA-ME.md")
    if os.name!="nt":
        sh='#!/bin/sh\ncd -- "$(dirname -- "$0")" || exit 1\nexec "./'+NAME+'" "$@"\n'
        for n in ("Abrir.sh","Abrir.command"):
            p=payload/n;p.write_text(sh,encoding="utf-8");p.chmod(0o755)
    return payload

def installer(payload):
    out=ROOT/"native-release";out.mkdir(exist_ok=True)
    if os.name=="nt":
        compiler=Path(os.environ.get("ProgramFiles(x86)","C:/Program Files (x86)"))/"Inno Setup 6"/"ISCC.exe"
        if not compiler.is_file():raise RuntimeError("Inno Setup required")
        iss=ROOT/"native-build"/"setup.iss"
        body=f"""[Setup]
AppId=DouglasCorreaCavasso.{NAME}.Candidate
AppName={NAME} (candidate)
AppVersion=0.3.10
AppPublisher=Douglas Correa Cavasso
DefaultDirName={{localappdata}}\\Programs\\{NAME}
DefaultGroupName={NAME}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
WizardStyle=modern
SetupIconFile={ROOT/'native-build'/'project.ico'}
Compression=lzma2/fast
SolidCompression=yes
OutputDir={out}
OutputBaseFilename={NAME}-Setup
UninstallDisplayIcon={{app}}\\{NAME}.exe
[Files]
Source: "{payload}\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{{group}}\\{NAME}"; Filename: "{{app}}\\{NAME}.exe"
"""
        iss.write_text(body,encoding="utf-8-sig");run([compiler,iss])
        setup=out/(NAME+"-Setup.exe")
        if not setup.is_file():raise RuntimeError("Installer missing")
        return setup
    tar=ROOT/"native-build"/"payload.tar.gz"
    with tarfile.open(tar,"w:gz") as t:
        for p in sorted(payload.iterdir()):t.add(p,arcname=p.name)
    setup=out/(NAME+"-Install.run")
    lines=["#!/bin/sh","set -eu",'dest=${1:-"$HOME/.local/opt/'+NAME+'"}',
           'if [ -e "$dest" ] || [ -L "$dest" ]; then echo "Choose a new installation directory" >&2; exit 1; fi',
           'mkdir -p -- "$(dirname -- "$dest")"','mkdir -- "$dest"',
           'trap \'rm -rf -- "$dest"\' EXIT HUP INT TERM',
           'tail -n +PAYLOAD_LINE "$0" | tar -xz -C "$dest"',
           'test -x "$dest/'+NAME+'"','trap - EXIT HUP INT TERM','printf "Installed: %s\\n" "$dest"','exit 0']
    # POSIX sh reads the header, exits, and never parses the archive.
    header=("\n".join(lines).replace("PAYLOAD_LINE",str(len(lines)+1))+"\n").encode()
    with setup.open("wb") as f:
        f.write(header)
        with tar.open("rb") as stream:shutil.copyfileobj(stream,f)
    setup.chmod(0o755)
    return setup

if __name__=="__main__":print(installer(build()),flush=True)
