"""Validate the installed standalone program, not the source interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent
PROJECT=json.loads((ROOT/"vision-desktop.json").read_text(encoding="utf-8"))["project"]
NAME=PROJECT+"-Vision-CPU"

def check(args,**kw):
    subprocess.run([str(x) for x in args],check=True,timeout=300,**kw)

def main():
    root=Path(tempfile.mkdtemp(prefix="vision native test "))
    target=root/"installed with spaces";evidence=ROOT/"native-evidence";evidence.mkdir(exist_ok=True)
    external=root/"user data.txt";external.write_text("preserve",encoding="utf-8")
    if os.name=="nt":
        exe=ROOT/"native-release"/(NAME+"-Setup.exe")
        check([exe,"/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART","/SP-","/NOICONS",f"/DIR={target}",f"/LOG={evidence/'install.log'}"])
        app=target/(NAME+".exe")
    else:
        check(["sh",ROOT/"native-release"/(NAME+"-Install.run"),target])
        app=target/NAME
    if not app.is_file():raise RuntimeError("Installed native executable missing")
    with (evidence/"perception-sdk-installed.json").open("wb") as report:
        check([app,"--tool","votra.perception_sdk","--self-test","--samples","10"],stdout=report)
    sdk=json.loads((evidence/"perception-sdk-installed.json").read_text(encoding="utf-8"))
    assert sdk["requests"]==10 and sdk["real_loopback"] is True
    check([app,"--smoke-tools"])
    check([app,"--smoke-gui"])
    check([app,"--smoke-media"])
    check([app,"--tool","vision_common.transcript_editor","--check-audio-backend"])
    check([app,"--tool","vision_common.hires","--backend","cpu","--out",evidence/"native-4k8k.json"])
    result=json.loads((evidence/"native-4k8k.json").read_text(encoding="utf-8"))
    assert len(result)==2 and all(r["changed_pixels"]==10000 for r in result)
    from PIL import Image
    photo=root/"foto de teste.png";Image.new("RGB",(120,80),"white").save(photo)
    import numpy as np
    depth=root/"depth.npy";np.save(depth,np.full((80,120),2.,np.float32))
    surface=evidence/"surface-installed"
    check([app,"--tool","vision_common.surface_reconstruction",photo,"--depth-npy",depth,"--intrinsics","100","100","60","40","--out",surface,"--consent"])
    sr=json.loads((surface/"manifest.json").read_text(encoding="utf-8"))
    assert sr["faces"]>0 and (surface/"surface.obj").is_file()
    check([app,"--tool","vision_common.final_tools","bridge",surface,"--out",evidence/"game-reference","--consent"])
    check([app,"--tool","vision_common.final_tools","depth-check","--out",evidence/"depth-check","--consent"])
    mining=evidence/"media-mining"
    p=subprocess.run([str(app),"--tool","vision_common.media_mining",str(photo),"--out",str(mining),"--visual-only","--consent"],timeout=180)
    # Tesseract is an external dependency; a partial OCR result is allowed, but document generation is mandatory.
    assert p.returncode in (0,2)
    import zipfile
    report=json.loads((mining/"manifest.json").read_text(encoding="utf-8"))
    assert report["files"][0]["status"] in ("completed","partial")
    assert (mining/"000001"/"original.png").is_file()
    with zipfile.ZipFile(mining/"000001"/"aula.docx") as z:assert "word/document.xml" in z.namelist()
    actual_asr=False
    if os.environ.get("VISION_NATIVE_ASR_TEST")=="1":
        # End-to-end test of the installed application with synthetic Portuguese audio.
        import wave
        wav=root/"fala.wav";video=root/"aula.mp4"
        check(["espeak-ng","-v","pt-br","-s","135","-w",wav,"Esta é uma aula de matemática. Observe o gráfico. Agora vamos analisar o resultado."])
        check(["ffmpeg","-v","error","-f","lavfi","-i","color=c=white:s=320x240:r=5","-i",wav,"-c:v","mpeg4","-c:a","aac","-shortest",video])
        check([app,"--tool","vision_common.speech_setup","prepare","--model","base","--download-model","--consent"])
        target_asr=evidence/"asr-installed"
        check([app,"--tool","vision_common.media_mining",video,"--model","base","--project",PROJECT,"--out",target_asr,"--consent"])
        f=target_asr/"000001";j=json.loads((f/"dados.json").read_text(encoding="utf-8"))
        assert j["speech"]["status"]=="ok" and len(j["speech"]["words"])>=4
        assert (f/"transcricao.txt").read_text(encoding="utf-8").strip()
        from docx import Document
        assert any(" |  FALA" in p.text for p in Document(f/"aula.docx").paragraphs)
        actual_asr=True
    if os.name=="nt":
        uninstaller=target/"unins000.exe"
        check([uninstaller,"/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART",f"/LOG={evidence/'uninstall.log'}"])
        for _ in range(30):
            if not app.exists():break
            time.sleep(.2)
        assert not app.exists()
    else:
        # Installer must refuse overwrite; manually removing only test-owned payload is the uninstall procedure.
        p=subprocess.run(["sh",str(ROOT/"native-release"/(NAME+"-Install.run")),str(target)],capture_output=True)
        assert p.returncode!=0 and app.exists()
        import shutil
        shutil.rmtree(target)
    assert external.read_text(encoding="utf-8")=="preserve"
    (evidence/"resultado.json").write_text(json.dumps(dict(project=PROJECT,install=True,gui=True,tools=True,
        actual_4k8k_cpu=True,actual_surface_obj=True,actual_media_photo_docx=True,actual_installed_asr=actual_asr,uninstall=True,external_data_preserved=True,
        native_profile="cpu_only_no_pretrained_models",signed=False),indent=2),encoding="utf-8")
    print("Native install / GUI / tools / 4K8K / uninstall: PASS",flush=True)
if __name__=="__main__":main()
