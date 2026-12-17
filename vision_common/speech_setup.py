"""Shared local Faster-Whisper model provisioning. No media is uploaded."""
import argparse,json,os,sys
from pathlib import Path

MODELS=("tiny","base","small","medium","large-v3","large-v3-turbo")

def cache_dir():
    if os.environ.get("VISION_WHISPER_CACHE"):
        return Path(os.environ["VISION_WHISPER_CACHE"]).expanduser().resolve()
    if os.name=="nt":
        base=Path(os.environ.get("LOCALAPPDATA",str(Path.home()/"AppData"/"Local")))
    elif sys.platform=="darwin":
        base=Path.home()/"Library"/"Caches"
    else:
        base=Path(os.environ.get("XDG_CACHE_HOME",str(Path.home()/".cache")))
    return base/"VisionSuite"/"whisper"

def model_path(model,download=False):
    path=Path(model).expanduser()
    if path.is_dir():
        resolved=path.resolve()
    else:
        if model not in MODELS:raise ValueError("Escolha um modelo suportado ou uma pasta local CTranslate2.")
        from faster_whisper.utils import download_model
        try:
            resolved=Path(download_model(model,cache_dir=str(cache_dir()),local_files_only=not download))
        except Exception as exc:
            raise RuntimeError("Modelo indisponível. Prepare o modelo com download autorizado ou selecione uma pasta local válida: "+str(exc)) from exc
    for name in ("model.bin","config.json","tokenizer.json"):
        f=resolved/name
        if not f.is_file() or f.stat().st_size==0:
            raise ValueError("Modelo incompleto: "+name)
    return resolved

def load_model(model,device="cpu",download=False):
    from faster_whisper import WhisperModel
    path=model_path(model,download)
    return WhisperModel(str(path),device=device,compute_type="int8" if device=="cpu" else "float16",local_files_only=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","prepare"]);p.add_argument("--model",default="medium")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--download-model",action="store_true")
    p.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if a.download_model and (a.action!="prepare" or not a.consent):p.error("Download requires explicit consent and prepare")
    try:
        path=model_path(a.model,a.download_model)
        if a.action=="prepare":load_model(str(path),a.device,False)
        result=dict(status="ready" if a.action=="prepare" else "cached_files_present",model=a.model,
                    path=str(path),cache=str(cache_dir()),device=a.device,media_uploaded=False,
                    backend_loaded=a.action=="prepare")
        print(json.dumps(result,ensure_ascii=False),flush=True)
    except Exception as exc:
        print(json.dumps(dict(status="unavailable",model=a.model,error=str(exc),cache=str(cache_dir())),ensure_ascii=False),flush=True)
        raise SystemExit(2)
if __name__=="__main__":main()
