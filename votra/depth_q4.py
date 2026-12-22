"""Optional Depth Anything V2 Small Q4 backend: relative inverse-depth, never metres."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
import numpy as np
from .visao3d import rgb_check

MODEL_REPO = "onnx-community/depth-anything-v2-small-ONNX"
MODEL_REVISION = "c3b67641fd837b2368757101311e5d21e511441e"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/onnx"
FILES = {
    "model_q4.onnx": (159342, "240aa10a7691795f238550b76ca45388c60f8509a449df83742924fba613a2d6"),
    "model_q4.onnx_data": (27466240, "c85da8524066a1f7e8fdfe33501688d1b7226284b362ce22c00e650a6a51d652"),
}


def _verify(path, expected):
    size, sha = expected
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Arquivo ausente ou tamanho incorreto: {path.name}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"SHA-256 incorreto: {path.name}")


def download_model(model_dir):
    """Explicit opt-in. Never substitute an unverified artifact."""
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, spec in FILES.items():
        path = root / name
        if path.exists():
            _verify(path, spec)
            continue
        tmp = None
        try:
            with urlopen(f"{MODEL_URL}/{name}", timeout=60) as response:
                with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
                    tmp = Path(f.name)
                    remaining = spec[0]
                    while remaining:
                        chunk = response.read(min(remaining, 1 << 20))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                    if response.read(1):
                        raise ValueError("Resposta excedeu tamanho fixado")
            _verify(tmp, spec)
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return root


class RelativeDepthQ4:
    """One reusable CPU session. Compatible with Engine(mono=...)."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        root = Path(model_dir)
        for name, expected in FILES.items():
            _verify(root / name, expected)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / "model_q4.onnx"), sess_options=opts,
                                            providers=["CPUExecutionProvider"])

    def predict(self, rgb):
        from PIL import Image
        rgb_check(rgb)
        h, w = rgb.shape[:2]
        k = 518 / min(h, w)
        nh, nw = (max(14, int(round(x*k/14))*14) for x in (h,w))
        if max(nh,nw) > 1260:
            raise ValueError("Imagem muito alongada para o backend Q4")
        im = np.asarray(Image.fromarray(rgb).resize((nw,nh), Image.Resampling.BICUBIC), dtype=np.float32)/255
        im = (im - np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        (z,) = self.session.run(["predicted_depth"], {"pixel_values":im.transpose(2,0,1)[None].copy()})
        if z.ndim != 3 or z.shape[0] != 1 or not np.isfinite(z).all():
            raise ValueError("Saída relativa inválida")
        return np.asarray(Image.fromarray(z[0]).resize((w,h), Image.Resampling.BILINEAR), dtype=np.float32)


def main(argv=None):
    from PIL import Image, ImageOps
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("model_dir")
    infer = sub.add_parser("infer")
    infer.add_argument("model_dir")
    infer.add_argument("image")
    infer.add_argument("--out", default="relative.npy")
    a = p.parse_args(argv)
    if a.command == "download":
        download_model(a.model_dir)
    else:
        output = Path(a.out)
        if output.suffix.lower() != ".npy" or output.name.lower() == "z_m.npy":
            p.error("Escolha arquivo .npy que não seja z_m.npy; a saída não é métrica")
        with Image.open(a.image) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        result = RelativeDepthQ4(a.model_dir).predict(rgb)
        with output.open("xb") as f:
            np.save(f, result, allow_pickle=False)
        print(json.dumps(dict(mode="relative_mono", unit=None, model_revision=MODEL_REVISION,
                              shape=list(result.shape), output=str(output))))
if __name__ == "__main__":
    main()
