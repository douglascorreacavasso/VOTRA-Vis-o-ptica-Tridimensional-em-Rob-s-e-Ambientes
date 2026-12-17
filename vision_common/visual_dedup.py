"""Conservative presentation-only deduplication; source evidence is never changed."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

def _similar(a,b):
    # Full-resolution RGB, no rescaling: preserve small localized changes.
    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.size != ib.size or ia.width*ia.height > 20_000_000:
            return False
        aa=np.asarray(ia.convert("RGB"),dtype=np.int16)
        bb=np.asarray(ib.convert("RGB"),dtype=np.int16)
    delta=np.max(np.abs(aa-bb),axis=2)
    # Only minor codec/photometric fluctuations are eligible. A single
    # significant pixel or a concentrated change prevents suppression.
    if delta.max()>12 or delta.mean()>2.0 or np.mean(delta>4)>0.005:
        return False
    h,w=delta.shape
    for y in range(0,h,32):
        for x in range(0,w,32):
            tile=delta[y:y+32,x:x+32]
            if np.mean(tile>4)>0.02:
                return False
    return True

def duplicate_details(folder,events):
    folder=Path(folder);result={};anchor=None;anchor_hash=None
    for e in events:
        name=e["frame"];p=folder/name
        eligible=(anchor is not None and e["kind"] in ("periodic_snapshot","final_frame")
                  and not e.get("annotated") and not anchor.get("annotated")
                  and not e.get("extracted_regions") and not anchor.get("extracted_regions")
                  and e.get("ocr",{}).get("text")==anchor.get("ocr",{}).get("text")
                  and e.get("ocr",{}).get("status")==anchor.get("ocr",{}).get("status"))
        if eligible:
            try:
                if anchor_hash is None:
                    anchor_hash=hashlib.sha256((folder/anchor["frame"]).read_bytes()).digest()
                h=hashlib.sha256(p.read_bytes()).digest()
                if h==anchor_hash:
                    result[name]=(anchor["frame"],"exact")
                elif e.get("ocr",{}).get("status")=="ok" and _similar(folder/anchor["frame"],p):
                    result[name]=(anchor["frame"],"similar")
            except (OSError,ValueError):
                # Fail open for presentation: keep the figure if uncertain.
                pass
        if name not in result:
            anchor=e;anchor_hash=None
    return result

def duplicates(folder,events):
    return {name:target for name,(target,kind) in duplicate_details(folder,events).items()}
