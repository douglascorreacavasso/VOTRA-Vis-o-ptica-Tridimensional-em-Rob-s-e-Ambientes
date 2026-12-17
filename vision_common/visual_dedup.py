"""Presentation-only exact duplicate suppression; never remove source evidence."""
import hashlib
from pathlib import Path
def duplicates(folder,events):
    folder=Path(folder);result={};last=None;anchor=None;last_hash=None
    for e in events:
        name=e["frame"];p=folder/name
        eligible=e["kind"] in ("periodic_snapshot","final_frame") and not e.get("annotated") and last is not None and not last.get("annotated") and e.get("ocr",{}).get("text")==last.get("ocr",{}).get("text")
        # Hash only when a periodic/final capture can actually be redundant.
        h=None
        if eligible:
            if last_hash is None:last_hash=hashlib.sha256((folder/last["frame"]).read_bytes()).hexdigest()
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h==last_hash:result[name]=anchor
        if name not in result:anchor=name
        last=e;last_hash=h
    return result
