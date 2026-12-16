"""Export recognized speech as SRT and WebVTT; no invented words or times."""
import math,re,textwrap
from pathlib import Path

def stamp_ms(ms,sep):
    h,rem=divmod(ms,3600000);m,rem=divmod(rem,60000);s,ms=divmod(rem,1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"

def cues(speech):
    # Segment boundaries are authoritative, and text is never silently dropped.
    # Overlap is retained (permitted by formats), not shifted into a different speech interval.
    for i,row in enumerate(speech.get("segments",[]),1):
        a,b=row["start_s"],row["end_s"]
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a,b)) or a<0 or b<a:
            raise ValueError("Invalid subtitle timestamps")
        text=" ".join(row["text"].split())
        if not text:continue
        # Escape markup, including arrows, so literal utterances are not parsed as tags.
        text=text.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
        a,b=round(a*1000),round(b*1000)
        yield a,max(a+1,b),"\n".join(textwrap.wrap(text,width=70,break_long_words=False,break_on_hyphens=False))
def export(folder,speech):
    folder=Path(folder);rows=list(cues(speech))
    if not rows:return []
    srt=[];vtt=["WEBVTT",""]
    for i,(a,b,t) in enumerate(rows,1):
        srt.extend([str(i),f"{stamp_ms(a,',')} --> {stamp_ms(b,',')}",t,""])
        vtt.extend([str(i),f"{stamp_ms(a,'.')} --> {stamp_ms(b,'.')}",t,""])
    suffix="-parcial" if speech.get("status")!="ok" else ""
    names=[]
    for ext,lines in (("srt",srt),("vtt",vtt)):
        p=folder/("legendas"+suffix+"."+ext);p.write_text("\n".join(lines)+"\n",encoding="utf-8");names.append(p.name)
    return names
