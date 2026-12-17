"""Opt-in object association with motion prediction and explicit ambiguity."""
import math
import numpy as np

class ConservativeTracker:
    def __init__(self, *, gate_px=60., max_gap_s=1., ambiguity=.15, max_regions=100):
        if not all(math.isfinite(v) for v in (gate_px,max_gap_s,ambiguity)) or min(gate_px,max_gap_s)<=0 or ambiguity<0 or type(max_regions) is not int or not 1<=max_regions<=256:
            raise ValueError("Invalid tracking parameters")
        self.gate=gate_px;self.gap=max_gap_s;self.margin=ambiguity;self.limit=max_regions
        self._last=None;self._next=1;self._tracks={}

    def update(self,scene,timestamp):
        if isinstance(timestamp,bool) or not isinstance(timestamp,(int,float)) or not math.isfinite(timestamp) or (self._last is not None and timestamp<=self._last):
            raise ValueError("Strictly increasing timestamps required")
        if scene.get("source") not in ("camera","photo"): raise ValueError("Physical source required")
        rows=[]
        for r in scene["regions"]:
            if len(rows)>=self.limit: raise ValueError("Region budget exceeded")
            b=np.asarray(r["bbox_px"],float)
            if b.shape!=(4,) or not np.isfinite(b).all() or min(b[:2])<0 or min(b[2:])<=0: raise ValueError("Invalid xywh box")
            label=r.get("label")
            if label is not None and (not isinstance(label,str) or not label.strip()): raise ValueError("Invalid label")
            rows.append((b,b[:2]+b[2:]/2,label))
        old={i:s for i,s in self._tracks.items() if timestamp-s["t"]<=self.gap}
        by_old={i:[] for i in old};by_new={j:[] for j in range(len(rows))}
        for i,s in old.items():
            dt=timestamp-s["t"]; pred=s["center"]+s["velocity"]*dt
            for j,(b,c,label) in enumerate(rows):
                if label is not None and s["label"] is not None and label!=s["label"]:continue
                ratio=float(max(np.max(b[2:]/s["box"][2:]),np.max(s["box"][2:]/b[2:])))
                dist=float(np.linalg.norm(c-pred))/self.gate
                if ratio>2 or dist>1:continue
                cost=dist+.25*math.log(ratio)
                by_old[i].append((cost,j));by_new[j].append((cost,i))
        def unique(options):
            q=sorted(options)
            if not q or (len(q)>1 and q[1][0]-q[0][0]<=self.margin):return None
            return q[0][1]
        matches={}
        for j,options in by_new.items():
            i=unique(options)
            if i is not None and unique(by_old[i])==j:matches[j]=i
        tracks={};output=[]
        for j,(b,c,label) in enumerate(rows):
            i=matches.get(j);s=old.get(i)
            if s is None:
                i=self._next;self._next+=1
                age=1;velocity=np.zeros(2)
                status="ambiguous_new" if by_new[j] else "new_observation"
            else:
                age=s["age"]+1;velocity=(c-s["center"])/(timestamp-s["t"])
                status="associated_candidate"
            tracks[i]={"t":float(timestamp),"box":b,"center":c,"velocity":velocity,"label":label,"age":age}
            output.append({"track_id":i,"bbox_px":b.tolist(),"label":label,"observations":age,"status":status,
                           "center_px":c.tolist(),"velocity_px_per_time_unit":velocity.tolist() if age>1 else None,
                           "speed_m_s":None,"identity_verified":False})
        missing=[i for i in old if i not in matches.values()]
        # Only retain missing tracks without plausible matches. Never publish extrapolated objects.
        for i in missing:
            if not by_old[i]: tracks[i]=old[i]
        # Cap dormant tracks in high-churn scenes, oldest discarded first.
        dormant=sorted((i for i in tracks if i not in {r["track_id"] for r in output}),key=lambda i:tracks[i]["t"],reverse=True)
        for i in dormant[self.limit:]:del tracks[i]
        self._tracks=tracks;self._last=float(timestamp)
        return {"schema":"votra.conservative-tracking.v1","timestamp":float(timestamp),"tracks":output,
                "not_observed_ids":missing,"robot_control_authorized":False,"metric_velocity_verified":False}
