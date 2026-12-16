"""Bounded pairing of timestamped frames; clock attestation is not hardware verification."""
from collections import deque
import math
import numpy as np

class TimestampPairs:
    """Caller supplies exposure timestamps in a common clock domain and a bound on
    timestamp error per camera. Neither is independently verified by this module.
    FIFO pairing discards frames too old to match; no reuse or interpolation.
    """
    def __init__(self, *, clock_domain, max_skew_ms=10., timestamp_uncertainty_ms=0., max_buffer=4):
        if not isinstance(clock_domain,str) or not clock_domain.strip():
            raise ValueError("Explicit common clock domain required")
        if not all(math.isfinite(v) for v in (max_skew_ms,timestamp_uncertainty_ms)) or max_skew_ms<=0 or timestamp_uncertainty_ms<0 or 2*timestamp_uncertainty_ms>=max_skew_ms:
            raise ValueError("Invalid skew or uncertainty budget")
        if type(max_buffer) is not int or not 1<=max_buffer<=16:
            raise ValueError("Invalid buffer size")
        self.domain=clock_domain;self.limit=max_skew_ms;self.uncertainty=timestamp_uncertainty_ms
        self.max_buffer=max_buffer;self._queues={k:deque() for k in ("left","right")}
        self._last={k:None for k in self._queues};self._shape=None
        self.dropped={k:0 for k in self._queues};self.pairs=0

    def push(self, camera, frame, timestamp_s, *, clock_domain):
        if camera not in self._queues or clock_domain!=self.domain:
            raise ValueError("Invalid camera or clock domain")
        if isinstance(timestamp_s,bool) or not isinstance(timestamp_s,(int,float)) or not math.isfinite(timestamp_s) or (self._last[camera] is not None and timestamp_s<=self._last[camera]):
            raise ValueError("Per-camera timestamps must strictly increase")
        a=np.asarray(frame)
        if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or not a.size or a.shape[0]*a.shape[1]>1920*1080 or (self._shape is not None and a.shape!=self._shape):
            raise ValueError("Matching BGR uint8 frames up to 1080p required")
        self._shape=a.shape;self._last[camera]=float(timestamp_s)
        q=self._queues[camera];q.append((float(timestamp_s),a.copy()))
        if len(q)>self.max_buffer: q.popleft();self.dropped[camera]+=1
        left,right=self._queues["left"],self._queues["right"]
        output=[]
        while left and right:
            tl,l=left[0];tr,r=right[0]
            skew=abs(tl-tr)*1000
            bound=skew+2*self.uncertainty
            if bound<=self.limit:
                left.popleft();right.popleft();self.pairs+=1
                output.append({"left":l,"right":r,"pair_id":self.pairs,
                    "left_timestamp_s":tl,"right_timestamp_s":tr,"reported_skew_ms":skew,
                    "conditional_skew_bound_ms":bound,"clock_domain":self.domain,
                    "hardware_sync_verified":False,"robot_control_authorized":False})
            else:
                older="left" if tl<tr else "right"
                self._queues[older].popleft();self.dropped[older]+=1
        return output

    def diagnostics(self):
        return {"schema":"votra.timestamp-pairs.v1","pairs":self.pairs,"dropped":dict(self.dropped),
                "buffered":{k:len(v) for k,v in self._queues.items()},"hardware_sync_verified":False}
