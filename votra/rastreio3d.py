"""OTA v4: track candidate regions across ordered physical frames."""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


def _detection(region):
    box = np.asarray(region['bbox_px'], dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or min(box[2:]) <= 0:
        raise ValueError('Invalid region bounding box')
    xyz = region.get('center_xyz_m')
    if xyz is not None:
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or xyz[2] <= 0:
            xyz = None
    return box, box[:2]+box[2:]/2, xyz


class SpatialTracker:
    """IDs are association hypotheses, not semantic identities. One instance per stream.

    Only enable fixed_camera for a stationary calibrated camera with consistent intrinsics.
    Timestamps are seconds; no extrapolated observation is returned during occlusion.
    """
    def __init__(self, *, fixed_camera=False, max_gap=1., gate_px=80., gate_m=.75):
        if not np.isfinite([max_gap,gate_px,gate_m]).all() or min(max_gap,gate_px,gate_m)<=0:
            raise ValueError('Invalid tracking parameters')
        self.fixed_camera=bool(fixed_camera)
        self.max_gap,self.gate_px,self.gate_m=max_gap,gate_px,gate_m
        self._tracks={}; self._next=1; self._last=None

    def invalidate_metric_history(self):
        """A camera-motion warning invalidates velocity across the affected interval."""
        for row in self._tracks.values():
            row['z']=None
            row['vz']=None

    def update(self, scene, timestamp):
        t=float(timestamp)
        if not math.isfinite(t) or (self._last is not None and t<=self._last):
            raise ValueError('Timestamps must strictly increase')
        if scene.get('source') not in ('photo','camera'):
            raise ValueError('Physical source required')
        obs=[_detection(r) for r in scene['regions']]
        metric=self.fixed_camera and scene.get('mode')=='metric_calibrated'
        obs=[(b,c,z if metric else None) for b,c,z in obs]
        labels=[r.get('label') for r in scene['regions']]
        self._last=t
        self._tracks={i:r for i,r in self._tracks.items() if t-r['t']<=self.max_gap}
        ids=sorted(self._tracks)
        cost=np.full((len(ids),len(obs)),1e6)
        for a,i in enumerate(ids):
            r=self._tracks[i]; dt=t-r['t']; pred=r['c']+r['v']*dt
            for b,(box,c,z) in enumerate(obs):
                if labels[b] is not None and r.get('label') is not None and labels[b]!=r['label']: continue
                delta=float(np.linalg.norm(c-pred))/self.gate_px
                ratio=max(np.max(box[2:]/r['box'][2:]),np.max(r['box'][2:]/box[2:]))
                if delta>1 or ratio>3: continue
                score=delta+.25*math.log(ratio)
                if z is not None and r['z'] is not None:
                    pred_z=r['z'] if r['vz'] is None else r['z']+r['vz']*dt
                    d=float(np.linalg.norm(z-pred_z))/self.gate_m
                    if d>1: continue
                    score+=d
                cost[a,b]=score
        matches={}
        if cost.size:
            rows,cols=linear_sum_assignment(cost)
            matches={int(b):ids[a] for a,b in zip(rows,cols) if cost[a,b]<1e6}
        output=[]
        for b,(box,c,z) in enumerate(obs):
            i=matches.get(b); old=self._tracks.get(i)
            if old is None:
                i=self._next; self._next+=1; v=np.zeros(2); vz=None; age=1
            else:
                dt=t-old['t']; v=(c-old['c'])/dt
                vz=(z-old['z'])/dt if z is not None and old['z'] is not None else None
                age=old['age']+1
            self._tracks[i]=dict(t=t,box=box,c=c,z=z,v=v,vz=vz,age=age,label=labels[b])
            output.append(dict(track_id=i,bbox_px=box.tolist(),observations=age,
                               center_px=c.tolist(),velocity_px_s=v.tolist() if age>1 else None,
                               center_xyz_m=z.tolist() if z is not None else None,
                               velocity_xyz_m_s=vz.tolist() if vz is not None else None,
                               speed_m_s=float(np.linalg.norm(vz)) if vz is not None else None))
        return output
