"""Windowed trajectory estimates from observed track positions, with explicit units."""
import math
import numpy as np

def estimate(samples, *, time_basis="frame_index_unscaled", fixed_camera=False,
             calibrated_metric=False, max_samples=120, min_samples=3, max_gap=1.):
    bases={"frame_index_unscaled","video_nominal_fps","capture_return_monotonic","declared_exposure_seconds"}
    if time_basis not in bases or type(max_samples) is not int or not 3<=max_samples<=1000 or type(min_samples) is not int or not 3<=min_samples<=max_samples or not math.isfinite(max_gap) or max_gap<=0:
        raise ValueError("Invalid trajectory configuration")
    points=[]; last=None; track_id=None; segment_count=0
    metric=(fixed_camera is True and calibrated_metric is True and time_basis!="frame_index_unscaled")
    for i,s in enumerate(samples):
        if i>=max_samples: raise ValueError("Sample budget exceeded")
        t=s["timestamp"]; identity=s["track_id"]
        if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or (last is not None and t<=last):
            raise ValueError("Strictly increasing timestamps required")
        if type(identity) is not int or identity<1 or (track_id is not None and identity!=track_id):
            raise ValueError("One candidate track identity required")
        p=np.asarray(s["center_px"],float)
        if p.shape!=(2,) or not np.isfinite(p).all() or np.any(p<0): raise ValueError("Invalid pixel position")
        xyz=None
        if metric and s.get("depth_status")=="candidate_metric_surface" and s.get("center_xyz_m") is not None:
            q=np.asarray(s["center_xyz_m"],float)
            if q.shape!=(3,) or not np.isfinite(q).all() or q[2]<=0: raise ValueError("Invalid candidate metric position")
            xyz=q
        if last is None or t-last>max_gap:
            points=[];segment_count+=1
        points.append((float(t),p,xyz));last=t;track_id=identity
    def fit(coords):
        times=np.array([p[0] for p in points],float);t=times-times.mean()
        denom=float(t@t)
        if not math.isfinite(denom) or denom<=1e-12:return None
        arr=np.asarray(coords,float);center=arr.mean(axis=0)
        velocity=(t[:,None]*(arr-center)).sum(axis=0)/denom
        residual=arr-(center+t[:,None]*velocity)
        speed=float(np.linalg.norm(velocity))
        rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
        if not np.isfinite(velocity).all() or not math.isfinite(speed) or not math.isfinite(rms): return None
        return {"velocity":velocity.tolist(),"speed":speed,"direction_unit":(velocity/speed).tolist() if speed>1e-9 else None,
                "fit_residual_rms":rms,"displacement":(arr[-1]-arr[0]).tolist()}
    pixel=fit([p[1] for p in points]) if len(points)>=min_samples else None
    spatial=fit([p[2] for p in points]) if len(points)>=min_samples and metric and all(p[2] is not None for p in points) else None
    if pixel is not None:pixel["velocity_unit"]="px/frame" if time_basis=="frame_index_unscaled" else "px/s"
    if spatial is not None:spatial["velocity_unit"]="m/s (conditional estimate)"
    return {"schema":"votra.trajectory-evidence.v1","track_id":track_id,"time_basis":time_basis,
            "segment_count":segment_count,"latest_segment_samples":len(points),
            "observed_path":[{"timestamp":p[0],"center_px":p[1].tolist(),
                              "center_xyz_m":p[2].tolist() if p[2] is not None else None} for p in points],
            "pixel_estimate":pixel,"metric_estimate":spatial,"identity_verified":False,
            "physical_velocity_verified":False,"robot_control_authorized":False}
