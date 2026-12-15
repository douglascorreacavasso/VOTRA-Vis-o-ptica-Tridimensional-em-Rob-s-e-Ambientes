"""OTA V6: metric relative pose from a reference RGB-D frame and a new RGB frame."""
import cv2
import numpy as np
from .visao3d import rgb_check


def _k(cam):
    return np.array([[cam.fx,0,cam.cx],[0,cam.fy,cam.cy],[0,0,1]],dtype=float)


def estimate_pose(reference, depth, current, reference_cam, current_cam, *, min_inliers=20):
    """Return reference_from_current (meters), or explicit rejection. Rectified images only.

    Assumes a static scene and optical Z in the reference camera. Does not activate sensors.
    """
    rgb_check(reference); rgb_check(current)
    z=np.asarray(depth,dtype=np.float32)
    if z.shape!=reference.shape[:2] or not isinstance(min_inliers,int) or min_inliers<8:
        raise ValueError('Invalid depth or inlier threshold')
    def reject(reason, matches=0, inliers=0):
        return dict(accepted=False,reason=reason,matches=matches,inliers=inliers,reference_from_current=None)
    orb=cv2.ORB_create(nfeatures=3000)
    a,da=orb.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_RGB2GRAY),None)
    b,db=orb.detectAndCompute(cv2.cvtColor(current,cv2.COLOR_RGB2GRAY),None)
    if da is None or db is None or min(len(da),len(db))<2:
        return reject('insufficient_texture')
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    def ratio(x,y):
        return {m.queryIdx:m.trainIdx for pair in bf.knnMatch(x,y,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
    forward,back=ratio(da,db),ratio(db,da)
    xyz=[]; uv=[]; ref_uv=[]
    h,w=z.shape
    for i,j in forward.items():
        if back.get(j)!=i: continue
        u,v=a[i].pt; x,y=round(u),round(v)
        if not (1<=x<w-1 and 1<=y<h-1): continue
        patch=z[y-1:y+2,x-1:x+2]; d=z[y,x]
        if not np.isfinite(patch).all() or np.min(patch)<=0 or np.ptp(patch)>max(.025,.03*d): continue
        xyz.append([(u-reference_cam.cx)*d/reference_cam.fx,(v-reference_cam.cy)*d/reference_cam.fy,d])
        uv.append(b[j].pt); ref_uv.append([u,v])
    n=len(xyz)
    if n<min_inliers+8: return reject('insufficient_metric_matches',n)
    xyz=np.asarray(xyz,float); uv=np.asarray(uv,float); ref_uv=np.asarray(ref_uv,float)
    order=np.random.default_rng(17).permutation(n); hold=order[::5]; train=np.setdiff1d(order,hold)
    ok,r,t,idx=cv2.solvePnPRansac(xyz[train],uv[train],_k(current_cam),None,iterationsCount=500,reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    count=0 if idx is None else len(idx)
    if not ok or count<min_inliers or count/len(train)<.5: return reject('weak_consensus',n,count)
    ids=train[idx.ravel()]
    # Reject spatially concentrated features rather than extrapolating a pose.
    if np.any(np.ptp(ref_uv[ids],axis=0)<np.array([w,h])*.2): return reject('poor_spatial_support',n,count)
    r,t=cv2.solvePnPRefineLM(xyz[ids],uv[ids],_k(current_cam),None,r,t)
    rot=cv2.Rodrigues(r)[0]; trans=t.ravel()
    pred=xyz[hold]@rot.T+trans
    projected=cv2.projectPoints(xyz[hold],r,t,_k(current_cam),None)[0].reshape(-1,2)
    err=np.linalg.norm(projected-uv[hold],axis=1)
    support=float(np.mean((err<=3)&(pred[:,2]>0)))
    if support<.65 or not np.isfinite(err).all(): return reject('heldout_validation_failed',n,count)
    pose=np.eye(4); pose[:3,:3]=rot.T; pose[:3,3]=-rot.T@trans
    return dict(accepted=True,reason=None,matches=n,inliers=count,heldout_count=len(hold),heldout_support=support,heldout_median_px=float(np.median(err)),reference_from_current=pose)
