"""Diagnostic of dominant image-plane motion, not proof of physical camera motion."""
import cv2
import numpy as np


def estimate(previous, current, tolerance_px=1.5):
    if (not isinstance(previous,np.ndarray) or not isinstance(current,np.ndarray)
        or previous.shape!=current.shape or previous.ndim!=3 or previous.shape[2]!=3
        or previous.dtype!=np.uint8 or current.dtype!=np.uint8
        or min(previous.shape[:2])<32 or not np.isfinite(tolerance_px) or tolerance_px<=0):
        raise ValueError("Aligned-size RGB uint8 frames and positive tolerance required")
    a,b=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in (previous,current)]
    result=dict(status="unknown",inliers=0,tracked=0,median_motion_px=None,affine=None)
    p=cv2.goodFeaturesToTrack(a,400,.01,7)
    if p is None or len(p)<20:return result
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None)
    if q is None or s is None:return result
    back,t,_=cv2.calcOpticalFlowPyrLK(b,a,q,None)
    if back is None or t is None:return result
    x,y,z=p.reshape(-1,2),q.reshape(-1,2),back.reshape(-1,2)
    ok=(s.ravel()>0)&(t.ravel()>0)&np.isfinite(y).all(axis=1)&(np.linalg.norm(x-z,axis=1)<=1)
    x,y=x[ok],y[ok]
    result["tracked"]=len(x)
    if len(x)<20:return result
    matrix,inliers=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.5)
    if matrix is None or inliers is None or not np.isfinite(matrix).all():return result
    good=inliers.ravel().astype(bool)
    result["inliers"]=int(good.sum())
    if good.sum()<20 or good.mean()<.65:return result
    h,w=a.shape
    xx=x[good]
    cells=set(zip((xx[:,0]*3/w).astype(int),(xx[:,1]*3/h).astype(int)))
    if len(cells)<6:return result
    corners=np.array([[0,0],[w-1,0],[0,h-1],[w-1,h-1],[w/2,h/2]],float)
    transformed=corners@matrix[:,:2].T+matrix[:,2]
    motion=float(np.median(np.linalg.norm(transformed-corners,axis=1)))
    result.update(status="dominant_motion" if motion>tolerance_px else "low_image_motion",
                  median_motion_px=motion,affine=matrix.tolist())
    return result


class MotionCheck:
    def __init__(self):
        self.previous=None

    def update(self,rgb):
        if self.previous is None or self.previous.shape!=rgb.shape:
            result=dict(status="unknown",reason="no_comparable_previous_frame")
        else:
            result=estimate(self.previous,rgb)
        self.previous=rgb.copy()
        return result
