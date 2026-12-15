"""Calibrate and rectify horizontal stereo cameras using paired chessboard photos."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .cena3d import Camera


def array(data, key, shape=None):
    a=np.asarray(data[key],dtype=np.float64)
    if (shape is not None and a.shape!=shape) or not np.isfinite(a).all():
        raise ValueError("Invalid calibration field: "+key)
    return a


class StereoProfile:
    def __init__(self,data):
        if data.get("schema")!="votra.stereo.v1":
            raise ValueError("Unsupported calibration schema")
        size=data["size"]
        if len(size)!=2 or any(type(x)!=int or x<16 for x in size):
            raise ValueError("Invalid resolution")
        self.size=tuple(size)
        self.data=data
        K1,K2=[array(data,k,(3,3)) for k in ("K1","K2")]
        D1,D2=[array(data,k).reshape(-1) for k in ("D1","D2")]
        R1,R2=[array(data,k,(3,3)) for k in ("R1","R2")]
        P1,P2=[array(data,k,(3,4)) for k in ("P1","P2")]
        for k in (K1,K2):
            if min(k[0,0],k[1,1])<=0: raise ValueError("Invalid focal length")
        for rot in (R1,R2):
            if not np.allclose(rot@rot.T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(rot),1,atol=1e-5):
                raise ValueError("Invalid rectification rotation")
        if not np.allclose(P1[2],[0,0,1,0]) or not np.allclose(P2[2],[0,0,1,0]):
            raise ValueError("Unsupported projection")
        if min(P1[0,0],P1[1,1],P2[0,0],P2[1,1])<=0 or not np.allclose([P1[0,0],P1[1,1],P1[1,2]],[P2[0,0],P2[1,1],P2[1,2]]):
            raise ValueError("Horizontal stereo with common rectified focal length required")
        if not np.allclose(P1[:,3],0) or abs(P2[1,3])>1e-6 or P2[0,3]>=0:
            raise ValueError("Stereo must be horizontal with left camera first")
        self.camera=Camera(P1[0,0],P1[1,1],P1[0,2],P1[1,2])
        self.baseline_m=float(-P2[0,3]/P2[0,0])
        self.offset_px=float(P2[0,2]-P1[0,2])
        self.maps=[cv2.initUndistortRectifyMap(k,d,rot,p[:,:3],self.size,cv2.CV_32FC1)
                   for k,d,rot,p in ((K1,D1,R1,P1),(K2,D2,R2,P2))]
        self.valid=[]
        w,h=self.size
        for x,y in self.maps:
            self.valid.append((x>=0)&(x<w-1)&(y>=0)&(y<h-1))

    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def rectify(self,left,right):
        expected=(self.size[1],self.size[0],3)
        if any(a.shape!=expected or a.dtype!=np.uint8 for a in (left,right)):
            raise ValueError("Resolution must match calibration exactly; no silent resizing")
        return tuple(cv2.remap(a,*m,cv2.INTER_LINEAR) for a,m in zip((left,right),self.maps))

    def depth(self,left,right,disparities=96):
        from .ocrota_quality import consistent_disparity
        from .ocrota_depth import metric_depth
        a,b=self.rectify(left,right)
        d=consistent_disparity(a,b,disparities)
        yy,xx=np.indices(d.shape)
        valid=self.valid[0]&np.isfinite(d)
        xr=np.rint(xx-np.where(valid,d,0)).astype(np.intp)
        valid &= (xr>=0)&(xr<d.shape[1])&self.valid[1][yy,np.clip(xr,0,d.shape[1]-1)]
        # SGBM uses a 5px block; reject near invalid remap boundaries.
        safe=[cv2.erode(v.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool) for v in self.valid]
        valid &= safe[0]&safe[1][yy,np.clip(xr,0,d.shape[1]-1)]
        d[~valid]=np.nan
        return a,metric_depth(d,self.camera.fx,self.baseline_m,self.offset_px)


def calibrate(left_dir,right_dir,cols,rows,square_m,max_rms=1.0):
    if min(cols,rows)<3 or not np.isfinite([square_m,max_rms]).all() or min(square_m,max_rms)<=0:
        raise ValueError("Invalid board parameters")
    exts={".png",".jpg",".jpeg",".bmp",".tif",".tiff"}
    def indexed(directory):
        out={}
        for p in Path(directory).iterdir():
            if p.is_file() and p.suffix.lower() in exts:
                if p.stem in out: raise ValueError("Duplicate photo stem: "+p.stem)
                out[p.stem]=p
        return out
    l,r=indexed(left_dir),indexed(right_dir)
    if set(l)!=set(r) or len(l)<12:
        raise ValueError("At least 12 pairs with matching file stems required")
    obj=np.zeros((rows*cols,3),np.float32)
    obj[:,:2]=np.mgrid[0:cols,0:rows].T.reshape(-1,2)*square_m
    world=[]; lp=[]; rp=[]; used=[]; skipped=[]; size=None
    for key in sorted(l):
        a,b=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in (l[key],r[key])]
        if a is None or b is None or a.shape!=b.shape: raise ValueError("Unreadable or mismatched pair: "+key)
        current=a.shape[::-1]
        if size is not None and size!=current: raise ValueError("All pairs must share resolution")
        size=current
        found=[cv2.findChessboardCornersSB(img,(cols,rows),flags=cv2.CALIB_CB_NORMALIZE_IMAGE) for img in (a,b)]
        if not all(ok for ok,_ in found):
            skipped.append(key);continue
        world.append(obj.copy());lp.append(found[0][1]);rp.append(found[1][1]);used.append(key)
    if len(world)<12: raise ValueError("Fewer than 12 valid chessboard pairs")
    # Hold out roughly 20% of pairs for an independent epipolar diagnostic.
    hold=list(range(0,len(world),5)); train=[i for i in range(len(world)) if i not in hold]
    def take(a): return [a[i] for i in train]
    if len(train)<9: raise ValueError("Insufficient training views")
    centers=np.array([p.mean(axis=0).ravel() for p in take(lp)])
    if np.any(np.ptp(centers,axis=0)<np.array(size)*.2):
        raise ValueError("Insufficient chessboard coverage; move target across field of view")
    w,al,ar=map(take,(world,lp,rp))
    e1,K1,D1,_,_=cv2.calibrateCamera(w,al,size,None,None)
    e2,K2,D2,_,_=cv2.calibrateCamera(w,ar,size,None,None)
    e,K1,D1,K2,D2,R,T,_,_=cv2.stereoCalibrate(w,al,ar,K1,D1,K2,D2,size,flags=cv2.CALIB_FIX_INTRINSIC)
    if not np.isfinite([e,e1,e2]).all() or max(e,e1,e2)>max_rms:
        raise ValueError("Calibration RMS exceeds threshold; retake diverse sharp synchronized views")
    R1,R2,P1,P2,_,_,_=cv2.stereoRectify(K1,D1,K2,D2,size,R,T,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    errors=[]
    for i in hold:
        a=cv2.undistortPoints(lp[i],K1,D1,R=R1,P=P1).reshape(-1,2)
        b=cv2.undistortPoints(rp[i],K2,D2,R=R2,P=P2).reshape(-1,2)
        errors.extend(np.abs(a[:,1]-b[:,1]).tolist())
    p95=float(np.percentile(errors,95))
    if not np.isfinite(p95) or p95>max_rms*2: raise ValueError("Held-out epipolar error too high")
    data=dict(schema="votra.stereo.v1",size=list(size),square_m=square_m,board=[cols,rows],
              training_pairs=[used[i] for i in train],heldout_pairs=[used[i] for i in hold],
              skipped_pairs=skipped,rms_px=dict(left=e1,right=e2,stereo=e),heldout_vertical_p95_px=p95)
    data.update({k:v.tolist() for k,v in dict(K1=K1,K2=K2,D1=D1,D2=D2,R1=R1,R2=R2,P1=P1,P2=P2).items()})
    StereoProfile(data)
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left",required=True);p.add_argument("--right",required=True)
    p.add_argument("--cols",type=int,required=True);p.add_argument("--rows",type=int,required=True)
    p.add_argument("--square-m",type=float,required=True);p.add_argument("--max-rms",type=float,default=1.)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    data=calibrate(a.left,a.right,a.cols,a.rows,a.square_m,a.max_rms)
    with Path(a.out).open("x",encoding="utf-8") as f: json.dump(data,f,indent=2,allow_nan=False)
    print("Profile saved:",a.out)


if __name__=="__main__":main()
