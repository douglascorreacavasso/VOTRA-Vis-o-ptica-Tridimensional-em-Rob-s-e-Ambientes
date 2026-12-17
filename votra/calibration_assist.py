"""Guided chessboard capture preflight; never certifies metric calibration."""
import cv2
import numpy as np
from .frame_guard import quality

class CalibrationAssist:
    def __init__(self, cols, rows, *, min_sharpness=20., min_center_shift=.08, max_pairs=100):
        if any(type(x)!=int or not 3<=x<=30 for x in (cols,rows)) or type(max_pairs)!=int or not 12<=max_pairs<=500:
            raise ValueError("Invalid board or pair limit")
        if not np.isfinite([min_sharpness,min_center_shift]).all() or min_sharpness<0 or not 0<min_center_shift<=1:
            raise ValueError("Invalid quality thresholds")
        self.board=(cols,rows); self.sharpness=min_sharpness; self.shift=min_center_shift
        self.max_pairs=max_pairs; self._samples=[]; self._size=None

    def inspect(self,left,right, *, detector=None):
        a,b=np.asarray(left),np.asarray(right)
        qa,qb=quality(a),quality(b)
        if a.shape!=b.shape or (self._size is not None and a.shape!=self._size):
            raise ValueError("Camera resolutions must match session")
        h,w=a.shape[:2]
        detector=detector or (lambda gray,board: cv2.findChessboardCornersSB(gray,board,flags=cv2.CALIB_CB_NORMALIZE_IMAGE))
        reasons=[]; points=[]
        for name,frame,q in (("left",a,qa),("right",b,qb)):
            if q["laplacian_variance"]<self.sharpness: reasons.append(name+"_low_sharpness")
            ok,p=detector(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),self.board)
            if not ok:
                reasons.append(name+"_board_not_found"); continue
            p=np.asarray(p,dtype=float).reshape(-1,2)
            if len(p)!=self.board[0]*self.board[1] or not np.isfinite(p).all() or np.any(p<0) or np.any(p>=[w,h]):
                reasons.append(name+"_invalid_corners"); continue
            center=p.mean(axis=0)/[w,h]
            spread=np.ptp(p,axis=0)/[w,h]
            points.append(np.r_[center,spread])
        if len(points)==2:
            descriptor=np.concatenate(points)
            if any(np.linalg.norm(descriptor-s)<self.shift for s in self._samples):
                reasons.append("near_duplicate_view")
        if len(self._samples)>=self.max_pairs: reasons.append("pair_limit")
        accepted=not reasons and len(points)==2
        if accepted:
            self._samples.append(descriptor); self._size=a.shape
        coverage=np.ptp(np.asarray(self._samples),axis=0).tolist() if len(self._samples)>1 else [0.]*8
        return {"schema":"votra.calibration-assist.v1","accepted_candidate":accepted,"reasons":reasons,
                "candidate_count":len(self._samples),"minimum_pair_count_reached":len(self._samples)>=12,
                "left_center_span_fraction":coverage[:2],"right_center_span_fraction":coverage[4:6],
                "left_quality":qa,"right_quality":qb,"calibration_verified":False,
                "hardware_sync_verified":False,"robot_control_authorized":False}
