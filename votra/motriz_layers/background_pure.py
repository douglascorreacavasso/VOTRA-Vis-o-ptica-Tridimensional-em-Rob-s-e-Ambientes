import numpy as np
from .dilation_cpu import valid_background

def background(rgb,mask,exclude=None,margin=5):
    f=np.asarray(rgb,np.float32);m=np.asarray(mask,bool);h,w=m.shape
    if f.shape!=(h,w,3):raise ValueError('Invalid background input')
    yy,xx=np.indices(m.shape,dtype=np.float32);x=2*xx/max(w-1,1)-1;y=2*yy/max(h-1,1)-1
    X=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1)
    valid=valid_background(m,margin)
    if exclude is not None:valid&=~np.asarray(exclude,bool)
    if valid.sum()<max(40,6*3):raise ValueError('Insufficient background samples')
    A=X[valid].astype(float);B=f[valid].astype(float);weights=np.ones(len(A));ridge=np.diag([.0001,.02,.02,.15,.15,.15])
    for _ in range(6):
        q=np.linalg.solve(A.T@(A*weights[:,None])+ridge,A.T@(B*weights[:,None]));res=np.linalg.norm(B-A@q,axis=1);weights=np.minimum(1,.045/np.maximum(res,1e-6))
    pred=np.clip(X@q,0,1).astype(np.float32)
    return dict(rgb=pred,coefficients=q.tolist(),sample_count=int(valid.sum()),median_residual=float(np.median(res)),samples=valid)
