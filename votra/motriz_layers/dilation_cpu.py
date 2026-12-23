"""NumPy binary dilation for bounded square neighborhoods; no CV2."""
import numpy as np
def valid_background(mask,margin):
    m=np.asarray(mask,bool)
    if type(margin) not in (int,np.int32,np.int64) or not 0<=margin<=16:raise ValueError('margin')
    pad=np.pad(m,margin,constant_values=False)
    k=2*margin+1
    # output exactly original shape; constant-zero outside, same binary dilation for foreground.
    return ~np.lib.stride_tricks.sliding_window_view(pad,(k,k)).any(axis=(-2,-1))
