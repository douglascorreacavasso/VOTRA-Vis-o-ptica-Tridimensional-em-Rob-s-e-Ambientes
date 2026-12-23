"""Optional, conservative image-space silhouette candidates from detection boxes."""
try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np


def segment_box(rgb, box, *, backend="grabcut", synthetic=False):
    """Return a local boolean mask and status. Never claim semantic instance truth.

    GrabCut is appearance-based and may fail on low contrast or occlusion.
    Work only in a bounded crop; preserve the original image coordinates.
    """
    if backend == "motriz_layers":
        from .layer_review import review_virtual_layers
        review=review_virtual_layers(rgb,box,synthetic=synthetic)
        return review.get("local_mask"), review["status"]
    if backend != "grabcut": raise ValueError("Unknown segmentation backend")
    if cv2 is None: return None,"opencv_unavailable"
    x,y,w,h=box
    H,W=rgb.shape[:2]
    if min(w,h)<12 or x<0 or y<0 or x+w>W or y+h>H:
        return None,"too_small_or_invalid"
    pad=max(4,min(48,int(.18*max(w,h))))
    x0,y0=max(0,x-pad),max(0,y-pad)
    x1,y1=min(W,x+w+pad),min(H,y+h+pad)
    crop=np.ascontiguousarray(rgb[y0:y1,x0:x1])
    if crop.shape[0]*crop.shape[1]>1_000_000:
        return None,"crop_budget_exceeded"
    # A box covering the full crop leaves no reliable background seeds.
    if crop.shape[:2]==(h,w):
        return None,"no_background_seeds"
    rect=(x-x0,y-y0,w,h)
    mask=np.zeros(crop.shape[:2],np.uint8)
    try:
        cv2.grabCut(crop,mask,rect,np.zeros((1,65),np.float64),
                    np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None,"grabcut_failed"
    local=mask[y-y0:y-y0+h,x-x0:x-x0+w]
    fg=(local==cv2.GC_FGD)|(local==cv2.GC_PR_FGD)
    frac=float(fg.mean())
    if not .08<=frac<=.95 or fg.sum()<24:
        return None,"weak_mask_support"
    # Reject fragmented masks without a dominant connected component.
    n,labels,stats,_=cv2.connectedComponentsWithStats(fg.astype(np.uint8),connectivity=8)
    if n<2:return None,"empty_mask"
    i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    if stats[i,cv2.CC_STAT_AREA]<.8*fg.sum():
        return None,"fragmented_mask"
    fg=labels==i
    # A uniform patch is not an independently supported silhouette.
    local_rgb=rgb[y:y+h,x:x+w].astype(np.float32)
    contrast=float(np.linalg.norm(local_rgb[fg].mean(axis=0)-local_rgb[~fg].mean(axis=0)))
    if contrast<12:
        return None,"weak_appearance_contrast"
    return fg,"appearance_candidate"


def contours_for_mask(mask,x,y):
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in contours:
        if cv2.contourArea(c)<8:continue
        p=cv2.approxPolyDP(c,max(1.,.005*cv2.arcLength(c,True)),True).reshape(-1,2)
        if len(p)>=3:
            out.append((p+np.array([x,y])).tolist())
    return out
