"""Opt-in VOTRA appearance experiment: authored virtual shapes only."""
import argparse,json
from pathlib import Path
import numpy as np
from .motriz_layers import motor,seg_cpu

def review_virtual_layers(rgb,box,*,synthetic=False):
    if synthetic is not True: raise ValueError("authored synthetic shapes only")
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3: raise ValueError("RGB uint8")
    H,W=rgb.shape[:2]
    if not isinstance(box,(list,tuple)) or len(box)!=4 or any(type(v) is not int for v in box): raise ValueError("integer box")
    x,y,w,h=box
    def stop(s):return {"status":s,"local_mask":None,"estimated_background":None,"scope":"virtual_shape_only"}
    if min(w,h)<12 or x<0 or y<0 or x+w>W or y+h>H: return stop("invalid_roi")
    pad=max(4,min(48,int(.18*max(w,h))))
    x0,y0=max(0,x-pad),max(0,y-pad);x1,y1=min(W,x+w+pad),min(H,y+h+pad)
    crop=rgb[y0:y1,x0:x1]
    if min(crop.shape[:2])<16 or max(crop.shape[:2])>128 or crop.shape[:2]==(h,w):return stop("crop_budget_or_background")
    gray=np.floor(crop.astype(float)@np.array([.299,.587,.114])+.5).astype(np.uint8)
    if int(gray.max())-int(gray.min())<24: return stop("weak_contrast")
    out=motor.executar({"imagem":crop})
    if out.get("estado")!="candidate_layers":return stop("motor_abstain:"+out.get("reason","unknown"))
    m=np.asarray(out["mask"],bool)
    local=m[y-y0:y-y0+h,x-x0:x-x0+w]
    if local.sum()!=m.sum() or not .08<=local.mean()<=.95 or local.sum()<24 or m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any():
        return stop("clipped_or_weak_mask")
    binary=gray>seg_cpu.otsu(gray); polarity=bool(binary[m][0])
    if any(a>=max(24,.12*m.sum()) and not np.array_equal(mask,m) and not (mask & ~m).sum()==0 for a,_,mask in seg_cpu.components(binary if polarity else ~binary)):
        return stop("fragmented_mask")
    if out["residuo"]>.035:return stop("background_model_unsupported")
    return {"status":"virtual_layers_candidate","local_mask":local,"estimated_background":np.asarray(out["fundo_estimado"],np.uint8),"composite":np.asarray(out["composite"],np.uint8),"mask_crop":m,"crop_xywh":[x0,y0,x1-x0,y1-y0],"sample_count":out["amostras"],"residual":out["residuo"],"scope":"quadratic_background_estimate_not_hidden_object","metric_depth":None,"motor_version":"0.1.1"}

def main():
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("image");p.add_argument("--box",nargs=4,type=int,required=True);p.add_argument("--synthetic",action="store_true");p.add_argument("--out",required=True)
    a=p.parse_args()
    if not a.synthetic:p.error("explicit --synthetic required")
    rgb=np.asarray(Image.open(a.image).convert("RGB")); out=review_virtual_layers(rgb,tuple(a.box),synthetic=True)
    d=Path(a.out);d.mkdir(parents=True,exist_ok=True)
    for k in ("local_mask","estimated_background","composite","mask_crop"):
        v=out.pop(k,None)
        if v is not None:Image.fromarray(v.astype(np.uint8)*255 if v.dtype==bool else v).save(d/(k+".png"))
    (d/"result.json").write_text(json.dumps(out,indent=2),encoding="utf8")
if __name__=="__main__": main()
