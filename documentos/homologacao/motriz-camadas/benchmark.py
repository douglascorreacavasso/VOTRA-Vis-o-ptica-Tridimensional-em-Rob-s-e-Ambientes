"""Known authored virtual layer geometry, no external images."""
from pathlib import Path
import sys,subprocess,json,types,hashlib
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;r=D.parents[2];sys.path.insert(0,str(r))
from votra import segmentation as B
from votra.layer_review import review_virtual_layers
p=r/'votra/segmentation_original.py'
source=p.read_bytes() if p.exists() else subprocess.check_output(['git','-C',str(r),'show','6225bd77de1868ef4d37521bb28451c9cd971de1:votra/segmentation.py'])
A=types.ModuleType('votra_baseline');exec(compile(source,'baseline.py','exec'),A.__dict__)
box=(15,15,66,66)
def sample(f,i):
 y,x=np.indices((96,96));X=(x-47.5)/47.5;Y=(y-47.5)/47.5
 cx=48+i%3-1; cy=48+i%4-2
 if f==0:m=(np.maximum(abs(x-cx)-11,0)**2+(y-cy)**2<=14**2)
 elif f==1:m=((x-cx)**2+(y-cy)**2<21**2)&~((x>cx-8)&(x<cx+6)&(y>cy-5)&(y<cy+8))
 else:m=(abs(y-cy)<=20)&(abs(x-cx)<=12+.45*abs(y-cy))
 s=1 if i%2 else -1
 bg=np.stack([95+s*34*X+22*Y+18*X*Y+10*X*X,94+24*X-s*30*Y+14*Y*Y,92-26*X+33*Y+12*X*Y],axis=2)
 if i%2:bg+=28
 bg=np.rint(bg).astype(np.uint8)
 rgb=bg.copy();rgb[m]=[225,235,240] if i%2==0 else [15,10,25]
 return rgb,m,bg
def iou(a,b):return float((a&b).sum()/(a|b).sum())
rows=[]
for f in range(3):
 for i in range(6):
  rgb,m,bg=sample(f,i);x,y,w,h=box;gt=m[y:y+h,x:x+w]
  A.cv2.setRNGSeed(24);a,sa=A.segment_box(rgb,box)
  B.cv2.setRNGSeed(24);b,sb=B.segment_box(rgb,box)
  assert sa==sb and ((a is None and b is None) or np.array_equal(a,b))
  c=review_virtual_layers(rgb,box,synthetic=True)
  mask,status=B.segment_box(rgb,box,backend='motriz_layers',synthetic=True)
  assert status==c['status'] and np.array_equal(mask,c['local_mask'])
  baseline_iou=iou(a,gt) if a is not None else 0.
  # Same ROI and outside-mask pixels; analytic background only used to score.
  # A constant median baseline when no foreground mask, use only box exterior.
  fm=np.zeros(m.shape,bool)
  if a is not None:fm[y:y+h,x:x+w]=a
  else:fm[y:y+h,x:x+w]=True
  base=np.median(rgb[~fm],axis=0)
  base_mae=float(np.abs(bg[m].astype(float)-base).mean())
  if mask is not None:
   x0,y0,w0,h0=c['crop_xywh']; gt_crop=m[y0:y0+h0,x0:x0+w0]
   err=float(np.abs(bg[y0:y0+h0,x0:x0+w0][gt_crop].astype(float)-c['estimated_background'][gt_crop]).mean())
   iou_c=iou(mask,gt)
   assert np.array_equal(c['composite'][c['mask_crop']],rgb[y0:y0+h0,x0:x0+w0][c['mask_crop']])
  else:err=None;iou_c=0.
  rows.append(dict(family=f,index=i,split='holdout' if i>=2 else 'calib',base_iou=baseline_iou,cpu_iou=iou_c,baseline_mae_rgb=base_mae,cpu_mae_rgb=err,status=status))
# Explicit rejection paths.
guards={}
def guard(name,img,b=box,**kw):
 try:guards[name]=review_virtual_layers(img,b,**kw)['status']
 except ValueError as e:guards[name]=str(e)
rgb,m,bg=sample(2,5)
guard('origin',rgb,synthetic=False);guard('uniform',np.full_like(rgb,127),synthetic=True)
guard('low_contrast',np.repeat(np.where(m,109,100)[:,:,None],3,axis=2).astype(np.uint8),synthetic=True)
guard('invalid_roi',rgb,(0,0,5,5),synthetic=True);guard('clipped',rgb,(40,40,28,28),synthetic=True)
a=np.zeros_like(rgb);a[25:37,25:37]=240;a[55:67,55:67]=240;guard('fragmented',a,synthetic=True)
a=rgb.copy();y,x=np.indices(m.shape);a[~m]=np.repeat(np.where((x+y)%2,148,65)[:,:,None],3,axis=2)[~m];guard('nonquadratic_bg',a,synthetic=True)
assert all(s!='virtual_layers_candidate' for s in guards.values()),guards
# Separate process blocks CV2 import and uses actual CLI.
Image.fromarray(rgb).save(D/'input.png')
code="""import sys,importlib.abc,runpy
class NoCV(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname=='cv2' or fullname.startswith('cv2.'): raise ImportError('blocked cv2')
sys.meta_path.insert(0,NoCV());sys.path.insert(0,sys.argv.pop(1));sys.path.insert(0,sys.argv.pop(1))
from votra.segmentation import segment_box
import numpy as np
assert segment_box(np.zeros((96,96,3),np.uint8),(15,15,66,66))[1]=='opencv_unavailable'
sys.argv=['votra.layer_review',*sys.argv[1:]]
runpy.run_module('votra.layer_review',run_name='__main__')
"""
dep=str(Path(np.__file__).resolve().parent.parent)
q=subprocess.run([sys.executable,'-B','-I','-c',code,str(r),dep,str(D/'input.png'),'--box',*map(str,box),'--synthetic','--out',str(D/'cli')],capture_output=True,text=True)
assert q.returncode==0,q.stderr
cli=np.asarray(Image.open(D/'cli/local_mask.png'))>0;out=review_virtual_layers(rgb,box,synthetic=True)
assert np.array_equal(cli,out['local_mask']) and np.array_equal(np.asarray(Image.open(D/'cli/estimated_background.png')),out['estimated_background'])
h=[a for a in rows if a['split']=='holdout'];accepted=[a for a in h if a['cpu_mae_rgb'] is not None]
metrics={'holdout_total':len(h),'coverage':len(accepted),'iou_ge_095':sum(a['cpu_iou']>=.95 for a in h),'mean_base_iou':float(np.mean([a['base_iou'] for a in h])),'mean_cpu_iou':float(np.mean([a['cpu_iou'] for a in h])),'mean_base_mae_on_accepted':float(np.mean([a['baseline_mae_rgb'] for a in accepted])),'mean_cpu_mae_on_accepted':float(np.mean([a['cpu_mae_rgb'] for a in accepted]))}
rec={'metrics':metrics,'rows':rows,'guards':guards,'defaults_identical':18,'CLI_no_cv2_exit':q.returncode,'API_CLI_equal':True,'scope':'authored synthetic shapes only'}
(D/'receipt.json').write_text(json.dumps(rec,indent=2))
print(json.dumps({k:v for k,v in rec.items() if k!='rows'},indent=2))
assert metrics['iou_ge_095']>=11 and metrics['mean_cpu_mae_on_accepted']<=.5*metrics['mean_base_mae_on_accepted'],metrics
