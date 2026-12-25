"""Single synthetic static tabletop relative-depth proof; no camera, humans, control or metric geometry."""
import os,sys,json,hashlib,pathlib,time
D=pathlib.Path(__file__).resolve().parent; M=D/'model';sys.path.insert(0,str(D/'deps'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np, torch, cv2, transformers
from PIL import Image,ImageDraw
from transformers import AutoConfig,AutoModelForDepthEstimation,AutoImageProcessor
import ocrota_depth as native
torch.set_num_threads(2);torch.set_num_interop_threads(1);assert not torch.cuda.is_available()
PIN={'model.safetensors':'3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70','config.json':'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75','preprocessor_config.json':'d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84'}
def sha(p):
 with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blob(p):
 b=p.read_bytes();return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
assert native.MODEL=='depth-anything/Depth-Anything-V2-Small-hf' and blob(D/'ocrota_depth.py')=='44ef90d62550fb9da86f4bffe9ea2e7a981983e7'
assert all(sha(M/k)==v for k,v in PIN.items())
conf=AutoConfig.from_pretrained(str(M),local_files_only=True)
assert conf.depth_estimation_type=='relative'
# Predeclare a single invented indoor still life. Polygonal box on a tabletop; no real object or person.
prereg={'schema':'votra-static-relative-depth-probe/1','source_blob':'44ef90d62550fb9da86f4bffe9ea2e7a981983e7','model_id':native.MODEL,'model_revision':'5426e4f0f36572d16453bbda7a8389317b1bef99','model_files':PIN,'scope':'one authored 320x240 static indoor geometric still life; no camera, people, tracking, metric calibration, actuators or control','gates':{'exact_model_source':True,'native_model_call':1,'device':'cpu','relative_only':True,'shape':[240,320],'finite':True,'nonconstant':True,'offline_no_attempts':True,'synthetic_ordering':'median drawn foreground box face larger than far wall median; not metric, one artificial case only'},'regions':{'foreground_box':[104,145,166,198],'far_wall':[200,20,274,64]}}
(D/'PREREG.json').write_text(json.dumps(prereg,indent=2),encoding='utf-8')
im=Image.new('RGB',(320,240),'#d8d2c5'); draw=ImageDraw.Draw(im)
draw.rectangle((0,0,319,106),fill='#d8d2c5');draw.rectangle((0,106,319,239),fill='#b3987b')
draw.polygon([(0,126),(319,126),(319,239),(0,239)],fill='#aa8059')
for y in (153,187,226): draw.line([(0,y),(319,y)],fill='#93704f',width=2)
draw.polygon([(84,143),(169,143),(196,124),(112,124)],fill='#8eb5c1')
draw.polygon([(169,143),(196,124),(196,188),(169,210)],fill='#4b7885')
draw.polygon([(84,143),(169,143),(169,210),(84,210)],fill='#6997a5')
draw.polygon([(190,192),(215,200),(180,220),(104,219),(84,211),(169,211)],fill='#896b4b')
im.save(D/'fixture-geometric.png');rgb=np.asarray(im)
# Verify exact class/config/CPU via observation wrappers only; native math unmodified.
real=AutoModelForDepthEstimation.from_pretrained;processor_real=AutoImageProcessor.from_pretrained
calls=[];blocks=[]
def model_observe(*a,**kw):
 assert pathlib.Path(a[0]).resolve()==M.resolve() and kw.get('local_files_only') is True
 obj=real(*a,**kw);calls.append({'class':type(obj).__name__,'device':str(next(obj.parameters()).device),'config_type':obj.config.depth_estimation_type,'parameters':sum(p.numel() for p in obj.parameters())})
 return obj
def proc_observe(*a,**kw):
 assert pathlib.Path(a[0]).resolve()==M.resolve() and kw.get('local_files_only') is True
 return processor_real(*a,**kw)
AutoModelForDepthEstimation.from_pretrained=model_observe
AutoImageProcessor.from_pretrained=proc_observe
def audit(event,args):
 if event.startswith('socket.') or event in ('subprocess.Popen','os.system'):
  blocks.append(event);raise PermissionError('offline static QA '+event)
sys.addaudithook(audit)
t=time.perf_counter(); depth=native.monocular(rgb,model=str(M),offline=True);elapsed=time.perf_counter()-t
finite=bool(np.isfinite(depth).all());a=float(np.median(depth[145:198,104:166]));b=float(np.median(depth[20:64,200:274]))
gates={'native_model_call':len(calls)==1 and calls[0]['device']=='cpu' and calls[0]['class']=='DepthAnythingForDepthEstimation','relative_only':calls[0]['config_type']=='relative','shape':list(depth.shape)==[240,320],'finite':finite,'nonconstant':bool(float(np.ptp(depth))>1e-6),'synthetic_ordering':a>b,'offline_no_attempts':not blocks,'exact_model_source':all(sha(M/k)==v for k,v in PIN.items()) and blob(D/'ocrota_depth.py')==prereg['source_blob']}
proof={'schema':'votra-static-relative-depth-proof/1','gates':gates,'passed':all(gates.values()),'source_blob':prereg['source_blob'],'source_sha':sha(D/'ocrota_depth.py'),'model_id':native.MODEL,'revision':prereg['model_revision'],'model_files':PIN,'download_total_bytes':sum((M/k).stat().st_size for k in PIN),'fixture_sha':sha(D/'fixture-geometric.png'),'prereg_sha':sha(D/'PREREG.json'),'model_calls':calls,'elapsed_s':elapsed,'shape':list(depth.shape),'dtype':str(depth.dtype),'finite':finite,'range':[float(depth.min()),float(depth.max())],'synthetic_region_medians':{'box':a,'wall':b},'depth_array_sha':hashlib.sha256(depth.tobytes()).hexdigest(),'runtime':{'torch':torch.__version__,'transformers':transformers.__version__,'cv2':cv2.__version__,'numpy':np.__version__},'blocked':blocks,'training':False,'metric_depth':False,'stable_changed':False}
p=D/'PROOF.json';p.write_text(json.dumps(proof,indent=2),encoding='utf-8');print(json.dumps(proof));print('proof SHA',sha(p));assert proof['passed']
