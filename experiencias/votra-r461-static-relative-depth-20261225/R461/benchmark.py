"""Static synthetic proof with untouched native baseline and restart."""
import sys,time,statistics,json,math,pathlib
import numpy as np
import cognitive_static as C
D=C.D;DB=D/'qa.sqlite'
def measured(fn):
 t=time.perf_counter();r=fn();return r,1000*(time.perf_counter()-t)
def stat(xs):
 s=sorted(xs);return {'n':len(s),'p50_ms':statistics.median(s),'p95_ms':s[math.ceil(.95*len(s))-1],'values_ms':xs}
def put(name,obj):
 p=D/name;p.write_text(json.dumps(obj,indent=2,ensure_ascii=True),encoding='utf-8');print(name,C.sha(p),flush=True)
def reject(fn):
 n=len(C.MODEL_CALLS);r=fn();return type(r) is dict and not r['ok'] and r['native_calls']==0 and len(C.MODEL_CALLS)==n
def compare(a,b):
 err=float(np.max(np.abs(a-b)));return {'byte_exact':C.artifact_sha(a)==C.artifact_sha(b),'max_abs':err,'equivalent':err<=1e-6}
assert C.verify()
if sys.argv[1]=='phase1':
 assert not DB.exists()
 inv=[]
 for f in C.P['fixtures']:
  p=C.fixture_path(f['id']);assert not p.exists();C.render(f).save(p);inv.append(C.fixture_metadata(f['id']))
 assert len(set(f['sha256'] for f in inv))==6
 put('FIXTURE-MANIFEST.json',inv)
 a=C.Adapter(DB,inv);base={};cold={};bt=[];ct=[];fresh=[];cache=[];details=[];neg={}
 for f in inv:
  (arr,result),ms=measured(lambda:C.run_native(f));base[f['id']]=arr;bt.append(ms);print('native',f['id'],result['quality']['verified'],flush=True)
 for f in inv:
  q=a.req(f);(r,arr),ms=measured(lambda:a.run(q));cold[f['id']]=arr;ct.append(ms);cmp=compare(base[f['id']],arr)
  details.append({'id':f['id'],'part':f['part'],'comparison':cmp,'quality':r['result']['quality'],'approved':r['ok'],'native_calls':r['native_calls'],'final':r['final']})
  print('candidate',f['id'],r['ok'],cmp['byte_exact'],flush=True)
 pos=[f for f in inv if f['part']=='train'];hold=[f for f in inv if f['part']=='holdout'];first=a.status()
 for f in pos:
  q=a.req(f);(r,arr),ms=measured(lambda:a.run(q));fresh.append({'matched':r['ok'] and r['plan_hit'] and r['native_calls']==1 and compare(cold[f['id']],arr)['equivalent'],'ms':ms})
 for f in pos:
  q=a.req(f);res,ms=measured(lambda:a.run(q,'exact_cache'))
  if type(res) is tuple:r,arr=res;ok=r['ok'] and r['native_calls']==0 and compare(cold[f['id']],arr)['byte_exact']
  else:ok=False
  cache.append({'matched':ok,'ms':ms})
 state=a.status();q=a.req(pos[0]);bads={'source':{**q,'source':'bad'},'model':{**q,'model':'bad'},'config':{**q,'param':{**q['param'],'depth_type':'metric'}},'contract':{**q,'contract':'bad'},'unknown_file':{**q,'fixture':'unknown'},'sha':{**q,'input_sha':'bad'},'part':{**q,'part':'holdout'},'goal':{**q,'goal':'unsupported'}}
 for k,b in bads.items():neg[k]=reject(lambda:a.run(b))
 neg['holdout_cache']=reject(lambda:a.run(a.req(hold[0]),'exact_cache'))
 p=C.fixture_path(pos[0]['id']);orig=p.read_bytes()
 try:
  p.write_bytes(b'corrupt synthetic bytes');neg['corrupt_fixture']=reject(lambda:a.run(q))
 finally:p.write_bytes(orig)
 route=a.route(q);row=a.db.execute('SELECT key,body,sha FROM plans WHERE route=?',(route,)).fetchone();tam=json.loads(row[1]);tam['order']=['monocular','load_rgb'];a.db.execute('UPDATE plans SET body=? WHERE key=?',(C.canon(tam),row[0]));a.db.commit()
 neg['tampered_plan']=reject(lambda:a.run(q));a.db.execute('UPDATE plans SET body=? WHERE key=?',(row[1],row[0]));a.db.commit()
 cr=a.db.execute('SELECT receipt,array_sha FROM cache WHERE route=?',(route,)).fetchone()
 if cr:
  a.db.execute("UPDATE cache SET array_sha='tampered' WHERE route=?",(route,));a.db.commit();neg['tampered_cache']=reject(lambda:a.run(q,'exact_cache'));a.db.execute('UPDATE cache SET array_sha=? WHERE route=?',(cr[1],route));a.db.commit()
  p=a.file(cr[1]);old=p.read_bytes()
  try:p.write_bytes(b'not numpy');neg['tampered_artifact']=reject(lambda:a.run(q,'exact_cache'))
  finally:p.write_bytes(old)
 else:neg['tampered_cache']=False;neg['tampered_artifact']=False
 neg['unknown_fact']=not a.factory.policy({'known':[True],'unknown':[]},'counterproof')['approved'];neg['contradictory_fact']=not a.factory.policy({'known':[True,False]},'counterproof')['approved']
 regression={'native_loader':all(C.fixture_metadata(f['id'])==f for f in inv),'native_shape':all(arr.shape==(240,320) for arr in base.values()),'source_and_weights':C.verify()}
 post=a.status();gates={'native_parity':all(d['comparison']['equivalent'] for d in details),'quality':all(d['approved'] and d['quality']['verified'] for d in details),'four_factories':all(d['final']['approved'] for d in details) and first['plans']==6,'fresh':all(r['matched'] for r in fresh) and first['graph']==state['graph']==3 and state['receipts']=={'holdout':3,'positive':6},'cache':all(r['matched'] for r in cache) and statistics.median([r['ms'] for r in cache])<statistics.median(ct[:3]),'negative':all(neg.values()) and post['graph']==state['graph'] and post['receipts']==state['receipts'],'offline':not C.BLOCKED,'regression':all(regression.values())}
 a.db.execute("INSERT INTO jobs(state,key) VALUES('queued',?)",(row[0],));a.db.commit()
 phase={'schema':'votra-r461-static-relative-proof/1','prereg_sha':C.sha(D/'PREREG.json'),'fixture_manifest_sha':C.sha(D/'FIXTURE-MANIFEST.json'),'source_sha':C.sha(D/'ocrota_depth.py'),'adapter_sha':C.sha(D/'cognitive_static.py'),'factory_revision':a.factory.revision,'model':C.MODEL_ID,'revision':C.REV,'model_files':C.PIN,'params':C.PARAM,'baseline':stat(bt),'cold':stat(ct),'fresh':stat([r['ms'] for r in fresh]),'exact_cache':stat([r['ms'] for r in cache]),'details':details,'gates':gates,'negative':neg,'regression':regression,'graph':a.status(),'shortlist':a.shortlist(76800,1.,1.),'model_calls':len(C.MODEL_CALLS),'model_runtime':C.MODEL_CALLS[-1],'offline_attempts':C.BLOCKED,'training':False,'metric_depth':False,'stable_changed':False,'await_restart':True}
 put('PHASE1.json',phase);a.close()
else:
 phase=C.read(D/'PHASE1.json');inv=C.read(D/'FIXTURE-MANIFEST.json');a=C.Adapter(DB,inv);before=a.status();matches=[]
 for f in inv:
  if f['part']!='train':continue
  res=a.run(a.req(f),'exact_cache')
  matches.append(type(res) is tuple and res[0]['ok'] and res[0]['native_calls']==0 and C.artifact_sha(res[1])==res[0]['result']['array_sha'])
 after=a.status();old=phase['graph'];ok=all(matches) and len(C.MODEL_CALLS)==0 and before==after and after['interrupted']==1 and all(after[k]==old[k] for k in ('plans','graph','edges','receipts','cache')) and C.verify()
 phase['restart']={'verified':ok,'before':before,'after':after,'model_calls':len(C.MODEL_CALLS),'cache_matches':matches};phase['gates']['restart']=ok;phase['passed']=all(phase['gates'].values());phase['await_restart']=False
 put('PROOF.json',phase);print(json.dumps({k:phase[k] for k in ('gates','passed','baseline','cold','fresh','exact_cache','graph','model_calls','negative','restart')}),flush=True);a.close()
 assert phase['passed']
