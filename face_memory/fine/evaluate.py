"""Blind image matching for synthetic geometry. Feature extraction has no access to identity, rank labels or study arm."""
import numpy as np, pathlib, json, re, sys, csv, time, hashlib
from model import render,root,export_obj,rig
from judge.sface import Matcher
import cv2
cv2.setNumThreads(1)
np.set_printoptions(precision=4)
D=json.loads((root/'private/key.json').read_text()); par=np.array(D['par']);ids=np.array(D['targets']);others=np.array(D['other']);perms=np.array(D['perm'])
m=Matcher(root); store=root/'private/cache';store.mkdir(exist_ok=True,parents=True)
def extract(t,yaw,light):
 token=hashlib.blake2b(str(([int(q) for q in t],yaw,light)).encode(),digest_size=12).hexdigest()
 pf=store/(token+'.png');nf=store/(token+'.npy')
 if not nf.exists():
  pp=render(t,pf,yaw,light)
  vec=m.embed(pf,pp)
  np.save(nf,np.r_[vec,m.detect(pf)])
 v=np.load(nf)
 return v[:128],float(v[128]),pf.name
gal=np.array(D['shuffle']);g=np.stack([extract(par[i],10,-.38)[0] for i in gal])
def matches(t,yaw):
 v,detect,tag=extract(t,yaw,-.24);scores=g@v
 return gal[np.argsort(-scores)],scores,detect,tag
def grade(t,id,yaw):
 order,scores,det,token=matches(t,yaw)
 r={}
 for size in (16,64,128):
  eligible=np.r_[ids,others[:size-16]]
  rank=1+list(order[np.isin(order,eligible)]).index(id)
  r[f'rank{size}']=int(rank)
 r.update(tag=token,detect=det,cos_target=float(scores[gal==id][0]),cos_impostor=float(max(scores[gal!=id])),winner=int(order[0]))
 return r
def write(rows,name):
 with open(root/('private/'+name+'.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def control():
 print('gallery upper offdiag percentiles',np.percentile((g@g.T)[np.triu_indices(len(g),1)],[5,50,95]))
 rs=[]
 for a in [10,3]:
  for i in range(len(par)):
   r=grade(par[i],i,a) if i in ids else None
   if r is None:
    order,scores,det,tag=matches(par[i],a)
    r=dict(rank16='',rank64='',rank128=list(order).index(i)+1,tag=tag,detect=det,cos_target=float(scores[gal==i][0]),cos_impostor=float(max(scores[gal!=i])),winner=int(order[0]))
   rs.append(dict(yaw=a,id=i,target=int(i in ids),**r))
  for name,rr in [('all',[q for q in rs if q['yaw']==a]),('subset',[q for q in rs if q['yaw']==a and q['target']])]:
   print(a,name,'n',len(rr),'top1',sum(q['rank128']==1 for q in rr),'mean_det',np.mean([q['detect'] for q in rr]),'min_det',np.min([q['detect'] for q in rr]),'med Cos',np.median([q['cos_target'] for q in rr]),flush=True)
 write(rs,'controls')
def evaluate():
 rows=[];timing=[]
 for run in range(1,7):
  for arm in 'AB':
   key=arm+str(run); wd=root/'work'
   files=[wd/(key+ext) for ext in ['.mem','.audit','.models','.1sec','.2sec']]
   if not all(f.exists() for f in files):continue
   mem,audit,cand,t1,t2=[f.read_text().strip() for f in files]
   obs=[s for s in mem.splitlines() if s.strip()];print(key,'rows',len(obs),'maxmem',max(map(len,obs)))
   assert len(obs)==16 and all(s.startswith('%02d '%(i+1)) for i,s in enumerate(obs))
   audit=np.array([list(s.strip()) for s in audit.splitlines()],int); assert audit.shape==(16,5)
   pred=np.array([list(map(int,re.findall('[0-8]',s))) for s in cand.splitlines() if s.strip()]); assert pred.shape==(16,10)
   if arm=='B':assert np.array_equal(audit,np.array([list(map(int,re.findall('[0-8]',s[3:]))) for s in obs]))
   timing.append(dict(run=run,arm=arm,seconds1=float(t1),seconds2=float(t2),mem_chars=len(mem)))
   for j,t in enumerate(pred):
    who=perms[run-1,j];i=ids[who]
    gt=par[i];v=rig(t);truth=rig(gt)
    # 468 canonical correspondences. Common coordinates, no fitted registration.
    err=np.linalg.norm(v[:468]-truth[:468],axis=1)
    for yaw in [10,3]:
     score=grade(t,i,yaw)
     rows.append(dict(run=run,arm=arm,who=who,id=i,display=j+1,yaw=yaw,**score,
         est=''.join(map(str,t)),gt=''.join(map(str,gt)),upper_first=''.join(map(str,audit[j])),vd=err.mean(),rmse=np.mean(err**2)**.5,fullhit=np.mean(t==gt),uhit=np.mean(t[:5]==gt[:5]),lhit=np.mean(t[5:]==gt[5:]),retain=np.mean(t[:5]==audit[j]),firsthit=np.mean(audit[j]==gt[:5])))
 if rows:write(rows,'scores');write(timing,'times')
if __name__=='__main__':
 if 'control' in sys.argv:control()
 else:evaluate()
