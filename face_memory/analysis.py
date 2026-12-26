"""Paired inference: 16 target shapes crossed with 6 observation repeats, preserving arm pairing."""
import numpy as np, csv, json, pathlib,sys
from pathlib import Path
from itertools import product
bs=30000
rng=np.random.default_rng(642912)
drawH=rng.multinomial(16,np.ones(16)/16,size=bs)/16.
drawR=rng.multinomial(6,np.ones(6)/6,size=bs)/6.
def signp(x):
 nz=np.array(x);nz=nz[np.abs(nz)>1.e-11]
 if len(nz)==0:return 1.
 p=np.arange(2**len(nz))[:,None];bits=(p>>np.arange(len(nz)))%2
 return np.mean(np.abs((bits*2-1)@nz)>=abs(nz.sum())-1.e-10)
def stats(Y):
 A,B=Y
 d=B-A
 byid=d.mean(axis=0);byrun=d.mean(axis=1)
 dist=((drawR@d)*drawH).sum(1)
 return dict(A=A.mean(),B=B.mean(),delta=d.mean(),sd_run=byrun.std(ddof=1),ci=np.percentile(dist,[2.5,97.5]).tolist(),p_id=signp(byid),p_run=signp(byrun),byA=A.mean(1).tolist(),byB=B.mean(1).tolist(),byDiff=byrun.tolist(),nB=int((d>0).sum()),nA=int((d<0).sum()),nEq=int((d==0).sum()))
def read(p):
 return list(csv.DictReader(open(p)))
def summarize(root):
 rows=read(root/'joint.csv');assert len(rows)==192
 ordered=lambda rows:sorted(rows,key=lambda r:(r['arm'],int(r['run']),int(r['who'])))
 rows=ordered(rows)
 cross=ordered([r for r in read(root/'scores.csv') if r['yaw']=='3'])
 assert all((a['run'],a['id'],a['arm'])==(b['run'],b['id'],b['arm']) for a,b in zip(rows,cross))
 def arr(key,src=rows):
  return np.array([float(r[key]) for r in src]).reshape(2,6,16)
 assert np.all(arr('id')==arr('id')[0,0,:])
 res={}
 for k in (128,33,9,64,16):
  rank=arr('rank'+str(k))
  res['top'+str(k)]=stats((rank==1).astype(float))
  res['mrr'+str(k)]=stats(1./rank)
  res['top5_'+str(k)]=stats((rank<=5).astype(float))
 res['cross128']=stats((arr('rank128',cross)==1).astype(float))
 for key in ['vd','rmse','firsthit','retain','uhit','lhit','fullhit','cos_target']:
  res[key]=stats(arr(key))
 res['exact']=stats((arr('fullhit')==1.).astype(float))
 res['time']={}
 for a in 'AB':
  tm=[r for r in read(root/'times.csv') if r['arm']==a]
  res['time'][a]={k:[float(r[k]) for r in tm] for k in ['seconds1','seconds2','mem_chars']}
  res['time'][a]['total']=[float(r['seconds1'])+float(r['seconds2']) for r in tm]
 for key in ['top128','top33','top9','vd','firsthit','retain','exact','fullhit','cross128']:
  r=res[key];print(root,key,*(round(r[k],6) for k in ('A','B','delta','p_id','p_run','sd_run')),np.round(r['ci'],6),r['nA'],r['nB'],r['nEq'])
 print('by run',res['top33']['byA'],res['top33']['byB'])
 print('time',res['time'])
 (root/'analysis.json').write_text(json.dumps(res,indent=1))
for arg in sys.argv[1:]:summarize(Path(arg)/'private')
