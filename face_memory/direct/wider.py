"""Exploratory 128-identity galleries. Local 33-way pairwise sensitivity and rank."""
from pathlib import Path
import json,csv
import score as sc
import numpy as np
base=Path(__file__).resolve().parent
def gallery():
 x=np.stack([sc.emb(tuple(sc.par[i]),-.38) for i in sc.gal])
 v=np.stack([sc.rig(sc.par[i])[:468] for i in sc.gal])
 return x,v
def eval128(x,v,t,i):
 t=tuple(int(k) for k in t)
 dist=1-x@sc.emb(t,-.24)
 point=np.sqrt(np.square(v-sc.rig(t)[:468]).sum(-1).mean(-1))
 return {**sc.pack(sc.rank(dist,sc.gal!=i),'arc128'),**sc.pack(sc.rank(point,sc.gal!=i),'geo128')}
def wider(folder,x,v):
 rows=list(csv.DictReader(open(folder/'raw.csv')))
 out=[]
 for r in rows:
  e={k:r[k]for k in ['arm','rep','who','id','est','gt']}
  e.update(eval128(x,v,r['est'],int(r['id'])))
  for s in ['geo33','arc33']:
   e[s+'_midrank']=float(r[s+'_rank'])+(float(r[s+'_ties'])-1)/2
   e[s+'_win']=(33-e[s+'_midrank'])/32.
  out.append(e)
 arms=sorted({r['arm']for r in rows})
 metrics=['arc128_hit','geo128_hit','arc33_midrank','geo33_midrank','arc33_win','geo33_win']
 m={}
 for a in arms:
  b=sorted([r for r in out if r['arm']==a],key=lambda r:(int(r['rep']),int(r['who'])))
  assert [int(r['id'])for r in b]==sc.ids.tolist()*6
  m[a]={k:np.array([r[k]for r in b],float).reshape(6,16)for k in metrics}
 means={a:{k:v.mean() for k,v in md.items()} for a,md in m.items()}
 for a in arms:print(folder.name,a,*[round(means[a][p],4) for p in metrics],flush=True)
 contrasts={'B-'+a:{k:sc.stats((m[a][k],m['B'][k]))for k in metrics}for a in arms if a!='B'}
 sc.OUT=folder;sc.write_table('wider.csv',out)
 ctrl=[dict(id=int(i),**eval128(x,v,sc.par[i],i))for i in sc.ids]
 sc.write_table('wider_controls.csv',ctrl)
 (folder/'wider.json').write_text(json.dumps(dict(means=means,contrasts=contrasts,controls={key:sum(r[key+'_hit'] for r in ctrl) for key in ['arc128','geo128']}),indent=2))
if __name__=='__main__':
 x,v=gallery()
 for folder in [base/'score',base/'native_score']:
  if (folder/'raw.csv').exists():wider(folder,x,v)
