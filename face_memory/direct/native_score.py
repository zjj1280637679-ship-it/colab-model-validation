"""Read image calls only after both stages ended. Evaluate as in score.py. No model calls."""
import json, csv, sys
from pathlib import Path
from collections import Counter
from native import decode,upper,lower,instruction,grammar,level
import score as sc
import numpy as np
base=Path(__file__).resolve().parent
load=lambda p:json.loads((base/p).read_text())
def load_grid():
 out={}
 for a in 'ANB':
  rows=[]; usage=[]
  for k in range(1,7):
   w=load(f'native/{a}{k}_u.json');r=load(f'native/{a}{k}_l.json')
   assert w['query']==upper+instruction[a] and r['query']==lower+w['out']
   assert w['seed']==7341+k and r['seed']==12283+k
   assert w['grammar']==grammar(a) and r['grammar']==grammar('F')
   assert w['images']==['../fine/obs/uref.png',f'../fine/obs/u{k}.png']
   assert r['images']==['../fine/obs/lref.png',f'../fine/obs/l{k}.png']
   us=[decode(a,row) for row in w['out'].splitlines()];rs=[decode('F',row) for row in r['out'].splitlines()]
   assert len(us)==len(rs)==16
   usage.append(dict(arm=a,rep=k,unique_notes=len(set(map(tuple,us))),unique_final=len(set(map(tuple,rs))),
                   writer_output=w['usage']['completion_tokens'],reader_output=r['usage']['completion_tokens'],
                   total_tokens=sum(x['usage']['total_tokens'] for x in (w,r))))
   for j,(u,y) in enumerate(zip(us,rs)):
    who=int(sc.perms[k-1,j]);i=int(sc.ids[who]);truth=sc.par[i]
    assert len(y)==10 and len(u)==5
    trial=dict(arm=a,rep=k-1,display=j,who=who,id=i,source=u+y[5:],out=sc.digits(y[:5]),seed=w['seed'])
    row=sc.score_trial(trial)
    row['note5']=sc.digits(u)
    row['source']=row['note5'] # No lower observation is part of the note
    row['writer_mae']=float(np.mean(np.abs(np.array(u)-truth[:5])))
    row['lower_mae']=float(np.mean(np.abs(np.array(y[5:])-truth[5:])))
    rows.append(row)
  out[a]=dict(rows=sorted(rows,key=lambda v:(v['rep'],v['who'])),usage=usage)
 return out
def single():
 rows=[]
 for j in range(16):
  who=int(sc.perms[0,j]);i=int(sc.ids[who]);gt=sc.par[i]
  y=[load(f'vision/{stage}{j:02}_0.json')['out'] for stage in 'ul']
  ys=np.array(list(''.join(y)),int)
  rows.append(dict(display=j,id=i,est=sc.digits(ys),gt=sc.digits(gt),uhit=float(np.mean(ys[:5]==gt[:5])),lhit=float(np.mean(ys[5:]==gt[5:])),fullhit=float(np.mean(ys==gt)),mae=float(np.mean(abs(ys-gt))),**sc.recognize(i,tuple(ys))))
 return rows
def tabulate(sets):
 out={'metrics':{},'contrasts':{},'efficiency':{}}
 for a,m in sets.items():
  b=m['rows']
  out['metrics'][a]={key:float(np.mean([r[key] for r in b])) for key in metrics}
  out['efficiency'][a]={key:float(np.mean([r[key] for r in m['usage']])) for key in list(m['usage'][0])[2:]}
  print(a,out['metrics'][a],out['efficiency'][a])
 for a in 'AN':
  def mat(arm,key):return np.array([r[key] for r in sets[arm]['rows']],float).reshape(6,16)
  out['contrasts']['B-'+a]={key:sc.stats((mat(a,key),mat('B',key))) for key in metrics}
 return out
metrics=['firsthit','retain','exact5','uhit','true5','lhit','fullhit','exact','mae_source','mae_upper','mae_full','writer_mae','lower_mae','vd','rmse']+[s+'_hit' for s in sc.JUDGES]
if __name__=='__main__':
 sc.OUT=base/'native_score';sc.OUT.mkdir(exist_ok=True)
 sc.galleries=sc.build_galleries()
 singles=single()
 sc.write_table('single.csv',singles)
 single_metrics={key:float(np.mean([r[key] for r in singles])) for key in ('uhit','lhit','fullhit','mae','arc33_hit','geo33_hit')}
 print('single',single_metrics,flush=True)
 if len(list((base/'native').glob('*_l.json')))==18:
  data=load_grid()
  sc.write_table('usage.csv',[r for v in data.values()for r in v['usage']])
  sc.write_table('raw.csv',[r for v in data.values()for r in v['rows']])
  summary=tabulate(data);summary['single']=single_metrics
  (sc.OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
