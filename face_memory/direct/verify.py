"""Offline response and paired statistics audit. No model, network or rendered caches required."""
from pathlib import Path
import json,csv,os,sys
import numpy as np
base=Path(__file__).resolve().parent
os.chdir(base)
sys.path.insert(0,str(base.parent))
from analysis import stats
from inference import record
from runmore import describe
from native import decode,upper,instruction,lower,grammar
get=lambda p:json.loads(Path(p).read_text())
def table(p):return list(csv.DictReader(open(p)))
k=get('../fine/private/key.json');gt=np.array(k['par']);perms=np.array(k['perm']);ids=np.array(k['targets'])
source=get('inputs/sensor.json')
print('unique upper hypotheses',len(set(tuple(x[:5]) for x in source)))
def check(directory):
 native=directory=='native_score'
 arms='ANB' if native else 'ANBDW'
 rows=table(directory+'/raw.csv'); wider=table(directory+'/wider.csv')
 assert len(rows)==len(wider)==96*len(arms)
 summary=get(directory+'/summary.json');sm=get(directory+'/wider.json')
 joined=[]
 for x,w in zip(rows,wider):
  for key in ('arm','rep','who','id','est','gt'): assert x[key]==w[key]
  a=x['arm'];j=int(x['display']);r=int(x['rep']);i=int(x['id']);who=int(x['who'])
  assert who==perms[r if native else 0,j] and ids[who]==i
  if native:
   first=get(f'native/{a}{r+1}_u.json');last=get(f'native/{a}{r+1}_l.json')
   assert first['query']==upper+instruction[a] and last['query']==lower+first['out']
   assert first['grammar']==grammar(a) and last['grammar']==grammar('F')
   assert first['seed']==7342+r and last['seed']==12284+r
   if a=='A': assert not any(c.isdigit() for c in first['out'])
   note=decode(a,first['out'].splitlines()[j]);y=decode('F',last['out'].splitlines()[j])
  else:
   trial=get(f'results/{a}{j:02}_{r}.json');note=source[j][:5]
   assert trial['seed']==42100+37*j+r and trial['usage']['completion_tokens']==5
   assert trial['source']==source[j] and trial['note']==(record(a,source[j]) if a in 'ANB' else describe(a,source[j]))
   if a in 'ADW':assert not any(c.isdigit() for c in trial['note'])
   y=list(map(int,trial['out']))+source[j][5:]
  assert x['est']==''.join(map(str,y)) and x['gt']==''.join(map(str,gt[i]))
  y=np.array(y)
  check={'retain':np.mean(y[:5]==note),'exact5':float(np.all(y[:5]==note)),'firsthit':np.mean(gt[i][:5]==note),'fullhit':np.mean(gt[i]==y),'mae_full':np.mean(abs(gt[i]-y))}
  z=dict(x,**w)
  for label in ['arc33','geo33','arc128','geo128']:
   rank=int(z[label+'_rank']);ties=int(z[label+'_ties'])
   check[label+'_hit']=float(rank==1)/ties
   if label.endswith('33'):check[label+'_win']=(33-rank-(ties-1)/2)/32
  for name,val in check.items():assert abs(val-float(z[name]))<1e-8,(z['arm'],j,r,name,val)
  joined.append(z)
 for key in ['firsthit','retain','exact5','fullhit','mae_full','vd','arc33_hit','geo33_hit','arc128_hit','geo128_hit','arc33_win','geo33_win']:
  sec=key.startswith(('arc128','geo128')) or key.endswith('_win')
  arr={}
  for a in arms:
   cells=sorted([z for z in joined if z['arm']==a],key=lambda z:(int(z['rep']),int(z['who'])))
   assert [(int(z['rep']),int(z['who'])) for z in cells]==[(r,w) for r in range(6) for w in range(16)]
   arr[a]=np.array([float(z[key]) for z in cells]).reshape(6,16)
   want=sm['means'][a] if sec else (summary['metrics'][a] if native else summary['arms'][a]['means'])
   assert abs(arr[a].mean()-want[key])<1e-8
  for a in 'AN':
   got=stats((arr[a],arr['B']))
   want=(sm['contrasts'] if sec else summary['contrasts' if native else 'paired'])['B-'+a][key]
   for h in ['delta','ci','p_id','p_run']: assert np.allclose(got[h],want[h]),(key,h)
  print(directory,key,*(a+' '+str(round(arr[a].mean(),5))for a in arms))
if __name__=='__main__':
 check('score')
 if Path('native_score/summary.json').exists():check('native_score')
 print('All included checks passed.')
