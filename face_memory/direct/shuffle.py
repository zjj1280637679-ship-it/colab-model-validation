"""Exploratory check after identical notes observed. Assess true assignment vs permuted synthetic targets."""
import json,csv,os
from pathlib import Path
import numpy as np
from inference import record, level
from runmore import describe
import re
os.chdir(Path(__file__).resolve().parent)
base=Path('.')
load=lambda f:json.loads(Path(f).read_text())
K=load('../fine/private/key.json')
truth=np.array(K['par'])[K['targets']]
P=np.array(K['perm'])
# Preserve the entire response for each identity, including across repeats.
gen=np.random.default_rng(111905)
nperm=50000
perm=np.asarray([gen.permutation(16)for i in range(nperm)])
def association(pred,gt):
 # cost indexed by output identity and true identity. Rows come from averaged repeats.
 cost=np.abs(pred[:,:,None,:]-gt[None,None,:,:]).mean((0,3))
 true=float(np.diag(cost).mean());mean=float(cost.mean())
 sims=cost[np.arange(16),perm].mean(1)
 p=float((1+(sims<=true+1e-12).sum())/(len(sims)+1))
 return dict(mae=true,shuffle_mae=mean,benefit=mean-true,p_one=p,unique_per_run=[len(np.unique(r,axis=0))for r in pred])
def check_notes():
 # Reconstruct each controlled note by a deterministic attribute dictionary.
 words='zero one two three four five six seven eight'.split()
 source=load('inputs/sensor.json')
 out={}
 for a in 'ADWNB':
  n=0
  for j in range(16):
   s=load(f'results/{a}{j:02}_0.json')['note']
   if a in 'AD':
    groups=re.fullmatch(r'The eyes are (.*?) and (.*?)\. The outer corners are (.*?)\. The brows are (.*?) and the temples are (.*?)\.',s).groups()
    sides=[('close-set','wide-set','normally spaced'),('narrow','open','of average openness'),('downturned','upturned','level'),('low','high','of average height'),('narrow','broad','of average width')]
    d=[[level(i,*side)for i in range(9)].index(word)for word,side in zip(groups,sides)]
   elif a=='W':
    d=[words.index(x)for x in re.findall(r'\b(?:'+'|'.join(words)+r')\b',s)]
   else:d=list(map(int,re.findall(r'[0-8]',s)))
   assert d==source[j][:5]
   n+=1
  out[a]=n
 return out
sensor=np.array(load('inputs/sensor.json'))[np.argsort(P[0])]
single=np.array([list(load(f'vision/u{j:02}_0.json')['out']+load(f'vision/l{j:02}_0.json')['out'])for j in range(16)],int)[np.argsort(P[0])]
res={'deterministic_parser_n16':check_notes(),'sensor':association(sensor[None],truth),'single':association(single[None],truth)}
for ds in ['score','native_score']:
 if not Path(ds+'/raw.csv').exists():continue
 rows=list(csv.DictReader(open(ds+'/raw.csv')))
 res[ds]={}
 for a in sorted({r['arm']for r in rows}):
  arr=sorted([r for r in rows if r['arm']==a],key=lambda r:(int(r['rep']),int(r['who'])))
  assert [int(r['id'])for r in arr]==K['targets']*6
  resp=np.array([list(r['est'])for r in arr],int).reshape(6,16,10)
  orig=np.array([list(r['source'][:5])for r in arr],int).reshape(6,16,5)
  res[ds][a]={'written_upper':association(orig,truth[:,:5]),'decoded_upper':association(resp[:,:,:5],truth[:,:5]),'all':association(resp,truth)}
print(json.dumps(res,indent=1))
Path('shuffle.json').write_text(json.dumps(res,indent=1))
