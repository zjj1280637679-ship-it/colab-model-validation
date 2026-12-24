"""Replay each final model, check saved checkpoints and summary from scratch."""
from train import *
import csv
from collections import Counter
def a():
    hist=list(csv.DictReader((ROOT/'final.csv').open(encoding='utf-8-sig')))
    assert len(hist)==len(GROUPS+EXTRA)*64
    errors=[]
    for r in hist:
        name,seed=r['group'],int(r['seed'])
        group=name.split('_')[0]
        split=name.endswith('_split')
        task=Study(group,split)
        with np.load(ROOT/'runs'/name/f'{seed:02d}.npz',allow_pickle=False) as z:
            p={k:z[k] for k in init(seed)}
            assert list(z['steps'])==list(SNAPS)
            pol,ans=evaluate(p,group)
            np.testing.assert_allclose(pol,z['policy'][-1],rtol=2e-5,atol=3e-5)
            np.testing.assert_allclose(ans,z['answers'][-1],rtol=2e-5,atol=3e-5)
            loss=task.objective(p,False)[0]
            errors.append(abs(float(loss)-float(r['loss'])))
            # Recompute chosen actions, correctness, codes and expected loss independently.
            choices=([4] if group in ('direct','teacher') else ([0,1,4] if group=='old' else [0,1,2,3,4]))
            ids=np.array(choices)[pol[:,choices].argmax(-1)]
            assert r['code']==''.join('01XY-'[i] for i in ids)
            names=0; hits=0
            for tok in [2,3]:
                for b in (0,1):
                    if all((i==tok)==(h==b) for i,h in zip(ids,B)):names+=1
            assert names==int(r['n_names'])
            ct=0
            def ce(row,target):
                x=row.astype(np.float64)
                return np.logaddexp.reduce(x)-x[target]
            for j,u in product(range(8),range(2)):
                nkeep=2 if group in ('binary','binlim') else 5
                target=int(C[j,0]^C[j,1]^C[j,2]^u)
                hits+=int(ans[j,u,ids[j],:nkeep].argmax()==target)
                if split and j>=4 and u:continue
                if group=='teacher':
                    seq=np.array([[*C[j],4,u]])
                    ll=forward(p,seq)[0][0]
                    ct+=sum(ce(a,b) for a,b in zip(ll,[C[j,1],C[j,2],4,u,target]))/5
                else:
                    weights=softmax(pol[j,choices].astype(np.float64))
                    ct+=sum(w*ce(ans[j,u,m,:nkeep],target) for w,m in zip(weights,choices))
            assert hits/16==float(r['full_acc'])
            errors.append(abs(ct/(12 if split else 16)-float(loss)))
    assert max(errors)<3e-5
    print('All',len(hist),'models replayed. Maximum objective disagreement',max(errors))
if __name__=='__main__':a()
