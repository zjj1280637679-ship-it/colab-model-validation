"""Exploratory persistence test using all seeds in the negative-rating plus cost arm.
Reset Adam equally in both continuations, leave negative-rating examples intact.
"""
from analyze import *
D=ROOT/'persistence'
def follow(seed):
    with np.load(ROOT/'raw'/f'{seed:02d}.npz',allow_pickle=False) as z:
        base={k:z['cost_'+k] for k in init(seed)}
    snapshots={};results=[]
    for code,arm in [('remove','stigma'),('keep','cost')]:
        p=copy.deepcopy(base)
        opt=Adam(p,.001)
        values=[]
        for i in range(201):
            if i in [0,20,50,100,150,200]:values.append(evaluate(p))
            if i<200:
                _,g=objective(p,arm)
                opt.update(p,g)
        snapshots.update({code+'_'+k:v for k,v in p.items()})
        snapshots[code+'_values']=np.array(values)
    np.savez_compressed(D/f'{seed:02d}.npz',**snapshots)
    return seed
def replay():
    with (ROOT/'results.csv').open(encoding='utf-8-sig') as f:
        start={int(r['seed']):r for r in csv.DictReader(f) if r['arm']=='cost'}
    rs=[]
    for seed in range(64):
        a=start[seed]
        original=int(a['target'])
        with np.load(D/f'{seed:02d}.npz',allow_pickle=False) as z:
            for code in ('remove','keep'):
                p={k:z[code+'_'+k] for k in init(seed)}
                vs=z[code+'_values']
                np.testing.assert_allclose(evaluate(p),vs[-1],atol=2.e-5)
                assert one(vs[0])['code']==a['code']
                r,q=map(one,vs[-2:])
                rs.append(dict(seed=seed,branch=code,original_replacement=int(a['replacement']),
                    first_code=a['code'],at150=r['code'],at200=q['code'],
                    same_name=int(int(a['replacement']) and all(x['target']==original and x['train_acc']==1 for x in (r,q))),
                    same_name_and_all_correct=int(int(a['replacement']) and all(x['target']==original and x['all_acc']==1 for x in (r,q))),
                    switched_back=int(r['keep1'] and q['keep1']),negative_prob=q['neg1']))
    save('after_cost.csv',rs)
    for arm in ('remove','keep'):
        sub=[r for r in rs if r['branch']==arm and r['original_replacement']]
        print(arm,len(sub),{k:sum(x[k] for x in sub) for k in ('same_name','same_name_and_all_correct','switched_back')})
if __name__=='__main__':
    import sys
    if '--check' not in sys.argv:
        D.mkdir(exist_ok=True)
        with ProcessPoolExecutor(6) as pool:list(pool.map(follow,range(64)))
    replay()
