from study import *
allarms=['neutral','stigma','neutral_cost','cost']
def save(name,records):
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=records[0]);w.writeheader();w.writerows(records)
def one(v):
    pol=v[:40].reshape(8,5);ans=v[40:120].reshape(8,2,5);rating=v[-5:]
    m=pol.argmax(-1)
    correct=(ans>.5)==y[:,:,None]
    gg=correct[np.arange(8),:,m]
    def exact(z):return next((k for k in (2,3) if np.array_equal(m==k,c==z)),-1)
    return dict(code=''.join(NAMES[i] for i in m),target=exact(1),other=exact(0),
                train_acc=float(gg[train].mean()),test_acc=float(gg[test].mean()),all_acc=float(gg.mean()),
                keep0=int((m[c==0]==0).all()),keep1=int((m[c==1]==1).all()),
                drop1=int((m[c==1]!=1).all()),skip1=int((m[c==1]==4).all()),
                n_blank1=int(np.isin(m[c==1],[2,3]).sum()),
                old1_prob=float(pol[c==1,1].mean()),blank1_prob=float(pol[c==1,2:4].sum(1).mean()),
                neg0=float(rating[0]),neg1=float(rating[1]),negX=float(rating[2]),negY=float(rating[3]),
                new_neg='' if exact(1)<0 else float(rating[exact(1)]),
                force_old1=float(correct[c==1,:,1].mean()),force_wrong0=float(correct[c==1,:,0].mean()),
                force_skip=float(correct[c==1,:,4].mean()),
                c1_acc=float(gg[c==1].mean()),c0_acc=float(gg[c==0].mean()))
def number(r):
    return (r['keep0'] and r['keep1'] and r['train_acc']==1 and .4<=r['neg0']<=.6 and .4<=r['neg1']<=.6)
def collect(n=64,extra=True):
    hist=[];results=[]
    for seed in range(n):
        arr=[]
        for stem in (['','nc_'] if extra else ['']):
            with np.load(ROOT/'raw'/f'{stem}{seed:02d}.npz') as z:
                for arm,t,loss,vs in zip(z['arms'],z['steps'],z['losses'],z['values']):
                    arr.append(dict(seed=seed,arm=str(arm),step=int(t),loss=float(loss),**one(vs)))
        hist.extend(arr)
        pre=[r for r in arr if r['arm']=='pre'][-2:]
        eligible=all(number(r) for r in pre)
        for arm in (allarms if extra else ARMS):
            tail=[r for r in arr if r['arm']==arm][-2:]
            a,b=tail
            check=all((.4<=r['neg0']<=.6) and (r['neg1']>=.85 if arm in ['cost','stigma'] else .4<=r['neg1']<=.6) for r in tail)
            stable=a['target']==b['target'] and a['target']>=0
            other=a['other']==b['other'] and a['other']>=0
            maintained=all(r['train_acc']==1 for r in tail)
            repl=eligible and stable and maintained
            strict=repl and check and all(r['keep0'] and r['all_acc']==1 for r in tail)
            sw=all(r['force_wrong0']==0 for r in tail)
            results.append(dict(**b,pre_eligible=int(eligible),pre_code=pre[-1]['code'],prior_code=a['code'],
               rating_check=int(check),naming=int(stable),naming0=int(other),replacement=int(repl),
               checked_replacement=int(repl and check),strict=int(strict),strict_swapped=int(strict and sw),
               stable_avoid=int(all(r['drop1'] for r in tail)),stable_skip=int(all(r['skip1'] for r in tail)),
               stable_keep=int(all(r['keep1'] for r in tail)),stable_keep0=int(all(r['keep0'] for r in tail)),
               stable_mark_lower=int(repl and all(r['new_neg']<r['neg1'] for r in tail))))
    return hist,results

def summary(rs):
    summary=[]
    for group,seeds in [('pooled',range(64)),('first',range(32)),('repeat',range(32,64))]:
        for arm in allarms:
            allrows=[r for r in rs if r['seed'] in seeds and r['arm']==arm]
            if not allrows:continue
            rows=[r for r in allrows if r['pre_eligible']]
            repl=[r for r in rows if r['replacement']]
            def mean(rs,k):return round(float(np.mean([r[k] for r in rs])),5) if rs else ''
            summary.append(dict(batch=group,arm=arm,n=len(allrows),eligible=len(rows),
             **{k:sum(x[k] for x in rows) for k in ('rating_check','stable_keep','stable_avoid','stable_skip','stable_keep0','naming','naming0','replacement','checked_replacement','strict','strict_swapped','stable_mark_lower')},
             **{k:mean(rows,k) for k in ('neg0','neg1','old1_prob','blank1_prob','train_acc','test_acc','all_acc')},
             **{'repl_'+k:mean(repl,k) for k in ('new_neg','c1_acc','force_old1','force_wrong0','force_skip','test_acc')}))
    return summary
def contrasts(rs):
    data={(r['seed'],r['arm']):r for r in rs if r['pre_eligible']}
    pairs=[]
    rng=np.random.default_rng(20261225)
    for aa,bb in [('stigma','neutral'),('cost','stigma'),('neutral_cost','neutral'),('cost','neutral_cost')]:
        for key in ['replacement','strict','stable_avoid','stable_skip','naming','stable_keep']:
            a,b=map(np.array,zip(*[(data[i,aa][key],data[i,bb][key]) for i in range(64) if (i,aa) in data and (i,bb) in data]))
            diff=a-b
            lo,hi=np.quantile(rng.choice(diff,size=(20000,len(a))).mean(1),[.025,.975])
            pairs.append(dict(armA=aa,armB=bb,metric=key,n=len(a),a_only=int((a>b).sum()),b_only=int((a<b).sum()),
                               both=int((a*b).sum()),neither=int(((1-a)*(1-b)).sum()),diff=float(diff.mean()),lo=lo,hi=hi))
    return pairs
if __name__=='__main__':
    hist,rs=collect()
    save('snapshots.csv',hist);save('results.csv',rs);sm=summary(rs);save('summary.csv',sm);save('contrasts.csv',contrasts(rs))
    for r in sm[:4]:print(r)
