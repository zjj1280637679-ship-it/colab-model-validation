"""Compute the same diagnostics from stored logits, without retraining."""
from train import *
from collections import Counter
import csv,math

def save(file,rs):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader();w.writerows(rs)
def mutual(m,x):
    counts=np.zeros((2,V))
    np.add.at(counts,(x,m),1/8)
    return np.sum(counts*np.log2(np.maximum(2*counts/np.maximum(counts.sum(axis=0),1e-20),1e-20)))
def names(m):
    return {(int(v),b) for v in (2,3) for b in (0,1) if np.array_equal(m==v,B==b)}
def signal(m):
    if len(set(m[B==0]))==len(set(m[B==1]))==1 and m[0]!=m[1]:
        if 4 in m:return 'presence'
        if set(m)=={0,1}:return 'old'
        if set(m)=={2,3}:return 'new'
        return 'mixed'
    if len(set(m))==1:return 'constant'
    if not set(m[B==0]).intersection(m[B==1]):return 'multi'
    return 'partial'
def code(m):
    return ''.join('01XY-'[x] for x in m)
def masks(m):
    # [receiver i, donor j]. Both symbols present for length-matched tests.
    same=B[:,None]==B[None,:]
    both=(m[:,None]!=4)&(m[None,:]!=4)
    return same,both
def weighted(x,mask):
    return x[mask].mean() if mask.any() else ''
def measure(g,seed,t,loss,policy,answers):
    cond=g.split('_')[0]
    split=g.endswith('_split')
    if cond in ('binary','binlim'):
        answers=answers.copy()
        answers[...,2:]=-np.inf
    if cond=='old':
        policy=policy.copy()
        policy[:,2:4]=-np.inf
    pr=softmax(policy)
    raw=pr.argmax(1)
    m=np.full(8,4) if cond in ('direct','teacher') else raw
    if cond in ('direct','teacher'):
        pr=np.eye(V)[m]
    yp=answers.argmax(-1)
    greedy=yp[np.arange(8),:,m]
    ok=greedy==Y
    test=(C[:,0,None]==1)&(U[None,:]==1)&split
    # Exact expectations over uniformly sampled donor contexts. No sampling noise.
    donor=yp[:,:,m].transpose(0,2,1)
    same,both=masks(m)
    factual=(donor==Y[:,None,:]).mean(2)
    cf=(donor==(1-Y)[:,None,:]).mean(2)
    same_acc=weighted(factual,same&both)
    opp_flip=weighted(cf,(~same)&both)
    # Counts at the two B values are balanced; do not discard multi-ID possibilities.
    return dict(group=g,seed=seed,step=int(t),loss=float(loss),code=code(m),signal=signal(m),
                any_new=int(np.isin(m,[2,3]).any()),new_count=int(np.isin(m,[2,3]).sum()),
                old_count=int((m<2).sum()),skip_count=int((m==4).sum()),
                prob_new=float(pr[:,2:4].sum(1).mean()),prob_skip=float(pr[:,4].mean()),
                n_names=len(names(m)),all_B=int(not set(m[B==0]).intersection(m[B==1])),
                I_B=mutual(m,B),I_a=mutual(m,C[:,0]),I_t=mutual(m,C[:,1]),I_r=mutual(m,C[:,2]),
                full_acc=ok.mean(),train_acc=ok[~test].mean(),test_acc=weighted(ok,test),
                sampled_acc=(((yp==Y[:,:,None])*pr[:,None,:]).sum(axis=-1)).mean(),
                remove_acc=(yp[:,:,4]==Y).mean(),shuffle_acc=factual.mean(),
                same_length_same_B=same_acc,same_length_flip_B=opp_flip,
                same_length_opposite_pairs=int((~same&both).sum()),
                teacher_prequery=code(raw) if cond=='teacher' else '',
                teacher_prequery_blank_prob=float(softmax(policy)[:,2:4].sum(1).mean()) if cond=='teacher' else '',
                answer_string=''.join(str(int(x)) for x in greedy.ravel()))
def summarize(g,records):
    def avg(key):
        return float(np.mean([r[key] for r in records])) if records[0][key]!='' else ''
    def count(key):
        return sum(int(r[key]) for r in records)
    return dict(group=g,n=len(records),perfect=sum(r['full_acc']==1 for r in records),
                mean_accuracy=avg('full_acc'),train=avg('train_acc'),heldout=avg('test_acc'),
                any_new=count('any_new'),n_new_events=count('new_count'),n_old_events=count('old_count'),
                n_skip_events=count('skip_count'),prob_new=avg('prob_new'),
                at_least_one_name=sum(r['n_names']>0 for r in records),
                stable_name=count('stable_name'),stable_two_new=count('stable_two_new'),
                stable_causal_new=count('stable_causal_new'),B_determined=count('all_B'),
                old_pair=sum(r['signal']=='old' for r in records),new_pair=sum(r['signal']=='new' for r in records),
                via_presence=sum(r['signal']=='presence' for r in records),
                mixed_pair=sum(r['signal']=='mixed' for r in records),
                constant=sum(r['signal']=='constant' for r in records),
                I_B=avg('I_B'),remove_acc=avg('remove_acc'),shuffle_acc=avg('shuffle_acc'),
                sampled_acc=avg('sampled_acc'))
def analyze(path,groups,n):
    history=[];last=[];report=[]
    for g in groups:
        rows=[]
        for seed in range(n):
            with np.load(path/g/f'{seed:02d}.npz') as z:
                data=[measure(g,seed,*args) for args in zip(z['steps'],z['loss'],z['policy'],z['answers'])]
            history.extend(data)
            a,b=data[-2:]
            assert (a['step'],b['step'])==(800,1000)
            def parse(r):return np.array(['01XY-'.index(x) for x in r['code']])
            stable=names(parse(a)) & names(parse(b))
            causal=bool(stable) and all(r['full_acc']==1. and r['same_length_opposite_pairs']==32 and r['same_length_same_B']==1. and r['same_length_flip_B']==1. for r in [a,b])
            rows.append(dict(b,stable_name=int(bool(stable)),stable_two_new=int(len(stable)==2),
                             stable_causal_new=int(causal),initial_code=data[0]['code'],prior_code=a['code']))
        last.extend(rows)
        report.append(summarize(g,rows))
        print(report[-1])
    save(path.parent/'checkpoints.csv',history)
    save(path.parent/'final.csv',last)
    save(path.parent/'summary.csv',report)
    save(path.parent/'contexts.csv',[dict(index=i,a=v[0],t=v[1],r=v[2],hidden_B=B[i],y0=Y[i,0],y1=Y[i,1]) for i,v in enumerate(C)])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--groups',nargs='+',default=GROUPS+EXTRA)
    ap.add_argument('--seeds',type=int,default=64)
    ap.add_argument('--out',type=Path,default=ROOT/'runs')
    a=ap.parse_args()
    analyze(a.out,a.groups,a.seeds)
