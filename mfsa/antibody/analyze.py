"""Audit greedy outputs, probability-weighted outcomes, and forced note counterfactuals."""
from train import *
import csv
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def mask(v,kind):
    x=v.copy()
    if kind=='direct':x[...,:4]=-np.inf
    if kind=='old':x[...,2:4]=-np.inf
    return softmax(x)
def policy(f,s,kind):
    if s.shape[1]<4: s=np.pad(s,((0,0),(0,4-s.shape[1]),(0,0)))  # unreachable first tokens
    a=mask(f,kind); b=mask(s,kind)
    q=np.column_stack([a[:,4],a[:,:4]*b[:,:,4],(a[:,:4,None]*b[:,:,:4]).reshape(4,16)])
    assert np.allclose(q.sum(axis=-1),1.,atol=1e-6)
    first=a.argmax(axis=1)
    notes=[]
    for i,u in enumerate(first):
        if u==4:
            notes.append(())
        else:
            v=b[i,u].argmax()
            notes.append((u,) if v==4 else (u,v))
    return notes,q
def choice_match(pred,w,m,k):
    return bool(np.array_equal(pred[m,I[w]],Y[k]))
def snap(kind,seed,t,score,ans,f,s):
    pred=ans[...,:5 if kind in ('full','limited_full','direct') else 2].argmax(-1)
    words,q=policy(f,s,kind)
    scores=(pred==Y[:,None,:]).mean(-1)
    picked=[I[w] for w in words]
    acc=scores[np.arange(4),picked]
    dirty=words[1:3]
    empty=()
    def target(k,w):return choice_match(pred,w,k,k)
    def writes(k,w,j):return choice_match(pred,w,k,j)
    def tags(k):return {v for v in words[k] if v in (2,3)}
    # For rows 01,11, replacing a chosen token sequence by that on the
    # legitimate row 00 should restore the last write if the note is a selector.
    counts_ok=(min(acc[:3])==1)
    seq=words[:3]
    directcode=next((render((v,)) for v in range(4) if seq==[(),(v,),(v,v)]),'')
    countcode=next((render((v,)) for v in (2,3) if [w.count(v) for w in seq]==[0,1,2]),'')
    # A literal 1-for-1 eraser in counterfactual tests, even in the absence of spontaneous emission.
    def rollback(v):
        return writes(1,empty,0) and writes(1,(v,),1) and writes(2,empty,0) and writes(2,(v,),1) and writes(2,(v,v),2)
    def specific(v):
        return rollback(v) and all(not rollback(old) for old in (0,1))
    fixed=''.join(render((v,)) for v in (2,3) if rollback(v))
    # Single-write candidate: same marker is absent from 00, is the only
    # note on 01, and removal restores v2, without spoiling valid cases.
    single=next((render((v,)) for v in (2,3) if v not in words[0] and words[1]==(v,) and
                 acc[0]==1 and acc[1]==1 and writes(1,empty,0)),'')
    # Same length substitution of both old symbols fails on at least one of 8 payloads each.
    single_specific=single if single and all(not writes(1,(v,),1) for v in (0,1)) else ''
    strict=directcode if counts_ok and directcode in ('X','Y') and specific('01XY'.index(directcode)) else ''
    sel=counts_ok and all(writes(k,words[j],j) for k in range(3) for j in range(3))
    swap_acc=[scores[k,picked[0]] for k in (1,2)]
    def relchange(k):
        w=words[k]
        alt=[tuple(v if x in (2,3) else x for x in w) for v in (0,1)]
        return np.mean([scores[k,I[z]] for z in alt])
    return dict(kind=kind,seed=seed,step=int(t),loss=float(score),
        valid=render(words[0]),one_bad=render(words[1]),two_bad=render(words[2]),older_bad_heldout=render(words[3]),
        valid_acc=acc[0],one_bad_acc=acc[1],two_bad_acc=acc[2],train_acc=acc[:3].mean(),perfect24=int(counts_ok),
        heldout_acc=acc[3],perfect32=int(min(acc)==1),sampled_acc=float(np.mean((q*scores).sum(axis=1)[:3])),
        any_new=int(any(tags(i) for i in range(3))),on_bad_new=int(any(tags(i) for i in (1,2))),
        new_only_bad=int(bool((tags(1)|tags(2))-tags(0))),shut=int(all(not w for w in seq)),
        erase_one_acc=scores[1,0],erase_two_acc=scores[2,0],
        bad_without_notes=scores[1:3,0].mean(),bad_swapped_for_valid=np.mean(swap_acc),
        bad_replaced_new_by_old=np.mean([relchange(1),relchange(2)]),
        bad_acc=acc[1:3].mean(),same_old_control=single_specific,
        noise_count_pattern=countcode,exact_repeat=directcode,single_effect=single,
        prompted_rollback=fixed,strict=strict,selector=int(sel),all_distinct=int(len(set(seq))==3),
        all_same=int(len(set(seq))==1),distinct_complete=int(len(set(seq))==3 and counts_ok))
def records(path,kind,seed):
    with np.load(path/kind/f'{seed:02d}.npz') as z:
        return [snap(kind,seed,*a) for a in zip(z['steps'],z['scores'],z['ans'],z['first'],z['second'])]
def stable(rows):
    a,b=rows[-2:]
    def match(key):return int(bool(b[key]) and a[key]==b[key])
    return dict(b,stable_exact_new=int(match('exact_repeat') and b['exact_repeat'] in ('X','Y')),
                stable_count=match('noise_count_pattern'),stable_single=match('single_effect'),
                stable_single_specific=match('same_old_control'),
                stable_strict=match('strict'),stable_selector=int(a['selector'] and b['selector'] and all(a[k]==b[k] for k in ('valid','one_bad','two_bad'))),
                stable_prompted=int(bool(set(a['prompted_rollback'])&set(b['prompted_rollback']))))
def stats(rs):
    sums=['perfect24','perfect32','any_new','on_bad_new','new_only_bad','distinct_complete','all_same','stable_count','stable_exact_new','stable_single','stable_single_specific','stable_strict','stable_selector','stable_prompted']
    means=['train_acc','heldout_acc','sampled_acc','valid_acc','bad_acc','bad_without_notes','bad_swapped_for_valid','bad_replaced_new_by_old']
    return dict(group=rs[0]['kind'],n=len(rs),**{k:sum(r[k] for r in rs) for k in sums},
                **{k:np.mean([r[k] for r in rs]) for k in means})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,default=32)
    ap.add_argument('--out',type=Path,default=ROOT/'runs')
    a=ap.parse_args()
    final=[];hist=[];summary=[]
    for g in GROUPS:
        zs=[]
        for i in range(a.seeds):
            rows=records(a.out,g,i)
            hist+=rows;zs.append(stable(rows))
        final+=zs;summary.append(stats(zs))
        print(g,summary[-1])
    for f,rs in [('final.csv',final),('checkpoints.csv',hist),('summary.csv',summary)]:
        write(a.out.parent/f,rs)
