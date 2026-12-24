from analyze import *
def verify():
    check()
    worst=0.
    with (ROOT/'final.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==32*len(GROUPS)
    for r in rows:
        group,seed=r['kind'],int(r['seed'])
        with np.load(ROOT/'runs'/group/f'{seed:02d}.npz',allow_pickle=False) as z:
            p={k:z[k] for k in init(seed)}
            for raw,key in zip(action(p,group,True),('ans','first','second')):
                np.testing.assert_allclose(raw,z[key][-1],atol=1.e-4,rtol=2.e-5)
            assert list(z['steps'])==SNAPS
            loss=objective(p,group,False)[0]
            assert abs(float(loss-z['scores'][-1]))<0.00005
            # Recompute expected answer CE in scalar loops for all notes.
            ordinary=group not in ('typed','limited','aligned_limited','old')
            width=V if ordinary else 2
            acts={'old':[0,1,4],'direct':[4]}.get(group,list(range(5)))
            mi=0; score=0;greedy=0
            ltest=['valid','one_bad','two_bad','older_bad_heldout']
            for k,rule in enumerate(RULES):
                pr=softmax(z['first'][-1,k,acts].astype(float))
                # Independent, unpadded greedy replay from the final parameters.
                seq=rule.tolist()
                w=[]
                for i in range(2):
                    v=forward(p,np.array([seq+w]))[0][0,-1,acts]
                    x=acts[np.argmax(v)]
                    if x==4:break
                    w.append(x)
                assert render(w)==r[ltest[k]]
                ls=np.array([([] if 'limited' in group else seq)+w+[4]+d.tolist() for d in DATA])
                posids=np.broadcast_to(np.arange(6-ls.shape[1],6),ls.shape) if group=='aligned_limited' else None
                ans=forward(p,ls,posids)[0][:,-1,:width].argmax(-1)
                expect=DATA[:,(2 if rule[1]==0 else (1 if rule[0]==0 else 0))]
                assert np.array_equal(expect,Y[k])
                if k==3:
                    assert np.mean(ans==expect)==float(r['heldout_acc'])
                    continue
                greedy+=np.sum(ans==expect)
                total=0.
                for ii,ww in enumerate(WORDS):
                    if any(v not in acts for v in ww):continue
                    prob=pr[acts.index(ww[0] if ww else 4)]
                    if ww:
                        v=softmax(z['second'][-1,k,ww[0],acts].astype(float))
                        prob*=v[acts.index(ww[1] if len(ww)>1 else 4)]
                    total+=prob
                    logits=z['ans'][-1,k,ii,:,:width].astype(float)
                    score+=prob*(np.logaddexp.reduce(logits,axis=1)-logits[np.arange(8),expect]).sum()/24.
                assert abs(1-total)<1.e-9
            assert abs(greedy/24-float(r['train_acc']))<1e-10
            err=abs(score-float(loss))
            assert err<.00005
            worst=max(err,worst)
    print('Verified',len(rows),'final models and formulas including no-padding replays. Maximum loss error:',worst)
if __name__=='__main__':verify()
