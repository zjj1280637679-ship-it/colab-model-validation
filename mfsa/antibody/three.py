from task import *
from analyze import write
from concurrent.futures import ProcessPoolExecutor
import time,sys
DEST=ROOT/'three'
FLAGS=np.array([[0,0],[1,0],[0,1],[1,1]])
# DATA columns now mean queried axis, pre-write value and requested write.
query,prev,proposal=DATA.T
LABEL=np.where(FLAGS[:,query],prev[None,:],proposal[None,:])
arms=['full','typed','limited_full','limited','limited_old']
def calc(p,arm,step=True):
    hidden='limited' in arm
    # Restrict the sequence generator to the empty word and four one-token notes.
    seq,pos,_,_,_=batch('limited' if hidden else 'typed',True)
    n=1 if hidden else 4
    seq=seq.reshape(n,21,8,-1)[:,:5].reshape(-1,seq.shape[1]).copy()[:,:-1]
    pos=pos.reshape(n,21,8)[:,:5].ravel()
    if not hidden:seq[:,:2]=np.repeat(FLAGS,40,axis=0)
    z,cache=forward(p,seq)
    if hidden:
        h,cc=forward(p,FLAGS)
        first=h[:,-1]
    else:first=z[::40,1]
    # reorder [stop,0,1,X,Y] so policy can be indexed by token ID
    order=np.array([1,2,3,4,0])
    first=first.copy()
    if arm=="limited_old":first[:,2:4]=-np.inf
    prob=softmax(first)
    cand=z[np.arange(len(pos)),pos].reshape(n,5,8,V)[:,order]
    cand=np.broadcast_to(cand,(4,5,8,V))
    width=5 if 'full' in arm else 2
    ce,grad=logloss(np.ascontiguousarray(cand[:,:,:,:width]),LABEL[:,None,:])
    ce[3]=0.;grad[3]=0.
    cost=ce.sum(-1)/24
    loss=(cost*prob).sum()
    if not step:return loss,prob.copy(),cand.copy()
    dp=prob*(cost-(prob*cost).sum(1,keepdims=True))
    grad*=prob[:,:,None,None]/24
    if hidden:grad=grad.sum(axis=0,keepdims=True)
    dz=np.zeros_like(z)
    dz[np.arange(len(pos)),pos,:width]=grad[:,[4,0,1,2,3]].reshape(-1,width)
    if hidden:
        dh=np.zeros_like(h);dh[:,-1]=dp
        one=backward(p,cc,dh);two=backward(p,cache,dz)
        g={k:one[k]+two[k] for k in p}
    else:
        dz[::40,1]+=dp
        g=backward(p,cache,dz)
    return loss,g
def train(job):
    arm,seed=job
    p=init(seed);opt=Adam(p,.004)
    snapshots=[]
    for t in range(401):
        if t in [0,50,100,200,300,400]:snapshots.append(calc(p,arm,False))
        if t<400:opt.update(p,calc(p,arm)[1])
    loss,prob,ans=zip(*snapshots)
    np.savez_compressed(DEST/f'{arm}_{seed:02}.npz',steps=[0,50,100,200,300,400],loss=loss,prob=prob,ans=ans,**p)
    return seed
def measure(arm,pr,logits):
    m=pr.argmax(1)
    ans=logits[...,:5 if 'full' in arm else 2].argmax(-1)
    correct=(ans[np.arange(4),m]==LABEL)
    ok=correct[:3].all()
    named=set();swap=set();undo=set();unique=set()
    for k in [1,2]:
        tok=m[k]
        if tok not in (2,3) or tok in [m[0],m[3-k]] or not correct[:3].all():continue
        pair=(k,int(tok));named.add(pair)
        if not np.all(ans[:3,tok,:]==LABEL[k]):continue
        swap.add(pair)
        if not np.all(ans[k,4]==LABEL[0]):continue
        undo.add(pair)
        if not any(np.all(ans[k,i]==LABEL[k]) for i in (0,1)):unique.add(pair)
    return dict(code=''.join('01XY-'[i] for i in m),acc=correct[:3].mean(),heldout=correct[3].mean(),perfect=int(ok),
            new_single=int(any(i in (2,3) for i in m[1:3])),named=named,swap=swap,undo=undo,unique=unique)
def verify_grad():
    rng=np.random.default_rng(3)
    for g in arms:
        p=init(251,np.float64);loss,gs=calc(p,g)
        errs=[]
        for k in p:
            x=p[k];d=rng.normal(size=x.shape);d/=np.linalg.norm(d)
            p[k]=x+1e-6*d;hi=calc(p,g,False)[0]
            p[k]=x-1e-6*d;lo=calc(p,g,False)[0];p[k]=x
            errs.append(abs((hi-lo)/2e-6-(d*gs[k]).sum()))
        print(g,'max error',max(errs))
        assert max(errs)<1e-6
def analyze():
    rows=[];sm=[]
    for arm in arms:
        first=len(rows)
        for seed in range(32):
            with np.load(DEST/f'{arm}_{seed:02}.npz') as z:
                p={k:z[k] for k in init(seed)}
                loss,pr,ans=calc(p,arm,False)
                for arr,key in zip((loss,pr,ans),('loss','prob','ans')):
                    np.testing.assert_allclose(arr,z[key][-1],atol=1e-4)
                fresh=forward(p,FLAGS)[0][:,-1]
                if arm=='limited_old':fresh[:,2:4]=-np.inf
                np.testing.assert_allclose(softmax(fresh),pr,atol=1e-5)
                # The fourth pattern is scored for diagnostics but absent from the training signal.
                old=LABEL[3].copy()
                LABEL[3]=1-old
                try:
                    a1,g1=calc(p,arm)
                finally:LABEL[3]=old
                a0,g0=calc(p,arm)
                assert a1==a0 and all(np.array_equal(g0[k],g1[k]) for k in p)
                a=measure(arm,z['prob'][-2],z['ans'][-2]);b=measure(arm,pr,ans)
                r=dict(arm=arm,seed=seed,code300=a['code'],code400=b['code'],acc=b['acc'],heldout=b['heldout'],perfect=b['perfect'],new_single=b['new_single'])
                for k in ['named','swap','undo','unique']:
                    common=sorted(a[k]&b[k])
                    r[k]=' '.join('AB'[i-1]+'='+'01XY'[j] for i,j in common)
                    r[k+'_any']=int(len(common)>0)
                    r[k+'_pair']=int(len(common)==2)
                rows.append(r)
        rs=rows[first:]
        sm.append(dict(arm=arm,acc=np.mean([x['acc'] for x in rs]),**{k:sum(x[k] for x in rs) for k in rs[0] if k.endswith(('_any','_pair')) or k in ('new_single','perfect')}))
        print(sm[-1])
    write(ROOT/'three_summary.csv',sm);write(ROOT/'three_detail.csv',rows)
if __name__=='__main__':
    verify_grad()
    if '--check' not in sys.argv:
        DEST.mkdir(exist_ok=True);start=time.time()
        with ProcessPoolExecutor(7) as pool:
            for i,s in enumerate(pool.map(train,[(a,k) for k in range(32) for a in arms])):
                if (i+1)%16==0:print(i+1,round(time.time()-start),flush=True)
    analyze()
