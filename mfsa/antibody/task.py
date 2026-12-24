from net import *
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
RULES=np.array([[0,0],[0,1],[1,1],[1,0]],int)
DATA=np.array(list(product(range(2),repeat=3)))
Y=DATA[:,[2,1,0,2]].T
WORDS=[()]+[(i,) for i in range(4)]+list(product(range(4),repeat=2))
def render(w):return ''.join('01XY'[v] for v in w) or '-'
I={w:i for i,w in enumerate(WORDS)}
# The second stochastic choice exists only when a symbol is produced first.
@lru_cache(None)
def batch(kind,probe=False):
    limit='limited' in kind
    nr=4 if probe else 3
    vocab=() if kind=='direct' else ((0,1) if kind=='old' else (0,1,2,3))
    ww=[w for w in WORDS if all(i in vocab for i in w)] if not probe else WORDS
    seq=[];pos=[]
    for s,w,d in product((RULES[:1] if limit else RULES[:nr]),ww,DATA):
        x=([] if limit else list(s))+list(w)+[4]+list(d)
        pos.append(len(x)-1)
        seq.append(x+[0]*(8-2*int(limit)-len(x)))
    return np.array(seq),np.array(pos),np.arange(len(pos)),np.array(vocab,dtype=int),ww

def act_inputs(rules):
    return np.array([list(s)+[i] for s in rules for i in range(4)])

def action(p,kind,probe=False):
    seq,pos,ix,vocab,ww=batch(kind,probe)
    limit='limited' in kind
    nr=4 if probe else 3
    K=len(ww)
    if kind=='aligned_limited':
        # Delimiter at position ID 2; u,v1,v2 at 3,4,5. Causally invisible
        # right padding is left after the final answer, with zero gradient.
        z,c=forward(p,seq,(5-pos)[:,None]+np.arange(6))
    else:z,c=forward(p,seq)
    ans=z[ix,pos].reshape(-1,K,8,V)
    if limit:
        ans=np.broadcast_to(ans,(nr,K,8,V))
        zp,cp=forward(p,act_inputs(RULES[:nr]))
        prefix=zp.reshape(nr,4,3,V)
        log0=prefix[:,0,1];log1=prefix[:,:,2]
        cache=(c,cp,z,zp)
    else:
        cache=(c,None,z,None)
        prefix=z.reshape(nr,K,8,-1,V)
        log0=prefix[:,0,0,1];log1=prefix[:,1:1+len(vocab),0,2]
    if probe:return ans,log0,log1
    return ans,log0,log1,cache

def objective(p,kind,grad=True):
    seq,pos,ix,vocab,ww=batch(kind)
    ans,log0,log1,cache=action(p,kind)
    c,cp,z,zp=cache
    m=len(vocab)
    act=list(vocab)+[4]
    a=softmax(log0[:,act])
    b=softmax(log1[:,:,act])
    # For each first word i, b[...,END] stops, b[...,j] continues.
    probs=np.concatenate([a[:,m:],a[:,:m]*b[:,:,m],(a[:,:m,None]*b[:,:,:m]).reshape(3,-1)],axis=1)
    assert np.max(abs(probs.sum(axis=-1)-1)) < 1e-5
    if kind not in ('full','direct','limited_full'):
        ans=ans.copy();ans[...,2:]=-np.inf
    cost,da=logloss(ans,Y[:3,None,:])
    expected=cost.sum(axis=-1)/24
    loss=(expected*probs).sum()
    if not grad:return loss,None
    da*=probs[:,:,None,None]/24
    if cp is not None:da=da.sum(axis=0)
    dz=np.zeros_like(z)
    dz[ix,pos]=da.reshape(-1,V)
    if m==0:return loss,backward(p,c,dz)
    cost2=np.concatenate([expected[:,1+m:].reshape(3,m,m),expected[:,1:1+m,None]],axis=2)
    value2=(cost2*b).sum(axis=-1)
    cost1=np.concatenate([value2,expected[:,:1]],axis=1)
    g1=np.zeros_like(log0);g2=np.zeros_like(log1)
    g1[:,act]=a*(cost1-(cost1*a).sum(axis=1,keepdims=True))
    g2[:,:,act]=a[:,:m,None]*b*(cost2-value2[:,:,None])
    if cp is None:
        dest=dz.reshape(3,len(ww),8,-1,V)
        dest[:,0,0,1]+=g1
        dest[:,1:1+m,0,2]+=g2
        return loss,backward(p,c,dz)
    dp=np.zeros_like(zp)
    dp[::4,1]=g1
    dp[:,2]=g2.reshape(-1,V)
    g=backward(p,c,dz);h=backward(p,cp,dp)
    return loss,{k:g[k]+h[k] for k in g}

def check():
    rng=np.random.default_rng(45)
    p=init(623,np.float64)
    for kind in ('full','typed','limited','old','direct','limited_full','aligned_limited'):
        val,g=objective(p,kind)
        errs=[]
        for key in p:
            z=p[key].copy()
            d=rng.normal(size=z.shape);d/=np.linalg.norm(d)
            p[key]=z+1e-6*d;hi=objective(p,kind,False)[0]
            p[key]=z-1e-6*d;lo=objective(p,kind,False)[0]
            p[key]=z
            errs.append(abs((hi-lo)/2e-6-(d*g[key]).sum()))
        print(kind,max(errs))
        assert max(errs)<1e-6
    a,h,j=action(p,'full',True)
    np.testing.assert_allclose(h,forward(p,RULES)[0][:,-1],atol=1e-11)
    np.testing.assert_allclose(j.reshape(-1,5),forward(p,act_inputs(RULES))[0][:,-1],atol=1e-11)
    print('OK')
if __name__=='__main__':check()
