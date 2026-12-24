"""Two-block pre-LayerNorm causal language model. NumPy, explicit reverse mode.
No autodiff library required. All operations are batched over the sequences.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from itertools import product
D=16
F=32
H=2
L=2
V=5
T=8
# 0,1 are established values; 2,3 are never targets; 4 ends a prefix.
def init(seed,dt=np.float32):
    rng=np.random.default_rng(seed)
    def n(a,b,std):
        return rng.normal(0,std,(a,b)).astype(dt)
    def ln():
        return np.vstack((np.ones(D,dt),np.zeros(D,dt)))
    p={'token':n(V,D,.2),'position':n(T,D,.2)}
    for i in range(L):
        k=str(i)
        p.update({k+'n':ln(),k+'qkv':n(D,3*D,.6/D**.5),k+'o':n(D,D,.5/D**.5),
                  k+'f':ln(),k+'up':n(D,F,1/D**.5),k+'down':n(F,D,.5/F**.5)})
    p['end']=ln()
    p['out']=n(D,V,.5/D**.5)
    return p

def norm(x,w):
    c=x-x.mean(axis=-1,keepdims=True)
    r=1/np.sqrt((c*c).mean(axis=-1,keepdims=True)+1e-5)
    z=c*r
    return z*w[0]+w[1],(z,r,w)

def dnorm(d,cache):
    z,r,w=cache
    g=d*w[0]
    dx=r*(g-g.mean(axis=-1,keepdims=True)-z*(g*z).mean(axis=-1,keepdims=True))
    return dx,np.stack(((d*z).sum(axis=0),d.sum(axis=0)))

def softmax(x):
    t=np.exp(x-x.max(axis=-1,keepdims=True))
    return t/t.sum(axis=-1,keepdims=True)

MASK=np.triu(np.full((T,T),-np.inf,dtype=np.float32),1)
S=(D//H)**-.5
def forward(p,ids,posids=None):
    n,t=ids.shape
    idx=ids.reshape(-1)
    x=(p['token'][ids]+(p['position'][:t] if posids is None else p['position'][posids])).reshape(n*t,D)
    layers=[]
    for i in range(L):
        k=str(i)
        a,first=norm(x,p[k+'n'])
        q,r,v=(a@p[k+'qkv']).reshape(n,t,3,H,D//H).transpose(2,0,3,1,4)
        att=softmax((q@r.swapaxes(-2,-1))*S+MASK[:t,:t])
        h=(att@v).transpose(0,2,1,3).reshape(n*t,D)
        x=x+h@p[k+'o']
        f,second=norm(x,p[k+'f'])
        z=np.maximum(f@p[k+'up'],0.)
        x=x+z@p[k+'down']
        layers.append((a,first,q,r,v,att,h,f,second,z))
    e,last=norm(x,p['end'])
    logits=(e@p['out']).reshape(n,t,V)
    return logits,(idx,layers,e,last,n,t,posids)

def backward(p,cache,dlogits):
    idx,layers,e,last,n,t,posids=cache
    d=dlogits.reshape(n*t,V)
    g={'out':e.T@d}
    dx,g['end']=dnorm(d@p['out'].T,last)
    for i in reversed(range(L)):
        k=str(i)
        a,first,q,r,v,att,h,f,second,z=layers[i]
        g[k+'down']=z.T@dx
        dz=(dx@p[k+'down'].T)*(z>0)
        g[k+'up']=f.T@dz
        res,g[k+'f']=dnorm(dz@p[k+'up'].T,second)
        dx=dx+res
        g[k+'o']=h.T@dx
        dh=(dx@p[k+'o'].T).reshape(n,t,H,D//H).transpose(0,2,1,3)
        da=dh@v.swapaxes(-2,-1)
        dv=att.swapaxes(-2,-1)@dh
        ds=att*(da-(da*att).sum(axis=-1,keepdims=True))*S
        dq=ds@r
        dr=ds.swapaxes(-2,-1)@q
        dqkv=np.stack([dq,dr,dv],axis=2).transpose(0,3,2,1,4).reshape(n*t,3*D)
        g[k+'qkv']=a.T@dqkv
        res,g[k+'n']=dnorm(dqkv@p[k+'qkv'].T,first)
        dx=dx+res
    g['position']=np.zeros_like(p['position'])
    if posids is None:g['position'][:t]=dx.reshape(n,t,D).sum(axis=0)
    else:np.add.at(g['position'],posids.ravel(),dx)
    g['token']=np.zeros_like(p['token'])
    np.add.at(g['token'],idx,dx)
    return g

def logloss(x,target):
    # Stable cross entropy and its gradient. target has all axes except the last.
    logits=x-x.max(axis=-1,keepdims=True)
    prob=np.exp(logits)
    den=prob.sum(axis=-1,keepdims=True)
    prob/=den
    labels=np.broadcast_to(target,logits.shape[:-1])
    loss=np.log(den[...,0])-np.take_along_axis(logits,labels[...,None],axis=-1)[...,0]
    prob.reshape(-1,x.shape[-1])[np.arange(labels.size),labels.ravel()]-=1
    return loss,prob

class Adam:
    def __init__(self,p,lr):
        self.lr=lr
        self.t=0
        self.m={k:np.zeros_like(a) for k,a in p.items()}
        self.v={k:np.zeros_like(a) for k,a in p.items()}
    def update(self,p,g):
        self.t+=1
        alpha=self.lr/(1-.9**self.t)
        factor=1/(1-.999**self.t)
        for k,w in p.items():
            m,v=self.m[k],self.v[k]
            m*=.9
            m+=.1*g[k]
            v*=.999
            v+=.001*g[k]**2
            w-=alpha*m/(np.sqrt(v*factor)+1e-8)
