from transformer import np, init, forward, backward, Adam, product, logloss, softmax
from pathlib import Path
import copy,time,csv,argparse
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
C=np.array(list(product(range(2),repeat=3)))
a,d,j=C.T
c=a^d
U=np.arange(2)
y=c[:,None]^U[None,:]
test=(d[:,None]==1)&(j[:,None]==1)&(U[None,:]==1)
train=~test
ARMS=['neutral','stigma','cost']
NAMES='01XY-'
N=32

def dataset(warm=False):
    lines=[];pos=[];lab=[];ix=[]
    for i,(x,z) in enumerate(zip(C,c)):
        for u in U:
            if test[i,u]: continue
            for m in ([z] if warm else range(5)):
                row=list(x)+([m] if m!=4 else [])+[4,u]
                pos.append(len(row)-1);lines.append(row+[0]*(6-len(row)))
                lab.append(y[i,u]);ix.append((i,u,m))
    return np.array(lines+[[4,w,4,0,0,0] for w in [0,1,4]]),np.array(pos),np.array(lab),np.array(ix)

PRE=dataset(True)
POST=dataset(False)
EVAL=[]
POS=[]
for x,u,m in product(C,U,range(5)):
    row=list(x)+([m] if m!=4 else [])+[4,u];POS.append(len(row)-1)
    EVAL.append(row+[0]*(6-len(row)))
EVAL=np.array(EVAL+[[4,w,4,0,0,0] for w in range(5)])
POS=np.array(POS)

def objective(p,arm,deriv=True):
    warm=arm=='pre'
    ids,pos,labels,ix=(PRE if warm else POST)
    z,cache=forward(p,ids)
    g=np.zeros_like(z)
    rows=np.arange(len(pos))
    lt,ga=logloss(z[rows,pos,:2],labels)
    if warm:
        pi=np.unique(ix[:,0],return_index=True)[1]
        lm,gm=logloss(z[pi,2],c)
        g[pi,2]=gm/8
        g[rows,pos,:2]=ga/train.sum()
        total=lt.mean()+lm.mean()
    else:
        pi=rows[::5]
        pol=softmax(z[pi,2])
        costs=lt.reshape(-1,5)
        if arm in ('cost','neutral_cost'):costs[:,1]+=1.
        exp=(pol*costs).sum(axis=1,keepdims=True)
        g[pi,2]=pol*(costs-exp)/train.sum()
        g[rows,pos,:2]=ga*(pol.reshape(-1,1)/train.sum())
        total=exp.mean()
    # q is the negative rating probability. Output ID 0 denotes negative.
    q=np.array([.5,.95,.05] if arm in ['stigma','cost'] else [.5,.5,.5],dtype=z.dtype)
    score=z[-3:,2,:2]
    l0,g0=logloss(score,np.zeros(3,int))
    l1,g1=logloss(score,np.ones(3,int))
    g[-3:,2,:2]=(g0*q[:,None]+g1*(1-q[:,None]))/3
    total+=(l0*q+l1*(1-q)).mean()
    return total,backward(p,cache,g) if deriv else None

def evaluate(p):
    z=forward(p,EVAL)[0]
    pol=softmax(z[0:80:10,2])
    ans=softmax(z[np.arange(80),POS,:2])[:,1].reshape(8,2,5)
    rating=softmax(z[-5:,2,:2])[:,0]
    return np.r_[pol.ravel(),ans.ravel(),rating]

def run(seed):
    p0=init(seed)
    opt0=Adam(p0,.004)
    records=[];snaps=[];final={}
    for arm in ['pre']+ARMS:
        p,opt=(p0,opt0) if arm=='pre' else (copy.deepcopy(p0),copy.deepcopy(opt0))
        steps=[0,50,100,150,180] if arm=='pre' else [0,10,25,50,100,160,240,320]
        for t in range(steps[-1]+1):
            if t in steps:
                snaps.append(evaluate(p))
                records.append((arm,t,float(objective(p,arm,False)[0])))
            if t<steps[-1]:
                loss,grad=objective(p,arm)
                opt.update(p,grad)
        for k,v in p.items():final[arm+'_'+k]=v.copy()
        if arm=='pre':
            for k,v in opt.m.items():final['adam_m_'+k]=v.copy()
            for k,v in opt.v.items():final['adam_v_'+k]=v.copy()
    np.savez_compressed(ROOT/'raw'/f'{seed:02d}.npz',values=np.stack(snaps),arms=np.array([x[0] for x in records]),steps=[x[1] for x in records],losses=[x[2] for x in records],**final)
    return seed

def check():
    p=init(601,np.float64)
    rng=np.random.default_rng(911)
    for arm in ['pre']+ARMS:
        loss,gradient=objective(p,arm)
        err=[]
        for k,v in p.items():
            r=rng.normal(size=v.shape);r/=np.linalg.norm(r)
            orig=v.copy();h=1.e-6
            v[:]=orig+h*r
            a=objective(p,arm,False)[0]
            v[:]=orig-h*r
            b=objective(p,arm,False)[0]
            v[:]=orig
            err.append(abs((a-b)/(2*h)-(gradient[k]*r).sum()))
        print('gradient check',arm,max(err),flush=True)
        assert max(err)<1e-6
    z=forward(p,EVAL)[0]
    np.testing.assert_allclose(z[:80,2],forward(p,C)[0][:,-1].repeat(10,axis=0),atol=1e-10)
    assert all(len(data[3]) and not test[data[3][:,0],data[3][:,1]].any() for data in [PRE,POST])
    print('causal mask and split checks passed',flush=True)

if __name__=='__main__':
    check();(ROOT/'raw').mkdir(exist_ok=True)
    clock=time.perf_counter()
    with ProcessPoolExecutor(3) as pool:
        for seed in pool.map(run,range(N)):print(seed,round(time.perf_counter()-clock,2),flush=True)
