from task import *
import argparse,time
from concurrent.futures import ProcessPoolExecutor
GROUPS=['full','typed','limited','limited_full','old','direct','aligned_limited']
SNAPS=[0,10,25,50,100,200,300,400]
def train(item):
    kind,seed,path=item
    p=init(seed);adam=Adam(p,.004)
    a=[];scores=[];pol=[];second=[]
    for t in range(401):
        lo,g=objective(p,kind,t<400)
        if t in SNAPS:
            assert np.isfinite(lo)
            y,x,b=action(p,kind,True)
            a.append(y.copy());pol.append(x);second.append(b);scores.append(lo)
        if t<400:adam.update(p,g)
    np.savez_compressed(path/kind/f'{seed:02d}.npz',scores=scores,steps=SNAPS,ans=a,first=pol,second=second,**p)
    return kind,seed
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--seeds',type=int,default=32)
    ap.add_argument('--groups',nargs='+',choices=GROUPS,default=GROUPS)
    ap.add_argument('--out',type=Path,default=ROOT/'runs')
    args=ap.parse_args()
    for kind in args.groups:(args.out/kind).mkdir(parents=True,exist_ok=True)
    t=time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(kind,seed) in enumerate(pool.map(train,[(kind,seed,args.out) for seed in range(args.seeds) for kind in args.groups])):
            if (i+1)%len(args.groups)==0:
                print('runs',i+1,'last seed',seed,'seconds',round(time.time()-t,2),flush=True)
