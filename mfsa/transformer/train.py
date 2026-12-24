from transformer import *
from pathlib import Path
import time,sys,platform,argparse
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
STEPS=1000
LR=.004
SNAPS=(0,10,25,50,100,200,400,600,800,1000)
GROUPS=['open','teacher','limited','old','direct','open_split','old_split','direct_split','limited_split']
EXTRA=['binary','binlim','binary_split','binlim_split']
def evaluate(p,cond):
    obs=forward(p,C)[0][:,-1]
    ids,pos=lines(range(5),cond in ('limited','binlim'))
    logits=forward(p,ids)[0][np.arange(len(pos)),pos].reshape(-1,2,5,5)
    return obs,np.broadcast_to(logits,(8,2,5,5))

def run(item):
    group,seed,output=item
    path=Path(output)/group/f'{seed:02d}.npz'
    cond=group.split('_')[0]
    task=Study(cond,group.endswith('_split'))
    p=init(seed)
    opt=Adam(p,LR)
    report=[]; policies=[]; answers=[]
    for t in range(STEPS+1):
        loss,grad=task.objective(p,t<STEPS)
        if t in SNAPS:
            obs,ans=evaluate(p,cond)
            policies.append(obs)
            answers.append(ans.copy())
            report.append(loss)
            assert np.isfinite(loss)
        if t<STEPS:opt.update(p,grad)
    # Store all checkpoints' policy/answer logits and final weights for replay.
    np.savez_compressed(path,steps=SNAPS,loss=report,policy=policies,answers=answers,**p)
    return group,seed

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=min(7,os.cpu_count() or 1))
    ap.add_argument('--seeds',type=int,default=64)
    ap.add_argument('--groups',nargs='+',default=GROUPS,choices=GROUPS+EXTRA)
    ap.add_argument('--out',default=str(ROOT/'runs'))
    args=ap.parse_args()
    start=time.perf_counter()
    print('Python',platform.python_version(),'numpy',np.__version__,LR,STEPS,args.workers,'workers',flush=True)
    for group in args.groups:(Path(args.out)/group).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(g,s) in enumerate(pool.map(run,[(g,s,args.out) for g in args.groups for s in range(args.seeds)])):
            if s%16==15 or s==args.seeds-1:print(i+1,g,s,round(time.perf_counter()-start,2),'s',flush=True)
