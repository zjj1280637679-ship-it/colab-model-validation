from transformer import *
import time
from concurrent.futures import ProcessPoolExecutor
def test(args):
    condition,seed,lr=args
    task=Study(condition)
    p=init(seed)
    optimizer=Adam(p,lr)
    t=time.perf_counter()
    logs=[]
    for i in range(1,401):
        loss,grad=task.objective(p)
        optimizer.update(p,grad)
        if i in (100,200,400):
            ids=Study('direct').ids
            pred=forward(p,ids)[0][:,-1].argmax(-1)
            logs.append((i,round(float(loss),4),float((pred==Y.ravel()).mean())))
    return args, logs, round(time.perf_counter()-t,2)
if __name__=='__main__':
    with ProcessPoolExecutor(7) as pool:
        for x in pool.map(test,product(['direct','teacher'],range(101,105),[.004,.01])):print(x,flush=True)
