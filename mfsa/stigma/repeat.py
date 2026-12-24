from study import *
if __name__=='__main__':
    (ROOT/'raw').mkdir(exist_ok=True)
    clock=time.perf_counter()
    with ProcessPoolExecutor(3) as pool:
        for seed in pool.map(run,range(32,64)):print(seed,round(time.perf_counter()-clock,2),flush=True)
