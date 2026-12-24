from study import *
def extra(seed):
    arm='neutral_cost'
    with np.load(ROOT/'raw'/f'{seed:02d}.npz') as z:
        p={k:z['pre_'+k] for k in init(seed)}
        opt=Adam(p,.004)
        opt.t=180
        opt.m={k:z['adam_m_'+k] for k in p}
        opt.v={k:z['adam_v_'+k] for k in p}
        np.testing.assert_allclose(evaluate(p),z['values'][4],rtol=2e-6,atol=2e-6)
    steps=[0,10,25,50,100,160,240,320]
    snaps=[];losses=[]
    for t in range(321):
        if t in steps:
            snaps.append(evaluate(p));losses.append(objective(p,arm,False)[0])
        if t<320:
            loss,grad=objective(p,arm)
            opt.update(p,grad)
    np.savez_compressed(ROOT/'raw'/f'nc_{seed:02d}.npz',values=np.stack(snaps),arms=[arm]*len(steps),steps=steps,losses=losses,**p)
    return seed
if __name__=='__main__':
    clock=time.perf_counter()
    with ProcessPoolExecutor(3) as pool:
        for seed in pool.map(extra,range(64)):print(seed,round(time.perf_counter()-clock,2),flush=True)
