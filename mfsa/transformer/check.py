from transformer import *
def check():
    print('params',sum(a.size for a in init(1).values()))
    p=init(900,np.float64)
    rng=np.random.default_rng(201)
    seq,pos=lines(range(5))
    logits=forward(p,seq)[0]
    np.testing.assert_allclose(logits[:,2],forward(p,C)[0][:,-1].repeat(10,axis=0),atol=1e-11)
    plain=Study('direct')
    np.testing.assert_allclose(logits[4::5,4],forward(p,plain.ids)[0][:,4],atol=1e-11)
    for cond in ['open','direct','teacher','limited','old','binary','binlim']:
        task=Study(cond,True,np.float64)
        cost,g=task.objective(p)
        errors=[]
        for k in p:
            raw=p[k].copy()
            delta=rng.standard_normal(raw.shape)
            delta/=np.linalg.norm(delta)
            eps=1e-6
            p[k][:]=raw+eps*delta
            up=task.objective(p,False)[0]
            p[k][:]=raw-eps*delta
            down=task.objective(p,False)[0]
            p[k][:]=raw
            fd=(up-down)/(2*eps)
            manual=(g[k]*delta).sum()
            errors.append(abs(fd-manual))
        print(cond,'maximum finite difference error',max(errors))
        assert max(errors)<2.e-6
if __name__=='__main__':check()
