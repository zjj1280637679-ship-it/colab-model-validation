# -*- coding: utf-8 -*-
"""Two small neural nets learn a discrete intermediate symbol from final-answer loss.
Run python3 experiment.py with NumPy installed. No external data or GPU required.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import csv
import itertools
import platform
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
SEEDS = list(range(64))
WIDTH, LR, STEPS = 16, 0.02, 1000
SAVE_AT = [0, 10, 25, 50, 100, 200, 500, 1000]
# s indexes all 8 messages' source contexts. The speaker never sees u or B.
# Given observed (a,t,r), the compatible hidden bit is b=a XOR t XOR r.
OBS = np.array(list(itertools.product([0, 1], repeat=3)))
B = np.bitwise_xor.reduce(OBS, axis=1)
U = np.arange(2)
Y = B[:, None] ^ U[None, :]
N = len(OBS)
assert (np.bincount(B) == [4, 4]).all()


def data(k, bypass, holdout):
    # +/-1 is a two-symbol code for each typed binary alphabet.
    # Last columns are constant bias coordinates. Reader gets a hard one-hot ID.
    sx = 2.0*OBS - 1.0
    sender = np.column_stack([sx, np.ones(N)])
    reader = np.zeros((N, 2, k, k+5))
    reader[:, :, :, :k] = np.eye(k)
    reader[:, :, :, k] = (2*U[None,:,None]-1)
    if bypass:
        reader[:, :, :, k+1:k+4] = sx[:,None,None,:]
    reader[:, :, :, -1] = 1.
    test = ((OBS[:,0,None] == 1) & (U[None,:] == 1)) if holdout else np.zeros((N,2),bool)
    return sender, reader.reshape(-1,k+5), Y, ~test


def init(k, seeds):
    def one(seed):
        rng = np.random.default_rng(seed)
        def mat(d,h):
            w = rng.normal(0, np.sqrt(2/(d-1+h)), (d,h))
            w[-1] = 0
            return w
        return mat(4,WIDTH), mat(WIDTH+1,k), mat(k+5,WIDTH), mat(WIDTH+1,1)
    return [np.stack(xs) for xs in zip(*(one(s) for s in seeds))]


def net(x, w, v):
    h = np.tanh(x @ w)
    hb = np.concatenate([h,np.ones_like(h[:,:,:1])], axis=-1)
    return hb @ v, hb


def backward(x, hb, v, grad_out):
    gw = x.T @ ((grad_out @ v[:,:-1].transpose(0,2,1)) * (1-hb[:,:,:-1]**2))
    gv = hb.transpose(0,2,1) @ grad_out
    return [gw,gv]


def evaluate(params, batch, fixed=False, gradients=False):
    sx,rx,y,train = batch
    w,v,w2,v2 = params
    ns,k = len(w),v.shape[2]
    scores, sh = net(sx,w,v)
    p = np.exp(scores-scores.max(axis=-1, keepdims=True))
    p = p / p.sum(axis=-1, keepdims=True)
    if fixed:
        p.fill(1/k)
    logit, rh = net(rx,w2,v2)
    z = logit.reshape(ns,N,2,k)
    # Expected per-ID binary cross entropy, NOT cross entropy on averaged embeddings.
    # Only the final answer labels y enter the loss. Sum over all possible discrete IDs.
    cost = np.logaddexp(0.,(1-2*y[:,:,None])*z)
    cm = (cost*train[:,:,None]).sum(axis=2)/train.sum()
    loss = (cm*p).sum(axis=(1,2))
    if not gradients:
        return p,z,loss
    gs = p*(cm-(p*cm).sum(axis=-1,keepdims=True))
    if fixed:
        gs.fill(0)
    dz = (1/(1+np.exp(-z))-y[:,:,None]) * p[:,:,None,:] * train[:,:,None]/train.sum()
    return loss, backward(sx,sh,v,gs) + backward(rx,rh,v2,dz.reshape(ns,-1,1))


def gradient_test():
    params = init(4,[17])
    gen = np.random.default_rng(27)
    for bypass in (False,True):
        batch = data(4,bypass,True)
        _,grads = evaluate(params,batch,gradients=True)
        for param,grad in zip(params,grads):
            d = gen.standard_normal(param.shape)
            d /= np.linalg.norm(d)
            tmp = param.copy()
            e = 1.e-5
            param[:] = tmp + e*d
            upper = evaluate(params,batch)[2][0]
            param[:] = tmp - e*d
            lower = evaluate(params,batch)[2][0]
            param[:] = tmp
            assert abs((upper-lower)/(2*e) - (grad*d).sum()) < 1.e-7


def measures(p,z,loss,batch,group,step,fixed):
    ns,k = p.shape[0],p.shape[-1]
    train = batch[3]
    pred = (z>0).astype(int)
    correct = pred == Y[:,:,None]
    m = p.argmax(axis=2)
    # 'fixed' has a uniformly random channel independent of the speaker.
    # For that control score each ID equally, never break a uniform tie toward ID 0.
    weights = p if fixed else np.eye(k)[m]
    per = (weights[:,:,None,:]*correct).sum(axis=-1)
    acc = per.mean(axis=(1,2))
    tr = per[:,train].mean(axis=1)
    te = None if train.all() else per[:,~train].mean(axis=1)
    joint = np.stack([weights[:,B==b].sum(axis=1)/N for b in [0,1]],axis=1)
    marginal = joint.sum(axis=1)
    ib = (joint*np.log2(np.maximum(2*joint/np.maximum(marginal[:,None,:],1.e-15),1.e-15))).sum(axis=(1,2))
    entropy = -(marginal*np.log2(np.maximum(marginal,1.e-15))).sum(axis=1)
    # Every original input receives IDs from all four same-B and all four other-B donors.
    donors = 2*joint[:,B,:]
    opposite = 2*joint[:,1-B,:]
    same_ok = (correct*donors[:,:,None,:]).sum(axis=3).mean(axis=(1,2))
    opp_ok = ((~correct)*opposite[:,:,None,:]).sum(axis=3).mean(axis=(1,2))
    shuffled = (correct*marginal[:,None,None,:]).sum(axis=-1).mean(axis=(1,2))
    sampled = (correct*p[:,:,None,:]).sum(axis=-1).mean(axis=(1,2))
    rows = []
    for i in range(ns):
        rows.append(dict(group=group,seed=SEEDS[i],step=step,loss=loss[i],acc_all=acc[i],
                         acc_train=tr[i],acc_heldout="" if te is None else te[i],
                         sampled_acc=sampled[i],B_bits=ib[i],extra_bits=entropy[i]-ib[i],
                         n_used=int((marginal[i]>0).sum()),p_top=p[i].max(axis=1).mean(),
                         shuffled_acc=shuffled[i],same_B_correct=same_ok[i],
                         opposite_B_counterfactual=opp_ok[i],
                         code="uniform" if fixed else ".".join(map(str,m[i]))))
    return rows


def run(k,bypass,holdout=False,fixed=False):
    group = ('split' if holdout else 'full')+'_'+('open' if bypass else 'only')+'_'+str(k)+('_random' if fixed else '')
    batch = data(k,bypass,holdout)
    params = init(k,SEEDS)
    moment = [np.zeros_like(w) for w in params]
    variance = [np.zeros_like(w) for w in params]
    rows = []
    for step in range(STEPS+1):
        if step in SAVE_AT:
            p,z,loss = evaluate(params,batch,fixed)
            rows.extend(measures(p,z,loss,batch,group,step,fixed))
        if step == STEPS:
            break
        _,grads = evaluate(params,batch,fixed,gradients=True)
        for w,m,v,g in zip(params,moment,variance,grads):
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            w -= LR*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1.e-8)
    return rows


def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr = csv.DictWriter(f,fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def summary(rows):
    def vals(key):
        return np.array([r[key] for r in rows])
    def avg(key):
        return float(np.mean(vals(key))) if rows[0][key] != '' else ''
    exact = vals('acc_all') == 1.
    enc = vals('B_bits') > .999999
    minimal = enc & (vals('n_used') == 2)
    use = (vals('opposite_B_counterfactual') == 1.) & (vals('same_B_correct')==1.)
    return dict(group=rows[0]['group'],seeds=len(rows),n_perfect=int(exact.sum()),
                n_B_recoverable=int(enc.sum()),n_one_ID_per_B=int(minimal.sum()),
                n_perfect_causal_code=int((enc & exact & use).sum()),
                n_minimal_perfect_causal_code=int((minimal & exact & use).sum()),
                mean_accuracy=avg('acc_all'),train=avg('acc_train'),heldout=avg('acc_heldout'),
                mean_B_bits=avg('B_bits'),mean_shuffled_acc=avg('shuffled_acc'),
                mean_same_B=avg('same_B_correct'),mean_opposite_B=avg('opposite_B_counterfactual'),
                mean_sampled_accuracy=avg('sampled_acc'),avg_top_p=avg('p_top'))


if __name__=='__main__':
    gradient_test()
    print('Python',platform.python_version(),'NumPy',np.__version__,'gradient check passed')
    all_rows,report = [],[]
    for args in [(2,False),(4,False),(2,True),(4,True),(2,False,False,True),(2,True,False,True),
                 (2,False,True),(2,True,True),(2,True,True,True)]:
        rs = run(*args)
        all_rows.extend(rs)
        report.append(summary([r for r in rs if r['step']==STEPS]))
        print(report[-1],flush=True)
    save('checkpoints.csv',all_rows)
    save('summary.csv',report)
    save('contexts.csv',[dict(i=i,a=a,t=t,r=r,b=B[i],y0=Y[i,0],y1=Y[i,1]) for i,(a,t,r) in enumerate(OBS)])
