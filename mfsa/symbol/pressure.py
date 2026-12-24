"""Follow-up: exact mix between providing and hiding the reader's direct evidence.
Run after experiment.py. Reuses its initialization and all optimization settings.
"""
from experiment import init, data, evaluate, measures, save, STEPS, LR, SEEDS, OUT, OBS, B, np, csv


def mix(p):
    closed,opened = data(2,False,False),data(2,True,False)
    params = init(2,SEEDS)
    moment = [np.zeros_like(w) for w in params]
    variance = [np.zeros_like(w) for w in params]
    for t in range(1,STEPS+1):
        _, gc = evaluate(params, closed, gradients=True)
        _, go = evaluate(params, opened, gradients=True)
        for w,m,v,gc_i,go_i in zip(params,moment,variance,gc,go):
            g=p*gc_i+(1-p)*go_i
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            w -= LR*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1.e-8)
    rows = []
    for mode,batch in [('only',closed),('open',opened)]:
        prob,z,loss=evaluate(params,batch)
        for r in measures(prob,z,loss,batch,mode,STEPS,False):
            rows.append(dict(p_hidden=p,**r))
    return rows


def analyze(rows):
    for p in sorted(set(r['p_hidden'] for r in rows)):
        closed=[r for r in rows if r['p_hidden']==p and r['group']=='only']
        opened=[r for r in rows if r['p_hidden']==p and r['group']=='open']
        assert all(c['code']==o['code'] for c,o in zip(closed,opened))
        def mean(records,k):
            return float(np.mean([float(r[k]) for r in records]))
        yield dict(p_hidden=p,seeds=len(closed),
                   B_code=sum(float(r['B_bits'])>.99999 for r in closed),
                   perfect_when_hidden=sum(float(r['acc_all'])==1. for r in closed),
                   perfect_on_both=sum(float(c['acc_all'])==float(o['acc_all'])==1. for c,o in zip(closed,opened)),
                   hidden_acc=mean(closed,'acc_all'),open_acc=mean(opened,'acc_all'),
                   B_bits=mean(closed,'B_bits'),open_after_shuffle=mean(opened,'shuffled_acc'))


def visible_codes():
    def info(messages,x):
        joint=np.stack([np.bincount(messages[x==v],minlength=4) for v in [0,1]])/8
        return float((joint*np.log2(np.maximum(2*joint/np.maximum(joint.sum(axis=0),1.e-15),1.e-15))).sum())
    values=[]
    with (OUT/'checkpoints.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if int(r['step'])!=STEPS or 'random' in r['group'] or 'split' in r['group']:
                continue
            m=np.array(list(map(int,r['code'].split('.'))))
            bits={key:info(m,x) for key,x in zip(['a','t','r'],OBS.T)}
            assert abs(info(m,B)-float(r['B_bits']))<1.e-9
            values.append(dict(group=r['group'],seed=r['seed'],**bits,B=r['B_bits'],
                               direct_bit_exact=int(max(bits.values())>.99999)))
    save('visible_codes.csv',values)


if __name__=='__main__':
    visible_codes()
    rows=[]
    for p in (0.,0.01,0.10,0.50,0.90,1.):
        part=mix(p)
        print(next(analyze(part)),flush=True)
        rows.extend(part)
    save('pressure_raw.csv',rows)
    save('pressure_summary.csv',list(analyze(rows)))
