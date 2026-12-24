"""Final counterfactual record for all 21 words per checkpoint in the two limited conditions."""
from analyze import *
if __name__=='__main__':
    rows=[]
    for k in ['limited','aligned_limited']:
        for seed in range(32):
            with np.load(ROOT/'runs'/k/f'{seed:02d}.npz') as z:
                for stage,step in enumerate(z['steps']):
                    pred=z['ans'][stage,0,:,:,:2].argmax(-1)
                    for w,pr in zip(WORDS,pred):
                        row=dict(group=k,seed=seed,step=step,note=render(w))
                        labels=['v2','v1','initial']
                        for j,name in enumerate(labels):row[name]=float((pr==Y[j]).mean())
                        row['matches']=next((v for v in labels if row[v]==1.),'other')
                        rows.append(row)
    write(ROOT/'counterfactuals.csv',rows)
    for rec in csv.DictReader((ROOT/'final.csv').open(encoding='utf-8-sig')):
        if rec['stable_count']!='1' and rec['stable_single']!='1':continue
        out={(r['note']):r['matches'] for r in rows if r['group']==rec['kind'] and r['step']==400 and r['seed']==int(rec['seed']) and r['note'] in ('-','0','1','X','Y','00','11','XX','YY')}
        print(rec['kind'],rec['seed'],[rec[k] for k in ('valid','one_bad','two_bad','older_bad_heldout','perfect24','perfect32')],out)
