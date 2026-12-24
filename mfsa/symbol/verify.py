"""Verify the bundled experiment's expected counts and cross-check endpoint reruns."""
import csv
from pathlib import Path
from collections import Counter
root = Path(__file__).resolve().parent
def load(name):
    with (root/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
allrows = load('checkpoints.csv')
assert len(allrows) == 9*8*64
main = {(r['group'],r['seed']):r for r in allrows if r['step']=='1000'}
assert len(main)==9*64
contexts=load('contexts.csv')
b=[int(x['b']) for x in contexts]
for x in contexts:
    assert (int(x['a']) ^ int(x['r']) ^ int(x['t'])) == int(x['b'])
for (group,seed),r in main.items():
    if 'random' in group:
        continue
    symbols=list(map(int,r['code'].split('.')))
    ids=[set(i for i,y in zip(symbols,b) if y==v) for v in [0,1]]
    assert (not ids[0].intersection(ids[1])) == (float(r['B_bits'])>.999999)
    if group.startswith('full_only'):
        assert (r['acc_all']=='1.0')==(float(r['B_bits'])>.999999)
        if r['acc_all']=='1.0':
            assert r['same_B_correct']==r['opposite_B_counterfactual']=='1.0'
assert Counter(r['n_used'] for (g,s),r in main.items() if g=='full_only_4' and r['acc_all']=='1.0') == {'2':5,'3':8,'4':10}
assert Counter(r['code'] for (g,s),r in main.items() if g=='full_only_2' and r['acc_all']=='1.0')=={'0.1.1.0.1.0.0.1':14,'1.0.0.1.0.1.1.0':8}
assert sum(int(r['direct_bit_exact']) for r in load('visible_codes.csv') if r['group']=='full_open_4')==40
pressure=load('pressure_raw.csv')
assert len(pressure)==6*64*2
for r in pressure:
    if (r['group'],r['p_hidden']) in [('open','0.0'),('only','1.0')]:
        reference=main['full_'+r['group']+'_2',r['seed']]
        assert all(r[k]==reference[k] for k in ('B_bits','code','acc_all'))
assert [int(r['B_code']) for r in load('pressure_summary.csv')]==[0,0,0,0,8,22]
print("All recorded counts, message partitions and paired endpoints verified.")
