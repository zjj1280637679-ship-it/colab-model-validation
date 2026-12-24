"""Show noteworthy runs; these examples are descriptive, not new hypothesis tests."""
import csv
from pathlib import Path
from collections import Counter
base=Path(__file__).parent
def load(n):
    with (base/n).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
rows=load('final.csv')
for g in dict.fromkeys(r['group'] for r in rows):
 z=[r for r in rows if r['group']==g]
 print(g,Counter(r['signal'] for r in z),'used new',sum(int(r['any_new']) for r in z),'perfect',sum(float(r['full_acc'])==1 for r in z),'stable count',sum(int(r['stable_name']) for r in z),'test',sum(float(r['test_acc'] or 0) for r in z)/len(z))
 if g=='teacher':print('prequery',Counter(r['teacher_prequery'] for r in z))
 for r in z:
    if r['n_names']!='0' or (g=='open' and r['all_B']=='1'):
        print('  ',*[r[k] for k in ['seed','initial_code','prior_code','code','full_acc','remove_acc','shuffle_acc','same_length_flip_B','stable_causal_new']])
