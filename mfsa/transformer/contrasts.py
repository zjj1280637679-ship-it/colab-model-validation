from transformer import np
import csv
from pathlib import Path
rs=list(csv.DictReader((Path(__file__).parent/'final.csv').open(encoding='utf-8-sig')))
rng=np.random.default_rng(20261225)
idx=rng.integers(0,64,size=(20000,64))
for a,b,k in [('open','old','full_acc'),('open_split','old_split','test_acc'),('open_split','direct_split','test_acc'),('binary','open','any_new'),('binlim','binary','stable_name'),('binlim_split','binary_split','test_acc')]:
    x,y=(np.array([float(r[k]) for r in sorted((z for z in rs if z['group']==g),key=lambda z:int(z['seed']))]) for g in (a,b))
    pair=x-y
    print(a,b,k, 'percentage points',pair.mean()*100,'paired percentile 95% interval',np.percentile(pair[idx].mean(axis=1)*100,[2.5,97.5]))
for n in [0,2,15,43,59]:
    p=n/64;z=1.959963984540054
    c=(p+z*z/128)/(1+z*z/64);m=z*np.sqrt(p*(1-p)/64+z*z/(4*64**2))/(1+z*z/64)
    print(n,'of 64 Wilson interval (%)',max(0,c-m)*100,(c+m)*100)
