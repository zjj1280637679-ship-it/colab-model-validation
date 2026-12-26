from cross import *
def getset(i):
 t=par[i]; variants=[t.copy()]
 for k in range(10):
  for delta in (-1,1):
   v=t.copy();v[k]+=delta
   if v[k]>=0 and v[k]<=8:variants.append(v)
 order=np.random.default_rng(2026+int(i)).permutation(len(variants))
 p=np.array(variants)[order]
 return np.stack([emb(tuple(y),-.38) for y in p]),np.stack([rig(y)[:468] for y in p]),order
gall={i:getset(i) for i in ids}
def one(t,i):
 G,V,ordr=gall[i];v=rig(t)[:468]
 arc=pack(rank(1-G@emb(tuple(t),-.24),ordr),'arc1')
 geo=pack(rank(np.sqrt(np.square(V-v).sum(-1).mean(-1)),ordr),'geo1')
 equal=pack(rank(1-G@emb(tuple(t),-.38),ordr),'equal1')
 return dict(n=len(G),**arc,**geo,**equal)
c=[dict(id=i,**one(par[i],i)) for i in ids];write(c,'microcontrol')
print('one-step controls',*[sum(r[k+'_hit'] for r in c) for k in ('arc1','geo1','equal1')],min(r['n'] for r in c),max(r['n'] for r in c),flush=True)
if 'score' in sys.argv:
 rows=[]
 for r in csv.DictReader(open(root/'private/joint.csv')):
  t=np.array(list(r['est']),int);r.update(one(t,int(r['id'])));rows.append(r)
 write(rows,'micro')
 for a in 'AB':print(a,*[sum(r[k+'_hit'] for r in rows if r['arm']==a) for k in ('arc1','geo1','equal1')])
