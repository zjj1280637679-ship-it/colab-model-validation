from evaluate import *
def neighbor_gallery():
 rng=np.random.default_rng(64027)
 gallery={}
 for i in ids:
  t=par[i];pool=[list(t)]
  while len(pool)<33:
   v=t.copy();ds=rng.choice(10,4,replace=False);v[ds]+=rng.choice([-1,1],4)
   v[v<0]=1;v[v>8]=7
   if list(v) not in pool:pool.append(list(v))
  order=rng.permutation(33); gallery[int(i)]=(np.array(pool)[order],order)
 return gallery
bank=neighbor_gallery()
def getbank():
 G={}
 for i,(pool,order) in bank.items():
  G[i]=np.stack([extract(t,10,-.38)[0] for t in pool])
 return G
def near(G,t,i):
 v,_,tag=extract(t,10,-.24); s=G[i]@v;order=bank[i][1]
 r=order[np.argsort(-s)]
 assert len(r)==33
 return dict(rank33=list(r).index(0)+1,rank9=list(r[r<9]).index(0)+1,cos_near=float(np.max(s[order!=0])),near_median=float(np.median(s[order!=0])),tag2=tag)
def meta():
 G=getbank()
 c=[dict(id=i,**near(G,par[i],i)) for i in ids]
 print('control TOP1 n 33, n 9',sum(x['rank33']==1 for x in c),sum(x['rank9']==1 for x in c))
 write(c,'near_controls')
 (root/'private/bank.json').write_text(json.dumps({k:[x.tolist(),y.tolist()] for k,(x,y) in bank.items()}))
 if 'score' not in sys.argv:return
 rows=[]
 for r in csv.DictReader(open(root/'private/scores.csv')):
  if r['yaw']!='10':continue
  r.update(near(G,np.array(list(r['est']),int),int(r['id'])))
  assert r['tag2']==r['tag']
  rows.append(r)
 write(rows,'joint')
if __name__=='__main__':meta()
