"""Two independent scorers on same blinded rank task. Geometry tie comparisons are uniform."""
from neighbors import *
from functools import lru_cache
import onnxruntime as ort
from tempfile import NamedTemporaryFile
so=ort.SessionOptions();so.intra_op_num_threads=3;so.inter_op_num_threads=1
sess=ort.InferenceSession(str(root.parent/'alt'/'w600k_r50.onnx'),sess_options=so,providers=['CPUExecutionProvider'])
arcstore=root/'private'/'buffalo';arcstore.mkdir(exist_ok=True)
def extra():
 rng=np.random.default_rng(2427);G={}
 for i in ids:
  t=par[i];pool=[list(t)]
  while len(pool)<17:
   v=t.copy();ds=rng.choice(10,2,replace=False);v[ds]+=rng.choice([-1,1],2)
   v[v<0]=1;v[v>8]=7
   if list(v) not in pool:pool.append(list(v))
  order=rng.permutation(17); G[i]=(np.array(pool)[order],order)
 return G
@lru_cache(None)
def emb(t,light):
 token=''.join(map(str,t))+('_g' if light==-.38 else '_p')
 ef=arcstore/(token+'.npy')
 if ef.exists():return np.load(ef)
 with NamedTemporaryFile(suffix='.png') as f:
  points=render(t,f.name,10,light)
  img=cv2.imread(f.name)
 row=np.zeros((1,15),np.float32);row[0,:4]=[0,0,320,320];row[0,4:14]=np.array(points).ravel();row[0,-1]=1
 crop=m._recognizer.alignCrop(img,row)
 blob=cv2.dnn.blobFromImage(crop,1./127.5,(112,112),(127.5,127.5,127.5),swapRB=True)
 u=sess.run(None,{sess.get_inputs()[0].name:blob})[0].reshape(512)
 assert np.isfinite(u).all() and np.linalg.norm(u)>0
 u=u/np.linalg.norm(u);np.save(ef,u);return u
def rank(dist,order,tol=1e-10):
 gt=dist[order==0][0]
 k=np.count_nonzero(dist<gt-tol);n=np.count_nonzero(abs(dist-gt)<=tol)
 return [k+1,n,1./n if k==0 else 0.,float(gt),float(min(dist[order!=0]))]
def pack(vals,prefix):
 return {prefix+'_'+k:v for k,v in zip(['rank','ties','hit','dist','nearest_false'],vals)}
def matches2(t,i):
 res={};e=emb(tuple(t),-.24);v=rig(t)[:468]
 for size in [33,17]:
  G,V,order=gc[size,i]
  a=rank(1-G@e,order);b=rank(np.sqrt(np.square(V-v).sum(-1).mean(-1)),order)
  res.update(pack(a,'arc'+str(size)));res.update(pack(b,'geo'+str(size)))
 return res
if __name__=='__main__':
 gc={}
 for size,db in [(33,bank),(17,extra())]:
  for i,(pool,order) in db.items():
   gc[size,i]=(np.stack([emb(tuple(t),-.38) for t in pool]),np.stack([rig(t)[:468] for t in pool]),order)
  print('gallery ready',size,flush=True)
 c=[dict(id=i,**matches2(par[i],i)) for i in ids];write(c,'cross_control')
 print('controls',*[sum(r[k+'_hit'] for r in c) for k in ('arc33','geo33','arc17','geo17')],flush=True)
 if 'score' in sys.argv:
  rows=[]
  for r in csv.DictReader(open(root/'private/joint.csv')):
   r.update(matches2(np.array(list(r['est']),int),int(r['id'])))
   rows.append(r)
  write(rows,'cross_scores')
  for a in 'AB':
   print(a,*[sum(r[k+'_hit'] for r in rows if r['arm']==a) for k in ('arc33','geo33','arc17','geo17')],flush=True)
