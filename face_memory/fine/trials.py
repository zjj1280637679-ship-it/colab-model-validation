import numpy as np,subprocess as sp,os,json,pathlib,sys
from model import render,root,rig,export_obj
os.chdir(root)
rng=np.random.default_rng(261230)
par=rng.integers(0,9,(128,10))
assert np.unique(par,axis=0).shape[0]==len(par)
# 16 randomly chosen targets identified only after template computation.
targets=rng.permutation(128)[:16]
perm=[rng.permutation(16) for _ in range(6)]
other=rng.permutation(np.setdiff1d(np.arange(128),targets))
shuffle=rng.permutation(128)
d=dict(par=par.tolist(),targets=targets.tolist(),perm=np.array(perm).tolist(),other=other.tolist(),shuffle=shuffle.tolist())
pathlib.Path('private/key.json').write_text(json.dumps(d,indent=1))
def panel(tiles,path,cols,upper,labels):
 H,W,top=(138,270,30) if upper else (163,270,147)
 cmd=['montage','-font','DejaVu-Sans-Bold','-fill','white','-pointsize','17','-background','#202934']
 for f,l in zip(tiles,labels):cmd.extend(['(','-label',str(l),f,'-crop',f'{W}x{H}+25+{top}','+repage',')'])
 sp.run(cmd+['-tile',str(cols)+'x','-geometry','+3+4',path],check=True)
def face(t,id,upper):
 f='/tmp/render'+str(id)+'.png';render(t,f,17 if upper else -14,light=-.35,N=320);return f
if __name__=='__main__':
 for upper in [True,False]:
  pre='u' if upper else 'l'
  p=[face(par[i],k,upper) for k,i in enumerate(targets)]
  for j,a in enumerate(perm):panel([p[i] for i in a],f'obs/{pre}{j+1}.png',4,upper,[f'{k+1:02d}' for k in range(16)])
  q=[];labels=[]
  for k in range(5):
   for val in [0,4,8]:
    t=[4]*10;t[k if upper else 5+k]=val
    q.append(face(t,str(k)+'a'+str(val),upper));labels.append(('EO TB W'.replace(' ','')[k] if upper else 'NMLJC'[k])+'  '+str(val))
  panel(q,'obs/'+pre+'ref.png',3,upper,labels)
