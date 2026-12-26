"""Fixed sensor: one pass, no text. Runs before reading test identities. No target parameters."""
import sys, tempfile, json
from pathlib import Path
sys.path.insert(0,str(Path('../fine').resolve()))
from model import render
from PIL import Image
import numpy as np
def observe(kind):
 H,s,top,angle,start=(138,171,30,17,0) if kind=='u' else (163,196,147,-14,5)
 raw=np.asarray(Image.open('../fine/obs/'+kind+'1.png').convert('RGB'),dtype=np.float32)
 def features(p):
  # half-resolution grid, average RGB intensity, no target-dependent preprocessing.
  return p[::2,::2].mean(-1).ravel()
 seq=[]
 for i in range(16):
  r,c=divmod(i,4);y=4+s*r;x=3+276*c
  seq.append(features(raw[y:y+H,x:x+270]))
 X=np.array(seq)
 def synth(v):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'render.png'
   render(v,path,yaw=angle,light=-.35,N=320)
   a=np.asarray(Image.open(path),dtype=np.float32)
   return features(a[top:top+H,25:295])
 neutral=synth([4]*10); out=[]
 for d in range(start,start+5):
  examples=[]
  for i in range(9):
   v=[4]*10;v[d]=i;examples.append(synth(v))
  # nearest marginal template with all other controls neutral.
  err=np.square(np.array(examples)[None,:,:]-X[:,None,:]).mean(-1)
  out.append(err.argmin(1))
 return np.array(out).T
if __name__=='__main__':
 u=observe('u');l=observe('l')
 Path('inputs/sensor.json').write_text(json.dumps(np.hstack((u,l)).tolist(),indent=1))
 for kind,step,h in [('u',171,138),('l',196,163)]:
  import subprocess as sp
  for i in range(16):
   row,col=divmod(i,4)
   sp.run(['convert','../fine/obs/'+kind+'1.png','-crop',f'270x{h}+{3+276*col}+{4+step*row}','+repage','-depth','8',f'inputs/{kind}{i:02}.png'],check=True)
 print(np.hstack((u,l)))
