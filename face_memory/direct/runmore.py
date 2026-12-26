"""Exploratory controls after the main trial. D: literal lookup table, W: English number names. U/L: direct vision."""
from inference import *
def dictionary():
 fields=['eye spacing','eye opening','outer corner tilt','brow height','temple width']
 sides=[('close-set','wide-set','normally spaced'),('narrow','open','of average openness'),('downturned','upturned','level'),('low','high','of average height'),('narrow','broad','of average width')]
 return '\n'.join(fields[k]+': '+', '.join(level(i,*v)+'='+str(i) for i in range(9)) for k,v in enumerate(sides))
def prompt(a):
 if a=='D':return sysmsg.split('Observation:')[0]+'Use the following direct lookup for each field.\n'+dictionary()+'\nObservation: '
 return sysmsg
def describe(a,t):
 if a=='D':return record('A',t)
 return record('N',['zero one two three four five six seven eight'.split()[x] for x in t])
def run(task):
 a,j,k=task;seed=42100+j*37+k
 if a in 'ul':
  fp=Path(f'vision/{a}{j:02}_{k}.json')
  if fp.exists():return
  axes={'u':'eye spacing (close to far), eyelid opening (narrow to open), outer eye tilt (down to up), eyebrow height (low to high), temple width (narrow to wide)','l':'nose width (narrow to wide), mouth width (narrow to wide), lip thickness (thin to thick), jaw width (narrow to wide), chin length (short to long)'}[a]
  q='Estimate these five features of the synthetic face in this cropped image, in order: '+axes+'. Each feature ranges from 0 to 8. Use 4 for average, 0 and 8 for extremes. Return just five digits without spaces.'
  img=f'inputs/{a}{j:02}.png'
  s,usage,timing=call(q,seed,[img]);extra=dict(query=q,image=img)
 else:
  fp=Path(f'results/{a}{j:02}_{k}.json')
  if fp.exists():return
  src=json.load(open('inputs/sensor.json'))[j]
  note=describe(a,src)
  s,usage,timing=call(prompt(a)+note,seed);extra=dict(note=note,source=src)
 fp.write_text(json.dumps(dict(arm=a,display=j,rep=k,seed=seed,out=s,usage=usage,timing=timing,**extra)))
if __name__=='__main__':
 Path('vision').mkdir(exist_ok=True)
 jobs=[(a,j,k)for a in 'DW' for j in range(16) for k in range(6)]+[(a,j,0)for a in 'ul' for j in range(16)]
 start=time.time()
 with ThreadPoolExecutor(6) as t:
  for k,_ in enumerate(t.map(run,jobs)):
   if k%12==11:print(k+1,round(time.time()-start,2),flush=True)
