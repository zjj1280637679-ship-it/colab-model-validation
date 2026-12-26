from native_client import *
import sys,traceback
from runmore import dictionary
# Grammar enforces the shape of the note, not any target values.
sides=[('close-set','wide-set','normally spaced'),('narrow','open','of average openness'),('downturned','upturned','level'),('low','high','of average height'),('narrow','broad','of average width')]
voc=[[level(i,*s) for i in range(9)] for s in sides]
def grammar(a):
 rules=['root ::= '+' "\\n" '.join(['person']*16)]
 if a=='A':
  rules.append('person ::= "Eyes are " spacing " and " opening ". Corners are " tilt ". Brows are " brow " and temples are " width "."')
  for name,options in zip(['spacing','opening','tilt','brow','width'],voc):
   rules.append(name+' ::= '+' | '.join(map(json.dumps,options)))
 elif a=='N':
  rules.append('person ::= "Eyes are " d " apart and " d " open. Corners tilt to " d ". Brows rise to " d " and temples span " d "."')
 elif a=='B':
  rules.append('person ::= "upper(" d "," d "," d "," d "," d ")"')
 else:rules.append('person ::= '+' '.join(['d']*10))
 if a!='A': rules.append('d ::= [0-8]')
 return '\n'.join(rules)
def decode(a,row):
 if a=='A':
  m=re.fullmatch(r'Eyes are (.*?) and (.*?)\. Corners are (.*?)\. Brows are (.*?) and temples are (.*?)\.',row)
  return [v.index(x) for v,x in zip(voc,m.groups())]
 return list(map(int,re.findall('[0-8]',row)))
upper="""The first picture is a reference chart. Each row changes one facial feature from low through average to high. The second shows sixteen DIFFERENT partial faces in four rows. Compare every face to the references. Observe eye spacing (close-set to wide-set), eyelid opening (narrow to open), outer corner tilt (downturned to upturned), brow height (low to high), and temple width (narrow to broad), in this order. Write a separate observation for each face, left to right then top to bottom. No labels, one face per line. """
instruction={'A':'Use only plain English descriptions. Describe each feature as average or as slightly, moderately, very, or extremely toward one end. No measurements, numbers or code.',
'N':'Use English sentences with numeric measurements for the five features. Each ranges from 0 through 8, with 4 average. Use intermediate values too.',
'B':'Use upper(spacing,opening,tilt,height,width) with numeric arguments for the five features. Each ranges from 0 through 8, with 4 average. Use intermediate values too.'}
lower="""Reconstruct sixteen faces in row order. The first image is a lower-face reference. Each row varies one feature from 0 to 4 to 8, from one extreme through average to the other. The second image shows sixteen lower faces in four rows, left to right then top to bottom. The upper-face notes below are in the SAME order. Return one line of ten digits from 0 through 8 per face, no spaces. First preserve the five values from its note: eye spacing (close-set to wide-set), eyelid opening (narrow to open), corner tilt (downturned to upturned), brow height (low to high), temple width (narrow to broad). Average and level mean 4. Slightly, moderately, very, extremely mean 1, 2, 3, 4 steps from average. Then estimate the five lower features from the images: nose width, mouth width, lip thickness, jaw width, chin length, from narrow/thin/short to wide/thick/long. Use intermediate values. Notes follow on separate lines.\n"""
def job(task):
 a,k=task
 for stage in ['u','l']:
  name=Path(f'native/{a}{k}_{stage}.json');seed=(7341 if stage=='u' else 12283)+k
  q=upper+instruction[a] if stage=='u' else lower+note
  fmt=a if stage=='u' else 'F'
  imgs=[f'../fine/obs/{stage}ref.png',f'../fine/obs/{stage}{k}.png']
  if not name.exists():
   s,usage,timing=call(q,seed,imgs,grammar(fmt),800 if stage=='u' else 220)
   name.write_text(json.dumps(dict(arm=a,rep=k,stage=stage,images=imgs,seed=seed,query=q,grammar=grammar(fmt),out=s,usage=usage,timing=timing)))
  note=json.loads(name.read_text())['out']
  rows=[decode(fmt,row) for row in note.splitlines()]
  assert len(rows)==16 and all(len(r)==(5 if stage=='u' else 10) for r in rows), (name,note)
  print(a,k,stage,len(set(map(tuple,rows))),time.time()-t0,flush=True)
if __name__=='__main__':
 t0=time.time();Path('native').mkdir(exist_ok=True)
 tasks=[(a,k) for k in range(1,7) for a in ['ANB','NBA','BAN'][(k-1)%3]]
 with ThreadPoolExecutor(6) as t:
  futs=[t.submit(job,x) for x in tasks]
  for f in futs:
   try:f.result()
   except Exception:traceback.print_exc()
