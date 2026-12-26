import json, pathlib, re, time, itertools,base64,os
from pathlib import Path
import urllib.request as u
from concurrent.futures import ThreadPoolExecutor
P='http://127.0.0.1:18389'
def call(query,seed,images=(),grammar=None,nt=5):
 c=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(Path(f).read_bytes()).decode())) for f in images]
 c.append(dict(type='text',text=query))
 payload=dict(messages=[dict(role='user',content=c)],temperature=.35,seed=seed,max_tokens=nt,top_p=.95,grammar=grammar or 'root ::= [0-8] [0-8] [0-8] [0-8] [0-8]',cache_prompt=True)
 r=json.load(u.urlopen(u.Request(P+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'}),timeout=1180))
 m=r['choices'][0]['message']
 assert not m.get('reasoning_content') and not m.get('tool_calls')
 s=m['content']
 if grammar is None:assert re.fullmatch('[0-8]{5}',s),s
 return s,r['usage'],r.get('timings',{})
def level(i,neg,pos,neutral):
 if i==4:return neutral
 return ['slightly','moderately','very','extremely'][abs(i-4)-1]+' '+(neg if i<4 else pos)
def record(a,t):
 e,o,s,b,w=t[:5]
 if a=='B':return f'upper({e},{o},{s},{b},{w})'
 if a=='N':return f'The eyes are {e} apart and {o} open. The outer corners tilt to {s}, the brows rise to {b}, and the temples span {w}.'
 assert a=='A'
 return 'The eyes are '+level(e,'close-set','wide-set','normally spaced')+' and '+level(o,'narrow','open','of average openness')+'. The outer corners are '+level(s,'downturned','upturned','level')+'. The brows are '+level(b,'low','high','of average height')+' and the temples are '+level(w,'narrow','broad','of average width')+'.'
sysmsg="""Read an upper-face observation. Return exactly five digits from 0 through 8, one for each measurement in this order: eye spacing (close-set to wide-set), eye opening (narrow to open), outer corner tilt (downturned to upturned), brow height (low to high), temple width (narrow to broad). Preserve all supplied values. Average or level is 4. For adjectives, slightly means 1 step from 4, moderately 2 steps, very 3 steps, extremely 4 steps. No explanations.
Observation: """
def main():
 src=json.load(open('inputs/sensor.json'));jobs=[]
 for j in range(16):
  for a in ['ANB','NBA','BAN'][j%3]:
   for rep in range(6):jobs.append((a,j,rep))
 def run(task):
  a,j,k=task;seed=42100+j*37+k;note=record(a,src[j]);fp=Path(f'results/{a}{j:02}_{k}.json')
  if fp.exists():return
  s,usage,elapsed=call(sysmsg+note,seed)
  fp.write_text(json.dumps(dict(arm=a,display=j,rep=k,seed=seed,source=src[j],note=note,out=s,usage=usage,timing=elapsed)))
 start=time.time()
 with ThreadPoolExecutor(6) as t:
  for k,_ in enumerate(t.map(run,jobs)):
   if k%18==17:print('DONE',k+1,round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
