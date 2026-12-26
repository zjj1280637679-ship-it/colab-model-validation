from inference import *
import sys
for i in range(150):
 try:
  r=json.load(u.urlopen(P+'/health',timeout=1));break
 except Exception: time.sleep(1)
else:raise ValueError("Not ready")
t=call(sysmsg+record('B',[2,3,6,8,1]),129)
print('SANITY',t,flush=True)
main()
