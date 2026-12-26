"""Render the first displayed identity at the same angle for checking. No selection on outcomes."""
import csv,sys
from pathlib import Path
sys.path.insert(0,str(Path('../fine').resolve()))
from model import render
Path('examples').mkdir(exist_ok=True)
for name in ['score','native_score']:
 f=Path(name)/'raw.csv'
 if not f.is_file():continue
 for r in csv.DictReader(f.open()):
  if r['rep']==r['display']=='0':
   for label,code in [('truth',r['gt']),(name+'_'+r['arm'],r['est'])]:
    render(list(map(int,code)),f'examples/{label}.png',yaw=10,light=-.24,N=320)
