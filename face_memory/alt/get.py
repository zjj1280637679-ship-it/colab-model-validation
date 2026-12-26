import urllib.request as u, os, pathlib, zipfile, shutil, concurrent.futures
def get(url):
 p='alt/'+('w600k_r50.onnx' if url.endswith('/model.onnx') else url.split('/')[-1])
 try:
  with u.urlopen(url,timeout=32) as r:
   print(url,r.status,r.headers.get("Content-Length"),flush=True)
   with open(p+'.temp','wb') as f:shutil.copyfileobj(r,f)
  os.rename(p+'.temp',p)
  print('saved',p,os.path.getsize(p),flush=True)
  if p.endswith('zip'):
   with zipfile.ZipFile(p) as z:
    print(z.namelist(),flush=True)
    for name in z.namelist():
     if 'w600k' in name:
      with z.open(name) as g,open('alt/'+os.path.basename(name),'wb') as f:shutil.copyfileobj(g,f)
 except Exception as e:print(url,repr(e)[:100],flush=True)
if __name__=='__main__':
 get('https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip')
 if not os.path.exists('alt/w600k_r50.onnx'):get('https://huggingface.co/immich-app/buffalo_l/resolve/main/recognition/model.onnx')
