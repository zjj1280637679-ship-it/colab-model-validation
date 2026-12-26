from pathlib import Path
from urllib.request import urlopen, Request
from concurrent.futures import ThreadPoolExecutor
import os,time,sys
d=Path('/tmp/inference')
def get(url):
 try:
  p=d/url.split('/')[-1]
  if p.exists():return
  with urlopen(url,timeout=42) as r:
   print(p.name,r.status,r.headers.get('Content-Length'),flush=True)
   with open(str(p)+'.tmp','wb') as f:
    while b:=r.read(1024**2):f.write(b)
  print('OK',p.name,os.stat(str(p)+'.tmp').st_size,flush=True);os.rename(str(p)+'.tmp',p)
 except Exception as e:print('error',url,str(e)[:130],flush=True)
if __name__=='__main__':
 urls=['https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3-VL-2B-Instruct-Q4_K_M.gguf','https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf','https://github.com/ggml-org/llama.cpp/releases/download/b8413/llama-b8413-bin-ubuntu-x64.tar.gz','https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b8260']
 with ThreadPoolExecutor(5) as t:list(t.map(get,urls if len(sys.argv)==1 else sys.argv[1:]))
