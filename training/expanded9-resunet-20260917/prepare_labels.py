"""CPU-only sparse HF label materialization. Original masks remain immutable."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import concurrent.futures as cf,hashlib,io,json,math,threading,time
from pathlib import Path
import numpy as np,requests,numcodecs
from PIL import Image
from scipy import ndimage
Image.MAX_IMAGE_PIXELS=None
ROOT=Path(__file__).resolve().parent
BASE='https://huggingface.co/buckets/scrollprize/datasets/resolve/'
COOLDOWN=0.0
RATE_LOCK=threading.Lock()
LOCAL=threading.local();LOCKS=[threading.Lock() for _ in range(64)]
numcodecs.blosc.set_nthreads(1)
def get(url):
 global COOLDOWN
 if not hasattr(LOCAL,'s'):
  LOCAL.s=requests.Session()
  try:
   from huggingface_hub import get_token
   token=get_token()
   if token:LOCAL.s.headers['Authorization']='Bearer '+token
  except ImportError:pass
 for i in range(40):
  delay=COOLDOWN-time.monotonic()
  if delay>0:time.sleep(delay)
  try:
   r=LOCAL.s.get(url,timeout=(20,90))
   if r.status_code==429:
    delay=max(65,min(600,int(r.headers.get('Retry-After','120'))))
    with RATE_LOCK:COOLDOWN=max(COOLDOWN,time.monotonic()+delay)
    print('RATE_LIMIT_BACKOFF',delay,flush=True)
    continue
   r.raise_for_status();return r
  except requests.RequestException:
   if i==39:raise
   time.sleep(min(60,2**min(i,6)))
 raise RuntimeError('HTTP retry limit: '+url)
def atomic(path,doc):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(doc,indent=2));tmp.replace(path)
def listing(path):
 url='https://huggingface.co/api/buckets/scrollprize/datasets/tree/'+path+'?recursive=true&limit=1000'
 out=[]
 while url:
  r=get(url);out.extend(r.json());url=r.links.get('next',{}).get('url')
 return out
def content(item):
 h=item['xetHash'];p=ROOT/'hf-cache'/h;p.parent.mkdir(exist_ok=True)
 with LOCKS[hash(h)%len(LOCKS)]:
  if not p.exists():p.write_bytes(get(BASE+item['path']).content)
 return p.read_bytes()
def clean(a,pitch):
 binary=a>0
 labels,n=ndimage.label(binary,structure=np.ones((3,3),np.uint8))
 areas=np.bincount(labels.ravel());objects=ndimage.find_objects(labels)
 extent=np.zeros(n+1,np.int32)
 for i,s in enumerate(objects,1):
  if s:extent[i]=max(s[0].stop-s[0].start,s[1].stop-s[1].start)
 # Remove isolated tiny components, retaining long thin strokes. Units refer to 9um.
 area9=areas*(pitch/9)**2;extent9=extent*pitch/9
 remove=(area9<16)|((area9<64)&(extent9<16));remove[0]=False
 deleted=remove[labels];result=a.copy();result[deleted]=0
 return result,dict(connectivity=8,rule='area<16px at9um OR (area<64px AND max_extent<16px at9um)',components=int(n),removed_components=int(remove.sum()),ink_pixels_before=int(binary.sum()),removed_ink_pixels=int(deleted.sum()),retained_ink_pixels=int((result>0).sum()),area_quantiles=np.quantile(area9[1:],[0,.1,.25,.5,.75,.9,.99,1]).tolist() if n else [])
def one(row):
 ident=row['id'];collection=row['label_collection'];out=ROOT/'labels'/ident;out.mkdir(parents=True,exist_ok=True)
 if (out/'info.json').exists():return json.loads((out/'info.json').read_text())
 prefix=f'ink_9um/labels/{collection}/{ident}/{ident}_inklabels.zarr'
 items=listing(prefix);lookup={r['path']:r for r in items if r['type']=='file'}
 meta=json.loads(content(lookup[prefix+'/0/.zarray']));attrs=json.loads(content(lookup[prefix+'/.zattrs']))
 shape=meta['shape'];chunks=meta['chunks'];center=shape[0]//2;array=np.zeros(shape[1:],np.uint8)
 codec=numcodecs.get_codec(meta['compressor']) if meta.get('compressor') else None
 selected=[]
 for p,item in lookup.items():
  rel=p.removeprefix(prefix+'/0/')
  if p.startswith(prefix+'/0/') and not rel.startswith('.'):
   key=tuple(int(v) for v in rel.replace('/','.').split('.'))
   if len(key)==3 and key[0]==center//chunks[0]:selected.append((key,item))
 def chunk(kv):
  key,item=kv;b=content(item);b=codec.decode(b) if codec else b
  return key,np.frombuffer(b,np.dtype(meta['dtype'])).reshape(chunks)[center%chunks[0]]
 with cf.ThreadPoolExecutor(4) as ex:
  for (z,y,x),a in ex.map(chunk,selected):
   y*=chunks[1];x*=chunks[2];hh=min(chunks[1],shape[1]-y);ww=min(chunks[2],shape[2]-x);array[y:y+hh,x:x+ww]=a[:hh,:ww]
 pitch=float(attrs['output_resolution_um_zyx'][1]) if 'output_resolution_um_zyx' in attrs else 9.362
 Image.fromarray(array).save(out/'original.png')
 cleaned,stats=clean(array,pitch);Image.fromarray(cleaned).save(out/'clean.png')
 info=dict(id=ident,source=BASE+prefix,shape=shape,center=center,source_pitch_um=pitch,cleanup=stats,zattrs=attrs,label_sha256=hashlib.sha256(array.tobytes()).hexdigest(),status='labels_ready')
 atomic(out/'info.json',info);print('LABEL',ident,json.dumps(stats),flush=True);return info
def main():
 rows=json.loads((ROOT/'ink-manifest.json').read_text())['segments']
 failures=[];results=[]
 with cf.ThreadPoolExecutor(4) as ex:
  fs={ex.submit(one,r):r for r in rows}
  for f in cf.as_completed(fs):
   try:results.append(f.result())
   except Exception as e:failures.append(dict(id=fs[f]['id'],error=repr(e)));print('FAILED',fs[f]['id'],repr(e),flush=True)
   atomic(ROOT/'label-status.json',dict(status='running',ready=len(results),total=len(rows),failures=failures))
 atomic(ROOT/'label-status.json',dict(status='failed' if failures else 'complete',ready=len(results),total=len(rows),failures=failures))
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
