"""Offline tile atlas, equal physical-scroll epochs, and bounded CPU prefetch."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import concurrent.futures as cf,json,math,time
from pathlib import Path
import numpy as np,numcodecs
from PIL import Image
ROOT=Path(__file__).resolve().parent
Image.MAX_IMAGE_PIXELS=None;numcodecs.blosc.set_nthreads(1)
DRAW=39552

def atomic(path,doc):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(doc,indent=2));tmp.replace(path)

def finalize():
 statuses={n:json.loads((ROOT/(n+'-status.json')).read_text()) for n in ['label','ink','donor','legacy','extra']}
 assert all(s['status']=='complete' and not s.get('failures') for s in statuses.values()),statuses
 expected=set('donor-'+r['id'] for r in json.loads((ROOT.parent/'donor-resunet-scratch-20260912/data.json').read_text())['segments'] if r['samples'])
 expected.update(r['id'] for r in json.loads((ROOT/'ink-manifest.json').read_text())['segments'])
 expected.update(r['id'] for r in json.loads((ROOT/'legacy-plan.json').read_text()))
 expected.update(['official-0500p2','official-man5'])
 rows=[];offset=0
 for ident in sorted(expected):
  folder=ROOT/'prepared'/ident;r=json.loads((folder/'ready.json').read_text());assert r['status']=='complete' and r['all_ct_local']
  coords=np.load(folder/'coordinates.npy');tiles=np.load(folder/'tiles.npy')
  assert len(coords)==r['samples'] and len(tiles)==r['tiles']
  assert all((folder/'tiles'/f'{y}_{x}.blosc').is_file() for y,x in tiles)
  if r['role']=='train':r['entry_offset']=offset;offset+=r['samples']
  rows.append(r)
 scrolls=sorted(set(r['scroll'] for r in rows if r['role']=='train'))
 counts={s:sum(r['samples'] for r in rows if r['role']=='train' and r['scroll']==s) for s in scrolls}
 original=json.loads((ROOT.parent/'donor-resunet-scratch-20260912/data.json').read_text())
 doc=dict(status='complete',segments=rows,scrolls=scrolls,entry_counts=counts,training_entries=offset,per_scroll_per_epoch=DRAW,epoch_draws=len(scrolls)*DRAW,updates_per_epoch=len(scrolls)*DRAW//64,epochs=10,validation_id='donor-'+original['validation_id'],validation_overlap_exclusion_um=original['validation_overlap_exclusion_um'],pool_policy='Equal39552draws per physical scroll per epoch; larger pools deterministically shuffled and carried across epochs; smaller pools all entries once plus replacement topups. Seed2026091201. Fragments sharing a physical scroll are grouped.',initialization='scratch',excluded_sources=[dict(source='Youssef Nader hidden fragments2–4 OneDrive release',reason='Public URL redirects to Microsoft sign-in and API returns401; original binary labels unavailable in local caches; preview overlays are not labels'),dict(source='Scroll3 repo20240618142022',reason='Not in Ink9 or a current public ink-label release; previous geometry audit failed; user specified the good S1/S5 repository labels'),dict(source='ink/unused/P343p',reason='Upstream unused; ink and supervision byte-identical and only one traced glyph; not a supported training label release'),dict(source='ink/unused/500p2a',reason='Superseded duplicate of included0500p2')])
 atomic(ROOT/'data.json',doc);return doc

def epoch_indices(doc,epoch):
 shuffle=np.random.default_rng(2026091201+epoch);draws=[]
 for si,s in enumerate(doc['scrolls']):
  pool=np.concatenate([np.arange(r['entry_offset'],r['entry_offset']+r['samples'],dtype=np.int64) for r in doc['segments'] if r['role']=='train' and r['scroll']==s])
  if len(pool)<=DRAW:a=np.concatenate([pool,shuffle.choice(pool,DRAW-len(pool),replace=True)])
  else:
   pieces=[];position=epoch*DRAW;remaining=DRAW
   while remaining:
    cycle,offset=divmod(position,len(pool));perm=np.random.default_rng(np.random.SeedSequence([2026091201,si,cycle])).permutation(pool);take=min(remaining,len(pool)-offset);pieces.append(perm[offset:offset+take]);position+=take;remaining-=take
   a=np.concatenate(pieces)
  assert len(a)==DRAW;draws.append(a)
 a=np.concatenate(draws);shuffle.shuffle(a);return a

class Atlas:
 def __init__(self,doc,workers=16):
  self.doc=doc;self.pool=cf.ThreadPoolExecutor(workers);self.rows=[]
  count=sum(r['tiles'] for r in doc['segments']);labelbytes=sum(np.prod(r['shape']) for r in doc['segments']);required=count*128*128*16+labelbytes
  available=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
  if available-required<128*2**30:raise MemoryError(('Atlas would breach128GiB reserve',required,available))
  self.atlas=np.empty((count,128,128,16),np.uint8);self.entries=np.empty((doc['training_entries'],3),np.int32);next_tile=0
  for ri,r in enumerate(doc['segments']):
   folder=ROOT/'prepared'/r['id'];tiles=np.load(folder/'tiles.npy');label=np.array(Image.open(folder/'label.png'));coords=np.load(folder/'coordinates.npy');h,w=r['shape']
   grid=np.full(((h+127)//128,(w+127)//128),-1,np.int32)
   def decode(item):
    i,(y,x)=item;a=numcodecs.blosc.decompress((folder/'tiles'/f'{y}_{x}.blosc').read_bytes());self.atlas[next_tile+i]=np.frombuffer(a,np.uint8).reshape(128,128,16)
   list(self.pool.map(decode,enumerate(tiles)))
   grid[tiles[:,0]//128,tiles[:,1]//128]=np.arange(next_tile,next_tile+len(tiles));next_tile+=len(tiles)
   self.rows.append(dict(row=r,label=label,grid=grid,coords=coords))
   if r['role']=='train':
    a=r['entry_offset'];self.entries[a:a+len(coords),0]=ri;self.entries[a:a+len(coords),1:]=coords
   else:self.validation_row=ri
   print('ATLAS',r['id'],len(tiles),flush=True)
  self.bytes=int(required)
 def crop(self,ri,y,x,width):
  r=self.rows[ri];label=r['label'];h,w=label.shape;y1,y2=max(0,y),min(h,y+width);x1,x2=max(0,x),min(w,x+width)
  a=np.empty((y2-y1,x2-x1,16),np.uint8)
  for yy in range(y1//128*128,y2,128):
   for xx in range(x1//128*128,x2,128):
    idx=r['grid'][yy//128,xx//128]
    if idx<0:raise ValueError(('Unprepared training context',r['row']['id'],yy,xx))
    b,c=max(y1,yy),min(y2,yy+128);d,e=max(x1,xx),min(x2,xx+128);a[b-y1:c-y1,d-x1:e-x1]=self.atlas[idx,b-yy:c-yy,d-xx:e-xx]
  target=label[y1:y2,x1:x2];padding=((max(0,-y),max(0,y+width-h)),(max(0,-x),max(0,x+width-w)))
  if any(v for pair in padding for v in pair):a=np.pad(a,(*padding,(0,0)),mode='reflect');target=np.pad(target,padding,mode='constant')
  return a,target
 def fill(self,entries,offsets,x,y):
  def one(i):
   ri,yy,xx=self.entries[entries[i]];a,b=self.crop(int(ri),int(yy)-112+int(offsets[i,0]),int(xx)-112+int(offsets[i,1]),224);x[i]=a;y[i]=b
  list(self.pool.map(one,range(len(entries))))
 def validation(self):
  r=self.rows[self.validation_row];coords=np.unique(r['coords'],axis=0)
  parts=list(self.pool.map(lambda c:self.crop(self.validation_row,int(c[0]),int(c[1]),128),coords))
  return np.stack([a.transpose(2,0,1) for a,b in parts]),np.stack([b for a,b in parts]),coords
 def close(self):self.pool.shutdown()

if __name__=='__main__':
 doc=finalize();print(json.dumps({k:v for k,v in doc.items() if k!='segments'},indent=2))
