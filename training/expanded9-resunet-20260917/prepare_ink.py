"""Prepare local native-CT tiles on each official label's immutable UV frame."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import concurrent.futures as cf,hashlib,io,json,math,shutil,sys,time
from pathlib import Path
import numpy as np,numcodecs
from PIL import Image
from scipy.ndimage import map_coordinates
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'render-lib'))
from volume_sampling import Surface,Volume
from fast_volume_sampling import FastVolume
from prepare_labels import atomic,get,clean
Image.MAX_IMAGE_PIXELS=None;numcodecs.blosc.set_nthreads(1)
OPEN='https://vesuvius-challenge-open-data.s3.amazonaws.com/'
TARGETS={'PHerc0139':'20250728140407','PHerc0814':'20250804134230','PHerc1667':'20231117161658','PHercParis4':'20230205180739'}
CODEC=numcodecs.Blosc(cname='zstd',clevel=3,shuffle=numcodecs.Blosc.SHUFFLE)
def budget(add=0):
 while shutil.disk_usage(ROOT).free < 80*2**30+add:
  print('WAIT_DISK',shutil.disk_usage(ROOT).free,'need',80*2**30+add,flush=True);time.sleep(60)
def download(url,path):
 if not path.exists():
  data=get(url).content;budget(len(data));path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.partial');tmp.write_bytes(data);tmp.replace(path)
 return path

def eligibility(ink,mask):
 from numpy.lib.stride_tricks import sliding_window_view as sw
 h,w=ink.shape;ph,pw=(h+255)//256*256,(w+255)//256*256
 a=np.pad(ink,((0,ph-h),(0,pw-w))).reshape(ph//64,64,pw//64,64).any((1,3))
 v=np.pad(mask,((0,ph-h),(0,pw-w))).reshape(ph//64,64,pw//64,64).all((1,3))
 if min(v.shape)<4:return np.zeros((0,2),np.int32)
 parents=sw(v,(4,4)).all((-1,-2))&sw(a,(4,4)).any((-1,-2))
 base=np.argwhere(parents)*64
 return (base[:,None,:]+np.array([[0,0],[0,128],[128,0],[128,128]])).reshape(-1,2).astype(np.int32)

def context_tiles(coords,shape):
 h,w=shape;tiles=set()
 for y,x in np.unique(coords,axis=0):
  for yy in range(max(0,int(y)-112)//128*128,min(h,int(y)+240),128):
   for xx in range(max(0,int(x)-112)//128*128,min(w,int(x)+240),128):tiles.add((yy,xx))
 return sorted(tiles)

def origin_url(volume):
 for data in volume['data']:
  if data['type']=='ome-zarr':
   for o in data['origins']:
    if any(a.get('url')=='s3://vesuvius-challenge-open-data' for a in o['access_roots']):return OPEN+o['path'].rstrip('/')
    for access in o['access_roots']:
     if access.get('type')=='https':return access['url'].rstrip('/')+'/'+o['path'].strip('/')
 raise ValueError('No public CT route')

def transform(sample,src,dst):
 if src==dst:return np.eye(4)[:3]
 for a in sample['sample']['properties']['volume_transforms']:
  if a['from_volume_id']==src:
   for b in a['transforms']:
    if b['to_volume_id']==dst:return np.asarray(b['matrix'])
 raise ValueError(('No published transform',src,dst))

class StagedVolume(FastVolume):
 def __init__(self,url,cache,cache_gb=4):
  self.disk=cache;cache.mkdir(parents=True,exist_ok=True)
  super().__init__(url,cache_gb=cache_gb,workers=16)
  (cache/'metadata.json').write_text(json.dumps(self.meta))
 def _load(self,key):
  try:
   path=self.disk/('.'.join(map(str,key))+'.bin')
   if not path.exists():raise RuntimeError('Offline render encountered unstaged chunk '+str(key))
   payload=path.read_bytes()
   if payload==b'SPARSE_404':a=np.zeros(tuple(self.chunks),self.dtype)
   else:
    if self.codec:payload=self.codec.decode(payload)
    a=np.frombuffer(payload,self.dtype).reshape(tuple(self.chunks))
   with self.lock:
    self.cache[key]=a;self.bytes+=a.nbytes
    while self.bytes>self.limit and len(self.cache)>1:
     _,old=self.cache.popitem(last=False);self.bytes-=old.nbytes
   return a
  finally:
   with self.lock:self.inflight.pop(key,None)
 def stage(self,keys):
  from volume_sampling import fetch
  def one(key):
   p=self.disk/('.'.join(map(str,key))+'.bin')
   if p.exists():return
   sep=self.meta.get('dimension_separator','.')
   b=fetch(self.url+sep.join(map(str,key)));b=b'SPARSE_404' if b is None else b
   budget(len(b));tmp=p.with_suffix('.partial');tmp.write_bytes(b);tmp.replace(p)
  with cf.ThreadPoolExecutor(16) as ex:
   for i,_ in enumerate(ex.map(one,keys),1):
    if i%256==0 or i==len(keys):print('STAGING',i,'/',len(keys),flush=True)


def planned_keys(surface,tiles,pitch,offsets,volume):
 keys=set();last=np.asarray(volume.shape)-1;cs=np.asarray(volume.chunks)
 for i,(y,x) in enumerate(tiles):
  p,n,valid=surface.points(np.arange(y,y+128),np.arange(x,x+128),pitch)
  ends=np.stack([p+n*(offsets[0]/surface.ct_um),p+n*(offsets[-1]/surface.ct_um)])
  # All actual XY points, both depth endpoints; 16px cells bound bent geometry.
  for yy in range(0,128,16):
   for xx in range(0,128,128):
    v=valid[yy:yy+16,xx:xx+128]
    if not v.any():continue
    pts=ends[:,yy:yy+16,xx:xx+128][:,v].reshape(-1,3)[:,::-1]
    lo=np.maximum(0,np.floor(pts.min(0)).astype(int));hi=np.minimum(last,np.ceil(pts.max(0)).astype(int))
    if np.any(lo>hi):continue
    a,b=lo//cs,hi//cs
    if np.prod(b-a+1)>20000:raise ValueError('Implausible mesh bridge in chunk plan')
    keys.update((z,yy0,xx0) for z in range(a[0],b[0]+1) for yy0 in range(a[1],b[1]+1) for xx0 in range(a[2],b[2]+1))
  if i%512==0:print('PLAN',i,'/',len(tiles),'chunks',len(keys),flush=True)
 return sorted(keys)

def prepare(row,catalog):
 ident=row['id'];out=ROOT/'prepared'/ident;out.mkdir(parents=True,exist_ok=True)
 if (out/'ready.json').exists():return json.loads((out/'ready.json').read_text())
 info_path=ROOT/'labels'/ident/'info.json'
 while not info_path.exists():
  print('WAIT_LABEL',ident,flush=True);time.sleep(30)
 info=json.loads(info_path.read_text())
 resolution=info['zattrs'].get('output_resolution_um_zyx')
 if resolution:
  assert resolution[1]==resolution[2]
  info['source_pitch_um']=float(resolution[1])
 sample=catalog['samples'][row['public_scroll']]
 src_token=row['mesh'].split('-on-')[1].split('-')[0]
 src_vol=sample['volumes'][src_token];src_um=src_vol['properties']['pixel_size_um']
 dst=TARGETS[row['public_scroll']]
 if info['source_pitch_um']==9.362:dst=src_token
 dst_vol=sample['volumes'][dst];ct_um=dst_vol['properties']['pixel_size_um']
 pitch=ct_um if 8.2<=ct_um<=9.5 else 9.0
 matrix=transform(sample,src_token,dst)
 mesh=out/'mesh';base=OPEN+row['public_scroll']+'/segments/'+row['public_segment']+'/mesh/'+row['mesh']+'/'
 for name in ['meta.json','x.tif','y.tif','z.tif']:download(base+name,mesh/name)
 # The released labels follow the source mesh UV, not a separately renormalized native mesh.
 source=Surface(mesh,src_um,src_um,normal_sign=1)
 expected=np.array([source.a.shape[0]/source.scale[1],source.a.shape[1]/source.scale[0]])*src_um/info['source_pitch_um']
 actual=np.asarray(info['shape'][1:])
 if np.max(np.abs(expected-actual))>2:raise ValueError(('Source UV canvas does not match label',ident,expected.tolist(),actual.tolist()))
 # Public normalized meshes have the accepted canonical layer ordering; apply
 # determinant correction so reflected cross-scan transforms preserve the source normal.
 evidence=json.loads((ROOT/'surface-convention.json').read_text())
 if not evidence['accepted']:raise ValueError('Source surface convention unverified')
 det=float(np.linalg.det(matrix[:,:3]));sign=evidence['normal_sign']*(1 if det>0 else -1)
 s=Surface(mesh,src_um,ct_um,matrix,normal_sign=sign)
 original=np.asarray(Image.open(ROOT/'labels'/ident/'clean.png'))>0
 shape=np.ceil(actual*info['source_pitch_um']/pitch).astype(int);h,w=map(int,shape)
 sy=(np.arange(h)+.5)*pitch/info['source_pitch_um']-.5
 sx=(np.arange(w)+.5)*pitch/info['source_pitch_um']-.5
 yi=np.clip(np.rint(sy).astype(int),0,original.shape[0]-1);xi=np.clip(np.rint(sx).astype(int),0,original.shape[1]-1)
 label=original[yi[:,None],xi[None,:]];mask=np.zeros((h,w),bool)
 for y in range(0,h,64):
  _,_,v=s.points(np.arange(y,min(y+64,h)),np.arange(w),pitch);mask[y:y+len(v)]=v
 outside=int((label&~mask).sum());total=int(label.sum())
 if outside>max(32,total*.02):raise ValueError(('Ink outside exact mesh support',ident,outside,total))
 label&=mask;label_u8=label.astype(np.uint8)*255
 Image.fromarray(label_u8).save(out/'label.png');Image.fromarray(mask.astype(np.uint8)*255).save(out/'mask.png')
 coords=eligibility(label,mask);np.save(out/'coordinates.npy',coords)
 if len(coords)==0:raise ValueError('No eligible samples '+ident)
 tiles=context_tiles(coords,(h,w));np.save(out/'tiles.npy',np.asarray(tiles,np.int32))
 offsets=np.arange(-8,8)*pitch
 volume=StagedVolume(origin_url(dst_vol)+'/0',ROOT/'downloads'/ident)
 keys_path=out/'chunk-keys.json'
 if keys_path.exists():keys=json.loads(keys_path.read_text())
 else:
  keys=planned_keys(s,tiles,pitch,offsets,volume);atomic(keys_path,keys)
 print('SOURCE',ident,'shape',shape.tolist(),'samples',len(coords),'tiles',len(tiles),'chunks',len(keys),'target',dst,'pitch',pitch,flush=True)
 volume.stage(keys)
 tiles_dir=out/'tiles';tiles_dir.mkdir(exist_ok=True)
 def render(yx):
  y,x=yx;p=tiles_dir/f'{y}_{x}.blosc'
  if p.exists():return
  parts=[]
  for yy in range(y,y+128,16):
   block,valid=s.render(volume,np.arange(yy,yy+16),np.arange(x,x+128),pitch,offsets)
   block[:,~valid]=0;parts.append(block)
  values=np.concatenate(parts,axis=1)
  data=CODEC.encode(np.ascontiguousarray(values.transpose(1,2,0)))
  budget(len(data));tmp=p.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(p)
 with cf.ThreadPoolExecutor(8) as ex:
  for i,_ in enumerate(ex.map(render,tiles),1):
   if i%256==0 or i==len(tiles):print('RENDER',ident,i,'/',len(tiles),flush=True)
 volume.pool.shutdown(wait=True)
 ready=dict(id=ident,scroll=row['public_scroll'],role='train',shape=[h,w],samples=len(coords),distinct_patches=len(np.unique(coords,axis=0)),pitch_um=pitch,z_pitch_um=pitch,source='official_ink9',status='complete',label_source=info['source'],source_mesh=base,source_mesh_pitch_um=src_um,source_label_pitch_um=info['source_pitch_um'],native_volume=origin_url(dst_vol),native_ct_um=ct_um,matrix=matrix.tolist(),normal_sign=sign,offsets_um=offsets.tolist(),sampling='immutable source UV with pixel centers; official published cross-volume transform',label_outside_mesh_before_clip=outside,tiles=len(tiles),native_chunks=len(keys),all_ct_local=True)
 atomic(out/'ready.json',ready)
 # Only this source's downloaded compressed CT is temporary; output tiles are durable.
 shutil.rmtree(ROOT/'downloads'/ident)
 print('READY',ident,flush=True);return ready

def main():
 m=json.loads((ROOT/'ink-manifest.json').read_text());catalog=json.loads((ROOT/'volume-catalog.json').read_text());results=[];errors=[]
 for r in m['segments']:
  try:results.append(prepare(r,catalog))
  except Exception as e:errors.append(dict(id=r['id'],error=repr(e)));print('SOURCE_FAILED',r['id'],repr(e),flush=True)
  atomic(ROOT/'ink-status.json',dict(status='preparing',ready=len(results),total=len(m['segments']),failures=errors))
 atomic(ROOT/'ink-status.json',dict(status='failed' if errors else 'complete',ready=len(results),total=len(m['segments']),failures=errors))
if __name__=='__main__':main()
