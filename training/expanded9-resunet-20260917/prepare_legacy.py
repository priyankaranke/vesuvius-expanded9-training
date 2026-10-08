"""Stage all required legacy image bytes locally before physicalXYZ resampling."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import concurrent.futures as cf,functools,io,json,math,shutil,sys,time
from pathlib import Path
import numpy as np,tifffile
from PIL import Image
from scipy.ndimage import map_coordinates
from prepare_ink import ROOT,atomic,eligibility,context_tiles,CODEC,budget,download,clean
sys.path.append(str(ROOT.parent/'pherc1447-architecture-study-20260906'))
from range_tiff import HTTPRange
Image.MAX_IMAGE_PIXELS=None

def run(row):
 ident=row['id'];out=ROOT/'prepared'/ident;out.mkdir(parents=True,exist_ok=True)
 if (out/'ready.json').exists():return json.loads((out/'ready.json').read_text())
 source=ROOT/'downloads'/ident;source.mkdir(parents=True,exist_ok=True)
 labelpath=ROOT/row['label_local'] if row.get('label_local') else download(row['label_url'],out/'original-label.png')
 label=np.asarray(Image.open(labelpath).convert('L'))
 mask=np.asarray(Image.open(download(row['mask_url'],out/'original-mask.png')).convert('L'))>0
 if label.shape!=mask.shape:
  if label.shape[0]>=mask.shape[0] and label.shape[1]>=mask.shape[1] and max(np.array(label.shape)-mask.shape)<256:label=label[:mask.shape[0],:mask.shape[1]]
  else:raise ValueError(('Label/mask geometry differs',ident,label.shape,mask.shape))
 native_shape=mask.shape;ratio=row['target_um']/row['source_um'];shape=np.ceil(np.array(native_shape)/ratio).astype(int)
 h,w=map(int,shape);sy=(np.arange(h)+.5)*ratio-.5;sx=(np.arange(w)+.5)*ratio-.5
 yi=np.clip(np.rint(sy).astype(int),0,label.shape[0]-1);xi=np.clip(np.rint(sx).astype(int),0,label.shape[1]-1)
 label=label[yi[:,None],xi[None,:]];mask=mask[yi[:,None],xi[None,:]]
 if row.get('cleanup'):label,stats=clean(label,row['target_um'])
 else:stats={'policy':'original repository labels preserved'}
 label=label.copy();label[~mask]=0
 Image.fromarray(label).save(out/'label.png');Image.fromarray(mask.astype(np.uint8)*255).save(out/'mask.png')
 coords=eligibility(label>=13,mask);np.save(out/'coordinates.npy',coords)
 if not len(coords):raise ValueError('No eligible training samples '+ident)
 tiles=context_tiles(coords,(h,w));np.save(out/'tiles.npy',np.asarray(tiles,np.int32))
 source_tiles=set()
 for y,x in tiles:
  ylo=max(0,int(math.floor((y+.5)*ratio-.5)));yhi=min(native_shape[0],int(math.ceil((y+127.5)*ratio-.5))+1)
  xlo=max(0,int(math.floor((x+.5)*ratio-.5)));xhi=min(native_shape[1],int(math.ceil((x+127.5)*ratio-.5))+1)
  for yy in range(ylo//128*128,yhi,128):
   for xx in range(xlo//128*128,xhi,128):source_tiles.add((yy,xx))
 source_tiles=sorted(source_tiles)
 zs=row['depth_center']+(np.arange(16)-7.5)*ratio
 if row['reverse']:zs=zs[::-1]
 zneeded=list(range(int(np.floor(zs.min())),int(np.ceil(zs.max()))+1))
 if min(zneeded)<0 or max(zneeded)>64:raise ValueError('Insufficient measured depth for9um context')
 for z in zneeded:(source/f'{z:02d}').mkdir(exist_ok=True)
 print('LEGACY_SOURCE',ident,'shape',shape.tolist(),'entries',len(coords),'target_tiles',len(tiles),'native_tiles',len(source_tiles),'planes',zneeded,flush=True)
 def stage(z):
  dest=source/f'{z:02d}';missing=[(y,x) for y,x in source_tiles if not (dest/f'{y}_{x}.blosc').exists()]
  if not missing:return
  url=row['layers_url']+f'{z:02d}.'+row['extension']
  def save_tile(y,x,a):
   b=np.zeros((128,128),np.uint8);b[:a.shape[0],:a.shape[1]]=a
   data=CODEC.encode(b);budget(len(data));p=dest/f'{y}_{x}.blosc';tmp=p.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(p)
  if row['extension']=='tif':
   remote=HTTPRange(url)
   with tifffile.TiffFile(remote) as tf:
    p=tf.pages[0]
    if tuple(p.shape)!=native_shape:raise ValueError(('Source plane/mask mismatch',ident,z,p.shape,native_shape))
    if p.compression!=1 or p.is_tiled or not p.is_contiguous:raise ValueError('Expected contiguous original TIFF '+url)
    dtype=p.dtype.newbyteorder(tf.byteorder);first=p.dataoffsets[0]
    groups={}
    for y,x in missing:groups.setdefault(y,[]).append(x)
    for y,xs in groups.items():
     ny=min(128,native_shape[0]-y);remote.seek(first+y*native_shape[1]*dtype.itemsize)
     arr=np.frombuffer(remote.read(ny*native_shape[1]*dtype.itemsize),dtype=dtype).reshape(ny,native_shape[1])
     if dtype.itemsize==2:arr=(arr>>8).astype(np.uint8)
     elif dtype!=np.uint8:raise ValueError('Unexpected original intensity dtype')
     for x in xs:save_tile(y,x,arr[:,x:min(x+128,native_shape[1])])
   remote.session.close()
  else:
   p=download(url,source/f'{z:02d}.{row["extension"]}');a=np.asarray(Image.open(p).convert('L'))
   if a.shape!=native_shape:
    difference=np.asarray(a.shape)-native_shape
    if np.all(difference>=0) and np.max(difference)<=1:a=a[:native_shape[0],:native_shape[1]]
    else:raise ValueError(('Source plane/mask mismatch',ident,z,a.shape,native_shape))
   for y,x in missing:save_tile(y,x,a[y:min(y+128,native_shape[0]),x:min(x+128,native_shape[1])])
   p.unlink()
  print('STAGED_PLANE',ident,z,flush=True)
 with cf.ThreadPoolExecutor(4) as ex:list(ex.map(stage,zneeded))
 # No HTTP below this point: only downloaded local source tiles are read.
 @functools.lru_cache(maxsize=4096)
 def read(z,y,x):return np.frombuffer(CODEC.decode((source/f'{z:02d}'/f'{y}_{x}.blosc').read_bytes()),np.uint8).reshape(128,128)
 td=out/'tiles';td.mkdir(exist_ok=True)
 def render(yx):
  y,x=yx;p=td/f'{y}_{x}.blosc'
  if p.exists():return
  yy=np.clip((np.arange(y,y+128)+.5)*ratio-.5,0,native_shape[0]-1);xx=np.clip((np.arange(x,x+128)+.5)*ratio-.5,0,native_shape[1]-1)
  y0=int(np.floor(yy.min()));y1=int(np.ceil(yy.max()))+1;x0=int(np.floor(xx.min()));x1=int(np.ceil(xx.max()))+1
  a=np.zeros((len(zneeded),y1-y0,x1-x0),np.uint8)
  for iy in range(y0//128*128,y1,128):
   for ix in range(x0//128*128,x1,128):
    lo=max(y0,iy);hi=min(y1,iy+128);left=max(x0,ix);right=min(x1,ix+128)
    for iz,z in enumerate(zneeded):a[iz,lo-y0:hi-y0,left-x0:right-x0]=read(z,iy,ix)[lo-iy:hi-iy,left-ix:right-ix]
  grid=np.meshgrid(zs-zneeded[0],yy-y0,xx-x0,indexing='ij');b=map_coordinates(a,np.array(grid),order=1,mode='nearest',prefilter=False,output=np.float32)
  b=np.rint(b).clip(0,255).astype(np.uint8).transpose(1,2,0).copy();data=CODEC.encode(b);budget(len(data));tmp=p.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(p)
 with cf.ThreadPoolExecutor(8) as ex:
  for i,_ in enumerate(ex.map(render,tiles),1):
   if i%256==0 or i==len(tiles):print('LEGACY_RENDER',ident,i,'/',len(tiles),flush=True)
 rec=dict(id=ident,scroll=row['scroll'],role='train',shape=[h,w],samples=len(coords),distinct_patches=len(np.unique(coords,axis=0)),pitch_um=row['target_um'],z_pitch_um=row['target_um'],source=row['source'],status='complete',source_recipe=row,cleanup=stats,tiles=len(tiles),all_ct_local=True,resolution_route='physicalXYZ resampling of measured source surface; no native8.2–9.5um acquisition available',source_z_indices=zs.tolist())
 atomic(out/'ready.json',rec);read.cache_clear();shutil.rmtree(source);print('LEGACY_READY',ident,flush=True);return rec

def main():
 rows=json.loads((ROOT/'legacy-plan.json').read_text());errors=[];done=[]
 for r in rows:
  try:done.append(run(r))
  except Exception as e:errors.append(dict(id=r['id'],error=repr(e)));print('LEGACY_FAILED',r['id'],repr(e),flush=True)
  atomic(ROOT/'legacy-status.json',dict(status='preparing',ready=len(done),total=len(rows),failures=errors))
 atomic(ROOT/'legacy-status.json',dict(status='failed' if errors else 'complete',ready=len(done),total=len(rows),failures=errors))
if __name__=='__main__':main()
