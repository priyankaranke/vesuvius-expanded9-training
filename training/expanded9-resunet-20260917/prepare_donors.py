"""Reuse every accepted 814/841/9B entry and its already-local native context."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import concurrent.futures as cf,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent/'donor-resunet-scratch-20260912'))
from packed_data import NativeCanvas
from prepare_ink import atomic,context_tiles,CODEC,budget

def one(row):
 ident='donor-'+row['id'];out=ROOT/'prepared'/ident;out.mkdir(parents=True,exist_ok=True)
 if (out/'ready.json').exists():return json.loads((out/'ready.json').read_text())
 coords=np.load(Path(row['original_folder'])/'coordinates.npy')[:,:2].astype(np.int32)
 assert len(coords)==row['samples']
 canvas=NativeCanvas(row);h,w=canvas.label.shape
 Image.fromarray(canvas.label).save(out/'label.png')
 np.save(out/'coordinates.npy',coords)
 tiles=context_tiles(coords,(h,w));np.save(out/'tiles.npy',np.asarray(tiles,np.int32))
 td=out/'tiles';td.mkdir(exist_ok=True)
 def tile(yx):
  y,x=yx;p=td/f'{y}_{x}.blosc'
  if not p.exists():
   a,_=canvas.crop(y,x,128);b=CODEC.encode(np.ascontiguousarray(a));budget(len(b));tmp=p.with_suffix('.partial');tmp.write_bytes(b);tmp.replace(p)
 with cf.ThreadPoolExecutor(8) as ex:list(ex.map(tile,tiles))
 rec=dict(id=ident,scroll=row['scroll'],role=row['role'],shape=[h,w],samples=len(coords),distinct_patches=len(np.unique(coords,axis=0)),pitch_um=row['recipe']['xy_pitch_um'],z_pitch_um=row['recipe']['z_pitch_um'],source='reference_814_841_9B',status='complete',source_row=row,tiles=len(tiles),all_ct_local=True)
 atomic(out/'ready.json',rec);print('DONOR_READY',ident,len(coords),len(tiles),flush=True);return rec

def main():
 doc=json.loads((ROOT.parent/'donor-resunet-scratch-20260912/data.json').read_text());rows=doc['segments'];results=[]
 for r in rows:
  if r['samples']:results.append(one(r))
  atomic(ROOT/'donor-status.json',dict(status='preparing',ready=len(results),total=len(rows)))
 atomic(ROOT/'donor-status.json',dict(status='complete',ready=len(results),total=len(rows),validation_id='donor-'+doc['validation_id']))
if __name__=='__main__':main()
