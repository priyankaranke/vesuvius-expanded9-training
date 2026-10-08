"""Official labeled specimens absent from Ink9 and the three-donor corpus."""
from prepare_ink import *
ROWS=[dict(id='official-0500p2',scroll='PHerc0500P2',folder='0500p2/-1',label='-1_inklabels_v2.tif',source_um=2.215,volume='20250526151718',level=2,pitch=8.86,reason='Published cross-scan native affine has established non-rigid residual; sample the same-scan8.86um pyramid'),dict(id='official-man5',scroll='PHercMAN5',folder='man5/MAN5_outer_3',label='MAN5_outer_3_inklabels.tif',source_um=2.399,volume='20260311104824',level=2,pitch=9.,reason='No separate native9um acquisition; source-volume pyramid sampled at9um physical spacing')]

def run(r,catalog):
 ident=r['id'];out=ROOT/'prepared'/ident;out.mkdir(parents=True,exist_ok=True)
 if (out/'ready.json').exists():return json.loads((out/'ready.json').read_text())
 base='https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/'+r['folder']+'/'
 mesh=out/'mesh'
 for name in ['meta.json','x.tif','y.tif','z.tif']:download(base+name,mesh/name)
 lp=download(base+r['label'],out/'original-label.tif');raw=np.asarray(Image.open(lp))
 if raw.ndim==3:raw=raw[...,0]
 if raw.max()<=1:raw=raw*255
 factor=2**r['level'];matrix=np.eye(4)[:3]/factor;matrix[:,3]=-(factor-1)/2/factor
 ct_um=r['source_um']*factor;s=Surface(mesh,r['source_um'],ct_um,matrix,normal_sign=1)
 expected=np.rint(np.array(s.a.shape[:2])/s.scale[::-1]).astype(int)
 if not np.array_equal(expected,raw.shape):
  valid=s.valid;yy=np.flatnonzero(valid.any(1));xx=np.flatnonzero(valid.any(0));y0,y1=yy[0],yy[-1]+1;x0,x1=xx[0],xx[-1]+1
  endpoint=np.rint((np.array([y1-y0,x1-x0])-1)/s.scale[::-1]).astype(int)+1
  if not np.array_equal(endpoint,raw.shape):raise ValueError(('Source label/XYZ canvas mismatch',ident,raw.shape,expected,endpoint))
  s.a=s.a[y0:y1,x0:x1];s.valid=s.valid[y0:y1,x0:x1]
 shape=np.ceil(np.array(raw.shape)*r['source_um']/r['pitch']).astype(int);h,w=map(int,shape)
 sy=(np.arange(h)+.5)*r['pitch']/r['source_um']-.5;sx=(np.arange(w)+.5)*r['pitch']/r['source_um']-.5
 yi=np.clip(np.rint(sy).astype(int),0,raw.shape[0]-1);xi=np.clip(np.rint(sx).astype(int),0,raw.shape[1]-1)
 label=raw[yi[:,None],xi[None,:]];label,stats=clean(label,r['pitch']);label=label>0
 mask=np.zeros((h,w),bool)
 for y in range(0,h,64):
  _,_,v=s.points(np.arange(y,min(h,y+64)),np.arange(w),r['pitch']);mask[y:y+len(v)]=v
 outside=int((label&~mask).sum());total=int(label.sum())
 if outside>max(32,total*.02):raise ValueError(('Ink outside physical mesh',ident,outside,total))
 label&=mask;Image.fromarray(label.astype(np.uint8)*255).save(out/'label.png');Image.fromarray(mask.astype(np.uint8)*255).save(out/'mask.png')
 coords=eligibility(label,mask);np.save(out/'coordinates.npy',coords)
 if not len(coords):raise ValueError('No eligible samples '+ident)
 tiles=context_tiles(coords,(h,w));np.save(out/'tiles.npy',np.array(tiles,np.int32))
 volume_row=catalog['samples'][r['scroll']]['volumes'][r['volume']];url=origin_url(volume_row)+'/'+str(r['level']);v=StagedVolume(url,ROOT/'downloads'/ident)
 offsets=np.arange(-8,8)*r['pitch'];kp=out/'chunk-keys.json'
 if kp.exists():keys=json.loads(kp.read_text())
 else:keys=planned_keys(s,tiles,r['pitch'],offsets,v);atomic(kp,keys)
 print('EXTRA_SOURCE',ident,len(coords),len(tiles),len(keys),stats,flush=True);v.stage(keys);td=out/'tiles';td.mkdir(exist_ok=True)
 def render(yx):
  y,x=yx;p=td/f'{y}_{x}.blosc'
  if p.exists():return
  blocks=[]
  for yy in range(y,y+128,16):
   a,valid=s.render(v,np.arange(yy,yy+16),np.arange(x,x+128),r['pitch'],offsets);a[:,~valid]=0;blocks.append(a)
  data=CODEC.encode(np.concatenate(blocks,axis=1).transpose(1,2,0).copy());budget(len(data));tmp=p.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(p)
 with cf.ThreadPoolExecutor(8) as ex:
  for i,_ in enumerate(ex.map(render,tiles),1):
   if i%256==0 or i==len(tiles):print('EXTRA_RENDER',ident,i,'/',len(tiles),flush=True)
 v.pool.shutdown();rec=dict(id=ident,scroll=r['scroll'],role='train',shape=[h,w],samples=len(coords),distinct_patches=len(np.unique(coords,axis=0)),pitch_um=r['pitch'],z_pitch_um=r['pitch'],source='official_ink_bucket',status='complete',source_recipe=r,cleanup=stats,tiles=len(tiles),all_ct_local=True,source_label=base+r['label'],native_volume=url,resolution_route=r['reason'],offsets_um=offsets.tolist(),normal_sign=1,label_outside_before_clip=outside)
 atomic(out/'ready.json',rec);shutil.rmtree(ROOT/'downloads'/ident);print('EXTRA_READY',ident,flush=True);return rec

def main():
 catalog=json.loads((ROOT/'volume-catalog.json').read_text());done=[];errors=[]
 for r in ROWS:
  try:done.append(run(r,catalog))
  except Exception as e:errors.append(dict(id=r['id'],error=repr(e)));print('EXTRA_FAILED',r['id'],repr(e),flush=True)
  atomic(ROOT/'extra-status.json',dict(status='preparing',ready=len(done),total=len(ROWS),failures=errors))
 atomic(ROOT/'extra-status.json',dict(status='failed' if errors else 'complete',ready=len(done),total=len(ROWS),failures=errors))
if __name__=='__main__':main()
