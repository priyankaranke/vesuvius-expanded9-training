"""Exact independent-tile inference: vectorized selection and GPU-resident fused execution."""
import time,gc
import numpy as np
import cv2
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from . import kernels

def coordinates(support,side,stride,full_only=False):
 h,w=support.shape
 ys=np.arange(0,h-side+1 if full_only else h,stride,dtype=np.int32)
 xs=np.arange(0,w-side+1 if full_only else w,stride,dtype=np.int32)
 integral=cv2.integral(np.asarray(support,dtype=np.uint8),sdepth=cv2.CV_32S)
 yy=np.minimum(ys+side,h);xx=np.minimum(xs+side,w)
 totals=integral[yy[:,None],xx]-integral[ys[:,None],xx]-integral[yy[:,None],xs]+integral[ys[:,None],xs]
 iy,ix=np.where(totals==side*side if full_only else totals>0)
 return np.column_stack((ys[iy],xs[ix])).astype(np.int32)

@triton.jit
def _independent_blend(logits,tiles,window,num,den,START,
 WIDTH:tl.constexpr,TILE:tl.constexpr,HALO:tl.constexpr,
 SB:tl.constexpr,SY:tl.constexpr,SX:tl.constexpr,HALF:tl.constexpr,COUNT:tl.constexpr,
 IS_PROB:tl.constexpr,B:tl.constexpr):
 batch=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B)
 y=tl.load(tiles+(START+batch)*2);x=tl.load(tiles+(START+batch)*2+1)
 mask=i<TILE*TILE;iy=i//TILE;ix=i%TILE
 value=tl.load(logits+batch*SB+(HALO+iy)*SY+(HALO+ix)*SX,mask=mask,other=0).to(tl.float32)
 if not IS_PROB:value=1./(1.+tl.exp(-value))
 if HALF:value=value.to(tl.float16).to(tl.float32)
 weight=tl.load(window+i,mask=mask,other=0)
 target=(y+iy).to(tl.int64)*WIDTH+x+ix
 tl.atomic_add(num+target,value*weight,mask=mask,sem='relaxed')
 tl.atomic_add(den+target,1. if COUNT else weight,mask=mask,sem='relaxed')

@torch.inference_mode()
def predict(runtime,volume,support,kind,group=1,batch_size=None,progress=None,is_probability=False):
 # Never reuse a prediction or feature field for a different overlapping crop.
 if group!=1:raise ValueError('Shared-context tiles are not permitted; every tile must be evaluated independently.')
 started=time.perf_counter();is_y=kind=='v8in'
 depth,h,w=volume.shape;stride=21 if is_y else 64;tile=64 if is_y else 96;halo=0 if is_y else 16
 side=64 if is_y else 128
 if is_y:
  from .recipes import coverage_mask,gkern
  support=coverage_mask(volume.transpose(1,2,0))>0
 coords=coordinates(support,tile,stride,full_only=is_y)
 coordinate_seconds=time.perf_counter()-started
 if len(coords)==0:return np.zeros((h,w),np.float32),np.zeros((h,w),bool),{'tiles':0,'wall_seconds':time.perf_counter()-started}
 transfer_start=time.perf_counter()
 contiguous=np.ascontiguousarray(volume)
 resident=torch.as_tensor(contiguous,device='cuda')
 coords_gpu=torch.as_tensor(coords,device='cuda')
 torch.cuda.synchronize();h2d_seconds=time.perf_counter()-transfer_start
 if is_y:
  window=gkern(64,1);window=window/window.max()
 else:
  window=.5-.5*np.cos(2*np.pi*(np.arange(96)+.5)/96);window=np.outer(window,window)
 window=torch.as_tensor(window,device='cuda',dtype=torch.float32)
 num=torch.zeros((h+tile,w+tile),device='cuda',dtype=torch.float32);den=torch.zeros_like(num)
 batch_size=batch_size or (16 if is_y else 32)
 done=0;times=[];gpu_start=time.perf_counter();first_batch_seconds=None;oom_retries=0
 while done<len(coords):
  valid=min(batch_size,len(coords)-done)
  # Exclude the first real batch from CUDA-stage samples; it can compile kernels.
  sample=done>=batch_size*2 and done%(batch_size*16)==0
  events=[torch.cuda.Event(enable_timing=True) for _ in range(4)] if sample else None
  if events:events[0].record()
  first_start=time.perf_counter() if done==0 else None
  try:
   x=kernels.pack(resident,coords_gpu,done,valid,batch_size,side,halo,not is_y)
   if not is_y:x=x[:,None]
   if events:events[1].record()
   with torch.autocast('cuda',dtype=torch.float16 if is_y else torch.bfloat16):logits=runtime(x)
   probability_input=is_probability
   if is_y and logits.shape[-2:]!=(tile,tile):
    p=logits if probability_input else logits.sigmoid().float()
    logits=F.interpolate(p,size=(tile,tile),mode='bilinear',align_corners=False)
    probability_input=True
   if events:events[2].record()
   _independent_blend[(triton.cdiv(tile*tile,256),valid)](logits,coords_gpu,window,num,den,done,
    num.shape[1],tile,halo,logits.stride(0),logits.stride(-2),logits.stride(-1),is_y and not probability_input,is_y,probability_input,256)
  except torch.cuda.OutOfMemoryError as error:
   raise RuntimeError('The validated batch does not fit available GPU memory. Resolve memory ownership; no smaller-batch or legacy fallback is allowed.') from error
  if events:events[3].record();times.append(events)
  if done==0:
   torch.cuda.synchronize();first_batch_seconds=time.perf_counter()-first_start
  done+=valid
  if progress and (done==len(coords) or done%(batch_size*64)==0):progress(done,len(coords))
  del x,logits
 mask=(den[:h,:w]>0) if is_y else torch.as_tensor(support,device='cuda')
 if not is_y and bool(mask.any()) and float(den[:h,:w][mask].min())<=0:raise RuntimeError('Supported pixels missed by Hann tiling')
 out=torch.where(mask,num[:h,:w]/den[:h,:w].clamp_min(1e-20),0).clamp_(0,1)
 torch.cuda.synchronize();gpu_seconds=time.perf_counter()-gpu_start
 a=time.perf_counter();result=out.cpu().numpy();coverage=mask.cpu().numpy();d2h_seconds=time.perf_counter()-a
 finite=bool(np.isfinite(result).all())
 if not finite:raise RuntimeError('Nonfinite probability output')
 stages={name:float(np.mean([e[i].elapsed_time(e[i+1]) for e in times])) for i,name in enumerate(['resident_tile_pack','model_forward','fused_probability_blend'])} if times else {}
 return result,coverage,dict(tiles=len(coords),group=1,stride=stride,input_side=side,batch_size=batch_size,
  wall_seconds=time.perf_counter()-started,coordinate_seconds=coordinate_seconds,host_contiguity_and_h2d_seconds=h2d_seconds,
  gpu_execution_and_finalize_seconds=gpu_seconds,first_real_batch_seconds=first_batch_seconds,first_batch_note='Included in wall time; excluded from steady CUDA stage samples; may include compilation',
  final_d2h_seconds=d2h_seconds,sampled_batches=len(times),sampled_batch_cuda_ms=stages,input_bytes=contiguous.nbytes,
  output_bytes=result.nbytes,finite=finite,oom_retries=oom_retries,blending='gaussian_probability_sum_divided_by_count' if is_y else 'normalized_pixel_centered_hann96',
  numerical_mode='independent_original_tile_context',
  pipeline='Vectorized exact tile selection; GPU-resident CT and coordinates; independent tile evaluations; fused extraction and probability blend; one final transfer')
