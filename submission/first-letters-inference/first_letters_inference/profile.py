"""Profile a real native stack using the packaged engine; no synthetic inputs."""
import argparse
import json
import os
import time
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--model",choices=["studio","expanded9","youssef"],required=True)
 p.add_argument("--input",type=Path,required=True)
 p.add_argument("--layout",choices=["model16","rendered17","native24","rendered32"],required=True)
 p.add_argument("--normal-sign",type=int,choices=[-1,1],required=True)
 p.add_argument("--mask",type=Path)
 p.add_argument("--checkpoint",type=Path)
 p.add_argument("--trace",type=Path,help="Optional explicitly requested Chrome trace output")
 args=p.parse_args()
 os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
 os.environ.setdefault("OMP_NUM_THREADS","32")
 os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS","8")
 from first_letters_inference.lease import acquire
 with acquire():
  import numpy as np
  import torch
  from PIL import Image
  from torch.profiler import profile,ProfilerActivity
  from first_letters_inference.engine import Engine
  from first_letters_inference.input import orient_stack
  from first_letters_inference.pipeline import coordinates
  from first_letters_inference.recipes import coverage_mask
  from first_letters_inference.kernels import pack
  t=time.perf_counter()
  raw=np.load(args.input,mmap_mode="r",allow_pickle=False)
  volume=orient_stack(raw,args.model,args.layout,args.normal_sign)
  is_y=args.model=="youssef"
  if is_y: support=coverage_mask(volume.transpose(1,2,0))>0
  else:
   if args.mask is None: p.error("Hann profiling requires --mask")
   support=np.load(args.mask,allow_pickle=False)>0 if args.mask.suffix==".npy" else np.asarray(Image.open(args.mask))>0
  open_mask_seconds=time.perf_counter()-t
  t=time.perf_counter()
  coords=coordinates(support,64 if is_y else 96,21 if is_y else 64,is_y)
  coordinate_seconds=time.perf_counter()-t
  if len(coords)==0: raise RuntimeError("No valid real tiles")
  engine=Engine(args.model,args.checkpoint)
  bs=engine.batch_size
  indices=np.linspace(0,len(coords)-1,min(bs,len(coords)),dtype=int)
  selected=coords[indices]
  t=time.perf_counter()
  contiguous=np.ascontiguousarray(volume)
  materialization_seconds=time.perf_counter()-t
  t=time.perf_counter()
  resident=torch.as_tensor(contiguous,device="cuda")
  cg=torch.as_tensor(selected,device="cuda")
  torch.cuda.synchronize()
  transfer_seconds=time.perf_counter()-t
  sample=pack(resident,cg,0,len(selected),bs,64 if is_y else 128,0 if is_y else 16,not is_y)
  if not is_y: sample=sample[:,None]
  amp=torch.float16 if is_y else torch.bfloat16
  with torch.inference_mode(),torch.autocast("cuda",dtype=amp):
   t=time.perf_counter()
   engine.runtime(sample)
   torch.cuda.synchronize()
   compile_warmup_seconds=time.perf_counter()-t
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
   a.record();value=engine.runtime(sample);b.record();b.synchronize()
   uninstrumented_ms=a.elapsed_time(b)
   torch.cuda.reset_peak_memory_stats()
   before=torch.cuda.memory_allocated()
   with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
    value=engine.runtime(sample)
   torch.cuda.synchronize()
  rows=prof.key_averages(group_by_input_shape=True)
  def row(e):
   return dict(operation=e.key,calls=e.count,input_shapes=e.input_shapes,self_gpu_ms=e.self_device_time_total/1000,
               total_gpu_ms=e.device_time_total/1000,cpu_ms=e.cpu_time_total/1000,
               allocated_bytes=e.self_device_memory_usage)
  kernels=sorted([e for e in rows if str(e.device_type).endswith("CUDA") and not e.key.startswith("##")],
                 key=lambda e:e.self_device_time_total,reverse=True)
  result=dict(model=args.model,runtime=engine.implementation,batch_size=bs,real_tiles=len(selected),total_surface_tiles=len(coords),
   input_bytes=contiguous.nbytes,file_open_and_mask_seconds=open_mask_seconds,coordinate_seconds=coordinate_seconds,
   host_contiguous_materialization_seconds=materialization_seconds,input_h2d_seconds=transfer_seconds,
   compile_and_first_forward_seconds=compile_warmup_seconds,uninstrumented_forward_ms=uninstrumented_ms,
   memory_allocated_before=before,peak_memory_allocated=torch.cuda.max_memory_allocated(),
   kernels=[row(e) for e in kernels[:25]],
   copy_sync_operations=[row(e) for e in rows if any(t in e.key.lower() for t in ["copy","clone","contiguous","memcpy","synchronize"])],
   allocations=[row(e) for e in sorted([e for e in rows if e.self_device_memory_usage>0],key=lambda e:e.self_device_memory_usage,reverse=True)[:15]],
   limitations="Warm/mixed OS cache. Profiler boundaries synchronize; those waits are not model CPU roundtrips. Allocation totals sum calls, not concurrent footprint. No L2/DRAM hardware counters are collected. Do not double-count CompiledFxGraph annotations.")
  print(json.dumps(result,indent=2))
  if args.trace is not None:
   if args.trace.exists(): raise FileExistsError(args.trace)
   prof.export_chrome_trace(str(args.trace))
if __name__=="__main__":main()
