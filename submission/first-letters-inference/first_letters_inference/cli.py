"""CLI intentionally exposes no legacy, stride, batch, resampling or precision switch."""
import argparse
import json
import os
from pathlib import Path
import sys

def main():
 p = argparse.ArgumentParser(description=__doc__)
 sub = p.add_subparsers(dest="command",required=True)
 get = sub.add_parser("prepare",help="Download and SHA256-check pinned checkpoints; no inference")
 get.add_argument("--model",choices=["studio","expanded9","youssef","all"],default="all")
 run = sub.add_parser("infer",help="Acquire the shared lease and run the accepted GH200 engine")
 run.add_argument("--model",choices=["studio","expanded9","youssef"],required=True)
 run.add_argument("--input",type=Path,required=True,help="Raw uint8 NPY [D,H,W]")
 run.add_argument("--layout",choices=["model16","rendered17","native24","rendered32"],required=True)
 run.add_argument("--normal-sign",type=int,choices=[-1,1],required=True)
 run.add_argument("--mask",type=Path,help="Explicit surface support PNG or NPY; required for Studio/Expanded9")
 run.add_argument("--checkpoint",type=Path,help="Existing checksum-matching safetensors; otherwise fetch the pinned HF revision")
 run.add_argument("--checkpoint-sha256",help="Explicit SHA256 of a local fine-tune; architecture and runtime checks remain mandatory")
 run.add_argument("--output",type=Path,required=True,help="New float32 probability NPY")
 run.add_argument("--coverage-output",type=Path,help="Optional new boolean coverage NPY")
 args = p.parse_args()
 if args.command == "prepare":
  from .weights import checkpoint,SPECS
  for kind in SPECS if args.model == "all" else [args.model]:
   print(kind,checkpoint(kind),flush=True)
  return
 if args.model != "youssef" and args.mask is None: p.error("--mask is required for Studio and Expanded9")
 if args.checkpoint_sha256 is not None and args.checkpoint is None: p.error("--checkpoint-sha256 requires --checkpoint")
 if args.model == "youssef" and args.mask is not None: p.error("Youssef derives its pinned coverage from the input; omit --mask")
 for dest in [args.output,args.coverage_output]:
  if dest is not None and (dest.suffix != ".npy" or dest.exists()):
   p.error(f"Output must be a new .npy path: {dest}")
 os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
 os.environ.setdefault("OMP_NUM_THREADS","32")
 os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS","8")
 from .lease import acquire
 with acquire():
  import numpy as np
  from .input import orient_stack
  from .engine import Engine
  raw = np.load(args.input,mmap_mode="r",allow_pickle=False)
  volume = orient_stack(raw,args.model,args.layout,args.normal_sign)
  support = None
  if args.mask:
   if args.mask.suffix == ".npy": support = np.load(args.mask,allow_pickle=False)>0
   else:
    from PIL import Image
    with Image.open(args.mask) as im: support = np.asarray(im)>0
   if support.ndim != 2: raise ValueError("Support mask must be a single 2D channel.")
  engine = Engine(args.model,args.checkpoint,checkpoint_sha256=args.checkpoint_sha256)
  def progress(done,total): print(f"{args.model}: {done}/{total} independent tiles",file=sys.stderr,flush=True)
  result,coverage,stats = engine.predict(volume,support,progress)
  for dest,array in [(args.output,result),(args.coverage_output,coverage)]:
   if dest is not None:
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("xb") as f: np.save(f,array,allow_pickle=False)
  print(json.dumps(dict(model=args.model,input=str(args.input),output=str(args.output),
                       layout=args.layout,normal_sign=args.normal_sign,**stats)),flush=True)
