"""One accepted execution path. Unsupported runtimes fail; no eager/CPU fallback."""
import copy
import importlib.metadata
import os
import torch
from . import kernels, layout, hardware, memory, cudnn
from .lease import assert_owned
from .weights import checkpoint

def check_runtime():
 assert_owned()
 actual = (torch.__version__, torch.version.cuda, torch.backends.cudnn.version(),
           importlib.metadata.version("triton"))
 expected = ("2.11.0+cu128", "12.8", 91900, "3.6.0")
 if actual != expected:
  raise RuntimeError(f"Unvalidated runtime {actual}; install the pinned runtime {expected}. No fallback is allowed.")
 if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9,0) or "GH200" not in torch.cuda.get_device_name():
  raise RuntimeError("This measured profile requires NVIDIA GH200 (SM90). No unvalidated GPU or CPU fallback.")
 try:
  frontend_version = importlib.metadata.version("nvidia-cudnn-frontend")
 except importlib.metadata.PackageNotFoundError:
  frontend_version = None
 if frontend_version != "1.30.0":
  raise RuntimeError("Install the pinned nvidia-cudnn-frontend==1.30.0 with --no-deps. No slower fallback.")
 torch.set_num_threads(min(32, len(os.sched_getaffinity(0))))
 torch.backends.cudnn.benchmark = False
 torch._dynamo.config.suppress_errors = False
 torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)

def fold_batchnorm(model):
 from torch.nn.utils import fuse_conv_bn_eval
 result = copy.deepcopy(model)
 for module in result.modules():
  for i in range(1,4):
   conv,bn = "conv"+str(i), "bn"+str(i)
   if isinstance(getattr(module,conv,None),(torch.nn.Conv2d,torch.nn.Conv3d)) and isinstance(getattr(module,bn,None),(torch.nn.BatchNorm2d,torch.nn.BatchNorm3d)):
    setattr(module,conv,fuse_conv_bn_eval(getattr(module,conv),getattr(module,bn)))
    setattr(module,bn,torch.nn.Identity())
  if isinstance(module,torch.nn.Sequential):
   for i in range(len(module)-1):
    if isinstance(module[i],(torch.nn.Conv2d,torch.nn.Conv3d)) and isinstance(module[i+1],(torch.nn.BatchNorm2d,torch.nn.BatchNorm3d)):
     module[i] = fuse_conv_bn_eval(module[i],module[i+1])
     module[i+1] = torch.nn.Identity()
 torch.nn.utils.convert_conv3d_weight_memory_format(result,torch.channels_last_3d)
 return result

def build_runtime(model, kind):
 assert_owned()
 check_runtime()
 torch.nn.utils.convert_conv3d_weight_memory_format(model,torch.channels_last_3d)
 if kind == "youssef":
  model = cudnn.fuse_epilogues(hardware.fused_stem_pool(fold_batchnorm(model)),all_layers=True)
  from . import fp8_youssef, fp8_projection
  model = fp8_projection.replace(fp8_youssef.replace(model),(128,128,4))
  batch_size = 16
  implementation = "gh200_native_stem_megakernel_fp8_encoder_fused_projection_gaussian"
  options = {"layout_optimization":False}
 else:
  model = kernels.pad_tensorcore_channels(kernels.force_channels_last_activations(model))
  model = layout.coalesced_normalization(layout.fuse_norm_convolutions(layout.native_convolutions(model),True))
  model = hardware.fused_decoder(memory.matrix_normalization(model))
  from . import fp8_hann, hann_mega
  model = hann_mega.replace(model)
  if fp8_hann.replace(model) != 68:
   raise RuntimeError("Unexpected Hann architecture; refusing a partial FP8 conversion.")
  from . import hann_schedule
  model = hann_schedule.replace(model)
  batch_size = 32
  implementation = "gh200_hybrid_fp8_bf16_fused_residual_affine_lut_matrix_hann"
  options = {}
 runtime = torch.compile(model,dynamic=False,fullgraph=True,options=options)
 return runtime, batch_size, implementation

class Engine:
 def __init__(self, kind, checkpoint_path=None, *, checkpoint_sha256=None):
  check_runtime()
  from safetensors.torch import load_file
  self.kind = kind
  path = checkpoint(kind, checkpoint_path, expected_sha256=checkpoint_sha256)
  if kind == "youssef":
   from .models.youssef import InkDetector
   model = InkDetector(in_depth=24,tile_size=64,input_upsample_hw=256,input_upsample_depth=96,
                       encoder_depth=50,stride=21,clip_max=200,reverse_layers=False)
  else:
   from .models.hann import DeepResidualUNet
   model = DeepResidualUNet(deeper=False)
  model.load_state_dict(load_file(str(path),device="cpu"),strict=True)
  model = model.eval().cuda()
  self.runtime, self.batch_size, self.implementation = build_runtime(model,kind)

 @torch.inference_mode()
 def predict(self, volume, support=None, progress=None):
  assert_owned()
  import numpy as np
  if volume.ndim != 3 or volume.dtype != np.uint8 or volume.shape[0] != (24 if self.kind=="youssef" else 16):
   raise ValueError("Engine input must be uint8 [24,H,W] for Youssef or [16,H,W] for Hann, already in verified physical depth order.")
  if self.kind != "youssef":
   if support is None or support.shape != volume.shape[1:]:
    raise ValueError("Studio/Expanded9 require a matching explicit surface support mask.")
   support = np.asarray(support,dtype=bool)
  if min(volume.shape[1:]) < (64 if self.kind=="youssef" else 128):
   raise ValueError("Surface canvas is smaller than a model window. Preserve the full native canvas and support mask.")
  from .pipeline import predict
  result,coverage,stats = predict(self.runtime,volume,support,"v8in" if self.kind=="youssef" else self.kind,
                                batch_size=self.batch_size,progress=progress)
  if not np.isfinite(result).all():
   raise RuntimeError("Non-finite inference probabilities; refusing to save or fall back.")
  stats["runtime_implementation"] = self.implementation
  return result,coverage,stats
