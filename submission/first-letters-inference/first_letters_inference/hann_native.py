"""Measured GH200 FP8 convolution plans with fused BF16/FP8 residual epilogues."""
import torch,cudnn
from typing import Optional
CHOICES={(64, 64, (3, 3, 3), (1, 1, 1)): (4, 26), (64, 128, (3, 3, 3), (1, 2, 2)): (4, 22), (128, 128, (3, 3, 3), (1, 1, 1)): (4, 22), (96, 192, (3, 3, 3), (2, 2, 2)): (4, 40), (192, 192, (3, 3, 3), (1, 1, 1)): (4, 23), (192, 384, (3, 3, 3), (2, 2, 2)): (4, 22), (384, 384, (3, 3, 3), (1, 1, 1)): (4, 54), (384, 640, (3, 3, 3), (2, 2, 2)): (4, 40), (640, 640, (3, 3, 3), (1, 1, 1)): (4, 40), (768, 384, (1, 1, 1), (1, 1, 1)): (4, 43), (384, 192, (1, 1, 1), (1, 1, 1)): (2, 23), (192, 96, (1, 1, 1), (1, 1, 1)): (4, 25), (96, 48, (1, 1, 1), (1, 1, 1)): (4, 26)}
_plans={}
@torch.library.custom_op("first_letters_hann_fast::conv",mutates_args=())
def conv(x:torch.Tensor,w:torch.Tensor,scale:torch.Tensor,residual:Optional[torch.Tensor],stride:list[int],padding:list[int],fp8:bool)->torch.Tensor:
 shape=(x.shape[0],w.shape[0],*[(x.shape[i+2]+2*padding[i]-w.shape[i+2])//stride[i]+1 for i in range(3)])
 out=torch.empty(shape,device=x.device,dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,memory_format=torch.channels_last_3d)
 key=(tuple(x.shape),tuple(x.stride()),tuple(w.shape),tuple(w.stride()),tuple(stride),tuple(padding),None if residual is None else tuple(residual.stride()),fp8)
 if key not in _plans:
  handle=cudnn.create_handle()
  cudnn.set_stream(handle=handle,stream=torch.cuda.current_stream().cuda_stream)
  graph=cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16,intermediate_data_type=cudnn.data_type.FLOAT,compute_data_type=cudnn.data_type.FLOAT,handle=handle)
  X=graph.tensor_like(x);W=graph.tensor_like(w);S=graph.tensor_like(scale);R=None if residual is None else graph.tensor_like(residual)
  Y=graph.conv_fprop(image=X,weight=W,padding=padding,stride=stride,dilation=[1,1,1],compute_data_type=cudnn.data_type.FAST_FLOAT_FOR_FP8)
  Z=graph.scale(input=Y,scale=S)
  if R is not None:Z=graph.add(a=Z,b=R)
  Z.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3 if fp8 else cudnn.data_type.BFLOAT16).set_dim(shape).set_stride(out.stride())
  # A missing measured shape is an error, never a heuristic or eager fallback.
  eid,cfg=CHOICES[(x.shape[1],w.shape[0],tuple(w.shape[-3:]),tuple(stride))]
  graph.create_execution_plan(eid,{cudnn.knob_type.KERNEL_CFG:cfg})
  graph.build_plan_at_index(0)
  workspace=torch.empty(graph.get_workspace_size(),device=x.device,dtype=torch.uint8)
  _plans[key]=(graph,handle,X,W,S,R,Z,workspace)
 graph,handle,X,W,S,R,Z,workspace=_plans[key]
 cudnn.set_stream(handle=handle,stream=torch.cuda.current_stream().cuda_stream)
 pack={X:x,W:w,S:scale,Z:out}
 if R is not None:pack[R]=residual
 graph.execute(pack,workspace,handle=handle)
 return out
@conv.register_fake
def _(x,w,scale,residual,stride,padding,fp8):
 shape=(x.shape[0],w.shape[0],*[(x.shape[i+2]+2*padding[i]-w.shape[i+2])//stride[i]+1 for i in range(3)])
 return torch.empty(shape,device=x.device,dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,memory_format=torch.channels_last_3d)



CHOICES[(96,64,(1,1,1),(1,1,1))]=(4,26)
CHOICES[(192,128,(1,1,1),(1,1,1))]=(4,25)
