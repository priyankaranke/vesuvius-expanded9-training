"""Keep Youssef residual activations FP8 between native cuDNN fused graphs."""
import torch,types,cudnn
from torch import nn
from typing import Optional
from first_letters_inference.cudnn import Residual
from .megastem import replace as stem_replace
_plans={}
@torch.library.custom_op("first_letters_yfp8::conv",mutates_args=())
def conv(x:torch.Tensor,w:torch.Tensor,scale:torch.Tensor,bias:torch.Tensor,residual:Optional[torch.Tensor],stride:list[int],padding:list[int],relu:bool)->torch.Tensor:
 shape=(x.shape[0],w.shape[0],*[(x.shape[i+2]+2*padding[i]-w.shape[i+2])//stride[i]+1 for i in range(3)])
 out=torch.empty(shape,device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
 key=(tuple(x.shape),tuple(x.stride()),tuple(w.shape),tuple(w.stride()),tuple(stride),tuple(padding),relu,residual is not None)
 if key not in _plans:
  handle=cudnn.create_handle();cudnn.set_stream(handle=handle,stream=torch.cuda.current_stream().cuda_stream)
  graph=cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3,intermediate_data_type=cudnn.data_type.FLOAT,compute_data_type=cudnn.data_type.FLOAT,handle=handle)
  X=graph.tensor_like(x);W=graph.tensor_like(w);S=graph.tensor_like(scale);B=graph.tensor_like(bias)
  Y=graph.conv_fprop(image=X,weight=W,padding=padding,stride=stride,dilation=[1,1,1],compute_data_type=cudnn.data_type.FAST_FLOAT_FOR_FP8)
  Y=graph.scale(input=Y,scale=S)
  Y=graph.bias(input=Y,bias=B)
  R=graph.tensor_like(residual) if residual is not None else None
  if R is not None:Y=graph.add(a=Y,b=R)
  if relu:Y=graph.relu(input=Y)
  Y.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3).set_dim(shape).set_stride(out.stride())
  graph.build([cudnn.heur_mode.A])
  workspace=torch.empty(graph.get_workspace_size(),device=x.device,dtype=torch.uint8)
  _plans[key]=(graph,handle,X,W,S,B,R,Y,workspace)
 graph,handle,X,W,S,B,R,Y,workspace=_plans[key]
 cudnn.set_stream(handle=handle,stream=torch.cuda.current_stream().cuda_stream)
 pack={X:x,W:w,S:scale,B:bias,Y:out}
 if R is not None:pack[R]=residual
 graph.execute(pack,workspace,handle=handle)
 return out
@conv.register_fake
def _(x,w,scale,bias,residual,stride,padding,relu):
 shape=(x.shape[0],w.shape[0],*[(x.shape[i+2]+2*padding[i]-w.shape[i+2])//stride[i]+1 for i in range(3)])
 return torch.empty(shape,device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
# All encoder tensors store 8*x. With weights sw*w, accumulation is
# 8*sw*conv(x,w); descale by sw, then add 8*bias and the already-scaled residual.
# Dequantization happens only at the four depth reductions feeding the decoder.
class Fp8Conv(nn.Module):
 def __init__(self,c,activation=True):
  super().__init__();w=c.weight.detach().float().contiguous(memory_format=torch.channels_last_3d)
  sw=448./w.abs().amax().clamp_min(1e-12)
  self.register_buffer("weight",(w*sw).to(torch.float8_e4m3fn).contiguous(memory_format=torch.channels_last_3d))
  self.register_buffer("descale",(1./sw).reshape(1,1,1,1,1))
  self.register_buffer("bias",(c.bias.detach().float()*8).reshape(1,-1,1,1,1))
  self.stride=list(c.stride);self.padding=list(c.padding);self.activation=activation
 def forward(self,x):return conv(x,self.weight,self.descale,self.bias,None,self.stride,self.padding,self.activation)
 def add(self,x,residual):return conv(x,self.weight,self.descale,self.bias,residual,self.stride,self.padding,True)
class Block(nn.Module):
 def __init__(self,b):
  super().__init__();self.c1=Fp8Conv(b.c1);self.c2=Fp8Conv(b.c2);self.c3=Fp8Conv(b.c3)
  self.down=Fp8Conv(b.downsample[0],False) if b.downsample is not None else None
 def forward(self,x):
  y=self.c2(self.c1(x));res=x if self.down is None else self.down(x)
  return self.c3.add(y,res)
def forward(self,x):
 if x.ndim==4:x=x[:,None]
 x=(self.native_mega_stem(self.normalization(x))*8).to(torch.float8_e4m3fn)
 features=[]
 for stage in [self.backbone.layer1,self.backbone.layer2,self.backbone.layer3,self.backbone.layer4]:
  x=stage(x);features.append(torch.max(x.to(torch.float16)*.125,dim=2)[0])
 return self.decoder(features)
def replace(model):
 model=stem_replace(model,(64,32,4))
 for name in ["layer1","layer2","layer3","layer4"]:
  stage=getattr(model.backbone,name)
  for i,b in enumerate(stage):stage[i]=Block(b)
 model.forward=types.MethodType(forward,model)
 return model
