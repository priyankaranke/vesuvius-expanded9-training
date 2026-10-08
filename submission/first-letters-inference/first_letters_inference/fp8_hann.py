"""Native cuDNN FP8 convolution with fused normalization-to-quantized input."""
import torch
from torch import nn
import triton
import triton.language as tl
import cudnn
from first_letters_inference import layout,memory

@triton.jit
def _apply(X,T,A,Bias,Y,C:tl.constexpr,CP:tl.constexpr,G:tl.constexpr,S:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 SB:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,BS:tl.constexpr,BC:tl.constexpr):
 n=tl.program_id(1);sp=tl.program_id(0)*BS+tl.arange(0,BS);ch=tl.arange(0,BC)
 g=tl.minimum(ch//(C//G),G-1)
 mean=tl.load(T+(n*G+g)*2);inv=tl.load(T+(n*G+g)*2+1)
 a=tl.load(A+ch,mask=ch<C,other=0);b=tl.load(Bias+ch,mask=ch<C,other=0)
 off=n*SB+ch[None,:]*SC+(sp[:,None]//(H*W))*SD+((sp[:,None]//W)%H)*SH+(sp[:,None]%W)*SW
 v=tl.load(X+off,mask=(sp[:,None]<S)&(ch[None,:]<C),other=0).to(tl.float32)
 z=((v-mean[None,:])*inv[None,:]*a[None,:]+b[None,:]).to(tl.bfloat16).to(tl.float32)
 z=(z/(1.+tl.exp(-z))).to(tl.bfloat16).to(tl.float32)
 z=tl.minimum(tl.maximum(z*8.,-448.),448.)
 tl.store(Y+n*S*CP+sp[:,None]*CP+ch[None,:],tl.where(ch[None,:]<C,z,0.),mask=(sp[:,None]<S)&(ch[None,:]<CP))

# Keep this opaque to Inductor: exposing an FP8 allocation inside the captured
# normalization previously generated an unsupported FP8 NaN-prefill kernel.
# FP32 global statistics and both BF16 rounding points are deliberate.
@torch.library.custom_op("first_letters_fp8::norm",mutates_args=())
def norm_fp8(x:torch.Tensor,weight:torch.Tensor,bias:torch.Tensor,groups:int,eps:float,cp:int)->torch.Tensor:
 n,c,d,h,w=x.shape;s=d*h*w;pc=triton.next_power_of_2(c//groups)
 bs=min(256,16384//(groups*pc));parts=triton.cdiv(s,bs)
 partial=torch.empty((n*groups,parts,2),device=x.device,dtype=torch.float32)
 stats=torch.empty((n*groups,2),device=x.device,dtype=torch.float32)
 out=torch.empty((n,cp,d,h,w),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
 layout._gn_partial_coalesced[(parts,n)](x,partial,c,groups,s,h,w,*x.stride(),parts,bs,pc,num_warps=8)
 layout._gn_final[(n*groups,)](partial,stats,parts,s*(c//groups),eps,triton.next_power_of_2(parts))
 bc=triton.next_power_of_2(cp);bs2=min(128,8192//bc)
 _apply[(triton.cdiv(s,bs2),n)](x,stats,weight,bias,out,c,cp,groups,s,h,w,*x.stride(),bs2,bc,num_warps=8)
 return out

@norm_fp8.register_fake
def _(x,weight,bias,groups,eps,cp):
 return torch.empty((x.shape[0],cp,*x.shape[-3:]),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)

_plans={}
@torch.library.custom_op("first_letters_fp8::conv",mutates_args=())
def conv(x:torch.Tensor,w:torch.Tensor,scale:torch.Tensor,stride:list[int],padding:list[int])->torch.Tensor:
 shape=(x.shape[0],w.shape[0],*[(x.shape[i+2]+2*padding[i]-w.shape[i+2])//stride[i]+1 for i in range(3)])
 out=torch.empty(shape,device=x.device,dtype=torch.bfloat16,memory_format=torch.channels_last_3d)
 key=(tuple(x.shape),tuple(x.stride()),tuple(w.shape),tuple(w.stride()),tuple(stride),tuple(padding))
 if key not in _plans:
  handle=cudnn.create_handle()
  cudnn.set_stream(handle=handle,stream=torch.cuda.current_stream().cuda_stream)
  graph=cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16,intermediate_data_type=cudnn.data_type.FLOAT,compute_data_type=cudnn.data_type.FLOAT,handle=handle)
  X=graph.tensor_like(x);W=graph.tensor_like(w);S=graph.tensor_like(scale)
  Y=graph.conv_fprop(image=X,weight=W,padding=padding,stride=stride,dilation=[1,1,1],compute_data_type=cudnn.data_type.FAST_FLOAT_FOR_FP8)
  Z=graph.scale(input=Y,scale=S)
  Z.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(shape).set_stride(out.stride())
  graph.build([cudnn.heur_mode.A])
  workspace=torch.empty(graph.get_workspace_size(),device=x.device,dtype=torch.uint8)
  _plans[key]=(graph,handle,X,W,S,Z,workspace)
 graph,handle,X,W,S,Z,workspace=_plans[key]
 cudnn.set_stream(handle=handle,stream=torch.cuda.current_stream().cuda_stream)
 graph.execute({X:x,W:w,S:scale,Z:out},workspace,handle=handle)
 return out
@conv.register_fake
def _(x,w,scale,stride,padding):
 shape=(x.shape[0],w.shape[0],*[(x.shape[i+2]+2*padding[i]-w.shape[i+2])//stride[i]+1 for i in range(3)])
 return torch.empty(shape,device=x.device,dtype=torch.bfloat16,memory_format=torch.channels_last_3d)

class NormFp8Conv(nn.Module):
 def __init__(self,mod):
  super().__init__();self.norm=mod.norm
  c=mod.conv;c_in=c.in_channels;c_out=c.out_channels
  w=c.weight.float().contiguous(memory_format=torch.channels_last_3d)
  self.padded_in=w.shape[1];self.actual_out=c_out
  scale=448./w.abs().amax().clamp_min(1e-12)
  self.register_buffer("weight",(w*scale).to(torch.float8_e4m3fn).contiguous(memory_format=torch.channels_last_3d))
  self.register_buffer("descale",(1./(scale*8)).reshape(1,1,1,1,1))
  self.stride=c.stride;self.padding=c.padding
 def forward(self,x):
  return conv(norm_fp8(x,self.norm.weight,self.norm.bias,self.norm.num_groups,self.norm.eps,self.padded_in),self.weight,self.descale,self.stride,self.padding)[:,:self.actual_out]

def replace(model,scope="all"):
 count=0
 for name,child in list(model.named_children()):
  if isinstance(child,memory.MatrixNormConv) and child.conv.in_channels%16==0 and child.conv.out_channels%16==0 and (scope=="all" or child.conv.in_channels in (48,96)):
   assert child.conv.bias is None
   setattr(model,name,NormFp8Conv(child));count+=1
  else:count+=replace(child,scope)
 return count
