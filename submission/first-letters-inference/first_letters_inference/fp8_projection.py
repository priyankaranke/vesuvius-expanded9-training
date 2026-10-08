"""FP8-resident pointwise projection with bias/residual/ReLU in one Tensor Core kernel."""
import torch
import triton
import triton.language as tl
# Fixed channels-last FP8 input/output. Masked FP8 loads require a floating
# zero; an integer other=0 triggers an unsupported int-to-FP8 conversion.
@triton.jit
def _gemm(X,W,S,B,R,Y,N:tl.constexpr,C:tl.constexpr,O:tl.constexpr,D:tl.constexpr,H:tl.constexpr,WI:tl.constexpr,
 OD:tl.constexpr,OH:tl.constexpr,OW:tl.constexpr,ST:tl.constexpr,RES:tl.constexpr,RELU:tl.constexpr,
 BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 m=tl.program_id(0)*BM+tl.arange(0,BM);j=tl.program_id(1)*BN+tl.arange(0,BN);k=tl.arange(0,BK)
 batch=m//(OD*OH*OW);sp=m%(OD*OH*OW)
 iz=sp//(OH*OW)*ST;iy=(sp//OW)%OH*ST;ix=sp%OW*ST
 base=((batch*D+iz)*H+iy)*WI+ix
 acc=tl.full((BM,BN),0.,tl.float32)
 for block in range(triton.cdiv(C,BK)):
  q=block*BK+k
  a=tl.load(X+base[:,None]*C+q[None,:],(batch[:,None]<N)&(q[None,:]<C),other=0.)
  w=tl.load(W+j[None,:]*C+q[:,None],(q[:,None]<C)&(j[None,:]<O),other=0.)
  acc=tl.dot(a,w,acc)
 scale=tl.load(S);bias=tl.load(B+j,mask=j<O,other=0.)
 value=acc*scale+bias[None,:]
 if RES:
  residual=tl.load(R+m[:,None]*O+j[None,:],(batch[:,None]<N)&(j[None,:]<O),other=0.).to(tl.float32)
  value+=residual
 if RELU:value=tl.maximum(value,0.)
 tl.store(Y+m[:,None]*O+j[None,:],value,(batch[:,None]<N)&(j[None,:]<O))

@torch.library.custom_op("first_letters_projection::projection",mutates_args=())
def project(x:torch.Tensor,w:torch.Tensor,scale:torch.Tensor,bias:torch.Tensor,residual:torch.Tensor,stride:int,has_residual:bool,relu:bool,bm:int,bn:int,warps:int)->torch.Tensor:
 n,c,d,h,wi=x.shape;o=w.shape[0];od=(d+stride-1)//stride;oh=(h+stride-1)//stride;ow=(wi+stride-1)//stride
 out=torch.empty((n,o,od,oh,ow),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
 _gemm[(triton.cdiv(n*od*oh*ow,bm),triton.cdiv(o,bn))](x,w,scale,bias,residual,out,n,c,o,d,h,wi,od,oh,ow,stride,has_residual,relu,bm,bn,64,num_warps=warps,num_stages=3)
 return out
@project.register_fake
def _(x,w,scale,bias,residual,stride,has_residual,relu,bm,bn,warps):
 return torch.empty((x.shape[0],w.shape[0],*[(q+stride-1)//stride for q in x.shape[-3:]]),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
class Pointwise(torch.nn.Module):
 def __init__(self,old,config):
  super().__init__()
  self.register_buffer("weight",old.weight)
  self.register_buffer("descale",old.descale)
  self.register_buffer("bias",old.bias)
  self.stride=old.stride[0];assert old.stride==[self.stride]*3
  self.activation=old.activation;self.config=config
 def forward(self,x):return project(x,self.weight,self.descale,self.bias,x,self.stride,False,self.activation,*self.config)
 def add(self,x,residual):return project(x,self.weight,self.descale,self.bias,residual,self.stride,True,True,*self.config)
def replace(model,config=(128,128,4)):
 from .fp8_youssef import Fp8Conv
 for name,child in list(model.named_children()):
  if isinstance(child,Fp8Conv) and child.weight.shape[-3:]==(1,1,1):
   setattr(model,name,Pointwise(child,config))
  else:replace(child,config)
 return model
