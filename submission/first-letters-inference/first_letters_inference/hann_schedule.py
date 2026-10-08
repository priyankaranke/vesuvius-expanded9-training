"""Accepted GH200 Hann schedule: FP8 at widths 48/96, BF16 at 192/384/640.
Independent tiles and complete GroupNorm reductions are preserved throughout.
"""
import types,torch,triton
from torch import nn
import triton.language as tl
from . import fp8_hann,hann_native as native,hann_normalization as norm
from .fp8_projection import project
from .models.hann import ResidualBlock
@triton.jit
def _cat(X,S,Y,N:tl.constexpr,C:tl.constexpr,D:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 OD:tl.constexpr,OH:tl.constexpr,OW:tl.constexpr,
 XN:tl.constexpr,XC:tl.constexpr,XD:tl.constexpr,XH:tl.constexpr,XW:tl.constexpr,
 SN:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,
 BM:tl.constexpr,BC:tl.constexpr,SCALE:tl.constexpr):
 n=tl.program_id(1);sp=tl.program_id(0)*BM+tl.arange(0,BM);ch=tl.arange(0,BC)
 oz=sp//(OH*OW);oy=(sp//OW)%OH;ox=sp%OW
 y=tl.maximum((oy+.5)*(H/OH)-.5,0.);x=tl.maximum((ox+.5)*(W/OW)-.5,0.)
 iy=y.to(tl.int32);ix=x.to(tl.int32);fy=y-iy;fx=x-ix
 iy1=tl.minimum(iy+1,H-1);ix1=tl.minimum(ix+1,W-1)
 valid=(sp[:,None]<OD*OH*OW)&(ch[None,:]<C)
 if D==OD:
  iz=oz
 else:
  z=tl.maximum((oz+.5)*(D/OD)-.5,0.);iz=z.to(tl.int32);fz=z-iz
 base=n*XN+ch[None,:]*XC+iz[:,None]*XD
 a00=tl.load(X+base+iy[:,None]*XH+ix[:,None]*XW,valid,other=0.).to(tl.float32)
 a01=tl.load(X+base+iy[:,None]*XH+ix1[:,None]*XW,valid,other=0.).to(tl.float32)
 a10=tl.load(X+base+iy1[:,None]*XH+ix[:,None]*XW,valid,other=0.).to(tl.float32)
 a11=tl.load(X+base+iy1[:,None]*XH+ix1[:,None]*XW,valid,other=0.).to(tl.float32)
 r0=a00+(a01-a00)*fx[:,None];r1=a10+(a11-a10)*fx[:,None]
 value=r0+(r1-r0)*fy[:,None]
 if D!=OD:
  iz1=tl.minimum(iz+1,D-1);base=n*XN+ch[None,:]*XC+iz1[:,None]*XD
  a00=tl.load(X+base+iy[:,None]*XH+ix[:,None]*XW,valid,other=0.).to(tl.float32)
  a01=tl.load(X+base+iy[:,None]*XH+ix1[:,None]*XW,valid,other=0.).to(tl.float32)
  a10=tl.load(X+base+iy1[:,None]*XH+ix[:,None]*XW,valid,other=0.).to(tl.float32)
  a11=tl.load(X+base+iy1[:,None]*XH+ix1[:,None]*XW,valid,other=0.).to(tl.float32)
  r0=a00+(a01-a00)*fx[:,None];r1=a10+(a11-a10)*fx[:,None]
  upper=r0+(r1-r0)*fy[:,None];value=value+(upper-value)*fz[:,None]
 skip=tl.load(S+n*SN+ch[None,:]*SC+oz[:,None]*SD+oy[:,None]*SH+ox[:,None]*SW,valid,other=0.)
 offset=(n*OD*OH*OW+sp[:,None])*2*C+ch[None,:]
 tl.store(Y+offset,value*SCALE,valid);tl.store(Y+offset+C,skip,valid)

@torch.library.custom_op("first_letters_hann_fast::interpolate",mutates_args=())
def cat(x:torch.Tensor,skip:torch.Tensor)->torch.Tensor:
 n,c,d,h,w=x.shape;od,oh,ow=skip.shape[-3:]
 out=torch.empty((n,2*c,od,oh,ow),device=x.device,dtype=skip.dtype,memory_format=torch.channels_last_3d)
 bc=triton.next_power_of_2(c);bm=min(32,8192//bc)
 scale=(8. if skip.dtype==torch.float8_e4m3fn else 1.)/(8. if x.dtype==torch.float8_e4m3fn else 1.)
 _cat[(triton.cdiv(od*oh*ow,bm),n)](x,skip,out,n,c,d,h,w,od,oh,ow,*x.stride(),*skip.stride(),bm,bc,scale,num_warps=4)
 return out
@cat.register_fake
def _(x,skip):return torch.empty((x.shape[0],x.shape[1]+skip.shape[1],*skip.shape[-3:]),device=x.device,dtype=skip.dtype,memory_format=torch.channels_last_3d)

@triton.jit
def _stem8(X,W,Y,N:tl.constexpr,D:tl.constexpr,H:tl.constexpr,WI:tl.constexpr,SCALE:tl.constexpr,BM:tl.constexpr):
 m=tl.program_id(0)*BM+tl.arange(0,BM);k=tl.arange(0,32);c=tl.arange(0,64)
 n=m//(D*H*WI);s=m%(D*H*WI);z=s//(H*WI);y=(s//WI)%H;x=s%WI
 iz=z[:,None]+k[None,:]//9-1;iy=y[:,None]+(k[None,:]//3)%3-1;ix=x[:,None]+k[None,:]%3-1
 a=tl.load(X+((n[:,None]*D+iz)*H+iy)*WI+ix,(n[:,None]<N)&(k[None,:]<27)&(iz>=0)&(iz<D)&(iy>=0)&(iy<H)&(ix>=0)&(ix<WI),other=0.).to(tl.bfloat16)
 w=tl.load(W+k[:,None]*64+c[None,:],k[:,None]<27,other=0.)
 out=tl.dot(a,w).to(tl.bfloat16).to(tl.float32)*SCALE
 tl.store(Y+m[:,None]*64+c[None,:],out,n[:,None]<N)
@torch.library.custom_op("first_letters_hann_fast::stem",mutates_args=())
def stem(x:torch.Tensor,w:torch.Tensor,scale:float)->torch.Tensor:
 n,_,d,h,wi=x.shape;y=torch.empty((n,64,d,h,wi),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
 _stem8[(triton.cdiv(n*d*h*wi,128),)](x,w,y,n,d,h,wi,scale,128,num_warps=4)
 return y
@stem.register_fake
def _(x,w,scale):return torch.empty((x.shape[0],64,*x.shape[-3:]),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)

class NormConv(nn.Module):
 def __init__(self,old,table):
  super().__init__()
  self.norm=old.norm;self.actual_out=old.actual_out;self.padded_in=old.padded_in
  self.stride=old.stride;self.padding=old.padding
  self.use_fp8=self.actual_out<=96
  physical=(self.actual_out+63)//64*64 if self.use_fp8 else self.actual_out
  weight=old.weight
  if weight.shape[0]<physical:
   zeros=torch.zeros((physical-weight.shape[0],*weight.shape[1:]),device=weight.device,dtype=weight.dtype)
   weight=torch.cat([weight,zeros],0).contiguous(memory_format=torch.channels_last_3d)
  self.register_buffer("weight",weight)
  self.register_buffer("scale",old.descale*(8. if self.use_fp8 else 1.))
  self.register_buffer("table",table)
 def normalize(self,state):
  x,p=state
  if p is None:p=norm.partial(x,self.norm.num_groups)
  eps=self.norm.eps*(64. if x.dtype==torch.float8_e4m3fn else 1.)
  return norm.apply(x,p,self.norm.weight,self.norm.bias,self.table,self.norm.num_groups,eps,self.padded_in)
 def evaluate(self,state,residual=None):
  a=self.normalize(state)
  return native.conv(a,self.weight,self.scale,residual,self.stride,self.padding,self.use_fp8)[:,:self.actual_out]
 def forward(self,state):return self.evaluate(state),None

class Block(nn.Module):
 def __init__(self,old,table):
  super().__init__()
  self.c1=NormConv(old.branch[0],table);self.c2=NormConv(old.branch[1],table)
  self.groups=old.branch[0].norm.num_groups;self.collect=True
 def forward(self,state):
  x,_=state;cp=self.c2.weight.shape[0]
  if x.stride(4)!=cp:raise RuntimeError("Residual physical channel layout is incompatible.")
  # This is a view over initialized padding, never a tensor materialization.
  residual=x.as_strided((x.shape[0],cp,*x.shape[-3:]),x.stride())
  out=self.c2.evaluate(self.c1(state),residual)
  return out,norm.partial(out,self.groups) if self.collect else None

class Stem(nn.Module):
 def __init__(self,old):super().__init__();self.register_buffer("weight",old.weight)
 def forward(self,x):return stem(x,self.weight,8.)[:,:48]

class Up(nn.Module):
 def __init__(self,old):
  super().__init__();w=old.weight.float();o,c=w.shape[:2]
  op=(o+63)//64*64;cp=(c+63)//64*64
  v=torch.zeros((op,cp,1,1,1),device=w.device,dtype=torch.float32);v[:o,:c]=w
  sw=448./v.abs().amax().clamp_min(1e-12)
  self.register_buffer("weight",(v*sw).to(torch.float8_e4m3fn).contiguous(memory_format=torch.channels_last_3d))
  self.register_buffer("descale",1./sw)
  self.register_buffer("bias",torch.zeros(op,device=w.device,dtype=torch.float32))
 def forward(self,x):
  cp=self.weight.shape[1]
  if x.stride(4)!=cp:raise RuntimeError("Up-projection physical channel layout is incompatible.")
  x=x.as_strided((x.shape[0],cp,*x.shape[-3:]),x.stride())
  return project(x,self.weight,self.descale,self.bias,x,1,False,False,128,128,4)

class Head(nn.Module):
 def __init__(self,old):
  super().__init__();self.norm=old.norm
  self.register_buffer("weight",old.weight);self.register_buffer("bias",old.bias)
 def forward(self,state,depth):
  x,p=state
  if p is None:p=norm.partial(x,self.norm.num_groups)
  eps=self.norm.eps*(64. if x.dtype==torch.float8_e4m3fn else 1.)
  return norm.head(x,p,self.norm.weight,self.norm.bias,self.weight,self.bias,depth,self.norm.num_groups,eps)

def forward(self,x):
 state=(self.stem(x),None);skips=[]
 for i,stage in enumerate(self.enc):
  state=stage(state)
  if i<4:skips.append(state[0]);state=self.down[i](state)
 for up,fuse,stage,skip in zip(self.up,self.fuse,self.dec,reversed(skips)):
  state=stage(fuse((cat(up(state[0])[:,:skip.shape[1]],skip),None)))
 return self.mega_head(state,self.depth_logits.softmax(0))

def register_lowerings():
 # Register opaque GPU operators explicitly. Inductor's implicit registration
 # formats the shared IR DAG recursively and can stall compilation for minutes.
 # make_fallback is the registry API for calling these same CUDA kernels inside
 # a compiled graph; it does not select eager/CPU/legacy model execution.
 from torch._inductor.lowering import make_fallback,lowerings
 for name in dir(torch.ops):
  if name.startswith("first_letters_"):
   ns=getattr(torch.ops,name)
   for member in dir(ns):
    packet=getattr(ns,member)
    if isinstance(packet,torch._ops.OpOverloadPacket):
     for overload in packet.overloads():
      op=getattr(packet,overload)
      if op not in lowerings:make_fallback(op,warn=False)

def replace(model):
 table=torch.empty((65536,),device="cuda",dtype=torch.float8_e4m3fn)
 norm._build[(128,)](table,512)
 def walk(mod):
  for name,child in list(mod.named_children()):
   if isinstance(child,ResidualBlock):setattr(mod,name,Block(child,table))
   elif isinstance(child,fp8_hann.NormFp8Conv):setattr(mod,name,NormConv(child,table))
   else:walk(child)
 walk(model)
 if sum(isinstance(m,NormConv) for m in model.modules())!=68:
  raise RuntimeError("Unexpected Hann architecture; refusing partial scheduling.")
 model.stem=Stem(model.stem);model.mega_head=Head(model.mega_head)
 model.up=nn.ModuleList([Up(m) if m.weight.shape[1]<=96 else m for m in model.up])
 # These four outputs go to an unnormalized up-projection; no consumer needs P.
 model.enc[-1][-1].collect=False
 for stage in model.dec[:-1]:stage[-1].collect=False
 model.forward=types.MethodType(forward,model)
 register_lowerings()
 return model
