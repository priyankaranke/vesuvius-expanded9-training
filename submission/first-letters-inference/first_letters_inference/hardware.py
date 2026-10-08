"""Additional hardware candidates; unchanged independent tile model semantics."""
import types
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

@triton.jit
def _interp_cat(X,S,Y,C:tl.constexpr,D:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 OD:tl.constexpr,OH:tl.constexpr,OW:tl.constexpr,
 XN:tl.constexpr,XC:tl.constexpr,XD:tl.constexpr,XH:tl.constexpr,XW:tl.constexpr,
 SN:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,
 B:tl.constexpr):
 n=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B)
 c=i%(2*C);sp=i//(2*C);oz=sp//(OH*OW);oy=(sp//OW)%OH;ox=sp%OW
 z=tl.maximum((oz+.5)*(D/OD)-.5,0.);y=tl.maximum((oy+.5)*(H/OH)-.5,0.);x=tl.maximum((ox+.5)*(W/OW)-.5,0.)
 iz=z.to(tl.int32);iy=y.to(tl.int32);ix=x.to(tl.int32)
 fz=z-iz;fy=y-iy;fx=x-ix
 v=tl.full((B,),0.,tl.float32)
 for dz in tl.static_range(2):
  for dy in tl.static_range(2):
   for dx in tl.static_range(2):
    zz=tl.minimum(iz+dz,D-1);yy=tl.minimum(iy+dy,H-1);xx=tl.minimum(ix+dx,W-1)
    wt=(fz if dz else 1.-fz)*(fy if dy else 1.-fy)*(fx if dx else 1.-fx)
    q=tl.load(X+n*XN+c*XC+zz*XD+yy*XH+xx*XW,mask=(sp<OD*OH*OW)&(c<C),other=0).to(tl.float32)
    v+=q*wt
 skip=tl.load(S+n*SN+(c-C)*SC+oz*SD+oy*SH+ox*SW,mask=(sp<OD*OH*OW)&(c>=C),other=0)
 tl.store(Y+n*OD*OH*OW*2*C+i,tl.where(c<C,v,skip),mask=sp<OD*OH*OW)

@torch.library.custom_op("first_letters_hw::interp_cat",mutates_args=())
def interp_cat(x:torch.Tensor,skip:torch.Tensor)->torch.Tensor:
 n,c,d,h,w=x.shape;od,oh,ow=skip.shape[-3:]
 out=torch.empty((n,2*c,od,oh,ow),device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)
 _interp_cat[(triton.cdiv(2*c*od*oh*ow,1024),n)](x,skip,out,c,d,h,w,od,oh,ow,*x.stride(),*skip.stride(),1024)
 return out
@interp_cat.register_fake
def _(x,skip):
 return torch.empty((x.shape[0],x.shape[1]+skip.shape[1],*skip.shape[-3:]),device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)

def decoder_forward(self,x):
 x=self.stem(x);skips=[]
 for i,stage in enumerate(self.enc):
  x=stage(x)
  if i<4:skips.append(x);x=self.down[i](x)
 for up,fuse,stage,skip in zip(self.up,self.fuse,self.dec,reversed(skips)):
  x=stage(fuse(interp_cat(up(x),skip)))
 return (self.head(x)*self.depth_logits.softmax(0)[None,None,:,None,None]).sum(2)
def fused_decoder(model):
 model.forward=types.MethodType(decoder_forward,model)
 return model

@triton.jit
def _pool_relu(X,Y,C:tl.constexpr,D:tl.constexpr,H:tl.constexpr,W:tl.constexpr,OH:tl.constexpr,OW:tl.constexpr,
 SN:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,B:tl.constexpr):
 n=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B)
 ch=i%C;sp=i//C;z=sp//(OH*OW);y=(sp//OW)%OH;x=sp%OW
 value=tl.full((B,),0.,tl.float32)
 for dy in tl.static_range(3):
  for dx in tl.static_range(3):
   yy=y*2-1+dy;xx=x*2-1+dx
   a=tl.load(X+n*SN+ch*SC+z*SD+yy*SH+xx*SW,mask=(z<D)&(yy>=0)&(yy<H)&(xx>=0)&(xx<W),other=0).to(tl.float32)
   value=tl.maximum(value,a)
 tl.store(Y+n*D*OH*OW*C+i,value,mask=z<D)

@torch.library.custom_op("first_letters_hw::pool_relu",mutates_args=())
def pool_relu(x:torch.Tensor)->torch.Tensor:
 n,c,d,h,w=x.shape;oh=(h+1)//2;ow=(w+1)//2
 out=torch.empty((n,c,d,oh,ow),device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)
 _pool_relu[(triton.cdiv(c*d*oh*ow,1024),n)](x,out,c,d,h,w,oh,ow,*x.stride(),1024)
 return out
@pool_relu.register_fake
def _(x):
 n,c,d,h,w=x.shape
 return torch.empty((n,c,d,(h+1)//2,(w+1)//2),device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)

class FusedPoolRelu(nn.Module):
 def forward(self,x):return pool_relu(x)
def fused_stem_pool(model):
 model.backbone.relu=nn.Identity()
 model.backbone.maxpool=FusedPoolRelu()
 return model
