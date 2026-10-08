"""Exact independent-tile normalization and native channels-last convolution candidates."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from typing import Optional
import triton
import triton.language as tl

@torch.library.custom_op("first_letters_native::conv3d_nhwc", mutates_args=())
def conv3d_nhwc(x:torch.Tensor,w:torch.Tensor,b:Optional[torch.Tensor],stride:list[int],padding:list[int],dilation:list[int],groups:int)->torch.Tensor:
 return F.conv3d(x.contiguous(memory_format=torch.channels_last_3d),w,b,stride,padding,dilation,groups).contiguous(memory_format=torch.channels_last_3d)

@conv3d_nhwc.register_fake
def _(x,w,b,stride,padding,dilation,groups):
 shape=[x.shape[0],w.shape[0]]+[(x.shape[2+i]+2*padding[i]-dilation[i]*(w.shape[2+i]-1)-1)//stride[i]+1 for i in range(3)]
 return torch.empty(shape,device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)

class NativeConv3d(nn.Module):
 def __init__(self,conv):
  super().__init__()
  from .kernels import TensorCorePaddedConv3d
  self.padded=isinstance(conv,TensorCorePaddedConv3d)
  self.in_channels=conv.in_channels;self.out_channels=conv.out_channels
  self.padded_in=conv.padded_in if self.padded else conv.in_channels
  self.stride=list(conv.stride);self.padding=list(conv.padding);self.dilation=list(conv.dilation);self.groups=1 if self.padded else conv.groups
  self.register_buffer('weight',conv.weight.detach().to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d))
  self.register_buffer('bias',None if conv.bias is None else conv.bias.detach().to(torch.bfloat16))
 def forward(self,x):
  if self.padded:x=F.pad(x,(0,0,0,0,0,0,0,self.padded_in-self.in_channels))
  y=conv3d_nhwc(x.to(self.weight.dtype),self.weight,self.bias,self.stride,self.padding,self.dilation,self.groups)
  return y[:,:self.out_channels] if self.padded else y
 def prepared(self,x):
  y=conv3d_nhwc(x,self.weight,self.bias,self.stride,self.padding,self.dilation,self.groups)
  return y[:,:self.out_channels] if self.padded else y

@triton.jit
def _gn_partial(X,P,C:tl.constexpr,G:tl.constexpr,S:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 SB:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,PARTS:tl.constexpr,B:tl.constexpr):
 part=tl.program_id(0);ng=tl.program_id(1);n=ng//G;g=ng%G
 i=part*B+tl.arange(0,B);sp=i//(C//G);ch=g*(C//G)+i%(C//G)
 val=tl.load(X+n*SB+ch*SC+(sp//(H*W))*SD+((sp//W)%H)*SH+(sp%W)*SW,mask=i<S*(C//G),other=0).to(tl.float32)
 tl.store(P+ng*PARTS*2+part*2,tl.sum(val,0))
 tl.store(P+ng*PARTS*2+part*2+1,tl.sum(val*val,0))
@triton.jit
def _gn_final(P,T,PARTS:tl.constexpr,NORM:tl.constexpr,EPS:tl.constexpr,B:tl.constexpr):
 ng=tl.program_id(0);i=tl.arange(0,B)
 mean=tl.sum(tl.load(P+ng*PARTS*2+i*2,mask=i<PARTS,other=0),0)/NORM
 var=tl.sum(tl.load(P+ng*PARTS*2+i*2+1,mask=i<PARTS,other=0),0)/NORM-mean*mean
 tl.store(T+ng*2,mean);tl.store(T+ng*2+1,tl.rsqrt(tl.maximum(var,0.)+EPS))
@triton.jit
def _gn_apply(X,T,A,Bias,Y,C:tl.constexpr,CP:tl.constexpr,G:tl.constexpr,S:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 SB:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,B:tl.constexpr):
 n=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B);sp=i//CP;ch=i%CP;mask=(sp<S)&(ch<C)
 v=tl.load(X+n*SB+ch*SC+(sp//(H*W))*SD+((sp//W)%H)*SH+(sp%W)*SW,mask=mask,other=0).to(tl.float32)
 g=tl.minimum(ch//(C//G),G-1)
 mean=tl.load(T+(n*G+g)*2);inv=tl.load(T+(n*G+g)*2+1)
 a=tl.load(A+ch,mask=ch<C,other=0);b=tl.load(Bias+ch,mask=ch<C,other=0)
 z=((v-mean)*inv*a+b).to(Y.dtype.element_ty).to(tl.float32)
 z=z/(1.+tl.exp(-z))
 tl.store(Y+n*S*CP+i,tl.where(ch<C,z,0),mask=sp<S)

def gn_silu_pad(x,weight,bias,groups,eps,padded_channels):
 n,c,d,h,w=x.shape;s=d*h*w;parts=triton.cdiv(s*(c//groups),2048)
 partial=torch.empty((n*groups,parts,2),device=x.device,dtype=torch.float32)
 stats=torch.empty((n*groups,2),device=x.device,dtype=torch.float32)
 y=torch.empty((n,padded_channels,d,h,w),device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)
 _gn_partial[(parts,n*groups)](x,partial,c,groups,s,h,w,*x.stride(),parts,2048)
 _gn_final[(n*groups,)](partial,stats,parts,s*(c//groups),eps,triton.next_power_of_2(parts))
 _gn_apply[(triton.cdiv(s*padded_channels,1024),n)](x,stats,weight,bias,y,c,padded_channels,groups,s,h,w,*x.stride(),1024)
 return y

class FusedNormConv(nn.Module):
 def __init__(self,norm,conv):
  super().__init__();self.norm=norm;self.conv=conv
 def forward(self,x):
  y=gn_silu_pad(x,self.norm.weight,self.norm.bias,self.norm.num_groups,self.norm.eps,self.conv.padded_in)
  return self.conv.prepared(y)

def native_convolutions(model):
 from .kernels import TensorCorePaddedConv3d
 for name,child in list(model.named_children()):
  if isinstance(child,(nn.Conv3d,TensorCorePaddedConv3d)):setattr(model,name,NativeConv3d(child))
  else:native_convolutions(child)
 return model

def fuse_norm_convolutions(model,all_channels=False):
 for name,child in list(model.named_children()):
  if isinstance(child,nn.Sequential):
   modules=list(child.children());out=[];i=0
   while i<len(modules):
    if i+2<len(modules) and isinstance(modules[i],nn.GroupNorm) and isinstance(modules[i+1],nn.SiLU):
     j=i+2
     if isinstance(modules[j],nn.Dropout3d) and not modules[j].training:j+=1
     if j<len(modules) and isinstance(modules[j],NativeConv3d) and (all_channels or modules[j].in_channels in (48,96)):
      out.append(FusedNormConv(modules[i],modules[j]));i=j+1;continue
    out.append(modules[i]);i+=1
   child=nn.Sequential(*out);setattr(model,name,child)
  fuse_norm_convolutions(child,all_channels)
 return model

@triton.jit
def _gn_partial_coalesced(X,P,C:tl.constexpr,G:tl.constexpr,S:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 SB:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,PARTS:tl.constexpr,BS:tl.constexpr,PC:tl.constexpr):
 part=tl.program_id(0);n=tl.program_id(1)
 sp=part*BS+tl.arange(0,BS)
 slots=tl.arange(0,G*PC);ch=(slots//PC)*(C//G)+(slots%PC)
 valid_channel=(slots%PC)<(C//G)
 off=n*SB+ch[None,:]*SC+(sp[:,None]//(H*W))*SD+((sp[:,None]//W)%H)*SH+(sp[:,None]%W)*SW
 val=tl.load(X+off,mask=(sp[:,None]<S)&valid_channel[None,:],other=0).to(tl.float32)
 shaped=tl.reshape(val,(BS,G,PC))
 sm=tl.sum(tl.sum(shaped,2),0);sq=tl.sum(tl.sum(shaped*shaped,2),0)
 g=tl.arange(0,G)
 tl.store(P+(n*G+g)*PARTS*2+part*2,sm)
 tl.store(P+(n*G+g)*PARTS*2+part*2+1,sq)

def gn_silu_pad_coalesced(x,weight,bias,groups,eps,padded_channels):
 n,c,d,h,w=x.shape;s=d*h*w;pc=triton.next_power_of_2(c//groups)
 bs=min(256,16384//(groups*pc));parts=triton.cdiv(s,bs)
 partial=torch.empty((n*groups,parts,2),device=x.device,dtype=torch.float32)
 stats=torch.empty((n*groups,2),device=x.device,dtype=torch.float32)
 y=torch.empty((n,padded_channels,d,h,w),device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)
 _gn_partial_coalesced[(parts,n)](x,partial,c,groups,s,h,w,*x.stride(),parts,bs,pc,num_warps=8)
 _gn_final[(n*groups,)](partial,stats,parts,s*(c//groups),eps,triton.next_power_of_2(parts))
 _gn_apply[(triton.cdiv(s*padded_channels,1024),n)](x,stats,weight,bias,y,c,padded_channels,groups,s,h,w,*x.stride(),1024)
 return y

class CoalescedNormConv(FusedNormConv):
 def forward(self,x):
  return self.conv.prepared(gn_silu_pad_coalesced(x,self.norm.weight,self.norm.bias,self.norm.num_groups,self.norm.eps,self.conv.padded_in))

def coalesced_normalization(model):
 for name,child in list(model.named_children()):
  if isinstance(child,FusedNormConv):setattr(model,name,CoalescedNormConv(child.norm,child.conv))
  else:coalesced_normalization(child)
 return model
