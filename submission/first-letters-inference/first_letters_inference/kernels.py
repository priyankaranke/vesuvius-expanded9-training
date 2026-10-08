"""Validated tile extraction and Tensor Core channel padding."""
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

@triton.jit
def _pack(src,coords,out,H:tl.constexpr,W:tl.constexpr,D:tl.constexpr,SIDE:tl.constexpr,
          START,VALID:tl.constexpr,HALO:tl.constexpr,REFLECT:tl.constexpr,B:tl.constexpr):
 b=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B);m=i<D*SIDE*SIDE
 sample=START+tl.minimum(b,VALID-1);y=tl.load(coords+sample*2);x=tl.load(coords+sample*2+1)
 z=i//(SIDE*SIDE);yy=(i//SIDE)%SIDE;xx=i%SIDE
 sy=y-HALO; sx=x-HALO
 if REFLECT:
  lo_y=tl.maximum(sy,0);lo_x=tl.maximum(sx,0)
  len_y=tl.minimum(sy+SIDE,H)-lo_y;len_x=tl.minimum(sx+SIDE,W)-lo_x
  py=tl.maximum(2*(len_y-1),1);px=tl.maximum(2*(len_x-1),1)
  ry=((sy+yy-lo_y)%py+py)%py;rx=((sx+xx-lo_x)%px+px)%px
  yy=lo_y+tl.minimum(ry,py-ry);xx=lo_x+tl.minimum(rx,px-rx)
 else:
  yy=sy+yy;xx=sx+xx
 value=tl.minimum(tl.load(src+z.to(tl.int64)*H*W+yy.to(tl.int64)*W+xx,mask=m,other=0).to(tl.float32),200.)
 tl.store(out+b*D*SIDE*SIDE+i,value*(1./255.),mask=m)

def pack(resident,coordinates,start,valid,batch,side,halo=0,reflect=False,dtype=torch.float32):
 d,h,w=resident.shape
 out=torch.empty((batch,d,side,side),device=resident.device,dtype=dtype)
 _pack[(triton.cdiv(d*side*side,1024),batch)](resident,coordinates,out,h,w,d,side,start,valid,halo,reflect,1024)
 return out

def channels_last_conv3d(self,x):
 return self._conv_forward(x.contiguous(memory_format=torch.channels_last_3d),self.weight,self.bias)

def force_channels_last_activations(model):
 import types
 for module in model.modules():
  if isinstance(module,nn.Conv3d):module.forward=types.MethodType(channels_last_conv3d,module)
 return model

class TensorCorePaddedConv3d(nn.Module):
 """Zero-pad48/96-channel convolution to64/128; crop before normalization."""
 def __init__(self,conv):
  super().__init__()
  assert conv.groups==1 and conv.padding_mode=='zeros'
  self.in_channels=conv.in_channels;self.out_channels=conv.out_channels
  self.padded_in=(self.in_channels+63)//64*64;self.padded_out=(self.out_channels+63)//64*64
  self.stride=conv.stride;self.padding=conv.padding;self.dilation=conv.dilation
  weight=F.pad(conv.weight.detach(),(0,0,0,0,0,0,0,self.padded_in-self.in_channels,0,self.padded_out-self.out_channels))
  self.register_buffer('weight',weight.contiguous(memory_format=torch.channels_last_3d))
  self.register_buffer('bias',None if conv.bias is None else F.pad(conv.bias.detach(),(0,self.padded_out-self.out_channels)))
 def forward(self,x):
  x=F.pad(x,(0,0,0,0,0,0,0,self.padded_in-self.in_channels))
  y=F.conv3d(x.contiguous(memory_format=torch.channels_last_3d),self.weight,self.bias,self.stride,self.padding,self.dilation)
  return y[:,:self.out_channels]

def pad_tensorcore_channels(model):
 for name,child in list(model.named_children()):
  if isinstance(child,nn.Conv3d) and child.in_channels in (48,96) and child.out_channels in (48,96) and child.kernel_size==(3,3,3) and child.groups==1:
   setattr(model,name,TensorCorePaddedConv3d(child))
  else:pad_tensorcore_channels(child)
 return model
