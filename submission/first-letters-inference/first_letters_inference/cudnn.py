"""cuDNN fused convolution epilogues for profiled large residual activations."""
import torch
from torch import nn
from typing import Optional

@torch.library.custom_op("first_letters_fused::conv_relu",mutates_args=())
def conv_relu(x:torch.Tensor,w:torch.Tensor,b:Optional[torch.Tensor],stride:list[int],padding:list[int],dilation:list[int],groups:int)->torch.Tensor:
 return torch.ops.aten.cudnn_convolution_relu(x.contiguous(memory_format=torch.channels_last_3d),w,b,stride,padding,dilation,groups)
@conv_relu.register_fake
def _(x,w,b,stride,padding,dilation,groups):
 shape=[x.shape[0],w.shape[0]]+[(x.shape[2+i]+2*padding[i]-dilation[i]*(w.shape[2+i]-1)-1)//stride[i]+1 for i in range(3)]
 return torch.empty(shape,device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)
@torch.library.custom_op("first_letters_fused::conv_add_relu",mutates_args=())
def conv_add_relu(x:torch.Tensor,w:torch.Tensor,z:torch.Tensor,b:Optional[torch.Tensor],stride:list[int],padding:list[int],dilation:list[int],groups:int)->torch.Tensor:
 return torch.ops.aten.cudnn_convolution_add_relu(x.contiguous(memory_format=torch.channels_last_3d),w,z.contiguous(memory_format=torch.channels_last_3d),1.,b,stride,padding,dilation,groups)
@conv_add_relu.register_fake
def _(x,w,z,b,stride,padding,dilation,groups):
 return torch.empty_like(z,memory_format=torch.channels_last_3d)
class ConvAct(nn.Module):
 def __init__(self,conv):
  super().__init__()
  self.register_buffer('weight',conv.weight.detach().half().contiguous(memory_format=torch.channels_last_3d))
  self.register_buffer('bias',None if conv.bias is None else conv.bias.detach().half())
  self.stride=list(conv.stride);self.padding=list(conv.padding);self.dilation=list(conv.dilation);self.groups=conv.groups
 def forward(self,x):
  return conv_relu(x.half(),self.weight,self.bias,self.stride,self.padding,self.dilation,self.groups)
 def add(self,x,residual):
  return conv_add_relu(x.half(),self.weight,residual.half(),self.bias,self.stride,self.padding,self.dilation,self.groups)
class Residual(nn.Module):
 def __init__(self,block):
  super().__init__()
  self.c1=ConvAct(block.conv1);self.c2=ConvAct(block.conv2);self.c3=ConvAct(block.conv3)
  self.downsample=block.downsample
 def forward(self,x):
  y=self.c2(self.c1(x));residual=x if self.downsample is None else self.downsample(x)
  return self.c3.add(y,residual)
def fuse_epilogues(model,all_layers=False):
 for name in ['layer1','layer2','layer3','layer4'] if all_layers else ['layer1']:
  stage=getattr(model.backbone,name)
  for i,block in enumerate(stage):stage[i]=Residual(block)
 return model
