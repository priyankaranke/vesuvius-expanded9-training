"""Broadcast channel statistics to reuse GroupNorm loads across spatial positions."""
import torch
import triton
import triton.language as tl
from . import layout

@triton.jit
def _gn_apply_matrix(X,T,A,Bias,Y,C:tl.constexpr,CP:tl.constexpr,G:tl.constexpr,S:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 SB:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,BS:tl.constexpr,BC:tl.constexpr):
 n=tl.program_id(1);sp=tl.program_id(0)*BS+tl.arange(0,BS);ch=tl.arange(0,BC)
 g=tl.minimum(ch//(C//G),G-1)
 mean=tl.load(T+(n*G+g)*2);inv=tl.load(T+(n*G+g)*2+1)
 a=tl.load(A+ch,mask=ch<C,other=0);b=tl.load(Bias+ch,mask=ch<C,other=0)
 off=n*SB+ch[None,:]*SC+(sp[:,None]//(H*W))*SD+((sp[:,None]//W)%H)*SH+(sp[:,None]%W)*SW
 v=tl.load(X+off,mask=(sp[:,None]<S)&(ch[None,:]<C),other=0).to(tl.float32)
 z=((v-mean[None,:])*inv[None,:]*a[None,:]+b[None,:]).to(Y.dtype.element_ty).to(tl.float32)
 z=z/(1.+tl.exp(-z))
 tl.store(Y+n*S*CP+sp[:,None]*CP+ch[None,:],tl.where(ch[None,:]<C,z,0),mask=(sp[:,None]<S)&(ch[None,:]<CP))

def matrix_gn(x,weight,bias,groups,eps,padded_channels):
 n,c,d,h,w=x.shape;s=d*h*w;pc=triton.next_power_of_2(c//groups)
 bs=min(256,16384//(groups*pc));parts=triton.cdiv(s,bs)
 partial=torch.empty((n*groups,parts,2),device=x.device,dtype=torch.float32)
 stats=torch.empty((n*groups,2),device=x.device,dtype=torch.float32)
 y=torch.empty((n,padded_channels,d,h,w),device=x.device,dtype=x.dtype,memory_format=torch.channels_last_3d)
 layout._gn_partial_coalesced[(parts,n)](x,partial,c,groups,s,h,w,*x.stride(),parts,bs,pc,num_warps=8)
 layout._gn_final[(n*groups,)](partial,stats,parts,s*(c//groups),eps,triton.next_power_of_2(parts))
 bc=triton.next_power_of_2(padded_channels);bs2=min(32,2048//bc)
 _gn_apply_matrix[(triton.cdiv(s,bs2),n)](x,stats,weight,bias,y,c,padded_channels,groups,s,h,w,*x.stride(),bs2,bc)
 return y

class MatrixNormConv(layout.CoalescedNormConv):
 def forward(self,x):
  return self.conv.prepared(matrix_gn(x,self.norm.weight,self.norm.bias,self.norm.num_groups,self.norm.eps,self.conv.padded_in))

def matrix_normalization(model):
 for name,child in list(model.named_children()):
  if isinstance(child,layout.CoalescedNormConv):setattr(model,name,MatrixNormConv(child.norm,child.conv))
  else:matrix_normalization(child)
 return model
