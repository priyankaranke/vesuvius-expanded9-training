"""Small-input stem and fused normalized projection/depth-pool for Hann models."""
import torch,types
from torch import nn
import triton
import triton.language as tl
from first_letters_inference import layout

@triton.jit
def _stem(X,W,Y,N:tl.constexpr,D:tl.constexpr,H:tl.constexpr,WI:tl.constexpr,BM:tl.constexpr):
 m=tl.program_id(0)*BM+tl.arange(0,BM);k=tl.arange(0,32);c=tl.arange(0,64)
 n=m//(D*H*WI);s=m%(D*H*WI);z=s//(H*WI);y=(s//WI)%H;x=s%WI
 iz=z[:,None]+k[None,:]//9-1;iy=y[:,None]+(k[None,:]//3)%3-1;ix=x[:,None]+k[None,:]%3-1
 a=tl.load(X+((n[:,None]*D+iz)*H+iy)*WI+ix,(n[:,None]<N)&(k[None,:]<27)&(iz>=0)&(iz<D)&(iy>=0)&(iy<H)&(ix>=0)&(ix<WI),other=0).to(tl.bfloat16)
 w=tl.load(W+k[:,None]*64+c[None,:],k[:,None]<27,other=0)
 out=tl.dot(a,w)
 tl.store(Y+m[:,None]*48+c[None,:],out,(n[:,None]<N)&(c[None,:]<48))
@torch.library.custom_op("first_letters_hann_mega::stem",mutates_args=())
def stem(x:torch.Tensor,w:torch.Tensor)->torch.Tensor:
 n,_,d,h,wi=x.shape;y=torch.empty((n,48,d,h,wi),device=x.device,dtype=torch.bfloat16,memory_format=torch.channels_last_3d)
 _stem[(triton.cdiv(n*d*h*wi,128),)](x,w,y,n,d,h,wi,128,num_warps=4)
 return y
@stem.register_fake
def _(x,w):return torch.empty((x.shape[0],48,*x.shape[-3:]),device=x.device,dtype=torch.bfloat16,memory_format=torch.channels_last_3d)
class Stem(nn.Module):
 def __init__(self,old):
  super().__init__()
  w=torch.zeros((27,64),device=old.weight.device,dtype=torch.bfloat16)
  w[:,:48]=old.weight.reshape(48,27).T
  self.register_buffer("weight",w)
 def forward(self,x):return stem(x,self.weight)

# The pinned Hann model has exactly 16 planes. Projection rounds to BF16
# before the learned softmax depth reduction, matching the original head.
@triton.jit
def _head(X,T,A,B,W,Bias,P,Y,C:tl.constexpr,G:tl.constexpr,D:tl.constexpr,H:tl.constexpr,WI:tl.constexpr,
 SN:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,BP:tl.constexpr):
 n=tl.program_id(1);p=tl.program_id(0)*BP+tl.arange(0,BP);d=tl.arange(0,16);c=tl.arange(0,64)
 g=tl.minimum(c//(C//G),G-1)
 mean=tl.load(T+(n*G+g)*2);inv=tl.load(T+(n*G+g)*2+1)
 a=tl.load(A+c,c<C,other=0);b=tl.load(B+c,c<C,other=0)
 v=tl.load(X+n*SN+d[:,None,None]*SD+(p[None,:,None]//WI)*SH+(p[None,:,None]%WI)*SW+c[None,None,:]*SC,
   (p[None,:,None]<H*WI)&(c[None,None,:]<C),other=0).to(tl.float32)
 z=((v-mean[None,None,:])*inv[None,None,:]*a[None,None,:]+b[None,None,:]).to(tl.bfloat16).to(tl.float32)
 z=(z/(1.+tl.exp(-z))).to(tl.bfloat16).to(tl.float32)
 w=tl.load(W+c,c<C,other=0).to(tl.float32)
 logits=(tl.sum(z*w[None,None,:],2)+tl.load(Bias).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
 dw=tl.load(P+d).to(tl.float32)
 out=tl.sum(logits*dw[:,None],0)
 tl.store(Y+n*H*WI+p,out,p<H*WI)
@torch.library.custom_op("first_letters_hann_mega::head",mutates_args=())
def head(x:torch.Tensor,a:torch.Tensor,b:torch.Tensor,w:torch.Tensor,bias:torch.Tensor,depth:torch.Tensor,groups:int,eps:float)->torch.Tensor:
 n,c,d,h,wi=x.shape;s=d*h*wi;pc=triton.next_power_of_2(c//groups)
 bs=min(256,16384//(groups*pc));parts=triton.cdiv(s,bs)
 partial=torch.empty((n*groups,parts,2),device=x.device,dtype=torch.float32)
 stats=torch.empty((n*groups,2),device=x.device,dtype=torch.float32)
 out=torch.empty((n,1,h,wi),device=x.device,dtype=torch.float32)
 layout._gn_partial_coalesced[(parts,n)](x,partial,c,groups,s,h,wi,*x.stride(),parts,bs,pc,num_warps=8)
 layout._gn_final[(n*groups,)](partial,stats,parts,s*(c//groups),eps,triton.next_power_of_2(parts))
 _head[(triton.cdiv(h*wi,4),n)](x,stats,a,b,w,bias,depth,out,c,groups,d,h,wi,*x.stride(),4,num_warps=4)
 return out
@head.register_fake
def _(x,a,b,w,bias,depth,groups,eps):return torch.empty((x.shape[0],1,*x.shape[-2:]),device=x.device,dtype=torch.float32)
class Head(nn.Module):
 def __init__(self,old):
  super().__init__();self.norm=old.norm
  self.register_buffer("weight",old.conv.weight.reshape(-1).contiguous())
  self.register_buffer("bias",old.conv.bias)
 def forward(self,x,depth):
  return head(x,self.norm.weight,self.norm.bias,self.weight,self.bias,depth,self.norm.num_groups,self.norm.eps)

def forward(self,x):
 from first_letters_inference.hardware import interp_cat
 x=self.stem(x);skips=[]
 for i,stage in enumerate(self.enc):
  x=stage(x)
  if i<4:skips.append(x);x=self.down[i](x)
 for up,fuse,stage,skip in zip(self.up,self.fuse,self.dec,reversed(skips)):
  x=stage(fuse(interp_cat(up(x),skip)))
 return self.mega_head(x,self.depth_logits.softmax(0))
def replace(model):
 model.stem=Stem(model.stem)
 model.mega_head=Head(model.head[0])
 model.forward=types.MethodType(forward,model)
 return model
