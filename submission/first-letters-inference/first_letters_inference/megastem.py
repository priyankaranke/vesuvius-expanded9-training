"""Native-resolution interpolation/convolution/pooling fusion.
This replaces the rejected 27-library-convolution polyphase execution with three
boundary-aware fused Tensor Core launches and no upsample/stem intermediates.
"""
# Filters are [27 boundary categories, 16 interpolation phases, 80 native taps, 64 channels].
# The 80 taps are 5 depth x 4 height x 4 width. Each output folds the original
# 3x3 XY max-pool into nine convolution phases. Keep clamp and zero-padding
# cases distinct: changing boundary categories changes the pinned tile recipe.
import math,itertools,types
import torch
from torch import nn
import triton
import triton.language as tl

@triton.jit
def _native_stem(X,U,B,Y,MODE:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr):
 m=tl.arange(0,BM);oc=tl.arange(0,64);kk=tl.arange(0,BK)
 z=tl.program_id(1);bz=z//4;pz=z%4
 cz=tl.where(bz==0,0,tl.where(bz==23,2,1))
 task=tl.program_id(0)
 if MODE==0:
  yy=task//triton.cdiv(61,BM);xx=2+(task%triton.cdiv(61,BM))*BM+m;n=tl.program_id(2)
  valid=xx<63
 elif MODE==1:
  edge=task//triton.cdiv(61,BM);xx=tl.where(edge<2,edge,63);yy=2+(task%triton.cdiv(61,BM))*BM+m;n=tl.program_id(2)
  valid=yy<63
 else:
  ey=task//3;ex=task%3;yy=tl.where(ey<2,ey,63);xx=tl.where(ex<2,ex,63)
  n=tl.program_id(2)*BM+m;valid=n<N
 result=tl.full((BM,64),0.,tl.float32)
 for dy in range(3):
  by=yy-1 if dy==0 else yy
  py=0 if dy==1 else 1
  cy=1 if MODE==1 else tl.where(by==0,0,tl.where(by==63,2,1))
  for dx in range(3):
   bx=xx-1 if dx==0 else xx
   px=0 if dx==1 else 1
   cx=1 if MODE==0 else tl.where(bx==0,0,tl.where(bx==63,2,1))
   category=cz*9+cy*3+cx
   phase=pz*4+py*2+px
   acc=tl.full((BM,64),0.,tl.float32)
   for block in range(triton.cdiv(80,BK)):
    k=block*BK+kk
    iz=tl.minimum(tl.maximum(bz+k//16-2,0),23)
    if MODE==0:
     iy=tl.minimum(tl.maximum(by+(k//4)%4-2,0),63)
     ix=tl.minimum(tl.maximum(bx[:,None]+k[None,:]%4-2,0),63)
     offset=n*24*64*64+iz[None,:]*4096+iy[None,:]*64+ix
    elif MODE==1:
     iy=tl.minimum(tl.maximum(by[:,None]+(k[None,:]//4)%4-2,0),63)
     ix=tl.minimum(tl.maximum(bx+k%4-2,0),63)
     offset=n*24*4096+iz[None,:]*4096+iy*64+ix[None,:]
    else:
     iy=tl.minimum(tl.maximum(by+(k//4)%4-2,0),63)
     ix=tl.minimum(tl.maximum(bx+k%4-2,0),63)
     offset=n[:,None]*24*4096+iz[None,:]*4096+iy[None,:]*64+ix[None,:]
    a=tl.load(X+offset,valid[:,None]&(k[None,:]<80),other=0).to(tl.float16)
    w=tl.load(U+((category*16+phase)*80+k[:,None])*64+oc[None,:],k[:,None]<80,other=0)
    acc=tl.dot(a,w,acc)
   value=(acc+tl.load(B+oc)[None,:]).to(tl.float16).to(tl.float32)
   ok=(by>=0)&(bx>=0)
   if MODE==0:ok=(by>=0)&(bx[:,None]>=0)
   elif MODE==1:ok=(by[:,None]>=0)&(bx>=0)
   result=tl.maximum(result,tl.where(ok,value,0.))
 if MODE==0:
  pos=((n*96+z)*64+yy)*64+xx
 elif MODE==1:
  pos=((n*96+z)*64+yy)*64+xx
 else:
  pos=((n*96+z)*64+yy)*64+xx
 tl.store(Y+pos[:,None]*64+oc[None,:],result,valid[:,None])

@torch.library.custom_op("first_letters_megastem::forward",mutates_args=())
def native_stem(x:torch.Tensor,u:torch.Tensor,b:torch.Tensor,bm:int,bk:int,warps:int)->torch.Tensor:
 n=x.shape[0];y=torch.empty((n,64,96,64,64),device=x.device,dtype=torch.float16,memory_format=torch.channels_last_3d)
 for mode,grid,rows in [(0,(64*triton.cdiv(61,bm),96,n),bm),(1,(3*triton.cdiv(61,bm),96,n),bm),(2,(9,96,triton.cdiv(n,16)),16)]:
  kernel=_native_stem[grid](x,u,b,y,mode,n,rows,bk,num_warps=warps,num_stages=1)
 return y
@native_stem.register_fake
def _(x,u,b,bm,bk,warps):
 return torch.empty((x.shape[0],64,96,64,64),device=x.device,dtype=torch.float16,memory_format=torch.channels_last_3d)

class NativeMegaStem(nn.Module):
 def __init__(self,conv,config):
  super().__init__()
  weight=conv.weight.detach().float()
  def axis(dim,phase,step,category):
   base=0 if category==0 else dim-1 if category==2 else 2
   a=torch.zeros(7,5,dtype=torch.float32)
   for k in range(7):
    q=4*base+phase*step+k-3
    if not 0<=q<dim*4:continue
    f=(q+.5)/4-.5
    if category!=1:f=max(0.,min(dim-1.,f))
    lo=math.floor(f);fraction=f-lo
    for index,factor in [(lo,1-fraction),(lo+1,fraction)]:
     off=index-base
     if factor and -2<=off<=2:a[k,off+2]+=factor
   return a.to(weight.device)
  cats=[]
  for category in itertools.product(range(3),repeat=3):
   filters=[]
   for phase in itertools.product(range(4),range(2),range(2)):
    a,b,c=[axis(dim,phase[i],step,category[i]) for i,(dim,step) in enumerate(zip((24,64,64),(1,2,2)))]
    f=torch.einsum("ocijk,ia,jb,ke->ocabe",weight,a,b,c)[:,:, :, :4,:4]
    filters.append(f.reshape(64,80).T)
   cats.append(torch.stack(filters))
  self.register_buffer("filters",torch.stack(cats).contiguous().half())
  self.register_buffer("bias",conv.bias.detach().half())
  self.config=config
 def forward(self,x):return native_stem(x,self.filters,self.bias,*self.config)

def forward(self,x):
 if x.ndim==4:x=x[:,None]
 x=self.native_mega_stem(self.normalization(x))
 x1=self.backbone.layer1(x);x2=self.backbone.layer2(x1);x3=self.backbone.layer3(x2);x4=self.backbone.layer4(x3)
 return self.decoder([torch.max(f,dim=2)[0] for f in [x1,x2,x3,x4]])
def replace(model,config=(64,32,4)):
 model.native_mega_stem=NativeMegaStem(model.backbone.conv1,config)
 model.forward=types.MethodType(forward,model)
 return model
