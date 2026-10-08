"""Full independent-tile GroupNorm, per-channel affine coefficients and exact BF16 SiLU lookup.
Statistics remain FP32. The 64 KiB table maps every BF16 bit pattern through
SiLU, BF16 rounding, scale 8 and saturating E4M3 conversion; it is built once.
"""
import torch,triton
import triton.language as tl
from . import layout
@triton.jit
def _build(T,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B)
 z=i.to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)
 z=(z/(1.+tl.exp(-z))).to(tl.bfloat16).to(tl.float32)
 z=tl.minimum(tl.maximum(z*8.,-448.),448.)
 tl.store(T+i,z)
@triton.jit
def _partial(X,P,C:tl.constexpr,G:tl.constexpr,S:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 SN:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,
 PARTS:tl.constexpr,BS:tl.constexpr,BC:tl.constexpr,PC:tl.constexpr):
 part=tl.program_id(0);n=tl.program_id(1)
 sp=part*BS+tl.arange(0,BS);c=tl.arange(0,BC)
 off=n*SN+c[None,:]*SC+(sp[:,None]//(H*W))*SD+((sp[:,None]//W)%H)*SH+(sp[:,None]%W)*SW
 value=tl.load(X+off,(sp[:,None]<S)&(c[None,:]<C),other=0.).to(tl.float32)
 sums=tl.sum(value,0);sqs=tl.sum(value*value,0)
 slot=tl.arange(0,G*PC);ch=(slot//PC)*(C//G)+slot%PC
 v=tl.where(slot%PC<C//G,tl.gather(sums,tl.minimum(ch,BC-1),0),0.)
 vv=tl.where(slot%PC<C//G,tl.gather(sqs,tl.minimum(ch,BC-1),0),0.)
 v=tl.sum(tl.reshape(v,(G,PC)),1);vv=tl.sum(tl.reshape(vv,(G,PC)),1)
 g=tl.arange(0,G)
 tl.store(P+(n*G+g)*PARTS*2+part*2,v)
 tl.store(P+(n*G+g)*PARTS*2+part*2+1,vv)


@torch.library.custom_op("first_letters_hann_fast::statistics",mutates_args=())
def partial(x:torch.Tensor,groups:int)->torch.Tensor:
 n,c,d,h,w=x.shape;s=d*h*w;bc=triton.next_power_of_2(c);pc=triton.next_power_of_2(c//groups)
 bs=min(256,16384//bc);parts=triton.cdiv(s,bs)
 p=torch.empty((n*groups,parts,2),device=x.device,dtype=torch.float32)
 _partial[(parts,n)](x,p,c,groups,s,h,w,*x.stride(),parts,bs,bc,pc,num_warps=4)
 return p
@partial.register_fake
def _(x,groups):
 bs=min(256,16384//triton.next_power_of_2(x.shape[1]));parts=triton.cdiv(x.shape[2]*x.shape[3]*x.shape[4],bs)
 return torch.empty((x.shape[0]*groups,parts,2),device=x.device,dtype=torch.float32)
@triton.jit
def _coeff(P,A,B,T,C:tl.constexpr,G:tl.constexpr,PARTS:tl.constexpr,NORM:tl.constexpr,EPS:tl.constexpr,BC:tl.constexpr,BP:tl.constexpr):
 ng=tl.program_id(0);i=tl.arange(0,BP);n=ng//G;g=ng%G
 mean=tl.sum(tl.load(P+ng*PARTS*2+i*2,i<PARTS,other=0.),0)/NORM
 var=tl.sum(tl.load(P+ng*PARTS*2+i*2+1,i<PARTS,other=0.),0)/NORM-mean*mean
 inv=tl.rsqrt(tl.maximum(var,0.)+EPS)
 cc=tl.arange(0,BC);c=g*(C//G)+cc;valid=cc<C//G
 alpha=inv*tl.load(A+c,valid,other=0.);beta=tl.load(B+c,valid,other=0.)-mean*alpha
 tl.store(T+(n*C+c)*2,alpha,valid);tl.store(T+(n*C+c)*2+1,beta,valid)
@triton.jit
def _matrix(X,T,L,Y,C:tl.constexpr,CP:tl.constexpr,S:tl.constexpr,SN:tl.constexpr,SP:tl.constexpr,BS:tl.constexpr,BC:tl.constexpr):
 n=tl.program_id(1);sp=tl.program_id(0)*BS+tl.arange(0,BS);c=tl.arange(0,BC)
 valid=(sp[:,None]<S)&(c[None,:]<C)
 x=tl.load(X+n*SN+sp[:,None]*SP+c[None,:],valid,other=0.).to(tl.float32)
 a=tl.load(T+(n*C+c)*2,c<C,other=0.);b=tl.load(T+(n*C+c)*2+1,c<C,other=0.)
 z=(x*a[None,:]+b[None,:]).to(tl.bfloat16)
 index=tl.where(c[None,:]<C,z.to(tl.uint16,bitcast=True).to(tl.int32),0)
 value=tl.load(L+index,cache_modifier=".ca")
 tl.store(Y+(n*S+sp[:,None])*CP+c[None,:],value,(sp[:,None]<S)&(c[None,:]<CP))
@torch.library.custom_op("first_letters_hann_fast::normalize",mutates_args=())
def apply(x:torch.Tensor,p:torch.Tensor,a:torch.Tensor,b:torch.Tensor,table:torch.Tensor,groups:int,eps:float,cp:int)->torch.Tensor:
 n,c,d,h,w=x.shape;s=d*h*w;parts=p.shape[1]
 assert x.stride(1)==1 and x.stride(2)==h*w*x.stride(4) and x.stride(3)==w*x.stride(4)
 coeff=torch.empty((n*c,2),device=x.device,dtype=torch.float32)
 out=torch.empty((n,cp,d,h,w),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
 _coeff[(n*groups,)](p,a,b,coeff,c,groups,parts,s*(c//groups),eps,triton.next_power_of_2(c//groups),triton.next_power_of_2(parts))
 bc=triton.next_power_of_2(cp);bs=min(256,16384//bc)
 _matrix[(triton.cdiv(s,bs),n)](x,coeff,table,out,c,cp,s,x.stride(0),x.stride(4),bs,bc,num_warps=4)
 return out
@apply.register_fake
def _(x,p,a,b,table,groups,eps,cp):return torch.empty((x.shape[0],cp,*x.shape[-3:]),device=x.device,dtype=torch.float8_e4m3fn,memory_format=torch.channels_last_3d)
@triton.jit
def _head(X,T,A,B,W,Bias,P,Y,C:tl.constexpr,G:tl.constexpr,D:tl.constexpr,H:tl.constexpr,WI:tl.constexpr,
 SN:tl.constexpr,SC:tl.constexpr,SD:tl.constexpr,SH:tl.constexpr,SW:tl.constexpr,BP:tl.constexpr):
 n=tl.program_id(1);p=tl.program_id(0)*BP+tl.arange(0,BP);d=tl.arange(0,16);c=tl.arange(0,64)
 g=tl.minimum(c//(C//G),G-1)
 mean=tl.load(T+(n*G+g)*2);inv=tl.load(T+(n*G+g)*2+1)
 a=tl.load(A+c,c<C,other=0.);b=tl.load(B+c,c<C,other=0.)
 v=tl.load(X+n*SN+d[:,None,None]*SD+(p[None,:,None]//WI)*SH+(p[None,:,None]%WI)*SW+c[None,None,:]*SC,
   (p[None,:,None]<H*WI)&(c[None,None,:]<C),other=0.).to(tl.float32)
 z=((v-mean[None,None,:])*inv[None,None,:]*a[None,None,:]+b[None,None,:]).to(tl.bfloat16).to(tl.float32)
 z=(z/(1.+tl.exp(-z))).to(tl.bfloat16).to(tl.float32)
 w=tl.load(W+c,c<C,other=0.).to(tl.float32)
 logits=(tl.sum(z*w[None,None,:],2)+tl.load(Bias).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
 dw=tl.load(P+d).to(tl.float32)
 out=tl.sum(logits*dw[:,None],0)
 tl.store(Y+n*H*WI+p,out,p<H*WI)


@torch.library.custom_op("first_letters_hann_fast::head",mutates_args=())
def head(x:torch.Tensor,p:torch.Tensor,a:torch.Tensor,b:torch.Tensor,w:torch.Tensor,bias:torch.Tensor,depth:torch.Tensor,groups:int,eps:float)->torch.Tensor:
 n,c,d,h,wi=x.shape;s=d*h*wi;parts=p.shape[1]
 stats=torch.empty((n*groups,2),device=x.device,dtype=torch.float32);out=torch.empty((n,1,h,wi),device=x.device,dtype=torch.float32)
 layout._gn_final[(n*groups,)](p,stats,parts,s*(c//groups),eps,triton.next_power_of_2(parts))
 _head[(triton.cdiv(h*wi,4),n)](x,stats,a,b,w,bias,depth,out,c,groups,d,h,wi,*x.stride(),4,num_warps=4)
 return out
@head.register_fake
def _(x,p,a,b,w,bias,depth,groups,eps):return torch.empty((x.shape[0],1,*x.shape[-2:]),device=x.device,dtype=torch.float32)

