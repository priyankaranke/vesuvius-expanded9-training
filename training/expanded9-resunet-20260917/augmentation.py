"""Exact scroll-shift-v2 formulas with one packed parameter transfer per batch."""
import math,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
STUDY=Path(__file__).resolve().parent.parent/'pherc1447-architecture-study-20260906'
sys.path.append(str(STUDY))
from scroll_augment import warp

def sample(n,rng,aug_rng):
 p={};meta={};a=aug_rng
 offsets=rng.integers(0,129,size=(n,2))
 p['gain']=rng.uniform(.8,1.2,(n,1,1,1,1));p['bias']=rng.uniform(-15,15,(n,1,1,1,1))
 meta['rotation']=int(rng.integers(4));meta['flip']=bool(rng.integers(2));meta['drop']=bool(rng.random()<.2)
 if meta['drop']:meta['drop_z']=int(rng.integers(16))
 spatial=a.random(n)<.5;angle=np.deg2rad(a.uniform(-8,8,n))*spatial;scales=1+(a.uniform(.9,1.1,(n,2))-1)*spatial[:,None];shear=a.uniform(-.05,.05,n)*spatial
 theta=np.zeros((n,2,2),np.float32);theta[:,0,0]=np.cos(angle)*scales[:,0];theta[:,0,1]=-np.sin(angle)*scales[:,1]+shear;theta[:,1,0]=np.sin(angle)*scales[:,0];theta[:,1,1]=np.cos(angle)*scales[:,1]
 p['theta']=theta;p['displacement']=a.uniform(-.8,.8,(n,2,3,3))*spatial[:,None,None,None]
 depth=a.random(n)<.5;p['pars']=np.stack([a.uniform(-1,1,n),a.uniform(-.4,.4,n),a.uniform(-.4,.4,n),a.uniform(-.1,.1,n)],axis=1)*depth[:,None]
 chosen=a.random(n)<.35;p['curvature']=a.uniform(-.6,.6,(n,1,3,3))*chosen[:,None,None,None]
 def selected(key,prob):p[key]=(a.random(n)<prob).reshape(n,1,1,1,1)
 p['gamma']=a.uniform(.85,1.18,n).reshape(n,1,1,1,1);selected('gamma_sel',.35)
 p['field']=a.normal(0,.05,(n,1,3,3));selected('field_sel',.3)
 meta['sigma']=float(a.uniform(.4,.9));selected('blur_sel',.25)
 meta['low']=max(2,round(128*float(a.uniform(.8,1.))));selected('low_sel',.2)
 selected('smooth_sel',.2);meta['smooth_strength']=float(a.uniform(.1,.3))
 meta['noise_seed']=int(a.integers(0,2**63-1))
 p['amplitude']=a.uniform(0,3,n).reshape(n,1,1,1,1);selected('noise_sel',.35)
 p['contrast_gain']=a.uniform(.8,1.2,(n,1,3,3));selected('contrast_sel',.35)
 p['depth_gain']=a.uniform(-.06,.06,(n,1,4));p['depth_bias']=a.uniform(-3,3,(n,1,4));selected('response_sel',.25)
 meta['major']=float(a.uniform(.6,1.1));meta['minor']=float(a.uniform(.3,.6));meta['angle']=float(a.uniform(0,math.pi))
 p['aniso_mix']=a.uniform(.25,.65,n).reshape(n,1,1,1,1);selected('aniso_sel',.25)
 layout={};parts=[];start=0
 for key,v in p.items():
  v=np.asarray(v,np.float32);layout[key]=(start,start+v.size,v.shape);parts.append(v.ravel());start+=v.size
 return offsets,np.concatenate(parts),layout,meta

def apply(raw,label,packed,layout,meta):
 p={k:packed[a:b].view(shape) for k,(a,b,shape) in layout.items()}
 raw=raw.permute(0,3,1,2)[:,None].float();label=label[:,None].float()/255
 raw=(raw*p['gain']+p['bias']).clamp_min_(0)
 raw,label=raw.rot90(meta['rotation'],[-2,-1]),label.rot90(meta['rotation'],[-2,-1])
 if meta['flip']:raw,label=raw.flip(-1),label.flip(-1)
 if meta['drop']:raw[:,:,meta['drop_z']]=raw.mean(2)
 displacement=F.interpolate(p['displacement'],size=(128,128),mode='bilinear',align_corners=False)
 curve=F.interpolate(p['curvature'],size=(128,128),mode='bilinear',align_corners=False)
 x,y=warp(raw,label,128,p['theta'],displacement,p['pars'],curve)
 gamma=1+(p['gamma']-1)*p['gamma_sel'];x=(x.clamp_min(0)/255).pow(gamma)*255
 field=F.interpolate(p['field'],size=(128,128),mode='bilinear',align_corners=False)[:,None];x=x*torch.exp(field*p['field_sel'])
 axis=torch.arange(-2,3,device=x.device,dtype=torch.float32);kernel=torch.exp(-axis.square()/(2*meta['sigma']**2));kernel=kernel/kernel.sum()
 flat=x.reshape(-1,1,128,128);blurred=F.conv2d(F.pad(flat,(2,2,0,0),mode='replicate'),kernel.view(1,1,1,5));blurred=F.conv2d(F.pad(blurred,(0,0,2,2),mode='replicate'),kernel.view(1,1,5,1)).reshape_as(x);x=x+(blurred-x)*p['blur_sel']
 reduced=F.interpolate(x[:,0],size=(meta['low'],meta['low']),mode='bilinear',align_corners=False,antialias=True);reduced=F.interpolate(reduced,size=(128,128),mode='bilinear',align_corners=False)[:,None];x=x+(reduced-x)*p['low_sel']
 smooth=F.avg_pool3d(x,(3,1,1),stride=1,padding=(1,0,0),count_include_pad=False);x=x+(smooth-x)*p['smooth_sel']*meta['smooth_strength']
 generator=torch.Generator(device=x.device).manual_seed(meta['noise_seed']);noise=torch.randn(x.shape,device=x.device,generator=generator);correlated=torch.randn((len(x),1,1,128,128),device=x.device,generator=generator)
 amplitude=p['amplitude']*p['noise_sel'];x=x+(noise+correlated)*(.5**.5)*amplitude
 # Unchanged appearance_v2 sequence, fed from the same NumPy draws.
 flat=x.reshape(-1,1,128,128);background=F.avg_pool2d(F.pad(flat,(4,4,0,0),mode='replicate'),(1,9),stride=1);background=F.avg_pool2d(F.pad(background,(0,0,4,4),mode='replicate'),(9,1),stride=1).reshape_as(x)
 gain=F.interpolate(p['contrast_gain'],size=(128,128),mode='bilinear',align_corners=False)[:,None];x=x+(x-background)*(gain-1)*p['contrast_sel']
 def depth_curve(key,bound):
  v=F.interpolate(p[key],size=16,mode='linear',align_corners=False);v=v-v.mean(-1,keepdim=True);return (v/(v.abs().amax(-1,keepdim=True)/bound).clamp_min(1))[:,:,:,None,None]
 x=x+(x*depth_curve('depth_gain',.06)+depth_curve('depth_bias',3.))*p['response_sel']
 axis=torch.arange(-3,4,device=x.device,dtype=torch.float32);yy,xx=torch.meshgrid(axis,axis,indexing='ij');u=xx*math.cos(meta['angle'])+yy*math.sin(meta['angle']);v=-xx*math.sin(meta['angle'])+yy*math.cos(meta['angle']);kernel=torch.exp(-.5*((u/meta['major']).square()+(v/meta['minor']).square()));kernel=kernel/kernel.sum()
 blurred=F.conv2d(F.pad(x.reshape(-1,1,128,128),(3,3,3,3),mode='replicate'),kernel[None,None]).reshape_as(x);x=x+(blurred-x)*p['aniso_mix']*p['aniso_sel']
 return x.clamp_min_(0).clamp_max_(200).mul_(1/255).contiguous(),y.contiguous()
