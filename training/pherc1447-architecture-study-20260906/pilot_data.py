"""Source-only native inputs, with explicit measured context for spatial warps."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from s1_depth_order import validate_record
R=Path(__file__).resolve().parent
HOLDOUT='20231016151000'
from scroll_augment import DEPTH_PRESET_NAME,DEPTH_JITTER_NAME,DEPTH_PRESET_NAMES,preset


def measured_context(window,augmentation):
    if augmentation=='scroll-shift-v2' and window==128:return 224
    return (192 if window==128 else 352) if augmentation in ['scroll-shift-v1','scroll-shift-v2'] and window>=128 else 128


def select_depth_window(raw,starts):
    """Select contiguous measured planes, without interpolation or wraparound."""
    if raw.shape[2]!=20:raise ValueError('Measured depth jitter requires twenty real planes')
    indices=torch.as_tensor(starts,device=raw.device)[:,None]+torch.arange(16,device=raw.device)[None]
    return raw.gather(2,indices[:,None,:,None,None].expand(-1,1,-1,raw.shape[-2],raw.shape[-1]))


def reverse_depth(raw,choices):
    selected=torch.as_tensor(choices,device=raw.device,dtype=torch.bool)[:,None,None,None,None]
    return torch.where(selected,raw.flip(2),raw)


def native_crop(array,y,x,window,labels=False):
    """Canvas-edge handling matches full inference; central scoring stays fixed."""
    h,w=array.shape;top=max(0,-y);left=max(0,-x)
    bottom=max(0,y+window-h);right=max(0,x+window-w)
    crop=np.asarray(array[max(0,y):min(h,y+window),max(0,x):min(w,x+window)])
    if top or bottom or left or right:
        crop=np.pad(crop,((top,bottom),(left,right)),mode='constant' if labels else 'reflect')
    return crop


def load_training(require_complete=True,window=128,augmentation='legacy'):
    rows=sorted((R/'data').glob('*/data.json'))
    # Derived context caches have their own top-level data.json; they are
    # metadata for the audited segments, not additional source segments.
    rows=[p for p in rows if p.parent.name not in [HOLDOUT,'wide-context','depth-context']]
    wide=augmentation in ['scroll-shift-v1','scroll-shift-v2'] and window>=128
    cache=R/'data/wide-context' if wide else R/'data'
    split=json.loads((cache/'split.json' if wide else R/'data/clean-split.json').read_text())
    accepted={s['segment']:s for s in split['segments']}
    depth_context=None
    if augmentation in DEPTH_PRESET_NAMES:
        import hashlib
        depth_context=json.loads((R/'data/depth-context/data.json').read_text())
        if depth_context['base_split_sha256']!=hashlib.sha256((R/'data/clean-split.json').read_bytes()).hexdigest():
            raise ValueError('Depth context belongs to a different source split')
        depth_context={s['segment']:s for s in depth_context['segments']}
    if split['heldout']!=HOLDOUT or set(accepted)!={p.parent.name for p in rows}:
        raise ValueError('Training corpus does not match the completed spatial audit')
    xs=[];ys=[];pools=[];groups=[];offset=0
    for p in rows:
        validate_record(json.loads(p.read_text()))
        audit=accepted[p.parent.name];ids=np.asarray(audit['accepted_indices'],dtype=np.int64)
        if not len(ids):continue
        x=np.load(cache/p.parent.name/'x.npy');y=np.load(cache/p.parent.name/'y.npy')
        if len(x)!=audit['available'] or len(y)!=len(x):raise ValueError('Audited parent count changed')
        x=x[ids];y=y[ids]
        if depth_context is not None:
            entry=depth_context[p.parent.name]
            if entry['accepted_indices']!=audit['accepted_indices'] or entry['center_planes_in_model_order']!=json.loads(p.read_text())['planes_in_model_order']:
                raise ValueError('Depth parent IDs or orientation differ from original corpus')
            outer=np.load(R/'data/depth-context'/p.parent.name/'outer.npy',mmap_mode='r')[ids]
            if outer.shape!=(len(ids),4,256,256) or outer.dtype!=np.uint8:raise ValueError('Invalid measured outer planes')
            x=np.concatenate([outer[:,:2],x,outer[:,2:]],axis=1)
        pools.append(np.arange(offset,offset+len(x)));offset+=len(x)
        xs.append(x);ys.append(y);groups += [p.parent.name]*len(x)
    if offset!=split['retained_parents'] or len(pools)!=split['retained_segments']:
        raise ValueError('Spatially guarded training subset is incomplete')
    return dict(x=torch.as_tensor(np.concatenate(xs),device='cuda'),
                y=torch.as_tensor(np.concatenate(ys),device='cuda'),pools=pools,groups=groups,split=split,
                window=window,augmentation=augmentation,context_origin=(split['parent_size']-256)//2 if wide else 0,
                augmentation_rng=np.random.default_rng(2026090719),
                depth_rng=np.random.default_rng(2026090821) if depth_context is not None else None)


def batch(data,rng,n=64,augment=True):
    window=data.get('window',128);fetch=measured_context(window,data.get('augmentation','legacy'));halo=(fetch-window)//2
    device=data['x'].device
    ids=np.array([rng.choice(data['pools'][i]) for i in rng.integers(len(data['pools']),size=n)])
    # Every arm shares the original 128px measured-context centers. Networks
    # receive native central 64/96px crops; the remaining context supports
    # bounded warps. Original crop RNG draws and 128px behavior are unchanged.
    offsets=rng.integers(0,129,size=(n,2)) if augment else np.full((n,2),64)
    offsets=offsets+data.get('context_origin',0)+(128-fetch)//2
    ids=torch.as_tensor(ids,device=device)
    oy=torch.as_tensor(offsets[:,0],device=device)[:,None,None]
    ox=torch.as_tensor(offsets[:,1],device=device)[:,None,None]
    yy=oy+torch.arange(fetch,device=device)[None,:,None]
    xx=ox+torch.arange(fetch,device=device)[None,None,:]
    raw=data['x'].permute(0,2,3,1)[ids[:,None,None],yy,xx].permute(0,3,1,2)[:,None].float()
    y=data['y'][ids[:,None,None],yy,xx][:,None].float()/255
    depth_aug=data.get('augmentation') in DEPTH_PRESET_NAMES
    if depth_aug:
        starts=data['depth_rng'].integers(0,5,n) if augment else np.full(n,2)
        raw=select_depth_window(raw,starts)
    if augment:
        gain=torch.as_tensor(rng.uniform(.8,1.2,(n,1,1,1,1)),device=device,dtype=torch.float32)
        bias=torch.as_tensor(rng.uniform(-15,15,(n,1,1,1,1)),device=device,dtype=torch.float32)
        raw=(raw*gain+bias).clamp_min_(0)
        rot=int(rng.integers(4));flip=bool(rng.integers(2))
        raw=raw.rot90(rot,[-2,-1]);y=y.rot90(rot,[-2,-1])
        if flip:raw=raw.flip(-1);y=y.flip(-1)
        # Depth dropout is explicitly a regularizer, not a speed substitution.
        if rng.random()<.2:
            z=int(rng.integers(16));raw[:,:,z]=raw.mean(2)
    if augment and data.get('augmentation','legacy') in ['scroll-shift-v1','scroll-shift-v2',*DEPTH_PRESET_NAMES]:
        from scroll_augment import augment as scroll_shift
        raw,y=scroll_shift(raw,y,window,data['augmentation_rng'],data['augmentation'])
    elif halo:
        raw=raw[...,halo:halo+window,halo:halo+window];y=y[...,halo:halo+window,halo:halo+window]
    if augment and depth_aug:
        # Consume the same draw even when reversal is disabled, retaining
        # the combined arm's exact future window-jitter RNG sequence.
        probability=preset(data['augmentation'])['depth_window']['z_reverse_probability']
        raw=reverse_depth(raw,data['depth_rng'].random(n)<probability)
    return raw.clamp_max_(200).mul_(1/255).contiguous(),y.contiguous()


def loss_fn(z,y):
    margin=z.shape[-1]//8
    z=z[...,margin:-margin,margin:-margin].float();y=y[...,margin:-margin,margin:-margin]
    bce=F.binary_cross_entropy_with_logits(z,y)
    p=z.sigmoid();axes=tuple(range(1,p.ndim))
    # Per-example reduction keeps the loss definition invariant when a large
    # architecture needs gradient accumulation over smaller microbatches.
    dice=(1-(2*(p*y).sum(axes)+1)/(p.sum(axes)+y.sum(axes)+1)).mean()
    return (bce+dice)/2


def load_validation(window=128,metric_core=None):
    d=R/'data'/HOLDOUT;row=json.loads((d/'data.json').read_text());validate_record(row)
    mask=np.load(d/'mask.npy',mmap_mode='r');label=np.load(d/'label.npy',mmap_mode='r')
    # Uniform physical-area sample of nonoverlapping cores, including blank
    # regions. Selection never uses ink labels or any model predictions.
    coords=[]
    for y in range(0,mask.shape[0]-127,128):
        for x in range(0,mask.shape[1]-127,128):
            if mask[y:y+128,x:x+128].all():coords.append((y,x))
    rng=np.random.default_rng(2026090611)
    coords=np.array(coords)[rng.permutation(len(coords))[:1024]]
    volume=[np.load(d/f'plane-{z:02d}.npy',mmap_mode='r') for z in row['planes_in_model_order']]
    offset=(128-window)//2
    xs=np.stack([np.stack([native_crop(a,y+offset,x+offset,window) for a in volume]) for y,x in coords])
    ys=np.stack([native_crop(label,y+offset,x+offset,window,labels=True) for y,x in coords])
    # Keep the original 128px anchor coordinates. All new arms score the
    # same central 32px cores at anchor+[48:80], regardless of input window.
    return dict(x=torch.as_tensor(xs,device='cuda'),y=ys,coords=coords,window=window,
                metric_core=metric_core if metric_core is not None else 64 if window==128 else 32)


@torch.inference_mode()
def evaluate(model,data,dtype,bs):
    from sklearn.metrics import average_precision_score,roc_auc_score
    model.eval();parts=[];core=data.get('metric_core',64);offset=(data.get('window',128)-core)//2
    for i in range(0,len(data['x']),bs):
        x=data['x'][i:i+bs,None].float().clamp_max_(200)/255;n=len(x)
        if n<bs:x=torch.cat([x,x[-1:].expand(bs-n,*x.shape[1:])])
        with torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):p=model(x).float().sigmoid()[:n]
        parts.append(p[:,0,offset:offset+core,offset:offset+core].cpu().numpy())
    p=np.concatenate(parts);y=data['y'][:,offset:offset+core,offset:offset+core]>=128
    groups=[]
    for j in range(8):
        take=(data['coords'][:,0]*8//15024)==j
        if take.any() and len(np.unique(y[take]))==2:groups.append(float(average_precision_score(y[take].ravel(),p[take].ravel())))
    return dict(ap=float(average_precision_score(y.ravel(),p.ravel())),
                auc=float(roc_auc_score(y.ravel(),p.ravel())),spatial_band_ap=groups,
                pixels=int(y.size),ink_pixels=int(y.sum()),metric_core=core,input_window=data.get('window',128)),p
