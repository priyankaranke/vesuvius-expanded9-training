"""Pack exact native tiles once; reuse them across all four source models.

The approved-output footprint comes directly from the published optimized
First Letters implementation. Padding, planes, normalization and central96
Hann blending retain the accepted contract, with one unrotated pass.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'first-letters-ten-20260909/inference'))
from optimized_inference import selected_starts
from inference_contract import TARGET_INFERENCE

PATCH, STRIDE, HALO, MARGIN, CORE = 128, 64, 64, 16, 96


def extract_packed(raw, starts, destination):
    """One coalesced gather replaces thousands of Python slice/stack calls."""
    h,w = raw.shape[-2:]
    volume = torch.as_tensor(np.pad(raw, ((0,0),(HALO,HALO+STRIDE),(HALO,HALO+STRIDE)),mode='reflect'),device=destination.device)
    windows = volume.unfold(1,PATCH,STRIDE).unfold(2,PATCH,STRIDE).permute(1,2,0,3,4)
    coords = torch.as_tensor(np.asarray(starts)//STRIDE,device=destination.device)
    # Bound temporary gather memory while retaining a single dense allocation.
    for start in range(0,len(starts),512):
        y,x = coords[start:start+512].unbind(1)
        destination[start:start+len(y)].copy_(windows[y,x])


class PackedField:
    def __init__(self, field, starts, support, tiles):
        self.field, self.starts, self.tiles = field, starts, tiles
        self.h,self.w = support.shape
        self.sh,self.sw = self.h+PATCH+STRIDE,self.w+PATCH+STRIDE
        self.mask = torch.as_tensor(support,device=tiles.device)
        win = np.zeros(PATCH,np.float32)
        win[MARGIN:MARGIN+CORE] = np.hanning(CORE)
        self.win = torch.as_tensor(win[:,None]*win[None,:],device=tiles.device)
        self.offsets = (torch.arange(PATCH,device=tiles.device)[:,None]*self.sw+torch.arange(PATCH,device=tiles.device)[None,:]).reshape(1,-1)
        self.bases = torch.as_tensor([y*self.sw+x for y,x in starts],device=tiles.device)[:,None]
        weights = torch.zeros((self.sh,self.sw),device=tiles.device)
        for start in range(0,len(starts),128):
            bases = self.bases[start:start+128]
            weights.flatten().scatter_add_(0,(bases+self.offsets).flatten(),self.win.expand(len(bases),-1,-1).flatten())
        self.weights = weights[HALO:HALO+self.h,HALO:HALO+self.w].contiguous()
        if not bool((self.weights[self.mask]>0).all()):
            raise RuntimeError('Incomplete native supported coverage')

    @torch.inference_mode()
    def infer(self, model, dtype, batch_size, check_current):
        check_current()
        began=time.monotonic()
        # The unchanged network starts with Conv3d. This is the exact FP32
        # clamp/divide followed by its autocast conversion, prepared once.
        normalized=self.tiles[:,None].float().clamp_max_(200).div_(255).to(dtype)
        sums=torch.zeros((self.sh,self.sw),device=self.tiles.device)
        for start in range(0,len(self.starts),batch_size):
            if start%(batch_size*16)==0:check_current()
            x=normalized[start:start+batch_size];n=len(x)
            if n<batch_size:x=torch.cat([x,x[-1:].expand(batch_size-n,*x.shape[1:])])
            with torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):
                p=model(x).float().sigmoid()[:n,0]
            ids=(self.bases[start:start+n]+self.offsets).flatten()
            sums.flatten().scatter_add_(0,ids,(p*self.win).flatten())
        means=sums[HALO:HALO+self.h,HALO:HALO+self.w]/self.weights.clamp_min(1e-12)
        print('PACKED_VIEW',self.field['id'],0,len(self.starts),flush=True)
        means.masked_fill_(~self.mask,0)
        if not bool(torch.isfinite(means).all()):raise RuntimeError('Nonfinite packed inference')
        return means.cpu().numpy(), dict(seconds=time.monotonic()-began,approved_tiles=len(self.starts),
            patch=PATCH,stride=STRIDE,core=CORE,views=1,planes=list(range(-8,8)),target_inference=TARGET_INFERENCE,
            pipeline='Single contiguous uint8 tile arena shared across all20 ROIs and four models; exact published output-footprint skipping; normalized inputs and Hann weights reused')


@torch.inference_mode()
def pack_targets(read_target,check_current):
    fields=json.loads((ROOT/'fields.json').read_text())
    plans=[];total=0
    base=ROOT.parent/'pherc1447-ink-expansion-20260906/data'
    for field in fields:
        mask=np.asarray(Image.open(base/field['id']/'surface_mask.png'))>0
        starts=selected_starts(mask)
        plans.append((field,starts,mask,total));total+=len(starts)
    bytes_needed=total*16*PATCH*PATCH
    free,total_bytes=torch.cuda.mem_get_info()
    if bytes_needed+24e9>free:
        raise RuntimeError(f'Packed target arena requires {bytes_needed/1e9:.2f}GB plus24GB inference headroom, only {free/1e9:.2f}GB free')
    began=time.monotonic()
    arena=torch.empty((total,16,PATCH,PATCH),dtype=torch.uint8,device='cuda')
    packed={}
    for field,starts,mask,offset in plans:
        check_current()
        raw,support=read_target(field)
        if not np.array_equal(mask,support):raise RuntimeError('Target support changed during packing')
        tiles=arena[offset:offset+len(starts)]
        extract_packed(raw,starts,tiles)
        packed[field['id']]=PackedField(field,starts,support,tiles)
        del raw,support
        print('PACKED_FIELD',field['id'],len(starts),flush=True)
    torch.cuda.synchronize()
    return packed,dict(tiles=total,arena_bytes=bytes_needed,fields=len(fields),
                       seconds=time.monotonic()-began,shared_models=4,storage_dtype='uint8')
