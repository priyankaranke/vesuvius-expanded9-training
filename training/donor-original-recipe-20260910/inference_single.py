"""Reuse the accepted packed native inference for one unrotated target pass."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'donor-scroll-transfer-20260910'))
from packed_inference import PackedField, extract_packed
from optimized_inference import normalize, qualify_direction, selected_starts


@torch.inference_mode()
def infer_single(model, raw, support, check_current, field_id='w098-crop-01'):
    assert raw.dtype == np.uint8 and raw.shape == (17, *support.shape)
    starts = selected_starts(support)
    if not starts:
        raise RuntimeError('No supported target tiles')
    tiles = torch.empty((len(starts), 16, 128, 128), dtype=torch.uint8, device='cuda')
    extract_packed(raw[:16], starts, tiles)
    field = PackedField({'id': field_id}, starts, support, tiles)
    padded = np.pad(support, ((64, 128), (64, 128)))
    masks = np.stack([padded[y:y+128, x:x+128] for y, x in starts[:4]])
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        # Validation may supply an outer autocast context; keep the arithmetic
        # reference FP32 and let the accepted inference implementation set AMP.
        with torch.autocast('cuda', enabled=False):
            runtime, dtype, arithmetic = qualify_direction(
                model, model, normalize(tiles[:4], 'unetr'), masks, 64, torch.bfloat16)
            batch = 16 if dtype == torch.float32 else 64
            prediction, engine = field.infer(runtime, dtype, batch, check_current)
        engine.update(dtype=str(dtype), batch=batch, arithmetic=arithmetic,
                      depth_order='label-viewer expected', depth_reversed=False,
                      rotations_degrees=[0],
                      pipeline=f'Packed native uint8 tiles for {field_id}; output-footprint skipping; Hann stitching; one unrotated view')
        return prediction, engine
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
