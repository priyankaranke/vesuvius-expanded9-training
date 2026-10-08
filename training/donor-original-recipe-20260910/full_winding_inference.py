"""The accepted native Hann pipeline with bounded normalized tile batches."""
import time
import numpy as np
import torch
from inference_single import PackedField, selected_starts


@torch.inference_mode()
def infer_winding(model, raw, support, check_current, field_id, report):
    assert raw.dtype == np.uint8 and raw.shape == (16, *support.shape)
    began = time.monotonic()
    starts = selected_starts(support)
    # This is the same reflection, unfold and coalesced gather as extract_packed.
    # Only the tile allocation and normalization lifetime are bounded here.
    volume = torch.as_tensor(np.pad(raw, ((0, 0), (64, 128), (64, 128)), mode='reflect'), device='cuda')
    windows = volume.unfold(1, 128, 64).unfold(2, 128, 64).permute(1, 2, 0, 3, 4)
    field = PackedField({'id': field_id}, starts, support, torch.empty(0, device='cuda'))
    sums = torch.zeros((field.sh, field.sw), device='cuda')
    coordinates = torch.as_tensor(np.asarray(starts) // 64, device='cuda')
    batch = 64
    for offset in range(0, len(starts), 1024):
        check_current()
        coords = coordinates[offset:offset + 1024]
        y, x = coords.unbind(1)
        tiles = windows[y, x]
        normalized = tiles[:, None].float().clamp_max_(200).div_(255).to(torch.bfloat16)
        del tiles
        for local in range(0, len(coords), batch):
            values = normalized[local:local + batch]
            n = len(values)
            if n < batch:
                values = torch.cat([values, values[-1:].expand(batch - n, *values.shape[1:])])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                probability = model(values).float().sigmoid()[:n, 0]
            index = offset + local
            ids = (field.bases[index:index + n] + field.offsets).flatten()
            sums.flatten().scatter_add_(0, ids, (probability * field.win).flatten())
        del normalized
        report(min(offset + len(coords), len(starts)), len(starts))
    means = sums[64:64 + field.h, 64:64 + field.w] / field.weights.clamp_min(1e-12)
    means.masked_fill_(~field.mask, 0)
    if not bool(torch.isfinite(means).all()):
        raise RuntimeError('Nonfinite full-winding prediction')
    return means.cpu().numpy(), dict(seconds=time.monotonic() - began, tiles=len(starts),
        patch=128, stride=64, core=96, views=1, rotations_degrees=[0], depth_reversed=False,
        physical_offsets=list(range(-8, 8)), dtype='torch.bfloat16', batch=batch,
        packing='One native uint8 volume; at most 1024 gathered/normalized tiles; native Hann scatter')
