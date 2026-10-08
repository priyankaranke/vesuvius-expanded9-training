"""GPU-resident native-grid inference, with exact depth reversal and ROI support.

Adapted from the published S1 infer_study.py algorithm. Model weights, architecture
and preprocessing are separate inputs; no training or checkpoint substitution.
"""
from __future__ import annotations

import numpy as np
import torch

PATCH, STRIDE, HALO, MARGIN, CORE = 128, 64, 64, 16, 96


def selected_starts(support):
    h, w = support.shape
    # The nonzero Hann footprint is exactly [17,111), after the 64px halo.
    return [(y, x) for y in range(0, h + STRIDE, STRIDE)
            for x in range(0, w + STRIDE, STRIDE)
            if support[max(0, y - HALO + MARGIN + 1):min(h, y - HALO + MARGIN + CORE - 1),
                       max(0, x - HALO + MARGIN + 1):min(w, x - HALO + MARGIN + CORE - 1)].any()]


def _percentile(values, counts, percentile):
    order = values.argsort(dim=1, stable=True)
    values, counts = values.gather(1, order), counts.gather(1, order)
    cdf = counts.cumsum(1).contiguous()
    rank = (cdf[:, -1].double() - 1) * percentile
    lower, upper = rank.floor(), rank.ceil()
    li = torch.searchsorted(cdf, lower[:, None].contiguous(), right=True)
    ui = torch.searchsorted(cdf, upper[:, None].contiguous(), right=True)
    lv, uv = values.gather(1, li)[:, 0], values.gather(1, ui)[:, 0]
    return lv + (uv - lv) * (rank - lower)


def robust_statistics(raw):
    """Exact weighted-linear uint8 histogram quantiles for official robust_mad.

    Percentiles cover the complete 17x128x128 tile, independently per tile.
    Fallback uses pre-clip population standard deviation, then half span, then 1.
    """
    n = len(raw)
    counts = torch.zeros((n, 256), device=raw.device, dtype=torch.int64)
    flattened = raw.reshape(n, -1).long()
    counts.scatter_add_(1, flattened, torch.ones_like(flattened))
    values = torch.arange(256, device=raw.device, dtype=torch.float64)[None].expand(n, -1)
    lo, hi = _percentile(values, counts, .01), _percentile(values, counts, .99)
    clipped = torch.maximum(torch.minimum(values, hi[:, None]), lo[:, None]).float().double()
    median = _percentile(clipped, counts, .5)
    deviations = (clipped - median.float().double()[:, None]).abs().float().double()
    mad = _percentile(deviations, counts, .5)
    scale = 1.4826 * mad
    total = counts.sum(1)
    mean = (counts * values).sum(1) / total
    std = ((counts * (values - mean[:, None]).square()).sum(1) / total).sqrt()
    fallback = torch.where(std >= 1e-6, std, torch.where((hi - lo) / 2 >= 1e-6, (hi - lo) / 2, 1.))
    scale = torch.where(torch.isfinite(scale) & (scale >= 1e-6), scale, fallback)
    return torch.stack([lo, hi, median, scale], 1).float()


def normalize(raw, kind, stats=None, reverse=False):
    if kind == 'unetr':
        # Select first, reverse second: reversal must not change the physical band.
        x = raw[:, :16].float().clamp_max_(200).div_(255)
    elif kind == 'ink9':
        if raw.shape[1] != 17:
            raise ValueError('Official ink_9um requires seventeen measured planes')
        if stats is None:
            stats = robust_statistics(raw)
        lo, hi, median, scale = [stats[:, i, None, None, None] for i in range(4)]
        x = ((raw.float().clamp(lo, hi) - median) / scale).nan_to_num_()
    else:
        raise ValueError(kind)
    if reverse:
        x = x.flip(1)
    return x[:, None]


def extract(volume, starts):
    return torch.stack([volume[:, y:y + PATCH, x:x + PATCH] for y, x in starts])


@torch.inference_mode()
def qualify_direction(eager, candidate, x, approved_masks, batch_size, starting_dtype):
    """One approved-input arithmetic check for the known inverse AMP risk.

    This is not a timing sweep. A failing dtype falls back BF16 -> FP16 -> FP32.
    The exact model input and orientation are retained in every comparison.
    """
    n = len(x)
    sample_x = x
    old_matmul, old_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Keep the strict reference at the actual four-tile sample size. Padding a
    # FP32 UNetR reference to the qualified BF16 batch would waste memory/OOM.
    reference = eager(sample_x.float()).float().sigmoid()[:n, 0]
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_matmul, old_cudnn
    masks = torch.as_tensor(approved_masks, device=x.device)
    if not torch.isfinite(reference[masks]).all():
        raise RuntimeError('Strict FP32 reference is nonfinite on approved output pixels')
    attempts = []
    candidates = [starting_dtype]
    if starting_dtype == torch.bfloat16:
        candidates.append(torch.float16)
    candidates.append(torch.float32)
    for dtype in dict.fromkeys(candidates):
        runtime = eager if dtype == torch.float32 else candidate
        candidate_x = sample_x
        if dtype != torch.float32 and n < batch_size:
            candidate_x = torch.cat([sample_x, sample_x[-1:].expand(batch_size - n, *sample_x.shape[1:])])
        if dtype == torch.float32:
            # Strict fallback is also strict for the complete production map.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
            q = runtime(candidate_x).float().sigmoid()[:n, 0]
        delta = (q - reference).abs()[masks]
        finite = bool(torch.isfinite(delta).all())
        row = dict(dtype=str(dtype), finite=finite)
        if finite:
            row.update(maximum=float(delta.max()), mean=float(delta.mean()),
                       p99=float(torch.quantile(delta, .99)))
        row['accepted'] = finite and row['maximum'] <= .04 and row['mean'] <= .005 and row['p99'] <= .02
        attempts.append(row)
        if row['accepted']:
            return runtime, dtype, attempts
    raise RuntimeError('No arithmetic mode met the approved-input bounds: ' + str(attempts))


@torch.inference_mode()
def infer(eager, model, raw, support, kind, reverse, batch_size=128,
          dtype=torch.bfloat16, check_current=lambda: None):
    """Same four-view, native Hann normalization and GPU scatter-add as S1.

    Tiles with no approved nonzero-weight output are skipped. Raw real CT context
    around an approved output remains unchanged. Only approved output is returned.
    """
    h, w = support.shape
    if raw.shape != (17, h, w) or raw.dtype != np.uint8:
        raise ValueError('Expected prepared native seventeen-plane uint8 canvas')
    check_current()
    starts = selected_starts(support)
    if not starts:
        raise RuntimeError('No approved inference tiles')
    volume = torch.as_tensor(np.pad(raw, ((0, 0), (HALO, HALO + STRIDE),
                                           (HALO, HALO + STRIDE)), mode='reflect'), device='cuda')
    statistics = None
    if kind == 'ink9':
        statistics = torch.empty((len(starts), 4), device='cuda')
        for start in range(0, len(starts), batch_size):
            chunk = starts[start:start + batch_size]
            statistics[start:start + len(chunk)] = robust_statistics(extract(volume, chunk))
        # Compare actual first approved tile normalization to the retained
        # official function; this resolves a concrete preprocessing substitution.
        from vesuvius.image_proc.intensity.normalization import normalize_robust
        first_raw = extract(volume, starts[:1])
        expected = normalize_robust(first_raw[0].cpu().numpy().copy())
        actual = normalize(first_raw, kind, statistics[:1])[0, 0].cpu().numpy()
        if not np.allclose(actual, expected, atol=2e-5, rtol=2e-5):
            raise RuntimeError('GPU robust normalization differs from official ink_9um')
    sample = starts[:min(4, len(starts))]
    approved_padded = np.pad(support, ((HALO, HALO + STRIDE), (HALO, HALO + STRIDE)))
    sample_masks = np.stack([approved_padded[y:y + PATCH, x:x + PATCH] for y, x in sample])
    qualified_input = normalize(extract(volume, sample), kind,
                                None if statistics is None else statistics[:len(sample)], reverse).contiguous()
    model, dtype, arithmetic = qualify_direction(eager, model, qualified_input, sample_masks, batch_size, dtype)
    if dtype == torch.float32:
        batch_size = min(batch_size, 16)
    del qualified_input, sample_masks, approved_padded
    print('ARITHMETIC', kind, 'reverse' if reverse else 'forward', arithmetic, flush=True)
    win = np.zeros(PATCH, np.float32)
    win[MARGIN:MARGIN + CORE] = np.hanning(CORE)
    win = torch.as_tensor(win[:, None] * win[None, :], device='cuda')
    sh, sw = h + PATCH + STRIDE, w + PATCH + STRIDE
    offsets = (torch.arange(PATCH, device='cuda')[:, None] * sw + torch.arange(PATCH, device='cuda')[None, :]).reshape(1, -1)
    means = torch.zeros((h, w), device='cuda')
    weights = torch.zeros((sh, sw), device='cuda')
    mask = torch.as_tensor(support, device='cuda')
    for rotation in range(4):
        check_current()
        sums = torch.zeros((sh, sw), device='cuda')
        for start in range(0, len(starts), batch_size):
            if start % (batch_size * 16) == 0:
                check_current()
            coords = starts[start:start + batch_size]
            n = len(coords)
            stats = None if statistics is None else statistics[start:start + n]
            x = normalize(extract(volume, coords), kind, stats, reverse)
            x = x.rot90(rotation, [-2, -1]).contiguous()
            if n < batch_size:
                x = torch.cat([x, x[-1:].expand(batch_size - n, *x.shape[1:])])
            with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                probs = model(x).float().sigmoid()[:n].rot90(-rotation, [-2, -1])[:, 0]
            if not bool(torch.isfinite(probs).all()):
                raise RuntimeError('Nonfinite production output; restart this direction in strict FP32')
            bases = torch.tensor([y * sw + x for y, x in coords], device='cuda')[:, None]
            ids = (bases + offsets).flatten()
            sums.flatten().scatter_add_(0, ids, (probs * win).flatten())
            if rotation == 0:
                weights.flatten().scatter_add_(0, ids, win.expand(n, -1, -1).flatten())
        selected_weights = weights[HALO:HALO + h, HALO:HALO + w]
        if rotation == 0 and not bool((selected_weights[mask] > 0).all()):
            raise RuntimeError('Incomplete coverage of approved output pixels')
        q = sums[HALO:HALO + h, HALO:HALO + w] / selected_weights.clamp_min(1e-12)
        # Normalize each view before averaging, matching the published S1 path.
        means.add_(q, alpha=.25)
        del sums, q
        print('VIEW', kind, 'reverse' if reverse else 'forward', rotation,
              'approved_tiles', len(starts), flush=True)
    means.masked_fill_(~mask, 0)
    if not bool(torch.isfinite(means).all()):
        raise RuntimeError('Nonfinite final probability map')
    check_current()
    return means.cpu().numpy(), dict(dtype=str(dtype), arithmetic=arithmetic,
        patch=PATCH, stride=STRIDE, core=CORE, margin=MARGIN, views=4, batch=batch_size,
        padding='reflect', approved_tiles=len(starts), pipeline='GPU-resident CT, tile extraction, rotations, Hann scatter-add; final map transfer')
