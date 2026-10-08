"""PHerc1447 native inputs and center-preserving 8.64 -> 9.0 µm resampling."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.ndimage import affine_transform, map_coordinates

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'pherc1447-firstletters-i3d-roi-20260915'
PACKAGE = BASE / 'label-source-20260916-r00/segments'
SOURCE_UM, TARGET_UM = 8.64, 9.0
SCALE = TARGET_UM / SOURCE_UM
CACHE = ROOT / 'roi-inputs-9um'
FAMILIES = {
    'native864': 'expanded9-resunet128-v2-final-native864-s64-hann',
    'resampled900': 'expanded9-resunet128-v2-final-resampled900-s64-hann',
}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def records():
    sys.path.insert(0, str(BASE / 'training-code/src'))
    from pherc1447_i3d.scratch_contract import ROI_FORMAT, require_native_sampling
    rows = json.loads((PACKAGE / 'MANIFEST.json').read_text())['segments']
    assert len(rows) == 105, 'Frozen ROI inventory changed'
    available = {}
    for p in (BASE / 'inputs').glob('*/prepare-state.json'):
        state = json.loads(p.read_text()); c = state.get('contract', {})
        if state.get('status') == 'complete' and c.get('format') == ROI_FORMAT:
            available.setdefault(c['segment_id'], []).append((p.parent, c))
    out = []
    for row in rows:
        geo = json.loads((PACKAGE / row['id'] / 'VC3D_PROVENANCE.json').read_text())
        candidates = [(p, c) for p, c in available.get(row['id'], []) if
                      c.get('parent_surface_sha256') == geo['source_normalized_files_sha256'] and
                      c.get('physical_mask_sha256') == row['physical_mask']['sha256'] and
                      c.get('native_roi_xywh') == row['crop_xywh']]
        assert len(candidates) == 1, (row['id'], 'native source missing/ambiguous')
        p, c = candidates[0]; require_native_sampling(c)
        out.append(dict(row=row, prepared=str(p), contract=c))
    priority = ['w056-crop-01', 'w059-crop-01', 'w098-crop-01', 'w014-crop-01']
    return sorted(out, key=lambda r: (priority.index(r['row']['id']) if r['row']['id'] in priority else len(priority), r['row']['id']))


def target_shape(shape, scale=SCALE):
    return tuple(math.ceil(n / scale) for n in shape)


def resample_stack(stack, output, scale=SCALE, block=256):
    """Keep the native 16-plane midpoint (source index 14.5), without reversal."""
    assert stack.dtype == np.uint8 and stack.ndim == 3 and stack.shape[0] == 30
    h, w = target_shape(stack.shape[-2:], scale)
    assert output.shape == (16, h, w) and output.dtype == np.uint8
    matrix = np.diag([scale, scale, scale])
    xy_offset = (scale - 1) / 2
    for z in range(16):
        source_z = 14.5 + (z - 7.5) * scale
        assert 0 <= source_z <= 29, 'Depth support must be measured, not extrapolated'
        for y in range(0, h, block):
            value = affine_transform(stack, matrix, offset=(source_z, y * scale + xy_offset, xy_offset),
                                     output_shape=(1, min(block, h-y), w), output=np.float32,
                                     order=1, mode='nearest', prefilter=False)[0]
            output[z, y:y+len(value)] = np.rint(value).clip(0, 255).astype(np.uint8)


def required_support(native, scale=SCALE, block=256):
    """Mark every target-grid neighbor needed to interpolate native support pixels."""
    h, w = native.shape; oh, ow = target_shape(native.shape, scale)
    out = np.zeros((oh, ow), bool)
    for y in range(0, h, block):
        yy, xx = np.nonzero(native[y:y+block]); yy += y
        ty, tx = (yy + .5) / scale - .5, (xx + .5) / scale - .5
        iy, ix = np.floor(ty).astype(np.int64), np.floor(tx).astype(np.int64)
        for dy in (0, 1):
            for dx in (0, 1):
                out[np.clip(iy+dy, 0, oh-1), np.clip(ix+dx, 0, ow-1)] = True
    return out


def to_native(values, native_support, scale=SCALE, block=256):
    assert values.shape == target_shape(native_support.shape, scale)
    h, w = native_support.shape; out = np.zeros((h, w), np.float32)
    xx = (np.arange(w, dtype=np.float64) + .5) / scale - .5
    for y in range(0, h, block):
        yy = (np.arange(y, min(h, y+block), dtype=np.float64) + .5) / scale - .5
        coords = np.meshgrid(yy, xx, indexing='ij')
        out[y:y+len(yy)] = map_coordinates(values, coords, order=1, mode='nearest', prefilter=False)
    out[~native_support] = 0
    assert np.isfinite(out).all()
    return out


def prepare_one(record):
    rid = record['row']['id']; source = Path(record['prepared']); c = record['contract']
    folder = CACHE / rid; folder.mkdir(parents=True, exist_ok=True)
    meta = dict(roi_id=rid, source_roi_key=c['roi_key'], source_spacing_um=SOURCE_UM,
                target_spacing_um=TARGET_UM, native_shape_hw=c['model_shape_zyx'][1:],
                shape_zyx=[16, *target_shape(c['model_shape_zyx'][1:])],
                source_z=[14.5+(z-7.5)*SCALE for z in range(16)],
                xy_mapping='source_index=(target_index+0.5)*9.0/8.64-0.5',
                interpolation='trilinear, float32 then round/clamp to uint8; measured depth only',
                support='All target interpolation neighbors of native physical support',
                depth_order='renderer_index_ascending', status='complete')
    if (folder/'ready.json').exists():
        assert json.loads((folder/'ready.json').read_text()) == meta
        assert np.load(folder/'stack.npy', mmap_mode='r').shape == tuple(meta['shape_zyx'])
        assert np.load(folder/'support.npy', mmap_mode='r').shape == tuple(meta['shape_zyx'][1:])
        return rid
    stack = np.load(source/'model_stack_uint8.npy', mmap_mode='r')
    support = np.load(source/'model_support.npy', mmap_mode='r') != 0
    assert stack.shape == tuple(c['model_shape_zyx']) and support.shape == stack.shape[1:]
    out = np.lib.format.open_memmap(folder/'stack.tmp.npy', mode='w+', dtype=np.uint8, shape=tuple(meta['shape_zyx']))
    resample_stack(stack, out); out.flush(); del out
    (folder/'stack.tmp.npy').replace(folder/'stack.npy')
    np.save(folder/'support.npy', required_support(support))
    atomic(folder/'ready.json', meta)
    return rid


def main():
    p = argparse.ArgumentParser(); p.add_argument('--workers', type=int, default=16); a = p.parse_args()
    assert 1 <= a.workers <= 16
    rows = records(); completed = []; failed = []
    available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))) * 1024
    assert available - a.workers * 3 * 2**30 >= 128 * 2**30, 'Insufficient RAM reserve'
    needed = sum(17 * math.prod(target_shape(r['contract']['model_shape_zyx'][1:])) for r in rows)
    assert shutil.disk_usage(ROOT).free - needed >= 80 * 2**30, 'Insufficient disk reserve'
    def status():
        atomic(ROOT/'roi-preparation.json', dict(status='running', total=len(rows), completed=completed,
                                               failures=failed, target_spacing_um=TARGET_UM, updated_at=time.time()))
    status()
    with cf.ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(prepare_one, r): r['row']['id'] for r in rows}
        for f in cf.as_completed(jobs):
            try: completed.append(f.result()); print('PREPARED', len(completed), len(rows), jobs[f], flush=True)
            except Exception as e: failed.append(dict(roi=jobs[f], error=repr(e))); print('FAILED', jobs[f], repr(e), flush=True)
            status()
    doc = json.loads((ROOT/'roi-preparation.json').read_text())
    doc['status'] = 'failed' if failed else 'complete'; atomic(ROOT/'roi-preparation.json', doc)
    if failed: raise SystemExit(1)


if __name__ == '__main__': main()
