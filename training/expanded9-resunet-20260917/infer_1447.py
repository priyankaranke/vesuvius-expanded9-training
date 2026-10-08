"""Final expanded9 checkpoint on 105 ROIs at native8.64 and resampled9.0 µm."""
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from roi_sampling import ROOT, CACHE, FAMILIES, SCALE, records, atomic, sha, to_native


def main():
    while True:
        result_path = ROOT/'training-result.json'; prepared_path = ROOT/'roi-preparation.json'
        if result_path.exists() and prepared_path.exists():
            result = json.loads(result_path.read_text()); prepared = json.loads(prepared_path.read_text())
            if result.get('status') == 'complete' and prepared.get('status') == 'complete': break
            if prepared.get('status') == 'failed': raise RuntimeError('ROI resampling preparation failed')
        atomic(ROOT/'inference-progress.json', dict(status='waiting_for_training_and_local_roi_inputs', updated_at=time.time()))
        time.sleep(30)
    assert result['global_step'] == 74160 and result['completed_epochs'] == 10
    rows = records(); assert set(prepared['completed']) == {r['row']['id'] for r in rows}
    checkpoint = Path(result['last_checkpoint']); checksum = sha(checkpoint)
    assert checksum == result['checkpoint_sha256']
    # Reuse the same shared-host GPU lock and explicit predecessor handoff contract.
    # This acquires only after the training process has released its lease.
    from train import acquire, release
    lease = acquire()
    try:
        import torch
        from augmentation import STUDY
        from small_unets import DeepResidualUNet
        sys.path.insert(0, str(ROOT.parent/'donor-original-recipe-20260910'))
        from full_winding_inference import infer_winding
        torch.set_num_threads(16); torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True; torch.set_float32_matmul_precision('high')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        assert saved['step'] == 74160 and saved['epoch'] == 10
        model = DeepResidualUNet(deeper=False).cuda().to(memory_format=torch.channels_last_3d)
        model.load_state_dict(saved['state_dict'], strict=True); model.eval(); del saved
        fn = torch.compile(model, dynamic=False)
        summary = dict(status='running', checkpoint_sha256=checksum, checkpoint_epoch=10,
                       total_rois=105, total_predictions=210, completed=[])
        def check_current():
            gate = json.loads((ROOT.parent/'.cache/vesuvius-gpu/donor-priority.json').read_text())
            assert gate.get('ownership_token') == lease[1] and gate.get('status') == 'running', 'GPU lease lost'
        for mode, family in FAMILIES.items():
            family_root = ROOT/'inference-1447/viewer-family'/family
            family_meta = dict(schema_version=1, id=family,
                               label='Expanded 9µm residual U-Net · final epoch 10 · '+('native 8.64µm' if mode == 'native864' else 'resampled 9.0µm'),
                               model_id='expanded9-resunet128-v2-scratch-20260917', source_round_id=ROOT.name,
                               palette='Google Turbo', source_sha256=checksum,
                               probability_encoding='uint16 probability /65535; fixed scale; no threshold or per-image normalization',
                               source_modes=dict(orientation='renderer_index_ascending', spacing_um=8.64 if mode == 'native864' else 9.0,
                                                 viewer_spacing_um=8.64, keybind=8 if mode == 'native864' else 9))
            if (family_root/'family.json').exists():
                assert json.loads((family_root/'family.json').read_text()) == family_meta
            atomic(family_root/'family.json', family_meta)
            for source in rows:
                check_current()
                row, c = source['row'], source['contract']; rid = row['id']; native = Path(source['prepared'])
                winding, crop = rid.split('-crop-'); target = family_root/winding/f'crop-{crop}.png'
                record_path = ROOT/'inference-1447'/mode/rid/'inference.json'
                if record_path.exists() and target.exists():
                    record = json.loads(record_path.read_text())
                    assert record['checkpoint_sha256'] == checksum and record['viewer_png_sha256'] == sha(target)
                else:
                    support = np.load(native/'model_support.npy', mmap_mode='r') != 0
                    if mode == 'native864':
                        raw = np.load(native/'model_stack_uint8.npy', mmap_mode='r')[7:23]
                        inference_support = support
                        source_z = list(range(7, 23))
                    else:
                        meta = json.loads((CACHE/rid/'ready.json').read_text())
                        assert meta['source_roi_key'] == c['roi_key']
                        raw = np.load(CACHE/rid/'stack.npy', mmap_mode='r')
                        inference_support = np.load(CACHE/rid/'support.npy', mmap_mode='r') != 0
                        source_z = meta['source_z']
                    def report(done, total):
                        atomic(ROOT/'inference-progress.json', dict(status='inference', mode=mode, roi=rid,
                               completed_predictions=len(summary['completed']), total_predictions=210,
                               tiles_done=done, tiles_total=total, updated_at=time.time()))
                    values, engine = infer_winding(fn, raw, inference_support, check_current, rid+'-'+mode, report)
                    if mode == 'resampled900': values = to_native(values, support)
                    x, y, w, h = c['render_xywh']; nx, ny, nw, nh = row['crop_xywh']
                    assert values.shape == (h, w) and np.isfinite(values).all()
                    display = np.zeros((nh, nw), np.uint16)
                    display[y-ny:y-ny+h, x-nx:x-nx+w] = np.rint(np.clip(values, 0, 1)*65535).astype(np.uint16)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temp = target.with_suffix('.tmp'); Image.fromarray(display).save(temp, format='PNG', compress_level=4); temp.replace(target)
                    engine['physical_offsets'] = [float(z-15) for z in source_z]
                    record = dict(roi_id=rid, mode=mode, family_id=family, checkpoint_sha256=checksum,
                                  checkpoint_epoch=10, viewer_png_sha256=sha(target), surface_pixels=int(support.sum()),
                                  coverage_fraction=1., coverage_basis='Positive Hann coverage of every required native/support interpolation pixel',
                                  native_roi_xywh=row['crop_xywh'], render_xywh=c['render_xywh'],
                                  parent_surface_sha256=c['parent_surface_sha256'], source_z_in_native_stack=source_z,
                                  input_spacing_um=8.64 if mode == 'native864' else 9.0, viewer_spacing_um=8.64,
                                  native_probability_mapping='identity' if mode == 'native864' else '(native_index+0.5)*8.64/9.0-0.5; bilinear then native support mask',
                                  **engine)
                    atomic(record_path, record)
                    del raw, support, inference_support, values, display
                    gc.collect(); torch.cuda.empty_cache()
                summary['completed'].append(record); atomic(ROOT/'inference-1447/inference.json', summary)
                print('ROI_COMPLETE', len(summary['completed']), 210, mode, rid, flush=True)
        summary['status'] = 'complete'; atomic(ROOT/'inference-1447/inference.json', summary)
        atomic(ROOT/'inference-progress.json', dict(status='complete', completed_predictions=210, total_predictions=210, updated_at=time.time()))
    finally:
        release(lease)


if __name__ == '__main__': main()
