"""Rerun the submitted Expanded9 recipe using the pinned optimized engine."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','8')
from pathlib import Path
import argparse, json, shutil, sys
import numpy as np
import tifffile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--retrained',action='store_true',help='Use new scratch-trained weights; do not certify the original submission')
    p.add_argument('--checkpoint-sha256',help='Required explicit SHA256 for --retrained weights')
    a=p.parse_args();data=a.data.resolve();out=a.output.resolve()
    if a.retrained and (a.checkpoint is None or not a.checkpoint_sha256):
        p.error('--retrained requires --checkpoint and --checkpoint-sha256')
    if a.checkpoint_sha256 and not a.retrained:
        p.error('Custom weight hashes require --retrained; the submitted model remains pinned')
    if out.exists():raise SystemExit('Use a new output directory; the saved submission is never overwritten')
    root=Path(__file__).resolve().parent
    sys.path.insert(0,str(root/'submission/first-letters-inference'))
    from first_letters_inference.lease import acquire
    from first_letters_inference.engine import Engine
    from first_letters_inference.input import orient_stack
    from first_letters_inference.weights import SPECS
    from huggingface_hub import hf_hub_download
    import torch
    torch.set_num_threads(8)
    if a.checkpoint is None:
        a.checkpoint=Path(hf_hub_download('paranke/vesuvius-expanded9-resunet','model.safetensors',revision='82c1384eac36be4918e2775e288d629bcde59629'))
    raw=np.stack([tifffile.imread(data/'rendered-31'/f'{i:02}.tif') for i in range(7,24)])
    assert raw.dtype==np.uint8 and raw.shape==(17,5560,2540)
    volume=orient_stack(raw,'expanded9','rendered17',-1)
    mask=np.any(volume>0,axis=0)
    with acquire():
        digest=a.checkpoint_sha256 if a.retrained else SPECS['expanded9']['sha256']
        engine=Engine('expanded9',a.checkpoint,checkpoint_sha256=digest)
        probability,coverage,stats=engine.predict(volume,mask)
    (out/'predictions').mkdir(parents=True)
    np.save(out/'predictions/expanded9.npy',probability)
    np.save(out/'predictions/expanded9-coverage.npy',coverage)
    (out/'predictions/expanded9.json').write_text(json.dumps(dict(
        retrained=a.retrained,checkpoint_sha256=digest,
        model_id=('local-scratch-retraining@'+digest) if a.retrained else
        'paranke/vesuvius-expanded9-resunet@'+SPECS['expanded9']['revision'],
        normal_sign=-1,planes=list(range(23,7,-1))),indent=2)+'\n')
    shutil.copytree(data/'rendered-31',out/'rendered-31')
    shutil.copy2(data/'scale-bar.png',out/'scale-bar.png')
    exact=np.array_equal(probability,np.load(data/'predictions/expanded9.npy'))
    exact=exact and np.array_equal(coverage,np.load(data/'predictions/expanded9-coverage.npy'))
    print('Rerun saved to',out,'Exact probability and coverage equality:',exact)
    if a.retrained:
        print('New training output; it is not the submitted inference. View using:')
        print('python reproduce_image.py --data',out,'--output',out/'viewer-export','--serve-only')
        return
    if not exact:
        raise SystemExit('The rerun differs from the saved result. It is not certified as the exact submission. Keep the original result and check the pinned GPU/runtime; no silent fallback is permitted.')
    print('Render with: python reproduce_image.py --data',out)

if __name__=='__main__':main()
