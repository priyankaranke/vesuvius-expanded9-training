"""Rerun the submitted Expanded9 recipe using the pinned optimized engine."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','8')
from pathlib import Path
import argparse, shutil, sys
import numpy as np
import tifffile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    a=p.parse_args();data=a.data.resolve();out=a.output.resolve()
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
        engine=Engine('expanded9',a.checkpoint,checkpoint_sha256=SPECS['expanded9']['sha256'])
        probability,coverage,stats=engine.predict(volume,mask)
    (out/'predictions').mkdir(parents=True)
    np.save(out/'predictions/expanded9.npy',probability)
    np.save(out/'predictions/expanded9-coverage.npy',coverage)
    shutil.copytree(data/'rendered-31',out/'rendered-31')
    shutil.copy2(data/'scale-bar.png',out/'scale-bar.png')
    exact=np.array_equal(probability,np.load(data/'predictions/expanded9.npy'))
    exact=exact and np.array_equal(coverage,np.load(data/'predictions/expanded9-coverage.npy'))
    print('Rerun saved to',out,'Exact probability and coverage equality:',exact)
    if not exact:
        raise SystemExit('The rerun differs from the saved result. It is not certified as the exact submission. Keep the original result and check the pinned GPU/runtime; no silent fallback is permitted.')
    print('Render with: python reproduce_image.py --data',out)

if __name__=='__main__':main()
