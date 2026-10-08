"""Restore the original training file layout from byte-preserved Blosc packs."""
from pathlib import Path
import argparse, json, shutil
import numpy as np

def materialize(source,destination):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    doc=json.loads((source/'data.json').read_text())
    assert len(doc['segments'])==113 and all(r['scroll']!='PHerc0211' for r in doc['segments'])
    destination.mkdir(parents=True,exist_ok=True)
    for name in ['data.json','source-plan.json','ink-manifest.json','legacy-plan.json']:
        shutil.copy2(source/name,destination/name)
    for row in doc['segments']:
        src=source/'prepared'/row['id'];dst=destination/'prepared'/row['id']
        shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('ct-tiles.blosc','ct-tile-offsets.npy'))
        coords=np.load(src/'tiles.npy',allow_pickle=False);offsets=np.load(src/'ct-tile-offsets.npy',allow_pickle=False)
        assert offsets.shape==(len(coords)+1,) and offsets[0]==0 and np.all(offsets[1:]>offsets[:-1])
        assert int(offsets[-1])==(src/'ct-tiles.blosc').stat().st_size
        (dst/'tiles').mkdir(exist_ok=True)
        with (src/'ct-tiles.blosc').open('rb') as packed:
            for i,(y,x) in enumerate(coords):
                n=int(offsets[i+1]-offsets[i]);raw=packed.read(n);assert len(raw)==n
                (dst/'tiles'/f'{y}_{x}.blosc').write_bytes(raw)
        print(row['id'],len(coords),'tiles restored',flush=True)
    return doc

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();materialize(a.dataset,a.destination)
