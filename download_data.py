"""Download the frozen training or submission files using ordinary HF read access."""
from pathlib import Path
import argparse

DATA_REPO = 'paranke/vesuvius-expanded9-training-data'
DATA_REVISION = 'c05d896be56bbf60b6ff147f39f02c76ac2120c2'
DATA_PATH = 'submission/PHerc0211-3305-r002-c01'

def download(subset, output=None):
    from huggingface_hub import snapshot_download
    options = dict(repo_id=DATA_REPO, repo_type='dataset', revision=DATA_REVISION)
    if output is not None: options['local_dir'] = str(output)
    if subset == 'training': options['ignore_patterns'] = ['submission/**']
    elif subset == 'submission': options['allow_patterns'] = [DATA_PATH + '/**']
    elif subset != 'all': raise ValueError(subset)
    return Path(snapshot_download(**options))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('subset', choices=['training', 'submission', 'all'])
    p.add_argument('--output', type=Path, default=Path('dataset'))
    a = p.parse_args()
    print(download(a.subset, a.output))
