"""Publish only verified expanded9 ROI predictions to the existing local viewer."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
REMOTE = '/home/ubuntu/expanded9-resunet-20260917'
SSH = ['ssh', '-i', str(Path.home()/'.ssh/puzzle-key.pem'), '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2',
       'ubuntu@192.222.59.124']
DASHBOARD = (ROOT.parent/'pherc1447-spiral-20260808/dashboard/rounds/restart-00-trusted-scroll1/serve_labeler.py').resolve().parent
DESTINATION = DASHBOARD/'.viewer-cache/labeling-crops-6000/prediction-families'
FAMILIES = {'native864': 'expanded9-resunet128-v2-final-native864-s64-hann',
            'resampled900': 'expanded9-resunet128-v2-final-resampled900-s64-hann'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def atomic(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(doc, indent=2)); temp.replace(path)


def main():
    code = """import json
from pathlib import Path
r=Path('/home/ubuntu/expanded9-resunet-20260917')
p=r/'inference-1447/inference.json'
if not p.exists():
 print(json.dumps({'status':'waiting','completed':[]}))
else:
 d=json.loads(p.read_text())
 t=json.loads((r/'training-result.json').read_text())
 assert t['status']=='complete' and t['completed_epochs']==10 and t['global_step']==74160
 assert d['checkpoint_sha256']==t['checkpoint_sha256']
 d['families']=[json.loads(p.read_text()) for p in (r/'inference-1447/viewer-family').glob('*/family.json')]
 print(json.dumps(d))
"""
    proc = subprocess.run(SSH+['python3 -c '+shlex.quote(code)], check=True,
                          capture_output=True, text=True, timeout=60)
    doc = json.loads(proc.stdout)
    if doc['status'] == 'waiting':
        print('No expanded9 inference outputs yet; training/inference is pending.'); return
    checksum = doc['checkpoint_sha256']; assert re.fullmatch(r'[0-9a-f]{64}', checksum)
    assert doc['total_predictions'] == 210 and doc['total_rois'] == 105
    for family in doc['families']:
        ident = family['id']; assert ident in FAMILIES.values()
        assert family['source_sha256'] == checksum
        path = DESTINATION/ident/'family.json'
        if path.exists(): assert json.loads(path.read_text()) == family, 'Existing family metadata differs'
        atomic(path, family)
    seen = set(); published = {key: 0 for key in FAMILIES}; transferred = 0
    for record in doc['completed']:
        mode, rid = record['mode'], record['roi_id']; family = FAMILIES[mode]
        assert re.fullmatch(r'w\d{3}-crop-\d{2}', rid)
        assert record['family_id'] == family and record['checkpoint_sha256'] == checksum
        assert record['checkpoint_epoch'] == 10 and record['coverage_fraction'] == 1
        digest = record['viewer_png_sha256']; assert re.fullmatch(r'[0-9a-f]{64}', digest)
        assert (mode, rid) not in seen; seen.add((mode, rid))
        winding, number = rid.split('-crop-'); relative = Path(family)/winding/f'crop-{number}.png'
        target = DESTINATION/relative
        if target.exists():
            assert sha(target) == digest, 'Existing prediction differs; refusing to replace it'
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix('.png.download')
            remote_path = str(Path(REMOTE)/'inference-1447/viewer-family'/relative)
            with temp.open('wb') as f:
                subprocess.run(SSH+['cat -- '+shlex.quote(remote_path)], stdout=f, check=True, timeout=180)
            assert sha(temp) == digest, 'Transferred PNG checksum mismatch'
            temp.replace(target); transferred += 1
            print('PUBLISHED', mode, rid, flush=True)
        published[mode] += 1
    if doc['status'] == 'complete': assert all(n == 105 for n in published.values())
    # Read the live endpoint to establish that the served dashboard discovers the new files.
    with urllib.request.urlopen('http://127.0.0.1:8766/api/labeling-crops/manifest', timeout=30) as response:
        manifest = json.load(response)
    visible = {f['id']: f for f in manifest['prediction_families']}
    for mode, count in published.items():
        if count: assert visible[FAMILIES[mode]]['ready_crop_count'] == count
    atomic(ROOT/'inference-1447/inference.json', doc)
    print(json.dumps(dict(status=doc['status'], verified_published=published, new_files=transferred,
                          viewer='http://127.0.0.1:8766/labeling-viewer-6000.html')))


if __name__ == '__main__': main()
