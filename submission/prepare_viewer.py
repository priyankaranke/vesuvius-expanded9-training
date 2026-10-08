"""Prepare the original viewer from immutable saved CT and Expanded9 predictions."""
from pathlib import Path
import argparse, json, sys
import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE/'viewer'))
from core import atomic_json, save_png, Project
SID = 'PHerc0211-3305-r002-c01-manual-20261008-203736'

def prepare(data, project):
    data, project = Path(data).resolve(), Path(project).resolve()
    # Refresh from the selected data every time so --data cannot silently reuse
    # imagery or absolute paths from an earlier saved-inference replay.
    project.mkdir(parents=True, exist_ok=True)
    metadata=data/'predictions/expanded9.json'
    model_info=json.loads(metadata.read_text()) if metadata.exists() else {}
    model_id=model_info.get('model_id','paranke/vesuvius-expanded9-resunet@82c1384eac36be4918e2775e288d629bcde59629')
    label='Expanded9 (retrained)' if model_info.get('retrained') else 'Expanded9'
    layers = list(range(23,6,-1))
    mask = np.load(data/'predictions/expanded9-coverage.npy',allow_pickle=False)>0
    for i,n in enumerate(layers):
        with Image.open(data/'rendered-31'/f'{n:02}.tif') as im:
            a=np.array(im)
        assert a.dtype==np.uint8 and a.shape==(5560,2540)
        save_png(project/f'assets/raw/{SID}/crop-01/{i:03}.png',a)
    save_png(project/f'assets/support/{SID}/crop-01.png',mask.astype(np.uint8)*255)
    p=np.load(data/'predictions/expanded9.npy',allow_pickle=False)
    assert p.shape==mask.shape and np.isfinite(p).all()
    save_png(project/f'assets/predictions/expanded9/{SID}/crop-01.png',np.rint(np.clip(p,0,1)*255).astype(np.uint8))
    config=dict(schema_version=1,project_id='pherc0211-submission',title='P.Herc. 0211 submission',label_set_id='round-00',
        microns_per_pixel=9.362,layer_spacing_microns=9.362,crop_shape_hw=[5560,2540],
        native_xy_preserved=True,resampling='none',default_composite=dict(start=6,end=9,method='max'),preferred_prediction='expanded9',
        prediction_families=[dict(id='expanded9',label=label,shortcut='1',model_id=model_id,source_encoding='float01')],
        segments=[dict(id=SID,source_shape_hw=[5560,2540],review_shape_hw=[5560,2540],layer_names=[f'{n:02}' for n in layers],
        native_ct_directory=str(data/'rendered-31'),crops=[dict(id='crop-01',crop_xywh=[0,0,2540,5560],papyrus_pixels=int(mask.sum()))])],
        reference_labels=[],reference_label_name='Reference labels')
    Project(project,config=config)
    atomic_json(project/'project.json',config)
    return project

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--project',type=Path,required=True)
    a=p.parse_args();print(prepare(a.data,a.project))
