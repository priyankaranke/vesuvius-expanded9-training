#!/usr/bin/env python3
"""Agent-facing CLI: import data, run the editor, export labels, start a round."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

from core import Project, safe_id, atomic_json, save_png, read_array, display_raw, display_probability, load_json, utc, SHORTCUTS, V8IN


def write_config(project):
    # Validate before replacing the active configuration.
    Project(project.root, config=project.config)
    atomic_json(project.root/'project.json',project.config,backup=True)


def add_crop(args):
    project = Project(args.project)
    sid,cid = safe_id(args.segment),safe_id(args.crop)
    shape = list(args.source_shape)
    h,w = project.segments.get(sid, {}).get('crop_shape_hw', project.config['crop_shape_hw'])
    x,y = args.xy
    if any(v<=0 for v in shape) or not (x < shape[1] and y < shape[0] and x+w>0 and y+h>0):
        raise ValueError('Crop must intersect a positive native source shape')
    bounds = [x,y,w,h]
    names = args.layers or [Path(p).stem for p in args.raw]
    if len(names)!=len(args.raw) or len(set(names))!=len(names):
        raise ValueError('--layers must name each raw input exactly once, in supplied order')
    segment = project.segments.get(sid)
    if segment:
        if segment['source_shape_hw'] != shape or segment['layer_names'] != names:
            raise ValueError('Native source geometry/layer order changed; use a different segment ID')
        if any(c['id']==cid for c in segment['crops']):
            raise ValueError('Crop already exists; use a new ID instead of replacing assets/geometry')
    if args.support:
        support = read_array(args.support,bounds,shape,args.pre_cropped) != 0
    elif args.all_valid:
        support = np.ones((h,w),dtype=bool)
    else:
        raise ValueError('Provide --support or explicitly declare --all-valid')
    # Padding can never become physical papyrus support, even if a supplied mask says so.
    left,top = max(0,-x),max(0,-y)
    right,bottom = min(w,shape[1]-x),min(h,shape[0]-y)
    canvas_support = np.zeros((h,w),dtype=bool)
    canvas_support[top:bottom,left:right] = True
    support &= canvas_support
    for index,path in enumerate(args.raw):
        array = read_array(path,bounds,shape,args.pre_cropped)
        output = display_raw(array,args.raw_range)
        output[~canvas_support] = 0
        save_png(project.root/f'assets/raw/{sid}/{cid}/{index:03d}.png',output)
    save_png(project.root/f'assets/support/{sid}/{cid}.png',support.astype(np.uint8)*255)
    if segment is None:
        segment = dict(id=sid,source_shape_hw=shape,review_shape_hw=list(args.review_shape or shape),layer_names=names,crops=[])
        project.config['segments'].append(segment)
    segment['crops'].append(dict(id=cid,crop_xywh=bounds,papyrus_pixels=int(support.sum())))
    write_config(project)
    print(f'Added {sid}/{cid}: {w} × {h} native pixels; {len(names)} layers; {int(support.sum())} supported pixels')


def add_prediction(args):
    project = Project(args.project)
    if args.round is not None:
        if not project.config.get('training_pipeline') or args.round < 1:
            raise ValueError('--round requires the v8in pipeline and a positive round number')
        args.family = f'youssef-round-{args.round:02d}'
        args.label = args.label or f'Youssef · round {args.round}'
        args.shortcut = SHORTCUTS[args.round+2] if args.round+2 < len(SHORTCUTS) else None
        if not args.model: raise ValueError('--round requires --model with the checkpoint identity')
    fid = safe_id(args.family)
    segment,crop = project.crop(args.segment,args.crop)
    family = project.families.get(fid)
    pending = family is not None and family.get('source_encoding') is None
    if family and ((args.label and args.label!=family['label']) or (args.model and family.get('model_id') and args.model!=family.get('model_id'))):
        raise ValueError('Family identity changed; use a new family ID per checkpoint/version')
    path = project.root/f'assets/predictions/{fid}/{args.segment}/{args.crop}.png'
    if path.exists():
        raise ValueError('Prediction already exists; register a new family ID to compare a new checkpoint')
    if family is None:
        used = {f.get('shortcut') for f in project.families.values()}
        shortcut = args.shortcut if args.round is not None else (args.shortcut or next((c for c in SHORTCUTS if c not in used),None))
        if shortcut and (shortcut not in SHORTCUTS or shortcut in used):
            raise ValueError('Shortcut must be an unused digit or Shift+digit')
        family = dict(id=fid,label=args.label or fid,model_id=args.model or fid,shortcut=shortcut,
            probability_encoding='uint8 probability / 255; display quantization only', source_encoding=args.encoding)
        project.config['prediction_families'].append(family)
    elif (not pending and args.encoding != family['source_encoding']) or (args.shortcut and args.shortcut != family.get('shortcut')):
        raise ValueError('Encoding/shortcut must match the existing family')
    if pending:
        if not args.model: raise ValueError('First prediction requires --model with its checkpoint identity')
        family.update(model_id=args.model, source_encoding=args.encoding)
    array = read_array(args.file,crop['crop_xywh'],segment['source_shape_hw'],args.pre_cropped)
    save_png(path,display_probability(array,args.encoding))
    if args.preferred or not project.config.get('preferred_prediction'):
        project.config['preferred_prediction'] = fid
    write_config(project)
    print(f'Added {fid}: {args.segment}/{args.crop}')


def configure_v8in(args):
    project = Project(args.project)
    bases = [('expanded9', 'Expanded9 · base', '1'), ('studio', 'Studio · base', '2'),
             ('youssef-round-00', 'Youssef · round 0', '3')]
    if project.config.get('training_pipeline') == V8IN:
        print('v8in labeling is already configured')
        return
    if project.families:
        raise ValueError('Configure v8in before importing predictions; existing families/keys are preserved')
    project.config['training_pipeline'] = dict(V8IN)
    project.config['prediction_families'] = [dict(id=fid, label=label, shortcut=key,
        model_id=None, source_encoding=None) for fid, label, key in bases]
    project.config['preferred_prediction'] = 'youssef-round-00'
    write_config(project)
    print('v8in labeling configured: 1 Expanded9, 2 Studio, 3 Youssef round 0. Restart the server.')


def add_reference(args):
    project = Project(args.project)
    segment,crop = project.crop(args.segment,args.crop)
    source = Path(args.file)
    with Image.open(source) as image:
        if image.mode!='RGBA' or image.size!=tuple(crop['crop_xywh'][2:]):
            raise ValueError('Reference must be a native crop-sized RGBA PNG; transparent outside labels')
        relative = f'assets/reference/{args.segment}/{args.crop}.png'
        if project.file(relative).exists(): raise ValueError('Reference already exists')
        save_png(project.file(relative),np.array(image))
    project.config['reference_label_name'] = args.name
    project.config['reference_labels'].append(dict(segment_id=args.segment,crop_id=args.crop,
        crop_xywh=crop['crop_xywh'],source_shape_hw=segment['source_shape_hw'],path=relative))
    write_config(project)


def new_round(args):
    project = Project(args.project)
    label_id = safe_id(args.label_set)
    target = project.root/'labels'/label_id
    if label_id==project.config['label_set_id'] or target.exists():
        raise ValueError('Use a new label-set ID; existing rounds are never overwritten')
    if args.prediction and args.prediction not in project.families:
        raise ValueError('Unknown preferred prediction')
    if args.carry_labels:
        source = project.label_root()/'annotations'
        if source.exists(): shutil.copytree(source,target/'annotations')
    target.mkdir(parents=True,exist_ok=True)
    project.config['label_set_id'] = label_id
    if args.prediction: project.config['preferred_prediction'] = args.prediction
    write_config(project)
    print(f'Active label set: {label_id}; previous round retained. Restart the server.')


def import_labels(args):
    project = Project(args.project)
    value = load_json(args.file)
    sid = value['segment_id']
    if args.background_file:
        negative = load_json(args.background_file)
        if negative['segment_id']!=sid or negative['source_shape_hw']!=value['source_shape_hw'] or any(s['mode'] not in {'verified_background_draw','verified_background_erase'} for s in negative['strokes']):
            raise ValueError('Verified background file has incompatible geometry or modes')
        value['strokes'].extend(negative['strokes'])
        value['updated_at'] = max(value['updated_at'],negative['updated_at'])
    if project.annotation_path(sid).exists():
        raise ValueError('Labels already exist; import into a new label round')
    project.validate_annotation(value,sid)
    _,revision = project.annotation(sid)
    project.save(sid,value,revision)
    print(f'Imported {len(value["strokes"])} source-coordinate strokes for {sid}')


def demo(args):
    # Synthetic input makes a fresh clone usable without scroll assets or GPU work.
    project = Project.init(args.project,'demo','Synthetic papyrus demo',8.64,crop_size=768)
    h,w=768,768
    y,x=np.mgrid[:h,:w]
    raw = np.clip(108+14*np.sin(x/5)+12*np.cos(y/8)+10*np.sin((x+y)/29),0,255).astype(np.uint8)
    support = ((x-w/2)/(w*.48))**2+((y-h/2)/(h*.48))**2<1
    for i in range(16):
        save_png(project.root/f'assets/raw/demo-segment/crop-01/{i:03d}.png',np.clip(raw.astype(np.int16)+(i-8)*2,0,255).astype(np.uint8))
    save_png(project.root/'assets/support/demo-segment/crop-01.png',support.astype(np.uint8)*255)
    prediction = ((np.sin(x/44)>0.75)&(y>220)&(y<540)&support).astype(np.uint8)*210
    save_png(project.root/'assets/predictions/demo-model/demo-segment/crop-01.png',prediction)
    project.config['segments']=[dict(id='demo-segment',source_shape_hw=[h,w],review_shape_hw=[h,w],
        layer_names=[f'{i:02d}' for i in range(7,23)],crops=[dict(id='crop-01',crop_xywh=[0,0,w,h],papyrus_pixels=int(support.sum()))])]
    project.config['prediction_families']=[dict(id='demo-model',label='Synthetic prediction',model_id='synthetic',shortcut='1',source_encoding='uint8')]
    project.config['preferred_prediction']='demo-model'
    write_config(project)
    print(f'Synthetic project ready: {project.root}')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    def command(name,help):
        c=commands.add_parser(name,help=help)
        c.add_argument('--project',required=True,help='Project directory containing project.json')
        return c
    c=command('init','Create an empty scroll project')
    c.add_argument('--id',required=True);c.add_argument('--title',required=True)
    c.add_argument('--spacing',type=float,required=True,help='Native XY microns per pixel')
    c.add_argument('--depth-spacing',type=float,help='Microns between supplied consecutive layers; defaults to XY spacing')
    c.add_argument('--crop-size',type=int,default=6000)
    c=command('add-crop','Register native raw slices and physical support')
    c.add_argument('--segment',required=True);c.add_argument('--crop',required=True)
    c.add_argument('--source-shape',type=int,nargs=2,required=True,metavar=('HEIGHT','WIDTH'))
    c.add_argument('--review-shape',type=int,nargs=2,help='Only for compatibility when importing existing annotations')
    c.add_argument('--xy',type=int,nargs=2,required=True,metavar=('X','Y'))
    c.add_argument('--raw',nargs='+',required=True,help='PNG/TIFF/NPY single-channel slices, explicitly in model depth order')
    c.add_argument('--layers',nargs='+',help='Matching display names for slices; default is file stems')
    c.add_argument('--pre-cropped',action='store_true',help='Inputs already match crop dimensions, but XY remains full-source coordinates')
    c.add_argument('--raw-range',type=float,nargs=2,metavar=('LOW','HIGH'))
    g=c.add_mutually_exclusive_group(required=True)
    g.add_argument('--support',help='Binary physical papyrus/support image, same input geometry as raw')
    g.add_argument('--all-valid',action='store_true',help='Explicitly declare every in-canvas crop pixel physical support')
    c=command('add-prediction','Add one model probability crop without altering labels')
    for key in ['segment','crop','file']:c.add_argument('--'+key,required=True)
    g=c.add_mutually_exclusive_group(required=True)
    g.add_argument('--family');g.add_argument('--round',type=int,help='Youssef FT round, starting at 1')
    c.add_argument('--label');c.add_argument('--model');c.add_argument('--shortcut')
    c.add_argument('--encoding',choices=['uint8','uint16','float01'],required=True)
    c.add_argument('--pre-cropped',action='store_true');c.add_argument('--preferred',action='store_true')
    c=command('add-reference','Add a read-only historical label overlay')
    for key in ['segment','crop','file','name']:c.add_argument('--'+key,required=True)
    c=command('import-labels','Import existing schema-2 source-coordinate annotations')
    c.add_argument('--file',required=True);c.add_argument('--background-file')
    c=command('new-round','Start a fresh label set; optionally copy current editable labels')
    c.add_argument('--label-set',required=True);c.add_argument('--carry-labels',action='store_true');c.add_argument('--prediction')
    c=command('export','Export saved labels for one segment or all segments')
    g=c.add_mutually_exclusive_group(required=True);g.add_argument('--segment');g.add_argument('--all',action='store_true')
    c=command('serve','Start the local label editor')
    c.add_argument('--port',type=int,default=8766);c.add_argument('--open',action='store_true')
    command('demo','Create a small synthetic project with a prediction')
    command('configure-v8in','Enable complete-tile labeling and reserve the three base-model shortcuts')
    return p


def main():
    args=parser().parse_args()
    try:
        if args.command=='init':Project.init(args.project,args.id,args.title,args.spacing,args.depth_spacing,args.crop_size)
        elif args.command=='add-crop':add_crop(args)
        elif args.command=='add-prediction':add_prediction(args)
        elif args.command=='add-reference':add_reference(args)
        elif args.command=='new-round':new_round(args)
        elif args.command=='import-labels':import_labels(args)
        elif args.command=='demo':demo(args)
        elif args.command=='configure-v8in':configure_v8in(args)
        elif args.command=='export':
            project=Project(args.project)
            for sid in (project.segments if args.all else [args.segment]):
                _,revision=project.annotation(sid)
                result=project.export(sid,revision)
                print(f'{sid}: {result["dataset"]}; {result["eligible_tiles"]} complete tiles; {result["conflict_pixels"]} conflicts')
        elif args.command=='serve':
            from server import serve
            serve(args.project,args.port,args.open)
    except (ValueError,KeyError,FileNotFoundError,StopIteration) as error:
        print(f'Error: {error}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
