"""Project storage and native-coordinate label operations for Scroll Label Studio."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$')
MODES = {'ink', 'background', 'erase', 'ink_draw', 'ink_erase',
         'supervision_draw', 'supervision_erase',
         'verified_background_draw', 'verified_background_erase',
         'supervision_rect_draw', 'supervision_rect_erase', 'unknown_erase'}
SHORTCUTS = list('1234567890') + ['Shift+' + c for c in '1234567890']
V8IN = dict(id='v8in', tile_size=64, stride=48, depth=24,
             tile_grid='crop-local; reconstruct inputs on these exact crop bounds',
             certainty='all 4096 pixels known, physically supported, and conflict-free',
             base_model='YoussefMoNader/ink-8um-v8in',
             initialization='base model each round; fresh optimizer', epochs=10)
SEMANTICS = dict(ink=255, supervision=255, unknown='ignored',
                 layer_order=['supervision', 'ink'],
                 editing='draw and erase affect only the selected layer')


class Conflict(ValueError):
    pass


def safe_id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError(f'Invalid ID: {value!r}; use letters, digits, hyphens or underscores')
    return value


def utc():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load_json(path):
    def reject(value):
        raise ValueError(f'Non-finite JSON number: {value}')
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f'Duplicate JSON field: {k}')
            out[k] = v
        return out
    return json.loads(Path(path).read_bytes(), parse_constant=reject, object_pairs_hook=unique)


def sync_dir(path):
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value, backup=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists():
        # A durable previous version, replaced only after it has been fully written.
        atomic_bytes(path.with_suffix(path.suffix + '.bak'), path.read_bytes())
    atomic_bytes(path, json.dumps(value, indent=2, allow_nan=False).encode() + b'\n')


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_png(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            Image.fromarray(np.asarray(array)).save(stream, format='PNG', compress_level=3)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def positive_pair(value, name):
    if not isinstance(value, list) or len(value) != 2 or any(type(x) is not int or x <= 0 for x in value):
        raise ValueError(f'{name} must be [positive integer height, positive integer width]')
    return value


def read_array(path, bounds, source_shape, pre_cropped):
    """Read an exact crop; zero pad outside the source canvas, never resize."""
    path = Path(path)
    x, y, w, h = bounds
    shape = (h, w) if pre_cropped else tuple(source_shape)
    if path.suffix.lower() == '.npy':
        source = np.load(path, mmap_mode='r', allow_pickle=False)
        if source.ndim != 2 or source.shape != shape:
            raise ValueError(f'{path}: expected shape {shape}, found {source.shape}')
        if pre_cropped:
            return np.array(source)
        result = np.zeros((h, w), dtype=source.dtype)
        left, top = max(0, x), max(0, y)
        right, bottom = min(source_shape[1], x+w), min(source_shape[0], y+h)
        result[top-y:bottom-y, left-x:right-x] = source[top:bottom, left:right]
        return result
    with Image.open(path) as source:
        if source.size != (shape[1], shape[0]) or source.mode not in {'L','I','I;16','I;16L','I;16B','F','1'}:
            raise ValueError(f'{path}: expected single-channel shape {shape}, found {source.mode} {source.size}')
        return np.array(source if pre_cropped else source.crop((x, y, x+w, y+h)))


def display_raw(array, intensity_range=None):
    if intensity_range is None:
        if array.dtype != np.uint8:
            raise ValueError('Raw display inputs must be uint8; use --raw-range LOW HIGH for explicit intensity conversion')
        return array
    low, high = intensity_range
    if not math.isfinite(low) or not math.isfinite(high) or low >= high or not np.isfinite(array).all():
        raise ValueError('Raw intensity range/data must be finite with LOW < HIGH')
    return np.rint(np.clip((array.astype(np.float32)-low)/(high-low), 0, 1)*255).astype(np.uint8)


def display_probability(array, encoding):
    if not np.isfinite(array).all():
        raise ValueError('Prediction contains non-finite values')
    maximum = {'uint8': 255, 'uint16': 65535, 'float01': 1}[encoding]
    if array.min() < 0 or array.max() > maximum:
        raise ValueError(f'Prediction must be in [0, {maximum}] for {encoding}; logits/heatmaps need explicit upstream conversion')
    if encoding != 'float01' and array.dtype.kind not in 'ui':
        raise ValueError(f'{encoding} requires integer input')
    return np.rint(array.astype(np.float64) / maximum * 255).astype(np.uint8)


class Project:
    def __init__(self, root, config=None):
        self.root = Path(root).expanduser().resolve()
        self.config = load_json(self.root / 'project.json') if config is None else config
        cfg = self.config
        if cfg.get('schema_version') != 1:
            raise ValueError('Unsupported project schema')
        if cfg.get('native_xy_preserved') is not True or cfg.get('resampling') != 'none':
            raise ValueError('Project must preserve native XY without resampling')
        safe_id(cfg['project_id'])
        safe_id(cfg['label_set_id'])
        for key in ['microns_per_pixel', 'layer_spacing_microns']:
            if not isinstance(cfg[key], (int, float)) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        positive_pair(cfg['crop_shape_hw'], 'crop_shape_hw')
        if not isinstance(cfg['title'], str) or not cfg['title']:
            raise ValueError('Project title is required')
        self.segments = {}
        for segment in cfg['segments']:
            sid = safe_id(segment['id'])
            if sid in self.segments:
                raise ValueError('Duplicate segment ID')
            positive_pair(segment['source_shape_hw'], 'source_shape_hw')
            positive_pair(segment['review_shape_hw'], 'review_shape_hw')
            crop_shape = positive_pair(segment.get('crop_shape_hw', cfg['crop_shape_hw']), 'segment crop_shape_hw')
            if not segment['layer_names'] or not all(isinstance(x,str) and x for x in segment['layer_names']):
                raise ValueError('layer_names must be nonempty strings in input/model order')
            seen = set()
            for crop in segment['crops']:
                cid = safe_id(crop['id'])
                if cid in seen:
                    raise ValueError('Duplicate crop ID')
                seen.add(cid)
                b = crop['crop_xywh']
                if len(b) != 4 or any(type(x) is not int for x in b) or b[2:] != crop_shape[::-1]:
                    raise ValueError('Every crop must match its segment crop_shape_hw and use integer source bounds')
                sh, sw = segment['source_shape_hw']
                if not (b[0] < sw and b[1] < sh and b[0]+b[2] > 0 and b[1]+b[3] > 0):
                    raise ValueError('Crop does not intersect source canvas')
                if not 0 <= crop['papyrus_pixels'] <= b[2]*b[3]:
                    raise ValueError('Invalid papyrus pixel count')
            self.segments[sid] = segment
        self.families = {}
        shortcuts = set()
        for family in cfg['prediction_families']:
            fid = safe_id(family['id'])
            if fid in self.families:
                raise ValueError('Duplicate prediction family')
            shortcut = family.get('shortcut')
            if shortcut and (shortcut not in SHORTCUTS or shortcut in shortcuts):
                raise ValueError('Model shortcuts must be unique digits or Shift+digits')
            if shortcut:
                shortcuts.add(shortcut)
            self.families[fid] = family
        if cfg.get('training_pipeline') is not None and cfg['training_pipeline'] != V8IN:
            raise ValueError('Unsupported training pipeline contract')
        default = cfg.get('default_composite', {})
        if default.get('method') not in {'max','min','median'} or any(type(default.get(k)) is not int or default[k] < 0 for k in ['start','end']) or default['start'] > default['end']:
            raise ValueError('Invalid default_composite')
        for record in cfg.get('reference_labels', []):
            segment, crop = self.crop(record['segment_id'], record['crop_id'])
            if record['crop_xywh'] != crop['crop_xywh']:
                raise ValueError('Reference label geometry differs from crop')
            self.file(record['path'])
        self._locks = {}
        self._guard = threading.Lock()

    @classmethod
    def init(cls, root, project_id, title, spacing, depth_spacing=None, crop_size=6000):
        root = Path(root).expanduser().resolve()
        if root.exists() and any(root.iterdir()):
            raise ValueError('Initialize an empty project directory')
        root.mkdir(parents=True, exist_ok=True)
        config = dict(schema_version=1, project_id=safe_id(project_id), title=title,
            label_set_id='round-00', microns_per_pixel=spacing, layer_spacing_microns=depth_spacing or spacing,
            crop_shape_hw=[crop_size, crop_size], native_xy_preserved=True, resampling='none',
            default_composite=dict(start=6, end=9, method='max'), preferred_prediction=None,
            prediction_families=[], segments=[], reference_labels=[], reference_label_name='Reference labels')
        cls(root, config=config)
        atomic_json(root/'project.json', config)
        return cls(root)

    def file(self, relative):
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError('Project asset paths must be relative')
        path = (self.root / relative).resolve()
        if self.root not in path.parents:
            raise ValueError('Asset path escapes project directory')
        return path

    def crop(self, sid, cid):
        segment = self.segments[sid]
        return segment, next(c for c in segment['crops'] if c['id'] == cid)

    def raw_paths(self, sid, cid):
        return [self.file(f'assets/raw/{sid}/{cid}/{i:03d}.png') for i in range(len(self.segments[sid]['layer_names']))]

    def prediction_path(self, fid, sid, cid):
        if fid not in self.families:
            raise ValueError('Unknown prediction family')
        self.crop(sid, cid)
        return self.file(f'assets/predictions/{fid}/{sid}/{cid}.png')

    def support_path(self, sid, cid):
        self.crop(sid, cid)
        return self.file(f'assets/support/{sid}/{cid}.png')

    def label_root(self):
        return self.root/'labels'/self.config['label_set_id']

    def annotation_path(self, sid):
        if sid not in self.segments:
            raise ValueError('Unknown segment')
        return self.label_root()/'annotations'/f'{sid}.json'

    @contextmanager
    def locked(self, sid):
        with self._guard:
            lock = self._locks.setdefault(sid, threading.RLock())
        with lock:
            path = self.label_root()/'.locks'/f'{safe_id(sid)}.lock'
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a+b') as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def empty(self, sid):
        segment = self.segments[sid]
        return dict(schema_version=2, segment_id=sid, source_shape_hw=segment['source_shape_hw'],
            review_shape_hw=segment['review_shape_hw'], coordinate_space='source_pixels', label_semantics=SEMANTICS,
            strokes=[], created_at='1970-01-01T00:00:00Z', updated_at='1970-01-01T00:00:00Z')

    def annotation(self, sid):
        path = self.annotation_path(sid)
        value = load_json(path) if path.exists() else self.empty(sid)
        self.validate_annotation(value, sid)
        return value, digest(value)

    def validate_annotation(self, value, sid):
        expected = self.empty(sid)
        if not isinstance(value, dict) or set(value) != set(expected):
            raise ValueError('Annotation fields must match schema 2 exactly')
        for key in ['schema_version', 'segment_id', 'source_shape_hw', 'review_shape_hw', 'coordinate_space']:
            if value[key] != expected[key]:
                raise ValueError(f'Annotation {key} differs from project geometry')
        if value['label_semantics'] not in [SEMANTICS, dict(ink=255, background=0, unknown='ignored')]:
            raise ValueError('Unsupported label semantics')
        times = []
        for key in ['created_at', 'updated_at']:
            parsed = datetime.fromisoformat(value[key].replace('Z','+00:00'))
            if parsed.tzinfo is None:
                raise ValueError('Annotation timestamps must include timezone')
            times.append(parsed)
        if times[0] > times[1]:
            raise ValueError('created_at is after updated_at')
        if not isinstance(value['strokes'], list) or len(value['strokes']) > 1_000_000:
            raise ValueError('Invalid strokes list')
        count = 0
        height, width = expected['source_shape_hw']
        for stroke in value['strokes']:
            if not isinstance(stroke,dict) or stroke.get('mode') not in MODES or set(stroke) - {'id','mode','width','points'}:
                raise ValueError('Invalid stroke mode/fields')
            size = stroke.get('width')
            if type(size) not in (int,float) or not math.isfinite(size) or not 0 < size <= 4096:
                raise ValueError('Invalid stroke width')
            points = stroke.get('points')
            if not isinstance(points,list) or not points:
                raise ValueError('Invalid stroke points')
            count += len(points)
            if count > 5_000_000:
                raise ValueError('Too many points')
            for point in points:
                if not isinstance(point,list) or len(point) != 2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in point) or not (0 <= point[0] < width and 0 <= point[1] < height):
                    raise ValueError('Stroke point is outside native source canvas')
            if '_rect_' in stroke['mode']:
                if len(points) != 1 or type(size) is not int or any(type(v) is not int for v in points[0]):
                    raise ValueError('Reviewed squares require one integer origin and integer size')
                if points[0][0]+size > width or points[0][1]+size > height:
                    raise ValueError('Reviewed square extends outside native source canvas')
        return value

    def save(self, sid, value, expected):
        self.validate_annotation(value, sid)
        with self.locked(sid):
            old, revision = self.annotation(sid)
            if revision != expected:
                raise Conflict('Labels changed in another editor; reload before saving. Your local draft is retained.')
            if self.annotation_path(sid).exists() and value['created_at'] != old['created_at']:
                raise ValueError('created_at cannot change')
            atomic_json(self.annotation_path(sid), value, backup=True)
            # No export is considered current after an edit.
            (self.label_root()/'exports'/sid/'dataset.json').unlink(missing_ok=True)
            return dict(ok=True, annotation_sha256=digest(value))

    def manifest(self):
        total = sum(len(s['crops']) for s in self.segments.values())
        families = []
        for family in self.families.values():
            ready = sum(self.prediction_path(family['id'], sid, c['id']).is_file() for sid,s in self.segments.items() for c in s['crops'])
            families.append(dict(family, crop_count=total, ready_crop_count=ready, available=ready>0))
        segments = []
        for sid, segment in self.segments.items():
            crops = []
            for c in segment['crops']:
                x,y,w,h = c['crop_xywh']
                area_factor = (self.config['microns_per_pixel']/10000)**2
                crops.append(dict(id=c['id'], x=x, y=y, width=w, height=h,
                    raw_available=all(p.is_file() for p in self.raw_paths(sid,c['id'])),
                    papyrus_pixels=c['papyrus_pixels'], papyrus_area_cm2=c['papyrus_pixels']*area_factor,
                    rectangular_crop_area_cm2=w*h*area_factor, coverage_fraction=c['papyrus_pixels']/(w*h),
                    prediction_available={fid:self.prediction_path(fid,sid,c['id']).is_file() for fid in self.families}))
            segments.append(dict(id=sid, source_height=segment['source_shape_hw'][0], source_width=segment['source_shape_hw'][1],
                review_shape_hw=segment['review_shape_hw'], layer_names=segment['layer_names'], crop_count=len(crops), crops=crops,
                layer_spacing_microns=self.config['layer_spacing_microns'],
                default_composite=segment.get('default_composite', self.config['default_composite'])))
        refs = [dict(r, url='/assets/'+r['path']) for r in self.config.get('reference_labels',[])]
        return dict(schema_version=1, project_id=self.config['project_id'], title=self.config['title'],
            label_set_id=self.config['label_set_id'], microns_per_pixel=self.config['microns_per_pixel'],
            native_xy_preserved=True, resampling='none', default_composite=self.config['default_composite'],
            preferred_prediction=self.config.get('preferred_prediction'), prediction_families=families,
            training_pipeline=self.config.get('training_pipeline'),
            reference_labels=refs, reference_label_name=self.config.get('reference_label_name','Reference labels'), segments=segments)

    def export(self, sid, expected):
        with self.locked(sid):
            annotation, revision = self.annotation(sid)
            if expected != revision:
                raise Conflict('Labels changed before export; save and retry')
            destination = self.label_root()/'exports'/sid
            destination.mkdir(parents=True, exist_ok=True)
            (destination/'dataset.json').unlink(missing_ok=True)
            outputs = []
            for crop in self.segments[sid]['crops']:
                cid = crop['id']
                masks = self.crop_masks(annotation, sid, cid)
                conflict = masks['conflicts'] != 0
                known = masks['training_known'] != 0
                readiness = tile_readiness(masks)
                if self.config.get('training_pipeline'):
                    masks['inklabels'] = masks['ink']
                    masks['mask'] = masks['training_known']
                files = {}
                for key,array in masks.items():
                    path = destination/cid/f'{key}.png'
                    save_png(path,array)
                    files[key] = dict(path=f'{cid}/{key}.png', sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                outputs.append(dict(id=f'{sid}-{cid}', source_segment_id=sid, crop_id=cid,
                    source_shape_hw=self.segments[sid]['source_shape_hw'], crop_xywh=crop['crop_xywh'],
                    physical_support=f'assets/support/{sid}/{cid}.png',
                    physical_support_sha256=hashlib.sha256(self.support_path(sid,cid).read_bytes()).hexdigest(), files=files,
                    supervised_pixels=int(known.sum()), verified_pixels=int((masks['verified_background'] != 0).sum()),
                    conflict_pixels=int(conflict.sum()), training=readiness))
            dataset = dict(schema_version=1, project_id=self.config['project_id'], label_set_id=self.config['label_set_id'],
                annotation_sha256=revision, coordinate_space='source_pixels', microns_per_pixel=self.config['microns_per_pixel'],
                native_xy_preserved=True, resampling='none', exported_at=utc(),
                training_pipeline=self.config.get('training_pipeline'),
                mask_semantics=dict(ink='255=ink target; 0=background or unknown', supervision='255=explicit supervision or ink',
                    verified_background='255=confident non-ink; 0=unknown', training_known='255=use in loss; 0=ignore',
                    conflicts='255=ink/background overlap; excluded from training_known; review before training'), segments=outputs)
            atomic_json(destination/'dataset.json',dataset)
            return dict(ok=True, annotation_sha256=revision, crops=len(outputs), pixels=sum(r['verified_pixels'] for r in outputs),
                conflict_pixels=sum(r['conflict_pixels'] for r in outputs),
                eligible_tiles=sum(r['training']['eligible_tiles'] for r in outputs),
                dataset=str(destination/'dataset.json'))

    def crop_masks(self, annotation, sid, cid):
        _, crop = self.crop(sid, cid)
        masks = rasterize(annotation, crop['crop_xywh'])
        with Image.open(self.support_path(sid, cid)) as image:
            support = np.array(image) != 0
        if support.shape != masks['ink'].shape:
            raise ValueError('Physical support shape differs from crop')
        for array in masks.values():
            array[~support] = 0
        conflict = (masks['ink'] != 0) & (masks['verified_background'] != 0)
        known = ((masks['supervision'] != 0) | (masks['ink'] != 0) |
                 (masks['verified_background'] != 0)) & ~conflict & support
        masks['conflicts'] = conflict.astype(np.uint8)*255
        masks['training_known'] = known.astype(np.uint8)*255
        return masks

    def readiness(self, sid, cid, expected):
        with self.locked(sid):
            annotation, revision = self.annotation(sid)
            if expected != revision:
                raise Conflict('Labels changed; save before checking training tiles')
            return dict(ok=True, annotation_sha256=revision,
                        **tile_readiness(self.crop_masks(annotation, sid, cid)))


def tile_readiness(masks):
    """Exact upstream 64px/stride48 admission; bounded temporary memory per row."""
    known = masks['training_known'] != 0
    ink = masks['ink'] != 0
    height, width = known.shape
    xs = np.arange(0, width-64+1, 48)
    eligible = []
    for y in range(0, height-64+1, 48):
        sums = np.pad(known[y:y+64].sum(axis=0, dtype=np.int32).cumsum(), (1, 0))
        for x in xs[(sums[xs+64]-sums[xs]) == 4096]:
            eligible.append([int(x), y])
    positive = sum(bool(ink[y:y+64, x:x+64].any()) for x, y in eligible)
    return dict(tile_size=64, stride=48, grid_origin='crop-local [0,0]',
                eligible_tiles=len(eligible), ink_tiles=positive,
                background_only_tiles=len(eligible)-positive,
                known_pixels=int(known.sum()), ink_pixels=int((known & ink).sum()),
                background_pixels=int((known & ~ink).sum()),
                conflict_pixels=int((masks['conflicts'] != 0).sum()),
                eligible_xy=eligible)


def rasterize(annotation, bounds):
    """Retain the accepted server's rounded native points and endpoint convention."""
    x,y,w,h = bounds
    images = {name:Image.new('L',(w,h),0) for name in ['ink','supervision','verified_background']}
    draws = {name:ImageDraw.Draw(image) for name,image in images.items()}
    for stroke in annotation['strokes']:
        mode = stroke['mode']
        fills = {}
        if mode in {'ink','ink_draw'}: fills['ink'] = 255
        if mode in {'background','erase','ink_erase'}: fills['ink'] = 0
        if mode in {'ink','background','supervision_draw'}: fills['supervision'] = 255
        if mode in {'erase','supervision_erase'}: fills['supervision'] = 0
        if mode.startswith('verified_background_'): fills['verified_background'] = 255 if mode.endswith('_draw') else 0
        if mode == 'unknown_erase': fills = dict.fromkeys(images, 0)
        if '_rect_' in mode:
            px, py = stroke['points'][0]
            size = stroke['width']
            # Pillow rectangles include both endpoints; use size-1 for exact pixels.
            draws['supervision'].rectangle((px-x, py-y, px-x+size-1, py-y+size-1),
                                           fill=255 if mode.endswith('_draw') else 0)
            continue
        radius = float(stroke['width'])/2 + 2
        pxs,pys = zip(*stroke['points'])
        if max(pxs)+radius < x or min(pxs)-radius >= x+w or max(pys)+radius < y or min(pys)-radius >= y+h:
            continue
        points = [(round(float(px))-x,round(float(py))-y) for px,py in stroke['points']]
        brush = max(1,round(float(stroke['width'])))
        radius = brush/2
        for key,fill in fills.items():
            draw = draws[key]
            if len(points)>1: draw.line(points,fill=fill,width=brush,joint='curve')
            for px,py in (points if len(points)==1 else (points[0],points[-1])):
                draw.ellipse((px-radius,py-radius,px+radius,py+radius),fill=fill)
    masks = {key:np.array(image) for key,image in images.items()}
    # Ink is independently editable but always supervised at export.
    masks['supervision'] = np.maximum(masks['supervision'],masks['ink'])
    return masks


def turbo_rgb_lut():
    values = np.arange(256,dtype=np.float64)/255
    powers = np.stack([values**i for i in range(6)],axis=1)
    coefficients = np.array([
        [0.13572138,4.61539260,-42.66032258,132.13108234,-152.94239396,59.28637943],
        [0.09140261,2.19418839,4.84296658,-14.18503333,4.27729857,2.82956604],
        [0.10667330,12.64194608,-60.58204836,110.36276771,-89.90310912,27.34824973]])
    return np.rint(np.clip(powers @ coefficients.T,0,1)*255).astype(np.uint8)


TURBO = turbo_rgb_lut()


def composite(project, sid, cid, start, end, method, window=255):
    if not 1 <= window <= 255: raise ValueError("Invalid CT window")
    paths = project.raw_paths(sid,cid)
    if not 0 <= start <= end < len(paths) or method not in {'max','min','median'}:
        raise ValueError('Invalid slice range or composite method')
    key = digest([method,start,end,window,[(str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths[start:end+1]]])
    target = project.root/'cache'/'raw'/f'{key}.png'
    if target.exists(): return target
    _,crop = project.crop(sid,cid)
    _,_,w,h = crop['crop_xywh']
    with ExitStack() as stack:
        sources = [stack.enter_context(Image.open(p)) for p in paths[start:end+1]]
        if any(im.mode != 'L' or im.size != (w,h) for im in sources):
            raise ValueError('Raw crop geometry changed; reimport into a new crop')
        output = np.empty((h,w),dtype=np.uint8)
        for top in range(0,h,256):
            bottom = min(h,top+256)
            arrays = [np.array(im.crop((0,top,w,bottom))) for im in sources]
            if method == 'median': result = np.median(np.stack(arrays),axis=0).astype(np.uint8)
            else:
                result = arrays[0]
                for array in arrays[1:]:
                    (np.maximum if method=='max' else np.minimum)(result,array,out=result)
            output[top:bottom] = result
    if window != 255:
        output = np.floor(np.clip(output.astype(np.float64)/window,0,1)*255+.5).astype(np.uint8)
    save_png(target,output)
    return target


def overlay(project, fid, sid, cid, floor):
    if not 0 <= floor <= 95:
        raise ValueError('Floor must be between 0 and 95')
    path = project.prediction_path(fid,sid,cid)
    key = digest([str(path),path.stat().st_mtime_ns,path.stat().st_size,floor])
    target = project.root/'cache'/'overlays'/f'{key}.png'
    if target.exists(): return target
    _,crop = project.crop(sid,cid)
    with Image.open(path) as source:
        if source.mode != 'L' or source.size != tuple(crop['crop_xywh'][2:]):
            raise ValueError('Prediction must match native crop geometry')
        values = np.array(source)
    threshold = round(floor/100*255)
    rgba = np.empty((*values.shape,4),dtype=np.uint8)
    rgba[:,:,:3] = TURBO[values]
    rgba[:,:,3] = ((np.maximum(values.astype(np.int32)-threshold,0)*255+(255-threshold)//2)//(255-threshold)).astype(np.uint8)
    save_png(target,rgba)
    return target


def atlas_overlay(project, fid, sid, cid, mode, stretch):
    """Atlas display encoding from immutable native inference, with uniform coverage alpha."""
    if fid not in project.families or mode not in {'overlay','probability'} or stretch not in {'model','unit'}:
        raise ValueError('Invalid atlas display settings')
    segment,crop = project.crop(sid,cid)
    model = {'youssef-round-00':'youssef'}.get(fid,fid)
    prediction_dir = Path(segment['native_ct_directory']).parent/'predictions'
    path = prediction_dir/f'{model}.npy'
    coverage_path = prediction_dir/f'{model}-coverage.npy'
    key = digest(['atlas-v1',mode,stretch,crop['crop_xywh'],[(str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in [path,coverage_path]]])
    target = project.root/'cache'/'atlas'/f'{key}.png'
    if target.exists(): return target
    probability = np.load(path,mmap_mode='r',allow_pickle=False)
    coverage = np.load(coverage_path,mmap_mode='r',allow_pickle=False)
    if probability.shape != tuple(segment['source_shape_hw']) or coverage.shape != probability.shape:
        raise ValueError('Native prediction geometry mismatch')
    low,high = 0.,1.
    if stretch == 'model':
        values = probability[coverage>0]
        if values.size:
            low,high = np.quantile(values[::max(1,len(values)//1000000)],[.01,.995])
            if high <= low: low,high = 0.,1.
    x,y,w,h = crop['crop_xywh']
    # Match atlas uint16 storage and JavaScript Math.round exactly; never rerun inference.
    encoded = np.rint(np.clip(probability[y:y+h,x:x+w],0,1)*65535).astype(np.uint16)
    prob = encoded.astype(np.float64)/65535
    mask = coverage[y:y+h,x:x+w]>0
    rgba = np.zeros((h,w,4),dtype=np.uint8)
    if mode == 'probability':
        gray = np.floor(prob*255+.5).astype(np.uint8)
        rgba[:,:,:3] = gray[:,:,None]
    else:
        indices = np.floor(np.clip((prob-low)/(high-low),0,1)*255+.5).astype(np.uint8)
        rgba[:,:,:3] = TURBO[indices]
    rgba[:,:,3] = mask*255
    save_png(target,rgba)
    return target
