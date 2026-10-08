"""Shared identity for the user-requested single-pass target predictions."""
import json

TARGET_INFERENCE = dict(
    version='native128-single-pass-v1', views=1, rotations_degrees=[0],
    depth_order='label-viewer expected', depth_reversed=False,
    physical_offsets_voxels=list(range(-8, 8)), patch=128, stride=64, core=96,
)


def current_map(record):
    try:
        meta = json.loads(record.read_text())
        return (meta.get('target_inference') == TARGET_INFERENCE
                and record.with_suffix('.probability.npy').exists()
                and record.with_suffix('.png').exists())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
