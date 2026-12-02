"""Explicit, validated configuration for this isolated ablation handoff."""
import json
from pathlib import Path

def setting():
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/student_ablation.json').read_text())
    if set(config) != {'camera_rgb_views'} or config['camera_rgb_views'] not in ['all', 'front-three', 'rear-three']:
        raise ValueError('Invalid student ablation configuration: ' + repr(config))
    return config['camera_rgb_views']

def transform(arrays):
    """Copy only the modified array; never mutate cached replay inputs."""
    mode = setting()
    changed = dict(arrays)
    if mode != 'all':
        changed['img'] = arrays['img'].copy()
        # ORDER: front, front-right, front-left, back, back-left, back-right.
        # Normalized zero is mean RGB, rather than raw black.
        masked = slice(3, 6) if mode == 'front-three' else slice(0, 3)
        changed['img'][masked] = 0
    return changed, {'camera_rgb_views': mode}
