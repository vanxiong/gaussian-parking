"""Explicit, validated configuration for this isolated ablation handoff."""
import json
from pathlib import Path

def setting():
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/student_ablation.json').read_text())
    if set(config) != {'semantic_cost'} or config['semantic_cost'] not in ['enabled', 'disabled']:
        raise ValueError('Invalid student ablation configuration: ' + repr(config))
    return config['semantic_cost']
