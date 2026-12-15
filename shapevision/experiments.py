"""Registry of every experiment configuration (the single source of truth).

    python -m shapevision.experiments          write configs/phase*/<name>.json for every entry
    python -m shapevision.experiments --check  fail if a JSON file differs from the registry

Every configuration is the controlled baseline plus explicit changes. 'reference' names the
configuration it must be compared with (one change at a time). Configurations with
trainable=False reuse the runs of 'derived_from' (e.g. early stopping = the best validation epoch
of an existing run; square boxes = post-processing of existing predictions).
Phase 3 and 4 entries are appended after the Phase 2 / 3 decisions, with the evidence they rely on.
"""
import copy
import json
import os
import sys

from .losses import DEFAULT_LOSS
from .models import DEFAULT_MODEL
from .train import DEFAULT_OPTIM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, 'configs')

BASE = {'name': None, 'phase': None, 'category': None, 'title': '', 'hypothesis': '', 'reference': None,
        'trainable': True, 'derived_from': None,
        'model': dict(DEFAULT_MODEL), 'loss': dict(DEFAULT_LOSS), 'optim': dict(DEFAULT_OPTIM),
        'augment': {'hflip': False, 'vflip': False, 'noise_sd': 0.0, 'contrast': None},
        'select': 'last', 'patience': None, 'distill': None, 'full_epochs': None,
        'postprocess': {'square': False}}

REGISTRY = {}


def _merge(base, changes):
    for k, v in changes.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def add(name, phase, category, title, hypothesis, reference=None, base=None, **changes):
    if name in REGISTRY:
        raise KeyError(f'duplicate configuration {name}')
    cfg = copy.deepcopy(REGISTRY[base] if base else BASE)
    for key in ('trainable', 'derived_from', 'select', 'patience', 'full_epochs'):
        if base and key not in changes:          # inherit the training set-up, not the bookkeeping flags
            cfg[key] = BASE[key] if key in ('trainable', 'derived_from') else cfg[key]
    _merge(cfg, changes)
    cfg.update({'name': name, 'phase': phase, 'category': category, 'title': title,
                'hypothesis': hypothesis, 'reference': reference})
    REGISTRY[name] = cfg
    return cfg


def get(name):
    if name not in REGISTRY:
        raise KeyError(f'unknown configuration {name!r}')
    return copy.deepcopy(REGISTRY[name])


# ------------------------------------------------------------------------------------------------
# Phase 2: individual enhancements, each ONE change from its reference (3 seeds each)
# ------------------------------------------------------------------------------------------------
add('p2_baseline', 2, 'reference', 'Controlled baseline (baseline.py recipe, dev split)',
    'Reference for every Phase 2 comparison: same model, loss, optimiser and 6 epochs as baseline.py.')
add('p2_epochs30', 2, 'training', '30 epochs instead of 6',
    'The baseline is undertrained: the per-seed best test epoch in Phase 1 was 5 or 6 of 6.',
    reference='p2_baseline', optim={'epochs': 30})
add('p2_earlystop', 2, 'training', 'Early stopping: keep the best validation epoch of p2_epochs30',
    'Selecting the epoch with the highest validation mean IoU guards against late overfitting.',
    reference='p2_epochs30', base='p2_epochs30', select='best', trainable=False, derived_from='p2_epochs30')
add('p2_cosine', 2, 'training', 'Cosine learning-rate decay to 0 over the 6 epochs',
    'Large constant steps leave the weights noisy at the end; decaying the step size averages the noise out.',
    reference='p2_baseline', optim={'schedule': 'cosine'})
add('p2_adamw', 2, 'training', 'AdamW with decoupled weight decay 0.05 (30 epochs)',
    'Weight decay regularises the 524k-weight dense layer when training is long enough to overfit.',
    reference='p2_epochs30', base='p2_epochs30', optim={'name': 'adamw', 'weight_decay': 0.05})
for w in (1, 2, 10, 20):
    add(f'p2_boxw{w}', 2, 'loss', f'Box-loss weight {w} instead of 5',
        'The weight 5 was chosen by hand; it sets how strongly the shared layers serve the box head.',
        reference='p2_baseline', loss={'l1_weight': float(w)})
add('p2_giou', 2, 'loss', 'GIoU loss (weight 2) instead of smooth-L1',
    'An IoU loss optimises the evaluation measure directly and is scale-invariant, so small objects count as much as large ones.',
    reference='p2_baseline', loss={'l1_weight': 0.0, 'iou_type': 'giou', 'iou_weight': 2.0})
add('p2_diou', 2, 'loss', 'DIoU loss (weight 2) instead of smooth-L1',
    'DIoU adds a normalised centre-distance penalty; centre errors dominate the baseline IoU loss.',
    reference='p2_baseline', loss={'l1_weight': 0.0, 'iou_type': 'diou', 'iou_weight': 2.0})
add('p2_sl1_giou', 2, 'loss', 'Smooth-L1 (5) + GIoU (2), as in DETR',
    'Smooth-L1 gives strong gradients for small coordinate errors and GIoU aligns training with IoU.',
    reference='p2_baseline', loss={'iou_type': 'giou', 'iou_weight': 2.0})
add('p2_bn', 2, 'architecture', 'BatchNorm after every convolution',
    'Normalised activations give a better-conditioned, faster optimisation in the same 6 epochs.',
    reference='p2_baseline', model={'batchnorm': True})
add('p2_coordconv', 2, 'architecture', 'CoordConv: x and y coordinate channels added to the input',
    'Explicit coordinates make absolute position directly available to the convolutions (Liu et al., 2018).',
    reference='p2_baseline', model={'coordconv': True})
add('p2_softargmax', 2, 'architecture', 'Spatial soft-argmax centre head (16x16 heat map)',
    'The centre becomes a weighted average of heat-map positions: translation-equivariant and sub-pixel.',
    reference='p2_baseline', model={'centre': 'softargmax'})
add('p2_hflip', 2, 'data', 'Horizontal flips (p = 0.5, x-centre -> 63/64 - x-centre)',
    'Every mirrored image is a valid sample of the generator, which doubles the effective training data.',
    reference='p2_baseline', augment={'hflip': True})
add('p2_hvflip', 2, 'data', 'Horizontal and vertical flips (p = 0.5 each)',
    'Tests the Phase 1 warning: vertical flips create upside-down triangles that never occur in the data.',
    reference='p2_baseline', augment={'hflip': True, 'vflip': True})
add('p2_square', 2, 'post-processing', 'Square boxes: w = h = mean(predicted w, h)',
    'Every true box is square (Task 1), so averaging the two size estimates removes aspect-ratio errors.',
    reference='p2_baseline', base='p2_baseline', postprocess={'square': True}, trainable=False,
    derived_from='p2_baseline')


def config_path(cfg):
    return os.path.join(CONFIG_DIR, f"phase{cfg['phase']}", f"{cfg['name']}.json")


def write_configs(check=False):
    stale = []
    for cfg in REGISTRY.values():
        path = config_path(cfg)
        text = json.dumps(cfg, indent=2) + '\n'
        if check:
            if not os.path.exists(path) or open(path, encoding='utf-8').read() != text:
                stale.append(path)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
    return stale


if __name__ == '__main__':
    if '--check' in sys.argv:
        bad = write_configs(check=True)
        print('configs up to date' if not bad else 'stale: ' + ', '.join(bad))
        sys.exit(1 if bad else 0)
    write_configs()
    print(f'wrote {len(REGISTRY)} configurations to {CONFIG_DIR}')
