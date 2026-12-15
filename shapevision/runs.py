"""Where runs are stored, which runs are finished, and the experiment log built from them.

Layout: outputs/experiments/<kind>/<config>/<split>_s<seed>/   (kind = 'runs', or 'smoke' for quick checks)
  metrics.json         every number of the run (written last, so it marks a finished run)
  model.pt             selected weights + model configuration
  val_predictions.npz  validation class scores and boxes (last and best epoch), dev runs only
  config.json          the exact configuration used
"""
import glob
import json
import os

import numpy as np

from .experiments import get

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.join(ROOT, 'outputs', 'experiments')
METRICS = ['class_accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75']


def run_rel(name, split, seed, kind='runs'):
    return f'{kind}/{name}/{split}_s{seed}'


def run_dir(name, split, seed, kind='runs'):
    return os.path.join(EXP_DIR, *run_rel(name, split, seed, kind).split('/'))


def is_done(path):
    return os.path.exists(os.path.join(path, 'metrics.json'))


def load_metrics(name, split, seed, kind='runs'):
    with open(os.path.join(run_dir(name, split, seed, kind), 'metrics.json'), encoding='utf-8') as f:
        return json.load(f)


def source_name(name, split='dev'):
    """Whose runs hold the results of configuration `name`. Derived configurations reuse the runs
    of 'derived_from', except an early-stopping configuration on the full split, which is retrained
    for its predetermined number of epochs (full_epochs)."""
    cfg = get(name)
    if cfg['trainable'] or (split == 'full' and cfg['select'] == 'best'):
        return name
    return cfg['derived_from']


def load_predictions(name, split='dev', seed=0, which=None):
    """Validation predictions of a dev run; `which` = 'last' or 'best' (default: the configuration's
    choice). Square post-processing is applied when the configuration asks for it."""
    cfg = get(name)
    which = which or ('best' if cfg['select'] == 'best' else 'last')
    z = np.load(os.path.join(run_dir(source_name(name, split), split, seed), 'val_predictions.npz'))
    boxes = z[f'boxes_{which}']
    if cfg['postprocess'].get('square'):
        from .metrics import square_boxes
        boxes = square_boxes(boxes)
    return z['val_idx'], z[f'logits_{which}'], boxes


def run_metrics(name, split='dev', seed=0):
    """(metrics.json of the run, the validation metrics that count for configuration `name`).
    The validation part is None for full-split runs (they have no validation images)."""
    cfg = get(name)
    m = load_metrics(source_name(name, split), split, seed)
    if split == 'full':
        return m, None
    if cfg['postprocess'].get('square'):
        return m, m['val_square']
    return m, (m['val_best'] if cfg['select'] == 'best' else m['val_last'])


def finished_seeds(name, split='dev'):
    paths = glob.glob(os.path.join(EXP_DIR, 'runs', source_name(name, split), f'{split}_s*', 'metrics.json'))
    return sorted(int(os.path.basename(os.path.dirname(p)).split('_s')[-1]) for p in paths)
