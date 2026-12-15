"""Summaries shared by the phase reports: the experiment log (one row per run), mean +- SD per
configuration, and the decision rule fixed in DEVELOPMENT_PLAN.md before any experiment ran:

    delta = mean(config) - mean(reference) of the validation mean IoU (same seeds for both)
    SE    = sqrt(s_config^2 / n + s_reference^2 / n)
    keep          if delta > 2 SE and validation accuracy falls by at most 0.5 percentage points
    inconclusive  if 0 < delta <= 2 SE   (re-run both with seeds 3 and 4, then decide on 5 seeds;
                  still inconclusive on 5 seeds -> 'no clear benefit', or kept if it is free post-processing)
    reject        if delta <= 0, or the accuracy guard fails
"""
import math
import os

import numpy as np
import pandas as pd

from .experiments import REGISTRY, get
from .runs import EXP_DIR, METRICS, finished_seeds, run_metrics

LOG_CSV = os.path.join(EXP_DIR, 'experiment_log.csv')
SUMMARY_CSV = os.path.join(EXP_DIR, 'experiment_summary.csv')


def build_log(write=True):
    """Every finished run of every registered configuration (dev and full split)."""
    rows = []
    for name, cfg in REGISTRY.items():
        for split in ('dev', 'full'):
            for seed in finished_seeds(name, split):
                m, val = run_metrics(name, split, seed)
                derived_best = (not cfg['trainable']) and cfg['select'] == 'best' and split == 'dev'
                row = {'config': name, 'phase': cfg['phase'], 'category': cfg['category'], 'title': cfg['title'],
                       'reference': cfg['reference'], 'derived_from': cfg['derived_from'] if split == 'dev' else None,
                       'split': split, 'seed': seed, 'device': m['device'], 'gpu': m['gpu'],
                       'parameters': m['parameters'], 'epochs_run': m['epochs_run'],
                       'selected_epoch': m['best_epoch'] if derived_best else m['selected_epoch'],
                       'best_epoch': m['best_epoch'], 'train_time_s': m['train_time_s'],
                       'wall_time_s': m['wall_time_s'], 'finished': m.get('finished')}
                for k in METRICS:
                    row[f'val_{k}'] = val[k] if val else np.nan
                rows.append(row)
    df = pd.DataFrame(rows)
    if write and len(df):
        os.makedirs(EXP_DIR, exist_ok=True)
        df.to_csv(LOG_CSV, index=False, float_format='%.6g')
    return df


def seed_values(name, metric='mean_IoU', seeds=None, split='dev'):
    seeds = finished_seeds(name, split) if seeds is None else seeds
    return np.array([run_metrics(name, split, s)[1][metric] for s in seeds])


def common_seeds(a, b, split='dev'):
    return sorted(set(finished_seeds(a, split)) & set(finished_seeds(b, split)))


def compare(name, reference=None, metric='mean_IoU'):
    """delta, SE and the pre-registered decision for configuration `name` against its reference."""
    reference = reference or get(name)['reference']
    seeds = common_seeds(name, reference)
    n = len(seeds)
    if n < 2:
        return {'config': name, 'reference': reference, 'n': n, 'decision': 'missing runs'}
    a, b = seed_values(name, metric, seeds), seed_values(reference, metric, seeds)
    acc_a = seed_values(name, 'class_accuracy', seeds)
    acc_b = seed_values(reference, 'class_accuracy', seeds)
    delta = a.mean() - b.mean()
    se = math.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
    acc_drop = acc_b.mean() - acc_a.mean()
    if acc_drop > 0.005:
        decision = 'reject (accuracy)'
    elif delta > 2 * se:
        decision = 'keep'
    elif delta > 0:
        decision = 'inconclusive'
    else:
        decision = 'reject'
    if decision == 'inconclusive' and n >= 5:       # still inconclusive on 5 seeds
        cfg = get(name)
        free = not cfg['trainable'] and cfg['select'] != 'best'      # post-processing of existing predictions
        decision = 'keep (free; effect within noise)' if free else 'no clear benefit'
    d75 = seed_values(name, 'IoU_ge_0.75', seeds).mean() - seed_values(reference, 'IoU_ge_0.75', seeds).mean()
    return {'config': name, 'reference': reference, 'n': n, 'seeds': seeds, 'delta': delta, 'se': se,
            'z': delta / se if se > 0 else np.inf, 'delta_IoU_ge_0.75': d75, 'accuracy_drop': acc_drop,
            'decision': decision}


def hardware(m):
    """Where a run trained, for reading its training time: Modal T4, Modal CPU container, or this PC."""
    if m.get('gpu'):
        return f"Modal {m['gpu'].replace('Tesla ', '')}"
    if m.get('platform') == 'local':
        return f"local CPU ({m.get('threads')} thr, {m.get('concurrent_runs') or 1} parallel)"
    return f"Modal CPU ({m.get('threads')} thr)"


def summary_row(name, split='dev', seeds=None):
    """Mean, SD and n of the validation metrics, training time and size of one configuration."""
    seeds = finished_seeds(name, split) if seeds is None else seeds
    if not seeds:
        return None
    cfg = get(name)
    ms = [run_metrics(name, split, s) for s in seeds]
    row = {'config': name, 'phase': cfg['phase'], 'category': cfg['category'], 'title': cfg['title'],
           'reference': cfg['reference'], 'n_seeds': len(seeds), 'parameters': ms[0][0]['parameters'],
           'train_time_s_mean': float(np.mean([m['train_time_s'] for m, _ in ms])),
           'device': ms[0][0]['device'], 'gpu': ms[0][0]['gpu'],
           'hardware': ' + '.join(dict.fromkeys(hardware(m) for m, _ in ms))}
    if split == 'dev':
        for k in METRICS:
            v = np.array([val[k] for _, val in ms])
            row[f'{k}_mean'], row[f'{k}_sd'] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan
        derived_best = (not cfg['trainable']) and cfg['select'] == 'best'
        row['selected_epoch_median'] = float(np.median([m['best_epoch'] if (derived_best or cfg['select'] == 'best')
                                                        else m['selected_epoch'] for m, _ in ms]))
    return row


def fmt(mean, sd, digits=4):
    return f'{mean:.{digits}f} ± {sd:.{digits}f}'
