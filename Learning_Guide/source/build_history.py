"""Collect every recorded training run of the project from its raw files (no training, no test evaluation).

    .venv/Scripts/python.exe Learning_Guide/source/build_history.py

Reads   outputs/experiments/**/metrics.json and config.json, outputs/baseline/, outputs/final/, outputs/phase2..4/,
        results_template.csv, outputs/modal/usage_ledger.jsonl
Writes  Learning_Guide/source/data/
        runs.csv       one row per recorded training run (all kinds, also smoke tests and the Phase 1 runs)
        attempts.csv   one row per attempt of results_template.csv, with validation and test results and the decision
        epochs.csv     one row per epoch of every counted run (learning curves)
        ledger.csv     one row per cloud batch (account names left out)
        counts.json    the reconciled run counts
"""
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'Learning_Guide', 'source', 'data')
EXP = os.path.join(ROOT, 'outputs', 'experiments')

from shapevision import experiments, report, runs          # noqa: E402
from shapevision.metrics import count_macs                 # noqa: E402
from shapevision.models import build_model                 # noqa: E402

M4 = ['class_accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75']


def js(*p):
    with open(os.path.join(ROOT, *p), encoding='utf-8') as f:
        return json.load(f)


def loss_text(l):
    parts = [f"{l['cls_weight']:g}·CE"]
    if l['l1_weight'] > 0:
        parts.append(f"{l['l1_weight']:g}·smooth-L1 (β {l['beta']:g})")
    if l['iou_type'] and l['iou_weight'] > 0:
        parts.append(f"{l['iou_weight']:g}·{l['iou_type'].upper().replace('GIOU', 'GIoU').replace('DIOU', 'DIoU')}")
    return ' + '.join(parts)


def aug_text(a):
    t = [n for k, n in (('hflip', 'horizontal flip p=0.5'), ('vflip', 'vertical flip p=0.5')) if a.get(k)]
    return ', '.join(t) or 'none'


def model_text(m):
    t = ['-'.join(map(str, m['channels']))]
    if m['convs_per_block'] > 1:
        t.append(f"{m['convs_per_block']} convs/block")
    for k in ('batchnorm', 'coordconv', 'separable'):
        if m[k]:
            t.append(k)
    t += [f"grid {m['pool_grid']}x{m['pool_grid']}", f"dense {m['hidden']}", 'soft-argmax' if m['centre'] == 'softargmax' else 'regressed centre']
    return ', '.join(t)


def hardware(m):
    if m.get('gpu'):
        return f"Modal {m['gpu'].replace('Tesla ', '')} GPU + 2 CPU cores"
    if m.get('platform') == 'local':
        return f"local PC (Ryzen 5 7600X), {m['threads']} threads"
    return f"Modal CPU container, 4 cores / {m['threads']} threads"


def add_hours(t, h):
    return (pd.Timestamp(t) + pd.Timedelta(hours=h)).strftime('%Y-%m-%d %H:%M:%S')


def run_rows():
    test = pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'test_results_per_run.csv'))
    test = {(r.config, int(r.seed)): r for r in test.itertuples(index=False)}
    test_cols = list(pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'test_results_per_run.csv'), nrows=1).columns)
    rows, epochs = [], []
    for p in sorted(glob.glob(os.path.join(EXP, '**', 'metrics.json'), recursive=True)):
        d = json.load(open(p, encoding='utf-8'))
        rel = os.path.relpath(os.path.dirname(p), ROOT).replace('\\', '/')
        kind, config = rel.split('/')[2], rel.split('/')[3]
        cfg = json.load(open(os.path.join(os.path.dirname(p), 'config.json'), encoding='utf-8'))
        o = {'name': 'adam', 'lr': 1e-3, 'weight_decay': 0.0, 'batch_size': 64, 'epochs': 6, 'schedule': 'constant', **cfg['optim']}
        n, bs, ep = d['n_train'], o['batch_size'], d['epochs_run']
        spe = math.ceil(n / bs)
        split, seed = d['split'], d['seed']
        local = d.get('platform') == 'local'
        val = d.get('val') or {}
        tr = test.get((config, seed)) if kind == 'runs' and split == 'full' else None
        dist = cfg.get('distill')
        teacher = f"outputs/experiments/runs/{dist['teacher']['config']}/{split}_s{dist['teacher']['seed']}/model.pt" if dist else ''
        ref = cfg.get('reference') or ''
        row = {
            'phase': cfg['phase'], 'experiment': config, 'run_type': {'runs': 'development' if split == 'dev' else 'full-data', 'smoke': 'smoke test',
            'timing': 'timing only', 'superseded_local': 'superseded'}[kind], 'split': split, 'training_seed': seed,
            'title': cfg['title'], 'reference': ref, 'model': model_text(cfg['model']), 'parameters': d['parameters'],
            'data_generator': 'shapes.make_shapes(6000, seed=0)', 'data_seed': 0, 'split_seed': 4216 if split == 'dev' else '',
            'training_images': n, 'validation_images': d['n_val'], 'test_images': 1000 if tr is not None else 0,
            'augmentation': aug_text(cfg['augment']), 'epochs': ep, 'batch_size': bs, 'batches_per_epoch': spe,
            'last_batch_images': n - (spe - 1) * bs, 'total_updates': ep * spe, 'image_presentations': ep * n,
            'optimiser': {'adam': 'Adam', 'adamw': 'AdamW'}[o['name']], 'learning_rate': o['lr'], 'schedule': o['schedule'],
            'weight_decay': o['weight_decay'], 'loss': loss_text(cfg['loss']), 'distillation': (f"KL x T² (T {dist['T']:g}, weight {dist['alpha_cls']:g}) + box smooth-L1 (weight {dist['alpha_box']:g})" if dist else ''),
            'initialisation': f'from scratch: PyTorch default init after torch.manual_seed({seed})', 'weights_reused': 'no',
            'teacher_checkpoint': teacher, 'hardware': hardware(d), 'device': d['device'], 'threads': d['threads'],
            'runs_in_parallel': d.get('concurrent_runs') or '', 'torch': d['torch'], 'numpy': d['numpy'],
            'training_time_s': d['train_time_s'], 'wall_time_s': d['wall_time_s'],
            'finished_recorded': d['finished'], 'finished_clock': 'local (UTC+4)' if local else 'UTC',
            'finished_local': d['finished'] if local else add_hours(d['finished'], 4),
            'selected_epoch': d['selected_epoch'], 'best_validation_epoch': d['best_epoch'] if val else '',
            **{f'val_{k}': val.get(k) for k in M4},
            **{f'test_{k}': (getattr(tr, f'_{test_cols.index(k)}', None) if tr is not None and not hasattr(tr, k) else getattr(tr, k, None)) if tr is not None else None for k in M4},
            'data_fingerprint': d['data_fingerprint'][:12], 'config_hash': d['config_hash'],
            'checkpoint': rel + '/model.pt' if os.path.exists(os.path.join(os.path.dirname(p), 'model.pt')) else '',
            'configuration_file': rel + '/config.json', 'raw_record': rel + '/metrics.json'}
        rows.append(row)
        if kind == 'runs':
            for h in d['history']:
                epochs.append({'experiment': config, 'split': split, 'seed': seed, **h})
    # Phase 1: baseline.py itself (its logs; the test set is evaluated after every epoch, as the course file does)
    base = dict(phase=1, experiment='baseline.py', title='Unchanged course baseline', reference='', model='16-32-64, grid 8x8, dense 128, regressed centre',
                parameters=548615, data_generator='shapes.make_shapes(6000, seed=0)', data_seed=0, split_seed='', training_images=6000,
                validation_images=0, test_images=1000, augmentation='none', epochs=6, batch_size=64, batches_per_epoch=94, last_batch_images=48,
                total_updates=564, image_presentations=36000, optimiser='Adam', learning_rate=0.001, schedule='constant', weight_decay=0.0,
                loss='1·CE + 5·smooth-L1 (β 0.05)', distillation='', weights_reused='no', teacher_checkpoint='',
                hardware='local PC (Ryzen 5 7600X), PyTorch default threads', device='cpu', threads='', runs_in_parallel=1, torch='2.15.0+cpu',
                numpy='2.5.5', finished_clock='', selected_epoch=6, best_validation_epoch='', split='full', checkpoint='', configuration_file='baseline.py')
    seeds = js('outputs', 'baseline', 'seed_sensitivity.json')
    ver = js('outputs', 'baseline', 'metric_verification.json')
    p1 = [('reproduction', js('outputs', 'baseline', f'run_{k}_results.json'), f'outputs/baseline/run_{k}_results.json') for k in (1, 2)]
    p1 += [('seed study', r, 'outputs/baseline/seed_sensitivity.json') for r in seeds['runs']]
    p1 += [('metric check', {'torch_seed': 0, 'results': ver['reported_by_baseline']}, 'outputs/baseline/metric_verification.json')]
    key = {'class accuracy': 'class_accuracy', 'mean IoU': 'mean_IoU', 'IoU >= 0.5': 'IoU_ge_0.5', 'IoU >= 0.75': 'IoU_ge_0.75'}
    for what, r, src in p1:
        s = r['torch_seed']
        rows.append({**base, 'run_type': f'Phase 1 {what}', 'training_seed': s, 'initialisation': f'from scratch: PyTorch default init after torch.manual_seed({s})',
                     'training_time_s': r['results']['training time (s)'], **{f'test_{v}': r['results'][k] for k, v in key.items()}, 'raw_record': src})
    df = pd.DataFrame(rows)
    order = {'Phase 1 reproduction': 0, 'Phase 1 seed study': 1, 'Phase 1 metric check': 2, 'development': 3, 'full-data': 4, 'timing only': 5, 'superseded': 6, 'smoke test': 7}
    names = {n: i for i, n in enumerate(experiments.REGISTRY)}
    df['_o'], df['_n'] = df.run_type.map(order), df.experiment.map(names).fillna(-1)
    df = df.sort_values(['phase', '_n', '_o', 'training_seed']).drop(columns=['_o', '_n']).reset_index(drop=True)
    df.insert(0, 'run_no', np.arange(1, len(df) + 1))
    return df, pd.DataFrame(epochs)


GROUP = {'keep': 'accepted', 'keep (free; effect within noise)': 'accepted', 'reject': 'rejected', 'reject (accuracy)': 'rejected',
         'no clear benefit': 'inconclusive', 'inconclusive': 'inconclusive'}


def attempt_rows(df):
    test = pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'test_summary.csv')).set_index('config')
    tmpl = list(csv.DictReader(open(os.path.join(ROOT, 'results_template.csv'), encoding='utf-8-sig')))
    macs = {}
    rows = [{'no': 0, 'experiment': 'baseline.py', 'phase': 1, 'category': 'baseline', 'title': 'Unchanged course baseline (6 epochs)', 'reference': '',
             'change': '', 'parameters': 548615, 'MACs': 10552192, 'outcome': 'reference', 'decision': 'reference',
             'dev_seeds': 0, 'kept_in_results_template': tmpl[0]['kept(yes/no)'],
             'test_class_accuracy': float(tmpl[0]['class_accuracy']), 'test_mean_IoU': float(tmpl[0]['mean_IoU']), 'test_IoU_ge_0.5': float(tmpl[0]['IoU_ge_0.5']),
             'test_IoU_ge_0.75': float(tmpl[0]['IoU_ge_0.75']), 'test_models': 1, 'test_note': 'one run (seed 0), evaluated by baseline.py itself'}]
    kept = {r['description'].split(':')[0]: r['kept(yes/no)'] for r in tmpl}
    for i, (name, cfg) in enumerate(experiments.REGISTRY.items(), start=1):
        s = report.summary_row(name)
        key = json.dumps(cfg['model'], sort_keys=True)
        if key not in macs:
            macs[key] = count_macs(build_model(cfg['model']))
        r = {'no': i, 'experiment': name, 'phase': cfg['phase'], 'category': cfg['category'], 'title': cfg['title'], 'hypothesis': cfg['hypothesis'],
             'reference': cfg['reference'] or '', 'trained_itself': 'yes' if cfg['trainable'] else f"no (uses the runs of {cfg['derived_from']})",
             'model': model_text(cfg['model']), 'loss': loss_text(cfg['loss']), 'augmentation': aug_text(cfg['augment']),
             'optimiser': {'adam': 'Adam', 'adamw': 'AdamW'}[cfg['optim']['name']], 'learning_rate': cfg['optim']['lr'], 'schedule': cfg['optim']['schedule'],
             'weight_decay': cfg['optim']['weight_decay'], 'epochs': cfg['optim']['epochs'], 'batch_size': cfg['optim']['batch_size'],
             'parameters': s['parameters'], 'MACs': macs[key], 'dev_seeds': s['n_seeds'],
             'updates_dev': cfg['optim']['epochs'] * math.ceil(5000 / cfg['optim']['batch_size']),
             'updates_full': (cfg['full_epochs'] or cfg['optim']['epochs']) * math.ceil(6000 / cfg['optim']['batch_size']),
             **{f'val_{k}': s[f'{k}_mean'] for k in M4}, **{f'val_{k}_sd': s[f'{k}_sd'] for k in M4},
             'train_time_s_dev_mean': s['train_time_s_mean'], 'hardware_dev': s['hardware']}
        dec = 'reference'
        if cfg['reference']:
            c = report.compare(name)
            dec = c['decision']
            r.update({'delta': c['delta'], 'se': c['se'], 'two_se': 2 * c['se'], 'z': c['z'], 'delta_IoU_ge_0.75': c['delta_IoU_ge_0.75'],
                      'accuracy_change': -c['accuracy_drop'], 'seeds_compared': c['n']})
            if cfg['category'] == 'tuning' and s['n_seeds'] < 3:
                dec = 'screening only (2 seeds, not judged)'
        r['decision'] = dec
        r['outcome'] = GROUP.get(dec, 'reference' if dec == 'reference' else 'screening only')
        if cfg['phase'] == 4 and not cfg['reference']:
            r['decision'] = r['outcome'] = 'size ladder (no single reference)'
        if cfg['category'] == 'ablation':
            r['outcome'] = 'ablation'
        r['kept_in_results_template'] = kept.get(name, '')
        if name in test.index:
            t = test.loc[name]
            r.update({f'test_{k}': t.get(f'{k}_mean', t.get(k)) for k in M4})
            r.update({'test_mean_IoU_sd': t.get('mean_IoU_sd'), 'test_models': 3, 'test_note': 'mean of three full-data retrains (seeds 0-2)'})
        rows.append(r)
    return pd.DataFrame(rows)


def ledger_rows():
    rows, res = [], 0
    for l in open(os.path.join(ROOT, 'outputs', 'modal', 'usage_ledger.jsonl'), encoding='utf-8'):
        d = json.loads(l)
        if d.get('type') == 'reservation':
            res += d['jobs']
        if d.get('type') in ('reservation', 'billing_check') or not d.get('jobs'):
            continue
        rows.append({'time_local': d['time'], 'workspace': 'first' if d['time'] < '2026-12-15 18' else 'second', 'kind': {'runs': 'training', 'smoke': 'smoke test', 'timing': 'timing'}[d['kind']],
                     'split': d['split'], 'gpu': d['gpu'], 'cpu_cores': d['cpu_cores'], 'jobs_requested': d['jobs'], 'jobs_completed': d['ok'],
                     'container_seconds': d['sum_container_s'], 'wall_seconds': d.get('wall_s'), 'usd_per_container_hour': d['rate_usd_per_h'],
                     'estimated_cost_usd': d['estimated_cost_usd'], 'configurations': d['configs']})
    return pd.DataFrame(rows), res


def main():
    os.makedirs(OUT, exist_ok=True)
    df, ep = run_rows()
    at = attempt_rows(df)
    led, reserved = ledger_rows()
    df.to_csv(os.path.join(OUT, 'runs.csv'), index=False)
    ep.to_csv(os.path.join(OUT, 'epochs.csv'), index=False, float_format='%.6g')
    at.to_csv(os.path.join(OUT, 'attempts.csv'), index=False)
    led.to_csv(os.path.join(OUT, 'ledger.csv'), index=False)
    c = df.run_type.value_counts()
    counted = df[df.run_type.isin(['development', 'full-data'])]
    counts = {
        'attempts': len(at), 'configurations': len(experiments.REGISTRY), 'trained_dev_configurations': int(counted[counted.split == 'dev'].experiment.nunique()),
        'development_runs': int(c['development']), 'full_data_runs': int(c['full-data']), 'counted_runs': len(counted), 'timing_runs': int(c['timing only']),
        'runs_with_timing': len(counted) + int(c['timing only']), 'superseded_runs': int(c['superseded']), 'smoke_records': int(c['smoke test']),
        'phase1_runs': int(sum(v for k, v in c.items() if k.startswith('Phase 1'))), 'all_records': len(df),
        'full_data_trained_configurations': int(counted[counted.split == 'full'].experiment.nunique()),
        'tested_configurations': int(at.test_models.eq(3).sum()), 'tested_models': int(at.test_models.eq(3).sum()) * 3,
        'by_hardware': {str(k): int(v) for k, v in counted.groupby(['split', 'hardware']).size().items()},
        'modal_jobs_requested': int(led.jobs_requested.sum()), 'modal_jobs_completed': int(led.jobs_completed.sum()), 'modal_jobs_in_reservations': reserved,
        'total_updates_counted_runs': int(counted.total_updates.sum()), 'image_presentations_counted_runs': int(counted.image_presentations.sum()),
        'training_hours_counted_runs': round(counted.training_time_s.sum() / 3600, 3)}
    json.dump(counts, open(os.path.join(OUT, 'counts.json'), 'w', encoding='utf-8'), indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == '__main__':
    main()
