"""Final evaluation: freeze every decision, then evaluate the frozen models once on the test set.

    python final_evaluation.py --freeze      # 1. record the decisions and the SHA-256 of every model file
    python final_evaluation.py --evaluate    # 2. one logged test evaluation of every frozen model
    python final_evaluation.py --tables      # rebuild the tables from the saved test predictions
                                             #    (no new access to the test set)

What is evaluated: every configuration of Phases 2-4 that was retrained on all 6000 training
images with its predetermined settings (outputs/experiments/runs/<config>/full_s<seed>/model.pt),
and the deployed files in models/ (PyTorch, ONNX FP32 and ONNX INT8).

Rules enforced here (Project_Brief.md Section 4; DEVELOPMENT_PLAN.md):
  * the test set (make_shapes(1000, seed=1)) is loaded only through shapevision.data.load_test,
    which refuses before the freeze file exists and logs every access;
  * --freeze refuses to run again once the test set has been accessed;
  * --evaluate checks that every model file still has the hash recorded at the freeze;
  * the test predictions are saved, so tables can be rebuilt without touching the test set again.
Nothing is selected or tuned here: all choices were made on validation data in Phases 2-4.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from shapevision import data, experiments, report, runs            # noqa: E402
from shapevision.metrics import predict, square_boxes, summarise    # noqa: E402
from shapevision.models import load_model                           # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'final')
MODELS = os.path.join(ROOT, 'models')
PRED_NPZ = os.path.join(OUT, 'test_predictions.npz')
TEMPLATE = os.path.join(ROOT, 'results_template.csv')
TEMPLATE_ORIGINAL = os.path.join(ROOT, 'outputs', 'baseline', 'results_template_original.csv')
DECISION_TABLES = (['outputs/phase2/phase2_comparison.csv']
                   + [f'outputs/phase3/phase3_stage{s}.csv' for s in 'ABCD']
                   + ['outputs/phase4/phase4_comparison.csv'])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def full_runs():
    """{config: [seeds]} for every registered configuration with finished full-split runs."""
    out = {}
    for name, cfg in experiments.REGISTRY.items():
        seeds = runs.finished_seeds(name, 'full')
        if seeds:
            out[name] = seeds
    return out


def model_file(name, seed):
    return os.path.join(runs.run_dir(runs.source_name(name, 'full'), 'full', seed), 'model.pt')


def deployed_files():
    return sorted(p for p in glob.glob(os.path.join(MODELS, '*')) if p.endswith(('.pt', '.onnx', '.json')))


# ------------------------------------------------------------------------------------------------
def freeze():
    if os.path.exists(data.TEST_LOG):
        sys.exit('REFUSED: the test set has already been accessed; the decisions cannot be re-frozen.')
    fr = full_runs()
    entries = {}
    for name, seeds in fr.items():
        cfg = experiments.get(name)
        entries[name] = {'phase': cfg['phase'], 'category': cfg['category'], 'title': cfg['title'],
                         'source_runs': runs.source_name(name, 'full'), 'square': cfg['postprocess']['square'],
                         'seeds': seeds, 'sha256': {str(s): sha256(model_file(name, s)) for s in seeds}}
    selections = {}
    for p in ['outputs/phase3/teacher.json', 'outputs/phase4/selection.json', 'models/manifest.json']:
        if os.path.exists(os.path.join(ROOT, p)):
            with open(os.path.join(ROOT, p), encoding='utf-8') as f:
                selections[p] = json.load(f)
    frozen = {'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'),
              'statement': 'All configurations, selections and deployed files below were chosen on the '
                           'validation split only. The test set has not been loaded before this point.',
              'n_configurations': len(entries), 'n_models': int(sum(len(v['seeds']) for v in entries.values())),
              'configurations': entries,
              'deployed_files': {os.path.relpath(p, ROOT).replace('\\', '/'): sha256(p) for p in deployed_files()},
              'selections': selections}
    os.makedirs(OUT, exist_ok=True)
    with open(data.FREEZE_FILE, 'w', encoding='utf-8') as f:
        json.dump(frozen, f, indent=1)
    print(f"frozen {frozen['n_configurations']} configurations ({frozen['n_models']} models) and "
          f"{len(frozen['deployed_files'])} deployed files -> {os.path.relpath(data.FREEZE_FILE, ROOT)}")


def load_frozen():
    if not os.path.exists(data.FREEZE_FILE):
        sys.exit('run --freeze first')
    with open(data.FREEZE_FILE, encoding='utf-8') as f:
        return json.load(f)


def verify(frozen):
    bad = []
    for name, e in frozen['configurations'].items():
        for s, h in e['sha256'].items():
            if sha256(model_file(name, int(s))) != h:
                bad.append(f'{name} seed {s}')
    for rel, h in frozen['deployed_files'].items():
        if sha256(os.path.join(ROOT, rel)) != h:
            bad.append(rel)
    if bad:
        sys.exit('model files changed after the freeze: ' + ', '.join(bad))


def evaluate(frozen):
    """The single test evaluation: predictions of every frozen model, saved to PRED_NPZ."""
    verify(frozen)
    if os.path.exists(PRED_NPZ):
        sys.exit(f'{os.path.relpath(PRED_NPZ, ROOT)} exists: the test set was already evaluated. '
                 'Use --tables to rebuild the tables from the saved predictions.')
    X, y, B = data.load_test('final evaluation of all frozen models (final_evaluation.py --evaluate)')
    arrays = {'y': y, 'B': B}
    for name, e in frozen['configurations'].items():
        for s in e['seeds']:
            model, _ = load_model(model_file(name, s), 'cpu')
            lg, bx = predict(model, X, 'cpu')
            arrays[f'{name}|{s}|logits'], arrays[f'{name}|{s}|boxes'] = lg, bx
    from shapevision import deploy
    for rel in frozen['deployed_files']:
        p = os.path.join(ROOT, rel)
        if rel.endswith('.onnx'):
            lg, bx = deploy.onnx_predict(p, X)
        elif rel.endswith('.pt'):
            lg, bx = predict(load_model(p, 'cpu')[0], X, 'cpu')
        else:
            continue
        arrays[f'deployed:{rel}|logits'], arrays[f'deployed:{rel}|boxes'] = lg, bx
    np.savez_compressed(PRED_NPZ, **arrays)
    print(f'saved test predictions of {len(arrays) // 2 - 1} models -> {os.path.relpath(PRED_NPZ, ROOT)}')


# ------------------------------------------------------------------------------------------------
def decisions():
    out = {}
    for rel in DECISION_TABLES:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                if 'decision' in df and isinstance(r.get('decision'), str):
                    out[r['config']] = r['decision']
                elif r.get('role') == 'reference' or not isinstance(r.get('reference'), str):
                    out.setdefault(r['config'], 'reference')
    return out


def tables(frozen):
    z = np.load(PRED_NPZ)
    y, B = z['y'], z['B']
    rows = []
    for name, e in frozen['configurations'].items():
        for s in e['seeds']:
            bx = z[f'{name}|{s}|boxes']
            if e['square']:
                bx = square_boxes(bx)
            m, _ = summarise(z[f'{name}|{s}|logits'], bx, y, B)
            mt = runs.load_metrics(runs.source_name(name, 'full'), 'full', s)
            rows.append({'config': name, 'seed': s, **m, 'train_time_s': mt['train_time_s'],
                         'parameters': mt['parameters'], 'platform': mt.get('platform'), 'threads': mt.get('threads'),
                         'concurrent_runs': mt.get('concurrent_runs', 1), 'hardware': report.hardware(mt)})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(os.path.join(OUT, 'test_results_per_run.csv'), index=False, float_format='%.6g')
    metrics = ['class_accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75']
    g = per_run.groupby('config', sort=False)
    summary = g[metrics + ['train_time_s']].mean().add_suffix('_mean').join(
        g[metrics].std(ddof=1).add_suffix('_sd')).join(g['seed'].count().rename('n_seeds')).join(
        g['parameters'].first()).join(g['platform'].first()).join(
        g['hardware'].agg(lambda h: ' + '.join(dict.fromkeys(h)))).reset_index()
    summary.to_csv(os.path.join(OUT, 'test_summary.csv'), index=False, float_format='%.6g')

    dep = []
    for key in [k for k in z.files if k.startswith('deployed:') and k.endswith('|logits')]:
        rel = key[len('deployed:'):-len('|logits')]
        m, _ = summarise(z[key], z[key.replace('|logits', '|boxes')], y, B)
        dep.append({'file': rel, **m, 'size_bytes': os.path.getsize(os.path.join(ROOT, rel))})
    dep = pd.DataFrame(dep)
    dep.to_csv(os.path.join(OUT, 'test_deployed_models.csv'), index=False, float_format='%.6g')
    fill_template(frozen, summary)
    final_table(summary, dep)
    print(summary[['config', 'n_seeds'] + [f'{k}_mean' for k in metrics]].to_string(
        index=False, float_format=lambda v: f'{v:.4f}'))
    if len(dep):
        print(dep.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    return summary, dep


def fill_template(frozen, summary):
    """results_template.csv: the original header and row 0, then one row per attempt (test metrics =
    mean over the full-data retrains; validation numbers and the decision in the comment). Attempts
    without full-data models (ablations, screening runs) keep empty metric columns."""
    original = pd.read_csv(TEMPLATE_ORIGINAL if os.path.exists(TEMPLATE_ORIGINAL) else TEMPLATE)
    cols = list(original.columns)
    base = pd.read_csv(TEMPLATE).iloc[:1]                       # row 0: the measured baseline.py run (Phase 1)
    dec = decisions()
    rec = (_load_json('outputs/phase4/selection.json') or {}).get('recommended')
    s = summary.set_index('config')
    rows = []
    for name, cfg in experiments.REGISTRY.items():
        if cfg['phase'] < 2:
            continue
        val = report.summary_row(name)
        d = dec.get(name, '')
        if cfg['phase'] == 4 and cfg['category'] in ('student', 'distilled'):
            # compression attempts: "kept" = chosen for deployment by the Phase 4 rule
            d = ('recommended (Phase 4 rule); ' + d) if name == rec else (d if d and d != 'reference' else 'not selected')
            kept = 'yes' if name == rec else 'no'
        else:
            kept = 'yes' if (d.startswith('keep') or d in ('reference', 'selected', 'recommended')) else 'no'
        comment = []
        if val is not None:
            comment.append(f"validation mean IoU {val['mean_IoU_mean']:.4f} ± {val['mean_IoU_sd']:.4f}, accuracy "
                           f"{val['class_accuracy_mean']:.4f} ({val['n_seeds']} seeds, 5000/1000 dev split)")
        if cfg['reference']:
            comment.append(f"compared with {cfg['reference']}")
        if d:
            comment.append(f'decision: {d}')
        row = {c: '' for c in cols}
        row.update({'id': len(rows) + 1, 'description': f"{name}: {cfg['title']}",
                    'category': f"phase {cfg['phase']} {cfg['category']}", 'kept(yes/no)': kept})
        if name in s.index:
            r = s.loc[name]
            row.update({'class_accuracy': round(r['class_accuracy_mean'], 4), 'mean_IoU': round(r['mean_IoU_mean'], 4),
                        'IoU_ge_0.5': round(r['IoU_ge_0.5_mean'], 4), 'IoU_ge_0.75': round(r['IoU_ge_0.75_mean'], 4),
                        'training_time_s': round(r['train_time_s_mean'], 1), 'parameters': int(r['parameters'])})
            comment.insert(0, f"TEST: mean of {int(r['n_seeds'])} full-data retrains (seeds "
                              f"{','.join(map(str, frozen['configurations'][name]['seeds']))}), "
                              f"mean IoU SD {r['mean_IoU_sd']:.4f}; training time = mean of these runs on {r['hardware']}")
        else:
            m = runs.load_metrics(runs.source_name(name), 'dev', runs.finished_seeds(name)[0]) if val is not None else None
            row['parameters'] = m['parameters'] if m else ''
            comment.insert(0, 'not retrained on the full data (ablation / screening attempt): no test result')
        row['comment'] = '; '.join(comment)
        rows.append(row)
    out = pd.concat([base, pd.DataFrame(rows, columns=cols)], ignore_index=True)
    out.to_csv(TEMPLATE, index=False)
    print(f'{TEMPLATE}: {len(out)} rows')


def _load_json(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def final_table(summary, dep):
    """The final comparison table (Markdown + CSV). Test numbers are means over the full-data
    retrains (seeds 0-2) unless a row names one deployed file; validation numbers come from the dev
    split. Training times are labelled with where and how they were measured."""
    ref = _load_json('outputs/baseline/reference_results.json')
    sel = _load_json('outputs/phase4/selection.json') or {}
    bench_p = os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')
    bench = pd.read_csv(bench_p).set_index('config') if os.path.exists(bench_p) else pd.DataFrame()
    s = summary.set_index('config')
    d = dep.set_index('file') if len(dep) else pd.DataFrame()
    base = pd.read_csv(TEMPLATE).iloc[0]
    rec, teacher = sel.get('recommended'), sel.get('teacher')
    rows = []

    def timing(name):
        """Training time of the full-data seed-0 run. A timing-only rerun on a Modal T4
        (outputs/experiments/timing/, modal_train.py --timing) takes precedence, so that every
        configuration row is timed on the same hardware; otherwise the hardware is named."""
        src = runs.source_name(name, 'full')
        tdir = runs.run_dir(src, 'full', 0, kind='timing')
        m = runs.load_metrics(src, 'full', 0, kind='timing') if runs.is_done(tdir) else runs.load_metrics(src, 'full', 0)
        if m.get('gpu'):
            where = f"Modal {m['gpu'].replace('Tesla ', '')} + 2 CPU cores"
        elif m.get('platform') == 'modal':
            where = 'Modal 4-core CPU container'
        else:
            n = m.get('concurrent_runs') or 1
            where = f"local Ryzen 5 7600X, {m.get('threads')} threads" + (f', {n} runs in parallel' if n > 1 else '')
        return m['train_time_s'], where

    def config_row(group, name, label):
        if name not in s.index:
            return
        r, v = s.loc[name], report.summary_row(name)
        t, where = timing(name)
        b = bench.loc[name] if name in bench.index else None
        rows.append({'group': group, 'model': label, 'config': name, 'data': f"test, mean of {int(r['n_seeds'])} seeds",
                     'accuracy': r['class_accuracy_mean'], 'mean_IoU': r['mean_IoU_mean'], 'IoU_ge_0.5': r['IoU_ge_0.5_mean'],
                     'IoU_ge_0.75': r['IoU_ge_0.75_mean'], 'mean_IoU_sd': r['mean_IoU_sd'],
                     'val_mean_IoU': v['mean_IoU_mean'] if v else np.nan, 'train_time_s': t, 'timing': where,
                     'parameters': int(r['parameters']), 'size_kB': (b['onnx_fp32_bytes'] / 1024) if b is not None else
                     int(r['parameters']) * 4 / 1024, 'size_kind': 'ONNX FP32 file' if b is not None else 'params x 4 B',
                     'latency_ms': b['onnx_fp32_median_ms'] if b is not None else np.nan,
                     'latency_p95_ms': b['onnx_fp32_p95_ms'] if b is not None else np.nan})

    rows.append({'group': 'reference', 'model': 'Lecturer reference (Project_Brief.md)', 'config': '', 'data': 'test (reported)',
                 'accuracy': ref['class accuracy'], 'mean_IoU': ref['mean IoU'], 'IoU_ge_0.5': ref['IoU >= 0.5'],
                 'IoU_ge_0.75': ref['IoU >= 0.75'], 'train_time_s': ref['training time (s)'], 'timing': ref['hardware'],
                 'parameters': ref['parameters'], 'size_kB': ref['parameters'] * 4 / 1024, 'size_kind': 'params x 4 B'})
    rows.append({'group': 'reference', 'model': 'Reproduced baseline (unchanged baseline.py, Phase 1)', 'config': '',
                 'data': 'test, 1 run (seed 0)', 'accuracy': base['class_accuracy'], 'mean_IoU': base['mean_IoU'],
                 'IoU_ge_0.5': base['IoU_ge_0.5'], 'IoU_ge_0.75': base['IoU_ge_0.75'], 'train_time_s': base['training_time_s'],
                 'timing': 'local Ryzen 5 7600X, PyTorch default threads', 'parameters': int(base['parameters']),
                 'size_kB': int(base['parameters']) * 4 / 1024, 'size_kind': 'params x 4 B'})
    config_row('reference', 'p2_baseline', 'Controlled baseline (this pipeline, 6 epochs)')
    for name, label in [('p2_epochs30', 'Best single change: 30 epochs'), ('p2_softargmax', 'Single change: soft-argmax centre'),
                        ('p2_giou', 'Single change: GIoU loss')]:
        config_row('individual enhancement', name, label)
    config_row('combined', 'p3_comb', 'C: 30 epochs + cosine + soft-argmax + smooth-L1 + GIoU')
    if teacher and teacher != 'p3_comb':
        config_row('combined', teacher, f'Highest-accuracy model (teacher): {teacher}')
    for name, cfg in experiments.REGISTRY.items():
        if cfg['phase'] == 4 and cfg['category'] == 'student':
            config_row('compact (direct)', name, cfg['title'].split(':')[0])
    for name, cfg in experiments.REGISTRY.items():
        if cfg['phase'] == 4 and cfg['distill']:
            config_row('distilled', name, cfg['title'].split(':')[0])
    int8_label = ('Recommended model, ONNX INT8 (seed 0)' if sel.get('int8_deployed') else
                  'Recommended model, ONNX INT8 (seed 0; optional, not deployed: validation drop > 0.005)')
    for fname, label in [('models/recommended_int8.onnx', int8_label),
                         ('models/recommended.onnx', 'Recommended model, deployed ONNX FP32 (seed 0)')]:
        if fname in d.index:
            r = d.loc[fname]
            kind = 'int8' if 'int8' in fname else 'fp32'
            b = bench.loc[rec] if rec in bench.index else None
            t, where = timing(rec)                     # the deployed files are the full-data seed-0 run
            rows.append({'group': 'quantised' if kind == 'int8' else 'recommended (deployed)', 'model': label,
                         'config': rec, 'data': 'test, 1 deployed file',
                         'accuracy': r['class_accuracy'], 'mean_IoU': r['mean_IoU'], 'IoU_ge_0.5': r['IoU_ge_0.5'],
                         'IoU_ge_0.75': r['IoU_ge_0.75'], 'parameters': int(s.loc[rec, 'parameters']) if rec in s.index else np.nan,
                         'size_kB': r['size_bytes'] / 1024, 'size_kind': f'ONNX {kind.upper()} file',
                         'latency_ms': b[f'onnx_{kind}_median_ms'] if b is not None else np.nan,
                         'latency_p95_ms': b[f'onnx_{kind}_p95_ms'] if b is not None else np.nan,
                         'train_time_s': t, 'timing': where})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'final_comparison.csv'), index=False, float_format='%.6g')

    def f(v, fmt):
        return '—' if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)
    lines = ['| Group | Model | Data | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Val. mean IoU | Training time (s) | Parameters | Size (kB) | CPU latency (ms) |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in df.iterrows():
        star = ' **(recommended)**' if r['config'] == rec and r['group'] not in ('quantised', 'recommended (deployed)') else ''
        lines.append(f"| {r['group']} | {r['model']}{star} | {r['data']} | {f(r['accuracy'], '.4f')} | {f(r['mean_IoU'], '.4f')} | "
                     f"{f(r['IoU_ge_0.5'], '.4f')} | {f(r['IoU_ge_0.75'], '.4f')} | {f(r.get('val_mean_IoU'), '.4f')} | "
                     f"{f(r['train_time_s'], '.1f')} ({r['timing'] or '—'}) | {f(r['parameters'], ',.0f')} | "
                     f"{f(r['size_kB'], '.1f')} ({r['size_kind']}) | {f(r.get('latency_ms'), '.3f')} |")
    lines.append('')
    lines.append('CPU latency: ONNX Runtime, batch 1, 1 thread, median of 500 timed runs after 50 warm-up runs '
                 '(outputs/phase4/phase4_benchmark.csv, local Ryzen 5 7600X). Validation numbers: 5000/1000 dev split.')
    with open(os.path.join(OUT, 'final_comparison.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze', action='store_true')
    g.add_argument('--evaluate', action='store_true')
    g.add_argument('--tables', action='store_true')
    args = ap.parse_args()
    if args.freeze:
        return freeze()
    frozen = load_frozen()
    if args.evaluate:
        evaluate(frozen)
    tables(frozen)


if __name__ == '__main__':
    main()
