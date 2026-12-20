"""Phase 5 audit: re-derive every reported number from the saved records and check the frozen state.

    python tools/audit_project.py            # -> outputs/audit/audit_results.json, audit_report.md,
                                             #    recomputed_template.csv

Read-only:
- it never trains;
- it never writes into outputs/final/, models/ or the run folders;
- it never loads the test images. It uses only the saved test labels and predictions in
  outputs/final/test_predictions.npz, so the single logged test access stays the only one.

Private strings for the privacy scan (user name, e-mail, account names) are never stored in this
file. The scan derives the user name and home folder from the environment and reads extra patterns
from the environment variable AUDIT_PRIVATE_PATTERNS (comma-separated). It reports file names and
counts, never the matched text.
"""
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import final_evaluation as fe                                           # noqa: E402
from shapevision import data, deploy, experiments, report, runs         # noqa: E402
from shapevision.metrics import count_macs, predict, square_boxes, summarise   # noqa: E402
from shapevision.models import build_model, count_parameters, load_model        # noqa: E402
from shapevision.train import config_hash                               # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'audit')
METRICS = ['class_accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75']
RESULTS = []                                       # one dict per check


def rel(p):
    return os.path.relpath(p, ROOT).replace('\\', '/')


def record(cid, title, status, summary, **details):
    RESULTS.append({'id': cid, 'title': title, 'status': status, 'summary': summary, 'details': details})
    print(f'[{status:4}] {cid} {title}: {summary}', flush=True)


def read_json(p):
    with open(os.path.join(ROOT, p), encoding='utf-8') as f:
        return json.load(f)


def iou64(a, b):
    """IoU written independently of shapes.iou, in float64: boxes are (xc, yc, w, h)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ax0, ax1 = a[:, 0] - a[:, 2] / 2, a[:, 0] + a[:, 2] / 2
    ay0, ay1 = a[:, 1] - a[:, 3] / 2, a[:, 1] + a[:, 3] / 2
    bx0, bx1 = b[:, 0] - b[:, 2] / 2, b[:, 0] + b[:, 2] / 2
    by0, by1 = b[:, 1] - b[:, 3] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return inter / union


# ------------------------------------------------------------------------------------------------
# A. Frozen state
# ------------------------------------------------------------------------------------------------
def check_test_access(frozen):
    with open(data.TEST_LOG, encoding='utf-8') as f:
        log = [json.loads(line) for line in f if line.strip()]
    ok = len(log) == 1 and log[0]['time'] >= frozen['frozen_at']
    record('A1', 'Single logged test access after the freeze', 'PASS' if ok else 'FAIL',
           f"{len(log)} access(es); frozen {frozen['frozen_at']}, accessed {log[0]['time'] if log else '-'}",
           log=log, frozen_at=frozen['frozen_at'])


def check_hashes(frozen):
    bad, n = [], 0
    for name, e in frozen['configurations'].items():
        for s, h in e['sha256'].items():
            n += 1
            if fe.sha256(fe.model_file(name, int(s))) != h:
                bad.append(f'{name} seed {s}')
    for r, h in frozen['deployed_files'].items():
        n += 1
        if fe.sha256(os.path.join(ROOT, r)) != h:
            bad.append(r)
    record('A2', 'Frozen model files unchanged (SHA-256)', 'FAIL' if bad else 'PASS',
           f"{n - len(bad)}/{n} files match ({frozen['n_configurations']} configurations, {frozen['n_models']} "
           f"full-data models, {len(frozen['deployed_files'])} deployed files)", changed=bad)


def git_blob(path):
    try:
        return subprocess.run(['git', 'rev-parse', f'HEAD:{path}'], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_hash_object(path):
    return subprocess.run(['git', 'hash-object', path], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def check_course_files():
    """baseline.py and shapes.py against the SHA-256 recorded at the start of Phase 1; the brief against
    the first commit; the preserved original template against the lecturer's reference values."""
    import hashlib
    env = read_json('outputs/baseline/environment.json')['sha256']
    rows, bad = [], []
    for p in ['baseline.py', 'shapes.py']:
        with open(os.path.join(ROOT, p), 'rb') as f:
            h = hashlib.sha256(f.read()).hexdigest()
        rows.append({'file': p, 'sha256_equals_phase1_record': h == env[p]})
        if h != env[p]:
            bad.append(p)
    for p in ['Project_Brief.md', 'Project_Brief.pdf']:
        same = git_blob(p) == git_hash_object(p)
        rows.append({'file': p, 'unchanged_since_first_commit': same})
        if not same:
            bad.append(p)
    orig = pd.read_csv(os.path.join(ROOT, 'outputs', 'baseline', 'results_template_original.csv')).iloc[0]
    ref = read_json('outputs/baseline/reference_results.json')
    same = (orig['mean_IoU'], orig['IoU_ge_0.75'], orig['training_time_s']) == (0.8305, 0.874, 35) and \
        math.isclose(ref['mean IoU'], 0.8305)
    rows.append({'file': 'outputs/baseline/results_template_original.csv', 'holds_lecturer_reference_row': same})
    if not same:
        bad.append('results_template_original.csv')
    record('A3', 'Course files unchanged; original template preserved', 'FAIL' if bad else 'PASS',
           'baseline.py and shapes.py match the SHA-256 recorded at the start of Phase 1; the brief matches the first '
           'commit; the preserved original template still holds the lecturer reference row (0.8305 / 0.874 / 35 s)'
           if not bad else f'changed: {bad}', files=rows)


def check_prediction_file(frozen, z):
    n_models = sum(len(e['seeds']) for e in frozen['configurations'].values())
    model_keys = [k for k in z.files if '|' in k and not k.startswith('deployed:')]
    dep_keys = [k for k in z.files if k.startswith('deployed:')]
    y = z['y']
    counts = np.bincount(y, minlength=3).tolist()
    ok = len(model_keys) == 2 * n_models and len(y) == 1000 and z['B'].shape == (1000, 4)
    record('A4', 'Saved test predictions complete', 'PASS' if ok else 'FAIL',
           f"{len(model_keys) // 2} model predictions (expected {n_models}), {len(dep_keys) // 2} deployed files, "
           f"1000 test labels (classes {counts})", class_counts=counts, deployed=sorted({k.split('|')[0] for k in dep_keys}))


# ------------------------------------------------------------------------------------------------
# B. Results table, final table, seed mean vs deployed checkpoint
# ------------------------------------------------------------------------------------------------
def per_run_test_metrics(frozen, z):
    y, B = z['y'], z['B']
    rows = []
    for name, e in frozen['configurations'].items():
        for s in e['seeds']:
            bx = z[f'{name}|{s}|boxes']
            if e['square']:
                bx = square_boxes(bx)
            m, io = summarise(z[f'{name}|{s}|logits'], bx, y, B)
            io64 = iou64(bx, B)
            acc = float((z[f'{name}|{s}|logits'].argmax(1) == y).mean())
            mt = runs.load_metrics(runs.source_name(name, 'full'), 'full', s)
            rows.append({'config': name, 'seed': s, **m, 'indep_accuracy': acc, 'indep_mean_IoU': float(io64.mean()),
                         'indep_IoU_ge_0.5': float((io64 >= 0.5).mean()), 'indep_IoU_ge_0.75': float((io64 >= 0.75).mean()),
                         'max_iou_diff_f32_vs_f64': float(np.abs(io - io64).max()),
                         'train_time_s': mt['train_time_s'], 'parameters': mt['parameters']})
    return pd.DataFrame(rows)


def parse_comment(c):
    out = {}
    m = re.search(r'validation mean IoU ([0-9.]+) ± ([0-9.]+), accuracy ([0-9.]+) \((\d+) seeds', c or '')
    if m:
        out.update(val_mean=float(m.group(1)), val_sd=float(m.group(2)), val_acc=float(m.group(3)), val_n=int(m.group(4)))
    m = re.search(r'TEST: mean of (\d+) full-data retrains \(seeds ([0-9,]+)\), mean IoU SD ([0-9.]+)', c or '')
    if m:
        out.update(test_n=int(m.group(1)), test_seeds=m.group(2), test_sd=float(m.group(3)))
    m = re.search(r'decision: (.*)$', c or '')
    if m:
        out['decision'] = m.group(1).strip()
    return out


def check_template(frozen, per_run):
    tpl = pd.read_csv(os.path.join(ROOT, 'results_template.csv'))
    problems, rows = [], []
    # row 0: run 1 of the unchanged baseline.py (Phase 1). outputs/baseline_results.json is rewritten by
    # every baseline.py run and holds run 2 (identical metrics, 17.5 s instead of 17.6 s)
    b = read_json('outputs/baseline/run_1_results.json')['results']
    r0 = tpl.iloc[0]
    for col, key in [('class_accuracy', 'class accuracy'), ('mean_IoU', 'mean IoU'), ('IoU_ge_0.5', 'IoU >= 0.5'),
                     ('IoU_ge_0.75', 'IoU >= 0.75'), ('training_time_s', 'training time (s)'), ('parameters', 'parameters')]:
        if not math.isclose(float(r0[col]), float(b[key]), abs_tol=1e-9):
            problems.append(f'row 0 {col}: table {r0[col]} vs baseline_results.json {b[key]}')
    g = per_run.groupby('config', sort=False)
    dec = fe.decisions()
    rec = read_json('outputs/phase4/selection.json')['recommended']
    rid = 0
    for name, cfg in experiments.REGISTRY.items():
        if cfg['phase'] < 2:
            continue
        rid += 1
        t = tpl[tpl['id'] == rid]
        if len(t) != 1:
            problems.append(f'row {rid} ({name}) missing')
            continue
        t = t.iloc[0]
        if not str(t['description']).startswith(f'{name}:'):
            problems.append(f"row {rid}: description '{t['description']}' does not name {name}")
        info = parse_comment(t['comment'])
        row = {'id': rid, 'config': name, 'kept': t['kept(yes/no)']}
        # parameters: rebuilt model, run records and table
        n_built = count_parameters(build_model(cfg['model']))
        row['parameters_rebuilt'] = n_built
        if int(t['parameters']) != n_built:
            problems.append(f'row {rid} ({name}): parameters {t["parameters"]} vs rebuilt model {n_built}')
        if name in g.groups:
            d = g.get_group(name)
            for k in METRICS:
                v = round(float(d[k].mean()), 4)
                row[f'test_{k}'] = v
                if not math.isclose(v, float(t[k]), abs_tol=1e-9):
                    problems.append(f'row {rid} ({name}) {k}: table {t[k]} vs recomputed {v}')
                v64 = float(d[f'indep_{k}' if k != 'class_accuracy' else 'indep_accuracy'].mean())
                if abs(v64 - float(d[k].mean())) > 2e-6 + (0.0011 if k.startswith('IoU_ge') else 0):
                    problems.append(f'row {rid} ({name}) {k}: float64 IoU gives {v64:.6f}')
            tt = round(float(d['train_time_s'].mean()), 1)
            row['train_time_s'] = tt
            if not math.isclose(tt, float(t['training_time_s']), abs_tol=1e-9):
                problems.append(f'row {rid} ({name}) training time: table {t["training_time_s"]} vs runs {tt}')
            sd = float(d['mean_IoU'].std(ddof=1))
            if 'test_sd' not in info or abs(info['test_sd'] - sd) > 6e-5:
                problems.append(f'row {rid} ({name}) test SD: comment {info.get("test_sd")} vs {sd:.4f}')
            if info.get('test_n') != len(d):
                problems.append(f'row {rid} ({name}) test n: comment {info.get("test_n")} vs {len(d)}')
        else:
            if pd.notna(t['mean_IoU']):
                problems.append(f'row {rid} ({name}) has test numbers but no frozen full-data models')
        v = report.summary_row(name)
        if v is not None:
            row.update(val_mean=v['mean_IoU_mean'], val_sd=v['mean_IoU_sd'], val_acc=v['class_accuracy_mean'],
                       val_n=v['n_seeds'])
            if ('val_mean' not in info or abs(info['val_mean'] - v['mean_IoU_mean']) > 6e-5
                    or abs(info['val_acc'] - v['class_accuracy_mean']) > 6e-5 or info['val_n'] != v['n_seeds']
                    or (not math.isnan(v['mean_IoU_sd']) and abs(info['val_sd'] - v['mean_IoU_sd']) > 6e-5)):
                problems.append(f'row {rid} ({name}) validation summary in the comment differs: {info} vs {v["mean_IoU_mean"]:.4f}')
        d_rec = dec.get(name, '')
        row['decision_recorded'] = info.get('decision', '')
        # the "kept" convention of fill_template
        if cfg['phase'] == 4 and cfg['category'] in ('student', 'distilled'):
            exp_kept = 'yes' if name == rec else 'no'
        else:
            exp_kept = 'yes' if (d_rec.startswith('keep') or d_rec in ('reference', 'selected', 'recommended')) else 'no'
        if t['kept(yes/no)'] != exp_kept:
            problems.append(f'row {rid} ({name}) kept={t["kept(yes/no)"]}, expected {exp_kept}')
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'recomputed_template.csv'), index=False, float_format='%.6g')
    n_test = int(df['test_mean_IoU'].notna().sum()) if 'test_mean_IoU' in df else 0
    record('B1', 'results_template.csv: all 61 rows re-derived', 'FAIL' if problems else 'PASS',
           f'{len(tpl)} rows: row 0 = baseline.py output; {n_test} rows with test means re-computed from saved '
           f'predictions (also with an independent float64 IoU), {len(df) - n_test} rows without test results; '
           f'parameters rebuilt for all {len(df)}; validation summaries and kept flags re-derived',
           problems=problems, rows_with_test=n_test, rows=len(tpl))
    return df


def check_final_table(frozen, per_run, z):
    fc = pd.read_csv(os.path.join(OUT_FINAL, 'final_comparison.csv'))
    summ = pd.read_csv(os.path.join(OUT_FINAL, 'test_summary.csv')).set_index('config')
    dep = pd.read_csv(os.path.join(OUT_FINAL, 'test_deployed_models.csv')).set_index('file')
    bench = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')).set_index('config')
    problems = []
    g = per_run.groupby('config')
    for _, r in fc.iterrows():
        name = r['config'] if isinstance(r['config'], str) else None
        if r['group'] in ('quantised', 'recommended (deployed)'):
            f = 'models/recommended_int8.onnx' if r['group'] == 'quantised' else 'models/recommended.onnx'
            lg, bx = z[f'deployed:{f}|logits'], z[f'deployed:{f}|boxes']
            m, _ = summarise(lg, bx, z['y'], z['B'])
            for k, col in [('class_accuracy', 'accuracy'), ('mean_IoU', 'mean_IoU'), ('IoU_ge_0.5', 'IoU_ge_0.5'),
                           ('IoU_ge_0.75', 'IoU_ge_0.75')]:
                if abs(m[k] - r[col]) > 1e-6 or abs(dep.loc[f, k] - r[col]) > 1e-6:
                    problems.append(f'{f} {k}')
            if abs(os.path.getsize(os.path.join(ROOT, f)) / 1024 / r['size_kB'] - 1) > 1e-5:
                problems.append(f'{f} size')
            continue
        if not name:
            continue
        d = g.get_group(name)
        for k, col in [('class_accuracy', 'accuracy'), ('mean_IoU', 'mean_IoU'), ('IoU_ge_0.5', 'IoU_ge_0.5'),
                       ('IoU_ge_0.75', 'IoU_ge_0.75')]:
            if abs(float(d[k].mean()) - r[col]) > 1e-6 or abs(summ.loc[name, f'{k}_mean'] - r[col]) > 1e-6:
                problems.append(f'{name} {k}')
        if name in bench.index:
            if abs(bench.loc[name, 'onnx_fp32_median_ms'] - r['latency_ms']) > 1e-9:
                problems.append(f'{name} latency')
            if abs(bench.loc[name, 'onnx_fp32_bytes'] / 1024 / r['size_kB'] - 1) > 1e-5:     # CSV keeps 6 digits
                problems.append(f'{name} size')
        if int(r['parameters']) != count_parameters(build_model(experiments.get(name)['model'])):
            problems.append(f'{name} parameters')
    record('B2', 'final_comparison.csv traced to predictions, benchmark and run records', 'FAIL' if problems else 'PASS',
           f'{len(fc)} rows: test metrics, sizes, latencies and parameters match their sources', problems=problems)


def check_seed_mean_vs_deployed(per_run, z):
    y, B = z['y'], z['B']
    out = {}
    for role, cfg_name in [('recommended', 'p4_s50_long'), ('teacher', 'p3_d')]:
        ref_lg, ref_bx = z[f'{cfg_name}|0|logits'], z[f'{cfg_name}|0|boxes']
        row = {}
        for kind in ['pt', 'onnx', 'int8']:
            f = f'models/{role}.pt' if kind == 'pt' else f'models/{role}{"_int8" if kind == "int8" else ""}.onnx'
            lg, bx = z[f'deployed:{f}|logits'], z[f'deployed:{f}|boxes']
            m, _ = summarise(lg, bx, y, B)
            row[kind] = {**{k: round(v, 4) for k, v in m.items()},
                         'max_abs_box_diff_px_vs_frozen_seed0': float(np.abs(bx - ref_bx).max() * 64),
                         'class_agreement_vs_frozen_seed0': float((lg.argmax(1) == ref_lg.argmax(1)).mean())}
        d = per_run[per_run['config'] == cfg_name]
        row['seed_mean'] = {k: round(float(d[k].mean()), 4) for k in METRICS}
        row['seed_sd_mean_IoU'] = round(float(d['mean_IoU'].std(ddof=1)), 4)
        row['seeds'] = {int(s): round(float(v), 4) for s, v in zip(d['seed'], d['mean_IoU'])}
        out[role] = row
    r = out['recommended']
    ok = (r['onnx']['max_abs_box_diff_px_vs_frozen_seed0'] < 1e-3 and r['onnx']['class_agreement_vs_frozen_seed0'] == 1
          and r['pt']['max_abs_box_diff_px_vs_frozen_seed0'] == 0)
    record('B3', 'Deployed checkpoint vs three-seed mean', 'PASS' if ok else 'FAIL',
           f"recommended.onnx (seed 0): accuracy {r['onnx']['class_accuracy']:.4f}, mean IoU {r['onnx']['mean_IoU']:.4f}; "
           f"three full-data seeds: {r['seed_mean']['mean_IoU']:.4f} ± {r['seed_sd_mean_IoU']:.4f} "
           f"(seeds {r['seeds']}); ONNX vs frozen seed-0 checkpoint: max box difference "
           f"{r['onnx']['max_abs_box_diff_px_vs_frozen_seed0']:.2e} px", **out)
    return out


# ------------------------------------------------------------------------------------------------
# C. Data separation
# ------------------------------------------------------------------------------------------------
def all_run_dirs(kind='runs'):
    return sorted(p for p in glob.glob(os.path.join(runs.EXP_DIR, kind, '*', '*_s*')) if runs.is_done(p))


def check_fingerprints():
    X, y, B = data.training_pool()
    tr, va = data.stratified_split(y)
    fp = {'dev': data.fingerprint(X[tr], y[tr], B[tr]), 'full': data.fingerprint(X, y, B)}
    bad, n, sizes = [], 0, set()
    for kind in ('runs', 'timing'):
        for p in all_run_dirs(kind):
            with open(os.path.join(p, 'metrics.json'), encoding='utf-8') as f:
                m = json.load(f)
            n += 1
            sizes.add((m['split'], m['n_train'], m['n_val']))
            if m['data_fingerprint'] != fp[m['split']]:
                bad.append(rel(p))
    record('C1', 'Every run trained on the regenerated training images (data fingerprints)', 'FAIL' if bad else 'PASS',
           f'{n - len(bad)}/{n} finished runs match the local regeneration of make_shapes(6000, seed=0); '
           f'(split, n_train, n_val) seen: {sorted(sizes)}', mismatches=bad, fingerprints=fp)


def check_dev_split():
    X, y, B = data.training_pool()
    tr, va = data.stratified_split(y)
    saved = read_json('outputs/experiments/split_indices.json')
    problems = []
    if len(set(tr) & set(va)) or len(tr) + len(va) != 6000 or len(va) != 1000:
        problems.append('train/validation indices overlap or do not cover the pool')
    if list(map(int, va)) != list(saved['val_idx']):
        problems.append('split_indices.json differs from stratified_split()')
    shares = {'pool': np.bincount(y, minlength=3).tolist(), 'validation': np.bincount(y[va], minlength=3).tolist()}
    n_npz, bad = 0, []
    for p in all_run_dirs('runs'):
        f = os.path.join(p, 'val_predictions.npz')
        if os.path.exists(f):
            n_npz += 1
            if not np.array_equal(np.load(f)['val_idx'], va):
                bad.append(rel(p))
    problems += [f'val_idx differs: {b}' for b in bad]
    record('C2', 'Fixed, stratified, disjoint validation split used by every development run',
           'FAIL' if problems else 'PASS',
           f'5000 / 1000 split (seed 4216), class counts {shares}; the saved validation indices of all {n_npz} '
           'development runs equal the split', problems=problems, class_counts=shares)


TEST_PATTERNS = [re.compile(r'make_shapes\([^)]*seed\s*=\s*1\b'), re.compile(r'make_shapes\(\s*1000\s*,\s*1\s*\)'),
                 re.compile(r'\bTEST_SEED\b'), re.compile(r'load_test\(')]


def check_test_separation(z):
    hits = []
    for p in sorted(glob.glob(os.path.join(ROOT, '**', '*.py'), recursive=True)):
        r = rel(p)
        if r.startswith(('.venv/', '.venv-app/', 'dist/', 'tools/audit_project.py')) or '/__pycache__/' in r:
            continue
        with open(p, encoding='utf-8', errors='replace') as f:
            for i, line in enumerate(f, 1):
                if any(pt.search(line) for pt in TEST_PATTERNS):
                    hits.append(f'{r}:{i}: {line.strip()[:110]}')
    # where the test seed may appear: the unchanged course baseline and the Phase 1 scripts (descriptive, before any
    # model development), the locked and logged loader, and the scripts that call that loader
    roles = {'baseline.py': 'course baseline (evaluates on the test set by design; unchanged)',
             'reproduce_baseline.py': 'Phase 1: runs the unchanged baseline.py',
             'verify_metrics.py': 'Phase 1: independent re-computation of the baseline metrics',
             'analysis.py': 'Phase 1, Task 1: data-set statistics and integrity checks (no model involved)',
             'shapevision/data.py': 'the locked loader (refuses before the freeze, logs every access)',
             'final_evaluation.py': 'the single logged evaluation',
             'enhanced.py': 'end-to-end reproduction; reads the test set only through the logged loader',
             'tests/': 'unit test of the lock (skips after the freeze)',
             'shapevision_ai/synthetic.py': 'the application generator: names seed 1 only to refuse it (checked below)',
             'dashboard/views/dataset_explorer.py': 'a help text that explains why the test images are not shown'}
    unexpected = [h for h in hits if not h.split(':')[0].startswith(tuple(roles))]
    # the application must not be able to make the test images: every public function refuses seed 1
    from shapevision_ai import synthetic
    makers = {'make_scene': lambda: synthetic.make_scene(1), 'make_batch': lambda: synthetic.make_batch(1, 1),
              'iter_scenes': lambda: next(synthetic.iter_scenes(1, 1))}
    for name, call in makers.items():
        try:
            call()
            unexpected.append(f'shapevision_ai/synthetic.py: {name} accepts the test seed')
        except ValueError:
            pass
    # label-level overlap: no test label equals a training label (continuous random values)
    X, y, B = data.training_pool()
    train_rows = {tuple(np.round(np.r_[c, b], 7)) for c, b in zip(y, B)}
    dup = sum(tuple(np.round(np.r_[c, b], 7)) in train_rows for c, b in zip(z['y'], z['B']))
    record('C3', 'Test set used only through the logged loader; no overlap with training labels',
           'FAIL' if (unexpected or dup) else 'PASS',
           f'{len(hits)} code references to the test seed, {len(unexpected)} unexpected. Expected: the unchanged baseline and three '
           f'Phase 1 scripts (descriptive, no model selection), the locked loader and its two callers, a unit test, and the '
           f'application generator, which refuses the seed; '
           f'{dup} of 1000 test labels equal a training label', references=hits, unexpected=unexpected, roles=roles,
           duplicate_labels=int(dup))


# ------------------------------------------------------------------------------------------------
# D. Selection rules
# ------------------------------------------------------------------------------------------------
def check_decision_rule():
    rows, mismatches, screening = [], [], []
    for t in fe.DECISION_TABLES:
        df = pd.read_csv(os.path.join(ROOT, t))
        if 'decision' not in df:
            continue
        for _, r in df.iterrows():
            if not isinstance(r.get('reference'), str) or not isinstance(r.get('decision'), str):
                continue
            if r['decision'].startswith('screening'):
                screening.append(r['config'])
                continue
            c = report.compare(r['config'], r['reference'])
            rows.append({'table': t, 'config': r['config'], 'reference': r['reference'], 'recorded': r['decision'],
                         'recomputed': c['decision'], 'n': c['n'], 'delta': c.get('delta'), 'se': c.get('se')})
            if c['decision'] != r['decision']:
                mismatches.append(f"{t}: {r['config']} recorded '{r['decision']}', rule gives '{c['decision']}' (n={c['n']})")
    record('D1', 'Pre-registered keep/reject rule re-applied to every judged comparison', 'FAIL' if mismatches else 'PASS',
           f'{len(rows) - len(mismatches)}/{len(rows)} recorded decisions reproduced from the run records; '
           f'{len(screening)} two-seed screening runs are not judged by the rule (checked in D1b)',
           mismatches=mismatches, comparisons=rows, screening=screening)
    # D1b: stage C screening -> the 3 largest paired gains on seeds 0-1 are completed and judged
    import phase3_report as p3
    gains = []
    for n in p3.STAGE_C:
        d = report.seed_values(n, 'mean_IoU', [0, 1]) - report.seed_values(p3.C, 'mean_IoU', [0, 1])
        gains.append({'config': n, 'gain_seeds_0_1': float(d.mean()), 'seeds': runs.finished_seeds(n)})
    gains.sort(key=lambda g: -g['gain_seeds_0_1'])
    top3 = [g['config'] for g in gains[:3]]
    completed = sorted(g['config'] for g in gains if len(g['seeds']) >= 3)
    record('D1b', 'Stage C screening: the three largest 2-seed gains were completed', 'PASS' if sorted(top3) == completed else 'FAIL',
           'ranking by paired gain on seeds 0-1: ' + ', '.join(f"{g['config']} {g['gain_seeds_0_1']:+.4f}" for g in gains[:5])
           + f'; completed to 3 seeds: {completed}', ranking=gains)
    return rows


def check_teacher():
    t = read_json('outputs/phase3/teacher.json')
    rows = t['candidates']
    recomputed = []
    for r in rows:
        v = report.seed_values(r['config'], 'mean_IoU', [0, 1, 2]).mean()
        a = report.seed_values(r['config'], 'class_accuracy', [0, 1, 2]).mean()
        recomputed.append({'config': r['config'], 'mean_IoU': float(v), 'class_accuracy': float(a)})
    acc_c = recomputed[0]['class_accuracy']
    elig = [r for r in recomputed if r['class_accuracy'] >= 0.99 and r['class_accuracy'] >= acc_c - 0.005]
    best = max(elig, key=lambda r: r['mean_IoU'])['config']
    record('D2', 'Teacher rule (highest validation IoU among C, kept stage-C changes and stage D)',
           'PASS' if best == t['config'] else 'FAIL',
           f"rule gives {best}; recorded {t['config']} (validation mean IoU "
           f"{max(r['mean_IoU'] for r in elig):.4f})", candidates=recomputed)


def check_phase4_rule():
    sel = read_json('outputs/phase4/selection.json')
    teacher = sel['teacher']
    p4 = [n for n, c in experiments.REGISTRY.items() if c['phase'] == 4]
    rows = []
    for name in dict.fromkeys(['p2_baseline', 'p3_comb', teacher] + p4):
        v = report.summary_row(name)
        if v is not None:
            rows.append({'config': name, 'parameters': v['parameters'], 'val_mean_IoU': v['mean_IoU_mean'],
                         'val_sd': v['mean_IoU_sd'], 'val_accuracy': v['class_accuracy_mean'], 'n': v['n_seeds'],
                         'phase4': name in p4})
    df = pd.DataFrame(rows)
    best = df['val_mean_IoU'].max()
    best_cfg = df.loc[df['val_mean_IoU'].idxmax(), 'config']
    el = df[(df.val_mean_IoU >= 0.90) & (df.val_mean_IoU >= best - 0.010) & (df.val_accuracy >= 0.99) & df.phase4]
    rec = el.sort_values('parameters').iloc[0]['config'] if len(el) else None
    # the other reading of "the best model" (best compact model), recorded as a correction in PHASE_4_RESULTS §7.2
    st = df[df.phase4]
    best_s = st['val_mean_IoU'].max()
    el_s = st[(st.val_mean_IoU >= 0.90) & (st.val_mean_IoU >= best_s - 0.010) & (st.val_accuracy >= 0.99)]
    rec_s = el_s.sort_values('parameters').iloc[0]['config'] if len(el_s) else None
    # the same rule before p4_s50_long existed (the state when p4_s50 was chosen for the training-package test)
    st0 = st[st.config != 'p4_s50_long']
    b0 = st0['val_mean_IoU'].max()
    el0 = st0[(st0.val_mean_IoU >= 0.90) & (st0.val_mean_IoU >= b0 - 0.010) & (st0.val_accuracy >= 0.99)]
    el0_t = st0[(st0.val_mean_IoU >= 0.90) & (st0.val_mean_IoU >= best - 0.010) & (st0.val_accuracy >= 0.99)]
    ok = rec == sel['recommended'] and list(el['config']) == sel['eligible'] and best_cfg == teacher
    record('D3', 'Phase 4 deployment rule (smallest model with val. IoU >= 0.90, within 0.010 of the best, acc. >= 0.99)',
           'PASS' if ok else 'FAIL',
           f'best = {best_cfg} ({best:.4f}); eligible {list(el["config"])} -> {rec} (recorded {sel["recommended"]}). '
           f'Reading "best compact model" gives {rec_s}. Before p4_s50_long existed: vs teacher -> '
           f'{list(el0_t["config"]) or "none"}; vs best compact ({b0:.4f}) -> '
           f'{el0.sort_values("parameters").iloc[0]["config"] if len(el0) else None}',
           table=rows, best=float(best), eligible=list(el['config']), recommended=rec, reading_best_student=rec_s,
           before_long_vs_teacher=list(el0_t['config']), before_long_vs_student=list(el0.sort_values('parameters')['config']))


def check_int8_rule():
    v = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_int8_validation.csv'))
    rec = read_json('outputs/phase4/selection.json')['recommended']
    d = v[v.config == rec]
    drop = float(d['onnx_fp32_mean_IoU'].mean() - d['onnx_int8_mean_IoU'].mean())
    acc = float(d['onnx_int8_class_accuracy'].mean())
    ok_rule = drop <= 0.005 and acc >= 0.99
    deployed = read_json('outputs/phase4/selection.json')['int8_deployed']
    record('D4', 'INT8 deployment rule (validation drop <= 0.005, accuracy >= 0.99)',
           'PASS' if ok_rule == deployed else 'FAIL',
           f'{rec}: FP32 {d["onnx_fp32_mean_IoU"].mean():.4f} -> INT8 {d["onnx_int8_mean_IoU"].mean():.4f} '
           f'(drop {drop:.4f}, seeds {sorted(d.seed)}), INT8 accuracy {acc:.4f}: rule '
           f'{"passed" if ok_rule else "failed"}; INT8 deployed = {deployed}', drop=drop, int8_accuracy=acc,
           per_seed=d[['seed', 'onnx_fp32_mean_IoU', 'onnx_int8_mean_IoU']].to_dict('records'))


# ------------------------------------------------------------------------------------------------
# E. Configurations and environment
# ------------------------------------------------------------------------------------------------
def check_configs():
    r = subprocess.run([sys.executable, '-m', 'shapevision.experiments', '--check'], cwd=ROOT, capture_output=True,
                       text=True)
    in_sync = r.returncode == 0
    bad_hash, differs, n, envs = [], [], 0, {}
    for kind in ('runs', 'timing'):
        for p in all_run_dirs(kind):
            name = os.path.basename(os.path.dirname(p))
            cpath = os.path.join(p, 'config.json')
            with open(os.path.join(p, 'metrics.json'), encoding='utf-8') as f:
                m = json.load(f)
            key = (m.get('platform') or '?', m.get('gpu') or 'cpu', m.get('torch'), m.get('numpy'))
            envs[key] = envs.get(key, 0) + 1
            if not os.path.exists(cpath):
                continue
            n += 1
            with open(cpath, encoding='utf-8') as f:
                c = json.load(f)
            if config_hash(c) != m['config_hash']:
                bad_hash.append(rel(p))
            if name in experiments.REGISTRY and c != experiments.get(name):
                keys = sorted(k for k in set(c) | set(experiments.get(name)) if c.get(k) != experiments.get(name).get(k))
                differs.append(f'{rel(p)}: {keys}')
    status = 'PASS' if in_sync and not bad_hash and not differs else ('WARN' if in_sync and not bad_hash else 'FAIL')
    record('E1', 'Configurations reproducible (configs/ = registry; each run kept its exact configuration)', status,
           f'configs/ in sync: {in_sync}; {n - len(bad_hash)}/{n} run configurations match their recorded hash; '
           f'{len(differs)} differ from the current registry', differences=differs[:40], n_differ=len(differs),
           hash_mismatch=bad_hash, environments={' | '.join(map(str, k)): v for k, v in envs.items()},
           check_output=(r.stdout + r.stderr)[-400:])


# ------------------------------------------------------------------------------------------------
# F. Sizes, parameters, ONNX
# ------------------------------------------------------------------------------------------------
def check_sizes():
    man = read_json('models/manifest.json')
    rows, problems = [], []
    base_params = count_parameters(build_model(experiments.get('p2_baseline')['model']))
    bench = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')).set_index('config')
    for e in man['models']:
        model = build_model(experiments.get(e['config'])['model'])
        n = count_parameters(model)
        if n != e['parameters']:
            problems.append(f"{e['role']} parameters")
        r = {'role': e['role'], 'config': e['config'], 'parameters': n, 'MACs': count_macs(model),
             'fp32_theory_bytes': 4 * n, 'int8_theory_bytes': n}
        for k in ('pytorch', 'onnx_fp32', 'onnx_int8'):
            size = os.path.getsize(os.path.join(ROOT, 'models', e[k]))
            r[f'{k}_bytes'] = size
            if size != e['bytes'][k]:
                problems.append(f"{e[k]} size {size} vs manifest {e['bytes'][k]}")
        r['onnx_fp32_weight_bytes'] = deploy.onnx_weight_bytes(os.path.join(ROOT, 'models', e['onnx_fp32']))
        r['onnx_int8_weight_bytes'] = deploy.onnx_weight_bytes(os.path.join(ROOT, 'models', e['onnx_int8']))
        rows.append(r)
    rec = next(r for r in rows if r['role'] == 'recommended')
    base_onnx = int(bench.loc['p2_baseline', 'onnx_fp32_bytes'])
    ratios = {'parameter_reduction_vs_baseline': 1 - rec['parameters'] / base_params,
              'fp32_file_reduction_vs_baseline_onnx': 1 - rec['onnx_fp32_bytes'] / base_onnx,
              'baseline_params': base_params, 'baseline_onnx_bytes': base_onnx,
              'macs_baseline': count_macs(build_model(experiments.get('p2_baseline')['model'])),
              'macs_reduction_vs_baseline': 1 - rec['MACs'] / count_macs(build_model(experiments.get('p2_baseline')['model']))}
    record('F1', 'Parameter counts, MACs and file sizes', 'FAIL' if problems else 'PASS',
           f"recommended: {rec['parameters']:,} parameters ({ratios['parameter_reduction_vs_baseline']:.1%} fewer than "
           f"{base_params:,}), {rec['MACs'] / 1e6:.2f} M MACs; FP32 theory {rec['fp32_theory_bytes']:,} B vs ONNX file "
           f"{rec['onnx_fp32_bytes']:,} B ({rec['onnx_fp32_bytes'] / 1024:.1f} KiB); INT8 theory {rec['int8_theory_bytes']:,} B "
           f"vs file {rec['onnx_int8_bytes']:,} B ({rec['onnx_int8_bytes'] / 1024:.1f} KiB, weight tensors "
           f"{rec['onnx_int8_weight_bytes']:,} B)", models=rows, ratios=ratios, problems=problems)
    return rows, ratios


def check_onnx():
    import onnx
    X = __import__('shapes').make_shapes(64, seed=2026)[0]
    rows, problems = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, 'models', '*.onnx'))):
        m = onnx.load(f)
        onnx.checker.check_model(m)
        ins = [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type)
               for i in m.graph.input]
        outs = [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
        meta = sum(len(n.metadata_props) for n in m.graph.node) + len(m.graph.value_info)
        with open(f, 'rb') as fh:
            raw = fh.read()
        paths = any(s in raw for s in (b'C:\\', b'C:/', b'/home/', b'/Users/', b'site-packages'))
        lg, bx = deploy.onnx_predict(f, X)
        pt = f.replace('_int8', '').replace('.onnx', '.pt')
        tl, tb = predict(load_model(pt)[0], X, 'cpu')
        r = {'file': rel(f), 'opset': [o.version for o in m.opset_import if o.domain in ('', 'ai.onnx')],
             'inputs': ins, 'outputs': outs, 'debug_metadata_entries': meta, 'contains_paths': paths,
             'max_abs_box_diff_px_vs_pytorch': float(np.abs(bx - tb).max() * 64),
             'class_agreement_vs_pytorch': float((lg.argmax(1) == tl.argmax(1)).mean()),
             'max_abs_logit_diff': float(np.abs(lg - tl).max())}
        rows.append(r)
        if ins[0][0] != 'image' or ins[0][1][1:] != [1, 64, 64] or ins[0][2] != 1 or paths or meta:
            problems.append(rel(f))
        if '_int8' not in f and (r['max_abs_box_diff_px_vs_pytorch'] > 1e-3 or r['class_agreement_vs_pytorch'] < 1):
            problems.append(f'{rel(f)} differs from PyTorch')
    record('F2', 'ONNX files valid, path-free, and equal to PyTorch (64 demo images, seed 2026)',
           'FAIL' if problems else 'PASS',
           '; '.join(f"{os.path.basename(r['file'])}: max box diff {r['max_abs_box_diff_px_vs_pytorch']:.1e} px, "
                     f"class agreement {r['class_agreement_vs_pytorch']:.3f}" for r in rows), files=rows, problems=problems)


def check_latency():
    bench = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')).set_index('config')
    rec = read_json('outputs/phase4/selection.json')['recommended']
    now = deploy.latency_onnx(os.path.join(ROOT, 'models', 'recommended.onnx'), threads=1)
    then = float(bench.loc[rec, 'onnx_fp32_median_ms'])
    ratio = now['median_ms'] / then
    record('F3', 'Latency of the deployed file re-measured (ONNX Runtime, batch 1, 1 thread)',
           'PASS' if 0.5 < ratio < 2.0 else 'WARN',
           f"now {now['median_ms']:.3f} ms median ({now['p95_ms']:.3f} ms p95, {now['throughput_img_s']:.0f} img/s "
           f"batch 256) vs recorded {then:.3f} ms", now=now, recorded_ms=then)


# ------------------------------------------------------------------------------------------------
# G. Cost, H. documents, I. privacy, J. validation vs test
# ------------------------------------------------------------------------------------------------
def check_cost():
    jobs, checks = [], []
    with open(os.path.join(ROOT, 'outputs', 'modal', 'usage_ledger.jsonl'), encoding='utf-8') as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                (checks if e.get('type') == 'billing_check' else jobs).append(e)
    est = sum(e.get('estimated_cost_usd', 0) for e in jobs)
    last = jobs[-1].get('cumulative_estimated_usd')
    old = next(c for c in checks if 'workspace' not in c)
    new = [c for c in checks if 'workspace' in c][-1]
    actual = sum(old['app_cost_usd_by_app_id'].values()) + new['app_cost_total_usd']
    by_gpu = {}
    for e in jobs:
        k = e.get('gpu') or 'none'
        by_gpu[k] = by_gpu.get(k, 0) + e.get('jobs', 0)
    ok = actual <= 5.0 and abs(actual - new['project_total_actual_usd']) < 1e-3 and abs(est - last) < 0.01
    record('G1', 'Modal expenditure within the 5 USD budget', 'PASS' if ok else 'FAIL',
           f'{len(jobs)} ledger entries, {sum(by_gpu.values())} container jobs {by_gpu}; ledger estimate {est:.3f} USD; '
           f'billed app costs {sum(old["app_cost_usd_by_app_id"].values()):.4f} (first workspace) + '
           f'{new["app_cost_total_usd"]:.4f} (second) = {actual:.4f} USD', ledger_estimate=est, actual=actual,
           jobs_by_gpu=by_gpu)


def check_docs(ratios, seedinfo):
    r = seedinfo['recommended']
    claims = {
        'deployed test mean IoU 0.954': ['0.954'],
        'three-seed test mean 0.952': ['0.952'],
        'recommended parameters 44,326': ['44,326'],
        'parameter reduction 91.9 %': ['91.9'],
        'ONNX FP32 about 180 kB': ['180 kB', '180 KB', '179.9'],
        'latency 0.15 ms': ['0.15 ms', '0.148'],
        'baseline test mean IoU 0.836': ['0.836'],
        'reproduced baseline 0.8385': ['0.8385', '0.839'],
        'teacher test mean IoU 0.960': ['0.960', '0.9598'],
        'actual Modal cost 2.23 USD': ['2.23'],
        'INT8 file 61.5 kB': ['61.5'],
    }
    docs = ['README.md', 'HANDOFF.md', 'docs/PHASE_4_RESULTS.md']
    table = {}
    for d in docs:
        with open(os.path.join(ROOT, d), encoding='utf-8') as f:
            text = f.read()
        table[d] = {c: any(s in text for s in pats) for c, pats in claims.items()}
    # values the claims stand for, recomputed
    values = {'deployed test mean IoU': r['onnx']['mean_IoU'], 'three-seed mean': r['seed_mean']['mean_IoU'],
              'parameter reduction': round(ratios['parameter_reduction_vs_baseline'] * 100, 1)}
    # numbers that would contradict the record: superseded or wrong variants
    wrong = {r'0\.953\d* \(deployed': 'deployed mean IoU written as 0.953', r'44[,.]?3[0-9]{2}(?<!44,326)(?<!44326)': None}
    found = []
    for d in docs + ['docs/PHASE_2_RESULTS.md', 'docs/PHASE_3_RESULTS.md']:
        with open(os.path.join(ROOT, d), encoding='utf-8') as f:
            for i, line in enumerate(f, 1):
                for pat, label in wrong.items():
                    if label and re.search(pat, line):
                        found.append(f'{d}:{i}: {label}')
                if re.search(r'\b44,3\d\d\b', line) and '44,326' not in line:
                    found.append(f'{d}:{i}: parameter count other than 44,326')
    missing = [f'{d}: {c}' for d, t in table.items() for c, ok in t.items() if not ok]
    record('H1', 'Headline numbers present and consistent in the main documents', 'FAIL' if found else 'PASS',
           f'{sum(sum(t.values()) for t in table.values())} of {len(docs) * len(claims)} (document, claim) pairs present; '
           f'{len(found)} contradicting values', presence=table, missing=missing, contradictions=found, values=values)


def check_privacy():
    pats = {}
    home = os.path.expanduser('~')
    user = os.path.basename(home)
    pats['home folder path'] = re.compile(re.escape(home).encode(), re.I)
    pats['home folder path (/)'] = re.compile(re.escape(home.replace('\\', '/')).encode(), re.I)
    if len(user) >= 4:
        pats['user name'] = re.compile(re.escape(user).encode(), re.I)
    for i, s in enumerate(p.strip() for p in os.environ.get('AUDIT_PRIVATE_PATTERNS', '').split(',')):
        if s:
            pats[f'private pattern {i + 1}'] = re.compile(re.escape(s).encode(), re.I)
    pats['Modal token id'] = re.compile(rb'\bak-[A-Za-z0-9]{16,}')
    pats['Modal token secret'] = re.compile(rb'\bas-[A-Za-z0-9]{16,}')
    pats['token_secret key'] = re.compile(rb'token_secret\s*[=:]\s*["\']?[A-Za-z0-9-]{8,}')
    pats['API key (sk-)'] = re.compile(rb'\bsk-[A-Za-z0-9_-]{20,}')
    pats['GitHub token'] = re.compile(rb'\bghp_[A-Za-z0-9]{20,}')
    pats['AWS key'] = re.compile(rb'\bAKIA[0-9A-Z]{16}\b')
    skip_dirs = {'.venv', '.venv-app', 'dist', '.git', '__pycache__', '.pytest_cache', 'node_modules'}
    hits, n_files, n_bytes = {}, 0, 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            r = rel(p)
            if r == 'tools/audit_project.py':
                continue
            try:
                with open(p, 'rb') as f:
                    raw = f.read()
            except OSError:
                continue
            n_files += 1
            n_bytes += len(raw)
            for label, pat in pats.items():
                k = len(pat.findall(raw))
                if k:
                    hits.setdefault(label, {})[r] = k
    secrets = {k: v for k, v in hits.items() if 'token' in k.lower() or 'key' in k.lower()}
    status = 'FAIL' if secrets else ('WARN' if hits else 'PASS')
    paths = set().union(*[set(v) for k, v in hits.items() if k.startswith(('home', 'user'))], set())
    names = set().union(*[set(v) for k, v in hits.items() if k.startswith('private')], set())
    found = [f'{len(s)} files contain {what}' for s, what in [(paths, 'the home folder path or user name of this computer'),
                                                              (names, 'cloud account names')] if s]
    record('I1', 'Privacy and secrets scan (all project files except environments and built packages)', status,
           f'{n_files} files ({n_bytes / 1e6:.0f} MB) scanned; '
           + (f'CREDENTIALS in {len(secrets)} patterns; ' if secrets else 'no credentials; ')
           + ('; '.join(found) + ' (raw logs and records; the submission package holds redacted copies)' if found else
              'no personal strings'), hits=hits)
    return hits


def check_val_vs_test(per_run):
    rows = []
    for name in ['p2_baseline', 'p2_epochs30', 'p2_softargmax', 'p3_comb', 'p3_d', 'p4_s50', 'p4_s50_kd', 'p4_s50_long']:
        v = report.summary_row(name)
        d = per_run[per_run.config == name]
        rows.append({'config': name, 'val_mean_IoU': round(v['mean_IoU_mean'], 4), 'val_sd': round(v['mean_IoU_sd'], 4),
                     'val_n': v['n_seeds'], 'test_mean_IoU': round(float(d.mean_IoU.mean()), 4),
                     'test_sd': round(float(d.mean_IoU.std(ddof=1)), 4), 'test_n': len(d),
                     'test_minus_val': round(float(d.mean_IoU.mean()) - v['mean_IoU_mean'], 4)})
    gaps = [r['test_minus_val'] for r in rows]
    record('J1', 'Validation vs test (generalisation check; the test numbers were never used for selection)', 'INFO',
           f'test - validation mean IoU ranges from {min(gaps):+.4f} to {max(gaps):+.4f}; full-data retrains have 20 % '
           'more training images than the development runs', rows=rows)


# ------------------------------------------------------------------------------------------------
# K. Classification metrics (added after the freeze, calculated from the saved predictions)
# ------------------------------------------------------------------------------------------------
def check_classification(frozen, z):
    """Every value of outputs/classification/ once more: from the original prediction files, with scikit-learn only."""
    from sklearn import metrics as sk
    folder = os.path.join(ROOT, 'outputs', 'classification')
    table = pd.read_csv(os.path.join(folder, 'runs.csv')).set_index(['split', 'config', 'run'])
    per = pd.read_csv(os.path.join(folder, 'per_class.csv')).set_index(['split', 'config', 'run', 'class'])
    items = [('test', c, f'seed {s}', z['y'], z[f'{c}|{s}|logits']) for c, e in frozen['configurations'].items() for s in e['seeds']]
    items += [('test', k[len('deployed:'):-len('|logits')], 'file', z['y'], z[k]) for k in z.files if k.startswith('deployed:') and k.endswith('.onnx|logits')]
    y = data.training_pool()[1]
    for c in experiments.REGISTRY:
        for s in runs.finished_seeds(c, 'dev'):
            idx, logits, _ = runs.load_predictions(c, 'dev', s)
            items.append(('validation', c, f'seed {s}', y[idx], logits))
    names, worst, problems = ['circle', 'square', 'triangle'], 0.0, []
    for split, c, r, t, logits in items:
        p, row = logits.argmax(1), table.loc[(split, c, r)]
        M = sk.confusion_matrix(t, p, labels=[0, 1, 2])
        if [int(row[f'{a}>{b}']) for a in names for b in names] != M.ravel().tolist():
            problems.append(f'{split} {c} {r}: confusion matrix')
        gaps = [abs(row['accuracy'] - sk.accuracy_score(t, p))]
        for a in ('macro', 'weighted'):
            v = sk.precision_recall_fscore_support(t, p, average=a, zero_division=0)
            gaps += [abs(row[f'{a}_{k}'] - x) for k, x in zip(('precision', 'recall', 'f1'), v)]
        v = np.array(sk.precision_recall_fscore_support(t, p, average=None, labels=[0, 1, 2], zero_division=0)).T
        gaps.append(float(np.abs(per.loc[[(split, c, r, k) for k in names], ['precision', 'recall', 'f1', 'support']].to_numpy() - v).max()))
        worst = max(worst, *map(float, gaps))
    if len(items) != len(table) or worst > 1e-7:                         # the CSV files keep eight digits
        problems.append(f'{len(items)} runs in the files, {len(table)} in the table; largest difference {worst:.1e}')
    record('K1', 'Classification metrics re-derived from the prediction files with scikit-learn', 'FAIL' if problems else 'PASS',
           f"{len(items)} runs ({sum(i[0] == 'test' for i in items)} test, {sum(i[0] == 'validation' for i in items)} validation): confusion matrices identical; "
           f'accuracy, precision, recall, F1, support and averages differ by at most {worst:.0e} (rounding in the CSV files)', problems=problems)


def check_classification_text():
    """The tables of docs/CLASSIFICATION_METRICS.md and Table 6 of the report (if the Word file is there) against the data."""
    import html
    import zipfile
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import classification_metrics as t
    folder = os.path.join(ROOT, 'outputs', 'classification')
    s, per = pd.read_csv(os.path.join(folder, 'summary.csv')), pd.read_csv(os.path.join(folder, 'per_class.csv'))
    show, problems = [*t.MAIN, *t.FAILED], []
    with open(os.path.join(ROOT, 'docs', 'CLASSIFICATION_METRICS.md'), encoding='utf-8') as f:
        doc = f.read()
    for split in ('test', 'validation'):
        for lines in (t.averages(s, split, show), t.classes(s, per, split, show)):
            problems += [f'document, {split}: {line}' for line in lines if line not in doc]
    report_file, note = os.path.join(ROOT, 'submission', 'ShapeVision_Report.docx'), 'report not in this copy of the project'
    if os.path.isfile(report_file):
        with zipfile.ZipFile(report_file) as f:
            xml = f.read('word/document.xml').decode('utf-8')

        def cells(row):
            return [html.unescape(''.join(re.findall(r'<w:t(?: [^>]*)?>(.*?)</w:t>', c, flags=re.S))).strip() for c in re.findall(r'<w:tc>.*?</w:tc>', row, flags=re.S)]
        tables = [[cells(r) for r in re.findall(r'<w:tr[ >].*?</w:tr>', x, flags=re.S)] for x in re.findall(r'<w:tbl>.*?</w:tbl>', xml, flags=re.S)]
        found = [x for x in tables if x[0][:2] == ['Model', 'Valid. F1']]
        q, f1 = s.set_index(['split', 'config']), per.groupby(['split', 'config', 'class']).f1.mean()
        want = []
        for c in ('p2_baseline', 'p3_comb', 'p3_d', 'p4_s50_long', 'p4_s25', 'p4_d25'):
            r = q.loc[('test', c)]
            values = [q.loc[('validation', c)].macro_f1_mean, r.macro_precision_mean, r.macro_recall_mean, r.macro_f1_mean, r.weighted_f1_mean,
                      *(f1['test', c, k] for k in ('circle', 'square', 'triangle'))]
            want.append([f'{v:.4f}' for v in values] + [f'{int(r.wrong):,} / {int(r.images):,}'])
        if len(found) != 1 or [x[1:] for x in found[0][1:]] != want:
            problems.append('report: Table 6 is missing or differs from the data')
        note = 'all 54 numbers of Table 6 in the report are right'
    record('K2', 'Classification tables in the document and in the report equal the data', 'FAIL' if problems else 'PASS',
           f'docs/CLASSIFICATION_METRICS.md: 4 tables (averages and classes, test and validation) with {len(show)} models each; {note}' if not problems else '; '.join(problems[:3]), problems=problems)


OUT_FINAL = os.path.join(ROOT, 'outputs', 'final')


def write_report():
    lines = ['# Audit results (generated by `tools/audit_project.py`)', '',
             f"Run {time.strftime('%Y-%m-%d %H:%M')}. Read-only: no training, no test-image access.", '',
             '| ID | Check | Status | Result |', '|---|---|---|---|']
    for r in RESULTS:
        lines.append(f"| {r['id']} | {r['title']} | {r['status']} | {r['summary']} |")
    with open(os.path.join(OUT, 'audit_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(OUT, 'audit_results.json'), 'w', encoding='utf-8') as f:
        json.dump(RESULTS, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    frozen = fe.load_frozen()
    z = np.load(fe.PRED_NPZ)
    check_test_access(frozen)
    check_hashes(frozen)
    check_course_files()
    check_prediction_file(frozen, z)
    per_run = per_run_test_metrics(frozen, z)
    check_template(frozen, per_run)
    check_final_table(frozen, per_run, z)
    seedinfo = check_seed_mean_vs_deployed(per_run, z)
    check_fingerprints()
    check_dev_split()
    check_test_separation(z)
    check_decision_rule()
    check_teacher()
    check_phase4_rule()
    check_int8_rule()
    check_configs()
    _, ratios = check_sizes()
    check_onnx()
    check_latency()
    check_cost()
    check_docs(ratios, seedinfo)
    check_privacy()
    check_val_vs_test(per_run)
    check_classification(frozen, z)
    check_classification_text()
    write_report()
    n = {s: sum(r['status'] == s for r in RESULTS) for s in ('PASS', 'WARN', 'FAIL', 'INFO')}
    print(f'\n{n} in {time.time() - t0:.0f} s -> {rel(OUT)}/audit_report.md')
    return 1 if n['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
