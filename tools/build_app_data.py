"""Phase 7: compile the recorded results into small files for the dashboard (dashboard/data/).

    python tools/build_app_data.py

The dashboard never imports PyTorch or the research package; it reads only these files and runs the ONNX
models. Everything here is copied or summarised from saved records:
- run records (outputs/experiments/runs/*/metrics.json) and phase tables (outputs/phase*/);
- the final tables and the saved test predictions (outputs/final/);
- the classification metrics (outputs/classification/, written by tools/classification_metrics.py);
- the Phase 1 data-set analysis (outputs/dataset/) and the documents (docs/).
Nothing is trained, and the test images are not loaded. Per-image test IoU is computed from the saved
test predictions and labels.
"""
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shapes import iou                                                  # noqa: E402
from shapevision import experiments, report, runs                       # noqa: E402

OUT = os.path.join(ROOT, 'dashboard', 'data')
APP_MODELS = {'baseline': 'p2_baseline', 'combined_c': 'p3_comb', 'teacher': 'p3_d', 'recommended': 'p4_s50_long'}
DOCS = ['REPORT_QUESTIONS.md', 'DATASET_ANALYSIS.md', 'MODEL_UNDERSTANDING.md', 'BASELINE_RESULTS.md',
        'PHASE_2_RESULTS.md', 'PHASE_3_RESULTS.md', 'PHASE_4_RESULTS.md', 'PHASE_5_VERIFICATION.md', 'DEPLOYMENT.md',
        'ROBUSTNESS.md', 'CLASSIFICATION_METRICS.md', 'VIVA_PREPARATION.md']
DOWNLOADS = ['submission/ShapeVision_Report.pdf', 'submission/ShapeVision_Slides.pdf']       # offered on the research page if built
MAX_FIG_WIDTH = 1800


def path(*p):
    return os.path.join(ROOT, *p)


def out(*p):
    q = os.path.join(OUT, *p)
    os.makedirs(os.path.dirname(q), exist_ok=True)
    return q


def copy_csv(src, dst):
    shutil.copyfile(path(*src.split('/')), out(*dst.split('/')))


def copy_figure(src, dst):
    """PNG copy, downscaled to at most MAX_FIG_WIDTH px wide (the app shows them at screen size)."""
    from PIL import Image
    im = Image.open(src)
    if im.width > MAX_FIG_WIDTH:
        im = im.resize((MAX_FIG_WIDTH, round(im.height * MAX_FIG_WIDTH / im.width)), Image.Resampling.LANCZOS)
    im.save(dst, optimize=True)


def curves():
    rows = []
    for name in experiments.REGISTRY:
        cfg = experiments.get(name)
        if not cfg['trainable']:
            continue
        for s in runs.finished_seeds(name, 'dev'):
            m = runs.load_metrics(name, 'dev', s)
            for h in m['history']:
                rows.append({'config': name, 'seed': s, 'epoch': h['epoch'], 'lr': h['lr_last'],
                             'train_total': h['train_total'], 'train_cls': h['train_cls'],
                             'val_class_accuracy': h['val_class_accuracy'], 'val_mean_IoU': h['val_mean_IoU'],
                             'val_IoU_ge_0.75': h['val_IoU_ge_0.75']})
    df = pd.DataFrame(rows)
    df.to_csv(out('curves.csv'), index=False, float_format='%.5g')
    return len(df)


def configs():
    reg = {}
    for name, cfg in experiments.REGISTRY.items():
        reg[name] = {k: cfg[k] for k in ('phase', 'category', 'title', 'hypothesis', 'reference', 'trainable',
                                         'derived_from', 'model', 'loss', 'optim', 'augment', 'select', 'distill',
                                         'postprocess')}
        reg[name]['dev_seeds'] = runs.finished_seeds(name, 'dev')
        reg[name]['full_seeds'] = runs.finished_seeds(name, 'full')
    with open(out('configs.json'), 'w', encoding='utf-8') as f:
        json.dump(reg, f, indent=0)
    return len(reg)


def test_per_image():
    """Per-image test IoU of the app models, from the saved predictions of the single evaluation."""
    z = np.load(path('outputs', 'final', 'test_predictions.npz'))
    y, B = z['y'], z['B']
    df = pd.DataFrame({'true_class': [['circle', 'square', 'triangle'][int(c)] for c in y], 'size_px': B[:, 2] * 64,
                       'x_px': B[:, 0] * 64, 'y_px': B[:, 1] * 64})
    for app, cfg in APP_MODELS.items():
        for s in (0, 1, 2):
            df[f'{app}_s{s}_iou'] = iou(z[f'{cfg}|{s}|boxes'], B)
            df[f'{app}_s{s}_correct'] = z[f'{cfg}|{s}|logits'].argmax(1) == y
    for f, app in [('models/recommended.onnx', 'deployed_fp32'), ('models/recommended_int8.onnx', 'deployed_int8'),
                   ('models/teacher.onnx', 'deployed_teacher')]:
        df[f'{app}_iou'] = iou(z[f'deployed:{f}|boxes'], B)
        df[f'{app}_correct'] = z[f'deployed:{f}|logits'].argmax(1) == y
    df.to_csv(out('final', 'test_per_image.csv'), index=False, float_format='%.5g')
    return len(df)


def validation_predictions():
    """Recorded validation predictions (dev split, seed 0) of the app models, for the error galleries."""
    arrays = {}
    for app, cfg in APP_MODELS.items():
        idx, logits, boxes = runs.load_predictions(cfg, 'dev', 0)
        arrays['val_idx'] = idx
        arrays[f'{app}_logits'], arrays[f'{app}_boxes'] = logits.astype(np.float32), boxes.astype(np.float32)
    np.savez_compressed(out('val_predictions.npz'), **arrays)
    return len(arrays['val_idx'])


def docs():
    """Documents for the research page: image links -> copied figures; links to other files -> plain text."""
    n_fig = 0
    for d in DOCS:
        src = path('docs', d) if os.path.exists(path('docs', d)) else None
        if src is None:
            continue
        with open(src, encoding='utf-8') as f:
            text = f.read()

        def image(m):
            nonlocal n_fig
            alt, target = m.group(1), m.group(2)
            p = os.path.normpath(os.path.join(ROOT, 'docs', target))
            if not os.path.exists(p) or not p.lower().endswith('.png'):
                return f'*[figure: {alt}]*'
            name = os.path.relpath(p, ROOT).replace('\\', '__').replace('/', '__')
            dst = out('docs', 'figures', name)
            if not os.path.exists(dst):
                copy_figure(p, dst)
                n_fig += 1
            return f'![{alt}](figures/{name})'

        text = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', image, text)
        text = re.sub(r'(?<!!)\[([^\]]+)\]\((?!https?://)[^)]+\)', r'\1', text)      # local links -> plain text
        with open(out('docs', d), 'w', encoding='utf-8') as f:
            f.write(text)
    for extra in ['MODEL_CARD.md']:
        shutil.copyfile(path('models', extra), out('docs', extra))
    shutil.copyfile(path('docs', 'references.json'), out('references.json'))
    for f in DOWNLOADS:
        if os.path.isfile(path(*f.split('/'))):
            shutil.copyfile(path(*f.split('/')), out('downloads', os.path.basename(f)))
    return n_fig


def summary():
    fc = pd.read_csv(path('outputs', 'final', 'final_comparison.csv'))
    audit = json.load(open(path('outputs', 'audit', 'audit_results.json'), encoding='utf-8'))
    sel = json.load(open(path('outputs', 'phase4', 'selection.json'), encoding='utf-8'))
    led = [json.loads(line) for line in open(path('outputs', 'modal', 'usage_ledger.jsonl'), encoding='utf-8') if line.strip()]
    bill = [e for e in led if e.get('type') == 'billing_check'][-1]
    dep = fc[fc.group == 'recommended (deployed)'].iloc[0]
    row = fc.set_index('config')
    s = {
        'baseline_reproduced': {'mean_IoU': 0.8385, 'IoU_ge_0.75': 0.868, 'source': 'unchanged baseline.py, run 1 (Phase 1)'},
        'baseline_controlled': {'mean_IoU': round(float(row.loc['p2_baseline', 'mean_IoU']), 4),
                                'sd': round(float(row.loc['p2_baseline', 'mean_IoU_sd']), 4)},
        'reference_lecturer': {'mean_IoU': 0.8305, 'IoU_ge_0.75': 0.874},
        'recommended_deployed': {'mean_IoU': round(float(dep['mean_IoU']), 4), 'accuracy': float(dep['accuracy']),
                                 'IoU_ge_0.75': float(dep['IoU_ge_0.75']), 'size_kB': round(float(dep['size_kB']), 1),
                                 'latency_ms': round(float(dep['latency_ms']), 3)},
        'teacher_three_seeds': {'mean_IoU': round(float(row.loc['p3_d', 'mean_IoU']), 4)},
        'parameters': {'baseline': 548615, 'recommended': 44326, 'teacher': 596918,
                       'reduction': round(1 - 44326 / 548615, 4)},
        'selection': sel,
        'cost_usd': {'actual': bill['project_total_actual_usd'], 'ledger_estimate': bill['ledger_total_estimate_usd'],
                     'budget': 5.0},
        'audit': {'checks': len(audit), **{k: sum(r['status'] == k for r in audit) for k in ('PASS', 'WARN', 'FAIL', 'INFO')},
                  'rows': [{'id': r['id'], 'title': r['title'], 'status': r['status'], 'summary': r['summary']} for r in audit]},
        'test_access_log_entries': sum(1 for line in open(path('outputs', 'final', 'test_access_log.jsonl')) if line.strip()),
    }
    rs = fc[(fc.config == 'p4_s50_long') & (fc.group == 'compact (direct)')].iloc[0]
    s['recommended_three_seeds'] = {'mean_IoU': round(float(rs['mean_IoU']), 4), 'sd': round(float(rs['mean_IoU_sd']), 4),
                                    'accuracy': round(float(rs['accuracy']), 4)}
    with open(out('summary.json'), 'w', encoding='utf-8') as f:
        json.dump(s, f, indent=1, default=str)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    copy_csv('results_template.csv', 'results_template.csv')
    for t in ['phase2/phase2_comparison.csv', 'phase3/phase3_stageA.csv', 'phase3/phase3_stageB.csv',
              'phase3/phase3_stageC.csv', 'phase3/phase3_stageD.csv', 'phase3/phase3_hp_screening.csv',
              'phase3/phase3_additivity.csv', 'phase4/phase4_comparison.csv', 'phase4/phase4_int8_validation.csv',
              'phase4/phase4_benchmark.csv']:
        copy_csv(f'outputs/{t}', f'decisions/{os.path.basename(t)}')
    for t in ['final_comparison.csv', 'test_summary.csv', 'test_results_per_run.csv', 'test_deployed_models.csv']:
        copy_csv(f'outputs/final/{t}', f'final/{t}')
    for j in ['outputs/phase4/selection.json', 'outputs/phase3/teacher.json']:
        shutil.copyfile(path(*j.split('/')), out(os.path.basename(j)))
    for t in ['dataset_stats.json', 'per_image_features_train.csv', 'class_balance.csv', 'box_summary.csv',
              'selected_examples.csv']:
        shutil.copyfile(path('outputs', 'dataset', t), out('dataset', t))
    for p in sorted(os.listdir(path('outputs', 'dataset'))):
        if p.endswith('.png'):
            copy_figure(path('outputs', 'dataset', p), out('dataset', p))
    for t in ['parameter_breakdown.csv', 'shape_trace.csv']:
        shutil.copyfile(path('outputs', 'model', t), out('model', t))
    for p in ['iou_tolerance.png', 'smooth_l1_vs_mse.png']:
        copy_figure(path('outputs', 'model', p), out('model', p))
    copy_csv('outputs/robustness/robustness_summary.csv', 'robustness_summary.csv')
    for t in ['runs.csv', 'per_class.csv', 'summary.csv', 'reports.json', 'verification.json']:
        shutil.copyfile(path('outputs', 'classification', t), out('classification', t))
    report.build_log(write=False).to_csv(out('experiment_log.csv'), index=False, float_format='%.6g')
    shutil.copyfile(path('outputs', 'audit', 'audit_report.md'), out('audit_report.md'))
    n_curves, n_cfg = curves(), configs()
    n_test, n_val, n_fig = test_per_image(), validation_predictions(), docs()
    summary()
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
    print(f'dashboard/data: {n_cfg} configurations, {n_curves} curve points, {n_test} test rows, {n_val} validation '
          f'predictions, {n_fig} document figures; {size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
