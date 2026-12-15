"""Phase 4 report: compact students, distillation, INT8 / ONNX deployment and CPU measurements.

    python phase4_report.py               # tables, selection and figures from the finished runs
    python phase4_report.py --bench       # also (re)measure latency, throughput and memory (run on an idle PC)
    python phase4_report.py --deploy      # write models/ (PyTorch, ONNX FP32, ONNX INT8) from the full-data runs

Accuracy numbers are validation numbers (dev split). Speed, size and memory are measured on this PC;
the method is described in shapevision/deploy.py. The test set is not read here.

Selection rule (DEVELOPMENT_PLAN.md, fixed before Phase 4): the recommended model is the smallest
model whose mean validation IoU is >= 0.90 and within 0.010 of the best model, with validation
accuracy >= 0.99; if none qualifies, the Pareto-front model with the best trade-off, with reasons.
INT8 rule (fixed before any student was quantised): the INT8 file is deployed if its validation
mean IoU is at most 0.005 below FP32 and its accuracy stays >= 0.99.
"""
import argparse
import json
import os
import platform
import shutil
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import phase3_report as p3                                                         # noqa: E402
from shapevision import data, deploy, experiments, report, runs                   # noqa: E402
from shapevision.metrics import count_macs, predict, summarise                    # noqa: E402
from shapevision.models import build_model, count_parameters, load_model          # noqa: E402
from shapevision.plots import CATEGORICAL, NEUTRAL, apply_style, plt, ps, save    # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'phase4')
MODELS = os.path.join(ROOT, 'models')
BENCH_CSV = os.path.join(OUT, 'phase4_benchmark.csv')
P4 = [n for n, c in experiments.REGISTRY.items() if c['phase'] == 4]
BASELINE = 'p2_baseline'
THREADS = 1                                          # latency threads (single-image CPU inference)


def teacher():
    return p3.teacher_name()


def arch_rows():
    """Parameters, MACs and theoretical storage for every Phase 4 configuration, the teacher and the baseline."""
    rows = []
    for name in [BASELINE, p3.C, teacher()] + P4:
        cfg = experiments.get(name)
        m = build_model(cfg['model'])
        n = count_parameters(m)
        rows.append({'config': name, 'parameters': n, 'MACs': count_macs(m), 'fp32_kB_theory': n * 4 / 1024,
                     'int8_kB_theory': n / 1024, 'reduction_vs_baseline': 1 - n / 548_615})
    return pd.DataFrame(rows).drop_duplicates('config').set_index('config')


def comparison(arch):
    rows = []
    for name in list(dict.fromkeys([BASELINE, p3.C, teacher()] + P4)):
        r = report.summary_row(name)
        if r is None:
            continue
        cfg = experiments.get(name)
        if name in P4 and cfg['reference']:
            c = report.compare(name)
            r.update({k: c.get(k) for k in ('n', 'delta', 'se', 'z', 'accuracy_drop', 'decision')})
        r.update(arch.loc[name].to_dict())
        r['distilled'] = bool(cfg['distill'])
        rows.append(r)
    df = pd.DataFrame(rows)
    best = df['mean_IoU_mean'].max()
    df['eligible'] = ((df['mean_IoU_mean'] >= 0.90) & (df['mean_IoU_mean'] >= best - 0.010)
                      & (df['class_accuracy_mean'] >= 0.99) & df['config'].isin(P4))
    return df, best


def pareto(df, x='parameters'):
    """Configurations not dominated in (smaller x, higher validation mean IoU)."""
    d = df.sort_values([x, 'mean_IoU_mean'], ascending=[True, False])
    front, top = [], -1
    for _, r in d.iterrows():
        if r['mean_IoU_mean'] > top:
            front.append(r['config'])
            top = r['mean_IoU_mean']
    return front


def select(df, best):
    el = df[df['eligible']].sort_values('parameters')
    if len(el):
        rec = el.iloc[0]['config']
        reason = (f'smallest model with validation mean IoU >= 0.90 and within 0.010 of the best ({best:.4f}), '
                  'accuracy >= 0.99 (pre-registered rule)')
    else:
        rec, reason = None, 'no model meets the rule; Pareto choice needed (see the document)'
    return rec, reason


def write_table(df, rec):
    df.to_csv(os.path.join(OUT, 'phase4_comparison.csv'), index=False, float_format='%.6g')
    lines = ['| ID | Model | Params | MACs | FP32 kB (theory) | Seeds | Accuracy | Mean IoU | IoU ≥ 0.75 | Δ vs reference (± 2 SE) | Decision | Rule |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in df.iterrows():
        d = '—' if pd.isna(r.get('delta')) else f"{r['delta']:+.4f} ± {2 * r['se']:.4f} (vs `{r['reference']}`)"
        dec = r['decision'] if isinstance(r.get('decision'), str) else ''
        rule = 'eligible' + (' → **recommended**' if r['config'] == rec else '') if r['eligible'] else ''
        lines.append(f"| `{r['config']}` | {r['title']} | {int(r['parameters']):,} | {r['MACs'] / 1e6:.2f} M | "
                     f"{r['fp32_kB_theory']:.1f} | {int(r['n_seeds'])} | "
                     f"{r['class_accuracy_mean']:.4f} ± {r['class_accuracy_sd']:.4f} | "
                     f"{r['mean_IoU_mean']:.4f} ± {r['mean_IoU_sd']:.4f} | "
                     f"{r['IoU_ge_0.75_mean']:.4f} ± {r['IoU_ge_0.75_sd']:.4f} | {d} | {dec} | {rule} |")
    with open(os.path.join(OUT, 'phase4_comparison.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


# ------------------------------------------------------------------------------------------------
# INT8 on validation (dev-split models), deployment files, benchmarks
# ------------------------------------------------------------------------------------------------
def int8_validation(names, seeds=(0, 1, 2)):
    """FP32 (PyTorch, ONNX) vs INT8 (ONNX Runtime) validation metrics of the dev-split models.
    Calibration: 500 dev-TRAIN images (never validation images)."""
    d = data.load_split('dev')
    Xtr, (Xv, yv, Bv) = d['train'][0], d['val']
    tmp = os.path.join(OUT, 'onnx_dev')
    os.makedirs(tmp, exist_ok=True)
    rows = []
    for name in names:
        for s in seeds:
            if s not in runs.finished_seeds(name):
                continue
            model, _ = load_model(os.path.join(runs.run_dir(runs.source_name(name), 'dev', s), 'model.pt'))
            fp = os.path.join(tmp, f'{name}_s{s}.onnx')
            q = os.path.join(tmp, f'{name}_s{s}_int8.onnx')
            deploy.export_onnx(model, fp)
            deploy.quantize_int8(fp, q, Xtr[:500])
            mt, _ = summarise(*predict(model, Xv, 'cpu'), yv, Bv)
            mf, _ = summarise(*deploy.onnx_predict(fp, Xv), yv, Bv)
            mq, _ = summarise(*deploy.onnx_predict(q, Xv), yv, Bv)
            rows.append({'config': name, 'seed': s, **{f'torch_{k}': v for k, v in mt.items()},
                         **{f'onnx_fp32_{k}': v for k, v in mf.items()}, **{f'onnx_int8_{k}': v for k, v in mq.items()},
                         'onnx_fp32_bytes': os.path.getsize(fp), 'onnx_int8_bytes': os.path.getsize(q)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'phase4_int8_validation.csv'), index=False, float_format='%.6g')
    return df


def benchmark(names):
    """Latency (batch 1, THREADS threads), throughput (batch 256), file sizes and memory per model.
    Weights do not change speed, so the dev seed-0 model of each configuration is measured."""
    tmp = os.path.join(OUT, 'onnx_dev')
    os.makedirs(tmp, exist_ok=True)
    Xtr = data.load_split('dev')['train'][0]
    rows = []
    for name in names:
        path = os.path.join(runs.run_dir(runs.source_name(name), 'dev', 0), 'model.pt')
        model, _ = load_model(path)
        fp, q = os.path.join(tmp, f'{name}_s0.onnx'), os.path.join(tmp, f'{name}_s0_int8.onnx')
        if not os.path.exists(fp):
            deploy.export_onnx(model, fp)
        if not os.path.exists(q):
            deploy.quantize_int8(fp, q, Xtr[:500])
        sd = os.path.join(tmp, f'{name}_state_dict.pt')
        row = {'config': name, 'parameters': count_parameters(model), 'state_dict_bytes': deploy.save_state_dict_fp32(model, sd),
               'onnx_fp32_bytes': os.path.getsize(fp), 'onnx_int8_bytes': os.path.getsize(q),
               'onnx_fp32_weight_bytes': deploy.onnx_weight_bytes(fp), 'onnx_int8_weight_bytes': deploy.onnx_weight_bytes(q)}
        for tag, fn in [('torch_fp32', lambda: deploy.latency_torch(model, THREADS)),
                        ('onnx_fp32', lambda: deploy.latency_onnx(fp, THREADS)),
                        ('onnx_int8', lambda: deploy.latency_onnx(q, THREADS))]:
            for k, v in fn().items():
                row[f'{tag}_{k}'] = v
        row.update({f'torch_fp32_{k}': v for k, v in deploy.memory_use('torch', path, THREADS, ROOT).items()})
        row.update({f'onnx_fp32_{k}': v for k, v in deploy.memory_use('onnx', fp, THREADS, ROOT).items()})
        row.update({f'onnx_int8_{k}': v for k, v in deploy.memory_use('onnx', q, THREADS, ROOT).items()})
        rows.append(row)
        print(f"bench {name}: torch {row['torch_fp32_median_ms']:.3f} ms, onnx {row['onnx_fp32_median_ms']:.3f} ms, "
              f"int8 {row['onnx_int8_median_ms']:.3f} ms", flush=True)
    df = pd.DataFrame(rows)
    import onnxruntime
    import torch
    df['cpu'] = platform.processor()
    df['threads'] = THREADS
    df['torch'], df['onnxruntime'] = torch.__version__, onnxruntime.__version__
    df.to_csv(BENCH_CSV, index=False, float_format='%.6g')
    return df


def deploy_models(teacher_name, rec, int8_ok=None):
    """models/: the full-data (6000 images) seed-0 models of the teacher and the recommended student,
    as PyTorch checkpoints, ONNX FP32 and ONNX INT8 (calibration: 500 training images)."""
    os.makedirs(MODELS, exist_ok=True)
    Xtr = data.load_split('full')['train'][0]
    X_demo = __import__('shapes').make_shapes(64, seed=2026)[0]
    entries = []
    for role, name in [('teacher', teacher_name), ('recommended', rec)]:
        src = os.path.join(runs.run_dir(name, 'full', 0), 'model.pt')
        pt = os.path.join(MODELS, f'{role}.pt')
        shutil.copyfile(src, pt)
        model, ck = load_model(pt)
        fp, q = os.path.join(MODELS, f'{role}.onnx'), os.path.join(MODELS, f'{role}_int8.onnx')
        exporter = deploy.export_onnx(model, fp)
        deploy.quantize_int8(fp, q, Xtr[:500])
        lt, bt = predict(model, X_demo, 'cpu')
        lo, bo = deploy.onnx_predict(fp, X_demo)
        lq, bq = deploy.onnx_predict(q, X_demo)
        entries.append({'role': role, 'config': name, 'seed': 0, 'split': 'full (6000 training images)',
                        'pytorch': os.path.basename(pt), 'onnx_fp32': os.path.basename(fp), 'onnx_int8': os.path.basename(q),
                        'parameters': count_parameters(model), 'exporter': exporter,
                        'check_demo_images': {'n': len(X_demo), 'seed': 2026,
                                              'max_abs_box_diff_onnx_fp32': float(np.abs(bo - bt).max()),
                                              'max_abs_box_diff_int8_px': float(np.abs(bq - bt).max() * 64),
                                              'class_agreement_int8': float((lq.argmax(1) == lt.argmax(1)).mean())},
                        'bytes': {k: os.path.getsize(p) for k, p in [('pytorch', pt), ('onnx_fp32', fp), ('onnx_int8', q)]}})
    with open(os.path.join(MODELS, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({'models': entries,
                   'deployed_file': 'recommended_int8.onnx' if int8_ok else 'recommended.onnx',
                   'int8_rule': ('INT8 is deployed only if its validation mean IoU is at most 0.005 below FP32 and '
                                 'its accuracy stays >= 0.99 (dev seeds 0-2): '
                                 + ('passed' if int8_ok else 'failed, so the INT8 file is optional')),
                   'input': 'float32 (N, 1, 64, 64), values as produced by shapes.make_shapes',
                   'outputs': {'logits': '(N, 3) class scores: circle, square, triangle',
                               'box': '(N, 4) xc, yc, w, h in image units (multiply by 64 for pixels)'}}, f, indent=1)
    return entries


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------
def fig_pareto(df, bench, rec):
    """Validation mean IoU against parameters (left) and measured CPU latency (right; MACs until the
    benchmark exists). Marker shape = how the model was trained; faded = accuracy < 0.99. The
    front is drawn through models that pass the accuracy guard."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    d = df.copy()
    has_bench = bench is not None and len(bench)
    if has_bench:
        d = d.merge(bench[['config', 'onnx_fp32_median_ms']], on='config', how='left')
    t = teacher()
    candidates = [n for n in P4 if experiments.get(n)['category'] != 'ablation'] + [t]
    qual = d[d['config'].isin(candidates) & (d['class_accuracy_mean'] >= 0.99)]
    labelled = {n for n, c in experiments.REGISTRY.items() if c['phase'] == 4 and c['category'] == 'student'
                and not n.endswith('_cls5')} | {t, p3.C, BASELINE}
    lo = 0.78

    def style(name):
        cfg = experiments.get(name)
        if name == BASELINE:
            return dict(marker='s', color=NEUTRAL, s=40)
        if name in (t, p3.C):
            return dict(marker='D', color=CATEGORICAL[1], s=40)
        if cfg['distill']:
            return dict(marker='o', color=CATEGORICAL[0], s=36)
        if cfg['category'] == 'ablation':
            return dict(marker='x', color=CATEGORICAL[7], s=36)
        if name.endswith('_cls5'):
            return dict(marker='^', facecolor='white', edgecolor=CATEGORICAL[3], s=40, lw=1.4)
        return dict(marker='o', facecolor='white', edgecolor=CATEGORICAL[0], s=36, lw=1.4)

    panels = [(axes[0], 'parameters', 'parameters (log scale)')]
    panels.append((axes[1], 'onnx_fp32_median_ms', 'CPU latency, ONNX Runtime FP32, batch 1, 1 thread (ms, log scale)')
                  if has_bench else (axes[1], 'MACs', 'multiply-accumulates per image (log scale)'))
    for k, (ax, x, xlabel) in enumerate(panels):
        dd = d.dropna(subset=[x])
        names_here = labelled if k == 0 else {t, p3.C, BASELINE}
        for _, r in dd.iterrows():
            name = r['config']
            alpha = 1.0 if r['class_accuracy_mean'] >= 0.99 else 0.35
            yv = max(r['mean_IoU_mean'], lo + 0.004)
            ax.scatter(r[x], yv, zorder=3, alpha=alpha, **style(name))
            if r['mean_IoU_mean'] >= lo:
                ax.errorbar(r[x], yv, yerr=r['mean_IoU_sd'], fmt='none', ecolor=ps.INK_2, lw=0.8, zorder=2, alpha=alpha)
            if name == rec:
                ax.scatter(r[x], yv, s=260, facecolor='none', edgecolor=ps.INK, lw=1.2, zorder=4)
                ax.annotate(f"recommended: {name.replace('p4_', '')}", (r[x], yv), xytext=(-10, 12),
                            textcoords='offset points', fontsize=7, color=ps.INK, ha='right')
            elif name in names_here and r['mean_IoU_mean'] >= lo:
                ax.annotate(name.replace('p4_', '').replace('p3_', '').replace('p2_', ''), (r[x], yv), xytext=(5, -9),
                            textcoords='offset points', fontsize=6.5, color=ps.INK_2, alpha=max(alpha, 0.6))
        q = qual.dropna(subset=[x])
        front = pareto(q, x)
        f = q.set_index('config').loc[front].sort_values(x)
        ax.plot(f[x], f['mean_IoU_mean'], color=CATEGORICAL[0], lw=1, ls=(0, (4, 2)), zorder=1)
        ax.set_xscale('log')
        ax.set_xlabel(xlabel)
        ax.set_ylim(lo, 0.975)
        below = d[d['mean_IoU_mean'] < lo]
        if len(below):
            ax.text(0.99, 0.015, 'drawn at the bottom edge: ' + ', '.join(
                f"{n.replace('p4_', '')} {v:.2f}" for n, v in zip(below['config'], below['mean_IoU_mean'])),
                transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5, color=ps.INK_2)
        ps.ref_line(ax, 0.90, label='target 0.90', ha='left', label_pos=0.01)
    ps.ref_line(axes[0], 50_000, axis='x', label='50k params', ha='right', label_pos=0.06)
    if has_bench:
        ps.ref_line(axes[1], 10, axis='x', label='10 ms', ha='right', label_pos=0.06)
    axes[0].set_ylabel('validation mean IoU (mean ± SD over seeds)')
    handles = [plt.Line2D([], [], marker='o', ls='none', mfc='white', mec=CATEGORICAL[0], label='student, direct'),
               plt.Line2D([], [], marker='^', ls='none', mfc='white', mec=CATEGORICAL[3], label='student, class weight 5'),
               plt.Line2D([], [], marker='o', ls='none', color=CATEGORICAL[0], label='student, distilled'),
               plt.Line2D([], [], marker='x', ls='none', color=CATEGORICAL[7], label='ablation (no soft-argmax)'),
               plt.Line2D([], [], marker='D', ls='none', color=CATEGORICAL[1], label='C / teacher'),
               plt.Line2D([], [], marker='s', ls='none', color=NEUTRAL, label='baseline (6 epochs)'),
               plt.Line2D([], [], marker='o', ls='none', mfc='white', mec=CATEGORICAL[0], alpha=0.35,
                          label='faded: accuracy < 0.99'),
               plt.Line2D([], [], color=CATEGORICAL[0], ls=(0, (4, 2)), label='Pareto front (accuracy ≥ 0.99)')]
    fig.legend(handles=handles, loc='upper center', ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return save(fig, os.path.join(OUT, 'fig_p4_pareto.png'))


def fig_latency(df, bench, rec):
    if bench is None or not len(bench):
        return None
    main = [BASELINE, p3.C, teacher()] + [n for n in P4 if experiments.get(n)['category'] == 'student'
                                            and not n.endswith('_cls5')]
    d = df.merge(bench, on='config', suffixes=('', '_b'))
    d = d[d['config'].isin(main)].sort_values(['parameters', 'config'])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    y = np.arange(len(d))
    for k, (tag, lab) in enumerate([('torch_fp32', 'PyTorch FP32'), ('onnx_fp32', 'ONNX Runtime FP32'),
                                    ('onnx_int8', 'ONNX Runtime INT8')]):
        axes[0].barh(y + (k - 1) * 0.27, d[f'{tag}_median_ms'], 0.25, color=CATEGORICAL[k], label=lab)
        axes[0].errorbar(d[f'{tag}_p95_ms'], y + (k - 1) * 0.27, fmt='|', color=ps.INK, ms=5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([n + (' (recommended)' if n == rec else '') for n in d['config']], fontsize=7.5)
    axes[0].set_xlabel(f'latency per image, batch 1, {THREADS} thread (ms): bar = median, | = p95')
    axes[0].legend(fontsize=7.5, loc='lower right')
    axes[0].grid(axis='y', visible=False)
    for k, (col, lab) in enumerate([('state_dict_bytes', 'PyTorch state_dict'), ('onnx_fp32_bytes', 'ONNX FP32'),
                                    ('onnx_int8_bytes', 'ONNX INT8')]):
        axes[1].barh(y + (k - 1) * 0.27, d[col] / 1024, 0.25, color=CATEGORICAL[k], label=lab)
    axes[1].scatter(d['fp32_kB_theory'], y, marker='|', color=ps.INK, s=60, zorder=3, label='parameters × 4 bytes')
    axes[1].set_xscale('log')
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel('file size (kB, log scale)')
    ps.ref_line(axes[1], 200, axis='x', label='200 kB', ha='right')
    ps.ref_line(axes[1], 50, axis='x', label='50 kB', ha='right')
    axes[1].legend(fontsize=7.5, loc='lower right')
    axes[1].grid(axis='y', visible=False)
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p4_latency_size.png'))


def fig_kd(df):
    pairs = [(experiments.get(n)['reference'], n) for n in P4 if experiments.get(n)['distill']]
    pairs = [(a, b) for a, b in pairs if a in set(df['config']) and b in set(df['config'])]
    if not pairs:
        return None
    s = df.set_index('config')
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(pairs) + 1.2))
    y = np.arange(len(pairs))
    for k, (a, b) in enumerate(pairs):
        ax.plot([s.loc[a, 'mean_IoU_mean'], s.loc[b, 'mean_IoU_mean']], [k, k], color=ps.INK_2, lw=1, zorder=1)
    ax.scatter([s.loc[a, 'mean_IoU_mean'] for a, _ in pairs], y, facecolor='white', edgecolor=CATEGORICAL[0], s=40,
               lw=1.4, zorder=2, label='direct')
    ax.scatter([s.loc[b, 'mean_IoU_mean'] for _, b in pairs], y, color=CATEGORICAL[0], s=40, zorder=3, label='distilled')
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a.replace('p4_', '')} ({int(s.loc[a, 'parameters']):,} params)" for a, _ in pairs], fontsize=8)
    ax.set_xlabel('validation mean IoU (mean over seeds)')
    ax.grid(axis='y', visible=False)
    ax.legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p4_distillation.png'))


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--deploy', action='store_true')
    ap.add_argument('--int8', action='store_true', help='(re)measure INT8 vs FP32 on validation')
    args = ap.parse_args()
    warnings.filterwarnings('ignore')
    os.makedirs(OUT, exist_ok=True)
    apply_style()
    arch = arch_rows()
    df, best = comparison(arch)
    rec, reason = select(df, best)
    sel_path = os.path.join(OUT, 'selection.json')
    if rec is None and os.path.exists(sel_path):           # a documented Pareto choice made by hand
        with open(sel_path, encoding='utf-8') as f:
            manual = json.load(f)
        if manual.get('rule') == 'pareto choice':
            rec, reason = manual['recommended'], manual['reason']
    write_table(df, rec)
    t = teacher()
    finished = [n for n in [BASELINE, p3.C, t] + P4 if runs.finished_seeds(runs.source_name(n))]
    i8_path = os.path.join(OUT, 'phase4_int8_validation.csv')
    i8 = int8_validation([n for n in [t] + P4 if n in finished]) if (args.int8 or not os.path.exists(i8_path)) \
        else pd.read_csv(i8_path)
    bench = benchmark(list(dict.fromkeys(finished))) if args.bench else (
        pd.read_csv(BENCH_CSV) if os.path.exists(BENCH_CSV) else None)
    figs = [fig_pareto(df, bench, rec), fig_latency(df, bench, rec), fig_kd(df)]
    int8_ok = None
    if rec is not None and len(i8):
        g = i8[i8['config'] == rec]
        drop = float((g['onnx_fp32_mean_IoU'] - g['onnx_int8_mean_IoU']).mean())
        int8_ok = bool(drop <= 0.005 and g['onnx_int8_class_accuracy'].mean() >= 0.99)
    selection = {'recommended': rec, 'reason': reason, 'teacher': t, 'best_val_mean_IoU': best,
                 'rule': 'pre-registered rule' if df['eligible'].any() else 'pareto choice',
                 'eligible': df.loc[df['eligible'], 'config'].tolist(),
                 'pareto_front_params': pareto(df[df['config'].isin([n for n in P4 if experiments.get(n)['category'] != 'ablation'] + [t])
                                                   & (df['class_accuracy_mean'] >= 0.99)]),
                 'int8_deployed': int8_ok, 'figures': [os.path.relpath(f, ROOT) for f in figs if f]}
    if not (rec is None and os.path.exists(sel_path)):
        with open(sel_path, 'w', encoding='utf-8') as f:
            json.dump(selection, f, indent=1, default=float)
    if args.deploy and rec:
        print(json.dumps(deploy_models(t, rec, int8_ok), indent=1))
    show = ['config', 'parameters', 'MACs', 'n_seeds', 'class_accuracy_mean', 'mean_IoU_mean', 'mean_IoU_sd',
            'IoU_ge_0.75_mean', 'delta', 'se', 'decision', 'eligible']
    print(df[[c for c in show if c in df]].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    if len(i8):
        print(i8.groupby('config')[['onnx_fp32_mean_IoU', 'onnx_int8_mean_IoU', 'onnx_int8_class_accuracy',
                                    'onnx_fp32_bytes', 'onnx_int8_bytes']].mean().to_string(float_format=lambda v: f'{v:.4f}'))
    print(json.dumps(selection, indent=1, default=float))


if __name__ == '__main__':
    main()
