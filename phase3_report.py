"""Phase 3 report: combination, leave-one-out ablation, interactions, hyper-parameter search and
the teacher model (validation data only).

    python phase3_report.py            -> outputs/phase3/ (CSV + Markdown tables, PNG figures at 300 dpi)

Every number comes from the finished runs in outputs/experiments/runs/ (dev split: 5000 training
and 1000 validation images). The test set is locked and is not read here. Decisions follow the
rule fixed in DEVELOPMENT_PLAN.md (shapevision/report.py).
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import phase2_report as p2                                                         # noqa: E402
from shapes import CLASSES, iou                                                    # noqa: E402
from shapevision import experiments, report, runs                                 # noqa: E402
from shapevision.metrics import count_macs                                        # noqa: E402
from shapevision.models import build_model                                        # noqa: E402
from shapevision.plots import CATEGORICAL, NEUTRAL, apply_style, ecdf, plt, ps, save   # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'phase3')
R, C = 'p2_epochs30', 'p3_comb'                     # 30-epoch reference and the main combination
STAGE_A = ['p3_cos', 'p3_sa', 'p3_giou', 'p3_sl1giou', 'p3_hflip', 'p3_cos_bn']
STAGE_B = ['p3_comb', 'p3_comb_giou', 'p3_comb_hflip', 'p3_loo_cos', 'p3_loo_sa', 'p3_loo_giou']
STAGE_C = [n for n, c in experiments.REGISTRY.items() if c['phase'] == 3 and c['category'] == 'tuning']
STAGE_D = [n for n, c in experiments.REGISTRY.items() if c['phase'] == 3 and c['category'] == 'teacher']
# component -> (single change on R, leave-one-out from C)
COMPONENTS = [('cosine decay', 'p3_cos', 'p3_loo_cos'), ('soft-argmax centre', 'p3_sa', 'p3_loo_sa'),
              ('GIoU term (added to smooth-L1)', 'p3_sl1giou', 'p3_loo_giou')]
SUMMARY_JSON = os.path.join(OUT, 'phase3_summary.json')
TEACHER_JSON = os.path.join(OUT, 'teacher.json')


def label(name):
    cfg = experiments.get(name)
    return {'p2_baseline': 'baseline (6 epochs)', R: 'R: 30 epochs', C: 'C: combination'}.get(name, cfg['title'])


def teacher_name():
    """The teacher chosen by select_teacher() (validation only), or C before the search is complete."""
    if os.path.exists(TEACHER_JSON):
        with open(TEACHER_JSON, encoding='utf-8') as f:
            return json.load(f)['config']
    return C


def select_teacher(seeds=(0, 1, 2)):
    """Plan, Section 4: the highest mean validation IoU among C, the kept stage-C changes and stage D,
    subject to the accuracy guard (accuracy >= 0.99 and no more than 0.005 below C). Same seeds for
    every candidate. Writes outputs/phase3/teacher.json; returns None while a candidate is unfinished."""
    # stage C screening ran on 2 seeds; only the three finalists were completed and judged by the rule
    finalists = [n for n in STAGE_C if len(runs.finished_seeds(n)) >= 3]
    cands = [C] + [n for n in finalists if report.compare(n, C)['decision'] == 'keep'] + STAGE_D
    rows = []
    for n in cands:
        if not set(seeds) <= set(runs.finished_seeds(n)):
            return None
        rows.append({'config': n, 'seeds': list(seeds),
                     'mean_IoU': float(report.seed_values(n, 'mean_IoU', list(seeds)).mean()),
                     'class_accuracy': float(report.seed_values(n, 'class_accuracy', list(seeds)).mean())})
    acc_c = rows[0]['class_accuracy']
    for r in rows:
        r['eligible'] = bool(r['class_accuracy'] >= 0.99 and r['class_accuracy'] >= acc_c - 0.005)
    best = max((r for r in rows if r['eligible']), key=lambda r: r['mean_IoU'])
    out = {'config': best['config'], 'rule': 'highest mean validation IoU among C, kept stage-C changes and '
           'stage D; accuracy >= 0.99 and within 0.005 of C; seeds 0-2', 'candidates': rows}
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(TEACHER_JSON):
        with open(TEACHER_JSON, encoding='utf-8') as f:
            old = json.load(f)
        if old['config'] != out['config']:
            raise RuntimeError(f"teacher already fixed as {old['config']}; refusing to change it to {out['config']}")
        return old['config']
    out['selected_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(TEACHER_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    return out['config']


# ------------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------------
def stage_table(names, refs, tag, screening=()):
    """Mean +- SD per configuration and the decision against its own reference. Configurations in
    `screening` with only 2 seeds are marked as screening runs (no decision); the finalists were
    completed to seeds 0-2 (plan amendment) and get the rule's decision."""
    rows = []
    for name in list(refs) + list(names):
        r = report.summary_row(name)
        if r is None:
            continue
        r['role'] = 'reference' if name in refs else 'change'
        if name not in refs and experiments.get(name)['reference']:
            c = report.compare(name)
            c75 = report.compare(name, metric='IoU_ge_0.75')
            r.update({k: c.get(k) for k in ('n', 'delta', 'se', 'z', 'accuracy_drop', 'decision')})
            r.update({'delta_75': c75.get('delta'), 'se_75': c75.get('se')})
            if name in screening and r['n_seeds'] < 3:
                r['decision'] = 'screening (2 seeds)'
        rows.append(r)
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    df.to_csv(os.path.join(OUT, f'phase3_{tag}.csv'), index=False, float_format='%.6g')
    lines = ['| ID | Change | Reference | Seeds | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Δ mean IoU (± 2 SE) | Decision | Params | Train s | Trained on |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in df.iterrows():
        d = '—' if pd.isna(r.get('delta')) else f"{r['delta']:+.4f} ± {2 * r['se']:.4f}"
        ref = f"`{r['reference']}`" if isinstance(r['reference'], str) and r['role'] == 'change' else '—'
        dec = r.get('decision') if isinstance(r.get('decision'), str) else 'reference'
        lines.append(f"| `{r['config']}` | {r['title']} | {ref} | {int(r['n_seeds'])} | "
                     f"{r['class_accuracy_mean']:.4f} ± {r['class_accuracy_sd']:.4f} | "
                     f"{r['mean_IoU_mean']:.4f} ± {r['mean_IoU_sd']:.4f} | "
                     f"{r['IoU_ge_0.5_mean']:.4f} ± {r['IoU_ge_0.5_sd']:.4f} | "
                     f"{r['IoU_ge_0.75_mean']:.4f} ± {r['IoU_ge_0.75_sd']:.4f} | {d} | {dec} | "
                     f"{int(r['parameters']):,} | {r['train_time_s_mean']:.1f} | {r['hardware']} |")
    with open(os.path.join(OUT, f'phase3_{tag}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return df


def additivity():
    """Interaction analysis: the gain of each component alone (on R) against its contribution
    inside the combination (C minus C-without-it). Interaction = contribution in C - gain alone."""
    rows = []
    for comp, single, loo in COMPONENTS:
        alone = report.compare(single, R)
        inside = report.compare(C, loo)
        if 'delta' not in alone or 'delta' not in inside:
            continue
        rows.append({'component': comp, 'single': single, 'leave_one_out': loo,
                     'gain_alone': alone['delta'], 'se_alone': alone['se'], 'n_alone': alone['n'],
                     'gain_in_C': inside['delta'], 'se_in_C': inside['se'], 'n_in_C': inside['n'],
                     'interaction': inside['delta'] - alone['delta'],
                     'se_interaction': math.hypot(alone['se'], inside['se'])})
    df = pd.DataFrame(rows)
    comb = report.compare(C, R)
    total = {}
    if len(df) and 'delta' in comb:
        total = {'sum_of_single_gains': float(df['gain_alone'].sum()),
                 'se_sum': float(math.sqrt((df['se_alone'] ** 2).sum())),
                 'combined_gain_C_minus_R': comb['delta'], 'se_combined': comb['se'], 'n_combined': comb['n'],
                 'sum_of_contributions_in_C': float(df['gain_in_C'].sum())}
    df.to_csv(os.path.join(OUT, 'phase3_additivity.csv'), index=False, float_format='%.6g')
    return df, total


def hp_screen():
    """Stage C screening: paired per-seed differences to C on the seeds both have."""
    rows = []
    for name in STAGE_C:
        seeds = report.common_seeds(name, C)
        if not seeds:
            continue
        a, b = report.seed_values(name, seeds=seeds), report.seed_values(C, seeds=seeds)
        acc = report.seed_values(name, 'class_accuracy', seeds) - report.seed_values(C, 'class_accuracy', seeds)
        m = runs.load_metrics(name, 'dev', seeds[0])
        rows.append({'config': name, 'title': experiments.get(name)['title'], 'seeds': ','.join(map(str, seeds)),
                     'mean_IoU': a.mean(), 'delta_mean': (a - b).mean(), 'delta_min': (a - b).min(),
                     'delta_max': (a - b).max(), 'delta_accuracy': acc.mean(), 'parameters': m['parameters'],
                     'train_time_s': float(np.mean([runs.load_metrics(name, 'dev', s)['train_time_s'] for s in seeds]))})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values('delta_mean', ascending=False)
        df.to_csv(os.path.join(OUT, 'phase3_hp_screening.csv'), index=False, float_format='%.6g')
    return df


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------
def fig_effects(tables):
    """Delta validation mean IoU (+- 2 SE) of every Phase 3 comparison, grouped by stage."""
    rows = []
    for stage, df in tables:
        if not len(df) or 'delta' not in df:
            continue
        for _, r in df[df['delta'].notna()].iterrows():
            rows.append((stage, r))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 0.3 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    ticks = []
    for yy, (stage, r) in zip(y, rows):
        kept = str(r['decision']).startswith('keep')
        screen = str(r['decision']).startswith('screening')
        ax.errorbar(r['delta'], yy, xerr=2 * r['se'], fmt='none', ecolor=ps.INK_2, elinewidth=1, capsize=2.5, zorder=2)
        face = CATEGORICAL[6] if kept else 'white'
        edge = NEUTRAL if screen else CATEGORICAL[6]
        ax.scatter(r['delta'], yy, s=34, color=face, edgecolor=edge, lw=1.4, zorder=3)
        ticks.append(f"{stage} · {r['config']}  (vs {r['reference']}, n={int(r['n'])})")
    ax.axvline(0, color=ps.REF, ls=(0, (5, 3)), lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels(ticks, fontsize=7.5)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Δ validation mean IoU (configuration − its reference)')
    handles = [plt.Line2D([], [], marker='o', ls='none', color=CATEGORICAL[6], label='kept (Δ > 2 SE)'),
               plt.Line2D([], [], marker='o', ls='none', mfc='white', mec=CATEGORICAL[6], label='not kept'),
               plt.Line2D([], [], marker='o', ls='none', mfc='white', mec=NEUTRAL, label='screening (2 seeds)')]
    ax.legend(handles=handles, loc='lower right', fontsize=7.5)
    fig.text(0.01, -0.01, 'Dots: difference of the means over n seeds; bars: ± 2 standard errors. '
             'For leave-one-out rows a negative Δ means the removed component helps.', fontsize=7.5, color=ps.INK_2)
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p3_effects.png'))


def fig_additivity(df, total):
    if not len(df):
        return None
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    y = np.arange(len(df))[::-1].astype(float)
    ax.errorbar(df['gain_alone'], y + 0.12, xerr=2 * df['se_alone'], fmt='o', color=CATEGORICAL[0], ms=6,
                capsize=2.5, lw=1, label='gain alone (added to R)')
    ax.errorbar(df['gain_in_C'], y - 0.12, xerr=2 * df['se_in_C'], fmt='s', color=CATEGORICAL[1], ms=6,
                capsize=2.5, lw=1, label='contribution inside C (C − C without it)')
    labels = list(df['component'])
    if total:
        yt = -1.0
        ax.errorbar(total['sum_of_single_gains'], yt + 0.12, xerr=2 * total['se_sum'], fmt='o', color=CATEGORICAL[0],
                    ms=6, capsize=2.5, lw=1, mfc='white')
        ax.errorbar(total['combined_gain_C_minus_R'], yt - 0.12, xerr=2 * total['se_combined'], fmt='s',
                    color=CATEGORICAL[1], ms=6, capsize=2.5, lw=1, mfc='white')
        y = np.append(y, yt)
        labels.append('all three: sum of single gains (○) vs C − R (□)')
    ax.axvline(0, color=ps.REF, ls=(0, (5, 3)), lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Δ validation mean IoU (± 2 SE)')
    ax.legend(fontsize=7.5, loc='upper right')
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p3_additivity.png'))


def fig_hp(screen):
    if not len(screen):
        return None
    d = screen.sort_values('delta_mean')
    fig, ax = plt.subplots(figsize=(7.6, 0.32 * len(d) + 1.1))
    y = np.arange(len(d))
    ax.hlines(y, d['delta_min'], d['delta_max'], color=ps.INK_2, lw=1.2)
    ax.scatter(d['delta_mean'], y, s=36, color=CATEGORICAL[1], zorder=3, label='mean of the paired differences')
    ax.axvline(0, color=ps.REF, ls=(0, (5, 3)), lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([t.replace('C with ', '') for t in d['title']], fontsize=8)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Δ validation mean IoU vs C (same seed), seeds 0 and 1')
    ax.legend(fontsize=7.5, loc='lower right')
    fig.text(0.01, -0.02, 'Line: range of the per-seed differences. Screening only: the top 3 are completed to seeds 0-2 and judged with the decision rule.',
             fontsize=7.5, color=ps.INK_2)
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p3_hp_screening.png'))


def fig_learning_curves(names, colours):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
    for name in names:
        if not runs.finished_seeds(runs.source_name(name)):
            continue
        ep, a = p2.curve(name, 'val_mean_IoU')
        axes[0].plot(ep, a.mean(0), color=colours[name], lw=1.6, label=label(name))
        axes[0].fill_between(ep, a.min(0), a.max(0), color=colours[name], alpha=0.12, lw=0)
        ep, a = p2.curve(name, 'val_class_accuracy')
        axes[1].plot(ep, a.mean(0), color=colours[name], lw=1.6, label=label(name))
        for key, ls in [('train_smooth_l1', '-'), ('val_loss_smooth_l1', (0, (4, 2)))]:
            ep, b = p2.curve(name, key)
            axes[2].plot(ep, b.mean(0), color=colours[name], ls=ls, lw=1.4)
    axes[0].set_title('Validation mean IoU', loc='left', fontsize=9)
    axes[0].set_ylim(0.5, 0.96)
    axes[0].legend(fontsize=7.5, loc='lower right')
    axes[1].set_title('Validation class accuracy', loc='left', fontsize=9)
    axes[1].set_ylim(0.9, 1.002)
    axes[2].set_title('Smooth-L1 box error: training (—) vs validation (- -)', loc='left', fontsize=9)
    axes[2].set_yscale('log')
    for ax in axes:
        ax.set_xlabel('epoch')
    fig.text(0.01, -0.03, 'Lines: mean over the seeds; shading: range. The 6-epoch baseline is hidden under the first '
             '6 epochs of R (same recipe and seeds). The smooth-L1 error is logged for every configuration, also when '
             'it is not part of the loss.', fontsize=7.5, color=ps.INK_2)
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p3_learning_curves.png'))


def fig_iou_distribution(B, names, colours, io_thr):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for name in names:
        io, _ = p2.per_image(name, runs.finished_seeds(runs.source_name(name)), B)
        v, f = ecdf(io.ravel())
        axes[0].plot(v, f, color=colours[name], lw=1.6, label=label(name))
        axes[1].hist(io.ravel(), bins=np.linspace(0.3, 1, 36), color=colours[name], histtype='step', lw=1.5,
                     label=label(name), density=True)
    v, f = ecdf(io_thr)
    axes[0].plot(v, f, color=ps.INK, lw=1.1, ls=(0, (2, 2)), label='threshold reference (not learned)')
    for ax in axes:
        ps.ref_line(ax, 0.5, axis='x', label='0.5', ha='right')
        ps.ref_line(ax, 0.75, axis='x', label='0.75', ha='right')
        ax.set_xlabel('IoU per validation image (all seeds pooled)')
        ax.set_xlim(0.3, 1.0)
    axes[0].set_ylabel('share of images with IoU ≤ x')
    axes[0].legend(fontsize=7.5, loc='upper left')
    axes[1].set_ylabel('density')
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p3_iou_distribution.png'))


def fig_breakdown(B, feats, names, colours):
    g = p2.groups(feats, B)
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True)
    rows = []
    width = 0.8 / len(names)
    for ax, (gname, cat) in zip(axes, g.items()):
        levels = list(cat.categories)
        for k, name in enumerate(names):
            io, _ = p2.per_image(name, runs.finished_seeds(runs.source_name(name)), B)
            per_seed = np.array([[io[s][np.asarray(cat == lev)].mean() for lev in levels] for s in range(len(io))])
            x = np.arange(len(levels)) + (k - (len(names) - 1) / 2) * width
            ax.bar(x, per_seed.mean(0), width * 0.92, color=colours[name], label=label(name))
            ax.errorbar(x, per_seed.mean(0), yerr=per_seed.std(0, ddof=1), fmt='none', ecolor=ps.INK, lw=0.8, capsize=1.5)
            for lev, mean, sd in zip(levels, per_seed.mean(0), per_seed.std(0, ddof=1)):
                rows.append({'grouping': gname, 'level': lev, 'config': name,
                             'n_images': int(np.sum(np.asarray(cat == lev))), 'mean_IoU': mean, 'sd_over_seeds': sd})
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels(levels, fontsize=7.5)
        ax.set_title(gname, loc='left', fontsize=9)
        ax.set_ylim(0.6, 1.0)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('validation mean IoU')
    axes[0].legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'phase3_breakdown.csv'), index=False, float_format='%.5g')
    return save(fig, os.path.join(OUT, 'fig_p3_breakdown.png'))


# ------------------------------------------------------------------------------------------------
# Remaining errors of the teacher
# ------------------------------------------------------------------------------------------------
def error_decomposition(name, B, feats):
    """Which part of the box is still wrong: IoU with the predicted centre and the true size
    (centre error only), and with the true centre and the predicted size (size error only)."""
    seeds = runs.finished_seeds(runs.source_name(name))
    rows, worst = [], []
    for s in seeds:
        _, logits, P = runs.load_predictions(name, 'dev', s)
        centre_only, size_only = P.copy(), P.copy()
        centre_only[:, 2:] = B[:, 2:]
        size_only[:, :2] = B[:, :2]
        err = (P - B) * 64
        io = iou(P, B)
        rows.append({'seed': s, 'mean_IoU': io.mean(), 'mean_IoU_centre_error_only': iou(centre_only, B).mean(),
                     'mean_IoU_size_error_only': iou(size_only, B).mean(),
                     'mae_x_px': np.abs(err[:, 0]).mean(), 'mae_y_px': np.abs(err[:, 1]).mean(),
                     'mae_w_px': np.abs(err[:, 2]).mean(), 'mae_h_px': np.abs(err[:, 3]).mean(),
                     'mean_signed_w_px': err[:, 2].mean(), 'mean_signed_h_px': err[:, 3].mean(),
                     'n_IoU_below_0.75': int((io < 0.75).sum()), 'n_IoU_below_0.85': int((io < 0.85).sum()),
                     'n_misclassified': int((logits.argmax(1) != feats['class_id'].values).sum())})
        worst.append(io)
    df = pd.DataFrame(rows)
    # fit on the training images: a small train/validation gap means the remaining error is not overfitting
    from shapevision.data import load_split
    from shapevision.metrics import predict, summarise
    from shapevision.models import load_model
    Xtr, ytr, Btr = load_split('dev')['train']
    fit = []
    for s in seeds:
        model, _ = load_model(os.path.join(runs.run_dir(runs.source_name(name), 'dev', s), 'model.pt'))
        fit.append(summarise(*predict(model, Xtr, 'cpu'), ytr, Btr)[0]['mean_IoU'])
    df['train_mean_IoU'] = fit
    df.to_csv(os.path.join(OUT, 'phase3_teacher_error_decomposition.csv'), index=False, float_format='%.5g')
    io_mean = np.mean(worst, axis=0)
    cols = ['size_px', 'cnr', 'contrast', 'border_margin_px', 'clutter_near_max', 'nearest_blob_px',
            'iou_label_vs_pixel_box', 'fill_ratio']
    corr = pd.DataFrame([{'property': c, 'spearman_rho_with_IoU':
                          pd.Series(io_mean).corr(pd.Series(feats[c].values), method='spearman')} for c in cols])
    corr.to_csv(os.path.join(OUT, 'phase3_teacher_failure_correlates.csv'), index=False, float_format='%.4f')
    by_class = pd.DataFrame({'class': feats['class_name'].values, 'IoU': io_mean}).groupby('class')['IoU'].agg(
        ['mean', 'min', lambda v: (v < 0.85).mean()]).rename(columns={'<lambda_0>': 'share_below_0.85'})
    by_class.to_csv(os.path.join(OUT, 'phase3_teacher_by_class.csv'), float_format='%.5g')
    return df, corr, by_class, io_mean


def fig_teacher_errors(name, B, feats, io_mean, io_thr):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    size = B[:, 2] * 64
    for k, cls in enumerate(CLASSES):
        m = feats['class_name'].values == cls
        axes[0].scatter(size[m], io_mean[m], s=9, color=ps.CLASS_COLOURS[k], alpha=0.7, lw=0, label=cls)
    axes[0].set_xlabel('object size (px)')
    axes[0].set_ylabel('IoU (mean over seeds)')
    axes[0].set_title(f'{name}: per-image IoU vs size', loc='left', fontsize=9)
    axes[0].legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 0.06), ncol=3, markerscale=1.6)
    ps.ref_line(axes[0], 0.75, label='0.75', ha='left', label_pos=0.02)
    lab = feats['iou_label_vs_pixel_box'].values
    axes[1].scatter(lab, io_mean, s=9, color=CATEGORICAL[6], alpha=0.6, lw=0, label=name)
    axes[1].scatter(lab, io_thr, s=9, color=NEUTRAL, alpha=0.35, lw=0, label='threshold reference')
    axes[1].set_xlabel('IoU between label box and whole-pixel box of the drawn shape')
    axes[1].set_ylabel('IoU with the label box')
    axes[1].set_title('Label convention vs pixels', loc='left', fontsize=9)
    axes[1].legend(fontsize=7.5, loc='lower right', markerscale=1.6)
    fig.tight_layout()
    return save(fig, os.path.join(OUT, f'fig_p3_teacher_errors_{name}.png'))


def baseline_vs_enhanced(names):
    rows = []
    for name in names:
        r = report.summary_row(name)
        if r is None:
            continue
        cfg = experiments.get(name)
        r['MACs'] = count_macs(build_model(cfg['model']))
        r['epochs'] = cfg['optim']['epochs']
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'phase3_baseline_vs_enhanced.csv'), index=False, float_format='%.6g')
    return df


# ------------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    apply_style()
    va, Xv, yv, Bv = p2.val_data()
    feats = pd.read_csv(p2.FEATURES).set_index('image_index').loc[va]
    with open(os.path.join(ROOT, 'outputs', 'phase2', 'phase2_summary.json'), encoding='utf-8') as f:
        thr = json.load(f)['threshold_reference']['threshold_chosen_on_dev_train']
    _, io_thr = p2.threshold_reference(Xv, Bv, thr)

    ta = stage_table(STAGE_A, [R], 'stageA')
    tb = stage_table(STAGE_B, [R], 'stageB')
    tc = stage_table(STAGE_C, [C], 'stageC', screening=STAGE_C)
    td = stage_table(STAGE_D, [C], 'stageD') if STAGE_D else pd.DataFrame()
    add, total = additivity()
    screen = hp_screen()
    teacher = select_teacher() or teacher_name()
    names = list(dict.fromkeys(['p2_baseline', R, C, teacher]))
    colours = dict(zip(names, [NEUTRAL, CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[2]]))
    figs = [fig_effects([('A', ta), ('B', tb), ('C', tc), ('D', td)]), fig_additivity(add, total), fig_hp(screen),
            fig_learning_curves(names, colours), fig_iou_distribution(Bv, names, colours, io_thr),
            fig_breakdown(Bv, feats, names, colours),
            p2.fig_worst(Xv, yv, Bv, feats, teacher, out=OUT, prefix='fig_p3')]
    dec, corr, by_class, io_t = error_decomposition(teacher, Bv, feats)
    figs.append(fig_teacher_errors(teacher, Bv, feats, io_t, io_thr))
    bve = baseline_vs_enhanced(names)
    summary = {'teacher': teacher, 'additivity': add.to_dict('records'), 'additivity_total': total,
               'hp_screening': screen.to_dict('records') if len(screen) else [],
               'threshold_reference_val': {'mean_IoU': float(io_thr.mean()),
                                           'IoU_ge_0.75': float((io_thr >= 0.75).mean())},
               'teacher_error_decomposition_mean': dec.drop(columns='seed').mean().to_dict(),
               'teacher_failure_correlates': corr.to_dict('records'),
               'teacher_by_class': by_class.reset_index().to_dict('records'),
               'figures': [os.path.relpath(f, ROOT) for f in figs if f]}
    with open(SUMMARY_JSON, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, default=float)
    report.build_log()
    show = ['config', 'n_seeds', 'class_accuracy_mean', 'mean_IoU_mean', 'mean_IoU_sd', 'IoU_ge_0.75_mean', 'delta',
            'se', 'decision', 'train_time_s_mean']
    for tag, t in [('A', ta), ('B', tb), ('C', tc), ('D', td)]:
        if len(t):
            print(f'--- stage {tag}')
            print(t[[c for c in show if c in t]].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('--- additivity')
    print(add.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(json.dumps(total, indent=1, default=float))
    if len(screen):
        print('--- HP screening')
        print(screen.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('--- teacher', teacher)
    print(dec.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(by_class.to_string(float_format=lambda v: f'{v:.4f}'))
    print(corr.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(bve[[c for c in show + ['parameters', 'MACs', 'epochs'] if c in bve]].to_string(
        index=False, float_format=lambda v: f'{v:.4f}'))


if __name__ == '__main__':
    main()
