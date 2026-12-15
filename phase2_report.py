"""Phase 2 report: tables and figures for the individual enhancements (validation data only).

    python phase2_report.py            -> outputs/phase2/ (CSV + Markdown tables, PNG figures at 300 dpi)

Every number comes from the finished runs in outputs/experiments/runs/ (dev split: 5000 training
and 1000 validation images). The test set is locked and is not read here. Decisions follow the
rule fixed in DEVELOPMENT_PLAN.md (shapevision/report.py).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from shapes import CLASSES, iou                                                    # noqa: E402
from shapevision import experiments, report, runs                                 # noqa: E402
from shapevision.data import stratified_split, training_pool                      # noqa: E402
from shapevision.plots import CATEGORICAL, NEUTRAL, apply_style, draw_box, ecdf, plt, ps, save   # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'phase2')
FEATURES = os.path.join(ROOT, 'outputs', 'dataset', 'per_image_features_train.csv')
P2 = [n for n, c in experiments.REGISTRY.items() if c['phase'] == 2]
PANELS = [('Training schedule', ['p2_cosine']),
          ('Box-loss weight (baseline = 5)', ['p2_boxw1', 'p2_boxw2', 'p2_boxw10', 'p2_boxw20']),
          ('Box-loss type', ['p2_diou', 'p2_giou', 'p2_sl1_giou']),
          ('Architecture', ['p2_bn', 'p2_coordconv', 'p2_softargmax']),
          ('Data augmentation', ['p2_hflip', 'p2_hvflip'])]
COLOUR = {'p2_baseline': NEUTRAL, 'p2_epochs30': CATEGORICAL[0], 'p2_adamw': CATEGORICAL[1],
          'p2_earlystop': CATEGORICAL[0], 'p2_square': NEUTRAL}
for _, names in PANELS:
    for k, n in enumerate(names):
        COLOUR[n] = CATEGORICAL[k]
LABEL = {'p2_baseline': 'baseline (weight 5, smooth-L1)', 'p2_cosine': 'cosine decay', 'p2_boxw1': 'weight 1',
         'p2_boxw2': 'weight 2', 'p2_boxw10': 'weight 10', 'p2_boxw20': 'weight 20', 'p2_giou': 'GIoU',
         'p2_diou': 'DIoU', 'p2_sl1_giou': 'smooth-L1 + GIoU', 'p2_bn': 'BatchNorm', 'p2_coordconv': 'CoordConv',
         'p2_softargmax': 'soft-argmax centre', 'p2_hflip': 'h-flip', 'p2_hvflip': 'h+v flips',
         'p2_epochs30': '30 epochs (Adam)', 'p2_adamw': '30 epochs (AdamW)', 'p2_earlystop': 'early stopping',
         'p2_square': 'square boxes'}


def val_data():
    X, y, B = training_pool()
    _, va = stratified_split(y)
    return va, X[va], y[va], B[va]


def per_image(name, seeds, B, which=None):
    """Per-image IoU and correctness for every seed (rows = seeds)."""
    ious, correct = [], []
    for s in seeds:
        _, logits, boxes = runs.load_predictions(name, 'dev', s, which)
        ious.append(iou(boxes, B))
        correct.append(logits.argmax(1))
    return np.array(ious), np.array(correct)


# ------------------------------------------------------------------------------------------------
def comparison_table():
    rows = []
    for name in P2:
        r = report.summary_row(name)
        if r is None:
            continue
        if experiments.get(name)['reference']:
            c = report.compare(name)
            c75 = report.compare(name, metric='IoU_ge_0.75')
            r.update({k: c.get(k) for k in ('n', 'delta', 'se', 'z', 'accuracy_drop', 'decision')})
            r.update({'delta_75': c75.get('delta'), 'se_75': c75.get('se')})
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'phase2_comparison.csv'), index=False, float_format='%.6g')

    lines = ['| ID | Category | Change | Reference | Seeds | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Δ mean IoU (± 2 SE) | Decision | Params | Train s |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in df.iterrows():
        d = '—' if pd.isna(r.get('delta')) else f"{r['delta']:+.4f} ± {2 * r['se']:.4f}"
        ref = f"`{r['reference']}`" if isinstance(r['reference'], str) else '—'
        lines.append(f"| `{r['config']}` | {r['category']} | {r['title']} | {ref} | {int(r['n_seeds'])} | "
                     f"{r['class_accuracy_mean']:.4f} ± {r['class_accuracy_sd']:.4f} | "
                     f"{r['mean_IoU_mean']:.4f} ± {r['mean_IoU_sd']:.4f} | "
                     f"{r['IoU_ge_0.5_mean']:.4f} ± {r['IoU_ge_0.5_sd']:.4f} | "
                     f"{r['IoU_ge_0.75_mean']:.4f} ± {r['IoU_ge_0.75_sd']:.4f} | {d} | "
                     f"{r.get('decision') if isinstance(r.get('decision'), str) else 'reference'} | "
                     f"{int(r['parameters']):,} | {r['train_time_s_mean']:.1f} |")
    with open(os.path.join(OUT, 'phase2_comparison.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return df


def fig_effects(df):
    """Effect of each single change on validation mean IoU and IoU >= 0.75 (mean over seeds, +- 2 SE)."""
    d = df[df['delta'].notna()].copy()
    order = {c: i for i, c in enumerate(['training', 'loss', 'architecture', 'data', 'post-processing'])}
    d['o'] = d['category'].map(order)
    d = d.sort_values(['o', 'delta'], ascending=[False, True])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 0.34 * len(d) + 1.2), sharey=True)
    ylab = [f"{LABEL.get(c, c)}  (vs {LABEL.get(r, r).split(' (')[0]})" for c, r in zip(d['config'], d['reference'])]
    for ax, (col, se, title) in zip(axes, [('delta', 'se', 'Δ validation mean IoU'),
                                           ('delta_75', 'se_75', 'Δ validation share IoU ≥ 0.75')]):
        y = np.arange(len(d))
        kept = d['decision'].astype(str).str.startswith('keep').values
        ax.errorbar(d[col], y, xerr=2 * d[se], fmt='none', ecolor=ps.INK_2, elinewidth=1, capsize=2.5, zorder=2)
        ax.scatter(d[col][~kept], y[~kept], s=34, color='white', edgecolor=CATEGORICAL[6], lw=1.4, zorder=3, label='not kept')
        ax.scatter(d[col][kept], y[kept], s=34, color=CATEGORICAL[6], zorder=3, label='kept (Δ > 2 SE)')
        ax.axvline(0, color=ps.REF, ls=(0, (5, 3)), lw=1.1)
        ax.set_title(title, loc='left')
        ax.set_yticks(y)
        ax.set_yticklabels(ylab)
        ax.grid(axis='y', visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=8,
               bbox_to_anchor=(0.5, 1.0))
    seeds = sorted(set(int(n) for n in d['n']))
    fig.text(0.01, -0.01, f"Dots: mean over the training seeds (n = {' or '.join(map(str, seeds))}, see table) minus the "
             'reference mean; bars: ± 2 standard errors. The decision uses mean IoU only.', fontsize=7.5, color=ps.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, os.path.join(OUT, 'fig_p2_effects.png'))


def curve(name, key):
    seeds = runs.finished_seeds(runs.source_name(name))
    h = [runs.load_metrics(runs.source_name(name), 'dev', s)['history'] for s in seeds]
    n = min(len(x) for x in h)
    a = np.array([[row[key] for row in x[:n]] for x in h])
    return np.arange(1, n + 1), a


def fig_learning_curves():
    fig, axes = plt.subplots(1, len(PANELS), figsize=(12.5, 3.1), sharey=True)
    for ax, (title, names) in zip(axes, PANELS):
        for name in ['p2_baseline'] + names:
            if not runs.finished_seeds(name):
                continue
            ep, a = curve(name, 'val_mean_IoU')
            ax.plot(ep, a.mean(0), color=COLOUR[name], lw=1.6, marker='o', ms=3, label=LABEL[name])
            ax.fill_between(ep, a.min(0), a.max(0), color=COLOUR[name], alpha=0.12, lw=0)
        ax.set_title(title, loc='left', fontsize=9)
        ax.set_xlabel('epoch')
        ax.set_xticks(range(1, 7))
        ax.legend(fontsize=7, loc='lower right')
    axes[0].set_ylabel('validation mean IoU')
    axes[0].set_ylim(0.25, 0.92)
    fig.text(0.01, -0.03, 'Lines: mean over the training seeds; shading: range over the seeds. Validation images only.',
             fontsize=7.5, color=ps.INK_2)
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p2_learning_curves.png'))


def fig_long_training():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for name in ['p2_epochs30', 'p2_adamw']:
        if not runs.finished_seeds(name):
            continue
        ep, a = curve(name, 'val_mean_IoU')
        axes[0].plot(ep, a.mean(0), color=COLOUR[name], lw=1.6, label=LABEL[name])
        axes[0].fill_between(ep, a.min(0), a.max(0), color=COLOUR[name], alpha=0.12, lw=0)
        for s, m in zip(runs.finished_seeds(name), [runs.load_metrics(name, 'dev', s) for s in runs.finished_seeds(name)]):
            axes[0].plot(m['best_epoch'], m['val_best']['mean_IoU'], marker='v', color=COLOUR[name], ms=5, ls='none')
        for key, ls, lab in [('train_smooth_l1', '-', 'training'), ('val_loss_smooth_l1', (0, (4, 2)), 'validation')]:
            ep, b = curve(name, key)
            axes[1].plot(ep, b.mean(0), color=COLOUR[name], ls=ls, lw=1.5, label=f'{LABEL[name]}, {lab}')
    ep, a = curve('p2_baseline', 'val_mean_IoU')
    axes[0].plot(ep, a.mean(0), color=NEUTRAL, lw=1.6, label='baseline (6 epochs)')
    axes[0].set_title('Validation mean IoU (▼ best epoch of each seed)', loc='left', fontsize=9)
    axes[0].set_xlabel('epoch')
    axes[0].set_ylim(0.5, 0.95)
    axes[0].legend(fontsize=7.5, loc='lower right')
    axes[1].set_title('Smooth-L1 box loss: training vs validation', loc='left', fontsize=9)
    axes[1].set_yscale('log')
    axes[1].set_xlabel('epoch')
    axes[1].legend(fontsize=7, loc='upper right')
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p2_long_training.png'))


def fig_iou_distribution(B, names):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for name in ['p2_baseline'] + names:
        io, _ = per_image(name, runs.finished_seeds(runs.source_name(name)), B)
        v, f = ecdf(io.ravel())
        axes[0].plot(v, f, color=COLOUR[name], lw=1.6, label=LABEL[name])
        axes[1].hist(io.ravel(), bins=np.linspace(0.3, 1, 36), color=COLOUR[name], histtype='step', lw=1.5,
                     label=LABEL[name], density=True)
    for ax in axes:
        ps.ref_line(ax, 0.5, axis='x', label='0.5', ha='right')
        ps.ref_line(ax, 0.75, axis='x', label='0.75', ha='right')
        ax.set_xlabel('IoU per validation image (all seeds pooled)')
        ax.set_xlim(0.3, 1.0)
    axes[0].set_ylabel('share of images with IoU ≤ x')
    axes[0].legend(fontsize=7.5, loc='upper left')
    axes[1].set_ylabel('density')
    fig.tight_layout()
    return save(fig, os.path.join(OUT, 'fig_p2_iou_distribution.png'))


def groups(feats, B):
    size = B[:, 2] * 64
    return {'object size (px)': pd.cut(size, [10, 14, 18, 22, 26.01], right=False,
                                       labels=['10–14', '14–18', '18–22', '22–26']),
            'class': pd.Categorical(feats['class_name'].values, categories=CLASSES),
            'border margin (px)': pd.cut(feats['border_margin_px'].values, [0, 2, 4, 8, 16, 64], right=False,
                                         labels=['1–2', '2–4', '4–8', '8–16', '≥16']),
            'contrast-to-noise (quartile)': pd.qcut(feats['cnr'].values, 4, labels=['Q1 low', 'Q2', 'Q3', 'Q4 high'])}


def fig_breakdown(B, feats, names):
    g = groups(feats, B)
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True)
    rows = []
    allnames = ['p2_baseline'] + names
    width = 0.8 / len(allnames)
    for ax, (gname, cat) in zip(axes, g.items()):
        levels = list(cat.categories)
        for k, name in enumerate(allnames):
            io, _ = per_image(name, runs.finished_seeds(runs.source_name(name)), B)
            per_seed = np.array([[io[s][np.asarray(cat == lev)].mean() for lev in levels] for s in range(len(io))])
            x = np.arange(len(levels)) + (k - (len(allnames) - 1) / 2) * width
            ax.bar(x, per_seed.mean(0), width * 0.92, color=COLOUR[name], label=LABEL[name])
            ax.errorbar(x, per_seed.mean(0), yerr=per_seed.std(0, ddof=1), fmt='none', ecolor=ps.INK, lw=0.8, capsize=1.5)
            for lev, mean, sd in zip(levels, per_seed.mean(0), per_seed.std(0, ddof=1)):
                rows.append({'grouping': gname, 'level': lev, 'config': name, 'n_images': int(np.sum(np.asarray(cat == lev))),
                             'mean_IoU': mean, 'sd_over_seeds': sd})
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels(levels, fontsize=7.5)
        ax.set_title(gname, loc='left', fontsize=9)
        ax.set_ylim(0.6, 1.0)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('validation mean IoU')
    axes[0].legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'phase2_breakdown.csv'), index=False, float_format='%.5g')
    return save(fig, os.path.join(OUT, 'fig_p2_breakdown.png'))


def fig_worst(X, y, B, feats, name='p2_baseline', seed=0, n=12, out=OUT, prefix='fig_p2'):
    _, logits, boxes = runs.load_predictions(name, 'dev', seed)
    io = iou(boxes, B)
    worst = np.argsort(io)[:n]
    fig, axes = plt.subplots(2, 6, figsize=(12, 5.6))
    for ax, i in zip(axes.ravel(), worst):
        ax.imshow(X[i, 0], cmap='gray', vmin=0, vmax=1.2)
        draw_box(ax, B[i], CATEGORICAL[0], ls=(0, (3, 2)), lw=1.4)
        draw_box(ax, boxes[i], CATEGORICAL[1], lw=1.4)
        pc = CLASSES[logits[i].argmax()]
        ax.set_title(f"IoU {io[i]:.2f} · {CLASSES[y[i]]}{'' if pc == CLASSES[y[i]] else ' → ' + pc}\n"
                     f"{B[i, 2] * 64:.1f} px · margin {feats['border_margin_px'].values[i]:.1f} px",
                     fontsize=7.5)
        ps.image_axes(ax)
    handles = [plt.Line2D([], [], color=CATEGORICAL[0], ls=(0, (3, 2)), label='true box'),
               plt.Line2D([], [], color=CATEGORICAL[1], label='predicted box')]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.6)
    return save(fig, os.path.join(out, f'{prefix}_worst_{name}.png'))


def failure_correlates(B, feats):
    """Spearman correlation between per-image IoU of the baseline (mean over seeds) and image properties."""
    io, _ = per_image('p2_baseline', runs.finished_seeds('p2_baseline'), B)
    m = io.mean(0)
    cols = ['size_px', 'cnr', 'contrast', 'border_margin_px', 'clutter_near_max', 'nearest_blob_px',
            'iou_label_vs_pixel_box']
    out = []
    for c in cols:
        r = pd.Series(m).corr(pd.Series(feats[c].values), method='spearman')
        out.append({'property': c, 'spearman_rho_with_IoU': r})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(OUT, 'baseline_failure_correlates.csv'), index=False, float_format='%.4f')
    return df


def threshold_reference(X, B, thr):
    """Non-learned reference: threshold, keep the largest connected bright region, take its
    whole-pixel bounding box (pixel centres are integers, so width = last - first + 1)."""
    out = np.zeros((len(X), 4), np.float32)
    for k, img in enumerate(X[:, 0]):
        lab, n = ndimage.label(img > thr)
        if n == 0:
            out[k] = [0.5, 0.5, 0.25, 0.25]
            continue
        big = 1 + int(np.argmax(ndimage.sum(np.ones_like(img), lab, range(1, n + 1))))
        ys, xs = np.nonzero(lab == big)
        out[k] = [(xs.min() + xs.max()) / 2 / 64, (ys.min() + ys.max()) / 2 / 64,
                  (xs.max() - xs.min() + 1) / 64, (ys.max() - ys.min() + 1) / 64]
    return out, iou(out, B)


def main():
    os.makedirs(OUT, exist_ok=True)
    apply_style()
    va, Xv, yv, Bv = val_data()
    feats = pd.read_csv(FEATURES).set_index('image_index').loc[va]
    df = comparison_table()
    figs = [fig_effects(df), fig_learning_curves(), fig_long_training()]
    kept = [n for n in df.loc[df['decision'].astype(str).str.startswith('keep'), 'config']]
    best = df[df['delta'].notna()].sort_values('mean_IoU_mean', ascending=False)['config'].tolist()
    show = [n for n in kept if experiments.get(n)['trainable']]   # trained kept changes (distinct colours)
    figs += [fig_iou_distribution(Bv, show), fig_breakdown(Bv, feats, show),
             fig_worst(Xv, yv, Bv, feats, 'p2_baseline'), fig_worst(Xv, yv, Bv, feats, show[0])]
    corr = failure_correlates(Bv, feats)

    # non-learned reference: threshold chosen on the dev-TRAIN images (never on validation)
    X, y, B = training_pool()
    tr, _ = stratified_split(y)
    sub = tr[:1000]
    scores = {t: float(threshold_reference(X[sub], B[sub], t)[1].mean()) for t in np.round(np.arange(0.30, 0.61, 0.025), 3)}
    thr = max(scores, key=scores.get)
    _, io_thr = threshold_reference(Xv, Bv, thr)
    ref = {'threshold_chosen_on_dev_train': thr, 'dev_train_mean_IoU_by_threshold': scores,
           'validation': {'mean_IoU': float(io_thr.mean()), 'IoU_ge_0.5': float((io_thr >= 0.5).mean()),
                          'IoU_ge_0.75': float((io_thr >= 0.75).mean())}}
    summary = {'kept': kept, 'ranked_by_val_mean_IoU': best, 'shown_in_figures': show,
               'failure_correlates': corr.to_dict('records'), 'threshold_reference': ref,
               'figures': [os.path.relpath(f, ROOT) for f in figs]}
    with open(os.path.join(OUT, 'phase2_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    report.build_log()
    print(df[['config', 'mean_IoU_mean', 'mean_IoU_sd', 'IoU_ge_0.75_mean', 'class_accuracy_mean', 'delta', 'se',
              'decision', 'train_time_s_mean']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(json.dumps({'kept': kept, 'threshold_reference': ref['validation'], 'thr': thr}, indent=1))
    print(corr.to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()
