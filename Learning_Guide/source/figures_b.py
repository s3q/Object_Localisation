"""Figures of chapters 5 to 7 (single changes, combination, soft-argmax).

    .venv/Scripts/python.exe Learning_Guide/source/figures_b.py [name ...]
"""
import json
import math
import os
import sys

import numpy as np

from figures_a import number_grid
from figures_common import (AQUA, AXIS, BLUE, DIV, GREY, HEAT, INK, INK2, MAGENTA, NAVY, ORANGE, PRED, RED, ROOT, SEQ, TRUE, VIOLET, YELLOW, Rectangle, arrow, attempts, box, canvas, curve,
                            draw, epochs, label, load, plt, runs_table, save, scenes, show)

NAMES = ['circle', 'square', 'triangle']
OUT = {'accepted': '#1b7f4b', 'rejected': '#b3261e', 'inconclusive': '#9a5200', 'screening only': '#5a6169', 'ablation': '#5b3fa8', 'reference': NAVY}


def per_image(name, seeds=None):
    """Per-image validation IoU (seeds x images), true boxes and image indices."""
    from shapes import iou
    from shapevision import data, runs
    X, y, B = data.training_pool()
    vals, idx = [], None
    for s in seeds if seeds is not None else runs.finished_seeds(name):
        idx, _, bx = runs.load_predictions(name, 'dev', s)
        vals.append(iou(bx, B[idx]))
    return np.array(vals), B[idx], idx


# ------------------------------------------------------------------------------------------------ chapter 5
def ch5_failure():
    from shapevision import data, runs
    X, y, B = data.training_pool()
    v, b, idx = per_image('p2_baseline')
    m, size = v.mean(0), b[:, 2] * 64
    fig, axes = plt.subplots(1, 5, figsize=(9.4, 2.35), gridspec_kw=dict(width_ratios=[1.75, 1, 1, 1, 1]))
    ax = axes[0]
    ax.scatter(size, m, s=5, color=GREY, alpha=0.5, lw=0)
    bins = np.linspace(10, 26, 9)
    mid = (bins[1:] + bins[:-1]) / 2
    ax.plot(mid, [np.median(m[(size >= a) & (size < c)]) for a, c in zip(bins[:-1], bins[1:])], color=ORANGE, lw=2.2, label='median')
    ax.set(xlabel='object size (px)', ylabel='IoU (mean of 5 seeds)', ylim=(0.2, 1))
    ax.legend(loc='lower right')
    ax.set_title('Baseline, validation', fontsize=9.5)
    worst = np.argsort(m)[:4]
    _, _, bx = runs.load_predictions('p2_baseline', 'dev', 0)
    for a, k in zip(axes[1:], worst):
        show(a, X[idx[k]], f'{NAMES[y[idx[k]]]}, {size[k]:.0f} px')
        draw(a, B[idx[k]])
        draw(a, bx[k], PRED, '-')
        a.set_xlabel(f'IoU {v[0, k]:.2f} (seed 0)', fontsize=9)
    save(fig, 'ch5_failure', vector=False)


def effects(names, fname, height=None, labels=None, xlim=None):
    a = attempts().loc[names]
    fig, ax = plt.subplots(figsize=(7.4, height or (0.27 * len(names) + 0.75)))
    for k, (n, r) in enumerate(a.iterrows()):
        yy = len(a) - 1 - k
        c = OUT.get(r.outcome, INK2)
        solid = r.outcome == 'accepted'
        ax.errorbar(r.delta, yy, xerr=r.two_se, fmt='none', ecolor=c, elinewidth=1.3, capsize=2.5, zorder=2)
        ax.scatter(r.delta, yy, s=34, color=c if solid else 'white', edgecolor=c, lw=1.5, zorder=3)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (5, 3)))
    ax.set_yticks(range(len(a)), [(labels or {}).get(n, n) for n in names][::-1], fontsize=9)
    ax.grid(axis='y', visible=False)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel('Δ validation mean IoU against the named reference (bar: ± 2 standard errors)')
    used = [o for o in ('accepted', 'rejected', 'inconclusive', 'screening only', 'ablation') if (a.outcome == o).any()]
    names_ = {'accepted': 'accepted', 'rejected': 'rejected', 'inconclusive': 'no clear benefit', 'screening only': 'screening only (2 seeds)', 'ablation': 'ablation'}
    h = [plt.Line2D([], [], marker='o', ls='none', mfc=OUT[o] if o == 'accepted' else 'white', mec=OUT[o], mew=1.5, label=names_[o]) for o in used]
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.45, 1.0 + 0.32 / fig.get_size_inches()[1]), ncol=len(h), fontsize=9, handletextpad=0.2)
    save(fig, fname)


def ch5_effects():
    n = ['p2_epochs30', 'p2_earlystop', 'p2_cosine', 'p2_adamw', 'p2_boxw1', 'p2_boxw2', 'p2_boxw10', 'p2_boxw20', 'p2_giou', 'p2_diou', 'p2_sl1_giou', 'p2_bn', 'p2_coordconv', 'p2_softargmax', 'p2_hflip', 'p2_hvflip', 'p2_square']
    t = dict(zip(n, ['30 epochs', 'early stopping (vs 30 epochs)', 'cosine, 6 epochs', 'AdamW (vs 30 epochs)', 'box weight 1', 'box weight 2', 'box weight 10', 'box weight 20', 'GIoU', 'DIoU', 'smooth-L1 + GIoU', 'BatchNorm', 'CoordConv',
                     'soft-argmax', 'horizontal flips', 'both flips', 'square boxes']))
    effects(n, 'ch5_effects', labels=t)


def ch5_schedule():
    from shapevision.train import lr_at
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.3))
    for ax, ep, t in [(axes[0], 6, '6 epochs (474 updates)'), (axes[1], 30, '30 epochs (2,370 updates)')]:
        n = ep * 79
        for sch, c in (('constant', GREY), ('cosine', BLUE)):
            ax.plot(np.arange(n) / 79, [1000 * lr_at(k, n, 79, {'lr': 1e-3, 'schedule': sch}) for k in range(n)], color=c, label=sch)
        ax.set_title(t)
        ax.set_xlabel('epoch')
        ax.set_ylim(0, 1.15)
    axes[0].axvline(3, color=ORANGE, lw=1, ls=(0, (4, 2)))
    axes[0].text(2.92, 0.08, 'accuracy still 0.967', fontsize=8.5, color='#b84d12', ha='right')
    axes[1].axvline(6, color=ORANGE, lw=1, ls=(0, (4, 2)))
    axes[1].text(6.4, 0.08, 'accuracy already 0.999', fontsize=8.5, color='#b84d12')
    axes[0].set_ylabel('learning rate (× 10⁻³)')
    axes[1].legend(loc='center right', bbox_to_anchor=(1.0, 0.68))
    save(fig, 'ch5_schedule')


def ch5_smoothl1():
    beta = 0.05
    px = np.linspace(-12, 12, 481)
    e = px / 64
    s = np.where(np.abs(e) < beta, 0.5 * e ** 2 / beta, np.abs(e) - 0.5 * beta)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6))
    axes[0].plot(px, s, color=BLUE, label='smooth-L1, β = 0.05')
    axes[0].plot(px, np.abs(e), color=AXIS, ls=(0, (4, 2)), label='L1')
    axes[0].plot(px, e ** 2, color=ORANGE, label='squared error')
    axes[0].set(ylabel='loss per coordinate', xlabel='coordinate error (pixels)', ylim=(0, 0.2))
    axes[0].legend(loc='upper center', fontsize=8.6, frameon=True, facecolor='white', edgecolor='white', framealpha=1)
    axes[0].set_title('Loss')
    axes[1].plot(px, np.clip(e / beta, -1, 1), color=BLUE)
    axes[1].plot(px, 2 * e, color=ORANGE)
    axes[1].set(ylabel='gradient', xlabel='coordinate error (pixels)')
    axes[1].set_title('Gradient: what moves the weights')
    for ax in axes:
        for v in (-3.2, 3.2):
            ax.axvline(v, color=INK2, lw=0.8, ls=(0, (2, 2)))
    axes[1].text(3.5, -0.75, 'β = 3.2 px', fontsize=8.6, color=INK2)
    save(fig, 'ch5_smoothl1')


def ch5_giou():
    """Two pairs of boxes with the quantities of GIoU and DIoU, computed with the project's loss code."""
    import torch
    from shapevision.losses import iou_loss, iou_terms
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
    out = []
    for ax, t, p, name in [(axes[0], (28, 30, 18), (34, 35, 16), 'Overlapping boxes'), (axes[1], (18, 20, 12), (42, 38, 14), 'Boxes that do not touch')]:
        T, P = (torch.tensor([[a / 64, b / 64, s / 64, s / 64]], dtype=torch.float64) for a, b, s in (t, p))
        iou, union, cw, ch = (float(x) for x in iou_terms(P, T))
        g, d = float(iou_loss(P, T, 'giou')), float(iou_loss(P, T, 'diou'))
        x0, y0 = min(t[0] - t[2] / 2, p[0] - p[2] / 2), min(t[1] - t[2] / 2, p[1] - p[2] / 2)
        x1, y1 = max(t[0] + t[2] / 2, p[0] + p[2] / 2), max(t[1] + t[2] / 2, p[1] + p[2] / 2)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='#f3f0fa', ec=VIOLET, lw=1.5, ls=(0, (2, 2))))
        ax.plot([x0, x1], [y0, y1], color=VIOLET, lw=1, ls=(0, (1, 2)))
        for (cx, cy, s), c, ls, n in ((t, '#16a34a', (0, (4, 2)), 'true'), (p, PRED, '-', 'predicted')):
            ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fc='white', alpha=0.55, ec='none'))
            ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fill=False, ec=c, lw=2, ls=ls))
            ax.plot(cx, cy, 'o', color=c, ms=4)
        ax.plot([t[0], p[0]], [t[1], p[1]], color=ORANGE, lw=1.8)
        ax.text(x0, y0 - 1, 'enclosing box C (violet), centre distance (orange)', fontsize=8.3, color=INK2)
        ax.set_xlim(x0 - 2, x0 + 45)
        ax.set_ylim(y0 + 33, y0 - 4)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(name, fontsize=10)
        ax.text(x1 + 1.5, y0 + 1, f'IoU = {iou:.3f}\n1 − IoU = {1 - iou:.3f}\nGIoU loss = {g:.3f}\nDIoU loss = {d:.3f}', fontsize=9.2, va='top', linespacing=1.5)
        out.append(dict(true=t, pred=p, iou=iou, union_px=union * 4096, C_px=(cw * 64, ch * 64), giou=g, diou=d, d=math.hypot(t[0] - p[0], t[1] - p[1]), c=math.hypot(cw * 64, ch * 64)))
    save(fig, 'ch5_giou')
    print(json.dumps(out))


def ch5_broken():
    e = epochs()
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.5))
    ax = axes[0]
    t = curve(e, 'p2_bn', 'val_loss_cls')
    for s, c in zip(t.columns, [ORANGE, RED, MAGENTA]):
        ax.plot(t.index, t[s], 'o-', color=c, ms=3.5, lw=1.4, label=f'BatchNorm, seed {s}')
    b = curve(e, 'p2_baseline', 'val_loss_cls', [0, 1, 2])
    ax.plot(b.index, b.mean(axis=1), color=GREY, lw=2.2, label='baseline, mean')
    ax.set_yscale('log')
    ax.set_title('BatchNorm: validation class loss', fontsize=9.5)
    ax.set_ylim(3e-5, 12)
    ax.legend(fontsize=8, loc='lower left')
    ax = axes[1]
    for n, c, l in [('p2_baseline', GREY, 'baseline'), ('p2_coordconv', ORANGE, 'CoordConv')]:
        t = curve(e, n, 'val_class_accuracy', [0, 1, 2])
        ax.plot(t.index, t.mean(axis=1), 'o-', ms=3.5, color=c, label=l)
    ax.set_title('CoordConv: validation accuracy', fontsize=9.5)
    ax.legend(fontsize=8.5, loc='lower right')
    ax = axes[2]
    for n, c, l in [('p2_baseline', GREY, 'baseline'), ('p2_diou', YELLOW, 'DIoU'), ('p2_giou', BLUE, 'GIoU'), ('p2_sl1_giou', VIOLET, 'smooth-L1 + GIoU')]:
        t = curve(e, n, 'val_class_accuracy', [0, 1, 2])
        ax.plot(t.index, t.mean(axis=1), 'o-', ms=3.5, color=c, label=l)
    ax.axhline(0.993, color=INK2, lw=0.8, ls=(0, (4, 2)))
    ax.set_title('IoU losses: validation accuracy', fontsize=9.5)
    ax.legend(fontsize=8.5, loc='lower right')
    for ax in axes:
        ax.set_xlabel('epoch')
    save(fig, 'ch5_broken')


def ch5_flips():
    X, y, B = scenes(30, 2026)
    i = next(k for k in range(30) if y[k] == 2 and B[k, 0] < 0.42)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5))
    img, b = X[i, 0], B[i]
    h, v = b.copy(), b.copy()
    h[0], v[1] = 63 / 64 - b[0], 63 / 64 - b[1]
    for ax, im, bb, t, c in [(axes[0], img, b, 'original', INK), (axes[1], img[:, ::-1], h, 'horizontal flip: valid', '#1b7f4b'), (axes[2], img[::-1], v, 'vertical flip: never occurs', '#b3261e')]:
        show(ax, im, t)
        ax.title.set_color(c)
        draw(ax, bb)
        ax.set_xlabel(f'centre ({bb[0] * 64:.1f}, {bb[1] * 64:.1f}) px', fontsize=9)
    save(fig, 'ch5_flips', vector=False)


def ch5_curves():
    e = epochs()
    fam = [('Loss weight', [('p2_boxw1', '#9ecae1'), ('p2_boxw2', '#6baed6'), ('p2_boxw10', '#2171b5'), ('p2_boxw20', '#08306b')], ['1', '2', '10', '20']),
           ('Loss type', [('p2_giou', BLUE), ('p2_diou', YELLOW), ('p2_sl1_giou', VIOLET)], ['GIoU', 'DIoU', 'smooth-L1 + GIoU']),
           ('Architecture', [('p2_bn', RED), ('p2_coordconv', ORANGE), ('p2_softargmax', AQUA)], ['BatchNorm', 'CoordConv', 'soft-argmax']),
           ('Data and schedule', [('p2_hflip', BLUE), ('p2_hvflip', RED), ('p2_cosine', VIOLET)], ['horizontal flips', 'both flips', 'cosine'])]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7), sharey=True)
    b = curve(e, 'p2_baseline', 'val_mean_IoU', [0, 1, 2]).mean(axis=1)
    for ax, (t, items, labs) in zip(axes, fam):
        ax.plot(b.index, b, color=GREY, lw=2.6, label='baseline')
        for (n, c), lab in zip(items, labs):
            q = curve(e, n, 'val_mean_IoU', [0, 1, 2]).mean(axis=1)
            ax.plot(q.index, q, color=c, lw=1.6, label=lab)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel('epoch')
        ax.set_ylim(0.4, 0.9)
        ax.legend(fontsize=8.2, loc='lower right')
    axes[0].set_ylabel('validation mean IoU')
    save(fig, 'ch5_curves')


# ------------------------------------------------------------------------------------------------ chapter 6
def ch6_tree():
    a = attempts()
    v = lambda n: f'{a.loc[n].val_mean_IoU:.3f}'
    fig, ax = canvas(18.5, 9.2)

    def node(x, y, w, t, n, fc, ec, h=1.15):
        box(ax, x, y, w, h, f'{t}\n{v(n)}', fc, ec, 9, bold=False, lw=1.4)
    node(0.2, 7.6, 3.3, 'baseline\n6 epochs', 'p2_baseline', '#f2f4f6', GREY, 1.5)
    node(4.9, 7.6, 3.3, 'R: 30 epochs', 'p2_epochs30', '#efebfa', VIOLET, 1.5)
    node(9.9, 7.6, 3.6, 'C: combination', 'p3_comb', '#fdf1ea', ORANGE, 1.5)
    node(14.6, 7.6, 3.2, 'D: teacher', 'p3_d', '#e6f4f1', AQUA, 1.5)
    for p, q in [((3.5, 8.35), (4.9, 8.35)), ((8.2, 8.35), (9.9, 8.35)), ((13.5, 8.35), (14.6, 8.35))]:
        arrow(ax, p, q, INK, 1.6)
    label(ax, 4.2, 8.72, '+0.066', 9, '#1b7f4b', bold=True)
    label(ax, 9.05, 8.72, '+0.058', 9, '#1b7f4b', bold=True)
    label(ax, 14.05, 8.72, '+0.027', 9, '#1b7f4b', bold=True)
    groups = [(0.2, 'Phase 2: 17 single changes', [('GIoU', 'p2_giou', 1), ('soft-argmax', 'p2_softargmax', 1), ('smooth-L1 + GIoU', 'p2_sl1_giou', 0), ('cosine', 'p2_cosine', 0), ('BatchNorm', 'p2_bn', 0), ('… and 11 more', None, 0)]),
              (4.9, 'Stage A: on R', [('soft-argmax', 'p3_sa', 1), ('+ GIoU', 'p3_sl1giou', 1), ('GIoU only', 'p3_giou', 1), ('cosine', 'p3_cos', 1), ('flips', 'p3_hflip', 0), ('BatchNorm', 'p3_cos_bn', 0)]),
              (9.9, 'Stage B: around C', [('without GIoU', 'p3_loo_giou', 0), ('without cosine', 'p3_loo_cos', 0), ('without soft-argmax', 'p3_loo_sa', 0), ('GIoU only', 'p3_comb_giou', 0), ('with flips', 'p3_comb_hflip', 0)]),
              (14.3, 'Stage C: finalists', [('deep', 'p3_hp_deep', 1), ('60 epochs', 'p3_hp_ep60', 1), ('batch 32', 'p3_hp_bs32', 1), ('wide (2 seeds)', 'p3_hp_wide', 0), ('lr 0.002 (2 seeds)', 'p3_hp_lr2e3', 0)])]
    for x, t, items in groups:
        label(ax, x, 6.75, t, 9.5, NAVY, ha='left', bold=True)
        for k, (n, key, ok) in enumerate(items):
            yy = 6.15 - 0.56 * k
            ax.add_patch(Rectangle((x, yy - 0.2), 0.16, 0.38, color='#1b7f4b' if ok else '#c9ced4', lw=0))
            label(ax, x + 0.32, yy, n, 9, INK, ha='left')
            if key:
                label(ax, x + 4.05, yy, v(key), 9, INK2, ha='right')
    box(ax, 0.2, 0.35, 18.1, 1.75, '', '#eaf1fb', BLUE, lw=1.4)
    label(ax, 0.5, 1.75, 'Phase 4: the same trunk with a small dense part (trained with the recipe of C)', 9.5, NAVY, ha='left', bold=True)
    label(ax, 0.5, 1.2, f'155k {v("p4_s150")}    73k {v("p4_s75")}    44k {v("p4_s50")}    26k {v("p4_s25")}    7k {v("p4_n7")}    6k {v("p4_sep")}     then 44k with 60 epochs and batch 32:', 9.2, INK, ha='left')
    label(ax, 0.5, 0.7, f'final model, 44,326 parameters: {v("p4_s50_long")}', 10, BLUE, ha='left', bold=True)
    label(ax, 18.3, 2.5, 'numbers: validation mean IoU      green mark: accepted', 8.6, INK2, ha='right')
    save(fig, 'ch6_tree')


def ch6_rule():
    r, a = runs_table(), attempts()
    r = r[r.run_type == 'development']
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.5))
    for ax, n, t, c in zip(axes, ['p3_cos', 'p3_hflip', 'p3_cos_bn'], ['cosine: keep', 'flips: no clear benefit', 'BatchNorm: reject'], [OUT['accepted'], OUT['inconclusive'], OUT['rejected']]):
        q = a.loc[n]
        s = r[r.experiment == n].set_index('training_seed').val_mean_IoU
        f = r[r.experiment == q.reference].set_index('training_seed').val_mean_IoU.loc[s.index]
        for k, (v, col) in enumerate([(f, GREY), (s, c)]):
            ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, color=col, s=26, alpha=0.8, lw=0, zorder=3)
            ax.plot([k - 0.28, k + 0.28], [v.mean()] * 2, color=col, lw=2.4)
        ax.set_xticks([0, 1], [q.reference, n], fontsize=8.6)
        ax.set_xlim(-0.6, 2.0)
        ax.set_title(t, fontsize=10, color=c)
        ax.grid(axis='x', visible=False)
        m = f.mean()
        ax.errorbar(1.6, m + q.delta, yerr=q.two_se, fmt='D', color=c, ms=6, capsize=3, lw=1.5)
        ax.plot([0.3, 1.9], [m, m], color=GREY, lw=0.8, ls=(0, (4, 2)))
        ax.annotate(f'Δ = {q.delta:+.3f}\n± {q.two_se:.3f}'.replace('-', '−'), (1.6, m + q.delta + (q.two_se if q.delta > 0 else -q.two_se)), (0, 5 if q.delta > 0 else -5), textcoords='offset points', ha='center', va='bottom' if q.delta > 0 else 'top', fontsize=8.6)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (0.012 if q.delta < 0 else 0.002), hi + (0.012 if q.delta > 0 else 0.002))
    axes[0].set_ylabel('validation mean IoU')
    save(fig, 'ch6_rule')


def ch6_effects():
    n = ['p3_cos', 'p3_sa', 'p3_giou', 'p3_sl1giou', 'p3_hflip', 'p3_cos_bn', 'p3_comb', 'p3_comb_giou', 'p3_comb_hflip', 'p3_loo_cos', 'p3_loo_sa', 'p3_loo_giou', 'p3_hp_deep', 'p3_hp_ep60', 'p3_hp_bs32', 'p3_d']
    t = ['A  cosine (vs R)', 'A  soft-argmax (vs R)', 'A  GIoU instead (vs R)', 'A  GIoU added (vs R)', 'A  flips (vs R)', 'A  BatchNorm (vs R + cosine)', 'B  C (vs R)', 'B  C, GIoU only (vs C)', 'B  C + flips (vs C)', 'B  C without cosine (vs C)',
         'B  C without soft-argmax (vs C)', 'B  C without GIoU (vs C)', 'C  two convolutions (vs C)', 'C  60 epochs (vs C)', 'C  batch 32 (vs C)', 'D  teacher (vs C)']
    effects(n, 'ch6_effects', labels=dict(zip(n, t)))


def ch6_additivity():
    import pandas as pd
    d = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase3', 'phase3_additivity.csv'))
    a = attempts()
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    x = np.arange(3)
    ax.bar(x - 0.19, d.gain_alone, 0.35, color=VIOLET, label='alone, added to R')
    ax.bar(x + 0.19, d.gain_in_C, 0.35, color=ORANGE, label='inside C (C minus C without it)')
    ax.errorbar(x - 0.19, d.gain_alone, yerr=2 * d.se_alone, fmt='none', ecolor=INK, lw=0.9, capsize=2.5)
    ax.errorbar(x + 0.19, d.gain_in_C, yerr=2 * d.se_in_C, fmt='none', ecolor=INK, lw=0.9, capsize=2.5)
    ax.set_xticks(x, ['cosine', 'soft-argmax', 'GIoU'])
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_ylabel('gain in mean IoU')
    ax.set_ylim(-0.01, 0.073)
    ax.legend(fontsize=8.6, loc='upper left')
    ax = axes[1]
    left = 0
    for g, c, t in zip(d.gain_alone, ['#b9a9f2', '#8f78ea', VIOLET], ['cosine', 'soft-argmax', 'GIoU']):
        ax.barh(1, g, left=left, color=c, height=0.5)
        ax.text(left + g / 2, 1, t, ha='center', va='center', fontsize=8.3, color='white' if c != '#b9a9f2' else INK)
        left += g
    ax.barh(0, a.loc['p3_comb'].delta, color=ORANGE, height=0.5)
    ax.text(left + 0.002, 1, f'{left:+.3f}', va='center', fontsize=9.5)
    ax.text(a.loc['p3_comb'].delta + 0.002, 0, f"{a.loc['p3_comb'].delta:+.3f}", va='center', fontsize=9.5)
    ax.set_yticks([0, 1], ['measured: C − R', 'sum of single gains'])
    ax.set_xlim(0, 0.108)
    ax.set_xlabel('gain in mean IoU')
    ax.grid(axis='y', visible=False)
    save(fig, 'ch6_additivity')


def ch6_screen():
    a, r = attempts(), runs_table()
    r = r[(r.run_type == 'development')]
    c = r[r.experiment == 'p3_comb'].set_index('training_seed').val_mean_IoU
    names = {'p3_hp_deep': 'two convolutions per block', 'p3_hp_ep60': '60 epochs', 'p3_hp_bs32': 'batch size 32', 'p3_hp_wide': 'channels 32-64-128', 'p3_hp_lr2e3': 'learning rate 0.002', 'p3_hp_l1w10': 'smooth-L1 weight 10',
             'p3_hp_giou4': 'GIoU weight 4', 'p3_hp_giou1': 'GIoU weight 1', 'p3_hp_lr5e4': 'learning rate 0.0005', 'p3_hp_bs128': 'batch size 128'}
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for k, (n, t) in enumerate(names.items()):
        s = r[r.experiment == n].set_index('training_seed').val_mean_IoU
        d = (s.loc[[0, 1]] - c.loc[[0, 1]])
        yy = len(names) - 1 - k
        col = BLUE if k < 3 else GREY
        ax.plot([d.min(), d.max()], [yy, yy], color=col, lw=2)
        ax.scatter(d, [yy, yy], color='white', edgecolor=col, s=26, zorder=3, lw=1.3)
        ax.scatter(d.mean(), yy, color=col, s=42, zorder=4)
        ax.text(0.0255, yy, f'{d.mean():+.3f}'.replace('-', '−'), va='center', fontsize=9)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (5, 3)))
    ax.axhspan(6.5, 9.5, color=BLUE, alpha=0.06, lw=0)
    ax.text(-0.0235, 8.9, 'finalists', color=BLUE, fontsize=9.5, fontweight='bold')
    ax.set_yticks(range(len(names)), list(names.values())[::-1])
    ax.set_xlim(-0.024, 0.030)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('paired difference to C in mean IoU, seeds 0 and 1 (filled dot: mean)')
    save(fig, 'ch6_screen')
    del a


def ch6_curves():
    e = epochs()
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.8))
    for n, c, t in [('p2_epochs30', VIOLET, 'R: 30 epochs, constant rate'), ('p3_comb', ORANGE, 'C'), ('p3_hp_ep60', '#f6b48f', 'C with 60 epochs'), ('p3_d', AQUA, 'D: teacher')]:
        q = curve(e, n, 'val_mean_IoU')
        axes[0].plot(q.index, q.mean(axis=1), color=c, label=t)
        axes[0].fill_between(q.index, q.min(axis=1), q.max(axis=1), color=c, alpha=0.13, lw=0)
        if n != 'p3_hp_ep60':
            for col, ls in (('train_smooth_l1', '-'), ('val_loss_smooth_l1', (0, (4, 2)))):
                q = curve(e, n, col)
                axes[1].plot(q.index, q.mean(axis=1), color=c, ls=ls, lw=1.5)
    axes[0].set_ylim(0.6, 0.97)
    axes[0].set_title('Validation mean IoU (mean and range of the seeds)', fontsize=9.5)
    axes[0].legend(loc='lower right', fontsize=8.6)
    axes[1].set_yscale('log')
    axes[1].set_title('Box error: training (solid), validation (dashed)', fontsize=9.5)
    for ax in axes:
        ax.set_xlabel('epoch')
    save(fig, 'ch6_curves')


# ------------------------------------------------------------------------------------------------ chapter 7
Z3 = np.array([[0., 1., 0.], [1., 3., 2.], [0., 1., 0.]])


def soft3():
    p = np.exp(Z3) / np.exp(Z3).sum()
    x, y = np.meshgrid(np.arange(3.), np.arange(3.))
    xh, yh = (p * x).sum(), (p * y).sum()
    return p, x, y, xh, yh


def ch7_softmax3():
    p, x, y, xh, yh = soft3()
    fig, ax = canvas(17.6, 4.6)
    c = 0.95
    number_grid(ax, 0.2, 0.75, Z3, c, '%d', SEQ, 0, 4.2, 'scores z', size=10)
    label(ax, 1.62, 0.3, 'output of the 1 × 1 convolution', 8.5, INK2)
    arrow(ax, (3.25, 2.2), (4.35, 2.2))
    label(ax, 3.8, 2.6, 'softmax', 9, NAVY)
    number_grid(ax, 4.6, 0.75, p, c, '%.3f', SEQ, 0, 0.85, 'weights p (sum = 1)', size=9.5)
    label(ax, 6.02, 0.3, f'sum of exp(z) = {np.exp(Z3).sum():.3f}', 8.5, INK2)
    arrow(ax, (7.65, 2.2), (8.75, 2.2))
    label(ax, 8.2, 2.6, '× x, add', 9, NAVY)
    number_grid(ax, 9.0, 0.75, p * x, c, '%.3f', SEQ, 0, 0.85, 'p · x  (x = 0, 1, 2)', size=9.5)
    arrow(ax, (12.05, 2.2), (13.15, 2.2))
    label(ax, 15.3, 3.1, 'expected position', 9.5, INK2)
    label(ax, 15.3, 2.35, f'$\\hat{{x}}$ = {xh:.3f}', 14, BLUE, bold=True)
    label(ax, 15.3, 1.6, f'$\\hat{{y}}$ = {yh:.3f}', 14, BLUE, bold=True)
    label(ax, 15.3, 0.9, 'argmax would give (1, 1)', 9, INK2)
    save(fig, 'ch7_softmax3')
    print('p', p.round(4).tolist(), 'xh', xh, 'yh', yh, 'sumexp', np.exp(Z3).sum(), 'p*x', (p * x).round(4).tolist())


def ch7_gradient():
    p, x, y, xh, yh = soft3()
    g = p * (x - xh)
    fig, ax = canvas(17.6, 4.5)
    c = 0.95
    number_grid(ax, 0.6, 0.75, g, c, '%+.3f', DIV, -0.25, 0.25, 'gradient of x̂ for every score', size=8.1)
    label(ax, 2.02, 0.3, f'g = p · (x − {xh:.3f})', 9, INK2)
    z2 = Z3 + 1.0 * g / np.abs(g).max()                      # one illustrative step that increases x
    p2 = np.exp(z2) / np.exp(z2).sum()
    arrow(ax, (3.75, 2.2), (5.2, 2.2))
    label(ax, 4.47, 2.62, 'step', 9, NAVY)
    number_grid(ax, 5.5, 0.75, z2, c, '%.2f', SEQ, 0, 4.2, 'scores after one step', size=9.2)
    label(ax, 6.92, 0.3, f'z + g / {np.abs(g).max():.3f}', 9, INK2)
    arrow(ax, (8.65, 2.2), (9.9, 2.2))
    number_grid(ax, 10.2, 0.75, p2, c, '%.3f', SEQ, 0, 0.85, 'new weights', size=9.2)
    label(ax, 15.4, 2.9, f'$\\hat{{x}}$: {xh:.3f} → {(p2 * x).sum():.3f}', 13, BLUE, bold=True)
    label(ax, 15.4, 2.05, 'cells on the right gain weight,\ncells on the left lose weight', 9.2, INK2)
    save(fig, 'ch7_gradient')
    print('g', g.round(4).tolist(), 'z2', z2.round(3).tolist(), 'x2', (p2 * x).sum())


def heat_of(model, x):
    """Scores and weights of the 16 x 16 heat map, class scores and box for a batch x (torch)."""
    import torch
    with torch.no_grad():
        h = x
        for k, b in enumerate(model.blocks):
            h = b(h)
            if k == len(model.blocks) - 1:
                z = model.heat(h)[:, 0]
            h = model.pool(h)
        p = torch.softmax(z.flatten(1), 1).reshape(z.shape)
        logits, bx = model(x)
    return z.numpy(), p.numpy(), logits.numpy(), bx.numpy()


def ch7_grid():
    import torch
    m = load('p4_s50_long')
    X, y, B = scenes(12, 2026)
    i = 4
    z, p, lg, bx = heat_of(m, torch.from_numpy(X[i:i + 1]))
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.0))
    ax = axes[0]
    show(ax, X[i], '16 × 16 cells on the 64 × 64 image')
    for k in range(17):
        ax.axhline(4 * k - 0.5, color='#ffd24d', lw=0.4)
        ax.axvline(4 * k - 0.5, color='#ffd24d', lw=0.4)
    g = 1.5 + 4 * np.arange(16)
    ax.scatter(*np.meshgrid(g, g), s=1.6, color='#ffd24d')
    ax.set_xticks([1.5, 21.5, 41.5, 61.5])
    ax.set_yticks([1.5, 21.5, 41.5, 61.5])
    ax.set_xlabel('cell centres 1.5, 5.5, …, 61.5 px')
    ax = axes[1]
    v = np.abs(z[0]).max()
    im = ax.imshow(z[0], cmap=DIV, vmin=-v, vmax=v)
    ax.set_title('scores z of the final model', fontsize=9.5, fontweight='normal')
    ax.grid(False)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_yticks([0, 5, 10, 15])
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax = axes[2]
    im = ax.imshow(p[0], cmap=HEAT, vmin=0)
    top = np.argwhere(p[0] > 0.02)
    for r, c in top:
        ax.text(c, r, f'{100 * p[0, r, c]:.0f}', ha='center', va='center', fontsize=7, color='white' if p[0, r, c] > 0.6 * p[0].max() else INK)
    r0, c0 = top.min(0) - 3
    r1, c1 = top.max(0) + 3
    ax.set_xlim(max(c0, -0.5), min(c1, 15.5))
    ax.set_ylim(min(r1, 15.5), max(r0, -0.5))
    ax.plot((bx[0, 0] * 64 - 1.5) / 4, (bx[0, 1] * 64 - 1.5) / 4, 'x', color=BLUE, ms=9, mew=2.2)
    ax.set_title('weights p in % (zoom)', fontsize=9.5, fontweight='normal')
    ax.grid(False)
    ax.set_xlabel(f'x̂ = {bx[0, 0] * 64:.2f} px, true {B[i, 0] * 64:.2f} px')
    save(fig, 'ch7_grid', vector=False)
    print('true', (B[i] * 64).tolist(), 'pred', (bx[0] * 64).tolist(), 'max p', float(p.max()), 'cells > 2 %', len(top))


def ch7_examples():
    import torch
    m = load('p4_s50_long')
    X, y, B = scenes(40, 2026)
    small = [k for k in np.argsort(B[:, 2])[:12]]
    pick = [small[0], small[3]] + [k for k in range(40) if y[k] == 0][:1] + [k for k in range(40) if y[k] == 1 and B[k, 2] > 0.33][:1] + [k for k in range(40) if y[k] == 2 and B[k, 2] > 0.33][:2]
    z, p, lg, bx = heat_of(m, torch.from_numpy(X[pick]))
    fig, axes = plt.subplots(2, 6, figsize=(9.4, 3.35))
    from shapes import iou
    for c, k in enumerate(pick):
        show(axes[0, c], X[k], f'{NAMES[y[k]]}, {B[k, 2] * 64:.0f} px')
        draw(axes[0, c], B[k])
        draw(axes[0, c], bx[c], PRED, '-', 1.5)
        axes[0, c].set_xlabel(f'IoU {float(iou(bx[c], B[k])):.3f}', fontsize=9)
        show(axes[1, c], p[c], None, vmax=p[c].max(), cmap=HEAT)
        axes[1, c].plot((bx[c, 0] * 64 - 1.5) / 4, (bx[c, 1] * 64 - 1.5) / 4, 'x', color=BLUE, ms=7, mew=2)
        axes[1, c].set_xlabel(f'largest weight {100 * p[c].max():.0f} %', fontsize=9)
    save(fig, 'ch7_examples', vector=False)


def ch7_subpixel():
    import torch
    from shapevision_ai.synthetic import SceneControls, make_scene
    m, b0 = load('p4_s50_long'), load('p2_baseline')
    xs = np.arange(26, 38.001, 0.25)
    X = np.stack([make_scene(2026, SceneControls(shape=0, size=18, cx=float(v), cy=32)).image for v in xs])[:, None]
    z, p, _, bx = heat_of(m, torch.from_numpy(X))
    with torch.no_grad():
        bb = b0(torch.from_numpy(X))[1].numpy()
    arg = 1.5 + 4 * (p.reshape(len(p), -1).argmax(1) % 16)
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.8))
    ax = axes[0]
    ax.plot(xs, xs, color=AXIS, lw=1.2, ls=(0, (4, 2)), label='perfect')
    ax.plot(xs, arg, color=ORANGE, lw=1.4, drawstyle='steps-mid', label='argmax (cell centre)')
    ax.plot(xs, bx[:, 0] * 64, color=BLUE, lw=2, label='soft-argmax')
    ax.set(xlabel='true x-centre (px)', ylabel='predicted x-centre (px)')
    ax.legend(loc='upper left', fontsize=8.6)
    ax.set_title('One circle moved in steps of 0.25 px', fontsize=9.5)
    ax = axes[1]
    ax.axhline(0, color=AXIS, lw=1)
    ax.plot(xs, bb[:, 0] * 64 - xs, color=GREY, lw=1.6, label='baseline (dense regression)')
    ax.plot(xs, bx[:, 0] * 64 - xs, color=BLUE, lw=2, label='final model (soft-argmax)')
    ax.set(xlabel='true x-centre (px)', ylabel='error (px)', ylim=(-1.3, 1.6))
    ax.legend(loc='upper left', fontsize=8.6)
    ax.set_title('Error of the two learned models', fontsize=9.5)
    save(fig, 'ch7_subpixel')
    f = lambda v: (float(np.abs(v - xs).mean()), float(np.abs(v - xs).max()))
    print('mean/max abs error  soft', f(bx[:, 0] * 64), 'argmax', f(arg), 'baseline', f(bb[:, 0] * 64))


def ch7_head():
    fig, ax = canvas(18.4, 5.6)
    box(ax, 0.1, 2.6, 2.9, 1.7, 'last block, before\nits pooling\n64 × 16 × 16', '#eaf1fb', BLUE, 9)
    box(ax, 4.0, 3.4, 2.7, 1.5, '1 × 1 convolution\n64 weights + 1 bias', '#fdf1ea', ORANGE, 9)
    box(ax, 7.6, 3.4, 2.4, 1.5, 'score map z\n16 × 16', '#fdf1ea', ORANGE, 9)
    box(ax, 10.9, 3.4, 2.9, 1.5, 'softmax over all\n256 cells: weights p', '#fdf1ea', ORANGE, 9)
    box(ax, 14.8, 3.4, 3.4, 1.5, 'weighted average\nof the cell centres: x, y', '#fbe3d6', ORANGE, 9, bold=True)
    box(ax, 4.0, 0.9, 2.7, 1.5, 'max-pool, average\npool to 2 × 2', '#f2f4f6', GREY, 9)
    box(ax, 7.6, 0.9, 2.4, 1.5, 'dense layer\n256 → 80', '#f2f4f6', GREY, 9)
    box(ax, 10.9, 0.9, 2.9, 1.5, 'sigmoid: size w, h\n162 parameters', '#efebfa', VIOLET, 9)
    box(ax, 14.8, 0.9, 3.4, 1.5, 'class scores\n243 parameters', '#e6f4f1', AQUA, 9)
    arrow(ax, (3.0, 3.75), (4.0, 4.15))
    arrow(ax, (3.0, 3.1), (4.0, 1.8))
    for a, b, y in ((6.7, 7.6, 4.15), (10.0, 10.9, 4.15), (13.8, 14.8, 4.15), (6.7, 7.6, 1.65), (10.0, 10.9, 1.65)):
        arrow(ax, (a, y), (b, y))
    ax.plot([8.8, 8.8, 16.5], [0.9, 0.45, 0.45], color=INK2, lw=1.2)
    arrow(ax, (16.5, 0.45), (16.5, 0.9))
    label(ax, 9.2, 5.25, 'where is it?  (65 parameters)', 9.5, '#b84d12', bold=True)
    label(ax, 9.2, 2.75, 'what is it and how large?  (dense part)', 9.5, INK2, bold=True)
    save(fig, 'ch7_head')


def ch7_ablation():
    from shapevision import data, runs
    X, y, B = data.training_pool()
    a = attempts()
    fig = plt.figure(figsize=(9.2, 2.9))
    gs = fig.add_gridspec(1, 5, width_ratios=[2.1, 0.05, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    names = ['p4_s25', 'p4_s25_regress', 'p4_s25_regress_cc']
    r = runs_table()
    r = r[r.run_type == 'development']
    for k, (n, c) in enumerate(zip(names, [BLUE, RED, YELLOW])):
        s = r[r.experiment == n].val_mean_IoU
        ax.bar(k, s.mean(), 0.62, color=c)
        ax.scatter(np.full(3, k) + [-0.12, 0, 0.12], s, color='white', edgecolor=INK, s=18, zorder=3, lw=0.9)
        ax.text(k, s.max() + 0.03, f'{s.mean():.3f}', ha='center', fontsize=10, fontweight='bold')
    ax.axhline(0.117, color=INK2, lw=0.9, ls=(0, (4, 2)))
    ax.text(2.42, 0.135, 'always the average box', fontsize=8.2, color=INK2, ha='right', bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.8))
    ax.set_xticks(range(3), ['soft-argmax', 'dense\nregression', 'regression\n+ CoordConv'], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('validation mean IoU')
    ax.set_title('25k student, 3 seeds each', fontsize=9.5)
    ax.grid(axis='x', visible=False)
    vi, _, b1 = runs.load_predictions('p4_s25', 'dev', 0)
    _, _, b2 = runs.load_predictions('p4_s25_regress', 'dev', 0)
    d = np.abs(B[vi][:, :2] - 0.5).max(1)
    pick = [k for k in range(1000) if d[k] > 0.25][:40]
    chosen = [next(k for k in pick if y[vi[k]] == c) for c in (0, 1, 2)]
    for j, k in enumerate(chosen):
        q = fig.add_subplot(gs[j + 2])
        show(q, X[vi[k]], NAMES[y[vi[k]]])
        draw(q, B[vi[k]])
        draw(q, b1[k], PRED, '-', 1.6)
        draw(q, b2[k], '#ff6b6b', '-', 1.6)
        if j == 1:
            q.set_xlabel('green: true    blue: soft-argmax    red: dense regression', fontsize=8.8)
    save(fig, 'ch7_ablation', vector=False)
    del a


if __name__ == '__main__':
    todo = sys.argv[1:] or [k for k in list(globals()) if k[:3] in ('ch5', 'ch6', 'ch7') and callable(globals()[k])]
    for name in todo:
        globals()[name]()
