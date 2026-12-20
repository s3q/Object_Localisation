"""Figures of chapters 1 to 4 (fundamentals, data, baseline network, baseline training).

    .venv/Scripts/python.exe Learning_Guide/source/figures_a.py [name ...]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from figures_common import (AQUA, AXIS, BLUE, CLASS, DIV, GREY, INK, INK2, NAVY, ORANGE, PRED, RED, ROOT, SEQ, TRUE, VIOLET, YELLOW, Rectangle, arrow, box, canvas, curve, draw, epochs,
                            label, load, plt, runs_table, save, scenes, show)

NAMES = ['circle', 'square', 'triangle']


# ------------------------------------------------------------------------------------------------ chapter 1
def ch1_tasks():
    X, y, B = scenes(12, 2026)
    i = 4
    yy, xx = np.mgrid[0:64, 0:64]
    rng = np.random.default_rng(7)
    many = rng.normal(0.15, 0.08, (64, 64))
    objs = [(0, 17, 18, 18), (1, 46, 22, 16), (2, 33, 47, 20)]
    for c, cx, cy, s in objs:
        m = [(xx - cx) ** 2 + (yy - cy) ** 2 <= (s / 2) ** 2, (abs(xx - cx) <= s / 2) & (abs(yy - cy) <= s / 2),
             (yy >= cy - s / 2) & (yy <= cy + s / 2) & (abs(xx - cx) <= (yy - (cy - s / 2)) / 2)][c]
        many[m] += 0.6
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.75))
    show(ax[0], X[i], 'Classification: what is it?')
    ax[0].set_xlabel(f'“{NAMES[y[i]]}”')
    show(ax[1], X[i], 'Localisation: what and where?')
    draw(ax[1], B[i], PRED, '-')
    ax[1].set_xlabel(f'“{NAMES[y[i]]}” + one box (this project)')
    show(ax[2], np.clip(many, 0, 1.2), 'Detection: how many, what, where?')
    for c, cx, cy, s in objs:
        draw(ax[2], [cx / 64, cy / 64, s / 64, s / 64], CLASS[c], '-')
        ax[2].text(cx - s / 2, cy - s / 2 - 1.5, NAMES[c], color=CLASS[c], fontsize=8, fontweight='bold')
    ax[2].set_xlabel('any number of boxes with labels and scores')
    save(fig, 'ch1_tasks', vector=False)


def ch1_neuron():
    fig, ax = canvas(17.6, 4.9)
    xs, ws = [0.15, 0.80, 0.70], [1.0, -0.5, 2.0]
    for k, (x, w) in enumerate(zip(xs, ws)):
        yk = 4.2 - 1.45 * k
        box(ax, 0.3, yk - 0.4, 2.3, 0.8, f'$x_{k + 1}$ = {x:.2f}', '#eef4fb', BLUE, 10)
        arrow(ax, (2.6, yk), (5.6, 2.75 + 0.25 * (1 - k)))
        label(ax, 4.0, (yk + 2.75 + 0.25 * (1 - k)) / 2 + [0.42, 0.28, 0.42][k], f'$w_{k + 1}$ = {w:g}'.replace('-', '−'), 9.5, NAVY)
    box(ax, 5.6, 1.95, 4.6, 1.6, 'weighted sum + bias\n$z$ = 0.15 − 0.40 + 1.40 − 0.20\n= 0.95', '#f4f1fb', VIOLET, 9.5)
    label(ax, 7.9, 1.0, 'bias $b$ = −0.20', 9.5, NAVY)
    arrow(ax, (7.9, 1.25), (7.9, 1.95))
    arrow(ax, (10.2, 2.75), (11.2, 2.75))
    box(ax, 11.2, 2.0, 3.6, 1.5, 'activation\nReLU($z$) = max(0, $z$)', '#fdf1ea', ORANGE, 9.5)
    arrow(ax, (14.8, 2.75), (15.8, 2.75))
    label(ax, 16.6, 2.75, 'output\n0.95', 10.5, INK, bold=True)
    save(fig, 'ch1_neuron')


def ch1_descent():
    def f(w):
        return (w - 3) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.5), sharey=True)
    for ax, (lr, n, title) in zip(axes, [(0.05, 8, 'too small, slow'), (0.3, 8, 'suitable'), (1.04, 6, 'too large, diverges')]):
        w = np.linspace(-2.2, 8.2, 300)
        ax.plot(w, f(w), color=AXIS, lw=1.5)
        p = [0.0]
        for _ in range(n):
            p.append(p[-1] - lr * 2 * (p[-1] - 3))
        p = np.array(p)
        ax.plot(p, f(p), 'o-', color=BLUE if lr != 1.04 else RED, ms=4, lw=1.1)
        ax.text(-0.25, 7.0, 'start', fontsize=8.5, color=INK2, ha='right')
        ax.set_title(f'learning rate {lr:g} ({title})', fontsize=9.5)
        ax.set_xlabel('weight $w$')
        ax.set_ylim(-1, 26)
    axes[0].set_ylabel('loss $L(w) = (w-3)^2$')
    save(fig, 'ch1_descent')


def ch1_fitting():
    e = epochs()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    tr, va = curve(e, 'p2_epochs30', 'train_smooth_l1'), curve(e, 'p2_epochs30', 'val_loss_smooth_l1')
    ax = axes[0]
    for t, c, n in [(tr, BLUE, 'training images'), (va, ORANGE, 'validation images')]:
        ax.plot(t.index, t.mean(axis=1), color=c, label=n)
        ax.fill_between(t.index, t.min(axis=1), t.max(axis=1), color=c, alpha=0.15, lw=0)
    ax.set_yscale('log')
    ax.set_xlabel('epoch')
    ax.set_ylabel('box error (smooth-L1, log scale)')
    ax.legend(loc='upper right')
    ax.set_title('30-epoch baseline, 5 seeds')
    ax = axes[1]
    g = va.mean(axis=1) - tr.mean(axis=1)
    ax.bar(g.index, 1000 * g, color=[GREY if v < 0 else VIOLET for v in g], width=0.75)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_ylim(-1.5, 2.2)
    ax.set_xlabel('epoch')
    ax.set_ylabel('gap: validation − training (× 10⁻³)')
    ax.set_title('Generalisation gap')
    ax.text(4.6, -1.25, f'epoch 1: {1000 * g.iloc[0]:.0f} (training values are averages over the epoch)'.replace('-', '−'), fontsize=8.1, color=INK2)
    save(fig, 'ch1_fitting')


def ch1_seeds():
    d = json.load(open(os.path.join(ROOT, 'outputs', 'baseline', 'seed_sensitivity.json'), encoding='utf-8'))
    iou = np.array([r['results']['mean IoU'] for r in d['runs']])
    i75 = np.array([r['results']['IoU >= 0.75'] for r in d['runs']])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 1.75))
    for ax, v, ref, t in [(axes[0], iou, 0.8305, 'mean IoU'), (axes[1], i75, 0.874, 'share of boxes with IoU ≥ 0.75')]:
        m, s = v.mean(), v.std(ddof=1)
        ax.axvspan(m - s, m + s, color=BLUE, alpha=0.12, lw=0)
        ax.axvline(m, color=BLUE, lw=1.2)
        ax.scatter(v, np.linspace(0.2, 0.8, len(v)), color=BLUE, s=26, zorder=3)
        ax.scatter([ref], [0.5], marker='D', color=ORANGE, s=36, zorder=4)
        ax.annotate('lecturer', (ref, 0.5), (6, 3), textcoords='offset points', fontsize=8.5, color='#b84d12')
        ax.set_yticks([])
        ax.set_ylim(0, 1)
        ax.grid(axis='y', visible=False)
        ax.set_title(f'{t}: {m:.3f} ± {s:.3f}', fontsize=9.5)
    save(fig, 'ch1_seeds')


# ------------------------------------------------------------------------------------------------ chapter 2
def replay(index, seed=0):
    """Repeat the random draws of make_shapes up to image `index`; return the steps of that image."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    for _ in range(index + 1):
        c = rng.integers(3)
        s = rng.uniform(10, 26)
        cx, cy = rng.uniform(s / 2 + 1, 64 - s / 2 - 1, 2)
        img = rng.normal(0.15, 0.08, (64, 64))
        noise = img.copy()
        blobs = []
        for _ in range(3):
            bx, by = rng.uniform(0, 64, 2)
            img += 0.15 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / 20)
            blobs.append((float(bx), float(by)))
        clutter = img.copy()
        m = [(xx - cx) ** 2 + (yy - cy) ** 2 <= (s / 2) ** 2, (np.abs(xx - cx) <= s / 2) & (np.abs(yy - cy) <= s / 2),
             (yy >= cy - s / 2) & (yy <= cy + s / 2) & (np.abs(xx - cx) <= (yy - (cy - s / 2)) / 2)][c]
        step = rng.uniform(0.5, 0.8)
        img[m] += step
    return dict(c=int(c), s=float(s), cx=float(cx), cy=float(cy), noise=noise, blobs=blobs, clutter=clutter, mask=m, step=float(step), raw=img, image=np.clip(img, 0, 1.2).astype(np.float32))


EXAMPLE = 5                                                              # the training image used as the running example


def ch2_construct(index=EXAMPLE):
    from shapevision.data import training_pool
    X, y, B = training_pool()
    r = replay(index)
    assert np.array_equal(r['image'], X[index, 0]) and r['c'] == y[index], 'the replay must be bit-identical'
    fig, ax = plt.subplots(1, 5, figsize=(9.4, 2.35))
    show(ax[0], r['noise'], '1  noise N(0.15, 0.08²)')
    show(ax[1], r['clutter'], '2  + three faint blobs')
    for bx, by in r['blobs']:
        ax[1].plot(bx, by, '+', color='#ffb000', ms=9, mew=1.6)
    show(ax[2], r['mask'] * 1.2, '3  mask of the object')
    ax[2].set_xlabel(f"{NAMES[r['c']]}, s = {r['s']:.2f} px", fontsize=9)
    show(ax[3], r['raw'], '4  + brightness step')
    ax[3].set_xlabel(f"+{r['step']:.3f} on {int(r['mask'].sum())} pixels", fontsize=9)
    show(ax[4], X[index], '5  clipped, with its label')
    draw(ax[4], B[index])
    ax[4].set_xlabel('box ({:.3f}, {:.3f}, {:.3f}, {:.3f})'.format(*B[index]), fontsize=9)
    save(fig, 'ch2_construct', vector=False)
    print(json.dumps({'index': index, 'class': r['c'], 's': r['s'], 'cx': r['cx'], 'cy': r['cy'], 'step': r['step'], 'mask': int(r['mask'].sum()), 'blobs': r['blobs'], 'B': B[index].tolist(),
                      'min': float(X[index].min()), 'max': float(X[index].max()), 'raw_min': float(r['raw'].min()), 'raw_max': float(r['raw'].max())}))


def ch2_coords(index=EXAMPLE):
    from shapevision.data import training_pool
    X, y, B = training_pool()
    xc, yc, w, h = B[index].astype(float) * 64
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw=dict(width_ratios=[1, 1.02]))
    ax = axes[0]
    show(ax, X[index], 'Whole image: 64 × 64 pixels')
    draw(ax, B[index])
    ax.plot(xc, yc, 'x', color=TRUE, ms=7, mew=2)
    ax.set_xticks([0, 16, 32, 48, 63])
    ax.set_yticks([0, 16, 32, 48, 63])
    ax.set_xlabel('x = column (pixels)')
    ax.set_ylabel('y = row (pixels, downwards)')
    ax = axes[1]
    ax.imshow(X[index, 0], cmap='gray', vmin=0, vmax=1.2, interpolation='nearest')
    x0, x1, y0, y1 = xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2
    ax.set_xlim(x0 - 6, x1 + 6)
    ax.set_ylim(y1 + 6, y0 - 6)
    draw(ax, B[index], lw=2.2)
    ax.plot(xc, yc, 'x', color=TRUE, ms=9, mew=2.4)
    kw = dict(fontsize=8.8, color='white', bbox=dict(boxstyle='round,pad=0.25', fc='#12436d', ec='none', alpha=0.92))
    ax.text(xc, yc + 1.6, f'centre ({xc:.2f}, {yc:.2f}) px\n= ({xc / 64:.4f}, {yc / 64:.4f}) of the image', ha='center', va='top', **kw)
    ax.text(x0 - 2, y0 - 1, f'({x0:.2f}, {y0:.2f})', ha='left', va='bottom', **kw)
    ax.text(x1 + 2, y1 + 1, f'({x1:.2f}, {y1:.2f})', ha='right', va='top', **kw)
    ax.set_title(f'Zoom: w = h = {w:.2f} px = {w / 64:.4f}', fontsize=9.5, fontweight='normal')
    ax.grid(False)
    ax.set_xlabel('x (pixels)')
    save(fig, 'ch2_coords', vector=False)


def ch2_stats():
    f = pd.read_csv(os.path.join(ROOT, 'outputs', 'dataset', 'per_image_features_train.csv'))
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), gridspec_kw=dict(width_ratios=[1, 1.05, 1.15]))
    ax = axes[0]
    ax.hist(f.size_px, bins=np.arange(10, 26.01, 1), color=VIOLET, edgecolor='white')
    ax.axhline(375, color=INK2, lw=1, ls=(0, (4, 2)))
    ax.set(xlabel='object size s (px)', ylabel='images', ylim=(0, 470))
    ax.set_title('Size: uniform (dashed: 375 per bin)', fontsize=9.8)
    ax = axes[1]
    for k in (1, 0, 2):
        q = f[f.class_id == k]
        ax.scatter(q.size_px, q.mask_area_px, s=2.5, alpha=0.4, color=CLASS[k], lw=0, rasterized=True)
        ax.text(26.2, q.mask_area_px[q.size_px > 25].mean() + 10, NAMES[k], color=[BLUE, '#b84d12', '#007a63'][k], fontsize=9, va='center')
    ax.set(xlabel='object size s (px)', ylabel='visible pixels', xlim=(9.5, 30.5), ylim=(0, 700))
    ax.set_xticks([10, 14, 18, 22, 26])
    ax.set_title('Same box, different area', fontsize=9.8)
    ax = axes[2]
    v = ['x_centre', 'y_centre', 'width', 'height', 'centre_offset']
    c = f[v].corr().to_numpy()
    ax.imshow(c, cmap=DIV, vmin=-1, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{c[i, j]:+.2f}'.replace('-', '−'), ha='center', va='center', fontsize=8.6, color='white' if abs(c[i, j]) > 0.6 else INK)
    n = ['x', 'y', 'width', 'height', 'distance from\nthe middle']
    ax.set_xticks(range(5), ['x', 'y', 'width', 'height', 'distance'], fontsize=8.6)
    ax.set_yticks(range(5), n, fontsize=8.6)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title('Pearson correlations', fontsize=9.8)
    save(fig, 'ch2_stats', vector=False)


def ch2_samples():
    from shapevision.data import training_pool
    X, y, B = training_pool()
    e = pd.read_csv(os.path.join(ROOT, 'outputs', 'dataset', 'selected_examples.csv'))
    rnd = list(e[e.figure == 'fig1_sample_images'].image_index)
    ext = [(i, g) for g in ('Smallest objects', 'Most clutter beside the object', 'Lowest contrast') for i in list(e[e.group == g].image_index)[:2]]
    assert len(rnd) == 12 and len(ext) == 6, e.group.unique()
    fig, axes = plt.subplots(3, 6, figsize=(9.4, 5.6))
    sel = e.drop_duplicates('image_index').set_index('image_index')
    for ax, i in zip(axes[:2].flat, rnd):
        show(ax, X[i], f'{NAMES[y[i]]}, {B[i, 2] * 64:.1f} px')
        draw(ax, B[i], CLASS[y[i]], '-', 1.5)
        ax.set_xlabel(f'#{i}', fontsize=8.5, labelpad=2)
    for ax, (i, g) in zip(axes[2], ext):
        show(ax, X[i], {'S': 'smallest', 'M': 'most clutter', 'L': 'lowest contrast'}[g[0]])
        ax.title.set_color(NAVY)
        ax.title.set_fontweight('bold')
        draw(ax, B[i], CLASS[y[i]], '-', 1.5)
        ax.set_xlabel({'S': f'#{i}: {B[i, 2] * 64:.1f} px', 'M': f'#{i}: clutter {sel.clutter_near_max[i]:.2f}', 'L': f'#{i}: contrast {sel.contrast[i]:.2f}'}[g[0]], fontsize=8.5, labelpad=2)
    save(fig, 'ch2_samples', vector=False)


def ch2_hard():
    """Measured validation IoU of the baseline by object size, next to the pure geometry."""
    d = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase2', 'phase2_breakdown.csv'))
    d = d[d.grouping == 'object size (px)']
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7))
    ax = axes[0]
    sh = np.linspace(0, 6, 200)
    for s, c in [(10, '#5f9fe8'), (18, BLUE), (26, '#0f4a96')]:
        v = np.clip((s - sh) / (s + sh), 0, None)
        ax.plot(sh, v, color=c)
        ax.text(6.08, v[-1], f'{s} px', color=c, va='center', fontsize=9)
        ax.plot(s / 7, 0.75, 'o', color=c, ms=5)
    ax.axhline(0.75, color=INK2, lw=0.9, ls=(0, (5, 3)))
    ax.text(0.05, 0.735, 'IoU 0.75', fontsize=8.5, color=INK2, va='top')
    ax.set(xlabel='horizontal shift of the box (pixels)', ylabel='IoU', xlim=(0, 6.9), ylim=(0.2, 1.02))
    ax.set_title('Geometry: the same shift hurts small boxes more', fontsize=9.5)
    ax = axes[1]
    lv = list(dict.fromkeys(d.level))
    for k, (n, c, t) in enumerate([('p2_baseline', GREY, 'baseline, 6 epochs'), ('p2_epochs30', VIOLET, '30 epochs')]):
        q = d[d.config == n].set_index('level').loc[lv]
        x = np.arange(4) + (k - 0.5) * 0.38
        ax.bar(x, q.mean_IoU, 0.35, color=c, label=t)
        ax.errorbar(x, q.mean_IoU, yerr=q.sd_over_seeds, fmt='none', ecolor=INK, lw=0.8, capsize=2)
        for a, b in zip(x, q.mean_IoU):
            ax.text(a, 0.515, f'{b:.2f}', ha='center', fontsize=8.3, color='white')
    ax.set_xticks(range(4), [v + ' px' for v in lv])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel('validation mean IoU')
    ax.legend(loc='upper left', ncol=2, fontsize=8.5)
    ax.set_title('Measured: small objects score lower', fontsize=9.5)
    save(fig, 'ch2_hard')


# ------------------------------------------------------------------------------------------------ chapter 3
def ch3_arch():
    fig, ax = canvas(18.6, 6.6, ylim=(0.0, 6.6))
    sizes = {64: 2.9, 32: 2.15, 16: 1.6, 8: 1.15}

    def vol(x, yc, side, depth, text_top, text_bot, c):
        s, n = sizes[side], {1: 1, 16: 3, 32: 4, 64: 5}[depth]
        for k in range(n - 1, -1, -1):
            z = 2 + (n - k) * 0.01
            ax.add_patch(Rectangle((x + 0.13 * k, yc - s / 2 + 0.13 * k), s, s, fc='white', ec=c, lw=0.9, zorder=z))
            ax.add_patch(Rectangle((x + 0.13 * k, yc - s / 2 + 0.13 * k), s, s, fc=c, alpha=0.13, ec='none', zorder=z))
        label(ax, x + s / 2 + 0.065 * (n - 1), yc + s / 2 + 0.13 * n + 0.22, text_top, 9, INK, bold=True)
        label(ax, x + s / 2 + 0.065 * (n - 1), yc - s / 2 - 0.28, text_bot, 8, INK2)
        return x + s + 0.13 * (n - 1)
    yc = 4.15
    x = vol(0.2, yc, 64, 1, '1 × 64 × 64', 'input image', GREY)
    spec = [(32, 16, '16 × 32 × 32', 'conv 3 × 3 (1→16)\nReLU, max-pool\n160 parameters'), (16, 32, '32 × 16 × 16', 'conv 3 × 3 (16→32)\nReLU, max-pool\n4,640 parameters'),
            (8, 64, '64 × 8 × 8', 'conv 3 × 3 (32→64)\nReLU, max-pool\n18,496 parameters')]
    for side, d, top, bot in spec:
        arrow(ax, (x + 0.1, yc), (x + 0.75, yc))
        x2 = x + 0.85
        s = sizes[side]
        x = vol(x2, yc, side, d, top, '', BLUE)
        label(ax, x2 + s / 2 + 0.1, 1.6, bot, 8.3, INK2)
    arrow(ax, (x + 0.1, yc), (x + 0.75, yc))
    box(ax, x + 0.85, yc - 1.7, 0.42, 3.4, '', '#fdf1ea', ORANGE, r=0.05)
    label(ax, x + 1.06, yc + 2.0, '4,096', 9, INK, bold=True)
    label(ax, x + 1.06, 1.75, 'flatten', 8.3, INK2)
    arrow(ax, (x + 1.35, yc), (x + 2.0, yc))
    box(ax, x + 2.1, yc - 0.85, 0.42, 1.7, '', '#fbe3d6', ORANGE, r=0.05)
    label(ax, x + 2.31, yc + 1.15, '128', 9, INK, bold=True)
    label(ax, x + 2.45, 1.6, 'dense, ReLU\n524,416\nparameters', 8.3, INK2)
    xr = x + 2.6
    arrow(ax, (xr, yc + 0.35), (xr + 0.8, yc + 1.35))
    arrow(ax, (xr, yc - 0.35), (xr + 0.8, yc - 1.35))
    box(ax, xr + 0.85, yc + 0.85, 2.75, 1.05, 'class head\n3 scores (387)', '#e6f4f1', AQUA, 8.6)
    box(ax, xr + 0.85, yc - 1.9, 2.75, 1.05, 'box head, sigmoid\n4 values (516)', '#efebfa', VIOLET, 8.6)
    label(ax, 9.3, 0.4, 'Total: 160 + 4,640 + 18,496 + 524,416 + 387 + 516 = 548,615 parameters', 10, NAVY, bold=True)
    save(fig, 'ch3_arch')


CONV_IN = np.array([[0.1, 0.2, 0.1, 0.8, 0.9, 0.8], [0.2, 0.1, 0.2, 0.9, 0.8, 0.9], [0.1, 0.1, 0.1, 0.8, 0.9, 0.8], [0.2, 0.2, 0.1, 0.9, 0.9, 0.8], [0.1, 0.1, 0.2, 0.1, 0.2, 0.1], [0.2, 0.1, 0.1, 0.2, 0.1, 0.1]])
CONV_K = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], float)


def conv2d(a, k):
    n = a.shape[0] - k.shape[0] + 1
    return np.array([[np.sum(a[i:i + 3, j:j + 3] * k) for j in range(n)] for i in range(n)])


def number_grid(ax, x, y, a, cell, fmt, cmap, vmin, vmax, title=None, marks=(), size=8.2):
    """Draw an array as coloured cells with numbers; marks = (row, col, height, width, colour)."""
    n, m = a.shape
    for i in range(n):
        for j in range(m):
            v = a[i, j]
            col = cmap((v - vmin) / (vmax - vmin))
            ax.add_patch(Rectangle((x + j * cell, y + (n - 1 - i) * cell), cell, cell, fc=col, ec='white', lw=1, zorder=2))
            lum = 0.3 * col[0] + 0.59 * col[1] + 0.11 * col[2]
            label(ax, x + (j + 0.5) * cell, y + (n - 0.5 - i) * cell, (fmt % v).replace('-', '−'), size, 'white' if lum < 0.5 else INK)
    for i, j, h, w, c in marks:
        ax.add_patch(Rectangle((x + j * cell, y + (n - i - h) * cell), w * cell, h * cell, fill=False, ec=c, lw=2, zorder=6))
    if title:
        label(ax, x + m * cell / 2, y + n * cell + 0.3, title, 9.3, INK, bold=True)


def ch3_conv():
    out = conv2d(CONV_IN, CONV_K)
    relu = np.maximum(out, 0)
    pool = relu.reshape(2, 2, 2, 2).max(axis=(1, 3))
    fig, ax = canvas(17.6, 5.4)
    gray = plt.get_cmap('Greys')
    number_grid(ax, 0.1, 0.55, CONV_IN, 0.68, '%.1f', gray, -0.15, 1.3, 'input patch (6 × 6)', [(0, 1, 3, 3, RED)])
    label(ax, 4.62, 2.5, '$\\ast$', 20)
    number_grid(ax, 5.0, 1.55, CONV_K, 0.68, '%d', DIV, -1.6, 1.6, 'kernel (3 × 3)')
    arrow(ax, (7.2, 2.6), (7.75, 2.6))
    number_grid(ax, 7.9, 1.2, out, 0.72, '%.1f', DIV, -2.6, 2.6, 'convolution (4 × 4)', [(0, 1, 1, 1, RED)])
    arrow(ax, (10.95, 2.6), (11.5, 2.6))
    number_grid(ax, 11.65, 1.2, relu, 0.72, '%.1f', SEQ, 0, 3.4, 'ReLU', [(0, 0, 2, 2, ORANGE)])
    arrow(ax, (14.7, 2.6), (15.25, 2.6))
    number_grid(ax, 15.4, 1.9, pool, 0.72, '%.1f', SEQ, 0, 3.4, 'max-pool 2 × 2', [(0, 0, 1, 1, ORANGE)])
    label(ax, 2.1, 0.15, 'a vertical edge between columns 3 and 4', 8.5, INK2)
    save(fig, 'ch3_conv')
    print('conv', out.round(2).tolist(), 'pool', pool.round(2).tolist())


def ch3_shares():
    names = ['conv 1', 'conv 2', 'conv 3', 'dense', 'class head', 'box head']
    par = np.array([160, 4640, 18496, 524416, 387, 516])
    mac = np.array([16 * 64 * 64 * 1 * 9, 32 * 32 * 32 * 16 * 9, 64 * 16 * 16 * 32 * 9, 4096 * 128, 128 * 3, 128 * 4])
    assert par.sum() == 548615 and mac.sum() == 10552192
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.4), sharey=True)
    for ax, v, t, c in [(axes[0], par, 'Parameters (total 548,615)', ORANGE), (axes[1], mac, 'Multiply–accumulates per image (10.55 M)', BLUE)]:
        p = 100 * v / v.sum()
        ax.barh(range(6), p, color=c, height=0.62)
        for k, (a, b) in enumerate(zip(p, v)):
            ax.text(a + 1.2, k, f'{a:.1f} %  ({b:,})' if a >= 0.05 else f'< 0.1 %  ({b:,})', va='center', fontsize=8.6)
        ax.set_xlim(0, 135)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel('share (%)')
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(6), names)
    axes[0].invert_yaxis()
    save(fig, 'ch3_shares')


def ch3_receptive():
    X, y, B = scenes(40, 2026)
    i = int(np.argmax(B[:, 2]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axes[0]
    show(ax, X[i], f'{NAMES[y[i]]}, {B[i, 2] * 64:.0f} px wide')
    xc, yc = B[i, :2] * 64
    for rf, c in [(3, '#ffb000'), (8, ORANGE), (18, RED), (22, BLUE)]:
        ax.add_patch(Rectangle((xc - rf / 2, yc - rf / 2), rf, rf, fill=False, ec=c, lw=1.8))
        ax.text(xc + rf / 2 + 0.6, yc - rf / 2 + 1.2, str(rf), color=c, fontsize=8.5, fontweight='bold', va='center')
    ax = axes[1]
    layers = ['input', 'conv 1', 'pool 1', 'conv 2', 'pool 2', 'conv 3', 'pool 3']
    base, deep = [1, 3, 4, 8, 10, 18, 22], [1, 5, 6, 14, 16, 32, 36]
    ax.plot(layers, base, 'o-', color=GREY, label='one convolution per block (baseline, C, final model)')
    ax.plot(layers, deep, 's-', color=AQUA, label='two convolutions per block (teacher D)')
    for k, (a, b) in enumerate(zip(base, deep)):
        ax.annotate(a, (k, a), (0, -12), textcoords='offset points', ha='center', fontsize=8.5, color=GREY)
        if b != a:
            ax.annotate(b, (k, b), (0, 6), textcoords='offset points', ha='center', fontsize=8.5, color='#007a63')
    ax.axhspan(10, 26, color=ORANGE, alpha=0.10, lw=0)
    ax.text(0.02, 24.2, 'object sizes 10–26 px', fontsize=8.5, color='#a8481a')
    ax.set_ylabel('receptive field (pixels)')
    ax.set_ylim(-4, 50)
    ax.legend(loc='upper left', fontsize=8.5)
    save(fig, 'ch3_receptive', vector=False)


def ch3_maps():
    import torch
    m = load('p2_baseline', 'full', 0)
    X, _, _ = scenes(12, 2026)
    i = 4
    h, acts = torch.from_numpy(X[i:i + 1]), []
    with torch.no_grad():
        for b in m.blocks:
            h = b(h)
            acts.append(h[0].numpy())
            h = m.pool(h)
    k1 = m.blocks[0][0].weight.detach().numpy()[:, 0]
    fig = plt.figure(figsize=(8.8, 3.6))
    gs = fig.add_gridspec(4, 13, width_ratios=[2.2] + [1] * 12)
    show(fig.add_subplot(gs[0:2, 0]), X[i], 'input')
    order = np.argsort(-np.abs(k1).sum((1, 2)))[:12]
    v = np.abs(k1).max()

    def cell(r, c, a, **kw):
        q = fig.add_subplot(gs[r, c + 1])
        q.imshow(a, **kw)
        q.set_xticks([])
        q.set_yticks([])
        q.grid(False)
        return q

    def title(q, text):
        q.annotate(text, (0, 1), (0, 4), xycoords='axes fraction', textcoords='offset points', fontsize=9.5, va='bottom', annotation_clip=False).set_in_layout(False)
    for c, j in enumerate(order):
        q = cell(0, c, k1[j], cmap=DIV, vmin=-v, vmax=v)
        if c == 0:
            title(q, '12 of the 16 learned 3 × 3 kernels of conv 1 (red positive, blue negative)')
    for r, (a0, t) in enumerate(zip(acts, ['their feature maps after ReLU (64 × 64)', '12 of 32 feature maps of block 2 (32 × 32)', '12 of 64 feature maps of block 3 (16 × 16)'])):
        pick = order if r == 0 else np.argsort(-a0.reshape(len(a0), -1).max(1))[:12]
        for c, j in enumerate(pick):
            q = cell(r + 1, c, a0[j], cmap='magma', vmin=0)
            if c == 0:
                title(q, t)
    fig.get_layout_engine().set(hspace=0.16, wspace=0.03)
    fig.canvas.draw()
    fig.set_layout_engine('none')                                        # keep the layout, then let the row titles count for the crop
    for t in fig.findobj(plt.Annotation):
        t.set_in_layout(True)
    save(fig, 'ch3_maps', vector=False)


def ch3_graph():
    fig, ax = canvas(19, 6.0)
    box(ax, 0.1, 2.55, 2.7, 1.2, 'image batch\n64 × 1 × 64 × 64', '#f2f4f6', GREY, 9)
    box(ax, 3.6, 2.3, 3.6, 1.7, 'shared body\n3 conv blocks + dense\n547,712 parameters', '#eaf1fb', BLUE, 9)
    box(ax, 8.5, 4.2, 2.7, 1.2, 'class head\n387 parameters', '#e6f4f1', AQUA, 9)
    box(ax, 8.5, 0.9, 2.7, 1.2, 'box head\n516 parameters', '#efebfa', VIOLET, 9)
    box(ax, 12.2, 4.2, 3.2, 1.2, 'cross-entropy\n1.090', '#e6f4f1', AQUA, 9)
    box(ax, 12.2, 0.9, 3.2, 1.2, '5 × smooth-L1\n5 × 0.1755 = 0.877', '#efebfa', VIOLET, 9)
    box(ax, 16.5, 2.55, 2.4, 1.2, 'total loss\n1.968', '#fdf1ea', ORANGE, 9.5, bold=True)
    for a, b in [((2.8, 3.15), (3.6, 3.15)), ((7.2, 3.5), (8.5, 4.6)), ((7.2, 2.8), (8.5, 1.7)), ((11.2, 5.0), (12.2, 5.0)), ((11.2, 1.7), (12.2, 1.7)), ((15.4, 4.6), (16.5, 3.5)), ((15.4, 1.7), (16.5, 2.8))]:
        arrow(ax, a, b, INK2, 1.3)
    for a, b in [((17.1, 2.5), (15.45, 1.15)), ((17.1, 3.8), (15.45, 5.15)), ((12.15, 4.6), (11.25, 4.6)), ((12.15, 1.25), (11.25, 1.25)), ((8.45, 5.1), (6.0, 4.05)), ((8.45, 1.15), (6.0, 2.25))]:
        arrow(ax, a, b, RED, 1.3, ls=(0, (4, 2)))
    label(ax, 5.6, 5.0, 'gradient norm 0.108', 8.8, RED)
    label(ax, 5.6, 1.25, 'gradient norm 0.717', 8.8, RED)
    label(ax, 0.3, 0.2, 'grey arrows: forward pass      red dashed arrows: gradients, computed backwards from the loss', 9, INK2, ha='left')
    save(fig, 'ch3_graph')


# ------------------------------------------------------------------------------------------------ chapter 4
def ch4_loop():
    fig, ax = canvas(17, 5.6)
    steps = [('1  shuffle', 'randperm(6000)\n94 index batches', '#f2f4f6', GREY), ('2  forward', 'images → scores\nand boxes', '#eaf1fb', BLUE), ('3  loss', 'cross-entropy\n+ 5 × smooth-L1', '#fdf1ea', ORANGE),
             ('4  backward', 'gradient of the loss\nfor every weight', '#fbe9e7', RED), ('5  step', 'Adam moves all\n548,615 weights', '#e6f4f1', AQUA)]
    for k, (t, s, f, e) in enumerate(steps):
        x = 0.2 + 3.38 * k
        box(ax, x, 2.6, 2.85, 1.75, '', f, e)
        label(ax, x + 1.42, 3.95, t, 10, {ORANGE: '#b84d12', AQUA: '#007a63', GREY: INK}.get(e, e), bold=True)
        label(ax, x + 1.42, 3.2, s, 8.8)
        if k < 4:
            arrow(ax, (x + 2.85, 3.47), (x + 3.38, 3.47))
    ax.plot([15.15, 15.15, 5.0, 5.0], [2.55, 1.75, 1.75, 2.2], color=INK2, lw=1.2)
    arrow(ax, (5.0, 2.1), (5.0, 2.6))
    label(ax, 10.1, 2.0, '94 times per epoch (one per batch)', 9, INK2)
    ax.plot([15.6, 15.6, 1.6, 1.6], [2.55, 0.9, 0.9, 2.2], color=NAVY, lw=1.4)
    arrow(ax, (1.6, 2.1), (1.6, 2.6), NAVY, 1.4)
    label(ax, 8.6, 1.17, 'after every epoch: evaluate, then shuffle again   –   6 epochs = 564 updates', 9.3, NAVY, bold=True)
    save(fig, 'ch4_loop')


def ch4_phase1():
    d = json.load(open(os.path.join(ROOT, 'outputs', 'baseline', 'seed_sensitivity.json'), encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6))
    for ax, k, t in [(axes[0], 'accuracy', 'class accuracy'), (axes[1], 'mean IoU', 'mean IoU')]:
        for r in d['runs']:
            s0 = r['torch_seed'] == 0
            ax.plot([e['epoch'] for e in r['epochs']], [e[k] for e in r['epochs']], color=BLUE if s0 else '#c3cbd3', lw=2.2 if s0 else 1, zorder=3 if s0 else 2, marker='o' if s0 else None, ms=4)
        ax.set_xlabel('epoch')
        ax.set_title(f'{t} on the test images')
    axes[0].text(3.0, 0.62, 'blue: seed 0, 0.652 → 1.000\ngrey: seeds 1–9', fontsize=9, color=INK2)
    axes[1].text(3.0, 0.60, 'blue: seed 0, 0.565 → 0.838\ngrey: seeds 1–9', fontsize=9, color=INK2)
    save(fig, 'ch4_phase1')


def ch4_iou():
    from shapes import iou
    fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.35))
    t = np.array([32, 32, 18, 18.0])
    for ax, (dx, dy, s) in zip(axes, [(7, 3, 18), (4.2, 2, 18), (1.9, 0.7, 18), (0.6, 0.4, 18.4)]):
        p = np.array([32 + dx, 32 + dy, s, s])
        v = float(iou(p / 64, t / 64))
        x0, x1 = max(t[0] - 9, p[0] - s / 2), min(t[0] + 9, p[0] + s / 2)
        y0, y1 = max(t[1] - 9, p[1] - s / 2), min(t[1] + 9, p[1] + s / 2)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='#cfe3fb', ec='none'))
        for b, c, ls in [(t, '#16a34a', (0, (4, 2))), (p, PRED, '-')]:
            ax.add_patch(Rectangle((b[0] - b[2] / 2, b[1] - b[3] / 2), b[2], b[3], fill=False, ec=c, lw=2, ls=ls))
        ax.set_xlim(19, 52)
        ax.set_ylim(51, 20)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        verdict = 'miss' if v < 0.5 else 'hit at 0.5 only' if v < 0.75 else 'passes 0.5 and 0.75'
        ax.set_title(f'IoU = {v:.2f}', fontsize=10.5, loc='center')
        ax.text(35.5, 48.3, f'shift ({dx:g}, {dy:g}) px\n{verdict}', ha='center', va='center', fontsize=8.8, color=INK2)
    save(fig, 'ch4_iou')


def ch4_distribution():
    from shapes import iou
    from shapevision import data, runs
    _, _, B = data.training_pool()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6))
    allv = {}
    for n, c, t in [('p2_baseline', GREY, 'baseline (5 seeds)'), ('p4_s50_long', BLUE, 'final model (3 seeds)')]:
        v = []
        for s in runs.finished_seeds(n):
            vi, _, bx = runs.load_predictions(n, 'dev', s)
            v.append(iou(bx, B[vi]))
        v = allv[n] = np.concatenate(v)
        axes[0].hist(v, bins=np.arange(0, 1.0001, 0.02), weights=np.full(len(v), 100 / len(v)), color=c, alpha=0.75, label=t)
        th = np.linspace(0.3, 1, 200)
        axes[1].plot(th, [100 * (v >= x).mean() for x in th], color=c, label=t)
    for ax in axes:
        for x in (0.5, 0.75):
            ax.axvline(x, color=INK2, lw=0.9, ls=(0, (5, 3)))
        ax.set_xlabel('IoU of one validation image' if ax is axes[0] else 'threshold')
    axes[0].set_xlim(0.2, 1)
    axes[0].set_ylabel('share of images (%)')
    axes[0].legend(loc='upper left', frameon=True, facecolor='white', edgecolor='white', framealpha=1)
    axes[0].set_title('Histogram')
    axes[1].set_ylabel('boxes with IoU ≥ threshold (%)')
    axes[1].set_title('The same data as a threshold curve')
    b = allv['p2_baseline']
    for x in (0.5, 0.75):
        y = 100 * (b >= x).mean()
        axes[1].plot(x, y, 'o', color=GREY, ms=5)
        axes[1].annotate(f'{y:.1f} %', (x, y), (-6, -13), textcoords='offset points', fontsize=8.5, color=INK2, ha='right')
    save(fig, 'ch4_distribution')


def ch4_baselines():
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    d = json.load(open(os.path.join(ROOT, 'outputs', 'baseline', 'seed_sensitivity.json'), encoding='utf-8'))
    r = runs_table()
    q = r[(r.experiment == 'p2_baseline') & r.run_type.isin(['development', 'full-data'])]
    rows = [('1  lecturer (unknown PC), test', [0.8305], ORANGE), ('2  reproduction, 1 seed, test', [0.8385], BLUE), ('3  ten seeds of baseline.py, test', [x['results']['mean IoU'] for x in d['runs']], BLUE),
            ('4  controlled, 5,000 images, validation', list(q[q.split == 'dev'].val_mean_IoU), GREY), ('5  controlled, 6,000 images, test', list(q[q.split == 'full'].test_mean_IoU), GREY)]
    for k, (t, v, c) in enumerate(rows):
        v = np.array(v, float)
        yy = len(rows) - 1 - k
        ax.scatter(v, np.full(len(v), yy), color=c, s=34, alpha=0.75, zorder=3, lw=0)
        if len(v) > 1:
            ax.errorbar(v.mean(), yy + 0.3, xerr=v.std(ddof=1), fmt='|', color=INK, ms=9, capsize=3, lw=1.2)
            ax.text(0.8625, yy, f'{v.mean():.4f} ± {v.std(ddof=1):.4f}', va='center', fontsize=9)
        else:
            ax.text(0.8625, yy, f'{v[0]:.4f}', va='center', fontsize=9)
    ax.set_yticks(range(len(rows)), [x[0] for x in rows][::-1])
    ax.set_xlim(0.775, 0.885)
    ax.set_xlabel('mean IoU (each dot is one training; the black bar shows mean ± SD)')
    ax.grid(axis='y', visible=False)
    save(fig, 'ch4_baselines')


def matrix(ax, c, title):
    p = c / c.sum(1, keepdims=True)
    ax.imshow(p, cmap=SEQ, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            col = SEQ(p[i, j])
            lum = 0.3 * col[0] + 0.59 * col[1] + 0.11 * col[2]
            ax.text(j, i, f'{c[i, j]:,}\n{100 * p[i, j]:.1f} %', ha='center', va='center', fontsize=8.6, color='white' if lum < 0.55 else INK)
    ax.set_xticks(range(3), NAMES, fontsize=8.5)
    ax.set_yticks(range(3), NAMES, fontsize=8.5, rotation=90, va='center')
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=9.5, loc='center')
    ax.set_xlabel('predicted')


def ch4_confusion():
    z = np.load(os.path.join(ROOT, 'outputs', 'final', 'test_predictions.npz'))            # saved predictions; nothing is evaluated again
    y = z['y']
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.75))
    for ax, (n, t) in zip(axes, [('p2_baseline', 'Baseline'), ('p3_d', 'Teacher D'), ('p4_s50_long', 'Final model'), ('p4_s25', 'Student 25k')]):
        c = np.zeros((3, 3), int)
        for s in range(3):
            np.add.at(c, (y, z[f'{n}|{s}|logits'].argmax(1)), 1)
        matrix(ax, c, f'{t}: {np.trace(c):,} of 3,000')
        print(n, c.tolist())
    axes[0].set_ylabel('true class')
    save(fig, 'ch4_confusion')


def ch4_nms():
    d = json.load(open(os.path.join(ROOT, 'outputs', 'model', 'model_inspection.json'), encoding='utf-8'))
    n = next(v for v in d.values() if isinstance(v, dict) and 'candidates_px' in v)
    cols = dict(zip('ABCDE', ['#4f9cf0', '#9ccbff', '#2ed3b0', ORANGE, '#ffd24d']))
    yy, xx = np.mgrid[0:64, 0:64]
    rng = np.random.default_rng(3)
    img = rng.normal(0.15, 0.08, (64, 64))
    img[(xx - 20) ** 2 + (yy - 20) ** 2 <= 49] += 0.6
    img[(abs(xx - 45) <= 9) & (abs(yy - 44) <= 9)] += 0.6
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.1))
    for ax, names, t in [(axes[0], 'ABCDE', 'Before: five candidate boxes'), (axes[1], ''.join(n['kept']), 'After NMS at IoU 0.5: ' + ', '.join(n['kept']))]:
        show(ax, np.clip(img, 0, 1.2), t)
        for c in names:
            p = n['candidates_px'][c]
            (cx, cy), s = p['centre'], p['size']
            ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fill=False, ec=cols[c], lw=1.9))
            dx, dy, ha = {'A': (-s / 2 - 0.8, -s / 2 + 3, 'right'), 'B': (s / 2 + 0.8, -s / 2 + 2.5, 'left'), 'C': (-s / 2 - 0.8, s / 2 + 0.5, 'right'), 'D': (-s / 2, -s / 2 - 1.2, 'left'), 'E': (s / 2 + 0.6, s / 2 + 2.5, 'right')}[c]
            ax.text(cx + dx, cy + dy, f"{c} {p['score']:.2f}", color=cols[c], fontsize=9, fontweight='bold', ha=ha)
    save(fig, 'ch4_nms', vector=False)
    print(json.dumps(n))


if __name__ == '__main__':
    todo = sys.argv[1:] or [k for k in list(globals()) if k.startswith('ch') and callable(globals()[k])]
    for name in todo:
        globals()[name]()
