"""Figures of chapters 8 to 10 (compression, distillation, quantisation).

    .venv/Scripts/python.exe Learning_Guide/source/figures_c.py [name ...]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from figures_a import number_grid
from figures_common import (AQUA, AXIS, BLUE, GREY, INK, INK2, NAVY, ORANGE, RED, ROOT, SEQ, VIOLET, YELLOW, Rectangle, arrow, attempts, box, canvas, curve, epochs, label, load, plt,
                            runs_table, save, scenes)

NAMES = ['circle', 'square', 'triangle']
STUDENTS = ['p4_s150', 'p4_s75', 'p4_s50', 'p4_d25', 'p4_s25', 'p4_n7', 'p4_sep']


def dev_runs(name):
    r = runs_table()
    return r[(r.experiment == name) & (r.run_type == 'development')]


# ------------------------------------------------------------------------------------------------ chapter 8
def ch8_archs():
    fig, ax = canvas(18.6, 8.5)

    def row(y, title, colour, stages, total):
        label(ax, 0.1, y + 2.75, title, 10.5, colour, ha='left', bold=True)
        x = 0.1
        for k, (w, h, t, p, fc, ec) in enumerate(stages):
            box(ax, x, y + (1.75 - h) / 2 + 0.35, w, h, t, fc, ec, 8.6)
            label(ax, x + w / 2, y - 0.05, p, 8.8, INK if p not in ('0', '–') else INK2, bold=p == '524,416' or p == '20,560')
            if k < len(stages) - 1:
                arrow(ax, (x + w + 0.03, y + 1.22), (x + w + 0.42, y + 1.22))
            x += w + 0.45
        label(ax, 0.1, y - 0.55, total, 9.3, colour, ha='left', bold=True)
    conv = ('#eaf1fb', BLUE)
    grey = ('#f2f4f6', GREY)
    row(5.5, 'Baseline', '#4b5563', [(1.75, 1.6, 'image\n1 × 64 × 64', '–', *grey), (2.05, 1.6, 'conv 16, ReLU\nmax-pool\n16 × 32 × 32', '160', *conv), (2.05, 1.6, 'conv 32, ReLU\nmax-pool\n32 × 16 × 16', '4,640', *conv),
                                     (2.05, 1.6, 'conv 64, ReLU\nmax-pool\n64 × 8 × 8', '18,496', *conv), (1.9, 1.6, 'flatten\n4,096', '0', *grey), (2.0, 1.6, 'dense\n128 units', '524,416', '#fbe3d6', ORANGE),
                                     (3.2, 1.6, 'class scores (3)\ncentre x, y\nsize w, h', '387 + 516', '#efebfa', VIOLET)], 'parameters:  160 + 4,640 + 18,496 + 524,416 + 387 + 516 = 548,615')
    row(1.2, 'Final model (p4_s50_long)', BLUE, [(1.75, 1.6, 'image\n1 × 64 × 64', '–', *grey), (2.05, 1.6, 'conv 16, ReLU\nmax-pool\n16 × 32 × 32', '160', *conv), (2.05, 1.6, 'conv 32, ReLU\nmax-pool\n32 × 16 × 16', '4,640', *conv),
                                                  (2.05, 1.6, 'conv 64, ReLU\nmax-pool\n64 × 8 × 8', '18,496', *conv), (1.9, 1.6, 'average pool\n2 × 2, flatten\n256', '0', *grey), (2.0, 1.6, 'dense\n80 units', '20,560', '#fbe3d6', ORANGE),
                                                  (3.2, 1.6, 'class scores (3)\nsize w, h', '243 + 162', '#efebfa', VIOLET)], 'parameters:  160 + 4,640 + 18,496 + 20,560 + 243 + 162 + 65 = 44,326')
    x0 = 0.1 + 1.75 + 0.45 + 2.5 * 2 + 1.35
    ax.plot([x0, x0], [1.2 + 1.98, 4.2], color='#b84d12', lw=1.3)
    arrow(ax, (x0, 4.2), (9.3, 4.2), '#b84d12', 1.3)
    box(ax, 9.3, 3.72, 6.5, 0.96, 'before this pooling (64 × 16 × 16):\n1 × 1 convolution and soft-argmax, 65 parameters', '#fdf1ea', ORANGE, 8.4)
    arrow(ax, (15.8, 4.2), (16.4, 4.2), '#b84d12', 1.3)
    label(ax, 17.4, 4.2, 'centre x, y', 9.5, '#b84d12', bold=True)
    save(fig, 'ch8_archs')


def ch8_shares():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.3))
    parts = ['convolutions', 'dense layer', 'heads']
    cols = [BLUE, ORANGE, VIOLET]
    par = np.array([[23296, 524416, 903], [23296, 20560, 470]])
    conv = 589824 + 4718592 * 2
    mac = np.array([[conv, 524288, 896], [conv, 20480, 80 * 5 + 64 * 256 + 512]])
    assert par[0].sum() == 548615 and par[1].sum() == 44326 and mac[0].sum() == 10552192 and mac[1].sum() == 10064784, mac.sum(1)
    for ax, v, t, unit in [(axes[0], par / 1e3, 'Parameters (thousands)', '{:.0f}k'), (axes[1], mac / 1e6, 'Multiply–accumulates (millions)', '{:.2f} M')]:
        for r, y in ((0, 1), (1, 0)):
            left = 0
            for k in range(3):
                ax.barh(y, v[r, k], left=left, color=cols[k], height=0.55, label=parts[k] if r == 0 else None)
                left += v[r, k]
            ax.text(left + v.max() * 0.02, y, unit.format(v[r].sum()), va='center', fontsize=10, fontweight='bold')
        ax.set_yticks([0, 1], ['final model', 'baseline'])
        ax.set_title(t, fontsize=10)
        ax.grid(axis='y', visible=False)
        ax.set_xlim(0, v.sum(1).max() * 1.22)
    axes[0].legend(loc='lower right', fontsize=8.8)
    save(fig, 'ch8_shares')


def ch8_pool():
    import torch
    m = load('p4_s50_long')
    X, y, B = scenes(12, 2026)
    h = torch.from_numpy(X[4:5])
    with torch.no_grad():
        for b in m.blocks:
            h = m.pool(b(h))
    f = h[0].numpy()
    c = int(np.argmax(f.reshape(64, -1).max(1)))
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.75))
    for ax, g, t in zip(axes, [8, 4, 2, 1], ['8 × 8: flatten (baseline, C, D)', '4 × 4 (150k, 75k)', '2 × 2 (final model)', '1 × 1: global (25k and smaller)']):
        a = f[c].reshape(g, 8 // g, g, 8 // g).mean((1, 3))
        ax.imshow(a, cmap=SEQ, vmin=0, vmax=f[c].max())
        for i in range(g):
            for j in range(g):
                ax.text(j, i, f'{a[i, j]:.1f}', ha='center', va='center', fontsize={8: 6.2, 4: 8.5, 2: 12, 1: 15}[g], color='white' if a[i, j] > 0.55 * f[c].max() else INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for k in range(1, g):
            ax.axhline(k - 0.5, color='white', lw=1)
            ax.axvline(k - 0.5, color='white', lw=1)
        ax.set_title(t, fontsize=9.2, loc='center', fontweight='normal')
        n = 64 * g * g
        ax.set_xlabel(f'64 channels: {n:,} inputs\n80 units need {n * 80 + 80:,}', fontsize=9)
    save(fig, 'ch8_pool', vector=False)


def ch8_ladder():
    a = attempts()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    items = [(n, GREY) for n in STUDENTS] + [('p4_s50_long', BLUE), ('p3_d', AQUA)]
    short = {'p4_s150': '155k', 'p4_s75': '73k', 'p4_s50': '44k', 'p4_d25': '26k deep', 'p4_s25': '26k', 'p4_n7': '7k', 'p4_sep': '6k sep.', 'p4_s50_long': 'final', 'p3_d': 'teacher'}
    for ax, col, t in [(axes[0], 'val_mean_IoU', 'Localisation: mean IoU'), (axes[1], 'val_class_accuracy', 'Classification: accuracy')]:
        for n, c in items:
            v = dev_runs(n)[col]
            p = a.loc[n].parameters
            ax.scatter(np.full(len(v), p), v, s=18, color=c, alpha=0.55, lw=0, zorder=3)
            ax.scatter(p, v.mean(), s=46, color=c, zorder=4, marker='D' if n in ('p4_s50_long', 'p3_d') else 'o')
            off = {'p4_s50_long': (0, 7), 'p3_d': (-2, 7), 'p4_d25': (-8, 3) if col == 'val_mean_IoU' else (8, 8), 'p4_s25': (-8, -5) if col == 'val_mean_IoU' else (8, -8), 'p4_n7': (8, -2), 'p4_sep': (8, -3), 'p4_s50': (0, -15)}.get(n, (0, -15))
            ax.annotate(short[n], (p, v.mean()), off, textcoords='offset points', ha='center' if off[0] in (0, -2) else 'left' if off[0] > 0 else 'right', fontsize=8.6, color={BLUE: BLUE, AQUA: '#007a63'}.get(c, INK2))
        ax.set_xscale('log')
        ax.set_xlabel('parameters (log scale)')
        ax.set_title(t, fontsize=10)
        ax.set_xlim(3.2e3, 1e6)
    axes[0].axhline(0.90, color=INK2, lw=0.9, ls=(0, (5, 3)))
    axes[0].text(3.4e3, 0.903, 'rule: at least 0.90', fontsize=8.4, color=INK2)
    axes[1].axhline(0.99, color=INK2, lw=0.9, ls=(0, (5, 3)))
    axes[1].axhline(1 / 3, color=RED, lw=0.9, ls=(0, (2, 2)))
    axes[1].text(1e6, 0.345, 'chance 0.333', fontsize=8.4, color=RED, ha='right')
    axes[1].set_ylim(0.3, 1.06)
    axes[0].set_ylim(0.81, 0.975)
    save(fig, 'ch8_ladder')


def ch8_plateau():
    e = epochs()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.5), sharey=True)
    for ax, n, t in zip(axes, ['p4_s50', 'p4_s25', 'p4_sep'], ['44k, 2 × 2 grid', '26k, 1 × 1 grid', '6k separable, 1 × 1 grid']):
        q = curve(e, n, 'train_cls')
        for s, c in zip(q.columns, [BLUE, ORANGE, AQUA]):
            ax.plot(q.index, q[s], color=c, label=f'seed {s}')
        ax.axhline(np.log(3), color=INK2, lw=0.9, ls=(0, (5, 3)))
        ax.set_title(t, fontsize=10)
        ax.set_xlabel('epoch')
    axes[0].text(30, 1.12, 'ln 3: guessing', fontsize=8.6, color=INK2, ha='right')
    axes[0].set_ylabel('training cross-entropy')
    axes[0].set_ylim(0, 1.22)
    axes[0].legend(fontsize=8.6, loc='center right')
    save(fig, 'ch8_plateau')


def ch8_confusion():
    from figures_a import matrix
    from shapevision import data, runs
    _, y, _ = data.training_pool()
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.75))
    for ax, (n, s, t) in zip(axes, [('p4_s25', 0, '26k, seed 0'), ('p4_s25', 1, '26k, seed 1'), ('p4_s25', 2, '26k, seed 2'), ('p4_s50', 0, '44k, seed 0')]):
        vi, lg, _ = runs.load_predictions(n, 'dev', s)
        c = np.zeros((3, 3), int)
        np.add.at(c, (y[vi], lg.argmax(1)), 1)
        matrix(ax, c, f'{t}: accuracy {np.trace(c) / c.sum():.3f}')
    axes[0].set_ylabel('true class')
    save(fig, 'ch8_confusion')


def ch8_speed():
    b = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')).set_index('config')
    a = attempts()
    names = ['p2_baseline', 'p3_d', 'p4_s150', 'p4_s50_long', 'p4_s25', 'p4_d25', 'p4_n7', 'p4_sep']
    short = {'p2_baseline': 'baseline', 'p3_d': 'teacher D', 'p4_s150': '155k', 'p4_s50_long': 'final', 'p4_s25': '26k', 'p4_d25': '26k deep', 'p4_n7': '7k', 'p4_sep': '6k separable'}
    col = {'p2_baseline': GREY, 'p3_d': AQUA, 'p4_s50_long': BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8), sharey=True)
    for ax, x, t in [(axes[0], a.parameters / 1e3, 'parameters (thousands)'), (axes[1], a.MACs / 1e6, 'multiply–accumulates (millions)')]:
        for n in names:
            ax.scatter(x[n], b.loc[n].onnx_fp32_median_ms, s=46, color=col.get(n, '#9aa3ad'), zorder=3)
        ax.set_xlabel(t)
        ax.set_ylim(0, 0.7)
    off = {'p2_baseline': (-6, 5, 'right'), 'p3_d': (-8, -3, 'right'), 'p4_s150': (7, 3, 'left'), 'p4_s50_long': (7, -11, 'left'), 'p4_d25': (8, 2, 'left'), 'p4_n7': (9, 2, 'left'), 'p4_sep': (9, -8, 'left')}
    for n, (dx, dy, ha) in off.items():
        axes[0].annotate(short[n], (a.parameters[n] / 1e3, b.loc[n].onnx_fp32_median_ms), (dx, dy), textcoords='offset points', ha=ha, fontsize=8.8, color={'p4_s50_long': BLUE, 'p3_d': '#007a63'}.get(n, INK2))
    axes[1].annotate('baseline', (10.55, 0.2016), (-7, 0), textcoords='offset points', fontsize=8.8, color=INK2, ha='right')
    axes[1].annotate('155k, final, 26k', (10.06, 0.148), (4, -13), textcoords='offset points', fontsize=8.8, color=BLUE)
    axes[1].annotate('teacher D', (38.9, 0.616), (-6, -14), textcoords='offset points', fontsize=8.8, color='#007a63', ha='right')
    axes[1].annotate('7k and 6k', (2.7, 0.0756), (6, -2), textcoords='offset points', fontsize=8.8, color=INK2)
    axes[1].annotate('26k deep', (11.37, 0.2377), (4, 6), textcoords='offset points', fontsize=8.8, color=INK2)
    axes[0].set_ylabel('median latency (ms)')
    axes[0].set_title('Parameters do not explain the time …', fontsize=10)
    axes[1].set_title('… arithmetic explains most of it', fontsize=10)
    save(fig, 'ch8_speed')


def ch8_separable():
    fig, ax = canvas(18.6, 4.7)
    label(ax, 0.1, 4.35, 'Standard 3 × 3 convolution, 32 → 64 channels', 10, NAVY, ha='left', bold=True)
    box(ax, 0.1, 2.75, 2.3, 1.2, '32 channels', '#eaf1fb', BLUE, 9)
    arrow(ax, (2.4, 3.35), (3.2, 3.35))
    box(ax, 3.2, 2.75, 6.4, 1.2, '64 filters, each 3 × 3 × 32\n3 · 3 · 32 · 64 + 64 = 18,496 parameters', '#fdf1ea', ORANGE, 9)
    arrow(ax, (9.6, 3.35), (10.4, 3.35))
    box(ax, 10.4, 2.75, 2.3, 1.2, '64 channels', '#eaf1fb', BLUE, 9)
    label(ax, 0.1, 1.95, 'Depthwise separable: first look at each channel alone, then mix the channels', 10, NAVY, ha='left', bold=True)
    box(ax, 0.1, 0.35, 2.3, 1.2, '32 channels', '#eaf1fb', BLUE, 9)
    arrow(ax, (2.4, 0.95), (3.2, 0.95))
    box(ax, 3.2, 0.35, 4.1, 1.2, '32 filters 3 × 3 × 1\n3 · 3 · 32 + 32 = 320', '#fdf1ea', ORANGE, 9)
    arrow(ax, (7.3, 0.95), (8.1, 0.95))
    box(ax, 8.1, 0.35, 4.3, 1.2, '64 filters 1 × 1 × 32\n32 · 64 + 64 = 2,112', '#fdf1ea', ORANGE, 9)
    arrow(ax, (12.4, 0.95), (13.2, 0.95))
    box(ax, 13.2, 0.35, 2.3, 1.2, '64 channels', '#eaf1fb', BLUE, 9)
    label(ax, 17.0, 0.95, '2,432\n(7.6 × fewer)', 9.5, '#1b7f4b', bold=True)
    save(fig, 'ch8_separable')


# ------------------------------------------------------------------------------------------------ chapter 9
def ch9_scheme():
    fig, ax = canvas(18, 6.6)
    box(ax, 0.1, 2.6, 2.5, 1.3, 'training image', '#f2f4f6', GREY, 9.5)
    box(ax, 3.3, 4.5, 4.2, 1.4, 'teacher D (frozen)\n596,918 parameters', '#e6f4f1', AQUA, 9.3)
    box(ax, 3.3, 0.8, 4.2, 1.4, 'student (learning)\n5,606 to 44,326 parameters', '#eaf1fb', BLUE, 9.3)
    box(ax, 8.5, 5.15, 3.3, 0.95, 'scores / T, softmax', '#e6f4f1', AQUA, 9)
    box(ax, 8.5, 3.95, 3.3, 0.95, 'box of the teacher', '#e6f4f1', AQUA, 9)
    box(ax, 8.5, 1.65, 3.3, 0.95, 'scores / T, softmax', '#eaf1fb', BLUE, 9)
    box(ax, 8.5, 0.45, 3.3, 0.95, 'scores and box', '#eaf1fb', BLUE, 9)
    box(ax, 13.4, 4.1, 4.4, 1.2, 'soft-label loss: KL · T²\nweight 1 (T = 4)', '#fdf1ea', ORANGE, 9.2)
    box(ax, 13.4, 2.55, 4.4, 1.2, 'box loss to the teacher\nsmooth-L1, weight 5', '#fdf1ea', ORANGE, 9.2)
    box(ax, 13.4, 0.45, 4.4, 1.6, 'loss to the true label\nCE + 5 smooth-L1 + 2 GIoU', '#fdf1ea', ORANGE, 9.2)
    for a, b in [((2.6, 3.5), (3.3, 5.0)), ((2.6, 3.0), (3.3, 1.7)), ((7.5, 5.4), (8.5, 5.6)), ((7.5, 4.9), (8.5, 4.45)), ((7.5, 1.8), (8.5, 2.1)), ((7.5, 1.2), (8.5, 0.95))]:
        arrow(ax, a, b)
    arrow(ax, (11.8, 5.6), (13.4, 4.95))
    arrow(ax, (11.8, 2.3), (13.4, 4.3))
    arrow(ax, (11.8, 4.3), (13.4, 3.4))
    arrow(ax, (11.8, 1.2), (13.4, 2.8))
    arrow(ax, (11.8, 0.9), (13.4, 1.15))
    save(fig, 'ch9_scheme')


def ch9_temperature():
    import torch
    from shapevision import data
    m = load('p3_d', 'dev', 0)
    d = data.load_split('dev')
    X, y, _ = d['train']
    with torch.no_grad():
        lg = np.concatenate([m(torch.tensor(X[i:i + 500]))[0].numpy() for i in range(0, 5000, 500)])
    order = np.argsort(lg.max(1) - np.sort(lg, 1)[:, 1])
    k = int(order[25])
    z = lg[k]
    fig, axes = plt.subplots(1, 5, figsize=(9.0, 2.15), gridspec_kw=dict(width_ratios=[0.95, 1, 1, 1, 1]))
    axes[0].imshow(X[k, 0], cmap='gray', vmin=0, vmax=1.2)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].grid(False)
    axes[0].set_title('training image', fontsize=9.5, fontweight='normal')
    axes[0].set_xlabel('scores ' + ', '.join(f'{v:.1f}' for v in z).replace('-', '−'), fontsize=9)
    vals = {}
    for ax, T in zip(axes[1:], [1, 2, 4, 8]):
        p = np.exp(z / T - (z / T).max())
        p /= p.sum()
        vals[T] = p.tolist()
        ax.bar(range(3), p, color=[BLUE, ORANGE, AQUA], width=0.65)
        for j, v in enumerate(p):
            ax.text(j, v + 0.03, f'{v:.3f}', ha='center', fontsize=8.8)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(range(3), NAMES, fontsize=8.6)
        ax.set_title(f'T = {T}', fontsize=10, color=NAVY if T == 4 else INK)
        ax.grid(axis='x', visible=False)
        if T > 1:
            ax.set_yticklabels([])
    save(fig, 'ch9_temperature', vector=False)
    one = [float(np.exp(v / 4).max() / np.exp(v / 4).sum()) for v in lg[:5000]]
    print('logits', z.tolist(), 'class', int(y[k]), vals, 'median teacher p(T=4)', float(np.median(one)), 'median p(T=1)', float(np.median([1 / (1 + np.exp(-(np.sort(v)[2] - np.sort(v)[1])) + np.exp(-(np.sort(v)[2] - np.sort(v)[0]))) for v in lg])))


def ch9_results():
    a = attempts()
    s = ['p4_s50', 'p4_s25', 'p4_d25', 'p4_n7', 'p4_sep']
    lab = ['44k (2 × 2 grid)', '26k', '26k deep', '7k', '6k separable']
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.7), sharey=True)
    for ax, col, t in [(axes[0], 'val_class_accuracy', 'Accuracy'), (axes[1], 'val_mean_IoU', 'Mean IoU')]:
        for k, n in enumerate(s):
            yy = len(s) - 1 - k
            v0, v1 = a.loc[n][col], a.loc[n + '_kd'][col]
            ax.annotate('', (v1, yy + 0.13), (v0, yy + 0.13), arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.5, shrinkA=3, shrinkB=3))
            ax.scatter(v1, yy + 0.13, color=ORANGE, s=34, zorder=3)
            if n + '_cls5' in a.index:
                v2 = a.loc[n + '_cls5'][col]
                ax.annotate('', (v2, yy - 0.17), (v0, yy - 0.17), arrowprops=dict(arrowstyle='-|>', color=VIOLET, lw=1.5, shrinkA=3, shrinkB=3))
                ax.scatter(v2, yy - 0.17, color=VIOLET, s=34, zorder=3, marker='s')
            ax.scatter(v0, yy, color=INK, s=44, zorder=4, marker='D')
        ax.set_title(t, fontsize=10)
        ax.grid(axis='y', visible=False)
        ax.set_yticks(range(5), lab[::-1])
        ax.set_ylim(-0.6, 4.6)
    h = [plt.Line2D([], [], marker='D', color=INK, ls='none', label='direct'), plt.Line2D([], [], marker='o', color=ORANGE, label='distilled'), plt.Line2D([], [], marker='s', color=VIOLET, label='class weight 5')]
    axes[0].legend(handles=h, loc='lower left', fontsize=8.6, bbox_to_anchor=(0.0, 0.62))
    axes[1].axvline(0.90, color=INK2, lw=0.8, ls=(0, (5, 3)))
    axes[0].axvline(0.99, color=INK2, lw=0.8, ls=(0, (5, 3)))
    save(fig, 'ch9_results')


def ch9_terms():
    e = epochs()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.7), sharey=True)
    terms = [('train_kd_cls', 1, 'soft labels: KL · T²', ORANGE, '-'), ('train_giou', 2, '2 · GIoU', BLUE, '-'), ('train_cls', 1, 'cross-entropy', AQUA, '-'), ('train_smooth_l1', 5, '5 · smooth-L1 (label)', VIOLET, '-'), ('train_kd_box', 5, '5 · smooth-L1 (teacher box)', '#b9a9f2', (0, (4, 2)))]
    for ax, n, t in [(axes[0], 'p4_s50_kd', 'Distilled 44k student'), (axes[1], 'p4_s50', 'Direct 44k student')]:
        for col, w, lab, c, ls in terms:
            q = curve(e, n, col)
            if len(q.columns):
                ax.plot(q.index, w * q.mean(axis=1), color=c, ls=ls, lw=1.8, label=lab)
        ax.set_yscale('log')
        ax.set_title(t, fontsize=10)
        ax.set_xlabel('epoch')
    axes[0].set_ylabel('contribution to the loss (log)')
    axes[0].legend(fontsize=8.2, loc='upper right', ncol=1)
    axes[0].set_ylim(1.5e-3, 60)
    save(fig, 'ch9_terms')


# ------------------------------------------------------------------------------------------------ chapter 10
def ch10_line():
    w = np.array([-0.42, -0.13, 0.05, 0.31])
    s = np.abs(w).max() / 127
    q = np.round(w / s).astype(int)
    back = q * s
    fig, ax = canvas(17.4, 4.6)
    x0, x1 = 1.0, 16.4
    fx = lambda v: x0 + (v + 0.45) / 0.9 * (x1 - x0)
    for y in (3.1, 1.2):
        ax.plot([x0, x1], [y, y], color=AXIS, lw=1.6)
    for k in range(-127, 128, 8):
        ax.plot([fx(k * s)] * 2, [1.1, 1.3], color=AXIS, lw=0.8)
    label(ax, 0.1, 4.25, 'real numbers (FP32)', 9.5, NAVY, ha='left', bold=True)
    label(ax, 0.1, 0.35, 'integers −127 … 127 (INT8); every eighth step is drawn', 9.5, NAVY, ha='left', bold=True)
    for v, k, b in zip(w, q, back):
        ax.plot(fx(v), 3.1, 'o', color=BLUE, ms=8)
        label(ax, fx(v), 3.55, f'{v:+.2f}'.replace('-', '−'), 10, BLUE, bold=True)
        arrow(ax, (fx(v), 2.95), (fx(b), 1.38), INK2, 1)
        ax.plot(fx(b), 1.2, 's', color=ORANGE, ms=7)
        label(ax, fx(b), 0.82, f'{k}'.replace('-', '−'), 10, '#b84d12', bold=True)
    label(ax, 16.4, 0.35, f'scale s = 0.42 / 127 = {s:.6f}', 9.3, INK2, ha='right')
    save(fig, 'ch10_line')
    print('scale', s, 'q', q.tolist(), 'back', back.round(6).tolist(), 'err', (back - w).round(6).tolist())


def ch10_weights():
    import onnx
    from onnx import numpy_helper
    f = {t.name: numpy_helper.to_array(t) for t in onnx.load(os.path.join(ROOT, 'models', 'recommended.onnx')).graph.initializer}
    i = {t.name: numpy_helper.to_array(t) for t in onnx.load(os.path.join(ROOT, 'models', 'recommended_int8.onnx')).graph.initializer}
    w = f['blocks.2.0.weight']
    s = i['blocks.2.0.weight_scale'].reshape(-1, 1, 1, 1)
    q = i['blocks.2.0.weight_quantized']
    back = q.astype(np.float32) * s
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.5))
    axes[0].hist(w.ravel(), bins=80, color=BLUE)
    axes[0].set_title('conv 3: 18,432 FP32 weights', fontsize=9.5)
    axes[0].set_xlabel('weight')
    axes[1].hist(q.ravel(), bins=np.arange(-128, 129, 4), color=ORANGE)
    axes[1].set_title('the same as INT8 codes', fontsize=9.5)
    axes[1].set_xlabel('integer')
    r = (back - w) / s
    axes[2].hist(r.ravel(), bins=40, color=GREY)
    axes[2].set_title('rounding error in steps of s', fontsize=9.5)
    axes[2].set_xlabel('(restored − original) / s')
    for ax in axes:
        ax.set_yticks([])
        ax.grid(axis='y', visible=False)
    save(fig, 'ch10_weights')
    k = 0
    info = {'channel0_scale': float(s[k, 0, 0, 0]), 'first': [(float(a), int(b), float(c)) for a, b, c in zip(w[k, 0].ravel()[:4], q[k, 0].ravel()[:4], back[k, 0].ravel()[:4])], 'scale_min': float(s.min()), 'scale_max': float(s.max()),
            'max_err_steps': float(np.abs(r).max()), 'image_scale': float(i['image_scale']), 'image_zero': int(i['image_zero_point']), 'logits_scale': float(i['logits_scale']), 'logits_zero': int(i['logits_zero_point']),
            'linear_2_scale': float(i['linear_2_scale']), 'linear_2_zero': int(i['linear_2_zero_point']), 'conv2d_3_scale': float(i['conv2d_3_scale']), 'conv2d_3_zero': int(i['conv2d_3_zero_point'])}
    ops = [n.op_type for n in onnx.load(os.path.join(ROOT, 'models', 'recommended_int8.onnx')).graph.node]
    print(json.dumps(info), 'Q', ops.count('QuantizeLinear'), 'DQ', ops.count('DequantizeLinear'), 'all', len(ops))


def ch10_result():
    v = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_int8_validation.csv'))
    b = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')).set_index('config')
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ax = axes[0]
    names = [('p4_s50_long', 'final model', BLUE), ('p4_s50', '44k, short', '#7db4f0'), ('p4_s150', '155k', GREY), ('p3_d', 'teacher D', AQUA), ('p4_d25', '26k deep', ORANGE)]
    for k, (n, t, c) in enumerate(names):
        q = v[v.config == n]
        d = q.onnx_fp32_mean_IoU - q.onnx_int8_mean_IoU
        yy = len(names) - 1 - k
        ax.scatter(d, np.full(len(d), yy), color=c, s=22, alpha=0.55, lw=0)
        ax.scatter(d.mean(), yy, color=c, s=52, zorder=3)
        ax.text(0.19, yy, f'{d.mean():.4f}', va='center', ha='right', fontsize=9.2)
    ax.axvline(0.005, color=RED, lw=1.2, ls=(0, (4, 2)))
    ax.text(0.0056, 4.48, 'limit 0.005', color=RED, fontsize=8.6, va='bottom')
    ax.set_xscale('symlog', linthresh=0.01)
    ax.set_xlim(-0.0005, 0.2)
    ax.set_xticks([0, 0.005, 0.01, 0.05], ['0', '0.005', '0.01', '0.05'])
    ax.minorticks_off()
    ax.set_ylim(-0.6, 5.1)
    ax.set_yticks(range(5), [n[1] for n in names][::-1])
    ax.grid(axis='y', visible=False)
    ax.set_title('Loss of validation IoU', fontsize=9.8)
    for ax, cols, t, f in [(axes[1], ('onnx_fp32_bytes', 'onnx_int8_bytes'), 'File size (KiB)', 1 / 1024), (axes[2], ('onnx_fp32_median_ms', 'onnx_int8_median_ms'), 'Median latency (ms)', 1)]:
        for k, (n, lab) in enumerate([('p2_baseline', 'baseline'), ('p3_d', 'teacher'), ('p4_s50_long', 'final')]):
            for j, (c, h) in enumerate(zip(cols, (BLUE, ORANGE))):
                val = b.loc[n][c] * f
                ax.bar(k + (j - 0.5) * 0.38, val, 0.35, color=h, label=('FP32', 'INT8')[j] if k == 0 else None)
                ax.text(k + (j - 0.5) * 0.38, val, f'{val:,.0f}' if f < 1 else f'{val:.3f}', ha='center', va='bottom', fontsize=8.4)
        ax.set_xticks(range(3), ['baseline', 'teacher', 'final'])
        ax.set_title(t, fontsize=9.8)
        ax.grid(axis='x', visible=False)
    axes[1].legend(fontsize=8.8, loc='upper right')
    axes[1].set_ylim(0, 2900)
    save(fig, 'ch10_result')


if __name__ == '__main__':
    todo = sys.argv[1:] or [k for k in list(globals()) if (k.startswith('ch8') or k.startswith('ch9') or k.startswith('ch10')) and callable(globals()[k])]
    for name in todo:
        globals()[name]()
    del Rectangle, YELLOW, number_grid
