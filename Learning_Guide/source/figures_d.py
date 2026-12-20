"""Figures of chapters 11 to 14 and the cover (data history, cloud, results, dashboard).

    .venv/Scripts/python.exe Learning_Guide/source/figures_d.py [name ...]
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

from figures_common import (AQUA, AXIS, BLUE, GREEN, GREY, HEAT, INK, INK2, NAVY, ORANGE, PRED, RED, ROOT, VIOLET, Rectangle, arrow, attempts, box, canvas, draw, label, load, plt,
                            runs_table, save, scenes, show)

NAMES = ['circle', 'square', 'triangle']


def cover():
    import torch
    from figures_b import heat_of
    from shapes import iou
    m = load('p4_s50_long')
    X, y, B = scenes(40, 2026)
    i = 4
    z, p, lg, bx = heat_of(m, torch.from_numpy(X[i:i + 1]))
    prob = np.exp(lg[0] - lg[0].max())
    prob /= prob.sum()
    fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.75))
    show(ax[0], X[i], 'one image, 64 × 64 pixels')
    v = np.clip(z[0], -12, None)
    ax[1].imshow(v, cmap='magma', interpolation='nearest')
    ax[1].set_title('learned score map, 16 × 16', fontsize=9.5, fontweight='normal')
    ax[1].set_xticks([])
    ax[1].set_yticks([])
    ax[1].grid(False)
    show(ax[2], p[0], 'weights: where is it?', vmax=p[0].max(), cmap=HEAT)
    ax[2].plot((bx[0, 0] * 64 - 1.5) / 4, (bx[0, 1] * 64 - 1.5) / 4, 'x', color=BLUE, ms=9, mew=2.4)
    show(ax[3], X[i], f'“{NAMES[lg[0].argmax()]}”, IoU {float(iou(bx[0], B[i])):.2f}')
    draw(ax[3], B[i])
    draw(ax[3], bx[0], PRED, '-')
    save(fig, 'cover', vector=False)
    print('probabilities', prob.round(5).tolist())


# ------------------------------------------------------------------------------------------------ chapter 11
def ch11_flow():
    fig, ax = canvas(18.4, 11.4)
    box(ax, 0.2, 9.7, 4.6, 1.4, 'make_shapes(6000, seed=0)\ntraining pool: 6,000 images', '#eaf1fb', BLUE, 9.3, bold=False)
    box(ax, 13.4, 9.7, 4.8, 1.4, 'make_shapes(1000, seed=1)\ntest set: 1,000 images', '#fbe9e7', RED, 9.3)
    box(ax, 6.2, 9.7, 4.6, 1.4, 'stratified split\nseed 4216, made once', '#f2f4f6', GREY, 9.3)
    arrow(ax, (4.8, 10.4), (6.2, 10.4))
    box(ax, 3.2, 7.2, 4.3, 1.4, 'dev-train\n5,000 images', '#eaf1fb', BLUE, 9.5)
    box(ax, 8.4, 7.2, 3.7, 1.4, 'validation\n1,000 images', '#fdf1ea', ORANGE, 9.5)
    arrow(ax, (7.6, 9.7), (5.4, 8.6))
    arrow(ax, (9.4, 9.7), (10.2, 8.6))
    box(ax, 3.2, 4.9, 4.3, 1.4, '193 development runs\n58 configurations, 2–5 seeds', '#eaf1fb', BLUE, 9.2)
    arrow(ax, (5.35, 7.2), (5.35, 6.3))
    box(ax, 8.4, 4.9, 3.7, 1.4, 'every decision\nkeep / reject / select', '#fdf1ea', ORANGE, 9.2)
    arrow(ax, (7.5, 5.6), (8.4, 5.6))
    arrow(ax, (10.25, 7.2), (10.25, 6.3))
    box(ax, 8.1, 2.7, 4.3, 1.4, 'freeze: SHA-256 of 132 models\nand 7 deployed files', '#f3f0fa', VIOLET, 9.2)
    arrow(ax, (10.25, 4.9), (10.25, 4.1))
    box(ax, 0.2, 2.7, 5.0, 1.4, '129 full-data runs\n43 recipes × 3 seeds, from scratch', '#eaf1fb', BLUE, 9.2)
    ax.plot([1.4, 1.4], [9.7, 4.1], color=BLUE, lw=1.4)
    arrow(ax, (1.4, 4.5), (1.4, 4.1), BLUE, 1.4)
    label(ax, 1.65, 6.6, 'all 6,000 images', 8.8, BLUE, ha='left', rot=90)
    arrow(ax, (8.4, 5.1), (5.2, 3.7), ORANGE, 1.2, ls=(0, (4, 2)))
    label(ax, 5.7, 4.5, 'only the recipe', 8.8, '#b84d12', ha='right')
    arrow(ax, (5.2, 3.3), (8.1, 3.3))
    box(ax, 13.4, 2.7, 4.8, 1.4, 'one logged test evaluation\n15 Dec 2026, 20:48:18', '#fbe9e7', RED, 9.2)
    arrow(ax, (12.4, 3.4), (13.4, 3.4))
    ax.plot([15.8, 15.8], [9.7, 7.4], color=RED, lw=1.4)
    arrow(ax, (15.8, 6.1), (15.8, 4.1), RED, 1.4)
    box(ax, 14.0, 6.1, 3.6, 1.3, 'locked until the\nfreeze file exists', '#ffffff', RED, 9, ls='--')
    box(ax, 13.4, 0.4, 4.8, 1.4, 'saved predictions: all tables,\nconfusion matrices, this guide', '#f2f4f6', GREY, 9.2)
    arrow(ax, (15.8, 2.7), (15.8, 1.8))
    label(ax, 0.2, 1.1, 'No arrow leads from the test set back to a decision. That is what “no leakage” means.', 9.6, NAVY, ha='left', bold=True)
    save(fig, 'ch11_flow')


def ch11_timeline():
    h = lambda s: int(s[:2]) + int(s[3:5]) / 60 + (int(s[6:8]) / 3600 if len(s) > 5 else 0)
    lanes = ['analysis, code, tables', 'Modal CPU containers', 'local PC', 'Modal T4 GPUs']
    items = [(0, '14:49', '15:24', 'Phase 1: data analysis, model\ninspection, 13 baseline runs', GREY, 'right'), (0, '16:54', '16:59', '', GREY, 'right'), (1, '17:00:30', '17:14:24', 'Phase 2', VIOLET, 'left'), (1, '17:14:37', '17:24:39', '', ORANGE, 'right'),
             (2, '18:26', '19:54', 'rest of stage B, stage C,\npart of the full-data runs', ORANGE, 'in'), (3, '20:18', '20:41:30', 'stage D, Phase 4,\nremaining full-data runs', BLUE, 'left'), (0, '20:39', '20:48', 'INT8, benchmark,\nselection', GREY, 'left')]
    fig, ax = plt.subplots(figsize=(8.8, 2.9))
    for lane, a, b, t, c, side in items:
        y = 3 - lane
        ax.barh(y, h(b) - h(a), left=h(a), height=0.55, color=c, alpha=0.85, lw=0)
        x, ha, col = {'right': (h(b) + 0.06, 'left', INK), 'left': (h(a) - 0.06, 'right', INK), 'in': ((h(a) + h(b)) / 2, 'center', 'white')}[side]
        ax.text(x, y, t, ha=ha, va='center', fontsize=8.5, color=col)
    ax.text(h('17:27:30'), 1.62, 'Phase 3, stages A and B (orange)', fontsize=8.5, color=INK, va='center')
    for x, t, y, c in [(h('17:24:39'), 'first workspace disabled\n(free credit used up)', 2.25, RED), (h('20:48:18'), 'freeze and the single\ntest evaluation 20:48', 2.3, RED)]:
        ax.axvline(x, color=c, lw=1.2, ls=(0, (3, 2)))
        ax.text(x + 0.05, y, t, fontsize=8.5, color=c, va='center')
    ax.axvline(h('22:21'), color=INK2, lw=1, ls=(0, (3, 2)))
    ax.text(h('22:21') - 0.05, 0.4, 'robustness\ncheck 22:21', fontsize=8.5, color=INK2, ha='right')
    ax.set_yticks(range(4), lanes[::-1])
    ax.set_xlim(14.6, 22.6)
    ax.set_ylim(-0.5, 3.55)
    ax.set_xticks(range(15, 23), [f'{k}:00' for k in range(15, 23)])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('15 December 2026, local time (UTC + 4)')
    save(fig, 'ch11_timeline')


def ch11_exposure():
    fig, ax = plt.subplots(figsize=(7.6, 2.3))
    rows = [('baseline, 6 epochs', 6000, 6), ('R and C, 30 epochs', 6000, 30), ('D and final model, 60 epochs', 6000, 60)]
    for k, (t, n, e) in enumerate(rows):
        y = 2 - k
        for j in range(e):
            ax.barh(y, n, left=j * n, height=0.55, color=BLUE if j == 0 else '#cfe0f5', edgecolor='white', lw=0.5)
        ax.text(n * e + 4000, y, f'{n * e:,} presentations of the same 6,000 images', va='center', fontsize=9)
    ax.set_yticks(range(3), [r[0] for r in rows][::-1])
    ax.set_xlim(0, 620000)
    ax.set_xticks([0, 100000, 200000, 300000], ['0', '100,000', '200,000', '300,000'])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('images shown to the model during training (dark: the first time)')
    save(fig, 'ch11_exposure')


# ------------------------------------------------------------------------------------------------ chapter 12
def ch12_modal():
    fig, ax = canvas(20.2, 8.0)
    ax.add_patch(Rectangle((0.1, 0.3), 7.4, 7.3, fc='#f8fafc', ec='#c8d2dc', lw=1))
    ax.add_patch(Rectangle((9.3, 0.3), 10.8, 7.3, fc='#f8fbf9', ec='#bfd8cc', lw=1))
    label(ax, 0.35, 7.2, 'Local PC: modal run modal_train.py', 10, NAVY, ha='left', bold=True)
    label(ax, 9.55, 7.2, 'Modal cloud', 10, GREEN, ha='left', bold=True)
    box(ax, 0.4, 5.5, 6.8, 1.2, 'main(): list of jobs = configuration × seed\nskip what is already finished', '#eaf1fb', BLUE, 9)
    box(ax, 0.4, 3.85, 6.8, 1.2, 'budget guard: spent + worst case ≤ 5 USD?\nif not: REFUSED', '#fdf1ea', ORANGE, 9)
    box(ax, 0.4, 2.2, 6.8, 1.2, 'save metrics, weights and predictions to\noutputs/experiments/', '#eaf1fb', BLUE, 9)
    box(ax, 0.4, 0.6, 6.8, 1.15, 'ledger: container seconds, estimated cost', '#f2f4f6', GREY, 9)
    for a, b in ((5.5, 5.05), (2.2, 1.75)):
        arrow(ax, (3.8, a), (3.8, b))
    for k in range(3):
        box(ax, 10.0 + 0.22 * k, 3.7 - 0.22 * k, 5.5, 2.75, '', '#ffffff', GREEN, 9, z=2 + 0.1 * k)
    label(ax, 13.2, 5.55, 'container (CPU, or T4 GPU)', 9.3, GREEN, bold=True)
    label(ax, 13.2, 4.4, 'run_job: regenerate the images,\ncheck their SHA-256, train_run(),\nreturn the result files', 9, INK)
    label(ax, 13.0, 2.7, 'one job per container, up to 16 in parallel', 8.8, INK2)
    box(ax, 16.9, 3.9, 2.9, 2.1, 'volume\ncheckpoint after\nevery epoch', '#f3f0fa', VIOLET, 9)
    arrow(ax, (15.95, 5.2), (16.9, 5.2))
    arrow(ax, (16.9, 4.6), (15.95, 4.6))
    box(ax, 9.8, 0.7, 4.6, 1.3, 'image: Python 3.13,\ntorch 2.15.0, numpy 2.5.5', '#f2f4f6', GREY, 9)
    box(ax, 14.9, 0.7, 4.9, 1.3, 'the project code is added:\nshapevision/ and shapes.py', '#f2f4f6', GREY, 9)
    arrow(ax, (7.2, 4.6), (10.0, 5.1), BLUE, 1.6)
    label(ax, 8.4, 5.25, 'fn.map(jobs)', 9, BLUE)
    arrow(ax, (10.0, 4.0), (7.2, 2.9), BLUE, 1.6)
    label(ax, 8.75, 3.1, 'files', 9, BLUE)
    save(fig, 'ch12_modal')


def ch12_cost():
    led = pd.read_csv(os.path.join(ROOT, 'Learning_Guide', 'source', 'data', 'ledger.csv'))
    e = led.groupby('workspace').estimated_cost_usd.sum()
    fig, ax = plt.subplots(figsize=(7.6, 1.9))
    vals = [('billed', 1.2148, 1.0127), ('own estimate', e['first'], e['second'])]
    for k, (t, a, b) in enumerate(vals):
        y = 1 - k
        ax.barh(y, a, color=GREY, height=0.5)
        ax.barh(y, b, left=a, color=BLUE, height=0.5)
        ax.text(a / 2, y, f'{a:.2f}', ha='center', va='center', color='white', fontsize=9.5)
        ax.text(a + b / 2, y, f'{b:.2f}', ha='center', va='center', color='white', fontsize=9.5)
        ax.text(a + b + 0.05, y, f'{a + b:.2f} USD', va='center', fontsize=10, fontweight='bold')
    ax.axvline(5, color=RED, lw=1.3, ls=(0, (4, 2)))
    ax.text(4.95, 0.5, 'budget 5 USD', color=RED, fontsize=9, ha='right', va='center')
    ax.set_yticks([0, 1], ['own estimate', 'billed'])
    ax.set_xlim(0, 5.2)
    ax.set_xlabel('USD      grey: first workspace      blue: second workspace')
    ax.grid(axis='y', visible=False)
    save(fig, 'ch12_cost')
    print(e.to_dict(), 'sum', e.sum())


# ------------------------------------------------------------------------------------------------ chapter 13
def ch13_final():
    a, r = attempts(), runs_table()
    r = r[r.run_type == 'full-data']
    z = np.load(os.path.join(ROOT, 'outputs', 'final', 'test_predictions.npz'))             # saved predictions of the single evaluation
    from shapes import iou
    names = [('p2_baseline', 'baseline', GREY), ('p2_epochs30', 'R', VIOLET), ('p3_comb', 'C', ORANGE), ('p4_s50', '44k, short', '#7db4f0'), ('p4_s50_long', 'final model', BLUE), ('p3_d', 'teacher D', AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
    ax = axes[0]
    for k, (n, t, c) in enumerate(names):
        v = r[r.experiment == n].test_mean_IoU
        ax.bar(k, v.mean(), color=c, width=0.65)
        ax.errorbar(k, v.mean(), yerr=v.std(ddof=1), fmt='none', ecolor=INK, lw=1, capsize=3)
        ax.text(k, 0.805, f'{v.mean():.3f}', ha='center', color='white', fontsize=9.2, fontweight='bold')
        assert abs(v.mean() - a.loc[n].test_mean_IoU) < 1e-5
    ax.set_ylim(0.8, 0.97)
    ax.set_xticks(range(len(names)), [n[1].replace(' ', '\n', 1) for n in names], fontsize=8.8)
    ax.set_title('Test mean IoU (three trainings, ± SD)', fontsize=10)
    ax.grid(axis='x', visible=False)
    ax = axes[1]
    th = np.linspace(0.5, 1, 251)
    for n, t, c in names:
        if n == 'p4_s50':
            continue
        v = np.concatenate([iou(z[f'{n}|{s}|boxes'], z['B']) for s in range(3)])
        ax.plot(th, [100 * (v >= x).mean() for x in th], color=c, label=t)
    ax.axvline(0.75, color=INK2, lw=0.9, ls=(0, (5, 3)))
    ax.set_xlabel('IoU threshold')
    ax.set_ylabel('test boxes at or above it (%)')
    ax.legend(loc='lower left', fontsize=8.8)
    ax.set_title('How strict can the test be?', fontsize=10)
    save(fig, 'ch13_final')


def ch13_robust():
    d = pd.read_csv(os.path.join(ROOT, 'outputs', 'robustness', 'robustness_summary.csv'))
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.6), sharey=True)
    tr = {'noise': (0.08, 0.08), 'contrast': (0.5, 0.8), 'size': (10, 26), 'clutter': (1, 1)}
    fac = list(dict.fromkeys(d.factor))
    names = [('p2_baseline', 'baseline', GREY), ('p3_comb', 'C', ORANGE), ('p4_s50_long', 'final model', BLUE), ('p3_d', 'teacher D', AQUA)]
    lab = {'noise': 'noise SD', 'contrast': 'object contrast', 'size': 'object size (px)', 'clutter': 'clutter brightness (×)'}
    for ax, f in zip(axes, fac):
        q = d[d.factor == f]
        noise = f.startswith('noise')
        col = 'accuracy_mean' if noise else 'mean_IoU_mean'
        for n, t, c in names:
            s = q[q.config == n].sort_values('level')
            ax.plot(s.level, s[col], 'o-', ms=3.5, lw=1.6, color=c, label=t)
        key = next(k for k in tr if f.startswith(k) or k in f)
        lo, hi = tr[key]
        ax.axvspan(lo - (0.003 if noise else 0.06 if lo == hi else 0), hi + (0.003 if noise else 0.06 if lo == hi else 0), color=GREEN, alpha=0.14, lw=0)
        ax.set_xlabel(lab.get(key, f))
        ax.set_title('class accuracy' if noise else 'mean IoU', fontsize=9.8)
        ax.set_ylim(0.2, 1.03)
    axes[0].legend(fontsize=8.4, loc='lower left')
    save(fig, 'ch13_robust')
    print(fac)


# ------------------------------------------------------------------------------------------------ chapter 14
def ch14_path():
    fig, ax = canvas(18.4, 3.4, ylim=(0.3, 3.7))
    st = [('browser', 'file_uploader\nreturns the bytes', GREY, '#f2f4f6'), ('load_upload', 'checks type, size,\nreads the picture', ORANGE, '#fdf1ea'), ('prepare_photo', 'square, 64 × 64,\npolarity, scale', ORANGE, '#fdf1ea'), ('Engine.predict', 'ONNX Runtime:\nscores and box', BLUE, '#eaf1fb'), ('Prediction', 'softmax, corners,\nIoU if truth known', VIOLET, '#f3f0fa'),
          ('page', 'figure, table,\nwarnings', GREEN, '#e6f4ec')]
    for k, (t, s, c, f) in enumerate(st):
        x = 0.1 + 3.08 * k
        box(ax, x, 1.5, 2.6, 1.9, '', f, c)
        label(ax, x + 1.3, 2.95, t, 9.3, INK, bold=True)
        label(ax, x + 1.3, 2.15, s, 8.6, INK2)
        if k < 5:
            arrow(ax, (x + 2.6, 2.45), (x + 3.08, 2.45))
    for k, t in enumerate(['dashboard/views/\ninference_lab.py', 'shapevision_ai/\npreprocess.py', 'shapevision_ai/\npreprocess.py', 'shapevision_ai/\nengine.py', 'shapevision_ai/\nengine.py', 'dashboard/common.py,\ninference_lab.py']):
        label(ax, 1.4 + 3.08 * k, 0.85, t, 8.2, INK2)
    save(fig, 'ch14_path')


def ch14_preprocess():
    """The real preprocessing code on a drawn example picture (dark square on bright paper, uneven light)."""
    from PIL import Image
    from shapevision_ai.engine import CLASSES, Registry
    from shapevision_ai.preprocess import _resize, load_upload, read_image_file
    h, w = 300, 420
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(11)
    base = 0.86 - 0.10 * xx / w + 0.04 * np.sin(yy / 40) + rng.normal(0, 0.012, (h, w))
    ang = np.deg2rad(0)
    u, v = (xx - 250) * np.cos(ang) + (yy - 160) * np.sin(ang), -(xx - 250) * np.sin(ang) + (yy - 160) * np.cos(ang)
    m = (np.abs(u) < 62) & (np.abs(v) < 62)
    base[m] = 0.22 + rng.normal(0, 0.015, m.sum())
    rgb = np.stack([base, base * 0.985, base * 0.95], -1)
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(buf, 'PNG')
    data = buf.getvalue()
    grey, _ = read_image_file(data, 'example.png')
    up = load_upload(data, 'example.png')
    k = max(grey.shape)
    edge = float(np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])))
    sq = np.full((k, k), edge)
    t = (k - grey.shape[0]) // 2
    sq[t:t + grey.shape[0]] = grey
    small = _resize(sq)
    pr = Registry().engine('recommended').predict(up['X'])
    row = pr.row(0)
    fig, ax = plt.subplots(1, 5, figsize=(9.6, 2.35))
    ax[0].imshow(np.clip(rgb, 0, 1))
    ax[0].set_title('1  uploaded: 420 × 300', fontsize=9.2, fontweight='normal')
    ax[1].imshow(sq, cmap='gray', vmin=0, vmax=1)
    ax[1].set_title('2  grey, padded square', fontsize=9.2, fontweight='normal')
    ax[2].imshow(small, cmap='gray', vmin=0, vmax=1)
    ax[2].set_title('3  resized to 64 × 64', fontsize=9.2, fontweight='normal')
    show(ax[3], up['X'][0, 0])
    ax[3].set_title('4  inverted, rescaled', fontsize=9.2, fontweight='normal')
    show(ax[4], up['X'][0, 0])
    draw(ax[4], pr.boxes[0], PRED, '-')
    ax[4].set_title(f"5  “{row['class']}”, {100 * row['confidence']:.1f} %", fontsize=9.2, fontweight='normal')
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    save(fig, 'ch14_preprocess', vector=False)
    print(json.dumps({'steps': up['steps'], 'info': up['info'], 'class': row['class'], 'conf': row['confidence'], 'box': row['box_px'], 'true_centre_px': [(250) * 64 / 420 - 0.5, (160 + 60) * 64 / 420 - 0.5], 'true_size': 124 * 64 / 420, 'classes': CLASSES}))


if __name__ == '__main__':
    todo = sys.argv[1:] or [k for k in list(globals()) if (k == 'cover' or k[:4] in ('ch11', 'ch12', 'ch13', 'ch14')) and callable(globals()[k])]
    for name in todo:
        globals()[name]()
    del AXIS
