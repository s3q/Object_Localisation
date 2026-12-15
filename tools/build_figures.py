"""Phase 8: high-resolution figures for the report and the slides, drawn from the recorded results. No training, no test access.

    python tools/build_figures.py            # writes submission/figures/ (300 dpi; the diagrams need playwright and Edge)

Every number is read from a saved file (outputs/, models/model_config.json, dashboard/data/). The soft-argmax example runs
the packaged explain model on a generated scene.
"""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'dashboard')]
import diagram                                                          # noqa: E402
import plot_style                                                       # noqa: E402
from shapes import CLASSES                                              # noqa: E402
from shapevision_ai import Registry, synthetic                          # noqa: E402

OUT = os.path.join(ROOT, 'submission', 'figures')
CM = 1 / 2.54
BLUE, ORANGE, AQUA, GREY, VIOLET, GREEN, RED = '#257de0', '#f47230', '#00b894', '#666666', '#6a4ce2', '#008a17', '#d63a3b'
KEY = {'p2_baseline': ('Baseline', GREY, 's'), 'p3_comb': ('C', ORANGE, '^'), 'p3_d': ('Teacher D', AQUA, 'D'),
       'p4_s50_long': ('Final model', BLUE, '*')}
TRUE, PRED = '#22c55e', '#3b82f6'
HEAT = LinearSegmentedColormap.from_list('heat', [(0, (0.957, 0.447, 0.188, 0.0)), (0.04, (0.957, 0.447, 0.188, 0.30)),
                                                  (0.5, (0.965, 0.549, 0.196, 0.78)), (1, (1.0, 0.878, 0.361, 0.95))])


def read(*p):
    return pd.read_csv(os.path.join(ROOT, *p))


def save(fig, name, vector=False):
    """300-dpi PNG; vector=True also writes an SVG (Word limits bitmaps to 200 dpi in a PDF, drawings stay sharp)."""
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=300, facecolor='white')
    if vector:
        fig.savefig(path.replace('.png', '.svg'), dpi=300, facecolor='white', metadata={'Date': None, 'Creator': None})
    plt.close(fig)
    print(f'{name:<34} {os.path.getsize(path) / 1024:6.0f} KiB', flush=True)


def box_lines(ax, box, colour, **kw):
    xc, yc, w, h = np.asarray(box, float) * 64
    ax.plot([xc - w / 2, xc + w / 2, xc + w / 2, xc - w / 2, xc - w / 2], [yc - h / 2, yc - h / 2, yc + h / 2, yc + h / 2, yc - h / 2],
            color=colour, **kw)


def picture(ax, img):
    ax.imshow(img, cmap='gray', vmin=0, vmax=1.2, interpolation='nearest')
    ax.set(xticks=[], yticks=[], xlim=(-0.5, 63.5), ylim=(63.5, -0.5))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------------------------------------ report
def samples():
    """Question 1: the twelve sampled training images, ordered from hardest to easiest by the combined rank."""
    d = read('outputs', 'dataset', 'selected_examples.csv')
    d = d[d.group == 'random sample']
    assert len(d) == 12
    feat = read('outputs', 'dataset', 'per_image_features_train.csv').set_index('image_index')
    idx = feat.loc[d.image_index].sort_values('difficulty_combined', ascending=False).index
    X, y, B = synthetic.training_pool(6000)
    note = {158: 'small', 2221: 'small, faint', 478: 'small', 2128: 'small, at edge', 2190: 'clutter, at edge', 3834: 'clutter', 4743: 'clutter', 4985: 'clutter',
            2800: 'faint'}
    fig, ax = plt.subplots(2, 6, figsize=(17 * CM, 7.15 * CM))
    for a, i in zip(ax.flat, idx):
        picture(a, X[i, 0])
        box_lines(a, B[i], plot_style.CLASS_COLOURS[int(y[i])], lw=1.3)
        a.set_title(f'#{i}', fontsize=8, pad=2)
        a.set_xlabel(f'{CLASSES[int(y[i])]}, {feat.size_px[i]:.1f} px\n' + (note.get(i) or ' '), fontsize=7.2, labelpad=2, color='#333333', linespacing=1.15)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.945, bottom=0.105, wspace=0.05, hspace=0.42)
    save(fig, 'fig1_samples.png', vector=True)
    return [int(i) for i in idx], feat.loc[idx, ['size_px', 'contrast', 'clutter_near_max', 'difficulty_combined']]


def diagrams():
    from playwright.sync_api import sync_playwright
    models = json.load(open(os.path.join(ROOT, 'models', 'model_config.json'), encoding='utf-8'))['models']
    with sync_playwright() as p:
        b = p.chromium.launch(channel='msedge')
        for name, out in [('recommended', 'fig2_architecture.png'), ('baseline', 'diagram_baseline.png')]:
            svg = diagram.architecture_svg(models[name], background='#ffffff')
            w, h = (int(v) for v in svg.split('viewBox="0 0 ')[1].split('"')[0].split())
            pg = b.new_page(viewport={'width': w, 'height': h}, device_scale_factor=3)
            pg.set_content(f'<body style="margin:0">{svg}</body>')
            pg.screenshot(path=os.path.join(OUT, out))
            with open(os.path.join(OUT, out.replace('.png', '.svg')), 'w', encoding='utf-8') as f:
                f.write(svg)
            print(f'{out:<34} {w * 3} x {h * 3} px', flush=True)
        b.close()


def softargmax_example(seed=7):
    s = synthetic.make_scene(seed)
    o = Registry().explain_engine().run(s.image)
    return s, o['heatmap'][0].astype(float), o['box'][0]


def heat_panel(ax, seed=7, legend=True):
    s, p, box = softargmax_example(seed)
    picture(ax, s.image)
    ax.imshow(p, cmap=HEAT, vmin=0, extent=(-0.5, 63.5, 63.5, -0.5), interpolation='nearest')
    box_lines(ax, s.box, TRUE, lw=1.5, ls=(0, (4, 2.5)), label='true box')
    ax.plot(box[0] * 64, box[1] * 64, 'x', color=PRED, ms=7, mew=2.2, label='predicted centre')
    if legend:
        ax.legend(loc='upper center', bbox_to_anchor=(0.54, -0.02), ncol=2, fontsize=6.8, handlelength=1.7, columnspacing=0.9, handletextpad=0.5)
    return s, p, box


def pareto_panel(ax, label=True, ms=1.0, fs=7.5):
    v = read('outputs', 'phase4', 'phase4_comparison.csv')
    sel = json.load(open(os.path.join(ROOT, 'outputs', 'phase4', 'selection.json'), encoding='utf-8'))
    v = v[~v.config.isin(['p4_s25_regress', 'p4_s25_regress_cc'])]
    best = sel['best_val_mean_IoU']
    ax.axhspan(best - 0.010, best + 0.004, color=BLUE, alpha=0.11, lw=0)
    f = v[v.config.isin(sel['pareto_front_params'])].sort_values('parameters')
    ax.plot(f.parameters, f.mean_IoU_mean, color=GREY, lw=1, ls='--', zorder=1.5, label='Pareto front')
    o = v[~v.config.isin(KEY)]
    ok = o.class_accuracy_mean >= 0.99
    ax.scatter(o[ok].parameters, o[ok].mean_IoU_mean, s=20 * ms, color='#b0b0b0', edgecolor=GREY, lw=0.6, zorder=2, label='other model')
    ax.scatter(o[~ok].parameters, o[~ok].mean_IoU_mean, s=20 * ms, facecolor='none', edgecolor=GREY, lw=0.9, zorder=2, label='accuracy < 0.99')
    for cfg, (n, c, m) in KEY.items():
        r = v[v.config == cfg].iloc[0]
        ax.errorbar(r.parameters, r.mean_IoU_mean, yerr=r.mean_IoU_sd, color=c, marker=m, ms=(10 if m == '*' else 6) * ms ** 0.5, lw=0, elinewidth=1, zorder=3)
        if label:
            dx, dy, ha = {'p2_baseline': (-7, 0, 'right'), 'p3_comb': (-7, -1, 'right'), 'p3_d': (-4, 5, 'right'), 'p4_s50_long': (0, 6, 'center')}[cfg]
            ax.annotate(n, (r.parameters, r.mean_IoU_mean), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center' if dy < 3 else 'bottom', fontsize=fs)
    ax.set(xscale='log', xlabel='parameters (log scale)', ylabel='validation mean IoU', ylim=(0.78, 0.985))
    ax.set_xticks([5e3, 2e4, 1e5, 5e5], ['5k', '20k', '100k', '500k'])
    ax.set_yticks([0.80, 0.85, 0.90, 0.95])
    ax.minorticks_off()


def threshold_panel(ax):
    t = read('dashboard', 'data', 'final', 'test_per_image.csv')
    x = np.arange(0.5, 1.0001, 0.005)
    for app, cfg in [('baseline', 'p2_baseline'), ('combined_c', 'p3_comb'), ('recommended', 'p4_s50_long'), ('teacher', 'p3_d')]:
        io = t[[f'{app}_s{s}_iou' for s in (0, 1, 2)]].to_numpy()
        ax.plot(x, [(io >= q).mean() * 100 for q in x], color=KEY[cfg][1], lw=1.8, label=KEY[cfg][0])
    ax.axvline(0.75, color=GREY, lw=0.9, ls=':')
    ax.set(xlabel='IoU threshold', ylabel='test images above it (%)', xlim=(0.5, 1), ylim=(0, 103))
    ax.legend(loc='lower left', fontsize=7, handlelength=1.5)


def results():
    """Soft-argmax on a real heat map; the selection on validation; the strictness curve on the test set."""
    fig, ax = plt.subplots(1, 3, figsize=(17 * CM, 5.9 * CM), gridspec_kw={'width_ratios': [0.86, 1.12, 1.05]})
    heat_panel(ax[0])
    pareto_panel(ax[1])
    ax[1].legend(loc='lower center', fontsize=6.6, handlelength=1.6, bbox_to_anchor=(0.47, 0.0), labelspacing=0.25)
    threshold_panel(ax[2])
    for a, t in zip(ax, ['(a) Heat map of the soft-argmax head', '(b) Selection on validation data', '(c) Strictness on the test set']):
        a.set_title(t, fontsize=8.5, loc='left', pad=5)
        a.tick_params(labelsize=7.5)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
    fig.subplots_adjust(left=0.008, right=0.982, top=0.90, bottom=0.175, wspace=0.34)
    b = ax[0].get_position()                                                # align the top of the picture with the charts
    ax[0].set_position([b.x0, 0.90 - b.width * 17 / 5.9, b.width, b.width * 17 / 5.9])
    save(fig, 'fig3_results.png', vector=True)


# ------------------------------------------------------------------------------------------------ slides
def slide_figures():
    plt.rcParams.update({'font.size': 15, 'axes.labelsize': 15, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 13})
    # sample images, one row
    feat = read('outputs', 'dataset', 'per_image_features_train.csv').set_index('image_index')
    X, y, B = synthetic.training_pool(6000)
    fig, ax = plt.subplots(2, 3, figsize=(8.1, 5.9))
    for a, i in zip(ax.flat, [158, 2221, 2128, 2190, 4743, 3858]):
        picture(a, X[i, 0])
        box_lines(a, B[i], plot_style.CLASS_COLOURS[int(y[i])], lw=2.6)
        a.set_title(f'{CLASSES[int(y[i])]}, {feat.size_px[i]:.0f} px', fontsize=15, pad=5)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.01, wspace=0.05, hspace=0.17)
    save(fig, 'slide_samples.png')
    # cover: one generated scene with the box predicted by the final model
    s = synthetic.make_scene(2026, synthetic.SceneControls(size=26.0, cx=33.0, cy=32.0))
    b = Registry().engine('recommended').predict(s.image).boxes[0]
    fig = plt.figure(figsize=(5, 5))
    a = fig.add_axes([0, 0, 1, 1])
    picture(a, s.image)
    box_lines(a, b, PRED, lw=5)
    save(fig, 'slide_cover.png')
    # soft-argmax: heat map and its two marginals
    s, p, box = softargmax_example()
    c = (np.arange(16) + 0.5) * 4 - 0.5
    fig = plt.figure(figsize=(6.4, 6.4))                                    # square, so the side plots line up with the image
    m, top, side = fig.add_axes([0.01, 0.01, 0.76, 0.76]), fig.add_axes([0.01, 0.785, 0.76, 0.20]), fig.add_axes([0.785, 0.01, 0.20, 0.76])
    heat_panel(m, legend=False)
    m.axvline(box[0] * 64, color=BLUE, lw=1.6)
    m.axhline(box[1] * 64, color=ORANGE, lw=1.6)
    top.bar(c, p.sum(0), width=3.3, color=BLUE)
    top.axvline(box[0] * 64, color=BLUE, lw=1.6)
    side.barh(c, p.sum(1), height=3.3, color=ORANGE)
    side.axhline(box[1] * 64, color=ORANGE, lw=1.6)
    for a in (top, side):
        a.set_axis_off()
    top.set(xlim=(-0.5, 63.5))
    side.set(ylim=(63.5, -0.5))
    top.text(0.0, 0.93, f'x = {box[0] * 64:.1f} px', color=BLUE, transform=top.transAxes, va='top', fontsize=17, weight='bold')
    side.text(0.1, 0.02, f'y = {box[1] * 64:.1f} px', color=ORANGE, transform=side.transAxes, va='bottom', fontsize=17, weight='bold')
    save(fig, 'slide_softargmax.png')
    # effects of single changes on validation
    p2 = read('outputs', 'phase2', 'phase2_comparison.csv').set_index('config')
    a3 = read('outputs', 'phase3', 'phase3_stageA.csv').set_index('config')
    rows = [('30 epochs instead of 6', p2.loc['p2_epochs30']), ('soft-argmax centre', p2.loc['p2_softargmax']), ('GIoU loss', p2.loc['p2_giou']),
            ('cosine decay (30 epochs)', a3.loc['p3_cos']), ('box-loss weight 10', p2.loc['p2_boxw10']), ('horizontal flips', p2.loc['p2_hflip']),
            ('AdamW', p2.loc['p2_adamw']), ('CoordConv', p2.loc['p2_coordconv']), ('BatchNorm', p2.loc['p2_bn'])]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for i, (n, r) in enumerate(rows):
        keep = str(r.decision).startswith('keep')
        ax.errorbar(r.delta, i, xerr=2 * r.se, color=BLUE if keep else '#9a9a9a', marker='D' if keep else 'o', ms=10, lw=2.6, capsize=5)
    ax.axvline(0, color=GREY, lw=1.2, ls='--')
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.invert_yaxis()
    ax.set(xlabel='change in validation mean IoU (± 2 SE)', xlim=(-0.30, 0.12))
    ax.grid(axis='y', visible=False)
    ax.text(0.03, 0.90, 'blue: kept', transform=ax.transAxes, fontsize=14, color=BLUE, weight='bold')
    ax.text(0.03, 0.83, 'grey: not kept', transform=ax.transAxes, fontsize=14, color='#777777', weight='bold')
    fig.tight_layout()
    save(fig, 'slide_effects.png')
    # accuracy against size
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    pareto_panel(ax, ms=3.2, fs=15)
    ax.text(5.2e3, 0.9655, 'selection zone: within 0.010 of the best', fontsize=12.5, color=BLUE)
    ax.legend(loc='lower center', fontsize=12.5, bbox_to_anchor=(0.42, 0.0))
    fig.tight_layout()
    save(fig, 'slide_pareto.png')
    # strictness
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    threshold_panel(ax)
    for ln in ax.lines[:4]:
        ln.set_linewidth(3.2)
    ax.legend(loc='lower left', fontsize=14)
    fig.tight_layout()
    save(fig, 'slide_strictness.png')
    # robustness to noise, 3 retrains
    r = read('outputs', 'robustness', 'robustness_summary.csv')
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    for cfg, (n, col, m) in KEY.items():
        q = r[(r.factor == 'noise_sd') & (r.config == cfg)]
        ax.errorbar(q.level, q.accuracy_mean * 100, yerr=q.accuracy_sd * 100, color=col, marker=m, ms=13 if m == '*' else 8, lw=2.8, capsize=4, label=n)
    ax.axvline(0.08, color=GREEN, lw=1.8, ls=':')
    ax.text(0.077, 7, 'training', color=GREEN, fontsize=13, ha='right')
    ax.set(xlabel='background noise (SD)', ylabel='class accuracy (%)', ylim=(0, 104))
    ax.legend(loc='lower left', fontsize=13, bbox_to_anchor=(0.0, 0.12))
    fig.tight_layout()
    save(fig, 'slide_noise.png')


def screenshot_crops():
    """The informative part of three dashboard screenshots (tools/take_screenshots.py), without menu and controls."""
    from PIL import Image
    for src, dst, box in [('03_compare_two_models', 'shot_compare', (1000, 0, 2070, 1045)), ('03b_noise_weak_spot', 'shot_noise', (1000, 0, 2070, 1045)),
                          ('15b_soft_argmax_slide', 'shot_softargmax', (545, 60, 2065, 1240))]:
        path = os.path.join(ROOT, 'docs', 'screenshots', f'{src}.png')
        if os.path.isfile(path):
            Image.open(path).convert('RGB').crop(box).save(os.path.join(OUT, f'{dst}.png'), optimize=True)
            print(f'{dst}.png', flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    plot_style.apply_style()
    plt.rcParams['savefig.bbox'] = None                                   # keep the exact figure width
    idx, table = samples()
    print(table.round(2).to_string())
    diagrams()
    results()
    slide_figures()
    screenshot_crops()


if __name__ == '__main__':
    main()
