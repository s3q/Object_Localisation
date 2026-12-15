"""Exploratory robustness check, made after the freeze. Inference only: nothing is trained, selected or re-tested.

    python tools/robustness_check.py            # about 2 minutes on the project PC
    python tools/robustness_check.py --draw     # only redraw the figure from the saved numbers

Question: the test set comes from the same generator as the training set. How do the models behave when one property of
the images leaves the training range? Each frozen full-data model (3 retrains per configuration) predicts newly generated
scenes (shapevision_ai.synthetic, seed 10000; neither the training seed 0 nor the test seed 1). One property changes at a
time; the random draws are the same at every level.

Outputs (outputs/robustness/): robustness_per_run.csv, robustness_summary.csv, fig_robustness.png.
The dashboard's robustness lab runs the same kind of sweep live on the packaged seed-0 files.
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import plot_style                                                       # noqa: E402
from shapes import iou                                                  # noqa: E402
from shapevision.metrics import predict                                 # noqa: E402
from shapevision.models import load_model                               # noqa: E402
from shapevision_ai import synthetic                                    # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'robustness')
SEED, N = 10_000, 1000
MODELS = [('p2_baseline', 'Baseline (549k)', '#666666', 's'), ('p3_comb', 'C (548k)', '#f47230', '^'),
          ('p4_s50_long', 'Recommended (44k)', '#257de0', 'o'), ('p3_d', 'Teacher D (597k)', '#00b894', 'D')]
FACTORS = {'noise_sd': ('Background noise (SD)', [0.0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20], (0.08, 0.08)),
           'contrast': ('Object contrast', [0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00], (0.5, 0.8)),
           'size': ('Object size (px)', [6, 8, 10, 14, 18, 22, 26, 30, 36], (10, 26)),
           'clutter': ('Clutter brightness (× training)', [0, 1, 2, 3, 4, 5], (1, 1))}


def compute():
    os.makedirs(OUT, exist_ok=True)
    nets = {(cfg, s): load_model(os.path.join(ROOT, 'outputs', 'experiments', 'runs', cfg, f'full_s{s}', 'model.pt'))[0]
            for cfg, *_ in MODELS for s in (0, 1, 2)}
    rows = []
    for factor, (_, levels, _) in FACTORS.items():
        for level in levels:
            X, y, B, _ = synthetic.make_batch(N, SEED, synthetic.SceneControls(**{factor: float(level)}))
            for (cfg, s), net in nets.items():
                logits, boxes = predict(net, X, 'cpu')
                io = iou(boxes, B)
                rows.append({'factor': factor, 'level': level, 'config': cfg, 'seed': s, 'accuracy': (logits.argmax(1) == y).mean(),
                             'mean_IoU': io.mean(), 'IoU_ge_0.5': (io >= 0.5).mean(), 'IoU_ge_0.75': (io >= 0.75).mean()})
        print(factor, 'done', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'robustness_per_run.csv'), index=False, float_format='%.6g')
    g = d.groupby(['factor', 'level', 'config'])[['accuracy', 'mean_IoU', 'IoU_ge_0.75']]
    summary = pd.concat([g.mean().add_suffix('_mean'), g.std(ddof=1).add_suffix('_sd')], axis=1).reset_index()
    summary.to_csv(os.path.join(OUT, 'robustness_summary.csv'), index=False, float_format='%.6g')


def draw():
    summary = pd.read_csv(os.path.join(OUT, 'robustness_summary.csv'))
    plot_style.apply_style()
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.4), sharey='row')
    for j, (factor, (label, levels, (lo, hi))) in enumerate(FACTORS.items()):
        for i, (key, name) in enumerate([('mean_IoU', 'Mean IoU'), ('accuracy', 'Class accuracy')]):
            a = ax[i, j]
            if hi > lo:
                a.axvspan(lo, min(hi, max(levels)), color='#008a17', alpha=0.10, lw=0)
            else:
                a.axvline(lo, color='#008a17', ls=':', lw=1.5)
            for cfg, lab, col, mk in MODELS:
                q = summary[(summary.factor == factor) & (summary.config == cfg)]
                a.errorbar(q.level, q[f'{key}_mean'], yerr=q[f'{key}_sd'], color=col, marker=mk, ms=4.5, lw=1.8, capsize=2, label=lab)
            a.set_ylim(0, 1.03)
            a.grid(axis='y', color='#e3e3e3', lw=0.8)
            a.spines[['top', 'right']].set_visible(False)
            if i == 1:
                a.set_xlabel(label)
            if j == 0:
                a.set_ylabel(name)
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT, 'fig_robustness.png'), dpi=300)
    plt.close(fig)
    show = summary[(summary.factor == 'noise_sd')].pivot(index='level', columns='config', values=['accuracy_mean', 'mean_IoU_mean']).round(3)
    print(show.to_string())


if __name__ == '__main__':
    if '--draw' not in sys.argv[1:]:
        compute()
    draw()
