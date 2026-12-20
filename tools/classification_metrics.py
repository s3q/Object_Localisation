"""Phase 9: confusion matrices, precision, recall and F1 of the frozen models, computed from the saved predictions.

    python tools/classification_metrics.py            # about 15 s; needs the research environment (.venv)
    python tools/classification_metrics.py --draw     # only redraw the figures from the saved tables

No model runs here, nothing is trained or selected, and the test images are not loaded (the access log keeps its one entry):
- test: outputs/final/test_predictions.npz, written once by the official evaluation. 44 configurations with three retrains on
  all 6000 training images, and the packaged ONNX files;
- validation: val_predictions.npz of every development run. 60 configurations with 2 to 5 seeds, trained on 5000 images.
Validation and test results of one configuration therefore come from different trained models.

The metrics come from shapevision/classification.py. Every value of every run is compared with scikit-learn, and every accuracy
with the official tables; a difference stops the script before anything is written.

Outputs (outputs/classification/):
  predicted_classes.npz        true and predicted class of every image in every run; the script uses it when the original files are
                               missing, for example in the submission package
  runs.csv                     one row per run: the nine counts of the confusion matrix, accuracy, macro and weighted averages
  per_class.csv                precision, recall, F1 and support of each class in each run
  summary.csv, summary.md      mean and SD over the runs of a configuration
  reports_test.txt, reports_validation.txt, reports.json     scikit-learn's classification reports
  verification.json            what was compared, and the largest difference found
  fig_*.png                    the figures of docs/CLASSIFICATION_METRICS.md
"""
import json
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
from shapes import CLASSES                                              # noqa: E402
from shapevision import classification as cl                            # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'classification')
SOURCE = {'test': 'outputs/final/test_predictions.npz', 'validation': 'outputs/experiments/runs/<config>/dev_s<seed>/val_predictions.npz'}
COUNTS = [f'{a}>{b}' for a in CLASSES for b in CLASSES]                 # column names of the matrix: true>predicted
AVERAGED = ['accuracy'] + [f'{a}_{k}' for a in cl.AVERAGES for k in cl.SCORES]

# The models that the tables and figures compare, in this order. 'failed' = compact models whose validation accuracy is below
# the limit of 0.99 in the Phase 4 rule. 'repair' = the attempts to rescue them (and the distilled 44k student).
MAIN = {'p2_baseline': 'Baseline', 'p3_comb': 'C', 'p3_d': 'Teacher D', 'p4_s50_long': 'Recommended'}
FAILED = {'p4_s25': 'Student 25k', 'p4_d25': 'Student 26k deep', 'p4_n7': 'Student 7k', 'p4_sep': 'Student 6k'}
OTHER = {'p4_s150': 'Student 155k', 'p4_s75': 'Student 73k', 'p4_s50': 'Student 44k, 30 epochs'}
REPAIR = {'p4_s50_kd': 'Student 44k, distilled', **{f'{c}{end}': f'{name}, {how}' for c, name in FAILED.items()
                                                    for end, how in (('_kd', 'distilled'), ('_cls5', 'class weight 5'))}}
ABLATION = {'p4_s25_regress': 'Student 25k without soft-argmax', 'p4_s25_regress_cc': 'Student 25k without soft-argmax, CoordConv'}
GROUPS = {'main': MAIN, 'failed': FAILED, 'compact': OTHER, 'repair': REPAIR, 'ablation': ABLATION}
FILES = {'models/recommended.onnx': 'Recommended, packaged file', 'models/recommended_int8.onnx': 'Recommended INT8 file',
         'models/teacher.onnx': 'Teacher D, packaged file', 'models/teacher_int8.onnx': 'Teacher D INT8 file'}
PANELS = [('validation', 'Validation split (trained on 5000 images)'), ('test', 'Test set (retrained on 6000 images)')]
HUE = {'p2_baseline': '#666666', 'p3_comb': '#f47230', 'p3_d': '#00b894', 'p4_s50_long': '#257de0'}


# ------------------------------------------------------------------------------------------------ 1. saved predictions
def collect(stored=False):
    """{split: (true classes, [(config, run, predicted classes, recorded accuracy)])} from the saved predictions.

    stored=True reads predicted_classes.npz instead of the original files. That is the way for copies of the project that do not
    hold the validation predictions of every run, such as the submission package."""
    from shapevision import data, experiments, runs
    official = pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'test_results_per_run.csv')).set_index(['config', 'seed']).class_accuracy
    files = pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'test_deployed_models.csv')).set_index('file').class_accuracy
    dev = [(c, s) for c in experiments.REGISTRY for s in runs.finished_seeds(c, 'dev')]
    if stored:
        z = np.load(os.path.join(OUT, 'predicted_classes.npz'))
        y_test, y_val = z['test_true'].astype(np.int64), z['validation_true'].astype(np.int64)
        test, val = (dict(zip(z[f'{split}_runs'].tolist(), z[f'{split}_predicted'].astype(np.int64))) for split in ('test', 'validation'))
    else:
        z = np.load(os.path.join(ROOT, *SOURCE['test'].split('/')))
        y_test, y = z['y'], data.training_pool()[1]
        test = {f'{c}|seed {s}': z[f'{c}|{s}|logits'].argmax(1) for c, s in official.index} | {f'{f}|file': z[f'deployed:{f}|logits'].argmax(1) for f in FILES}
        held_out, val = data.stratified_split(y)[1], {}
        y_val = y[held_out]
        for c, s in dev:
            idx, logits, _ = runs.load_predictions(c, 'dev', s)
            assert np.array_equal(idx, held_out), f'{c} seed {s}: other validation images'
            val[f'{c}|seed {s}'] = logits.argmax(1)
    return {'test': (y_test, [(c, f'seed {s}', test[f'{c}|seed {s}'], official[c, s]) for c, s in official.index] + [(f, 'file', test[f'{f}|file'], files[f]) for f in FILES]),
            'validation': (y_val, [(c, f'seed {s}', val[f'{c}|seed {s}'], runs.run_metrics(c, 'dev', s)[1]['class_accuracy']) for c, s in dev])}


# ------------------------------------------------------------------------------------------------ 2. metrics, 3. check
def sklearn_scores(y, p):
    """The same numbers from scikit-learn, in the order of `ours`."""
    from sklearn import metrics as m
    kw = {'labels': range(len(CLASSES)), 'zero_division': 0}
    per = m.precision_recall_fscore_support(y, p, average=None, **kw)
    out = [m.confusion_matrix(y, p, labels=range(len(CLASSES))).ravel(), *per, [m.accuracy_score(y, p)]]
    out += [m.precision_recall_fscore_support(y, p, average=a, **kw)[:3] for a in cl.AVERAGES]
    out += [np.nan_to_num(m.confusion_matrix(y, p, labels=range(len(CLASSES)), normalize=n)).ravel() for n in ('true', 'pred')]
    return np.concatenate([np.asarray(v, float).ravel() for v in out])


def ours(M, s):
    out = [M, *(s[k] for k in cl.SCORES), s['support'], s['accuracy'], *(list(s[a].values()) for a in cl.AVERAGES), cl.normalise(M, 'true'), cl.normalise(M, 'predicted')]
    return np.concatenate([np.asarray(v, float).ravel() for v in out])


def evaluate(predictions):
    """Tables with one row per run and per class; stops if scikit-learn or an official accuracy disagrees."""
    from sklearn.metrics import classification_report
    rows, per, reports, diff, n_values, off = [], [], {}, 0.0, 0, 0.0
    for split, (y, items) in predictions.items():
        for config, run, p, recorded in items:
            M = cl.confusion(y, p)
            s = cl.scores(M)
            a, b = ours(M, s), sklearn_scores(y, p)
            diff, n_values, off = max(diff, float(np.abs(a - b).max())), n_values + len(a), max(off, abs(s['accuracy'] - recorded))
            key = {'config': config, 'split': split, 'run': run}
            rows.append({**key, 'images': int(M.sum()), 'wrong': s['wrong'], **dict(zip(COUNTS, M.ravel())), 'accuracy': s['accuracy'],
                         **{f'{a}_{k}': s[a][k] for a in cl.AVERAGES for k in cl.SCORES}})
            per += [{**key, 'class': c, **{k: s[k][i] for k in cl.SCORES}, 'support': int(s['support'][i])} for i, c in enumerate(CLASSES)]
            reports.setdefault(split, {}).setdefault(config, {})[run] = classification_report(
                y, p, labels=range(len(CLASSES)), target_names=CLASSES, digits=4, zero_division=0)
    if diff > 1e-12 or off > 1e-6:
        sys.exit(f'STOPPED, nothing written: largest difference from scikit-learn {diff:.2e}, from the official accuracies {off:.2e}')
    import sklearn
    checked = {'runs': len(rows), 'values_compared_with_sklearn': n_values, 'largest_difference': diff, 'sklearn': sklearn.__version__,
               'accuracies_compared_with_official_tables': len(rows), 'largest_accuracy_difference': off,
               'note': 'The official tables keep six digits. Values per run: counts, precision, recall, F1, support, accuracy, macro and '
                       'weighted averages, and both normalised matrices.', 'sources': SOURCE}
    return pd.DataFrame(rows), pd.DataFrame(per), reports, checked


def describe(config):
    """(label, group, parameters) of a configuration or packaged file."""
    from shapevision import experiments, runs
    if config in FILES:
        base = 'p3_d' if 'teacher' in config else 'p4_s50_long'
        return FILES[config], 'file', describe(base)[2]
    group = next((g for g, names in GROUPS.items() if config in names), 'experiment')
    label = GROUPS[group][config] if group in GROUPS else experiments.get(config)['title']
    return label, group, runs.load_metrics(runs.source_name(config), 'dev', runs.finished_seeds(config)[0])['parameters']


def missed_conditions():
    """{compact model: the conditions of the Phase 4 deployment rule that it missed on validation}. This repeats the recorded
    decision (smallest model with mean IoU >= 0.90, within 0.010 of the best, accuracy >= 0.99); it does not make a new one."""
    d = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_comparison.csv')).set_index('config')
    with open(os.path.join(ROOT, 'outputs', 'phase4', 'selection.json'), encoding='utf-8') as f:
        best = json.load(f)['best_val_mean_IoU']
    out = {}
    for c, r in d[(d.phase == 4) & (d.category != 'ablation')].iterrows():
        boxes = r.mean_IoU_mean < 0.90 or best - r.mean_IoU_mean > 0.010
        out[c] = ' and '.join(['class accuracy'] * bool(r.class_accuracy_mean < 0.99 - 1e-9) + ['box precision'] * bool(boxes))
        assert (out[c] == '') == bool(r.eligible), f'{c}: the recorded decision differs'
    out['models/recommended_int8.onnx'] = 'box precision'               # its own rule: at most 0.005 below the normal file
    return out


def summarise(rows):
    """Mean and SD over the runs of each configuration; counts are added up."""
    out, missed = [], missed_conditions()
    for (split, config), d in rows.groupby(['split', 'config'], sort=False):
        label, group, parameters = describe(config)
        r = {'config': config, 'label': label, 'group': group, 'parameters': parameters, 'rejected_for': missed.get(config, ''), 'split': split, 'runs': len(d), 'images': int(d.images.sum()), 'wrong': int(d.wrong.sum())}
        for k in AVERAGED:
            r[f'{k}_mean'], r[f'{k}_sd'] = d[k].mean(), d[k].std(ddof=1) if len(d) > 1 else np.nan
        r['macro_f1_min'], r['macro_f1_max'] = d.macro_f1.min(), d.macro_f1.max()
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ files
def averages(summary, split, configs):
    """Markdown table: accuracy, macro and weighted averages of the given models, means over the runs."""
    d = summary[summary.split == split].set_index('config')
    lines = ['| Model | Parameters | Accuracy | Macro precision / recall / F1 | SD of macro F1 | Weighted precision / recall / F1 | Wrong |', '|---|---|---|---|---|---|---|']
    for r in d.loc[[c for c in configs if c in d.index]].itertuples():
        three = [' / '.join(f'{getattr(r, f"{a}_{k}_mean"):.4f}' for k in cl.SCORES) for a in cl.AVERAGES]
        sd = '—' if pd.isna(r.macro_f1_sd) else f'{r.macro_f1_sd:.4f}'
        lines.append(f'| {r.label} | {r.parameters:,} | {r.accuracy_mean:.4f} | {three[0]} | {sd} | {three[1]} | {r.wrong:,} of {r.images:,} |')
    return lines


def classes(summary, per, split, configs):
    """Markdown table: precision, recall and F1 of each class, means over the runs."""
    d = per[per.split == split].groupby(['config', 'class'])[cl.SCORES + ['support']].mean()
    label = summary.drop_duplicates('config').set_index('config').label
    support = [int(d.loc[(next(iter(configs)), c), 'support']) for c in CLASSES]
    lines = ['| Model | ' + ' | '.join(f'{c.capitalize()}: precision / recall / F1' for c in CLASSES) + ' |', '|---|---|---|---|']
    for m in [c for c in configs if c in d.index.get_level_values(0)]:
        lines.append(f'| {label[m]} | ' + ' | '.join(' / '.join(f'{d.loc[(m, c), k]:.4f}' for k in cl.SCORES) for c in CLASSES) + ' |')
    return lines + ['| Support (images per run) | ' + ' | '.join(map(str, support)) + ' |']


def markdown(summary, per):
    """All tables for outputs/classification/summary.md; docs/CLASSIFICATION_METRICS.md quotes a part of them."""
    everything = [c for g in GROUPS.values() for c in g] + list(FILES)
    lines = []
    for split in ('test', 'validation'):
        lines += [f'## {split.capitalize()}', '', *averages(summary, split, everything), '', *classes(summary, per, split, everything), '']
    return '\n'.join(lines)


def write(predictions, rows, per, reports, checked, summary):
    os.makedirs(OUT, exist_ok=True)
    path = lambda name: os.path.join(OUT, name)                         # noqa: E731
    packed = {}
    for split, (y, items) in predictions.items():
        packed[f'{split}_true'] = y.astype(np.uint8)
        packed[f'{split}_runs'] = np.array([f'{c}|{r}' for c, r, *_ in items])
        packed[f'{split}_predicted'] = np.stack([p for _, _, p, _ in items]).astype(np.uint8)
    np.savez_compressed(path('predicted_classes.npz'), **packed)
    rows.to_csv(path('runs.csv'), index=False, float_format='%.8g')
    per.to_csv(path('per_class.csv'), index=False, float_format='%.8g')
    summary.to_csv(path('summary.csv'), index=False, float_format='%.8g')
    text = {'summary.md': f'# Classification metrics (generated by `tools/classification_metrics.py`)\n\nMean over the runs; ± is the standard deviation.\n\n{markdown(summary, per)}'}
    names = {c: f'{n} ({c})' for g in GROUPS.values() for c, n in g.items()} | {f: f'{n} ({f})' for f, n in FILES.items()}
    for split, what in [('test', 'Test set: 1000 images, official evaluation after the freeze. Models retrained on all 6000 training images.'),
                        ('validation', 'Validation split: 1000 held-out training images. Development models trained on the other 5000 images.')]:
        parts = [f'{what}\nEach report is the output of sklearn.metrics.classification_report for one run.\n']
        parts += [f"{'=' * 78}\n{names[c]}, {run}\n{'=' * 78}\n{t}" for c in names if c in reports[split] for run, t in reports[split][c].items()]
        text[f'reports_{split}.txt'] = '\n'.join(parts)
    text['reports.json'] = json.dumps(reports, indent=0)
    text['verification.json'] = json.dumps(checked, indent=1)
    for name, t in text.items():
        with open(path(name), 'w', encoding='utf-8', newline='\n') as f:
            f.write(t + '\n')


# ------------------------------------------------------------------------------------------------ figures
def named(config, summary):
    """Main models carry their size in brackets; the names of the students already contain it."""
    p = summary.drop_duplicates('config').set_index('config').parameters[config]
    return f'{MAIN[config]} ({p / 1000:.0f}k)' if config in MAIN else FAILED[config]


def ink(colour):
    """Black or white text, whichever has more contrast on this cell colour."""
    c = np.array(colour[:3])
    light = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]
    return 'white' if 1.05 / (light + 0.05) > (light + 0.05) / 0.0555 else '#101010'


def matrices(rows, summary, split):
    """Mean share of each true class, for the main models (top) and the failed compact models (bottom)."""
    fig, ax = plt.subplots(2, 4, figsize=(9.6, 5.9))
    s = summary[summary.split == split].set_index('config')
    for a, config in zip(ax.flat, [*MAIN, *FAILED]):
        M = rows[(rows.split == split) & (rows.config == config)][COUNTS].to_numpy().reshape(-1, 3, 3)
        share = np.mean([cl.normalise(m) for m in M], 0) * 100
        a.imshow(share, cmap=plot_style.SEQUENTIAL, vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                v = share[i, j]
                a.text(j, i, f'{v:.0f}' if v in (0, 100) else f'{v:.1f}', ha='center', va='center', fontsize=11, color=ink(plot_style.SEQUENTIAL(v / 100)))
        r = s.loc[config]
        a.set_title(named(config, summary), fontsize=10.5, pad=21, weight='bold')
        a.text(0.5, 1.035, f'macro F1 {r.macro_f1_mean:.4f} · {r.wrong:,} of {r.images:,} wrong', transform=a.transAxes, ha='center', fontsize=8, color=plot_style.INK_2)
        a.set_xticks(range(3), CLASSES)
        a.set_yticks(range(3), CLASSES if a in ax[:, 0] else [])
        a.tick_params(length=0)
        a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_xticks(np.arange(0.5, 2), minor=True)
        a.set_yticks(np.arange(0.5, 2), minor=True)
        a.grid(which='minor', color='white', lw=2)
        a.tick_params(which='minor', length=0)
    for a in ax[:, 0]:
        a.set_ylabel('true class')
    for a in ax[1]:
        a.set_xlabel('predicted class')
    fig.suptitle({'test': 'Test set, mean of three retrains', 'validation': 'Validation split, mean of three to five seeds'}[split] + ': percent of each true class', x=0.012, ha='left', fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.6)
    fig.savefig(os.path.join(OUT, f'fig_confusion_{split}.png'), dpi=200)
    plt.close(fig)


def rows_of_models(ax, summary):
    """Shared rows: one per model, main models first; a dashed line marks the level of guessing one of three classes."""
    order = [*MAIN, *FAILED]
    for a in ax:
        a.set_yticks(range(len(order)), [named(c, summary) for c in order], fontsize=9.5)
        a.axhline(len(MAIN) - 0.5, color=plot_style.AXIS, lw=0.8)
        a.set(xlim=(0.18, 1.02), ylim=(len(order) - 0.4, -0.6))
        a.grid(axis='y', visible=False)
        a.axvline(1 / 3, color=plot_style.REF, ls=(0, (5, 3)), lw=1)
        a.text(1 / 3 + 0.008, 1.5, 'guessing', fontsize=8, color=plot_style.INK_2, va='center')
    return order


def spread(rows, summary):
    """Macro F1 of every training run, and the mean."""
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    order = rows_of_models(ax, summary)
    for a, (split, title) in zip(ax, PANELS):
        for i, c in enumerate(order):
            v = rows[(rows.split == split) & (rows.config == c)].macro_f1
            col = HUE.get(c, plot_style.INK_2)
            a.scatter(v, [i] * len(v), s=42, facecolor=col if c in MAIN else 'none', edgecolor=col, alpha=0.55 if c in MAIN else 1, lw=1.3, zorder=3, label='one training run' if c == 'p4_s25' else None)
            a.scatter(v.mean(), i, s=95, marker='|', color=col, lw=2.6, zorder=4, label='mean of the runs' if c == 'p4_s25' else None)
        a.set_title(title, loc='left', fontsize=10.5)
        a.set_xlabel('macro F1')
    ax[1].legend(loc='upper left', fontsize=8.5, handletextpad=0.3, bbox_to_anchor=(0.30, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_macro_f1.png'), dpi=200)
    plt.close(fig)


def by_class(per, summary):
    """F1 of each class, mean over the runs."""
    f1 = per.groupby(['split', 'config', 'class']).f1.mean()
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    order = rows_of_models(ax, summary)
    for a, (split, title) in zip(ax, PANELS):
        for k, c in enumerate(CLASSES):
            a.scatter([f1[split, m, c] for m in order], np.arange(len(order)) + (k - 1) * 0.24, s=34, color=plot_style.CLASS_COLOURS[k], marker=['o', 's', '^'][k], zorder=3, label=c)
        a.set_title(title, loc='left', fontsize=10.5)
        a.set_xlabel('F1 of the class, mean of the runs')
    ax[1].legend(loc='upper left', fontsize=8.5, handletextpad=0.3, bbox_to_anchor=(0.30, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_f1_by_class.png'), dpi=200)
    plt.close(fig)


def draw():
    rows, per, summary = (pd.read_csv(os.path.join(OUT, f'{n}.csv')) for n in ('runs', 'per_class', 'summary'))
    plot_style.apply_style()
    matrices(rows, summary, 'test')
    matrices(rows, summary, 'validation')
    spread(rows, summary)
    by_class(per, summary)


def main():
    if '--draw' not in sys.argv[1:]:
        try:
            predictions = collect()
        except FileNotFoundError as e:
            print(f'{os.path.relpath(e.filename, ROOT)} is not in this copy of the project: using the stored classes (predicted_classes.npz)')
            predictions = collect(stored=True)
        rows, per, reports, checked = evaluate(predictions)
        summary = summarise(rows)
        write(predictions, rows, per, reports, checked, summary)
        n = rows.groupby('split').agg(configurations=('config', 'nunique'), runs=('run', 'size'))
        print(n.to_string())
        print(f"{checked['values_compared_with_sklearn']:,} values compared with scikit-learn {checked['sklearn']}: largest difference {checked['largest_difference']:.1e}")
        print(markdown(summary, per))
    draw()
    print('\n'.join(f'{f:<28} {os.path.getsize(os.path.join(OUT, f)) / 1024:7.1f} KiB' for f in sorted(os.listdir(OUT))))


if __name__ == '__main__':
    main()
