"""ECCE4216 Case Study 6 - Task 1: reproducible analysis of the synthetic shapes data set.

Run from the project folder (inside the virtual environment):
    python analysis.py
Writes to outputs/dataset/:
    fig1_sample_images.png ... fig7_challenging_examples.png   report figures (PNG, 300 dpi)
    dataset_stats.json                                         every statistic quoted in docs/DATASET_ANALYSIS.md
    per_image_features_train.csv                               one row per training image
    class_balance.csv, box_summary.csv, correlation_pearson.csv, correlation_spearman.csv,
    selected_examples.csv                                      tables behind the figures

Data: the ORIGINAL generator in shapes.py (not modified) with the seeds used by baseline.py:
    training images = make_shapes(6000, seed=0), test images = make_shapes(1000, seed=1).
All exploration, figures and example selection use the TRAINING images. The test split is only
summarised (size, value ranges, class balance, a distribution-shift check); nothing is chosen with it.
"""
import hashlib
import json
import os
import sys
from importlib.metadata import version

import plot_style as ps          # imported before pyplot: selects the file-only backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from shapes import CLASSES, iou, make_shapes

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'outputs', 'dataset')
SIZE = 64                        # image side in pixels (default of make_shapes)
TRAIN_N, TRAIN_SEED = 6000, 0    # exactly as in baseline.py
TEST_N, TEST_SEED = 1000, 1
SAMPLE_SEED = 2026               # fixed seed that picks the 12 example images of figure 1
CONTEXT_PX = 4                   # width (pixels) of the local-background frame around each box
BOX_VARS = ['x_centre', 'y_centre', 'width', 'height', 'area', 'centre_offset']
NICE = {'x_centre': 'x-centre', 'y_centre': 'y-centre', 'width': 'width', 'height': 'height',
        'area': 'area', 'centre_offset': 'centre offset'}


# ------------------------------------------------------------------------------------------------
# 1. Recover the hidden per-image quantities by replaying the generator's random draws
# ------------------------------------------------------------------------------------------------
def replay_and_measure(X, y, B, seed):
    """Repeat the random draws of shapes.make_shapes (same generator, same order) to recover what
    make_shapes does not return: exact size and centre (float64), the object mask, the brightness
    step added to the object and the clutter-blob field. Every replayed image must be bit-identical
    to the generator's output, otherwise the analysis stops. Pixel measurements are then taken on
    the generator's own image X[i, 0]. Returns one DataFrame row per image and the object masks."""
    n = len(X)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    masks = np.zeros((n, SIZE, SIZE), dtype=bool)
    rows = []
    for i in range(n):
        # --- identical draws in identical order (shapes.py, lines 14-26) ---
        c = rng.integers(3); s = rng.uniform(10, 26)
        cx, cy = rng.uniform(s / 2 + 1, SIZE - s / 2 - 1, 2)
        img = rng.normal(0.15, 0.08, (SIZE, SIZE))
        clutter, blobs = np.zeros((SIZE, SIZE)), []
        for _ in range(3):
            bx, by = rng.uniform(0, SIZE, 2)
            blob = 0.15 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / 20)
            img += blob; clutter += blob; blobs.append((bx, by))
        if c == 0:
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= (s / 2) ** 2
        elif c == 1:
            m = (np.abs(xx - cx) <= s / 2) & (np.abs(yy - cy) <= s / 2)
        else:
            m = (yy >= cy - s / 2) & (yy <= cy + s / 2) & (np.abs(xx - cx) <= (yy - (cy - s / 2)) / 2)
        step = rng.uniform(0.5, 0.8)
        img[m] += step
        replayed_box = np.array([cx / SIZE, cy / SIZE, s / SIZE, s / SIZE], dtype=np.float32)
        if not (np.array_equal(np.clip(img, 0, 1.2).astype(np.float32), X[i, 0])
                and c == y[i] and np.array_equal(replayed_box, B[i])):
            raise RuntimeError(f'replay differs from make_shapes at image {i}; analysis stopped')
        masks[i] = m

        # --- measurements on the generator's own image ---
        x = X[i, 0]
        x0, x1, y0, y1 = cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2      # box edges in pixel coordinates
        frame = ((xx >= x0 - CONTEXT_PX) & (xx <= x1 + CONTEXT_PX) &
                 (yy >= y0 - CONTEXT_PX) & (yy <= y1 + CONTEXT_PX) & ~m)      # local background around the object
        cols, rws = np.flatnonzero(m.any(axis=0)), np.flatnonzero(m.any(axis=1))
        pixel_box = np.array([(cols[0] + cols[-1]) / 2, (rws[0] + rws[-1]) / 2,   # tightest box made of whole
                              cols[-1] - cols[0] + 1, rws[-1] - rws[0] + 1]) / SIZE  # pixels around the shape
        blob_dist = [np.hypot(max(x0 - bx, 0.0, bx - x1), max(y0 - by, 0.0, by - y1)) for bx, by in blobs]
        obj_mean, bg_mean, bg_sd = x[m].mean(), x[frame].mean(), x[frame].std()
        rows.append({
            'image_index': i, 'class_id': int(c), 'class_name': CLASSES[c],
            'x_centre': float(B[i, 0]), 'y_centre': float(B[i, 1]),
            'width': float(B[i, 2]), 'height': float(B[i, 3]),
            'size_px': s, 'x_centre_px': cx, 'y_centre_px': cy, 'area_px': s * s,
            'border_margin_px': min(x0, y0, SIZE - x1, SIZE - y1),
            'mask_area_px': int(m.sum()), 'fill_ratio': m.sum() / (s * s),
            'mask_inside_box': bool(cols[0] >= x0 - 1e-9 and cols[-1] <= x1 + 1e-9
                                    and rws[0] >= y0 - 1e-9 and rws[-1] <= y1 + 1e-9),
            'iou_label_vs_pixel_box': float(iou(B[i].astype(np.float64), pixel_box)),
            'brightness_step': step, 'object_mean': obj_mean, 'local_bg_mean': bg_mean, 'local_bg_sd': bg_sd,
            'contrast': obj_mean - bg_mean, 'cnr': (obj_mean - bg_mean) / bg_sd,
            'clutter_near_max': clutter[frame].max(), 'clutter_on_object_mean': clutter[m].mean(),
            'nearest_blob_px': min(blob_dist), 'blobs_near': int(sum(d <= CONTEXT_PX for d in blob_dist)),
            'blob_centre_in_box': bool(min(blob_dist) == 0),
            'pixels_clipped_low': int((x == 0).sum()), 'pixels_clipped_high': int((x == np.float32(1.2)).sum()),
        })
    df = pd.DataFrame(rows).set_index('image_index', drop=False)
    df['area'] = df.width * df.height                                       # fraction of the image area
    df['aspect_ratio'] = df.width / df.height
    df['centre_offset'] = np.hypot(df.x_centre - 0.5, df.y_centre - 0.5)    # distance from the image centre
    return df, masks


# ------------------------------------------------------------------------------------------------
# 2. Small statistical helpers (numpy only, so every number can be checked by hand)
# ------------------------------------------------------------------------------------------------
def describe(values):
    v = np.asarray(values, dtype=np.float64).ravel()
    p = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    return {'count': v.size, 'mean': v.mean(), 'std': v.std(ddof=1), 'min': v.min(), 'p01': p[0], 'p05': p[1],
            'p25': p[2], 'median': p[3], 'p75': p[4], 'p95': p[5], 'p99': p[6], 'max': v.max()}


def eta_squared(values, groups):
    """Correlation ratio: share of the variance of `values` explained by the categorical `groups`.
    It does not depend on how the categories are numbered (unlike Pearson r with a class ID)."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    grand = values.mean()
    between = sum((groups == g).sum() * (values[groups == g].mean() - grand) ** 2 for g in np.unique(groups))
    return between / ((values - grand) ** 2).sum()


def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic D = largest gap between the two empirical CDFs."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return np.abs(np.searchsorted(a, grid, side='right') / a.size - np.searchsorted(b, grid, side='right') / b.size).max()


def centre_density(c_px):
    """Theoretical density of one centre coordinate: size s ~ U(10, 26), then centre ~ U(s/2+1, 63-s/2)."""
    s = np.linspace(10, 26, 4001)
    lo, hi = s / 2 + 1, SIZE - s / 2 - 1
    inside = (c_px[:, None] >= lo) & (c_px[:, None] <= hi)
    return (inside / (hi - lo)).mean(axis=1)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def clean(obj):
    """Convert numpy / pandas values into plain JSON types (6 significant digits for floats)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(f'{float(obj):.6g}') if np.isfinite(obj) else None
    return obj


def integrity_checks(X, y, B, feats, regenerated_identical):
    n = len(X)
    w, h = B[:, 2], B[:, 3]
    x_min, x_max, y_min, y_max = B[:, 0] - w / 2, B[:, 0] + w / 2, B[:, 1] - h / 2, B[:, 1] + h / 2
    margin = SIZE * np.minimum.reduce([x_min, y_min, 1 - x_max, 1 - y_max])
    checks = {
        'array shapes': (X.shape == (n, 1, SIZE, SIZE) and y.shape == (n,) and B.shape == (n, 4),
                         f'X {X.shape}, y {y.shape}, B {B.shape}'),
        'data types': (X.dtype == np.float32 and y.dtype == np.int64 and B.dtype == np.float32,
                       f'X {X.dtype}, y {y.dtype}, B {B.dtype}'),
        'no missing (NaN) or infinite values': (bool(np.isfinite(X).all() and np.isfinite(B).all()),
                                                f'NaN in X {int(np.isnan(X).sum())}, in B {int(np.isnan(B).sum())}; '
                                                f'inf in X {int(np.isinf(X).sum())}, in B {int(np.isinf(B).sum())}'),
        'class labels only 0, 1, 2': (set(np.unique(y).tolist()) <= {0, 1, 2}, f'labels found {sorted(set(y.tolist()))}'),
        'pixel values within [0, 1.2]': (bool(X.min() >= 0 and X.max() <= np.float32(1.2)),
                                         f'min {X.min():.4f}, max {X.max():.4f}'),
        'every box lies inside the image': (bool(((x_min >= 0) & (x_max <= 1) & (y_min >= 0) & (y_max <= 1)).all()),
                                            f'x_min >= {x_min.min():.4f}, x_max <= {x_max.max():.4f}, '
                                            f'y_min >= {y_min.min():.4f}, y_max <= {y_max.max():.4f}'),
        'every box keeps the designed 1-pixel margin': (bool(margin.min() >= 1 - 1e-3),
                                                        f'smallest margin {margin.min():.3f} px'),
        'width equals height (square boxes)': (bool(np.array_equal(w, h)), f'max |w - h| = {np.abs(w - h).max()}'),
        'box size within the designed 10-26 px': (bool(w.min() * SIZE >= 10 - 1e-3 and w.max() * SIZE <= 26 + 1e-3),
                                                  f'{w.min() * SIZE:.2f}-{w.max() * SIZE:.2f} px'),
        'every object has visible pixels': (bool(feats.mask_area_px.min() > 0),
                                            f'smallest object covers {feats.mask_area_px.min()} pixels'),
        'every object pixel lies inside its box': (bool(feats.mask_inside_box.all()),
                                                   f'{int((~feats.mask_inside_box).sum())} violations'),
        'replayed generator is bit-identical': (True, 'checked image by image in replay_and_measure'),
        'regenerating with the same seed gives identical arrays': (regenerated_identical, 'make_shapes called twice'),
    }
    return {k: {'passed': bool(v[0]), 'detail': v[1]} for k, v in checks.items()}


# ------------------------------------------------------------------------------------------------
# 3. Figures
# ------------------------------------------------------------------------------------------------
def draw_box(ax, box, colour, lw=1.6):
    """Draw a (x_centre, y_centre, w, h) box, given as fractions of the image, on an imshow axis.
    imshow puts the centre of pixel (row r, column c) at (c, r), the same convention shapes.py uses."""
    xc, yc, w, h = np.asarray(box, float) * SIZE
    ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, edgecolor=colour, linewidth=lw))


def class_legend(fig, **kw):
    handles = [Line2D([0], [0], color=c, lw=2.2, label=f'{n} (ground-truth box)') for n, c in zip(CLASSES, ps.CLASS_COLOURS)]
    fig.legend(handles=handles, ncol=3, frameon=False, **kw)


def fig_samples(X, df, idx, path):
    fig, axes = plt.subplots(3, 4, figsize=(9.0, 8.9), layout='constrained')
    for ax, i in zip(axes.flat, idx):
        r = df.loc[i]
        im = ax.imshow(X[i, 0], cmap='gray', vmin=0, vmax=1.2, interpolation='nearest')
        draw_box(ax, (r.x_centre, r.y_centre, r.width, r.height), ps.CLASS_COLOURS[r.class_id])
        ps.image_axes(ax)
        ax.set_title(f'#{i}  {r.class_name}', fontsize=9, pad=3)
        ax.set_xlabel(f'box {r.width * SIZE:.1f} × {r.height * SIZE:.1f} px, centre ({r.x_centre_px:.1f}, {r.y_centre_px:.1f})\n'
                      f'contrast {r.contrast:.2f} · clutter beside {r.clutter_near_max:.2f}',
                      fontsize=7, color=ps.INK_2, labelpad=3)
    fig.colorbar(im, ax=axes, shrink=0.5, pad=0.015, label='pixel intensity (a.u.)')
    fig.suptitle(f'Twelve training images (random sample, seed {SAMPLE_SEED}) with ground-truth boxes', fontsize=11)
    class_legend(fig, loc='outside lower center')
    fig.savefig(path); plt.close(fig)


def fig_class_balance(ytr, yte, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True, layout='constrained')
    for ax, (name, y) in zip(axes, [('Training set', ytr), ('Test set', yte)]):
        counts = np.bincount(y, minlength=3)
        pct = 100 * counts / counts.sum()
        bars = ax.bar(range(3), pct, width=0.5, color=ps.CLASS_COLOURS)
        for b, p in zip(bars, pct):            # white labels inside the coloured fills
            ax.text(b.get_x() + b.get_width() / 2, p / 2, f'{p:.1f}%', ha='center', va='center',
                    fontsize=9, color='white', fontweight='semibold')
        ax.set_xticks(range(3), [f'{c}\n(n = {k:,})' for c, k in zip(CLASSES, counts)])
        ps.ref_line(ax, 100 / 3, 'equal share 33.3%', label_pos=0.99)
        ax.set_title(f'{name} (n = {len(y):,} images)')
        ax.set_ylim(0, 40); ax.set_xlim(-0.6, 2.6); ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('share of images (%)')
    fig.savefig(path); plt.close(fig)


def fig_sizes(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5), layout='constrained')
    dash = dict(color=ps.REF, linestyle=(0, (5, 3)), linewidth=1.2)
    ax = axes[0]
    ax.hist(df.size_px, bins=np.arange(10, 26.001, 1), density=True, color=ps.POOLED, edgecolor='white', linewidth=1.0,
            label='training images')
    ax.plot([10, 26], [1 / 16, 1 / 16], **dash, label='design: uniform 10-26 px')
    ax.set(xlabel='object size s = box width = box height (px)', ylabel='density (per px)', title='(a) Object size',
           ylim=(0, 0.105))
    ax.legend(loc='upper center', ncol=2)
    ax = axes[1]
    grid = np.linspace(100, 676, 300)
    ax.hist(df.area_px, bins=np.linspace(100, 676, 25), density=True, color=ps.POOLED, edgecolor='white', linewidth=1.0,
            label='training images')
    ax.plot(grid, 1 / (32 * np.sqrt(grid)), **dash, label='design: area = s², s uniform')
    ax.set(xlabel='bounding-box area s² (px²)', ylabel='density (per px²)', title='(b) Bounding-box area')
    top = ax.secondary_xaxis('top', functions=(lambda a: 100 * a / SIZE ** 2, lambda p: p * SIZE ** 2 / 100))
    top.set_xlabel('% of the image area', color=ps.INK_2)
    ax.legend(loc='upper right')
    ax = axes[2]
    for k in (1, 0, 2):                         # square, circle, triangle: one band each
        sub = df[df.class_id == k]
        ax.scatter(sub.size_px, sub.mask_area_px, s=3, alpha=0.45, color=ps.CLASS_COLOURS[k], linewidths=0,
                   rasterized=True, label=f'{CLASSES[k]}: covers {sub.fill_ratio.mean():.0%} of its box')
    ax.set(xlabel='object size s (px)', ylabel='pixels covered by the shape',
           title='(c) Visible object pixels by class', xlim=(9.5, 26.5), ylim=(0, 720))
    ax.legend(loc='upper left', markerscale=4, handletextpad=0.3)
    fig.savefig(path); plt.close(fig)


def fig_correlation(corr, path):
    fig, ax = plt.subplots(figsize=(5.9, 4.9), layout='constrained')
    im = ax.imshow(corr.values, cmap=ps.DIVERGING, vmin=-1, vmax=1)
    labels = [NICE[v] for v in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha='right'); ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for r in range(len(labels)):
        for c in range(len(labels)):
            v = corr.values[r, c]
            ax.text(c, r, f'{v:+.2f}', ha='center', va='center', fontsize=8.5,
                    color='white' if abs(v) > 0.55 else ps.INK)
    fig.colorbar(im, ax=ax, shrink=0.85, label='Pearson correlation r')
    ax.set_title('Correlation of bounding-box variables (training set, n = 6000)\n'
                 'aspect ratio omitted: it is exactly 1 for every box', fontsize=9.5)
    fig.savefig(path); plt.close(fig)


def fig_centres(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), layout='constrained')
    dash = dict(color=ps.REF, linestyle=(0, (5, 3)), linewidth=1.2)
    ax = axes[0]
    h = ax.hist2d(df.x_centre_px, df.y_centre_px, bins=32, range=[[0, SIZE], [0, SIZE]], cmap=ps.SEQUENTIAL)
    for s in (10, 26):                          # region where centres can fall for the smallest / largest object
        lo, hi = s / 2 + 1, SIZE - s / 2 - 1
        ax.add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, **dash))
        ax.text(lo + 0.6, lo - 0.8, f'possible centres, s = {s} px', fontsize=7, color=ps.INK_2, va='bottom',
                bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))
    ax.set(xlim=(0, SIZE), ylim=(SIZE, 0), xlabel='x-centre (px)', ylabel='y-centre (px, image rows downwards)',
           title='(a) Object centres in the 64 × 64 frame')
    ax.set_aspect('equal'); ax.grid(False)
    fig.colorbar(h[3], ax=ax, shrink=0.9, label='images per 2 × 2 px cell')
    ax = axes[1]
    bins = np.arange(0, SIZE + 0.01, 2)
    ax.hist(df.x_centre_px, bins=bins, density=True, histtype='step', color=ps.POOLED, linewidth=1.8, label='x-centre')
    ax.hist(df.y_centre_px, bins=bins, density=True, histtype='step', color=ps.SECOND, linewidth=1.8, label='y-centre')
    grid = np.linspace(0, SIZE, 400)
    ax.plot(grid, centre_density(grid), **dash, label='design (theory)')
    ax.set(xlabel='centre coordinate (px)', ylabel='density (per px)', title='(b) Centre coordinates: flat middle, sloped edges',
           xlim=(0, SIZE))
    ax.legend(loc='lower center')
    ax = axes[2]
    h2 = ax.hist2d(df.x_centre_px, df.size_px, bins=[32, 16], range=[[0, SIZE], [10, 26]], cmap=ps.SEQUENTIAL)
    s_line = np.linspace(10, 26, 50)
    ax.plot(s_line / 2 + 1, s_line, **dash); ax.plot(SIZE - s_line / 2 - 1, s_line, **dash)
    ax.set(xlabel='x-centre (px);  dashed: allowed range s/2 + 1 ≤ x ≤ 63 − s/2', ylabel='object size s (px)',
           title='(c) Larger objects stay nearer the centre', xlim=(0, SIZE))
    ax.grid(False)
    fig.colorbar(h2[3], ax=ax, shrink=0.9, label='images per cell')
    fig.savefig(path); plt.close(fig)


def fig_pixels(X, masks, df, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), layout='constrained', gridspec_kw={'width_ratios': [1.3, 1, 0.85]})
    img = X[:, 0]
    ax = axes[0]
    bins = np.linspace(0, 1.2, 121)
    bg, _ = np.histogram(img[~masks], bins=bins)
    ob, _ = np.histogram(img[masks], bins=bins)
    ax.stairs(bg, bins, baseline=None, color=ps.SECOND, linewidth=1.6,
              label=f'background pixels ({100 * (~masks).mean():.1f}% of all)')
    ax.stairs(ob, bins, baseline=None, color=ps.POOLED, linewidth=1.6,
              label=f'object pixels ({100 * masks.mean():.1f}% of all)')
    ax.set_yscale('log')
    low = 100 * (img == 0).mean(); high = 100 * (img == np.float32(1.2)).mean()
    ax.annotate(f'spike: {low:.2f}% of pixels clipped to 0', xy=(0.006, bg[0]), xytext=(0.06, 4e6), fontsize=7.5,
                color=ps.INK_2, va='center', arrowprops=dict(arrowstyle='-', color=ps.REF, lw=0.8))
    ax.annotate(f'{high:.4f}% clipped to 1.2', xy=(1.195, max(ob[-1], 1)), xytext=(0.84, 8), fontsize=7.5,
                color=ps.INK_2, va='center', arrowprops=dict(arrowstyle='-', color=ps.REF, lw=0.8))
    ax.set(xlabel='pixel intensity (a.u., range 0-1.2)', ylabel='number of pixels (log scale)',
           title='(a) Pixel intensities, training set', xlim=(0, 1.2), ylim=(0.5, 3e7))
    ax.legend(loc='upper right')
    ax = axes[1]
    ax.hist(df.contrast, bins=np.arange(0.30, 0.951, 0.0125), color=ps.POOLED, edgecolor='white', linewidth=0.6)
    for v in (0.5, 0.8):
        ps.ref_line(ax, v, axis='x')
    ax.text(0.31, 0.97, 'dashed: designed\nbrightness step\n0.5 and 0.8', transform=ax.get_xaxis_transform(),
            ha='left', va='top', fontsize=7.5, color=ps.INK_2)
    ax.set(xlabel='local contrast = mean(object) − mean(surrounding frame)', ylabel='images',
           title='(b) Object contrast per image')
    ax = axes[2]
    im = ax.imshow(img.mean(axis=0), cmap='gray', interpolation='nearest')
    ps.image_axes(ax)
    fig.colorbar(im, ax=ax, shrink=0.9, label='mean intensity (a.u.)')
    ax.set_title('(c) Mean of the 6000 training images')
    fig.savefig(path); plt.close(fig)


def fig_challenging(X, df, selection, path):
    fig, axes = plt.subplots(4, 4, figsize=(8.6, 10.6), layout='constrained')
    for r, (title, idx, caption) in enumerate(selection):
        for c, i in enumerate(idx):
            ax, row = axes[r, c], df.loc[i]
            ax.imshow(X[i, 0], cmap='gray', vmin=0, vmax=1.2, interpolation='nearest')
            draw_box(ax, (row.x_centre, row.y_centre, row.width, row.height), ps.CLASS_COLOURS[row.class_id])
            ps.image_axes(ax)
            ax.set_title(f'#{i}  {row.class_name}', fontsize=8.5, pad=2)
            ax.set_xlabel(caption(row), fontsize=7.2, color=ps.INK_2, labelpad=2)
        axes[r, 0].set_ylabel(title, fontsize=9, color=ps.INK, labelpad=6)
    fig.suptitle('Visually challenging training images, chosen by measured image properties (no model involved)',
                 fontsize=10.5)
    class_legend(fig, loc='outside lower center')
    fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# 4. Main analysis
# ------------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    ps.apply_style()

    # 4.1 data from the original generator, fixed seeds (as in baseline.py)
    Xtr, ytr, Btr = make_shapes(TRAIN_N, seed=TRAIN_SEED)
    Xte, yte, Bte = make_shapes(TEST_N, seed=TEST_SEED)
    regen = {}
    for name, (X, y, B), (n, seed) in [('train', (Xtr, ytr, Btr), (TRAIN_N, TRAIN_SEED)),
                                       ('test', (Xte, yte, Bte), (TEST_N, TEST_SEED))]:
        X2, y2, B2 = make_shapes(n, seed=seed)
        regen[name] = bool(np.array_equal(X, X2) and np.array_equal(y, y2) and np.array_equal(B, B2))
    first12 = make_shapes(12, seed=TRAIN_SEED)[0]
    prefix_property = bool(np.array_equal(first12, Xtr[:12]))   # images are drawn one after another

    # 4.2 hidden per-image quantities (replay) and measurements
    tr, mtr = replay_and_measure(Xtr, ytr, Btr, TRAIN_SEED)
    te, mte = replay_and_measure(Xte, yte, Bte, TEST_SEED)

    # 4.3 difficulty indicators (training set), each a percentile rank where 1.0 = hardest
    tr['difficulty_small'] = tr.size_px.rank(pct=True, ascending=False)
    tr['difficulty_clutter'] = tr.clutter_near_max.rank(pct=True)
    tr['difficulty_contrast'] = tr.contrast.rank(pct=True, ascending=False)
    tr['difficulty_combined'] = tr[['difficulty_small', 'difficulty_clutter', 'difficulty_contrast']].mean(axis=1)

    stats = {'description': 'Statistics of the ECCE4216 Case Study 6 data set, produced by analysis.py',
             'generator': {
                 'file': 'shapes.py (unchanged)', 'sha256': sha256_bytes(open(os.path.join(ROOT, 'shapes.py'), 'rb').read()),
                 'train_call': f'make_shapes({TRAIN_N}, seed={TRAIN_SEED})', 'test_call': f'make_shapes({TEST_N}, seed={TEST_SEED})',
                 'design_read_from_shapes_py': {
                     'class': 'uniform over {0 circle, 1 square, 2 triangle}', 'size_px': 'uniform(10, 26)',
                     'centre_px': 'uniform(s/2 + 1, 63 - s/2) for x and y independently',
                     'background_noise': 'normal(mean 0.15, sd 0.08) per pixel',
                     'clutter': '3 Gaussian blobs, peak 0.15, exp(-d^2/20) i.e. sd sqrt(10) = 3.16 px, centres uniform over the image',
                     'object_brightness_step': 'uniform(0.5, 0.8) added to the object pixels',
                     'clipping': 'np.clip(image, 0, 1.2)',
                     'box_label': '(cx/64, cy/64, s/64, s/64): centre and size as fractions of the image side'},
                 'first_12_of_train_equal_make_shapes_12_seed_0': prefix_property},
             'software': {'python': sys.version.split()[0], 'numpy': version('numpy'), 'pandas': version('pandas'),
                          'matplotlib': version('matplotlib')},
             'fingerprints_sha256': {s: {'X': sha256_bytes(X.tobytes()), 'y': sha256_bytes(y.tobytes()), 'B': sha256_bytes(B.tobytes())}
                                     for s, (X, y, B) in [('train', (Xtr, ytr, Btr)), ('test', (Xte, yte, Bte))]}}

    # 4.4 size, variables, units, value ranges, missing values
    stats['size'] = {s: {'images': len(X), 'X_shape': list(X.shape), 'y_shape': list(y.shape), 'B_shape': list(B.shape),
                         'memory_MB': round((X.nbytes + y.nbytes + B.nbytes) / 1e6, 1)}
                     for s, (X, y, B) in [('train', (Xtr, ytr, Btr)), ('test', (Xte, yte, Bte))]}
    stats['variables'] = [
        {'name': 'X', 'meaning': 'grey-level image', 'dtype': str(Xtr.dtype), 'per_image_shape': [1, SIZE, SIZE],
         'unit': 'dimensionless intensity (arbitrary units, not 0-255)', 'design_range': '[0, 1.2] after clipping',
         'observed_train': [Xtr.min(), Xtr.max()], 'observed_test': [Xte.min(), Xte.max()]},
        {'name': 'y', 'meaning': 'class label', 'dtype': str(ytr.dtype), 'per_image_shape': [],
         'unit': 'nominal category: 0 circle, 1 square, 2 triangle (no order, no distance)', 'design_range': '{0, 1, 2}',
         'observed_train': sorted(set(ytr.tolist())), 'observed_test': sorted(set(yte.tolist()))}]
    for k, (name, meaning, design) in enumerate([('x_centre', 'box centre, horizontal', '[6/64, 58/64] = [0.094, 0.906]'),
                                                 ('y_centre', 'box centre, vertical (rows downwards)', '[0.094, 0.906]'),
                                                 ('width', 'box width', '[10/64, 26/64] = [0.156, 0.406]'),
                                                 ('height', 'box height (always equal to width)', '[0.156, 0.406]')]):
        stats['variables'].append({'name': f'B[:, {k}] {name}', 'meaning': meaning, 'dtype': str(Btr.dtype), 'per_image_shape': [],
                                   'unit': 'fraction of the image side (multiply by 64 for pixels)', 'design_range': design,
                                   'observed_train': [Btr[:, k].min(), Btr[:, k].max()],
                                   'observed_test': [Bte[:, k].min(), Bte[:, k].max()]})
    stats['missing_values'] = {s: {'X_nan': int(np.isnan(X).sum()), 'X_inf': int(np.isinf(X).sum()),
                                   'B_nan': int(np.isnan(B).sum()), 'B_inf': int(np.isinf(B).sum()),
                                   'y_outside_0_1_2': int((~np.isin(y, [0, 1, 2])).sum())}
                               for s, (X, y, B) in [('train', (Xtr, ytr, Btr)), ('test', (Xte, yte, Bte))]}

    # 4.5 class balance (+ chi-square test against equal shares; for 2 degrees of freedom p = exp(-chi2 / 2))
    stats['class_balance'] = {}
    balance_rows = []
    for s, y in [('train', ytr), ('test', yte)]:
        counts = np.bincount(y, minlength=3)
        expected = len(y) / 3
        chi2 = ((counts - expected) ** 2 / expected).sum()
        stats['class_balance'][s] = {'counts': dict(zip(CLASSES, counts)), 'percent': dict(zip(CLASSES, 100 * counts / len(y))),
                                     'chi_square_vs_equal_shares': chi2, 'p_value': np.exp(-chi2 / 2),
                                     'max_to_min_ratio': counts.max() / counts.min()}
        balance_rows += [[s, c, k, round(100 * k / len(y), 2)] for c, k in zip(CLASSES, counts)]
    pd.DataFrame(balance_rows, columns=['split', 'class', 'count', 'percent']).to_csv(os.path.join(OUT, 'class_balance.csv'), index=False)

    # 4.6 pixel intensities
    img = Xtr[:, 0]
    stats['pixel_intensity'] = {
        'train_all_pixels': describe(img), 'train_background_pixels': describe(img[~mtr]),
        'train_object_pixels': describe(img[mtr]), 'test_all_pixels': describe(Xte),
        'train_object_pixel_percent': 100 * mtr.mean(),
        'train_clipped_to_0_percent': 100 * (img == 0).mean(), 'train_clipped_to_1.2_percent': 100 * (img == np.float32(1.2)).mean(),
        'test_clipped_to_0_percent': 100 * (Xte == 0).mean(), 'test_clipped_to_1.2_percent': 100 * (Xte == np.float32(1.2)).mean(),
        'note': 'Background = pixels outside the object mask (includes clutter blobs). The spike at 0 comes from '
                'clipping negative noise values; the object step is added before clipping at 1.2.'}

    # 4.7 bounding-box variables (normalised and in pixels)
    box_cols = ['x_centre', 'y_centre', 'width', 'height', 'area', 'aspect_ratio', 'centre_offset', 'size_px', 'area_px',
                'border_margin_px']
    stats['boxes'] = {s: {c: describe(d[c]) for c in box_cols} for s, d in [('train', tr), ('test', te)]}
    rows = []
    for s, d in [('train', tr), ('test', te)]:
        for c in box_cols:
            q = describe(d[c])
            rows.append([s, c] + [q[k] for k in ['mean', 'std', 'min', 'p05', 'median', 'p95', 'max']])
    pd.DataFrame(rows, columns=['split', 'variable', 'mean', 'std', 'min', 'p05', 'median', 'p95', 'max']).round(5) \
        .to_csv(os.path.join(OUT, 'box_summary.csv'), index=False)
    stats['design_vs_observed_train'] = {
        'size_px_mean': {'design': 18.0, 'observed': tr.size_px.mean()},
        'size_px_std': {'design': 16 / np.sqrt(12), 'observed': tr.size_px.std()},
        'area_px_mean': {'design': (26 ** 3 - 10 ** 3) / (3 * 16), 'observed': tr.area_px.mean()},
        'brightness_step_mean': {'design': 0.65, 'observed': tr.brightness_step.mean()}}

    # 4.8 correlations between numerical box variables (training set)
    pearson, spearman = tr[BOX_VARS].corr(method='pearson'), tr[BOX_VARS].corr(method='spearman')
    pearson.round(4).to_csv(os.path.join(OUT, 'correlation_pearson.csv'))
    spearman.round(4).to_csv(os.path.join(OUT, 'correlation_spearman.csv'))
    stats['correlations'] = {
        'variables': BOX_VARS, 'pearson': pearson.to_dict(), 'spearman': spearman.to_dict(),
        'excluded': {'aspect_ratio': f'constant {tr.aspect_ratio.min():g} for every box (standard deviation 0), '
                                     'so a correlation coefficient is undefined',
                     'class_id': 'nominal category; association measured with eta squared instead (see class_association)'},
        'size_vs_centre_offset_pearson': np.corrcoef(tr.size_px, tr.centre_offset)[0, 1]}

    # 4.9 class versus numeric variables: eta squared, and why Pearson r with a class ID is meaningless
    alt_code = tr.class_name.map({'triangle': 0, 'circle': 1, 'square': 2})   # another, equally arbitrary numbering
    assoc_vars = ['size_px', 'x_centre', 'y_centre', 'mask_area_px', 'fill_ratio', 'contrast', 'clutter_near_max']
    stats['class_association'] = {
        'eta_squared': {v: eta_squared(tr[v], tr.class_id) for v in assoc_vars},
        'pearson_r_with_class_id_coding_shapes_py (circle 0, square 1, triangle 2)':
            {v: np.corrcoef(tr.class_id, tr[v])[0, 1] for v in assoc_vars},
        'pearson_r_with_class_id_recoded (triangle 0, circle 1, square 2)':
            {v: np.corrcoef(alt_code, tr[v])[0, 1] for v in assoc_vars},
        'per_class_means': tr.groupby('class_name')[assoc_vars].mean().to_dict(orient='index')}

    # 4.10 object properties: fill ratio, contrast, clutter, label precision
    size_band = pd.cut(tr.size_px, [10, 14, 18, 22, 26], include_lowest=True).astype(str)
    stats['objects'] = {
        'fill_ratio_by_class': tr.groupby('class_name').fill_ratio.mean().to_dict(),
        'mask_area_px_by_class': tr.groupby('class_name').mask_area_px.describe().to_dict(orient='index'),
        'brightness_step': describe(tr.brightness_step),
        'contrast': describe(tr.contrast), 'contrast_test': describe(te.contrast),
        'contrast_to_noise_ratio': describe(tr.cnr),
        'local_background_sd': describe(tr.local_bg_sd),
        'corr_contrast_vs_brightness_step': np.corrcoef(tr.contrast, tr.brightness_step)[0, 1],
        'iou_label_vs_tight_pixel_box': {'all': describe(tr.iou_label_vs_pixel_box),
                                         'by_class': tr.groupby('class_name').iou_label_vs_pixel_box.mean().to_dict(),
                                         'by_size_band_px': tr.groupby(size_band).iou_label_vs_pixel_box.mean().to_dict(),
                                         'note': 'IoU between the label box and the tightest box made of whole pixels '
                                                 'around the drawn shape; measures how much pixelation blurs the true edges.'}}
    stats['clutter'] = {
        'clutter_near_max': describe(tr.clutter_near_max),
        'percent_images_with_blob_centre_inside_box': 100 * tr.blob_centre_in_box.mean(),
        f'percent_images_with_blob_within_{CONTEXT_PX}px_of_box': 100 * (tr.blobs_near > 0).mean(),
        'nearest_blob_px': describe(tr.nearest_blob_px),
        'clutter_on_object_mean': describe(tr.clutter_on_object_mean),
        'blob_peak_vs_noise_sd': 0.15 / 0.08, 'blob_peak_vs_min_object_step': 0.15 / 0.5}
    stats['positions'] = {
        'border_margin_px': describe(tr.border_margin_px),
        'percent_within_3px_of_border': 100 * (tr.border_margin_px < 3).mean(),
        'centre_offset_by_size_band': tr.groupby(size_band).centre_offset.mean().to_dict()}

    # 4.11 data integrity, duplicates and train/test comparison
    hashes_tr = [hashlib.sha1(x.tobytes()).hexdigest() for x in Xtr]
    hashes_te = [hashlib.sha1(x.tobytes()).hexdigest() for x in Xte]
    stats['integrity_checks'] = {'train': integrity_checks(Xtr, ytr, Btr, tr, regen['train']),
                                 'test': integrity_checks(Xte, yte, Bte, te, regen['test'])}
    stats['duplicates'] = {'duplicate_images_within_train': len(hashes_tr) - len(set(hashes_tr)),
                           'duplicate_images_within_test': len(hashes_te) - len(set(hashes_te)),
                           'images_shared_by_train_and_test': len(set(hashes_tr) & set(hashes_te))}
    critical = 1.358 * np.sqrt((TRAIN_N + TEST_N) / (TRAIN_N * TEST_N))
    stats['train_vs_test'] = {'ks_statistic': {v: ks_statistic(tr[v].values, te[v].values)
                                               for v in ['size_px', 'x_centre', 'y_centre', 'contrast', 'clutter_near_max']},
                              'ks_critical_value_alpha_0.05': critical,
                              'note': 'D below the critical value: no evidence that the test images come from a different '
                                      'distribution. Descriptive check only; nothing is tuned with the test set.'}

    # 4.12 example selections (training set only)
    rng = np.random.default_rng(SAMPLE_SEED)
    sample_idx = np.sort(rng.choice(TRAIN_N, 12, replace=False))

    def top(series, ascending):
        return series.sort_values(ascending=ascending, kind='stable').index[:4].tolist()
    selection = [
        ('Smallest objects', top(tr.size_px, True), lambda r: f'size {r.size_px:.1f} px'),
        ('Most clutter beside\nthe object', top(tr.clutter_near_max, False),
         lambda r: f'clutter {r.clutter_near_max:.2f} (blob {r.nearest_blob_px:.1f} px away)'),
        ('Lowest contrast', top(tr.contrast, True), lambda r: f'contrast {r.contrast:.2f} (CNR {r.cnr:.1f})'),
        ('Hardest on all three\n(combined rank)', top(tr.difficulty_combined, False),
         lambda r: f'{r.size_px:.1f} px · contr. {r.contrast:.2f} · clut. {r.clutter_near_max:.2f}')]
    keep = ['image_index', 'class_name', 'size_px', 'x_centre_px', 'y_centre_px', 'border_margin_px', 'contrast', 'cnr',
            'clutter_near_max', 'nearest_blob_px', 'difficulty_small', 'difficulty_clutter', 'difficulty_contrast',
            'difficulty_combined']
    sel_rows = [tr.loc[sample_idx, keep].assign(figure='fig1_sample_images', group='random sample')]
    for title, idx, _ in selection:
        sel_rows.append(tr.loc[idx, keep].assign(figure='fig7_challenging_examples', group=title.replace('\n', ' ')))
    selected = pd.concat(sel_rows)[['figure', 'group'] + keep].round(4)
    selected.to_csv(os.path.join(OUT, 'selected_examples.csv'), index=False)
    stats['sample_images'] = {'rule': f'np.random.default_rng({SAMPLE_SEED}).choice({TRAIN_N}, 12, replace=False), sorted',
                              'indices': sample_idx.tolist(),
                              'hardest_by_combined_rank': tr.loc[sample_idx].sort_values('difficulty_combined', ascending=False)
                              .image_index.tolist()}
    stats['challenging_examples'] = {
        'definitions': {
            'size': 'object side length s in pixels (small = hard)',
            'clutter_near_max': f'largest clutter-blob intensity in the frame of {CONTEXT_PX} px around the box, '
                                'excluding the object itself (high = a blob touches or overlaps the object outline)',
            'contrast': f'mean intensity of the object pixels minus mean intensity of the {CONTEXT_PX}-px frame around the '
                        'box (low = object stands out less)',
            'combined': 'mean of the three percentile ranks (1.0 = hardest on that indicator)'},
        'rows': {title.replace('\n', ' '): idx for title, idx, _ in selection},
        'share_small_below_12px_percent': 100 * (tr.size_px < 12).mean(),
        'share_contrast_below_0.55_percent': 100 * (tr.contrast < 0.55).mean(),
        'share_clutter_near_above_0.10_percent': 100 * (tr.clutter_near_max > 0.10).mean(),
        # class mix of the hardest 5 % on each indicator (all classes are 33 % of the data):
        'class_percent_in_hardest_5_percent': {
            ind: (tr.loc[tr[ind] >= tr[ind].quantile(0.95), 'class_name'].value_counts(normalize=True) * 100).to_dict()
            for ind in ['difficulty_small', 'difficulty_clutter', 'difficulty_contrast', 'difficulty_combined']},
        'note': 'Triangles fill only half of their box, so their surrounding frame is larger (more chance that a '
                'clutter blob falls in it) and their contrast is averaged over fewer pixels (noisier, more extreme '
                'values). The clutter and contrast indicators therefore flag triangles more often.'}

    # 4.13 per-image table, JSON and figures
    tr.drop(columns=['mask_inside_box']).round(5).to_csv(os.path.join(OUT, 'per_image_features_train.csv'), index=False)
    with open(os.path.join(OUT, 'dataset_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(clean(stats), f, indent=2)
    fig_samples(Xtr, tr, sample_idx, os.path.join(OUT, 'fig1_sample_images.png'))
    fig_class_balance(ytr, yte, os.path.join(OUT, 'fig2_class_balance.png'))
    fig_sizes(tr, os.path.join(OUT, 'fig3_size_area_distributions.png'))
    fig_correlation(pearson, os.path.join(OUT, 'fig4_box_correlation_heatmap.png'))
    fig_centres(tr, os.path.join(OUT, 'fig5_centre_distribution.png'))
    fig_pixels(Xtr, mtr, tr, os.path.join(OUT, 'fig6_pixel_intensity.png'))
    fig_challenging(Xtr, tr, selection, os.path.join(OUT, 'fig7_challenging_examples.png'))

    # 4.14 console summary
    failed = [f'{s}: {k}' for s, checks in stats['integrity_checks'].items() for k, v in checks.items() if not v['passed']]
    print(f'train {Xtr.shape}, test {Xte.shape}; integrity checks failed: {failed or "none"}')
    print('class counts train', np.bincount(ytr).tolist(), 'test', np.bincount(yte).tolist())
    print(f'size px: mean {tr.size_px.mean():.2f}, sd {tr.size_px.std():.2f}; contrast median {tr.contrast.median():.3f}; '
          f'object pixels {100 * mtr.mean():.2f}%')
    print(f'sample indices {sample_idx.tolist()}')
    print(f'outputs written to {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()
