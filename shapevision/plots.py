"""Figure helpers shared by the phase reports (style from plot_style.py: 300 dpi, quiet axes).

Colour rules: a configuration keeps the same colour in every figure (colour follows the entity);
the reference configuration is drawn in neutral grey; reference values are dashed grey lines.
Categorical colours follow the validated order of the charting guidelines used in Phase 1.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import plot_style as ps                     # noqa: E402  (Phase 1 style: fonts, grid, 300 dpi)
import matplotlib.pyplot as plt             # noqa: E402

CATEGORICAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
NEUTRAL = '#666666'
SIZE_BINS = [10, 14, 18, 22, 26]            # object size in pixels


def apply_style():
    ps.apply_style()


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=ps.DPI)
    plt.close(fig)
    return path


def draw_box(ax, box, colour, ls='-', lw=1.4, size=64):
    """Draw a (xc, yc, w, h) box (fractions of the image) on an imshow axis. imshow centres pixel (row r,
    column c) at (c, r), the convention of shapes.py, so no half-pixel offset is applied. (Before Phase 5 an
    offset of -0.5 px shifted both boxes up-left in the example figures; metrics were never affected.)"""
    xc, yc, w, h = np.asarray(box) * size
    ax.add_patch(plt.Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, ec=colour, lw=lw, ls=ls))


def ecdf(values):
    v = np.sort(np.asarray(values))
    return v, np.arange(1, len(v) + 1) / len(v)
