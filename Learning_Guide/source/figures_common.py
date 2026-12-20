"""Shared style and helpers of the guide's figures. Run the figure scripts with the project environment (.venv).

Only frozen checkpoints, recorded results, the 6,000 training images and newly generated scenes (seed 2026 and above) are
used. The test images (generator seed 1) are never generated here.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GUIDE = os.path.dirname(HERE)
ROOT = os.path.dirname(GUIDE)
FIG = os.path.join(GUIDE, 'figures')
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.makedirs(FIG, exist_ok=True)

import matplotlib                                                        # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
import pandas as pd                                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                    # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle    # noqa: E402

INK, INK2, GRID, AXIS = '#1a1a1a', '#5a6169', '#e7e9ec', '#b9c0c7'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = '#257de0', '#f47230', '#00a383', '#d99100', '#d9558f', '#1b7f4b', '#6a4ce2', '#d23b3c'
GREY, NAVY, TEAL = '#6b7280', '#12436d', '#1f6f78'
CLASS = [BLUE, ORANGE, AQUA]                                             # circle, square, triangle
MODEL = {'p2_baseline': GREY, 'p2_epochs30': VIOLET, 'p3_comb': ORANGE, 'p3_d': AQUA, 'p4_s50': '#7db4f0', 'p4_s50_long': BLUE}
TRUE, PRED = '#22c55e', '#3b82f6'                                        # true box dashed green, predicted box solid blue
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#0f4a96', '#6aabf1', '#f4f4f4', '#f08a8a', '#b3191a'])
HEAT = LinearSegmentedColormap.from_list('heat', ['#ffffff', '#fde3cf', '#f9b98c', '#f47230', '#b8430c'])

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Calibri', 'Segoe UI', 'DejaVu Sans'], 'font.size': 10, 'axes.titlesize': 10.5, 'axes.labelsize': 10,
    'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'text.color': INK, 'axes.titlecolor': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'legend.frameon': False, 'lines.linewidth': 1.8, 'lines.solid_capstyle': 'round', 'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.04, 'savefig.facecolor': 'white', 'mathtext.fontset': 'stixsans', 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'figure.constrained_layout.use': True})

DATA = os.path.join(HERE, 'data')


def attempts():
    return pd.read_csv(os.path.join(DATA, 'attempts.csv')).set_index('experiment')


def runs_table():
    return pd.read_csv(os.path.join(DATA, 'runs.csv'))


def epochs(split='dev'):
    e = pd.read_csv(os.path.join(DATA, 'epochs.csv'))
    return e[e.split == split]


def curve(e, name, col, seeds=None):
    t = e[e.experiment == name]
    if seeds is not None:
        t = t[t.seed.isin(seeds)]
    return t.pivot_table(index='epoch', columns='seed', values=col)


def save(fig, name, vector=True):
    """PNG at 300 dpi, plus SVG for line art (Word shows the SVG and keeps the PNG as fallback)."""
    if hasattr(fig, '_diagram'):
        crop(fig, fig._diagram)
    fig.savefig(os.path.join(FIG, name + '.png'))
    svg = os.path.join(FIG, name + '.svg')
    if vector:
        fig.savefig(svg)
    elif os.path.exists(svg):
        os.remove(svg)
    plt.close(fig)
    print('  ', name)


def canvas(w, h, xlim=None, ylim=None):
    """An empty drawing area in centimetre-like units (for diagrams)."""
    fig, ax = plt.subplots(figsize=(w / 2.54, h / 2.54))
    ax.set_xlim(*(xlim or (0, w)))
    ax.set_ylim(*(ylim or (0, h)))
    ax.axis('off')
    ax.set_aspect('equal')
    fig._diagram = ax                                                     # save() crops it to its content
    return fig, ax


def crop(fig, ax, pad=0.08):
    """Shrink a diagram to the extent of its boxes, lines and texts (in data units = centimetres)."""
    fig.set_layout_engine('none')
    ax.set_position([0, 0, 1, 1])
    for _ in range(2):
        fig.canvas.draw()
        r, inv = fig.canvas.get_renderer(), ax.transData.inverted()
        b = [a.get_window_extent(r) for a in list(ax.patches) + list(ax.lines) + list(ax.texts) if a.get_visible()]
        (x0, y0), (x1, y1) = inv.transform((min(q.x0 for q in b), min(q.y0 for q in b))), inv.transform((max(q.x1 for q in b), max(q.y1 for q in b)))
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y0 - pad, y1 + pad)
        fig.set_size_inches((x1 - x0 + 2 * pad) / 2.54, (y1 - y0 + 2 * pad) / 2.54)


def box(ax, x, y, w, h, text='', fc='#eaf1f8', ec=NAVY, size=9, colour=INK, bold=False, lw=1.0, r=0.12, va='center', ls='-', align='center', z=2):
    """Rounded box with its lower left corner at (x, y)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        tx = {'center': x + w / 2, 'left': x + 0.15}[align]
        ax.text(tx, y + h / 2 if va == 'center' else y + h - 0.12, text, ha=align, va=va, fontsize=size, color=colour, fontweight='bold' if bold else 'normal', zorder=z + 1, linespacing=1.25)


def arrow(ax, a, b, colour=INK2, lw=1.2, style='-|>', ls='-', rad=0.0, size=9, z=3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=size, color=colour, lw=lw, ls=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0, zorder=z))


def label(ax, x, y, text, size=9, colour=INK, ha='center', va='center', bold=False, italic=False, rot=0, z=5):
    ax.text(x, y, text, fontsize=size, color=colour, ha=ha, va=va, fontweight='bold' if bold else 'normal', fontstyle='italic' if italic else 'normal', rotation=rot, zorder=z, linespacing=1.25)


def show(ax, img, title=None, vmax=1.2, cmap='gray', extent=None):
    """A 64 x 64 image: pixel (row r, column c) has its centre at (c, r), the convention of shapes.py."""
    im = ax.imshow(np.asarray(img).reshape(np.asarray(img).shape[-2:]), cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(AXIS)
    if title:
        ax.set_title(title, fontsize=9.5, fontweight='normal')
    return im


def draw(ax, b, colour=TRUE, ls=(0, (4, 2)), lw=1.8, size=64):
    xc, yc, w, h = np.asarray(b, float) * size
    ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, ec=colour, lw=lw, ls=ls, zorder=4))


def scenes(n, seed=2026):
    """New generated scenes (never the test set: seed 1 is refused)."""
    from shapes import make_shapes
    assert seed not in (0, 1), 'seeds 0 and 1 are the training and test sets'
    return make_shapes(n, seed=seed)


def load(name, split='full', seed=0):
    from shapevision.models import load_model
    return load_model(os.path.join(ROOT, 'outputs', 'experiments', 'runs', name, f'{split}_s{seed}', 'model.pt'))[0]
