"""Shared figure style for the ECCE4216 Case Study 6 scripts (report-ready PNG figures).

Colour choices (checked with a colour-vision-deficiency palette validator, all-pairs mode):
  * the three CLASS colours (blue, orange, aqua) are used for circle, square, triangle in every figure;
  * two NON-CLASS colours (violet, green) are used for data that are not split by class;
  * reference lines (theory, thresholds) are dashed and drawn in the secondary text colour.
Every series is also named in a legend or label, so colour is never the only cue.
"""
import matplotlib

matplotlib.use('Agg')                      # write image files only (no window is opened)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK_2 = '#191919', '#666666'           # primary / secondary text
GRID, AXIS = '#e7e7e7', '#c2c2c2'           # hairline grid and axis colours
CLASS_COLOURS = ['#257de0', '#f47230', '#00b894']   # circle, square, triangle (same order as shapes.CLASSES)
POOLED, SECOND = '#6a4ce2', '#008a17'       # non-class series: all objects pooled / a second series
REF = INK_2                                 # colour of dashed reference lines
DPI = 300                                   # resolution of every saved figure

# Sequential (magnitude, e.g. counts): one hue, light -> dark.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    'seq_blue', ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
# Diverging (sign, e.g. correlation -1..+1): blue <-> red with a neutral grey midpoint.
DIVERGING = LinearSegmentedColormap.from_list(
    'div_blue_red', ['#0f4a96', '#6aabf1', '#efefef', '#f08a8a', '#b3191a'])


def apply_style():
    """Quiet axes, hairline grid, readable sans-serif text."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Segoe UI', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'text.color': INK, 'axes.titlecolor': INK, 'axes.labelcolor': INK_2,
        'xtick.color': INK_2, 'ytick.color': INK_2,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
        'axes.axisbelow': True, 'legend.frameon': False,
        'lines.linewidth': 1.8, 'lines.solid_capstyle': 'round',
        'figure.dpi': 100, 'savefig.dpi': DPI, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
    })


def ref_line(ax, value, label=None, axis='y', label_pos=0.98, va='bottom', ha='right', fontsize=7.5):
    """Dashed reference line (threshold, theory, design limit) with its name next to it."""
    if axis == 'y':
        ax.axhline(value, color=REF, linestyle=(0, (5, 3)), linewidth=1.1, zorder=1.5)
        if label:   # placed 3 points above (or below) the line so the dashes do not cross the text
            ax.annotate(label, xy=(label_pos, value), xycoords=ax.get_yaxis_transform(),
                        xytext=(0, 3 if va == 'bottom' else -3), textcoords='offset points',
                        ha=ha, va=va, fontsize=fontsize, color=INK_2)
    else:
        ax.axvline(value, color=REF, linestyle=(0, (5, 3)), linewidth=1.1, zorder=1.5)
        if label:
            ax.annotate(label, xy=(value, label_pos), xycoords=ax.get_xaxis_transform(),
                        xytext=(-3 if ha == 'right' else 3, 0), textcoords='offset points',
                        ha=ha, va=va, fontsize=fontsize, color=INK_2, rotation=90)


def image_axes(ax):
    """Remove ticks and grid from an axis that shows an image."""
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color(AXIS); spine.set_linewidth(0.6)
