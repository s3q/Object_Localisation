"""Shared helpers for the ShapeVision AI dashboard: data loading, the model registry, colours, figures.

Everything shown comes from two places:
- dashboard/data/: recorded results compiled by tools/build_app_data.py;
- the ONNX models, run live by the shapevision_ai engine (numpy + ONNX Runtime).
No PyTorch, no network.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shapevision_ai import synthetic                                          # noqa: E402
from shapevision_ai.engine import CLASSES, ModelError, Registry, corners_px   # noqa: E402
from shapevision_ai.render import annotate                                    # noqa: E402

DATA = os.path.join(ROOT, 'dashboard', 'data')

# ------------------------------------------------------------------------------------------------
# Colours. Categorical hues come from the validated charting palette (light and dark steps); a model
# keeps its colour on every page. Boxes on images: true = green dashed, predicted = blue solid.
# ------------------------------------------------------------------------------------------------
PALETTE = {'light': {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'yellow': '#f2a600',
                     'magenta': '#ee7fac', 'green': '#008a17', 'violet': '#6a4ce2', 'red': '#ec4647',
                     'neutral': '#666666', 'context': '#b8b8b8'},
           'dark': {'blue': '#338ced', 'orange': '#e76624', 'aqua': '#00a888', 'yellow': '#d28e05',
                    'magenta': '#e24d8b', 'green': '#0aac23', 'violet': '#9887ef', 'red': '#eb6263',
                    'neutral': '#a3a3a3', 'context': '#5c5c5c'}}
MODEL_HUE = {'recommended': 'blue', 'combined_c': 'orange', 'teacher': 'aqua', 'recommended_int8': 'violet',
             'baseline': 'neutral'}
CLASS_HUE = {'circle': 'blue', 'square': 'orange', 'triangle': 'aqua'}
TRUE_BOX, PRED_BOX = '#22c55e', '#3b82f6'
# Heat maps are drawn on top of the image: no weight = transparent. (Not a named scale: Streamlit's theme replaces the
# near-black first colour of 'Inferno', #000004, with one of its own colours.)
HEAT_SCALE = [[0, 'rgba(244,114,48,0)'], [0.04, 'rgba(244,114,48,0.30)'], [0.5, 'rgba(246,140,50,0.78)'], [1, 'rgba(255,224,92,0.95)']]
MODEL_ORDER = ['recommended', 'teacher', 'combined_c', 'baseline', 'recommended_int8']
SHORT = {'recommended': 'Recommended (44k)', 'recommended_int8': 'Recommended INT8', 'teacher': 'Teacher D (597k)',
         'combined_c': 'C (548k)', 'baseline': 'Baseline (549k)'}
CONFIG_OF = {'recommended': 'p4_s50_long', 'recommended_int8': 'p4_s50_long', 'teacher': 'p3_d',
             'combined_c': 'p3_comb', 'baseline': 'p2_baseline'}


def theme():
    try:
        t = st.context.theme.type
        return t if t in ('light', 'dark') else 'light'
    except Exception:                                                  # noqa: BLE001  (older Streamlit)
        return 'light'


def colour(hue):
    return PALETTE[theme()][hue]


def model_colour(name):
    return colour(MODEL_HUE.get(name, 'neutral'))


def class_colour(name):
    return colour(CLASS_HUE[name])


# ------------------------------------------------------------------------------------------------
# Data and models
# ------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def csv(rel):
    return pd.read_csv(os.path.join(DATA, *rel.split('/')))


@st.cache_data(show_spinner=False)
def js(rel):
    with open(os.path.join(DATA, *rel.split('/')), encoding='utf-8') as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def npz(rel):
    z = np.load(os.path.join(DATA, *rel.split('/')))
    return {k: z[k] for k in z.files}


def data_ok():
    return os.path.isfile(os.path.join(DATA, 'summary.json'))


@st.cache_resource(show_spinner=False)
def registry():
    return Registry()


@st.cache_data(ttl=60, show_spinner=False)
def model_status():
    """{name: 'ok' | 'missing' | 'altered (...)' }; the registry itself may be missing."""
    try:
        reg = registry()
    except ModelError as e:
        return {'__registry__': str(e)}
    return {n: reg.status(n) for n in reg.models}


def available_models():
    s = model_status()
    return [n for n in MODEL_ORDER if s.get(n) == 'ok']


@st.cache_resource(show_spinner=False)
def _warm(name, _sha):
    """One throw-away prediction, so that the first timing a user sees is not the start-up cost of ONNX Runtime."""
    e = registry().engine(name)
    e.predict(np.full((64, 64), 0.15, np.float32))
    return True


def engine(name):
    e = registry().engine(name)
    _warm(name, registry().models[name].get('sha256'))
    return e


def model_label(name):
    try:
        return registry().models[name]['label']
    except Exception:                                                  # noqa: BLE001
        return name


@st.cache_resource(show_spinner='Regenerating the 6000 training images (make_shapes(6000, seed=0))...')
def training_images():
    """The training pool, regenerated with the exact generator replica; kept as uint8 to save memory."""
    X, y, B = np.empty((6000, 64, 64), np.uint8), np.empty(6000, np.int64), np.empty((6000, 4), np.float32)
    for i, s in enumerate(synthetic.iter_scenes(6000, 0, allow_reserved=True)):
        X[i], y[i], B[i] = np.round(s.image / 1.2 * 255), s.label, s.box
    return X, y, B


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------
def box_trace(box, name, colour_, dash, show_legend=True, width=2.5):
    x0, y0, x1, y1 = corners_px(box)
    return go.Scatter(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], mode='lines', name=name,
                      line=dict(color=colour_, width=width, dash=dash), showlegend=show_legend,
                      hovertemplate=f'{name}<br>x {x0:.1f} to {x1:.1f} px<br>y {y0:.1f} to {y1:.1f} px<extra></extra>')


def image_figure(img, pred_box=None, true_box=None, title=None, height=360, heat=None, legend=True, centre=None):
    """A 64 x 64 image (generator scale) with the true box (green, dashed) and the predicted box (blue, solid).
    Pixel (row r, column c) is centred at (c, r), as in shapes.py."""
    img = np.asarray(img, np.float32).reshape(64, 64)
    fig = go.Figure(go.Heatmap(z=img, colorscale='gray', zmin=0, zmax=1.2, showscale=False,
                               hovertemplate='x %{x}, y %{y}<br>value %{z:.2f}<extra></extra>'))
    if heat is not None:
        fig.add_trace(go.Heatmap(z=heat, x0=1.5, dx=4, y0=1.5, dy=4, colorscale=HEAT_SCALE, zmin=0,
                                 showscale=False, hovertemplate='heat-map weight %{z:.3f}<extra></extra>'))
    if true_box is not None:
        fig.add_trace(box_trace(true_box, 'true box', TRUE_BOX, 'dash', legend))
    if pred_box is not None:
        fig.add_trace(box_trace(pred_box, 'predicted box', PRED_BOX, 'solid', legend))
    if centre is not None:
        fig.add_trace(go.Scatter(x=[centre[0]], y=[centre[1]], mode='markers', name='predicted centre',
                                 marker=dict(symbol='x', size=10, color=PRED_BOX, line=dict(width=1, color='white'))))
    fig.update_xaxes(range=[-0.5, 63.5], showgrid=False, zeroline=False, visible=False, constrain='domain')
    fig.update_yaxes(range=[63.5, -0.5], showgrid=False, zeroline=False, visible=False, scaleanchor='x', constrain='domain')
    fig.update_layout(height=height, margin=dict(l=4, r=4, t=36 if title else 6, b=4), title=title,
                      legend=dict(orientation='h', yanchor='top', y=-0.02, x=0), dragmode=False)
    return fig


def tidy(fig, height, title=None, legend_rows=1, x=None, y=None, **layout):
    """Same margins on every chart, and the legend always below the axis title (legend_rows=0: no legend)."""
    top, axis, row = (44 if title else 18), (54 if x else 32), 24
    bottom = axis + row * legend_rows
    inner = max(height - top - bottom, 60)
    fig.update_layout(height=height, title=title, margin=dict(t=top, b=bottom, l=10, r=14), showlegend=legend_rows > 0,
                      legend=dict(orientation='h', yanchor='top', y=-axis / inner, x=0), **layout)
    if x:
        fig.update_xaxes(title=x)
    if y:
        fig.update_yaxes(title=y)
    return fig


def plot(fig, key=None, alt=None, target=None, bar=True):
    """Draw a Plotly figure at full column width. alt = text alternative for screen readers."""
    (target or st).plotly_chart(fig, key=key, alt=alt, config={'displaylogo': False, 'displayModeBar': None if bar else False,
                                                               'modeBarButtonsToRemove': ['lasso2d', 'select2d']})


# Every number and figure carries the kind of evidence it is, with the same words and colours on every page.
EVIDENCE = {
    'val': ('Validation split (1000 held-out training images): used for decisions', 'orange', ':material/rule:'),
    'test3': ('Test set, mean of 3 retrains: the recipe', 'green', ':material/verified:'),
    'testfile': ('Test set, one packaged file (seed 0)', 'blue', ':material/deployed_code:'),
    'bench': ('Recorded benchmark: Ryzen 5 7600X, 1 thread', 'gray', ':material/speed:'),
    'live': ('Live output of the ONNX model', 'violet', ':material/bolt:'),
    'demo': ('Generated demo scenes, not the test set', 'gray', ':material/casino:'),
    'diagram': ('Schematic diagram, drawn from the model configuration', 'gray', ':material/schema:'),
    'derived': ('From saved predictions; no decision used it', 'gray', ':material/calculate:'),
    'exploratory': ('Exploratory: no decision was based on this', 'yellow', ':material/explore:'),
}


def evidence(*kinds):
    """A row of badges that says where the numbers below come from."""
    with st.container(horizontal=True, gap='small'):
        for k in kinds:
            text, col, icon = EVIDENCE[k]
            st.badge(text, color=col, icon=icon)


def thumbnail(target, img, pred_box=None, true_box=None, caption=None, alt=None):
    """Small still image with its boxes (same colours as image_figure); far lighter than a chart per image."""
    target.image(annotate(np.asarray(img, np.float32).reshape(64, 64), pred_box, true_box, scale=5, width=5), caption=caption, width='stretch',
                 alt=alt or caption)


def synthetic_note():
    st.caption(':material/info: Generated scenes come from an exact replica of the course generator with new seeds. '
               'They are demonstrations, not the test set; test results are in the Model comparison page.')


def page_header(title, intro):
    st.title(title)
    st.markdown(intro)


def require_data():
    if not data_ok():
        st.error('The compiled results (dashboard/data) are missing. Run `python tools/build_app_data.py` in the '
                 'research environment, or reinstall the package.')
        st.stop()


def fmt_pct(v, digits=1):
    return f'{100 * v:.{digits}f} %'
