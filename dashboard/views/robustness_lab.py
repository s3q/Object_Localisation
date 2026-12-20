"""Page 8: exploratory stress tests. New scenes are generated with one property changed; the packaged models run live.

Nothing here uses the test set, and nothing here influenced a decision. Levels outside the generator's own range show
how the models behave on data they were never trained for.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common
from shapevision_ai import synthetic
from shapevision_ai.engine import ModelError

common.require_data()
common.page_header('Robustness lab', 'What happens when the images are noisier, fainter, smaller or more cluttered than in training? '
                   'The lab generates **new scenes** with one property changed at a time and runs the packaged models on them.')
common.evidence('exploratory', 'demo', 'live')

# factor -> label, unit, levels, range used by the generator, control name
FACTORS = {
    'noise_sd': ('Background noise', 'noise SD', [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30], (0.08, 0.08)),
    'contrast': ('Object contrast', 'brightness added to the object', [0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00], (0.5, 0.8)),
    'size': ('Object size', 'side length (px)', [6, 8, 10, 14, 18, 22, 26, 30, 36, 42], (10, 26)),
    'clutter': ('Clutter brightness', 'times the training brightness', [0, 1, 2, 3, 4, 5, 6], (1, 1)),
    'n_blobs': ('Number of clutter blobs', 'blobs per image', [0, 3, 6, 10, 15, 20], (3, 3)),
    'margin': ('Distance to the left image edge', 'gap between box and edge (px), 18-px objects', [1, 2, 3, 5, 8, 12, 18, 22], (1, 44)),
}
HELP = {'noise_sd': 'The same noise pattern, rescaled.', 'contrast': 'Training objects are 0.5-0.8 brighter than the background.',
        'size': 'Training objects are 10-26 px.', 'clutter': 'Training: peak brightness 0.15 per blob.',
        'n_blobs': 'Training: always 3 blobs.', 'margin': 'Every level occurs in training; this checks for edge effects.'}


def controls(factor, level):
    if factor == 'margin':                                                    # box at `level` px from the left edge, size fixed
        return synthetic.SceneControls(size=18.0, cx=9.0 + level)
    return synthetic.SceneControls(**{factor: int(level) if factor == 'n_blobs' else float(level)})


@st.cache_data(show_spinner=False, max_entries=24)
def sweep(factor, models, n, seed):
    """Metrics per level and model, plus one example scene per level. The same seed is used at every level, so only the
    chosen property changes between levels."""
    rows, examples = [], []
    for level in FACTORS[factor][2]:
        X, y, B, _ = synthetic.make_batch(n, seed, controls(factor, level))
        for m in models:
            s = common.engine(m).predict(X, y, B).summary()
            rows.append({'level': level, 'model': m, 'accuracy': s['accuracy'], 'mean_IoU': s['mean_IoU'],
                         'IoU_ge_0.5': s['IoU_ge_0.5'], 'IoU_ge_0.75': s['IoU_ge_0.75']})
        examples.append((level, X[0, 0], B[0], int(y[0])))
    return pd.DataFrame(rows), examples


available = common.available_models()
if not available:
    st.error('No model can be loaded (see the sidebar). Restore the files in models/ from the package.')
    st.stop()

with st.form('rob_form', border=True):
    c = st.columns([1.4, 2, 1, 1], vertical_alignment='bottom')
    factor = c[0].selectbox('Property to change', list(FACTORS), format_func=lambda f: FACTORS[f][0], key='rob_factor')
    models = c[1].multiselect('Models', available, default=[m for m in ('recommended', 'teacher', 'baseline') if m in available],
                              format_func=lambda m: common.SHORT[m], key='rob_models', max_selections=5)
    n = c[2].select_slider('Scenes per level', [50, 100, 200, 400, 800], value=200, key='rob_n')
    seed = c[3].number_input('Seed', 10_000, 2**31 - 1, 10_000, key='rob_seed', help='Seeds below 10,000 are kept for other pages; '
                             '0 and 1 are the training and test streams')
    st.form_submit_button('Run the stress test', type='primary', icon=':material/play_arrow:')

if not models:
    st.info('Choose at least one model.', icon=':material/info:')
    st.stop()

label, unit, levels, (lo, hi) = FACTORS[factor]
try:
    with st.spinner(f'Generating {n * len(levels):,} scenes and running {len(models)} model(s)...'):
        df, examples = sweep(factor, tuple(models), int(n), int(seed))
except ModelError as e:
    st.error(str(e))
    st.stop()

cols = st.columns(3)
for col, (key, title) in zip(cols, [('mean_IoU', 'Mean IoU'), ('IoU_ge_0.75', 'Share with IoU ≥ 0.75'), ('accuracy', 'Class accuracy')]):
    fig = go.Figure()
    if hi > lo:
        fig.add_vrect(x0=lo, x1=min(hi, max(levels)), fillcolor=common.colour('green'), opacity=0.10, line_width=0)
    else:
        fig.add_vline(x=lo, line=dict(color=common.colour('green'), width=2, dash='dot'))
    for m in models:
        d = df[df.model == m]
        fig.add_trace(go.Scatter(x=d.level, y=d[key], mode='lines+markers', name=common.SHORT[m],
                                 line=dict(color=common.model_colour(m), width=2.5), marker=dict(size=7),
                                 hovertemplate=f'{common.SHORT[m]}<br>{unit}: %{{x}}<br>{title}: %{{y:.3f}}<extra></extra>'))
    common.tidy(fig, 340, title, legend_rows=len(models) if len(models) > 1 else 0, x=unit, yaxis_range=[0, 1.03])
    common.plot(fig, key=f'rob_{key}', target=col, alt=f'{title} against {label.lower()} for {len(models)} models on generated scenes.')
st.caption(f"Green {'band' if hi > lo else 'dotted line'}: the {'range' if hi > lo else 'value'} used in training. {HELP[factor]} Each point "
           f'uses {n} generated scenes (seed {seed}). The random draws are the same at every level, so only the chosen property changes.')

# plain-language reading of the result, computed from the numbers shown
ref = [v for v in levels if lo <= v <= hi] or [min(levels, key=lambda v: abs(v - lo))]
first = models[0]
d = df[df.model == first].set_index('level')
inside = d.loc[ref, 'mean_IoU'].mean()
worst = d['mean_IoU'].idxmin()
limit = [v for v in levels if not lo <= v <= hi and d.loc[v, 'mean_IoU'] < inside - 0.05]
st.markdown(f"**{common.SHORT[first]}**: mean IoU {inside:.3f} at training conditions; lowest {d.loc[worst, 'mean_IoU']:.3f} at {unit} = {worst:g}. "
            + (f"It loses more than 0.05 at {', '.join(f'{v:g}' for v in limit)}." if limit else 'No level costs more than 0.05 mean IoU.'))

rec = common.csv('robustness_summary.csv')
if factor in set(rec.factor):
    with st.expander('Is this typical? Recorded check with 3 retrains of each recipe (1000 scenes per level)'):
        st.markdown('The live test above uses the one packaged file of each model (seed 0). Retrains of the same recipe can behave differently '
                    'outside the training range, so this recorded check averages three retrains; bars show ± 1 SD.')
        cs = st.columns(2)
        for col, (key, title) in zip(cs, [('mean_IoU', 'Mean IoU, 3 retrains'), ('accuracy', 'Class accuracy, 3 retrains')]):
            fig = go.Figure()
            if hi > lo:
                fig.add_vrect(x0=lo, x1=min(hi, rec[rec.factor == factor].level.max()), fillcolor=common.colour('green'), opacity=0.10, line_width=0)
            else:
                fig.add_vline(x=lo, line=dict(color=common.colour('green'), width=2, dash='dot'))
            for m in ('recommended', 'teacher', 'combined_c', 'baseline'):
                d = rec[(rec.factor == factor) & (rec.config == common.CONFIG_OF[m])]
                fig.add_trace(go.Scatter(x=d.level, y=d[f'{key}_mean'], mode='lines+markers', name=common.SHORT[m],
                                         error_y=dict(type='data', array=d[f'{key}_sd'], thickness=1.2, width=3),
                                         line=dict(color=common.model_colour(m), width=2.5), marker=dict(size=7),
                                         hovertemplate=f'{common.SHORT[m]}<br>{unit}: %{{x}}<br>%{{y:.3f}}<extra></extra>'))
            common.tidy(fig, 360, title, legend_rows=2, x=unit, yaxis_range=[0, 1.05])
            common.plot(fig, key=f'rec_{key}', target=col, alt=f'{title} against {label.lower()} for four models')
        st.markdown('Compression is not the main cause of the weakness against noise: C has 12 times more parameters, the same shallow trunk and the '
                    'same weakness. The teacher has two convolutions per block and copes better. Details: Research → Documents → Robustness check.')

st.subheader('One scene at every level')
m0 = st.selectbox('Predictions of', models, format_func=lambda m: common.SHORT[m], key='rob_example')
per_row = 5
for i in range(0, len(examples), per_row):
    cs = st.columns(per_row)
    for c_, (level, img, box, y) in zip(cs, examples[i:i + per_row]):
        p = common.engine(m0).predict(img, [y], box[None])
        r = p.row(0)
        common.thumbnail(c_, img, p.boxes[0], box, caption=f"{level:g} · {r['class']}{'' if r['correct'] else ' (wrong)'} · IoU {r['iou']:.2f}",
                         alt=f"Scene at {unit} {level:g}: predicted {r['class']}, IoU {r['iou']:.2f}")
st.caption('Green dashed: true box. Blue: prediction.')

with st.expander('All numbers'):
    t = df.assign(model=[common.SHORT[m] for m in df.model]).rename(columns={'level': unit})
    st.dataframe(t, hide_index=True, column_config={k: st.column_config.NumberColumn(format='%.4f')
                                                    for k in ('accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75')})
    st.download_button('Download CSV', t.to_csv(index=False), f'robustness_{factor}_seed{seed}.csv', icon=':material/download:')
st.info('These are demonstrations, not results of the study. The models were trained for one generator setting; a drop outside the green '
        'range shows the limit of the training data, not a defect found by the evaluation. Making the models robust would need training '
        'data that covers these conditions.', icon=':material/info:')
