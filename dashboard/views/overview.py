"""Page 1: what the app does (with a live prediction), the headline results and how to read them."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common
from shapevision_ai import synthetic
from shapevision_ai.engine import ModelError

common.require_data()
s = common.js('summary.json')
rec, rs, base = s['recommended_deployed'], s['recommended_three_seeds'], s['baseline_controlled']
fc = common.csv('final/final_comparison.csv')


def another():
    st.session_state['home_seed'] = int(np.random.default_rng().integers(2, 1_000_000))


# ------------------------------------------------------------------------------------------------ what it does
left, right = st.columns([1.55, 1], gap='large', vertical_alignment='center')
with left:
    common.page_header('ShapeVision AI', 'A small convolutional network that finds **one object** in a 64 × 64 greyscale image, names it '
                       '(**circle, square or triangle**) and draws its **bounding box**. Built for ECCE4216 Case Study 6: reproduce a '
                       'baseline, improve it under fair rules, then compress it until it runs offline in a fraction of a millisecond.')
    a, b = st.columns(2), st.columns(2)
    a[0].metric('Test mean IoU', f"{rs['mean_IoU']:.3f}", f"{rs['mean_IoU'] - base['mean_IoU']:+.3f} vs baseline", border=True,
                help='Recommended model: mean over three retrains (seeds 0-2), evaluated once on the 1000 test images. The baseline is '
                     f"{base['mean_IoU']:.3f}, also a three-seed mean.")
    a[1].metric('Parameters', f"{s['parameters']['recommended']:,}", f"-{100 * s['parameters']['reduction']:.1f} % vs baseline",
                delta_color='inverse', border=True, help=f"Baseline: {s['parameters']['baseline']:,} parameters.")
    b[0].metric('Model file', f"{rec['size_kB']:.0f} KiB", 'baseline: 2,147 KiB', delta_color='off', delta_arrow='off', border=True,
                help='ONNX FP32, 184,215 bytes (1 KiB = 1024 bytes)')
    b[1].metric('CPU time per image', f"{rec['latency_ms']:.2f} ms", 'one thread, Ryzen 5 7600X', delta_color='off', delta_arrow='off',
                border=True, help='Recorded benchmark: ONNX Runtime, batch 1, median of 500 runs')
with right:
    try:
        seed = st.session_state.setdefault('home_seed', 2026)
        scene = synthetic.make_scene(seed)
        pred = common.engine('recommended').predict(scene.image, [scene.label], scene.box[None])
        r = pred.row(0)
        common.plot(common.image_figure(scene.image, pred.boxes[0], scene.box, height=340), key='home_img', bar=False,
                    alt=f"Generated scene with a {r['true_class']}; the model predicts {r['class']} with IoU {r['iou']:.2f}")
        st.markdown(f"Live prediction: **{r['class']}** ({r['confidence']:.1%}), IoU **{r['iou']:.3f}**")
        c = st.columns(2)
        c[0].button('Another scene', on_click=another, icon=':material/casino:', width='stretch', key='home_new')
        c[1].page_link('views/inference_lab.py', label='Inference lab', icon=':material/center_focus_strong:')
    except ModelError as e:
        st.warning(f'The recommended model cannot be used: {e}', icon=':material/warning:')

# ------------------------------------------------------------------------------------------------ results
st.subheader('More accurate first, then much smaller')
common.evidence('test3')
by = fc.drop_duplicates('config').set_index('config')
steps = [('p2_baseline', 'Baseline', 'neutral'), ('p2_epochs30', '+ 30 epochs', 'neutral'), ('p3_comb', 'C: combined changes', 'orange'),
         ('p3_d', 'Teacher D', 'aqua'), ('p4_s50_long', 'Recommended', 'blue')]
names = [n for _, n, _ in steps]
cols = [common.colour(h) for *_, h in steps]
v = [by.loc[c, 'mean_IoU'] for c, *_ in steps]
sd = [by.loc[c, 'mean_IoU_sd'] for c, *_ in steps]
par = [int(by.loc[c, 'parameters']) for c, *_ in steps]
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06, column_widths=[0.56, 0.44],
                    subplot_titles=('Test mean IoU', 'Parameters'))
fig.add_trace(go.Scatter(x=v, y=names, mode='markers+text', text=[f'{x:.3f}' for x in v], textposition='top center', cliponaxis=False,
                         error_x=dict(type='data', array=sd, thickness=1.5, color=common.colour('neutral')),
                         marker=dict(size=15, color=cols, line=dict(width=1, color='white')),
                         hovertemplate='%{y}<br>mean IoU %{x:.4f} (mean of 3 retrains)<extra></extra>'), row=1, col=1)
fig.add_trace(go.Bar(x=par, y=names, orientation='h', marker_color=cols, text=[f'{x:,}' for x in par], textposition='outside', cliponaxis=False,
                     width=0.55, hovertemplate='%{y}<br>%{x:,} parameters<extra></extra>'), row=1, col=2)
fig.update_xaxes(range=[0.80, 0.985], row=1, col=1)
fig.update_xaxes(range=[0, 760_000], row=1, col=2)
fig.update_yaxes(autorange='reversed', showgrid=True)
fig.update_layout(height=330, margin=dict(t=36, b=30, l=10, r=10), showlegend=False)
common.plot(fig, key='home_steps', bar=False, alt='Test mean IoU rises from 0.836 for the baseline to 0.960 for the teacher; the recommended '
            'model keeps 0.952 with 44,326 instead of about 550,000 parameters.')

SHORT = {'Lecturer reference (Project_Brief.md)': 'Course baseline, lecturer\'s reference',
         'Reproduced baseline (unchanged baseline.py, Phase 1)': 'Course baseline, reproduced here',
         'Controlled baseline (this pipeline, 6 epochs)': 'Controlled baseline'}
BY_CONFIG = {'p2_epochs30': 'Best single change: 30 epochs', 'p3_comb': 'C: combined changes', 'p3_d': 'Teacher D (most accurate)',
             'p4_s50_long': 'Recommended model'}
DATA = {'test (reported)': 'reported in the brief', 'test, 1 run (seed 0)': 'test, 1 run', 'test, mean of 3 seeds': 'test, mean of 3 retrains',
        'test, 1 deployed file': 'test, this packaged file'}
t = fc[fc.group.isin(['reference', 'combined', 'recommended (deployed)', 'quantised']) | (fc.config == 'p2_epochs30')
       | ((fc.group == 'compact (direct)') & (fc.config == 'p4_s50_long'))].copy()
t['Model'] = [SHORT.get(r.model) or BY_CONFIG[r.config] + {'quantised': ', INT8 file', 'recommended (deployed)': ', deployed file'}.get(r.group, '')
              for r in t.itertuples()]
t['Evidence'] = t.data.map(DATA)
t['sort'] = t.group.map({'reference': 0, 'individual enhancement': 1, 'combined': 2, 'compact (direct)': 3, 'recommended (deployed)': 4, 'quantised': 5})
t = t.sort_values('sort', kind='stable')
st.dataframe(t[['Model', 'Evidence', 'accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75', 'parameters', 'size_kB', 'latency_ms']], hide_index=True, placeholder='—',
             column_config={'Model': st.column_config.TextColumn(width=260), 'Evidence': st.column_config.TextColumn(width=175),
                            'accuracy': st.column_config.NumberColumn('Accuracy', format='%.3f'),
                            'mean_IoU': st.column_config.NumberColumn('Mean IoU', format='%.4f'),
                            'IoU_ge_0.5': st.column_config.NumberColumn('IoU ≥ 0.5', format='%.3f'),
                            'IoU_ge_0.75': st.column_config.NumberColumn('IoU ≥ 0.75', format='%.3f'),
                            'parameters': st.column_config.NumberColumn('Parameters', format='localized'),
                            'size_kB': st.column_config.NumberColumn('Size (KiB)', format='%.0f'),
                            'latency_ms': st.column_config.NumberColumn('CPU time (ms)', format='%.3f')})
st.caption('Size: the ONNX file where one was exported, otherwise parameters × 4 bytes. CPU time was measured for exported files only.')
st.info(f"**Two numbers, two meanings.** {rs['mean_IoU']:.3f} ± {rs['sd']:.3f} is the mean test IoU of the *recipe* over three retrains. "
        f"**{rec['mean_IoU']:.3f}** is the score of the one *deployed file* (`models/recommended.onnx`, seed 0). Every choice was made on a "
        'separate validation split; the test set was opened once, after all decisions were frozen.', icon=':material/info:')

# ------------------------------------------------------------------------------------------------ how
st.subheader('How it was done')
items = [
    ('1. Data', 'The course generator makes 6000 training and 1000 test images. A fixed 5000 / 1000 split of the training images serves every '
                'decision.'),
    ('2. Baseline', f"`baseline.py` reproduced: mean IoU 0.8385 (reference 0.8305). Over three seeds of the controlled copy: {base['mean_IoU']:.3f}."),
    ('3. Enhancements', 'Kept by a rule fixed in advance: more epochs, cosine decay, smaller batches, a GIoU loss term and a soft-argmax centre head.'),
    ('4. Compression', 'Soft-argmax reads the centre from a heat map, so the layer with 95.6 % of the parameters could shrink from 524,416 to 20,560.'),
    ('5. Deployment', 'One 180 KiB ONNX file on ONNX Runtime. INT8 and distillation were tested and rejected, with the evidence kept.'),
]
for col, (head, text) in zip(st.columns(5), items):
    with col.container(border=True, height='stretch'):
        st.markdown(f'**{head}**')
        st.caption(text)

a, b = st.columns([1, 1.5], gap='large')
with a:
    st.subheader('Verified')
    u = s['audit']
    st.markdown(f"- **{u['PASS']} automated checks pass**, {u['FAIL']} fail. One warning: raw training logs hold local folder paths and account names, "
                'so packaged copies are redacted.\n'
                f"- The test set was evaluated **{'once' if s['test_access_log_entries'] == 1 else str(s['test_access_log_entries']) + ' times'}**, "
                'after the freeze.\n'
                f"- Cloud cost of all training: **{s['cost_usd']['actual']:.2f} USD**.")
with b:
    st.subheader('Explore')
    links = [('views/dataset_explorer.py', 'The images and hardest cases', ':material/grid_view:'),
             ('views/experiment_explorer.py', 'All 61 attempts', ':material/science:'),
             ('views/model_comparison.py', 'Accuracy, size and speed', ':material/leaderboard:'),
             ('views/classification.py', 'Confusion matrices and F1', ':material/fact_check:'),
             ('views/architecture.py', 'Layers and heat maps', ':material/account_tree:'),
             ('views/robustness_lab.py', 'Stress tests', ':material/tune:'),
             ('views/research.py', 'Findings and documents', ':material/menu_book:')]
    c = st.columns(2)
    for i, (page, label, icon) in enumerate(links):
        c[i % 2].page_link(page, label=label, icon=icon)
st.caption('All images are synthetic. The models know only one bright circle, square or triangle on a noisy background; photographs are outside '
           'their domain.')
