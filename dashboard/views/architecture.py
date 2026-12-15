"""Page 6: the network of each packaged model, what its layers compute on a real input, and soft-argmax step by step.

Diagram, layer table and counts are read from models/model_config.json (recorded from the PyTorch models). Feature maps
and heat maps are live outputs of models/extra/recommended_explain.onnx: the deployed weights with extra outputs.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common
import diagram
from shapevision_ai import synthetic
from shapevision_ai.engine import CLASSES, SIZE, ModelError, iou

common.require_data()
common.page_header('CNN architecture', 'What each layer does, where the parameters are, and how the **soft-argmax** head finds '
                   'the centre. Drawings are marked as diagrams; heat maps and feature maps are computed live by the deployed model.')

try:
    reg = common.registry()
except ModelError as e:
    st.error(f'The model registry cannot be read: {e}')
    st.stop()

CELL = SIZE / 16                                                # one heat-map cell = 4 x 4 image pixels
CENTRES = (np.arange(16) + 0.5) * CELL - 0.5                    # cell centres in pixel coordinates: 1.5, 5.5, ..., 61.5


def scene_picker(prefix, default_seed):
    """A generated input for the live tabs: seed, class and size."""
    c = st.columns([1, 1, 1.4], vertical_alignment='bottom')
    seed = c[0].number_input('Seed', 2, 2**31 - 1, default_seed, key=f'{prefix}_seed', help='Seeds 0 and 1 are reserved '
                             '(training and test images)')
    shape = c[1].selectbox('Class', ['random'] + list(CLASSES), key=f'{prefix}_shape')
    size = c[2].slider('Object size (px)', 8.0, 30.0, 18.0, 0.5, key=f'{prefix}_size', help='Training range: 10-26 px')
    return synthetic.make_scene(int(seed), synthetic.SceneControls(shape=None if shape == 'random' else CLASSES.index(shape), size=size))


@st.cache_data(show_spinner=False, max_entries=32)
def explain(image):
    return common.registry().explain_engine().run(image)


tab_layers, tab_live, tab_soft = st.tabs(['Layers and parameters', 'Inside the model', 'Soft-argmax step by step'])

# ------------------------------------------------------------------------------------------------ layers
with tab_layers:
    names = [n for n in common.MODEL_ORDER if n in reg.models and n != 'recommended_int8']
    name = st.segmented_control('Model', names, default=names[0], required=True, format_func=lambda n: common.SHORT[n], key='arch_model')
    entry = reg.models[name]
    common.evidence('diagram')
    st.image(diagram.architecture_svg(entry, dark=common.theme() == 'dark'), width='stretch',
             alt=f"Architecture diagram of {entry['label']}: {entry['parameters']:,} parameters")
    cfg = entry['model_config']
    layers = pd.DataFrame(entry['architecture'])
    main = layers[layers.parameters > 0].copy()
    names_ = {'heat': 'heat map (conv 1×1)', 'dense.0': 'dense layer', 'cls': 'class head', 'box': 'size head' if cfg['centre'] == 'softargmax'
              else 'box head'}
    main['name'] = [names_.get(r.layer) or f"block {int(r.layer.split('.')[1]) + 1}, conv {r.type.split(',')[0].split()[1].replace('->', '→')}"
                    for r in main.itertuples()]
    c = st.columns(4)
    base = reg.models.get('baseline', entry)
    vs = entry['parameters'] / base['parameters'] - 1
    c[0].metric('Parameters', f"{entry['parameters']:,}", None if name == 'baseline' else f'{vs:+.1%} vs baseline', delta_color='inverse')
    c[1].metric('Multiply-accumulates per image', f"{entry['MACs'] / 1e6:.2f} M",
                None if name == 'baseline' else f"{entry['MACs'] / base['MACs'] - 1:+.1%} vs baseline", delta_color='inverse')
    big = main.sort_values('parameters').iloc[-1]
    c[2].metric('Largest layer', big['name'].split('(')[0].strip(), f"{big.parameters / entry['parameters']:.1%} of the parameters", delta_color='off', delta_arrow='off')
    c[3].metric('Centre comes from', 'soft-argmax' if cfg['centre'] == 'softargmax' else 'dense layer',
                '65 parameters' if cfg['centre'] == 'softargmax' else 'positions must be learned', delta_color='off', delta_arrow='off')
    a, b = st.columns(2)
    for col, key, title, fmt in [(a, 'parameters', 'Where the parameters are', ',.0f'), (b, 'MACs', 'Where the arithmetic is', '.3s')]:
        total = main[key].sum()
        fig = go.Figure(go.Bar(x=main[key], y=main.name, orientation='h', marker_color=common.model_colour(name),
                               text=[f'{v / total:.1%}' for v in main[key]], textposition='outside', cliponaxis=False,
                               hovertemplate='%{y}<br>%{x:' + fmt + '}<extra></extra>'))
        fig.update_layout(height=90 + 34 * len(main), title=title, margin=dict(t=44, r=56), yaxis=dict(autorange='reversed'),
                          xaxis_title='parameters' if key == 'parameters' else 'multiply-accumulates per image')
        common.plot(fig, key=f'arch_{key}', target=col, alt=f'{title}: share of each layer of {common.SHORT[name]}.')
    with st.expander('All layers: output shapes for one image, parameters, multiply-accumulates', expanded=False):
        t = layers.assign(output=[' × '.join(map(str, s)) for s in layers.output_shape], type=layers.type.str.replace('->', '→'))
        st.dataframe(t[['layer', 'type', 'output', 'parameters', 'MACs']], hide_index=True, column_config={
            'parameters': st.column_config.NumberColumn(format='localized'), 'MACs': st.column_config.NumberColumn(format='localized')})
        st.caption('Recorded from the PyTorch model with forward hooks. A batch of 64 images adds a first dimension of 64 to every shape.')
    tr = entry['training']
    ls, op = tr['loss'], tr['optim']
    iou_term = f" + {ls['iou_weight']:g} × {dict(giou='GIoU', diou='DIoU').get(ls['iou_type'], ls['iou_type'])}" if ls.get('iou_type') else ''
    l1_term = f" + {ls['l1_weight']:g} × smooth-L1 (β = {ls['beta']:g})" if ls.get('l1_weight') else ''
    sched = 'cosine learning-rate decay' if op['schedule'] == 'cosine' else 'constant learning rate'
    st.markdown(f"**Training recipe.** {op['epochs']} epochs, batch size {op['batch_size']}, {op['name'].capitalize()} with learning rate "
                f"{op['lr']:g} and {sched}; loss = cross-entropy{l1_term}{iou_term}.")

# ------------------------------------------------------------------------------------------------ live activations
try:
    reg.explain_engine()
    explain_error = None
except ModelError as e:
    explain_error = str(e)


def mosaic(maps, ncol):
    """(C, H, W) -> one image with the C maps in a grid, separated by empty lines; channel number for the hover text."""
    c, h, w = maps.shape
    nrow = int(np.ceil(c / ncol))
    z = np.full((nrow * (h + 1) - 1, ncol * (w + 1) - 1), np.nan, np.float32)
    ch = np.full(z.shape, -1, np.int16)
    for k in range(c):
        r, q = divmod(k, ncol)
        z[r * (h + 1):r * (h + 1) + h, q * (w + 1):q * (w + 1) + w] = maps[k]
        ch[r * (h + 1):r * (h + 1) + h, q * (w + 1):q * (w + 1) + w] = k
    return z, ch


with tab_live:
    if explain_error:
        st.warning(f'The activation model is not available ({explain_error}). Restore models/extra/recommended_explain.onnx from the package.',
                   icon=':material/warning:')
    else:
        common.evidence('live', 'demo')
        st.markdown('The recommended model, with its intermediate results as extra outputs. Same weights, same predictions.')
        sc = scene_picker('act', 2026)
        out = explain(sc.image)
        box, p = out['box'][0], out['heatmap'][0]
        block = st.segmented_control('Show the feature maps of', ['Block 1', 'Block 2', 'Block 3'], default='Block 3', required=True, key='act_block')
        k = int(block[-1])
        maps = out[f'block{k}'][0]
        left, right = st.columns([1, 2], gap='large')
        with left:
            common.plot(common.image_figure(sc.image, box, sc.box, title='Input, true and predicted box', height=330), key='act_img',
                        alt='Input image with the true and the predicted box')
            z = out['logits'][0]
            pr = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
            st.markdown(f"**{CLASSES[int(pr.argmax())]}** ({pr.max():.1%}), IoU with the true box **{float(iou(box, sc.box)):.3f}**")
            dead = int((maps.reshape(len(maps), -1).max(1) <= 0).sum())
            st.markdown({1: 'Block 1 reacts to brightness and edges at full resolution.',
                         2: 'Block 2 combines edges into corners and contours at half resolution.',
                         3: 'Block 3 sees about 18 × 18 px per cell. Several maps fire on the object as a whole: the heat map is a '
                            'weighted sum of these 64 maps.'}[k])
            st.caption(f'{len(maps)} maps of {maps.shape[1]} × {maps.shape[2]} values after ReLU; {dead} are zero everywhere for this image.')
        with right:
            z, ch = mosaic(maps, 8 if k > 1 else 4)
            fig = go.Figure(go.Heatmap(z=z, customdata=ch, colorscale='Viridis', hoverongaps=False, colorbar=dict(thickness=10, title='value'),
                                       hovertemplate='map %{customdata}<br>activation %{z:.2f}<extra></extra>'))
            fig.update_xaxes(visible=False, constrain='domain')
            fig.update_yaxes(visible=False, autorange='reversed', scaleanchor='x')
            fig.update_layout(height=520, margin=dict(t=40, l=0, r=0, b=0), title=f'{block}: all {len(maps)} feature maps')
            common.plot(fig, key='act_maps', alt=f'Feature maps of {block.lower()} for this image, arranged in a grid')
        h = out['hidden'][0]
        fig = go.Figure(go.Bar(x=np.arange(len(h)), y=h, marker_color=common.colour('blue'),
                               hovertemplate='unit %{x}<br>value %{y:.2f}<extra></extra>'))
        fig.update_layout(height=220, margin=dict(t=40), title='The 80 values of the dense layer: all that the class and size heads see',
                          xaxis_title='unit', yaxis_title='activation')
        common.plot(fig, key='act_hidden', alt='Bar chart of the 80 dense-layer activations for this image')

# ------------------------------------------------------------------------------------------------ soft-argmax
with tab_soft:
    if explain_error:
        st.warning(f'The activation model is not available ({explain_error}).', icon=':material/warning:')
    else:
        common.evidence('live', 'demo')
        st.markdown('The baseline reads the centre from a dense layer, which must learn a separate weight pattern for every place an object '
                    'can be. The soft-argmax head instead asks **where the features light up** and takes the average position. Convolutions '
                    'work the same everywhere in the image, so this needs no position-specific parameters.')
        sc = scene_picker('sam', 7)
        out = explain(sc.image)
        p = out['heatmap'][0].astype(np.float64)
        px, py = p.sum(0), p.sum(1)                              # marginal weights of the columns and rows
        xh, yh = float((px * CENTRES).sum()), float((py * CENTRES).sum())
        tx, ty = float(sc.box[0] * SIZE), float(sc.box[1] * SIZE)
        r, q = np.unravel_index(p.argmax(), p.shape)
        a, b = st.columns(2, gap='large')
        with a:
            st.markdown('**1. Heat map.** A 1 × 1 convolution turns the 64 maps of block 3 into one 16 × 16 map. Softmax makes its 256 '
                        'values positive with sum 1: they are weights.')
            fig = common.image_figure(sc.image, None, sc.box, height=430, heat=p, legend=True, centre=(xh, yh))
            common.plot(fig, key='sam_heat', alt='Input image with the heat-map weights on top, the true box and the predicted centre')
        with b:
            st.markdown('**2. Weighted average.** Each cell has a fixed position (1.5, 5.5, …, 61.5 px). The centre is the weighted mean of '
                        'these positions, separately for x and y.')
            fig = go.Figure()
            for v, lab, hue, est, true in [(px, 'x: weight of each column', 'blue', xh, tx), (py, 'y: weight of each row', 'orange', yh, ty)]:
                fig.add_trace(go.Bar(x=CENTRES, y=v, name=lab, marker_color=common.colour(hue), opacity=0.75, width=1.7,
                                     offset=-1.75 if hue == 'blue' else 0.05,
                                     hovertemplate='cell centre %{x:.1f} px<br>weight %{y:.3f}<extra></extra>'))
                fig.add_vline(x=est, line=dict(color=common.colour(hue), width=2),
                              annotation_text=f"{lab[0]} = {est:.2f}", annotation_position='top' if hue == 'blue' else 'top left')
            common.tidy(fig, 310, x='position (px)', y='weight', barmode='overlay')
            fig.update_layout(margin_t=30)
            common.plot(fig, key='sam_marg', alt='Column and row weights of the heat map with the resulting x and y estimates')
            st.latex(r'\hat{x}=\sum_{i,j} p_{ij}\,x_j \qquad \hat{y}=\sum_{i,j} p_{ij}\,y_i')
            st.caption('p = softmax of the heat map; i = row, j = column')
        err_soft = np.hypot(xh - tx, yh - ty)
        err_hard = np.hypot(CENTRES[q] - tx, CENTRES[r] - ty)
        st.dataframe(pd.DataFrame({'estimate': ['true centre', 'soft-argmax: weighted mean', 'plain argmax: the strongest cell'],
                                   'x (px)': [tx, xh, CENTRES[q]], 'y (px)': [ty, yh, CENTRES[r]],
                                   'distance to the true centre (px)': [0.0, err_soft, err_hard]}), hide_index=True,
                     column_config={k: st.column_config.NumberColumn(format='%.2f') for k in ('x (px)', 'y (px)', 'distance to the true centre (px)')})
        top = np.sort(p.ravel())[::-1]
        st.markdown(f"**3. Why it is precise.** The heat map has 4-px cells, so picking the strongest cell can be off by up to 2 px per axis. "
                    f"Averaging over neighbouring cells gives a position *between* cells: here the error is **{err_soft:.2f} px** instead of "
                    f"{err_hard:.2f} px. The strongest five cells hold {top[:5].sum():.0%} of the weight. The averaging is also differentiable, "
                    'so the box loss can train the heat map directly; a plain argmax has no gradient.')
        with st.expander('Evidence from the experiments (validation split)'):
            p4 = common.csv('decisions/phase4_comparison.csv').set_index('config')
            b3 = common.csv('decisions/phase3_stageB.csv').set_index('config')
            st.dataframe(pd.DataFrame([
                {'model': '25k student with soft-argmax (p4_s25)', 'mean IoU': p4.loc['p4_s25', 'mean_IoU_mean'], 'class accuracy': p4.loc['p4_s25', 'class_accuracy_mean']},
                {'model': 'the same without soft-argmax (p4_s25_regress)', 'mean IoU': p4.loc['p4_s25_regress', 'mean_IoU_mean'], 'class accuracy': p4.loc['p4_s25_regress', 'class_accuracy_mean']},
                {'model': 'the same with coordinate channels instead (p4_s25_regress_cc)', 'mean IoU': p4.loc['p4_s25_regress_cc', 'mean_IoU_mean'], 'class accuracy': p4.loc['p4_s25_regress_cc', 'class_accuracy_mean']},
                {'model': 'large model C with soft-argmax (p3_comb)', 'mean IoU': b3.loc['p3_comb', 'mean_IoU_mean'], 'class accuracy': b3.loc['p3_comb', 'class_accuracy_mean']},
                {'model': 'C without soft-argmax (p3_loo_sa)', 'mean IoU': b3.loc['p3_loo_sa', 'mean_IoU_mean'], 'class accuracy': b3.loc['p3_loo_sa', 'class_accuracy_mean']}]),
                hide_index=True, column_config={k: st.column_config.NumberColumn(format='%.4f') for k in ('mean IoU', 'class accuracy')})
            st.caption('In the large model the head hardly changes accuracy (its dense layer can learn positions). In a small model, whose dense '
                       'layer only sees pooled features, localisation collapses without it. Its value here is that it makes the dense layer unnecessary.')
