"""Page 2: run the packaged models on generated scenes or uploaded files, one image or a batch."""
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common
from shapevision_ai import synthetic
from shapevision_ai.engine import CLASSES, ModelError
from shapevision_ai.preprocess import IMAGE_TYPES, UploadError, load_upload

common.require_data()
common.page_header('Inference lab', 'Generate a scene with the course generator or upload a file, then run one model '
                   'or compare two. **True box: green, dashed. Predicted box: blue, solid.** IoU is shown only when '
                   'the true box is known: for generated scenes, or for `.npz` uploads that contain boxes.')

available = common.available_models()
if not available:
    st.error('No model can be loaded (see the sidebar). Restore the files in models/ from the package.')
    st.stop()


def new_seed():
    st.session_state['lab_seed'] = int(np.random.default_rng().integers(2, 1_000_000))


def model_picker(key, label, default='recommended', none=False):
    opts = (['(none)'] if none else []) + available
    idx = opts.index(default) if default in opts else 0
    return st.selectbox(label, opts, index=idx, key=key,
                        format_func=lambda n: 'none' if n == '(none)' else common.SHORT.get(n, n))


def scene_controls(prefix):
    """The generator controls; returns SceneControls (None = the generator's own random draw)."""
    shape = st.selectbox('Class', ['random'] + list(CLASSES), key=f'{prefix}_shape',
                         help='random = drawn by the generator, as in the training data')
    size = cx = cy = contrast = None
    if st.toggle('Set the size', key=f'{prefix}_fix_size'):
        size = st.slider('Size (px)', 6.0, 40.0, 18.0, 0.5, key=f'{prefix}_size', help='Training range: 10-26 px')
    if st.toggle('Set the position', key=f'{prefix}_fix_pos', help='The object always stays at least 1 px inside the image'):
        c1, c2 = st.columns(2)
        cx = c1.slider('Centre x (px)', 0.0, 63.0, 32.0, 0.5, key=f'{prefix}_cx')
        cy = c2.slider('Centre y (px)', 0.0, 63.0, 32.0, 0.5, key=f'{prefix}_cy')
    if st.toggle('Set the contrast', key=f'{prefix}_fix_con'):
        contrast = st.slider('Object contrast', 0.05, 1.0, 0.65, 0.05, key=f'{prefix}_con',
                             help='Brightness added to the object; training: 0.5-0.8')
    noise = st.slider('Background noise (SD)', 0.0, 0.30, 0.08, 0.01, key=f'{prefix}_noise', help='Training: 0.08')
    c1, c2 = st.columns(2)
    clutter = c1.slider('Clutter (×)', 0.0, 4.0, 1.0, 0.25, key=f'{prefix}_clutter', help='Brightness of the faint blobs. Training: 1× (peak 0.15)')
    blobs = c2.slider('Blobs', 0, 10, 3, key=f'{prefix}_blobs', help='Number of clutter blobs. Training: 3')
    return synthetic.SceneControls(shape=None if shape == 'random' else CLASSES.index(shape), size=size, cx=cx, cy=cy,
                                   noise_sd=noise, clutter=clutter, n_blobs=blobs, contrast=contrast)


def prob_chart(probs, name):
    fig = go.Figure(go.Bar(x=probs, y=list(CLASSES), orientation='h', marker_color=common.model_colour(name), width=0.62,
                           text=[f'{p:.1%}' for p in probs], textposition='outside', cliponaxis=False,
                           hovertemplate='%{y}: %{x:.4f}<extra></extra>'))
    fig.update_layout(height=140, margin=dict(l=4, r=44, t=4, b=4), xaxis=dict(range=[0, 1.12], visible=False),
                      yaxis=dict(autorange='reversed'), showlegend=False)
    return fig


def show_prediction(col, name, X, y, B, wide):
    """One model on one image. wide: image and details side by side (a single model); otherwise stacked (comparison)."""
    try:
        eng = common.engine(name)
        pred = eng.predict(X, y, B)
        here = eng.latency(X, repeats=25, warmup=3)['median_ms']
    except ModelError as e:
        col.error(f'{common.SHORT.get(name, name)}: {e}')
        return None
    r = pred.row(0)
    title = common.SHORT.get(name, name)
    with col:
        pic, info = st.columns([1.15, 1], gap='medium') if wide else (st.container(), st.container())
        with pic:
            common.plot(common.image_figure(X[0, 0], pred.boxes[0], None if B is None else B[0], title=title, height=430 if wide else 370),
                        key=f'img_{name}', alt=f"Input image with the box predicted by {title}: {r['class']}")
        with info:
            verdict = ''
            if 'true_class' in r:
                verdict = ' :green-badge[correct]' if r['correct'] else f" :red-badge[wrong: it is a {r['true_class']}]"
            st.markdown(f"**{r['class'].capitalize()}**, probability **{r['confidence']:.1%}**{verdict}")
            common.plot(prob_chart([r['probabilities'][c] for c in CLASSES], name), key=f'prob_{name}', bar=False,
                        alt='Class probabilities: ' + ', '.join(f"{k} {v:.1%}" for k, v in r['probabilities'].items()))
            m = st.columns(2)
            if 'iou' in r:
                v = r['iou']
                m[0].metric('IoU', f'{v:.3f}', 'passes 0.5 and 0.75' if v >= 0.75 else 'passes 0.5 only' if v >= 0.5 else 'miss (below 0.5)',
                            delta_color='green' if v >= 0.75 else 'orange' if v >= 0.5 else 'red', delta_arrow='off',
                            help='Intersection over union with the true box')
            else:
                m[0].metric('IoU', 'n/a', 'no true box known', delta_color='off', delta_arrow='off', help='IoU needs a true box')
            m[1].metric('CPU time', f'{here:.2f} ms', 'on this computer', delta_color='off', delta_arrow='off',
                        help='Median of 25 single-image calls just now, one thread')
            t = pd.DataFrame({'': ['centre x', 'centre y', 'width', 'height'], 'predicted (px)': pred.boxes[0] * 64})
            if B is not None:
                t['true (px)'] = B[0] * 64
                t['error (px)'] = t['predicted (px)'] - t['true (px)']
            st.dataframe(t, hide_index=True, column_config={c: st.column_config.NumberColumn(format='%+.2f' if 'error' in c else '%.2f') for c in t.columns[1:]})
            b = r['box_px']
            st.caption(f"Corners: ({b['x0']:.1f}, {b['y0']:.1f}) to ({b['x1']:.1f}, {b['y1']:.1f}) px."
                       + ('' if r['box_inside_image'] else ' The box extends beyond the image edge (shown unclipped).'))
    return pred


tab1, tab2 = st.tabs(['Single image', 'Batch of scenes'])

with tab1:
    ctrl, res = st.columns([1, 2.6], gap='large')
    X = y = B = None
    upload_info = None
    with ctrl:
        source = st.radio('Image source', ['Generate a scene', 'Upload a file'], horizontal=True, key='lab_source')
        if source == 'Generate a scene':
            st.session_state.setdefault('lab_seed', 2026)
            seed = st.number_input('Seed', min_value=2, max_value=2**31 - 1, step=1, key='lab_seed',
                                   help='Seeds 0 and 1 are the training and test streams and are not offered')
            st.button('Random scene', on_click=new_seed, icon=':material/casino:', width='stretch', key='lab_new')
            controls = scene_controls('lab')
            scene = synthetic.make_scene(int(seed), controls)
            X, y, B = scene.image[None, None], np.array([scene.label]), scene.box[None]
            out = scene.params['outside_training_range']
            if out:
                st.warning('Outside the training distribution: ' + ', '.join(out).replace('_', ' '), icon=':material/warning:')
        else:
            f = st.file_uploader('Image or array file', type=[t.strip('.') for t in IMAGE_TYPES] + ['npy', 'npz'],
                                 key='lab_upload', help='PNG, JPEG, BMP, GIF, TIFF, WebP, or .npy/.npz arrays of 64 × 64 images')
            pol = st.radio('Polarity', ['auto', 'invert', 'keep'], horizontal=True, key='lab_pol',
                           help='The models expect a bright object on a dark background')
            fit = st.radio('Non-square pictures', ['pad', 'crop'], horizontal=True, key='lab_fit')
            if f is not None:
                try:
                    up = load_upload(f.getvalue(), f.name, invert={'auto': 'auto', 'invert': True, 'keep': False}[pol], fit=fit)
                except UploadError as e:
                    st.error(str(e))
                    up = None
                if up is not None:
                    i = 0
                    if len(up['X']) > 1:
                        i = int(st.number_input(f"Image index (0-{len(up['X']) - 1})", 0, len(up['X']) - 1, 0, key='lab_idx'))
                    X = up['X'][i:i + 1]
                    y = None if up['y'] is None else up['y'][i:i + 1]
                    B = None if up['B'] is None else up['B'][i:i + 1]
                    upload_info = (f, up)
        name_a = model_picker('lab_model_a', 'Model')
        name_b = model_picker('lab_model_b', 'Compare with', default='(none)', none=True)
    with res:
        if X is None:
            st.info('Upload a picture or an array file to start, or switch to "Generate a scene".', icon=':material/upload:')
        else:
            names = [name_a] + ([name_b] if name_b not in ('(none)', name_a) else [])
            cols = st.columns(len(names), gap='medium')
            preds = {n: show_prediction(c, n, X, y, B, wide=len(names) == 1) for c, n in zip(cols, names)}
            if upload_info is not None:
                f, up = upload_info
                with st.expander('What the model sees: preprocessing', expanded=up['kind'] == 'image'):
                    st.markdown(f"**{f.name}**: {up['info']}")
                    for s in up['steps']:
                        st.markdown(f'- {s}')
                    for w in up['warnings']:
                        st.warning(w, icon=':material/warning:')
                    if up['kind'] == 'image':
                        st.image(f.getvalue(), caption='Uploaded picture (original)', width=220)
                    if up['B'] is None:
                        st.caption('No true box in this file: IoU and accuracy are not computed.')
            c1, c2, c3 = st.columns(3)
            if c1.button('Measure latency (300 runs)', icon=':material/timer:', key='lab_lat'):
                rows = []
                for n in names:
                    r = common.engine(n).latency(X, repeats=300)
                    rows.append({'model': common.SHORT.get(n, n), 'median ms': r['median_ms'], 'p95 ms': r['p95_ms'],
                                 'threads': r['threads']})
                st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
                st.caption('Batch 1, one CPU thread, after 20 warm-up runs, on this computer.')
            buf = io.BytesIO()
            np.savez(buf, X=X.astype(np.float32), **({} if y is None else {'y': y}), **({} if B is None else {'B': B}))
            c2.download_button('Download image (.npz)', buf.getvalue(), file_name='shapevision_scene.npz',
                               help='Exact array (and true box when known); re-upload it here to reproduce the result',
                               icon=':material/download:')
            p = preds.get(name_a)
            if p is not None:
                from shapevision_ai.render import annotate
                png = io.BytesIO()
                annotate(X[0, 0], p.boxes[0], None if B is None else B[0]).save(png, format='PNG')
                c3.download_button('Download annotated PNG', png.getvalue(), file_name='shapevision_prediction.png',
                                   icon=':material/image:')
    common.synthetic_note()

with tab2:
    st.markdown('Many generated scenes at once: accuracy, IoU and throughput for each model. Seeds start at 2; each '
                'seed is one random stream of scenes, like `make_shapes(n, seed)`.')
    c = st.columns([1, 1, 2])
    n = c[0].slider('Scenes', 16, 1000, 200, 8, key='batch_n')
    seed = c[1].number_input('Seed', 2, 2**31 - 1, 2027, key='batch_seed')
    chosen = c[2].multiselect('Models', available, default=[m for m in ['recommended', 'baseline'] if m in available],
                              format_func=lambda m: common.SHORT.get(m, m), key='batch_models')
    with st.expander('Scene controls (default: as the generator)'):
        bctrl = scene_controls('batch')
    if st.button('Run batch', type='primary', icon=':material/play_arrow:', key='batch_run') and chosen:
        Xb, yb, Bb, params = synthetic.make_batch(n, int(seed), bctrl)
        rows, ious = [], {}
        for m in chosen:
            try:
                eng = common.engine(m)
                eng.predict(Xb[:1])
                p = eng.predict(Xb, yb, Bb)
            except ModelError as e:
                st.error(str(e))
                continue
            s = p.summary()
            ious[m] = p.iou
            rows.append({'model': common.SHORT.get(m, m), 'accuracy': s['accuracy'], 'mean IoU': s['mean_IoU'],
                         'IoU ≥ 0.5': s['IoU_ge_0.5'], 'IoU ≥ 0.75': s['IoU_ge_0.75'],
                         'batch time (ms)': s['latency_ms_batch'], 'images / s': n / (s['latency_ms_batch'] / 1000)})
        st.session_state['batch_result'] = (rows, ious, Xb, Bb, yb, chosen, int(seed), n)
    if 'batch_result' in st.session_state:
        rows, ious, Xb, Bb, yb, chosen_r, seed_r, n_r = st.session_state['batch_result']
        common.evidence('live', 'demo')
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            **{k: st.column_config.NumberColumn(format='%.4f') for k in ('accuracy', 'mean IoU', 'IoU ≥ 0.5', 'IoU ≥ 0.75')},
            'batch time (ms)': st.column_config.NumberColumn(format='%.1f'), 'images / s': st.column_config.NumberColumn(format='%d')})
        st.caption(f'{n_r} generated scenes, seed {seed_r}: a demonstration, not the test set. Batch time covers '
                   'all images, in chunks of 64, on one CPU thread.')
        fig = go.Figure()
        for m, v in ious.items():
            fig.add_trace(go.Histogram(x=v, name=common.SHORT.get(m, m), marker_color=common.model_colour(m),
                                       opacity=0.75, xbins=dict(start=0, end=1, size=0.02)))
        common.tidy(fig, 320, x='IoU per image', y='images', barmode='overlay')
        common.plot(fig, key='batch_hist', alt='Histogram of the IoU of every scene for each model')
        first = next(iter(ious), None)
        if first is not None:
            st.markdown(f'**Six lowest-IoU scenes for {common.SHORT.get(first, first)}**')
            worst = np.argsort(ious[first])[:6]
            p = common.engine(first).predict(Xb[worst], yb[worst], Bb[worst])
            cols = st.columns(6)
            for k, i in enumerate(worst):
                r = p.row(k)
                common.thumbnail(cols[k], Xb[i, 0], p.boxes[k], Bb[i], caption=f"IoU {r['iou']:.2f} · {r['class']}"
                                 + ('' if r['correct'] else f" (true: {r['true_class']})") + f" · {Bb[i, 2] * 64:.0f} px")
