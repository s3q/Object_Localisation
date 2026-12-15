"""Page 3: the training data (Phase 1 analysis), a filterable gallery, the hardest cases and integrity checks."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common
from shapevision_ai.engine import CLASSES, iou

common.require_data()
common.page_header('Dataset explorer', 'The **6000 training images** of `make_shapes(6000, seed=0)`, regenerated here '
                   'with an exact replica of the course generator, and the Phase 1 measurements of every image. The '
                   '1000 test images are not shown: they stay locked for the final evaluation.')

stats = common.js('dataset/dataset_stats.json')
feat = common.csv('dataset/per_image_features_train.csv')


def show_grid(indices, boxes_pred=None, captions=None, cols=6):
    Xu, y, B = common.training_images()
    rows = [indices[i:i + cols] for i in range(0, len(indices), cols)]
    k = 0
    for r in rows:
        cs = st.columns(cols)
        for c, idx in zip(cs, r):
            img = Xu[idx].astype(np.float32) / 255 * 1.2
            pb = None if boxes_pred is None else boxes_pred[k]
            common.thumbnail(c, img, pb, B[idx], caption=captions[k] if captions else f'#{idx}', alt=f'Training image {idx}')
            k += 1


tabs = st.tabs(['Statistics', 'Gallery', 'Hardest cases', 'Integrity checks', 'Phase 1 figures'])

with tabs[0]:
    cb = stats['class_balance']['train']
    c = st.columns(4)
    c[0].metric('Training images', '6,000', help='Plus 1000 locked test images (make_shapes(1000, seed=1))')
    c[1].metric('Classes', '3, balanced', help='Images: ' + ', '.join(f"{cb['counts'][k]} {k}s" for k in CLASSES)
                + f". χ² test against equal shares: p = {cb['p_value']:.2f}")
    c[2].metric('Object size', f"{feat.size_px.min():.0f}-{feat.size_px.max():.0f} px",
                help=f"Uniform 10-26 px by design; mean {feat.size_px.mean():.1f} px")
    c[3].metric('Contrast-to-noise ratio', f"{feat.cnr.min():.1f}-{feat.cnr.max():.1f}",
                help='Object mean minus local background, divided by the background SD: every object is clearly visible')
    a, b = st.columns(2)
    fig = go.Figure()
    for k in CLASSES:
        fig.add_trace(go.Histogram(x=feat.size_px[feat.class_name == k], name=k, marker_color=common.class_colour(k),
                                   xbins=dict(start=10, end=26, size=1)))
    common.tidy(fig, 350, 'Object size by class', x='side length (px)', y='images', barmode='stack', bargap=0.06)
    with a:
        common.plot(fig, key='ds_size', alt='Stacked histogram of object sizes, 10 to 26 px, about equal for every size and class')
    sample = feat.sample(2000, random_state=1)
    fig = go.Figure()
    for k in CLASSES:
        d = sample[sample.class_name == k]
        fig.add_trace(go.Scattergl(x=d.x_centre_px, y=d.y_centre_px, mode='markers', name=k,
                                   marker=dict(size=5, color=common.class_colour(k), opacity=0.6),
                                   hovertemplate='x %{x:.1f}, y %{y:.1f}<extra>' + k + '</extra>'))
    common.tidy(fig, 350, 'Object centres (2000 of the 6000)', x='x (px)', y='y (px)')
    fig.update_xaxes(range=[0, 63], constrain='domain')
    fig.update_yaxes(range=[63, 0], scaleanchor='x', constrain='domain')
    with b:
        common.plot(fig, key='ds_centres', alt='Scatter plot of object centres: evenly spread, none closer than 6 px to an edge')
    a, b = st.columns(2)
    fig = go.Figure(go.Histogram(x=feat.contrast, marker_color=common.colour('blue'), xbins=dict(size=0.02)))
    common.tidy(fig, 290, 'Contrast: object mean − surrounding mean', 0, x='contrast', y='images', bargap=0.06)
    with a:
        common.plot(fig, key='ds_contrast', alt='Histogram of the local contrast, between about 0.48 and 0.86')
    fig = go.Figure(go.Histogram(x=feat.border_margin_px, marker_color=common.colour('blue'), xbins=dict(size=1)))
    common.tidy(fig, 290, 'Distance from the box to the nearest image edge', 0, x='distance (px)', y='images', bargap=0.06)
    with b:
        common.plot(fig, key='ds_margin', alt='Histogram of the distance between box and image edge, at least 1 px, median 7.5 px')
    st.caption(f"{stats['positions']['percent_within_3px_of_border']:.1f} % of objects lie within 3 px of an edge; "
               f"{stats['clutter']['percent_images_with_blob_centre_inside_box']:.1f} % have a clutter-blob centre "
               'inside their box. Width always equals height, so a label has only 3 independent numbers.')

with tabs[1]:
    f1, f2, f3, f4 = st.columns(4)
    cls = f1.multiselect('Classes', list(CLASSES), default=list(CLASSES), key='gal_cls')
    size = f2.slider('Size (px)', 10.0, 26.0, (10.0, 26.0), 0.5, key='gal_size')
    con = f3.slider('Contrast', float(feat.contrast.min().round(2)), float(feat.contrast.max().round(2) + 0.01),
                    (float(feat.contrast.min().round(2)), float(feat.contrast.max().round(2) + 0.01)), 0.01, key='gal_con')
    margin = f4.slider('Edge margin (px)', 0.0, 27.0, (0.0, 27.0), 0.5, key='gal_margin')
    g1, g2 = st.columns([1, 1])
    order = g1.selectbox('Sort by', ['image index', 'hardest first (combined rank)', 'smallest first',
                                     'lowest contrast first', 'most clutter first'], key='gal_sort')
    m = feat[feat.class_name.isin(cls) & feat.size_px.between(*size) & feat.contrast.between(*con)
             & feat.border_margin_px.between(*margin)]
    key = {'image index': ('image_index', True), 'hardest first (combined rank)': ('difficulty_combined', False),
           'smallest first': ('size_px', True), 'lowest contrast first': ('contrast', True),
           'most clutter first': ('clutter_near_max', False)}[order]
    m = m.sort_values(key[0], ascending=key[1])
    pages = max(1, int(np.ceil(len(m) / 18)))
    page = g2.number_input(f'Page (of {pages})', 1, pages, 1, key='gal_page')
    st.caption(f'{len(m):,} of 6,000 images match. Green dashed box = the generator\'s label.')
    sel = m.iloc[(page - 1) * 18: page * 18]
    show_grid(sel.image_index.tolist(), captions=[f"#{r.image_index} · {r.class_name} · {r.size_px:.1f} px · contrast "
                                                  f"{r.contrast:.2f}" for r in sel.itertuples()])
    with st.expander('Table of the matching images'):
        st.dataframe(m[['image_index', 'class_name', 'size_px', 'x_centre_px', 'y_centre_px', 'border_margin_px', 'contrast',
                        'cnr', 'clutter_near_max', 'difficulty_combined']].round(3), hide_index=True)

with tabs[2]:
    st.markdown('**Two views of difficulty.** The Phase 1 indicators come from the generator\'s ground truth alone '
                '(no model). The recorded validation predictions show where trained models actually fail.')
    left, right = st.columns(2)
    with left:
        st.subheader('Phase 1 indicators (no model)')
        crit = st.selectbox('Criterion', ['combined rank', 'smallest objects', 'lowest contrast', 'most clutter nearby',
                                          'closest to an edge'], key='hard_crit')
        col, asc = {'combined rank': ('difficulty_combined', False), 'smallest objects': ('size_px', True),
                    'lowest contrast': ('contrast', True), 'most clutter nearby': ('clutter_near_max', False),
                    'closest to an edge': ('border_margin_px', True)}[crit]
        h = feat.sort_values(col, ascending=asc).head(12)
        show_grid(h.image_index.tolist(), cols=4, captions=[f'#{r.image_index} · {r.size_px:.1f} px · contrast {r.contrast:.2f}'
                                                            for r in h.itertuples()])
    with right:
        st.subheader('Recorded validation failures')
        vp = common.npz('val_predictions.npz')
        names = [n for n in ['recommended', 'teacher', 'combined_c', 'baseline'] if f'{n}_boxes' in vp]
        mname = st.selectbox('Model (development run, seed 0)', names, format_func=lambda n: common.SHORT[n], key='hard_model')
        _, y, B = common.training_images()
        idx = vp['val_idx']
        io = iou(vp[f'{mname}_boxes'], B[idx])
        wrong = vp[f'{mname}_logits'].argmax(1) != y[idx]
        worst = np.argsort(io)[:12]
        show_grid(idx[worst].tolist(), boxes_pred=vp[f'{mname}_boxes'][worst], cols=4,
                  captions=[f'#{idx[w]} · IoU {io[w]:.2f}' + (' · wrong class' if wrong[w] else '') for w in worst])
        st.caption(f'Trained on the other 5000 images; validation mean IoU {io.mean():.4f}, accuracy '
                   f'{1 - wrong.mean():.3f}. Blue = predicted, green dashed = true.')
    sizes = B[idx, 2] * 64
    fig = go.Figure(go.Scattergl(x=sizes, y=io, mode='markers', marker=dict(size=5, color=common.model_colour(mname), opacity=0.5),
                                 hovertemplate='size %{x:.1f} px<br>IoU %{y:.3f}<extra></extra>', name=common.SHORT[mname]))
    bins = np.arange(10, 27, 2)
    mids = (bins[:-1] + bins[1:]) / 2
    med = [np.median(io[(sizes >= a) & (sizes < b)]) for a, b in zip(bins[:-1], bins[1:])]
    fig.add_trace(go.Scatter(x=mids, y=med, mode='lines+markers', name='median per 2-px band',
                             line=dict(color=common.colour('neutral'), width=2)))
    common.tidy(fig, 360, f'Validation IoU against object size: {common.SHORT[mname]}', x='object size (px)', y='IoU')
    common.plot(fig, key='val_scatter', alt='Scatter plot of validation IoU against object size with the median per 2-px band')

with tabs[3]:
    rows = []
    for split, checks in stats['integrity_checks'].items():
        for name, v in checks.items():
            rows.append({'set': split, 'check': name, 'passed': v['passed'], 'detail': v['detail']})
    df = pd.DataFrame(rows)
    st.markdown(f"**{int(df.passed.sum())} of {len(df)} Phase 1 integrity checks pass.** These were computed once in "
                'Phase 1 (`analysis.py`); the test-set rows are descriptive checks of the generator output, no model '
                'was involved.')
    st.dataframe(df, hide_index=True,
                 column_config={'passed': st.column_config.CheckboxColumn('passed')})
    d = stats['duplicates']
    kst = stats['train_vs_test']
    c = st.columns(3)
    c[0].metric('Duplicate images (train / test / shared)',
                f"{d['duplicate_images_within_train']} / {d['duplicate_images_within_test']} / {d['images_shared_by_train_and_test']}")
    c[1].metric('Largest train-vs-test KS statistic', f"{max(kst['ks_statistic'].values()):.3f}",
                help=f"critical value at α = 0.05: {kst['ks_critical_value_alpha_0.05']:.3f}")
    c[2].metric('Validation split', '5000 / 1000', help='Stratified by class, split seed 4216, identical in every run '
                                                       '(checked by the Phase 5 audit)')

with tabs[4]:
    caps = {'fig1_sample_images.png': 'Twelve training images (fixed random sample) with their true boxes',
            'fig2_class_balance.png': 'Class balance', 'fig3_size_area_distributions.png': 'Size and area distributions',
            'fig4_box_correlation_heatmap.png': 'Correlation of the box parameters',
            'fig5_centre_distribution.png': 'Distribution of the object centres',
            'fig6_pixel_intensity.png': 'Pixel intensities: background and objects',
            'fig7_challenging_examples.png': 'The most extreme training images by each difficulty indicator'}
    for f, cap in caps.items():
        st.image(f'{common.DATA}/dataset/{f}', caption=f'{cap} (Phase 1, recorded figure)', width='stretch')
