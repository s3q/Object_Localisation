"""Page 5: accuracy against size, compute and speed (Pareto), test accuracy by seed, compression, selection rules."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common

common.require_data()
common.page_header('Model comparison and optimisation', 'How small and fast can the localiser get before it loses accuracy? '
                   'Decisions used the **validation** numbers only. The **test** numbers were measured once, after '
                   'every decision was frozen.')

REC, TEACH, C, BASE = 'p4_s50_long', 'p3_d', 'p3_comb', 'p2_baseline'
NAMES = {REC: 'Recommended', TEACH: 'Teacher D', C: 'C', BASE: 'Baseline'}
NO_SOFTARGMAX = ['p4_s25_regress', 'p4_s25_regress_cc']
METRICS = {'mean_IoU': 'mean IoU', 'IoU_ge_0.75': 'share of images with IoU ≥ 0.75', 'class_accuracy': 'class accuracy'}

sel = common.js('selection.json')
cfgs = common.js('configs.json')
val = common.csv('decisions/phase4_comparison.csv')
bench = common.csv('decisions/phase4_benchmark.csv')
test = common.csv('final/test_summary.csv')
runs_ = common.csv('final/test_results_per_run.csv')
files = common.csv('final/test_deployed_models.csv').set_index('file')
per_image = common.csv('final/test_per_image.csv')
int8 = common.csv('decisions/phase4_int8_validation.csv')

cols = [f'{m}_{k}' for m in METRICS for k in ('mean', 'sd')] + ['n_seeds']
table = (val[['config', 'parameters', 'MACs'] + cols].rename(columns={c: f'val_{c}' for c in cols})
         .merge(test[['config'] + cols].rename(columns={c: f'test_{c}' for c in cols}), on='config', how='left')
         .merge(bench[['config', 'onnx_fp32_bytes', 'onnx_fp32_median_ms', 'onnx_fp32_p95_ms', 'onnx_fp32_throughput_img_s']],
                on='config'))
table['file_KiB'] = table.onnx_fp32_bytes / 1024
table['title'] = [cfgs[c]['title'] for c in table.config]
bench = bench.set_index('config')


def pareto(d, x, y):
    """Configurations that no other one beats on both axes (smaller x, larger y)."""
    keep, best = [], -np.inf
    d = d.sort_values([x, y], ascending=[True, False])
    for name, value in zip(d['config'], d[y]):
        if value > best:
            keep.append(name)
            best = value
    return keep


t1, t2, t3, t4 = st.tabs(['Accuracy against size and speed', 'Test accuracy in detail', 'What compression saved',
                          'Selection rules'])

# ------------------------------------------------------------------------------------------------ Pareto
with t1:
    c = st.columns([1.5, 1.2, 1.2, 1.1], vertical_alignment='bottom')
    ev = c[0].segmented_control('Evidence', ['Validation', 'Test'], default='Validation', required=True, key='par_ev',
                                help='Validation: 3-5 development seeds, used for selection. Test: mean of 3 retrains on '
                                     'all 6000 images, measured once after the freeze.')
    metric = c[1].selectbox('Vertical axis', list(METRICS), format_func=lambda m: METRICS[m], key='par_metric')
    xkey = c[2].selectbox('Horizontal axis', ['parameters', 'file_KiB', 'MACs', 'onnx_fp32_median_ms'], key='par_x',
                          format_func=lambda k: {'parameters': 'parameters', 'file_KiB': 'ONNX FP32 file (KiB)',
                                                 'MACs': 'multiply-accumulates per image',
                                                 'onnx_fp32_median_ms': 'CPU latency (ms, median)'}[k])
    ablations = c[3].toggle('Include ablations', key='par_abl', help='The two 25k students without the soft-argmax head '
                            '(validation only, mean IoU 0.31 and 0.69)')
    pre = 'val' if ev == 'Validation' else 'test'
    common.evidence('val' if pre == 'val' else 'test3', *(['bench'] if xkey == 'onnx_fp32_median_ms' else []))
    d = table if ablations else table[~table.config.isin(NO_SOFTARGMAX)]
    d = d[d[f'{pre}_mean_IoU_mean'].notna()].copy()
    y = f'{pre}_{metric}_mean'
    d['ok'] = d[f'{pre}_class_accuracy_mean'] >= 0.99
    frontier = pareto(d[d.ok], xkey, y)
    fig = go.Figure()
    if metric == 'mean_IoU' and pre == 'val':
        best = sel['best_val_mean_IoU']
        fig.add_hrect(y0=max(best - 0.010, 0.90), y1=best + 0.004, fillcolor=common.colour('blue'), opacity=0.10, line_width=0)
        fig.add_hline(y=best - 0.010, line=dict(color=common.colour('blue'), dash='dot', width=1),
                      annotation_text=f'selection zone: within 0.010 of the best ({best - 0.010:.3f})',
                      annotation_position='bottom right', annotation_font_size=11)
    f = d.set_index('config').loc[frontier].reset_index()
    fig.add_trace(go.Scatter(x=f[xkey], y=f[y], mode='lines', line=dict(color=common.colour('neutral'), width=1.5, dash='dash'),
                             name='Pareto front (accuracy ≥ 0.99)', hoverinfo='skip'))
    hover = ('%{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]:,} parameters · %{customdata[3]:.0f} KiB · '
             '%{customdata[4]:.3f} ms<br>' + METRICS[metric] + ' %{y:.4f}<br>class accuracy %{customdata[5]:.3f}<extra></extra>')

    def cdata(g):
        return np.stack([g.config, g.title, g.parameters, g.file_KiB, g.onnx_fp32_median_ms, g[f'{pre}_class_accuracy_mean']], 1)

    others = d[~d.config.isin(NAMES)]
    for ok, sym, lab in [(True, 'circle', 'other configuration'), (False, 'circle-open', 'accuracy below 0.99 (not eligible)')]:
        g = others[others.ok == ok]
        if len(g):
            fig.add_trace(go.Scatter(x=g[xkey], y=g[y], mode='markers', name=lab, customdata=cdata(g), hovertemplate=hover,
                                     marker=dict(size=9, color=common.colour('neutral' if not ok else 'context'), symbol=sym,
                                                 line=dict(width=1.5 if not ok else 0.5, color=common.colour('neutral')))))
    for cfg, hue, sym, size, pos in [(REC, 'blue', 'star', 19, 'top center'), (TEACH, 'aqua', 'diamond', 14, 'top center'),
                                     (C, 'orange', 'square', 12, 'middle left'), (BASE, 'neutral', 'square', 12, 'middle left')]:
        g = d[d.config == cfg]
        fig.add_trace(go.Scatter(x=g[xkey], y=g[y], mode='markers+text', text=[NAMES[cfg] + '  ' if 'left' in pos else NAMES[cfg]], textposition=pos, name=NAMES[cfg],
                                 customdata=cdata(g), hovertemplate=hover, showlegend=False, textfont=dict(size=13),
                                 error_y=dict(type='data', array=g[f'{pre}_{metric}_sd'], thickness=1.2, width=4),
                                 marker=dict(size=size, color=common.colour(hue), symbol=sym, line=dict(width=1, color='white'))))
    xlab = {'parameters': 'parameters (log scale)', 'file_KiB': 'ONNX FP32 file size, KiB (log scale)',
            'MACs': 'multiply-accumulates per image (log scale)', 'onnx_fp32_median_ms': 'CPU latency per image, ms'}[xkey]
    common.tidy(fig, 540, x=xlab, y=f'{ev.lower()} {METRICS[metric]}')
    ticks = {'parameters': ([5e3, 1e4, 2.5e4, 5e4, 1e5, 2.5e5, 5e5], ['5k', '10k', '25k', '50k', '100k', '250k', '500k']),
             'file_KiB': ([30, 60, 100, 200, 500, 1000, 2000], ['30', '60', '100', '200', '500', '1000', '2000']),
             'MACs': ([2e6, 5e6, 1e7, 2e7, 4e7], ['2 M', '5 M', '10 M', '20 M', '40 M'])}
    if xkey in ticks:
        fig.update_xaxes(type='log', tickvals=ticks[xkey][0], ticktext=ticks[xkey][1])
    common.plot(fig, key='pareto', alt=f'Scatter plot of {ev.lower()} {METRICS[metric]} against {xlab} for '
                f'{len(d)} configurations; the recommended model and the teacher are on the Pareto front.')
    r_, t_ = d[d.config == REC].iloc[0], d[d.config == TEACH].iloc[0]
    what = {'parameters': 'parameters', 'file_KiB': 'file space', 'MACs': 'arithmetic', 'onnx_fp32_median_ms': 'time'}[xkey]
    st.markdown(f"**Reading the chart.** The teacher needs **{t_[xkey] / r_[xkey]:.1f} times** the {what} of the recommended model. "
                f"Its {ev.lower()} {METRICS[metric]} is {t_[y]:.4f}, against {r_[y]:.4f} for the recommended model. Hollow points "
                'have a class accuracy below 0.99: they may localise well, but they confuse the shapes, so the rule excludes them.')
    with st.expander('The points as a table'):
        show = d.assign(front=d.config.isin(frontier))[['config', 'title', 'parameters', 'file_KiB', 'MACs', 'onnx_fp32_median_ms',
                                                        f'{pre}_class_accuracy_mean', f'{pre}_mean_IoU_mean',
                                                        f'{pre}_mean_IoU_sd', f'{pre}_IoU_ge_0.75_mean', f'{pre}_n_seeds', 'front']]
        st.dataframe(show.sort_values('parameters').round(4), hide_index=True,
                     column_config={'front': st.column_config.CheckboxColumn('Pareto front'),
                                    'MACs': st.column_config.NumberColumn(format='%d'),
                                    'onnx_fp32_median_ms': st.column_config.NumberColumn('latency (ms)', format='%.3f')})
    st.caption('The 22 configurations of the compression study (Phase 4) with the baseline, C and the teacher. Two ablations have '
               'no test numbers: they were judged on validation only. Latency: ONNX Runtime FP32, batch 1, 1 thread, Ryzen 5 7600X.')

# ------------------------------------------------------------------------------------------------ test detail
with t2:
    common.evidence('test3', 'testfile')
    metric2 = st.segmented_control('Metric', list(METRICS), format_func=lambda m: METRICS[m], default='mean_IoU', required=True,
                                   key='test_metric')
    rows = [(BASE, 'baseline', 'Baseline (549k)'), (C, 'combined_c', 'C (548k)'), (TEACH, 'teacher', 'Teacher D (597k)'),
            (REC, 'recommended', 'Recommended (44k)')]
    ts = test.set_index('config')
    fig = go.Figure()
    for i, (cfg, app, lab) in enumerate(rows):
        g = runs_[runs_.config == cfg].sort_values('seed')
        fig.add_trace(go.Scatter(x=g[metric2], y=[lab] * len(g), mode='markers', name='one retrain (seeds 0-2)', showlegend=i == 0,
                                 legendgroup='s', customdata=g.seed, marker=dict(size=9, color=common.model_colour(app), opacity=0.45),
                                 hovertemplate=lab + '<br>seed %{customdata}<br>%{x:.4f}<extra></extra>'))
        fig.add_trace(go.Scatter(x=[ts.loc[cfg, f'{metric2}_mean']], y=[lab], mode='markers+text', showlegend=i == 0,
                                 name='mean of 3 retrains ± SD', legendgroup='m', text=[f"{ts.loc[cfg, f'{metric2}_mean']:.4f}"],
                                 textposition='top center', error_x=dict(type='data', array=[ts.loc[cfg, f'{metric2}_sd']], thickness=2),
                                 marker=dict(size=14, symbol='diamond', color=common.model_colour(app), line=dict(width=1, color='white')),
                                 hovertemplate=lab + '<br>mean %{x:.4f}<extra></extra>'))
        s0 = g[g.seed == 0][metric2]
        fig.add_trace(go.Scatter(x=s0, y=[lab], mode='markers', showlegend=i == 0, name='packaged ONNX file (seed 0)', legendgroup='f',
                                 marker=dict(size=19, symbol='circle-open', color=common.colour('neutral'), line=dict(width=2)),
                                 hovertemplate=lab + '<br>packaged file (seed 0)<br>%{x:.4f}<extra></extra>'))
    fig.add_trace(go.Scatter(x=[files.loc['models/recommended_int8.onnx', metric2]], y=['Recommended INT8'], mode='markers+text',
                             text=[f"{files.loc['models/recommended_int8.onnx', metric2]:.4f}"], textposition='top center',
                             showlegend=False, marker=dict(size=19, symbol='circle-open', color=common.model_colour('recommended_int8'),
                                                           line=dict(width=2)),
                             hovertemplate='INT8 file (seed 0 only)<br>%{x:.4f}<extra></extra>'))
    common.tidy(fig, 420, x=f'test {METRICS[metric2]}')
    fig.update_yaxes(autorange='reversed')
    common.plot(fig, key='test_strip', alt='Dot plot of the test results of every retrain, the three-seed mean and the packaged file '
                                           'for baseline, C, recommended, teacher and INT8.')
    dep, mean = files.loc['models/recommended.onnx', 'mean_IoU'], ts.loc[REC, 'mean_IoU_mean']
    st.markdown(f"**Two correct numbers for the recommended model.** The recipe scores **{mean:.4f} ± {ts.loc[REC, 'mean_IoU_sd']:.4f}** "
                f"(three retrains). The packaged file is seed 0 and scores **{dep:.4f}**. Use the first to compare methods and the "
                'second to describe the file. Seed 0 was fixed for deployment before the test, not picked afterwards.')
    st.page_link('views/classification.py', label='Precision, recall, F1 and confusion matrices of these models', icon=':material/fact_check:')
    a, b = st.columns(2)
    app_rows = [('baseline', 'Baseline'), ('combined_c', 'C'), ('recommended', 'Recommended'), ('teacher', 'Teacher D')]
    grid = np.round(np.arange(0.5, 1.0001, 0.01), 2)
    fig = go.Figure()
    hits = {}
    for app, lab in app_rows:
        io = per_image[[f'{app}_s{s}_iou' for s in (0, 1, 2)]].to_numpy()
        hits[lab] = [(io >= t).mean() for t in grid]
        fig.add_trace(go.Scatter(x=grid, y=hits[lab], mode='lines', name=lab, line=dict(color=common.model_colour(app), width=2.5),
                                 hovertemplate=lab + '<br>IoU ≥ %{x:.2f}: %{y:.1%} of images<extra></extra>'))
    fig.add_vline(x=0.75, line=dict(color=common.colour('neutral'), dash='dot', width=1))
    common.tidy(fig, 390, 'Share of test images above an IoU threshold', x='IoU threshold', y='share of images', yaxis_tickformat='.0%')
    with a:
        common.plot(fig, key='test_thresholds', alt='Share of test images whose IoU is at least the threshold, 0.5 to 1.0, for four models.')
    fig = go.Figure()
    bands = np.arange(10, 27, 2)
    mids = (bands[:-1] + bands[1:]) / 2
    for app, lab in app_rows:
        io = per_image[[f'{app}_s{s}_iou' for s in (0, 1, 2)]].mean(axis=1)
        v = [io[(per_image.size_px >= lo) & (per_image.size_px < hi)].mean() for lo, hi in zip(bands[:-1], bands[1:])]
        fig.add_trace(go.Scatter(x=mids, y=v, mode='lines+markers', name=lab, line=dict(color=common.model_colour(app), width=2.5),
                                 hovertemplate=lab + '<br>%{x:.0f} px objects: mean IoU %{y:.3f}<extra></extra>'))
    common.tidy(fig, 390, 'Test mean IoU by object size', x='object size (px, 2-px bands)', y='mean IoU')
    with b:
        common.plot(fig, key='test_size', alt='Mean test IoU in 2-pixel object-size bands for four models; small objects are hardest.')
    thr = pd.DataFrame({'model': list(hits), **{f'IoU ≥ {t:.2f}': [hits[k][int(round((t - 0.5) * 100))] for k in hits]
                                                for t in (0.5, 0.75, 0.85, 0.9, 0.95)}})
    st.dataframe(thr, hide_index=True, column_config={k: st.column_config.NumberColumn(k, format='percent') for k in thr.columns[1:]})
    i90 = int(round((0.90 - 0.5) * 100))
    st.caption('Computed from the saved per-image results of the single test evaluation, averaged over the three retrains. At 0.75 C, the '
               f"recommended model and the teacher all reach 100 %. Stricter thresholds separate them: at 0.90 they reach {hits['C'][i90]:.1%}, "
               f"{hits['Recommended'][i90]:.1%} and {hits['Teacher D'][i90]:.1%}.")

# ------------------------------------------------------------------------------------------------ compression
with t3:
    common.evidence('bench', 'test3')
    b0, b1 = bench.loc[BASE], bench.loc[REC]
    v4 = val.set_index('config')
    share = pd.DataFrame([('Parameters', b1.parameters / b0.parameters, f'{int(b0.parameters):,} → {int(b1.parameters):,}'),
                          ('ONNX FP32 file', b1.onnx_fp32_bytes / b0.onnx_fp32_bytes,
                           f'{b0.onnx_fp32_bytes / 1024:,.0f} → {b1.onnx_fp32_bytes / 1024:,.0f} KiB'),
                          ('CPU latency', b1.onnx_fp32_median_ms / b0.onnx_fp32_median_ms,
                           f'{b0.onnx_fp32_median_ms:.3f} → {b1.onnx_fp32_median_ms:.3f} ms'),
                          ('Multiply-accumulates', v4.loc[REC, 'MACs'] / v4.loc[BASE, 'MACs'],
                           f"{v4.loc[BASE, 'MACs'] / 1e6:.2f} → {v4.loc[REC, 'MACs'] / 1e6:.2f} M")], columns=['what', 'left', 'text'])
    a, b = st.columns([3, 2], gap='large')
    fig = go.Figure(go.Bar(x=share.left, y=share.what, orientation='h', marker_color=common.model_colour('recommended'),
                           hovertemplate='%{y}: %{x:.1%} of the baseline<extra></extra>', showlegend=False))
    fig.add_trace(go.Scatter(x=[1.04] * len(share), y=share.what, mode='text', textposition='middle right', cliponaxis=False, showlegend=False,
                             text=[f'<b>{v:.1%}</b>  ({t})' for v, t in zip(share.left, share.text)], hoverinfo='skip'))
    fig.add_vline(x=1, line=dict(color=common.colour('neutral'), dash='dot', width=1))
    fig.update_layout(height=290, margin=dict(t=44, r=10, b=30, l=10), title='What is left of the baseline in the recommended model',
                      xaxis=dict(range=[0, 1.95], tickvals=[0, 0.25, 0.5, 0.75, 1], ticktext=['0', '25 %', '50 %', '75 %', 'baseline'], showgrid=False),
                      yaxis=dict(autorange='reversed', showgrid=False))
    with a:
        common.plot(fig, key='left_bar', alt='Recommended model as a share of the baseline: 8 percent of the parameters and the file, '
                                             '74 percent of the latency, 95 percent of the multiply-accumulates.')
    with b:
        st.markdown('**Compression removed storage, not arithmetic.** In the baseline, 95.6 % of the parameters sit in one dense '
                    'layer that does only 5 % of the computation. The soft-argmax head made that layer unnecessary, so it could '
                    'shrink from 524,416 to 20,560 parameters. The convolutions, which do almost all the work, are unchanged.')
        st.markdown('That is why the file is about **12 times smaller** but a prediction is only **1.4 times faster**.')
    keep = [(BASE, 'baseline'), (C, 'combined_c'), (TEACH, 'teacher'), (REC, 'recommended')]
    q = int8.groupby('config')[['onnx_fp32_mean_IoU', 'onnx_int8_mean_IoU']].mean()
    rows = []
    for cfg, app in keep:
        r = bench.loc[cfg]
        rows.append({'model': common.SHORT[app], 'test mean IoU': ts.loc[cfg, 'mean_IoU_mean'], 'evidence': '3 retrains',
                     'parameters': int(r.parameters), 'file (KiB)': r.onnx_fp32_bytes / 1024, 'file, × smaller': b0.onnx_fp32_bytes / r.onnx_fp32_bytes,
                     'MACs (M)': v4.loc[cfg, 'MACs'] / 1e6, 'latency (ms)': r.onnx_fp32_median_ms, 'p95 (ms)': r.onnx_fp32_p95_ms,
                     'images/s (batch)': r.onnx_fp32_throughput_img_s})
    rows.append({'model': common.SHORT['recommended_int8'], 'test mean IoU':
                 files.loc['models/recommended_int8.onnx', 'mean_IoU'], 'evidence': '1 file (seed 0)', 'parameters': int(b1.parameters),
                 'file (KiB)': files.loc['models/recommended_int8.onnx', 'size_bytes'] / 1024,
                 'file, × smaller': b0.onnx_fp32_bytes / files.loc['models/recommended_int8.onnx', 'size_bytes'],
                 'MACs (M)': v4.loc[REC, 'MACs'] / 1e6, 'latency (ms)': b1.onnx_int8_median_ms, 'p95 (ms)': b1.onnx_int8_p95_ms,
                 'images/s (batch)': b1.onnx_int8_throughput_img_s})
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        'test mean IoU': st.column_config.NumberColumn(format='%.4f'), 'parameters': st.column_config.NumberColumn(format='localized'),
        'file (KiB)': st.column_config.NumberColumn(format='%.1f'), 'file, × smaller': st.column_config.NumberColumn(format='%.1f×'),
        'MACs (M)': st.column_config.NumberColumn(format='%.2f'), 'latency (ms)': st.column_config.NumberColumn(format='%.3f'),
        'p95 (ms)': st.column_config.NumberColumn(format='%.3f'), 'images/s (batch)': st.column_config.NumberColumn(format='%d')})
    st.caption('Latency: batch 1, 1 thread. Throughput: batch 256, 1 thread. Multiply-accumulates are the same for INT8, but done on 8-bit integers.')
    st.subheader('Two ideas that did not help')
    a, b = st.columns(2, gap='large')
    with a.container(border=True):
        st.markdown('**INT8 quantisation: rejected**')
        rec_q = q.loc[REC]
        st.markdown(f"- Validation mean IoU {rec_q.onnx_fp32_mean_IoU:.4f} → {rec_q.onnx_int8_mean_IoU:.4f}: a drop of "
                    f"**{rec_q.onnx_fp32_mean_IoU - rec_q.onnx_int8_mean_IoU:.4f}** against a limit of 0.005 fixed in advance.\n"
                    f"- **Slower** here: {b1.onnx_int8_median_ms:.3f} against {b1.onnx_fp32_median_ms:.3f} ms. Quantise and dequantise steps "
                    'cost more than the cheaper arithmetic saves in a model this small.\n'
                    f"- Smaller: {files.loc['models/recommended_int8.onnx', 'size_bytes'] / 1024:.1f} KiB, but the 180 KiB file already meets the target.")
    with b.container(border=True):
        st.markdown('**Knowledge distillation: rejected**')
        kd, di = v4.loc['p4_s50_kd'], v4.loc['p4_s50']
        st.markdown(f"- Validation mean IoU of the 44k student {di.mean_IoU_mean:.4f} → **{kd.mean_IoU_mean:.4f}** with a teacher "
                    f"(Δ {kd.delta:+.4f} ± {2 * kd.se:.4f}).\n"
                    f"- Class accuracy rose ({di.class_accuracy_mean:.3f} → {kd.class_accuracy_mean:.3f}), but the soft-label term took "
                    'gradient share away from the box losses.\n'
                    '- The labels are exact in synthetic data, so the teacher\'s boxes added no information. Training the student '
                    'longer (60 epochs, batch 32) worked instead: +0.019.')

# ------------------------------------------------------------------------------------------------ rules
with t4:
    common.evidence('val')
    st.markdown('**Deployment rule, written before any compact model was trained:** choose the *smallest* model with validation mean '
                f"IoU ≥ 0.90 that is within 0.010 of the best model ({sel['best_val_mean_IoU']:.4f}) and has class accuracy ≥ 0.99.")
    e = table[table.config.str.startswith('p4_')].sort_values('parameters')
    gap = sel['best_val_mean_IoU'] - e.val_mean_IoU_mean
    tests = {'IoU ≥ 0.90': e.val_mean_IoU_mean >= 0.90, 'within 0.010': gap <= 0.010, 'accuracy ≥ 0.99': e.val_class_accuracy_mean >= 0.99}
    good = tests['IoU ≥ 0.90'] & tests['within 0.010'] & tests['accuracy ≥ 0.99']
    ok = e[good]
    st.success(f"{len(ok)} of {len(e)} compact models {'passes' if len(ok) == 1 else 'pass'} all three conditions: "
               + ', '.join(f'**{r.config}** ({r.parameters:,} parameters)' for r in ok.itertuples()) + '. It is the recommended model.',
               icon=':material/check_circle:')
    st.dataframe(pd.DataFrame({'configuration': e.config, 'parameters': e.parameters, 'mean IoU': e.val_mean_IoU_mean, 'below the best by': gap,
                               'accuracy': e.val_class_accuracy_mean, **{k: v.map({True: 'yes', False: 'no'}) for k, v in tests.items()},
                               'eligible': good.map({True: 'YES', False: 'no'}), 'description': e.title}), hide_index=True, height=420, column_config={
        'configuration': st.column_config.TextColumn(width=130), 'parameters': st.column_config.NumberColumn(format='localized'),
        **{k: st.column_config.NumberColumn(format='%.4f') for k in ('mean IoU', 'accuracy', 'below the best by')},
        'description': st.column_config.TextColumn(width='large')})
    st.caption('All values: validation, mean over 3 seeds.')
    with st.expander('A correction that was recorded openly'):
        st.markdown('"The best model" was first read as the best *compact* model, which pointed to `p4_s50`. The code fixed before '
                    'Phase 4 compares with the best model *overall*, the teacher. Under that reading no compact model qualified at that '
                    'point, and `p4_s50` was the fallback choice from the Pareto front. The longer training recipe was then tested once on it, '
                    'as planned. The result, `p4_s50_long`, satisfies the coded rule directly, and it is also the choice under the '
                    'first reading. Details: Phase 4 results, section 7.2, and Phase 5 verification, section 4.3.')
    st.markdown('**Rule for keeping a change (Phases 2-4):** keep it if the gain in validation mean IoU exceeds 2 standard errors '
                'over the seeds and class accuracy falls by at most 0.005.')
    st.markdown('**Rule for INT8:** deploy the quantised file only if it loses at most 0.005 validation mean IoU. It lost '
                f"{q.loc[REC].onnx_fp32_mean_IoU - q.loc[REC].onnx_int8_mean_IoU:.4f}, so the FP32 file is deployed.")
