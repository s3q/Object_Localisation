"""Page 4: every attempt (results_template.csv), every run, learning curves and the recorded decisions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common

common.require_data()
common.page_header('Experiment explorer', 'All attempts of Phases 2-4. Decisions were made on the **validation split** '
                   '(5000 / 1000 images, 3-5 seeds) with a rule fixed in advance; only the frozen configurations were '
                   'retrained on all 6000 images and **tested once**.')

st.info('**The 61 rows are attempts, not 61 tested models.** Row 0 is the unchanged course baseline. Rows with test '
        'numbers average three full-data retrains (seeds 0-2) of that configuration; rows without test numbers '
        '(ablations, two-seed screening runs) were judged on validation only. The validation result and the '
        'decision of each row are in its comment.', icon=':material/info:')

tpl = common.csv('results_template.csv')
cfgs = common.js('configs.json')
log = common.csv('experiment_log.csv')
curves = common.csv('curves.csv')

tabs = st.tabs(['Results table (61 rows)', 'All runs', 'Learning curves', 'Decisions and ablations'])

with tabs[0]:
    t = tpl.copy()
    t['phase'] = t['category'].str.extract(r'phase (\d)')[0].fillna('1').astype(int)
    t['evidence'] = np.where(t['id'] == 0, 'test, 1 run', np.where(t['mean_IoU'].notna(), 'test, 3 retrains', 'validation only'))
    c = st.columns(3)
    ph = c[0].multiselect('Phase', sorted(t.phase.unique()), default=sorted(t.phase.unique()), key='tpl_phase')
    ev = c[1].multiselect('Evidence', t.evidence.unique().tolist(), default=t.evidence.unique().tolist(), key='tpl_ev')
    kept = c[2].selectbox('Kept', ['all', 'yes', 'no'], key='tpl_kept')
    v = t[t.phase.isin(ph) & t.evidence.isin(ev)]
    if kept != 'all':
        v = v[v['kept(yes/no)'] == kept]
    st.dataframe(v[['id', 'description', 'evidence', 'mean_IoU', 'IoU_ge_0.75', 'IoU_ge_0.5', 'class_accuracy', 'parameters', 'kept(yes/no)',
                    'comment', 'training_time_s']], hide_index=True, height=520, column_config={
                        'id': st.column_config.NumberColumn('#', width=40), 'description': st.column_config.TextColumn('Attempt', width=290),
                        'comment': st.column_config.TextColumn('Validation result and decision', width='large'),
                        'evidence': st.column_config.TextColumn('Test evidence', width=115), 'kept(yes/no)': 'Kept',
                        'mean_IoU': st.column_config.NumberColumn('Test mean IoU', format='%.4f'),
                        'IoU_ge_0.75': st.column_config.NumberColumn('IoU ≥ 0.75', format='%.3f'),
                        'IoU_ge_0.5': st.column_config.NumberColumn('IoU ≥ 0.5', format='%.3f'),
                        'class_accuracy': st.column_config.NumberColumn('Accuracy', format='%.4f'),
                        'parameters': st.column_config.NumberColumn('Parameters', format='localized'),
                        'training_time_s': st.column_config.NumberColumn('Training (s)', format='%.1f')})
    st.caption('"Kept" in Phases 2-3 means the change passed the rule; in Phase 4 only the deployed model is "yes". '
               'Training times come from different hardware (named in each comment) and are not comparable across rows.')
    st.download_button('Download results_template.csv', tpl.to_csv(index=False), 'results_template.csv',
                       icon=':material/download:')

with tabs[1]:
    c = st.columns(3)
    split = c[0].radio('Split', ['dev (validation runs)', 'full (6000 images, no validation)'], key='log_split')
    phases = c[1].multiselect('Phase', sorted(log.phase.unique()), default=sorted(log.phase.unique()), key='log_phase')
    q = c[2].text_input('Configuration contains', key='log_q')
    v = log[(log.split == split.split()[0]) & log.phase.isin(phases)]
    if q:
        v = v[v.config.str.contains(q, case=False)]
    st.caption(f'{len(v)} finished runs. The validation columns are empty for full-data runs by design.')
    st.dataframe(v[['config', 'phase', 'category', 'split', 'seed', 'gpu', 'parameters', 'epochs_run', 'train_time_s',
                    'val_class_accuracy', 'val_mean_IoU', 'val_IoU_ge_0.75', 'finished']], hide_index=True, height=420)
    if split.startswith('dev') and len(v):
        fig = go.Figure(go.Scattergl(x=v.parameters, y=v.val_mean_IoU, mode='markers', text=v.config,
                                     marker=dict(size=7, color=common.colour('blue'), opacity=0.6),
                                     hovertemplate='%{text}<br>%{x:,} parameters<br>val. mean IoU %{y:.4f}<extra></extra>'))
        common.tidy(fig, 330, legend_rows=0, x='parameters (log scale)', y='validation mean IoU (one run)')
        fig.update_xaxes(type='log', tickvals=[5e3, 1e4, 2.5e4, 5e4, 1e5, 2.5e5, 5e5, 1e6], ticktext=['5k', '10k', '25k', '50k', '100k', '250k', '500k', '1M'])
        common.plot(fig, key='log_scatter', alt='Validation mean IoU of every development run against its number of parameters')

with tabs[2]:
    trainable = sorted(curves.config.unique(), key=lambda n: (cfgs[n]['phase'], n))
    default = [n for n in ['p2_baseline', 'p3_comb', 'p3_d', 'p4_s50', 'p4_s50_long'] if n in trainable]
    c = st.columns([3, 1, 1])
    chosen = c[0].multiselect('Configurations (up to 5)', trainable, default=default, key='cur_cfg', max_selections=5,
                              format_func=lambda n: f"{n}: {cfgs[n]['title'][:60]}")
    metric = c[1].selectbox('Metric', ['val_mean_IoU', 'val_class_accuracy', 'val_IoU_ge_0.75', 'train_total', 'lr'],
                            format_func=lambda m: {'val_mean_IoU': 'validation mean IoU', 'val_class_accuracy':
                                                   'validation accuracy', 'val_IoU_ge_0.75': 'validation IoU ≥ 0.75',
                                                   'train_total': 'training loss', 'lr': 'learning rate'}[m], key='cur_metric')
    seeds = c[2].toggle('Show each seed', value=True, key='cur_seeds')
    # the four key models keep their colour from the other pages; any other configuration keeps the hue it first got
    fixed = {cfg: common.MODEL_HUE[m] for m, cfg in common.CONFIG_OF.items() if m != 'recommended_int8'}
    hue_of = {n: h for n, h in st.session_state.get('cur_hues', {}).items() if n in chosen}
    for n in chosen:
        if n not in fixed and n not in hue_of:
            hue_of[n] = next(h for h in ['yellow', 'magenta', 'green', 'violet', 'red'] if h not in hue_of.values())
    st.session_state['cur_hues'] = hue_of
    fig = go.Figure()
    for name in chosen:
        d = curves[curves.config == name]
        col = common.colour(fixed.get(name) or hue_of[name])
        mean = d.groupby('epoch')[metric].mean()
        if seeds:
            for s, ds in d.groupby('seed'):
                fig.add_trace(go.Scatter(x=ds.epoch, y=ds[metric], mode='lines', line=dict(color=col, width=1),
                                         opacity=0.35, showlegend=False, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=mean.index, y=mean.values, mode='lines', name=name, line=dict(color=col, width=2.5),
                                 hovertemplate=name + '<br>epoch %{x}<br>%{y:.4f}<extra></extra>'))
    common.tidy(fig, 450, x='epoch', y={'val_mean_IoU': 'validation mean IoU', 'val_class_accuracy': 'validation accuracy', 'val_IoU_ge_0.75':
                                        'validation share with IoU ≥ 0.75', 'train_total': 'training loss', 'lr': 'learning rate'}[metric])
    if metric in ('train_total', 'lr'):
        fig.update_yaxes(type='log')
    common.plot(fig, key='curves', alt='Learning curves of the chosen configurations: one thin line per seed, thick line for the mean')
    st.caption('Thick line: mean over the development seeds; thin lines: single seeds. Validation = the fixed 1000 '
               'held-out training images (never the test set). With cosine decay the curves flatten because the '
               'learning rate reaches zero at the last epoch, not because training has converged.')

with tabs[3]:
    tables = {'Phase 2: single changes to the baseline': 'phase2_comparison.csv',
              'Phase 3 A: changes to the 30-epoch reference R': 'phase3_stageA.csv',
              'Phase 3 B: combination C and leave-one-out ablations': 'phase3_stageB.csv',
              'Phase 3 B: are the gains additive?': 'phase3_additivity.csv',
              'Phase 3 C: tuning of C (screening + finalists)': 'phase3_stageC.csv',
              'Phase 3 C: two-seed screening of ten settings': 'phase3_hp_screening.csv',
              'Phase 3 D: the teacher': 'phase3_stageD.csv',
              'Phase 4: compact students, ablations, distillation': 'phase4_comparison.csv'}
    which = st.selectbox('Decision table', list(tables), key='dec_table')
    d = common.csv(f'decisions/{tables[which]}')
    j = d[d['delta'].notna()].copy() if 'delta' in d else d.iloc[0:0]
    if len(j):
        # colour = decision (status), symbol = second channel so colour is never the only cue
        style = {'keep': ('blue', 'diamond'), 'keep (free; effect within noise)': ('aqua', 'diamond-open'),
                 'reject': ('red', 'circle'), 'reject (accuracy)': ('red', 'x'),
                 'inconclusive': ('yellow', 'square'), 'no clear benefit': ('neutral', 'circle-open'),
                 'screening (2 seeds)': ('neutral', 'triangle-up-open')}
        fig = go.Figure()
        for dec, g in j.groupby('decision'):
            hue, sym = style.get(dec, ('neutral', 'circle'))
            fig.add_trace(go.Scatter(x=g['delta'], y=g['config'], mode='markers', name=dec,
                                     error_x=dict(type='data', array=2 * g['se'], thickness=1.5),
                                     marker=dict(size=11, color=common.colour(hue), symbol=sym, line=dict(width=2, color=common.colour(hue))),
                                     customdata=np.c_[g['reference'].fillna('-'), 2 * g['se'], g['title']],
                                     hovertemplate='%{customdata[2]}<br>%{y} vs %{customdata[0]}<br>Δ %{x:+.4f} ± %{customdata[1]:.4f}'
                                                   '<extra>' + dec + '</extra>'))
        fig.add_vline(x=0, line=dict(color=common.colour('neutral'), dash='dash'))
        common.tidy(fig, max(260, 34 * len(j) + 110), x='change in validation mean IoU against its reference (bars: ± 2 SE)')
        fig.update_yaxes(autorange='reversed')
        common.plot(fig, key='forest', alt='Change in validation mean IoU with its 2-SE interval for every judged configuration')
        st.caption('Rule fixed before the experiments: keep if Δ > 2 SE and accuracy falls by at most 0.005. '
                   'Inconclusive cases of Phases 2-3 were re-run with five seeds; in Phase 4 two variants of the 7k '
                   'student stayed inconclusive at three seeds. Each row is compared with its own reference (hover a '
                   'point). Two-seed screening rows were not judged by this rule: the three largest gains were '
                   'completed to three seeds and then judged.')
    std = ['config', 'title', 'reference', 'n_seeds', 'class_accuracy_mean', 'mean_IoU_mean', 'mean_IoU_sd',
           'IoU_ge_0.75_mean', 'delta', 'se', 'decision', 'parameters']
    show = [c for c in std if c in d] if 'mean_IoU_mean' in d else list(d.columns)
    st.dataframe(d[show].round(4), hide_index=True)
    if which.startswith('Phase 3 B: are'):
        st.caption('gain_alone: effect of adding the change to R; gain_in_C: loss when it is removed from C '
                   '(leave-one-out); interaction = gain_in_C - gain_alone. Only the soft-argmax interaction exceeds '
                   '2 SE (-0.036 ± 0.017): soft-argmax and the GIoU term fix the same centre error, so their gains overlap.')
