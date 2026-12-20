"""Page 6: confusion matrices, precision, recall and F1 of the frozen models, calculated from their saved predictions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common

common.require_data()
common.page_header('Classification metrics', 'Does a model name the right shape, and which shapes does it confuse? Every number comes from the **saved '
                   'predictions** of the frozen models. The metrics were added after the freeze: they describe the models and changed no decision.')

runs_, per, summary = (common.csv(f'classification/{n}.csv') for n in ('runs', 'per_class', 'summary'))
CLASSES = list(common.CLASSES)
COUNTS = [f'{a}>{b}' for a in CLASSES for b in CLASSES]                 # columns of the matrix: true>predicted
APP = {common.CONFIG_OF[a]: a for a in ('recommended', 'teacher', 'combined_c', 'baseline')}
INT8 = 'models/recommended_int8.onnx'
ROLE = {'p4_s50_long': ('recommended', 'green'), 'p3_d': ('most accurate', 'gray'), 'p3_comb': ('combined changes', 'gray'), 'p2_baseline': ('reference', 'gray')}
STEPS = {'light': ['#f1f6fc', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'],
         'dark': ['#1a222d', '#14345f', '#17478a', '#1757ac', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7']}
FAIL = summary[(summary.split == 'validation') & summary.rejected_for.fillna('').str.contains('class accuracy')].config.tolist()

# ------------------------------------------------------------------------------------------------ choices for the whole page
c = st.columns([1.1, 2.6], vertical_alignment='bottom')
split = c[0].segmented_control('Evidence', ['test', 'validation'], format_func=str.capitalize, default='test', required=True, key='cls_split',
                               help='Test: every model was retrained on all 6000 training images and evaluated once on the 1000 test images, after the freeze. '
                                    'Validation: development models, trained on 5000 images, on the 1000 images held out for decisions.')
more = c[1].toggle('Offer the experiments of Phases 2 and 3 as well', key='cls_more')
common.evidence('test3' if split == 'test' else 'val', 'derived')
st.caption('These models were trained on all 6000 training images.' if split == 'test' else 'These models were trained on 5000 images. They are not the '
           'models behind the test results, so the two views can differ by chance, most of all for the unstable small models.')

info = summary[summary.split == split].set_index('config')
runs_, per = runs_[runs_.split == split], per[per.split == split]
ORDER = [[*APP], *(summary[summary.group == g].config.unique() for g in ('failed', 'compact', 'repair', 'ablation')), [INT8], *([summary[summary.group == 'experiment'].config.unique()] if more else [])]
options = [x for group in ORDER for x in group if x in info.index]


def name(config):
    if config in APP:
        return common.SHORT[APP[config]]
    return info.label[config] if config == INT8 else f'{info.label[config]} ({config})'


def hue(config):
    return common.model_colour(APP[config]) if config in APP else common.model_colour('recommended_int8') if config == INT8 else common.colour('neutral')


def ink(v, steps):
    """Black or white text, whichever has more contrast on the colour that the scale `steps` gives to the share v."""
    i = min(int(v * (len(steps) - 1)), len(steps) - 2)
    low, high = (np.array([int(s[k:k + 2], 16) for k in (1, 3, 5)]) / 255 for s in steps[i:i + 2])
    c = low + (high - low) * (v * (len(steps) - 1) - i)
    light = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]
    return '#ffffff' if 1.05 / (light + 0.05) > (light + 0.05) / 0.0555 else '#101010'


def shares(M, by):
    """Mean over the runs of each run's matrix, as shares of the rows (true class) or columns (predicted class)."""
    total = M.sum(2 if by == 'true' else 1, keepdims=True)
    return np.divide(M, total, out=np.zeros(M.shape), where=total > 0).mean(0)


def heat(M, by, height, small=False, title=None):
    """Confusion matrix of one or several runs. by: 'true' (recall on the diagonal), 'predicted' (precision) or 'counts'."""
    n = M.sum(0)
    p = shares(M, 'true' if by == 'counts' else by)
    if small:
        text = [[f'{100 * v:.1f}' if 0 < v < 1 else f'{100 * v:.0f}' for v in row] for row in p]
    elif by == 'counts':
        text = [[f'<b>{k:,}</b>' if k else '0' for k in row] for row in n]
    else:
        text = [[f'<b>{v:.1%}</b><br>{k:,}' if k else '0' for v, k in zip(*rows)] for rows in zip(p, n)]
    whole = (n.sum(1) if by != 'predicted' else n.sum(0))
    tip = [[f'true: {CLASSES[i]}, predicted: {CLASSES[j]}<br>{n[i, j]:,} of {whole[i if by != "predicted" else j]:,} '
            + (f'images called {CLASSES[j]}' if by == 'predicted' else f'true {CLASSES[i]}s') + f' ({p[i, j]:.2%})' for j in range(3)] for i in range(3)]
    steps = STEPS[common.theme()]
    fig = go.Figure(go.Heatmap(z=p, x=CLASSES, y=CLASSES, customdata=tip, hovertemplate='%{customdata}<extra></extra>', zmin=0, zmax=1, xgap=3, ygap=3, showscale=False,
                               colorscale=[[i / (len(steps) - 1), s] for i, s in enumerate(steps)]))
    fig.add_trace(go.Scatter(x=CLASSES * 3, y=np.repeat(CLASSES, 3), text=sum(text, []), mode='text', hoverinfo='skip', showlegend=False,
                             textfont=dict(size=13 if small else 15, color=[ink(v, steps) for v in p.ravel()])))
    fig.update_xaxes(title=None if small else 'predicted class', showgrid=False, side='bottom', constrain='domain')
    fig.update_yaxes(title=None if small else 'true class', showgrid=False, autorange='reversed', scaleanchor='x', constrain='domain', constraintoward='top')
    fig.update_layout(height=height, title=dict(text=title, font=dict(size=14)) if title else None, margin=dict(t=38 if title else 8, b=30 if small else 46, l=10, r=10), dragmode=False)
    return fig


def recognised(M):
    """Plain sentence for screen readers: how much of each class is recognised."""
    r = np.diag(shares(M, 'true'))
    return ', '.join(f'{v:.1%} of the {k}s' for v, k in zip(r, CLASSES))


def stack(d):
    return d[COUNTS].to_numpy().reshape(-1, 3, 3)


def badge(config):
    reason = info.rejected_for.fillna('')[config]
    if config in ROLE:
        st.badge(ROLE[config][0], color=ROLE[config][1])
    elif reason:
        st.badge(f'rejected for {reason}', color='red', help='Conditions of the deployment rule that this model missed on validation: class accuracy ≥ 0.99; '
                 'mean IoU ≥ 0.90 and within 0.010 of the best model. INT8 file: at most 0.005 below the normal file.')
    else:
        st.badge({'ablation': 'ablation', 'experiment': 'experiment'}.get(info.group[config], 'model'), color='gray')


one, many, notes = st.tabs(['Confusion matrix and report', 'Compare models', 'Definitions and limits'])

# ------------------------------------------------------------------------------------------------ one or two models
MATRIX = {'true': 'Recall (rows)', 'predicted': 'Precision (columns)', 'counts': 'Counts'}


def card(config, side):
    d = runs_[runs_.config == config]
    with st.container(horizontal=True, vertical_alignment='center', gap='small'):
        st.markdown(f'**{name(config)}**')
        badge(config)
    word = 'retrains' if split == 'test' else 'seeds'
    labels = {'all': f'mean of {len(d)} {word}', 'file': 'the packaged file (seed 0)', **{r: r + (' (the packaged file)' if split == 'test' and config in APP and r == 'seed 0' else '') for r in d.run if r != 'file'}}
    run = st.selectbox('Training run', (['all'] if len(d) > 1 else []) + d.run.tolist(), format_func=labels.get, key=f'cls_run_{side}')
    e = d if run == 'all' else d[d.run == run]
    M = stack(e)
    n = M.sum(0)
    spread = {k: f'± {e[k].std(ddof=1):.4f} (SD)' if len(e) > 1 else None for k in ('accuracy', 'macro_f1')}
    m = st.columns(3)
    m[0].metric('Accuracy', f'{e.accuracy.mean():.4f}', spread['accuracy'], delta_color='off', delta_arrow='off')
    m[1].metric('Macro F1', f'{e.macro_f1.mean():.4f}', spread['macro_f1'], delta_color='off', delta_arrow='off', help='The plain mean of the F1 scores of the three classes')
    m[2].metric('Wrong', f'{e.wrong.sum():,}', f'of {e.images.sum():,} predictions', delta_color='off', delta_arrow='off')
    common.plot(heat(M, by, 350), key=f'cls_matrix_{side}', bar=False, alt=f'{name(config)} on the {split} images recognises {recognised(M)}')
    q = per[(per.config == config) & per.run.isin(e.run)].groupby('class')[['precision', 'recall', 'f1', 'support']].mean().loc[CLASSES]
    t = pd.concat([q, pd.DataFrame({f'{a} average': [e[f'{a}_{k}'].mean() for k in ('precision', 'recall', 'f1')] + [q.support.sum()] for a in ('macro', 'weighted')},
                                   index=q.columns).T]).rename(columns={'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1', 'support': 'Support'})
    st.table(t.style.format({'Precision': '{:.4f}', 'Recall': '{:.4f}', 'F1': '{:.4f}', 'Support': '{:.0f}'}),
             alt=f'Classification report of {name(config)} on the {split} images: precision, recall, F1 and support of each class')
    off = sorted(((n[i, j], CLASSES[i], CLASSES[j]) for i in range(3) for j in range(3) if i != j and n[i, j]), reverse=True)
    st.markdown('**Mistakes:** ' + (', '.join(f'{a} called {b} ({k:,})' for k, a, b in off[:3]) + (' and others' if len(off) > 3 else '') if off else 'none') + '.'
                + (f' The runs differ widely: macro F1 from {e.macro_f1.min():.3f} to {e.macro_f1.max():.3f}.' if len(e) > 1 and e.macro_f1.std(ddof=1) > 0.02 else ''))
    text = '\n'.join(f'{name(config)}, {split} images, {r}\n{reports[split][config][r]}' for r in e.run)
    with st.expander('The same report as scikit-learn prints it', icon=':material/description:'):
        st.code(text, language=None)
    st.download_button('Download report (.txt)', text, f"classification_report_{config.replace('/', '_')}_{split}.txt", icon=':material/download:', key=f'cls_dl_{side}')


with one:
    reports = common.js('classification/reports.json')
    c = st.container(horizontal=True, vertical_alignment='bottom')
    first = c.selectbox('Model', options, format_func=name, key='cls_a', width=250)
    second = c.selectbox('Compare with', ['(none)'] + options, format_func=lambda x: x if x == '(none)' else name(x), index=1 + options.index('p4_s25'), key='cls_b', width=250)
    by = c.segmented_control('Cells show', list(MATRIX), format_func=MATRIX.get, default='true', required=True, key='cls_by',
                                help='Normalised by row, the share of each true class: rows add up to 100 % and the diagonal is the recall. Normalised by column, the '
                                     'share of each predicted class: columns add up to 100 % and the diagonal is the precision. Below each share: the number of images, '
                                     'added up over the runs.')
    a, b = st.columns(2, gap='large')
    with a:
        card(first, 'a')
    if second != '(none)':
        with b:
            card(second, 'b')
    st.caption('Shares, precision, recall and F1 are means over the training runs; the numbers of images are sums. Support: images of the class in the split.')

# ------------------------------------------------------------------------------------------------ all models
with many:
    chosen = st.multiselect('Models', options, default=[x for x in [*APP, 'p4_s25', 'p4_d25', 'p4_n7', 'p4_sep']], format_func=name, key='cls_models')
    c = st.columns([1, 1, 2])
    metric = c[0].segmented_control('Metric', ['f1', 'precision', 'recall'], format_func={'f1': 'F1', 'precision': 'Precision', 'recall': 'Recall'}.get, default='f1',
                                    required=True, key='cls_metric')
    average = c[1].segmented_control('Average', ['macro', 'weighted'], format_func=str.capitalize, default='macro', required=True, key='cls_avg',
                                     help='Macro: every class counts the same. Weighted: classes count by their number of images. The classes are nearly balanced, so both '
                                          'agree closely. The weighted recall is always equal to the accuracy.')
    if not chosen:
        st.info('Choose at least one model.', icon=':material/info:')
    else:
        M_NAME = {'f1': 'F1', 'precision': 'precision', 'recall': 'recall'}[metric]
        names = [name(x) for x in chosen]
        height = 150 + 38 * len(chosen)
        a, b = st.columns(2, gap='large')
        fig = go.Figure()
        for x, lab in zip(chosen, names):
            g = runs_[runs_.config == x]
            hollow = x in FAIL
            v = g[f'{average}_{metric}']
            fig.add_trace(go.Scatter(x=v, y=[lab] * len(g), mode='markers', customdata=g.run, showlegend=False, hovertemplate=lab + '<br>%{customdata}: %{x:.4f}<extra></extra>',
                                     marker=dict(size=11, color=hue(x), opacity=0.6 if not hollow else 1, symbol='circle-open' if hollow else 'circle', line=dict(width=2 if hollow else 0))))
            fig.add_trace(go.Scatter(x=[v.mean()], y=[lab], mode='markers', showlegend=False, hovertemplate=lab + '<br>mean %{x:.4f}<extra></extra>',
                                     marker=dict(size=19, symbol='line-ns', line=dict(width=3.5, color=hue(x)))))
        for sym, lab in [('circle', 'one training run'), ('circle-open', 'one run of a model rejected for its class accuracy'), ('line-ns', 'mean of the runs')]:
            fig.add_trace(go.Scatter(x=[None], y=[names[0]], mode='markers', name=lab, marker=dict(size=11, symbol=sym, color=common.colour('neutral'),
                                                                                                   line=dict(width=0 if sym == 'circle' else 2, color=common.colour('neutral')))))
        low = min(runs_[runs_.config.isin(chosen)][f'{average}_{metric}'].min(), 1)
        common.tidy(fig, height + 48, f'{average.capitalize()} {M_NAME} of every training run, {split} images', legend_rows=3, x=f'{average} {M_NAME}')
        fig.update_yaxes(autorange='reversed')
        if low < 0.45:
            fig.add_vline(x=1 / 3, line=dict(color=common.colour('neutral'), dash='dot', width=1), annotation_text='guessing', annotation_position='top', annotation_font_size=11)
        mean = info.loc[chosen, f'{average}_{metric}_mean']
        with a:
            common.plot(fig, key='cls_runs', alt=f'{average} {M_NAME} on the {split} images: ' + ', '.join(f'{n} {v:.3f}' for n, v in zip(names, mean)))
        q = per[per.config.isin(chosen)].groupby(['config', 'class'])[metric].mean()
        fig = go.Figure()
        for lane, (k, sym) in enumerate(zip(CLASSES, ['circle', 'square', 'triangle-up'])):
            fig.add_trace(go.Scatter(x=[q[x, k] for x in chosen], y=np.arange(len(chosen)) + 0.24 * (lane - 1), mode='markers', name=k, customdata=names,
                                     marker=dict(size=10, symbol=sym, color=common.class_colour(k)), hovertemplate='%{customdata}<br>' + k + f': {M_NAME} ' + '%{x:.4f}<extra></extra>'))
        common.tidy(fig, height, f'{M_NAME[0].upper() + M_NAME[1:]} of each class, mean of the runs, {split} images', x=f'{M_NAME} of the class')
        fig.update_yaxes(tickvals=list(range(len(chosen))), ticktext=names, range=[len(chosen) - 0.45, -0.55])
        worst = q.unstack().mean().idxmin()
        with b:
            common.plot(fig, key='cls_classes', alt=f'{M_NAME} of circles, squares and triangles for {len(chosen)} models; on average {worst}s score lowest')
        t = info.loc[chosen]
        f1 = per[per.config.isin(chosen)].groupby(['config', 'class']).f1.mean().unstack()
        table = pd.DataFrame({'Model': names, 'Parameters': t.parameters, 'Accuracy': t.accuracy_mean, 'Precision': t.macro_precision_mean, 'Recall': t.macro_recall_mean,
                              'Macro F1': t.macro_f1_mean, '± SD': t.macro_f1_sd, 'Weighted F1': t.weighted_f1_mean, **{k: f1.loc[chosen, k] for k in CLASSES},
                              'Wrong': [f'{w:,} of {n:,}' for w, n in zip(t.wrong, t.images)]}).reset_index(drop=True)
        wide = {'Accuracy': 72, 'Precision': 72, 'Recall': 62, 'Macro F1': 74, '± SD': 60, 'Weighted F1': 88, 'circle': 60, 'square': 62, 'triangle': 68}
        st.dataframe(table, hide_index=True, placeholder='—', alt=f'Classification metrics of the chosen models on the {split} images',
                     column_config={'Model': st.column_config.TextColumn(width=178, pinned=True), 'Parameters': st.column_config.NumberColumn(width=82, format='localized'),
                                    **{k: st.column_config.NumberColumn(width=w, format='%.4f') for k, w in wide.items()}, 'Wrong': st.column_config.TextColumn(width=104)})
        st.caption('Means over the training runs. Precision and recall: macro averages. ± SD: standard deviation of the macro F1 over the runs. Circle, square and triangle: '
                   'F1 of the class. Wrong: added up over the runs, 1000 predictions each.')
        st.subheader('All confusion matrices at a glance')
        st.caption('Percent of each true class, mean of the runs. Rows: true class. Columns: predicted class.')
        with st.grid(4, min_column_width=230):
            for i, x in enumerate(chosen):
                M = stack(runs_[runs_.config == x])
                common.plot(heat(M, 'true', 258, small=True, title=names[i]), key=f'cls_small_{i}', bar=False, alt=f'{names[i]} on the {split} images recognises {recognised(M)}')

# ------------------------------------------------------------------------------------------------ definitions
with notes:
    v = common.js('classification/verification.json')
    student = common.csv('classification/runs.csv').query("config == 'p4_s25'").set_index(['split', 'run'])     # both splits, whatever is chosen above
    M = stack(student.loc[[('test', 'seed 1')]])[0]
    hit, called, true = M[0, 0], M[:, 0].sum(), M[0].sum()
    small = sorted(student.loc['validation'].macro_f1)
    main = summary[(summary.split == 'test') & summary.config.isin(APP)]
    int8 = common.csv('decisions/phase4_int8_validation.csv').query("config == 'p4_s50_long'").onnx_int8_class_accuracy.mean()
    a, b = st.columns(2, gap='large')
    with a:
        st.subheader('What the numbers mean')
        st.table(pd.DataFrame([['Precision', 'Of all images called circle: the share that are circles'], ['Recall', 'Of all circles: the share that was found'],
                               ['F1', 'The harmonic mean of both: high only if precision and recall are high'], ['Support', 'The number of images of the class'],
                               ['Macro average', 'The plain mean over the three classes'], ['Weighted average', 'The mean weighted by support; the weighted recall is the accuracy']],
                              columns=['Metric', 'Meaning']).set_index('Metric'), alt='Definitions of precision, recall, F1, support and the two averages')
        st.markdown(f'**Worked example** (student 25k, seed 1, test images). The model called {called} images a circle, and {hit} of them are circles: precision '
                    f'{hit} / {called} = **{hit / called:.3f}**. The test set has {true} circles, so recall is {hit} / {true} = **{hit / true:.3f}**. '
                    f'F1 = 2 × {hit} / ({called} + {true}) = **{2 * hit / (called + true):.3f}**.')
    with b:
        st.subheader('How far the numbers go')
        st.markdown(f"""- **The four main models cannot be ranked by these metrics.** They make {main.wrong.min()} to {main.wrong.max()} mistakes in {main.images.max():,} test
  predictions. No mistake on 1000 images still allows a true error rate of about 0.3 %.
- **The smallest models depend on the random seed.** On the validation images the 25k student has a mean macro F1 of
  {np.mean(small):.2f}, but its runs score {', '.join(f'{x:.2f}' for x in small)}. Always look at the single runs.
- **Macro and weighted averages agree** because the classes are nearly balanced. They would differ on unbalanced data.
- **Not available:** validation matrices of the INT8 file. Its predictions on the validation images were not saved, only its accuracy ({int8:.4f},
  mean of 3 seeds). No conclusion needs them, so nothing was run again.
- **Verified:** {v['values_compared_with_sklearn']:,} values of {v['runs']} training runs were compared with scikit-learn {v['sklearn']}. The largest difference is
  {v['largest_difference']:.0e}, which is rounding.""")
        st.caption('The full document is under Research & references, Documents, “Classification metrics”.')
