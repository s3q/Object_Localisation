"""Numbers, tables, experiment cards and references of the learning guide.

Every number comes from data/runs.csv, data/attempts.csv and data/counts.json, which build_history.py compiles from the raw
run records. Texts of the experiment cards are in cards.py.
"""
import json
import os
import re

import pandas as pd

from cards import CARDS, GROUPS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, 'data')

ATT = pd.read_csv(os.path.join(DATA, 'attempts.csv')).set_index('experiment')
RUNS = pd.read_csv(os.path.join(DATA, 'runs.csv'))
LEDGER = pd.read_csv(os.path.join(DATA, 'ledger.csv'))
with open(os.path.join(DATA, 'counts.json'), encoding='utf-8') as _f:
    COUNTS = json.load(_f)

# ------------------------------------------------------------------------------------------------ references
with open(os.path.join(ROOT, 'docs', 'references.json'), encoding='utf-8') as _f:
    REFERENCES = json.load(_f)
REFERENCES += [
    dict(key='goodfellow2016', authors='I. Goodfellow, Y. Bengio, A. Courville', year=2016, title='Deep Learning', venue='MIT Press', link='https://www.deeplearningbook.org'),
    dict(key='rumelhart1986', authors='D. E. Rumelhart, G. E. Hinton, R. J. Williams', year=1986, title='Learning representations by back-propagating errors', venue='Nature 323, 533-536', link='https://doi.org/10.1038/323533a0'),
    dict(key='lecun1998', authors='Y. LeCun, L. Bottou, Y. Bengio, P. Haffner', year=1998, title='Gradient-Based Learning Applied to Document Recognition', venue='Proceedings of the IEEE 86(11), 2278-2324', link='https://doi.org/10.1109/5.726791'),
    dict(key='lin2013', authors='M. Lin, Q. Chen, S. Yan', year=2013, title='Network In Network', venue='arXiv:1312.4400', link='https://arxiv.org/abs/1312.4400'),
    dict(key='he2015', authors='K. He, X. Zhang, S. Ren, J. Sun', year=2015, title='Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification', venue='ICCV 2015, 1026-1034', link='https://arxiv.org/abs/1502.01852'),
    dict(key='masters2018', authors='D. Masters, C. Luschi', year=2018, title='Revisiting Small Batch Training for Deep Neural Networks', venue='arXiv:1804.07612', link='https://arxiv.org/abs/1804.07612'),
    dict(key='nibali2018', authors='A. Nibali, Z. He, S. Morgan, L. Prendergast', year=2018, title='Numerical Coordinate Regression with Convolutional Neural Networks', venue='arXiv:1801.07372', link='https://arxiv.org/abs/1801.07372'),
    dict(key='paszke2019', authors='A. Paszke et al.', year=2019, title='PyTorch: An Imperative Style, High-Performance Deep Learning Library', venue='NeurIPS 2019', link='https://arxiv.org/abs/1912.01703'),
    dict(key='harris2020', authors='C. R. Harris et al.', year=2020, title='Array programming with NumPy', venue='Nature 585, 357-362', link='https://doi.org/10.1038/s41586-020-2649-2'),
    dict(key='torchrandom', authors='PyTorch documentation', year=2026, title='Reproducibility', venue='software documentation', link='https://docs.pytorch.org/docs/stable/notes/randomness.html'),
    dict(key='ortquant', authors='ONNX Runtime documentation', year=2026, title='Quantize ONNX Models', venue='software documentation', link='https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html'),
    dict(key='modaldocs', authors='Modal documentation', year=2026, title='Modal Functions', venue='software documentation', link='https://modal.com/docs/guide/functions'),
]


# ------------------------------------------------------------------------------------------------ values in the text
def _pm(m, s, d=4):
    return f'{m:.{d}f} ± {s:.{d}f}' if pd.notna(s) else f'{m:.{d}f}'


def signed(v, d=4):
    return f'{v:+.{d}f}'.replace('-', '−')


def pct(v, d=1):
    return ('100' if abs(v - 1) < 5e-7 else f'{100 * v:.{d}f}') + ' %'


def value(expr):
    """{{v:p3_d}} validation mean IoU ± SD, {{t:p3_d}} test, {{d:p3_cos}} difference ± 2 SE, {{run:name/dev/0/val_mean_IoU}} ..."""
    kind, _, arg = expr.partition(':')
    if kind == 'c':
        return f'{COUNTS[arg]:,}'
    if kind == 'run':
        n, split, seed, col = arg.split('/')
        r = RUNS[(RUNS.experiment == n) & (RUNS.split == split) & (RUNS.training_seed == int(seed)) & RUNS.run_type.isin(['development', 'full-data'])].iloc[0]
        return f'{r[col]:.4f}'
    a = ATT.loc[arg]
    table = {
        'v': lambda: _pm(a.val_mean_IoU, a.val_mean_IoU_sd), 'vm': lambda: f'{a.val_mean_IoU:.4f}', 'vm3': lambda: f'{a.val_mean_IoU:.3f}',
        'va': lambda: f'{a.val_class_accuracy:.4f}', 'va3': lambda: f'{a.val_class_accuracy:.3f}', 'v75': lambda: f"{a['val_IoU_ge_0.75']:.3f}", 'v50': lambda: f"{a['val_IoU_ge_0.5']:.3f}",
        't': lambda: _pm(a.test_mean_IoU, a.test_mean_IoU_sd), 'tm': lambda: f'{a.test_mean_IoU:.4f}', 'tm3': lambda: f'{a.test_mean_IoU:.3f}',
        'ta': lambda: f'{a.test_class_accuracy:.4f}', 't75': lambda: f"{a['test_IoU_ge_0.75']:.3f}", 't75pct': lambda: pct(a['test_IoU_ge_0.75']), 't50': lambda: f"{a['test_IoU_ge_0.5']:.3f}",
        'd': lambda: f'{signed(a.delta)} ± {a.two_se:.4f}', 'dm': lambda: signed(a.delta), 'z': lambda: f'{a.z:.1f}'.replace('-', '−'),
        'n': lambda: f'{int(a.dev_seeds)}', 'p': lambda: f'{int(a.parameters):,}', 'macs': lambda: f'{a.MACs / 1e6:.2f} M', 'time': lambda: f'{a.train_time_s_dev_mean:.1f} s'}
    return table[kind]()


# ------------------------------------------------------------------------------------------------ experiment cards
PHASE_REPORT = {2: 'phase2_report.py', 3: 'phase3_report.py', 4: 'phase4_report.py'}


def members(name):
    return GROUPS.get(name, {}).get('members') or [name]


def setup_text(names, loss=None):
    a = ATT.loc[names[0]]
    r = RUNS[RUNS.experiment.isin(names) & (RUNS.run_type == 'development')]
    if not len(r):
        src = 'p2_epochs30' if names[0] == 'p2_earlystop' else 'p2_baseline'
        return f'No training of its own: uses the five development runs of `{src}` (data seed 0, split seed 4216).'
    seeds = sorted(r.training_seed.unique())
    runs_n = len(r)
    ep = '/'.join(str(int(x)) for x in dict.fromkeys(ATT.loc[names].epochs))
    up = '/'.join(f'{int(x):,}' for x in dict.fromkeys(ATT.loc[names].updates_dev))
    bs = '/'.join(str(int(x)) for x in dict.fromkeys(ATT.loc[names].batch_size))
    lr = '/'.join(f'{x:g}' for x in dict.fromkeys(ATT.loc[names].learning_rate))
    opt = a.optimiser + (f', weight decay {a.weight_decay:g}' if a.weight_decay else '')
    hw = []
    for h, g in r.groupby('hardware', sort=False):
        t = g.training_time_s
        hw.append(f'{h}: {len(g)} runs, {t.min():.0f}–{t.max():.0f} s each' if len(g) > 1 else f'{h}: 1 run, {t.iloc[0]:.0f} s')
    return (f'5,000 training and 1,000 validation images (data seed 0, split seed 4216), augmentation: {a.augmentation}. Training seeds {", ".join(map(str, seeds))} ({runs_n} runs). '
            f'{ep} epochs, batch {bs}, {up} updates, {opt}, learning rate {lr} ({a.schedule}). Loss {loss or a.loss}. ' + '; '.join(hw) + '.')


def result_text(name):
    a = ATT.loc[name]
    t = f'Validation: accuracy {a.val_class_accuracy:.4f}, mean IoU **{_pm(a.val_mean_IoU, a.val_mean_IoU_sd)}**, IoU ≥ 0.75 {a["val_IoU_ge_0.75"]:.3f} ({int(a.dev_seeds)} seeds). '
    if pd.notna(a.delta):
        t += f'Against `{a.reference}` on the same {int(a.seeds_compared)} seeds: Δ = **{signed(a.delta)} ± {a.two_se:.4f}** (2 SE), z = {a.z:.1f}'.replace('z = -', 'z = −') + f', accuracy {signed(100 * a.accuracy_change, 2)} points. '
    if pd.notna(a.test_mean_IoU):
        t += f'Test, after the freeze: mean IoU {_pm(a.test_mean_IoU, a.test_mean_IoU_sd)}, accuracy {a.test_class_accuracy:.4f}.'
    else:
        t += 'Not retrained on the full data, so there is no test result.'
    return t


def reproduce_text(names):
    a = ATT.loc[names[0]]
    r = RUNS[RUNS.experiment.isin(names) & (RUNS.run_type == 'development')]
    if not len(r):
        return f'`python {PHASE_REPORT[a.phase]}` (computed from the saved runs)'
    seeds = ' '.join(str(s) for s in sorted(r.training_seed.unique()))
    return f'`python run_experiments.py {" ".join(names)} --seeds {seeds}`, then `python {PHASE_REPORT[a.phase]}`'


def outcome(name):
    o, d = ATT.loc[name].outcome, ATT.loc[name].decision
    return {'accepted': 'ACCEPTED', 'rejected': 'REJECTED', 'inconclusive': 'NO CLEAR BENEFIT' if d == 'no clear benefit' else 'INCONCLUSIVE', 'screening only': 'SCREENING ONLY', 'ablation': 'ABLATION',
            'reference': 'REFERENCE'}.get(o, 'SIZE LADDER')


def card_rows(name):
    """The 20 points of one experiment (or of a group with a shared idea), as (label, text) rows."""
    c = CARDS[name]
    names = members(name)
    res = c.get('result') or (result_text(names[0]) if len(names) == 1 else '')
    if c.get('result_add'):
        res += ' ' + c['result_add']
    dec = c.get('decision') or {'accepted': 'Accepted.', 'rejected': 'Rejected.', 'inconclusive': 'No clear benefit, not used.'}.get(ATT.loc[names[0]].outcome, '')
    return [('Problem', f"{c['problem']} {c['matters']}"), ('Idea', f"{c['solution']} *Concept:* {c['concept']} *Expected:* {c['expect']}"), ('Alternatives', c['alternatives']),
            ('Code', f"{c['code']} *Where:* {c['files']}"), ('Set-up', c.get('setup') or setup_text(names, c.get('loss'))), ('Result', res), ('Decision', dec), ('Why', c['why']),
            ('Lesson', f"{c['lesson']} *Next step:* {c['next']}"), ('Repeat it', c.get('repeat') or reproduce_text(names))]


CHIP = {'ACCEPTED': ('1B7F4B', 'E3F3EA'), 'REJECTED': ('B3261E', 'FBE9E7'), 'NO CLEAR BENEFIT': ('9A5200', 'FDF1DF'), 'INCONCLUSIVE': ('9A5200', 'FDF1DF'), 'SCREENING ONLY': ('5A6169', 'EEF1F4'),
        'ABLATION': ('5B3FA8', 'EEEAF8'), 'REFERENCE': ('12436D', 'E8EEF5'), 'SIZE LADDER': ('12436D', 'E8EEF5')}


def card(g, name):
    """Draw one experiment card: a title bar with the outcome, then ten rows that cover the 20 points."""
    from guide_docx import HEAD, Cm, OxmlElement, Pt, RGBColor, WD_ALIGN_PARAGRAPH, set_fonts, shade
    names = members(name)
    c = CARDS[name]
    rows = card_rows(name)
    chip = c.get('chip') or outcome(names[0])
    fg, bg = CHIP.get(chip.split(' /')[0], CHIP['SIZE LADDER'])
    w = [2.2, g.width - 2.2]
    t = g.doc.add_table(rows=1 + len(rows), cols=2)
    t.autofit = False
    g._grid(t, w)
    g._borders(t, [('top', 10, '12436D'), ('left', 0, 'auto'), ('bottom', 6, 'B9C4CE'), ('right', 0, 'auto'), ('insideH', 4, 'E3E8ED'), ('insideV', 0, 'auto')])
    g._cell_margins(t, 18, 18, 70, 70)
    g._order_tblpr(t)
    top = t.cell(0, 0).merge(t.cell(0, 1))
    shade(top._tc.get_or_add_tcPr(), 'F2F5F8')
    p = top.paragraphs[0]
    p.style = g.doc.styles['Table Text']
    p.paragraph_format.tab_stops.add_tab_stop(Cm(g.width - 0.25), 2)
    p.paragraph_format.keep_with_next = True
    g.inline(p, f"`{names[0]}`" if len(names) == 1 else c['ids'], size=9.5, bold=True, colour='12436D')
    g.inline(p, '   ' + c['title'], size=10, bold=True, colour='12436D')
    p.add_run('\t')
    r = p.add_run(f' {chip} ')
    r.font.bold, r.font.size, r.font.name = True, Pt(8.5), HEAD
    r.font.color.rgb = RGBColor.from_string(fg)
    rpr = r._r.get_or_add_rPr()
    set_fonts(rpr, HEAD)
    shade(rpr, bg)
    for i, (label, text) in enumerate(rows, start=1):
        a, b = t.rows[i].cells
        t.rows[i]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for cell, txt, bold in ((a, label, True), (b, text, None)):
            q = cell.paragraphs[0]
            q.style = g.doc.styles['Table Text']
            g.inline(q, txt, size=8.8, bold=bold, colour='1F6F78' if bold else None)
            if i < 4:
                q.paragraph_format.keep_with_next = True
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    g._after_table(9)


# ------------------------------------------------------------------------------------------------ tables from the data
def _dec(a):
    return {'keep': 'accepted', 'keep (free; effect within noise)': 'accepted (free)', 'reject': 'rejected', 'reject (accuracy)': 'rejected (accuracy)', 'no clear benefit': 'inconclusive: no clear benefit',
            'inconclusive': 'inconclusive', 'reference': 'reference'}.get(a.decision, 'screening only' if 'screening' in str(a.decision) else '–')


def table_effects(*names):
    rows = [['Experiment', 'Change', 'Seeds', 'Accuracy', 'Mean IoU', 'IoU ≥ 0.75', 'Δ mean IoU ± 2 SE', 'Decision']]
    for n in names:
        a = ATT.loc[n]
        rows.append([f'`{n}`', CHANGE.get(n, a.title), f'{int(a.dev_seeds)}', f'{a.val_class_accuracy:.4f}', _pm(a.val_mean_IoU, a.val_mean_IoU_sd), f"{a['val_IoU_ge_0.75']:.3f}",
                     '–' if pd.isna(a.delta) else f'{signed(a.delta)} ± {a.two_se:.4f}', _dec(a)])
    return rows, dict(widths='2.9,4.5,1.1,1.6,2.8,1.6,3.0,2.5', align='llcccccl', size='8.3', status='7')


CHANGE = {
    'p2_baseline': 'controlled baseline, 6 epochs', 'p2_epochs30': '30 epochs', 'p2_earlystop': 'best validation epoch of the 30', 'p2_cosine': 'cosine decay (6 epochs)', 'p2_adamw': 'AdamW, weight decay 0.05',
    'p2_boxw1': 'box weight 1', 'p2_boxw2': 'box weight 2', 'p2_boxw10': 'box weight 10', 'p2_boxw20': 'box weight 20', 'p2_giou': 'GIoU instead of smooth-L1', 'p2_diou': 'DIoU instead of smooth-L1',
    'p2_sl1_giou': 'smooth-L1 + GIoU', 'p2_bn': 'BatchNorm', 'p2_coordconv': 'CoordConv', 'p2_softargmax': 'soft-argmax centre', 'p2_hflip': 'horizontal flips', 'p2_hvflip': 'horizontal + vertical flips',
    'p2_square': 'square boxes (post-processing)', 'p3_cos': 'R + cosine decay', 'p3_sa': 'R + soft-argmax centre', 'p3_giou': 'R with GIoU instead of smooth-L1', 'p3_sl1giou': 'R + GIoU (smooth-L1 kept)',
    'p3_hflip': 'R + horizontal flips', 'p3_cos_bn': 'R + cosine + BatchNorm', 'p3_comb': 'C = R + cosine + soft-argmax + GIoU', 'p3_comb_giou': 'C without smooth-L1', 'p3_comb_hflip': 'C + horizontal flips',
    'p3_loo_cos': 'C without cosine', 'p3_loo_sa': 'C without soft-argmax', 'p3_loo_giou': 'C without GIoU', 'p3_hp_ep60': '60 epochs', 'p3_hp_lr2e3': 'learning rate 0.002', 'p3_hp_lr5e4': 'learning rate 0.0005',
    'p3_hp_bs32': 'batch size 32', 'p3_hp_bs128': 'batch size 128', 'p3_hp_giou1': 'GIoU weight 1', 'p3_hp_giou4': 'GIoU weight 4', 'p3_hp_l1w10': 'smooth-L1 weight 10', 'p3_hp_wide': 'channels 32-64-128',
    'p3_hp_deep': 'two convolutions per block', 'p3_d': 'D = C + deep + 60 epochs + batch 32', 'p4_s150': '4 × 4 grid, 128 units', 'p4_s75': '4 × 4 grid, 48 units', 'p4_s50': '2 × 2 grid, 80 units',
    'p4_s25': '1 × 1 grid, 32 units', 'p4_d25': 'deep 8-16-40 trunk, 1 × 1 grid, 32 units', 'p4_n7': 'narrow 8-16-32 trunk, 1 × 1 grid, 32 units', 'p4_sep': 'separable trunk, 1 × 1 grid, 32 units',
    'p4_s25_regress': '25k without soft-argmax', 'p4_s25_regress_cc': 'the same + CoordConv', 'p4_s50_kd': 's50 distilled', 'p4_s25_kd': 's25 distilled', 'p4_d25_kd': 'd25 distilled', 'p4_n7_kd': 'n7 distilled',
    'p4_sep_kd': 'sep distilled', 'p4_s25_cls5': 's25, class weight 5', 'p4_d25_cls5': 'd25, class weight 5', 'p4_n7_cls5': 'n7, class weight 5', 'p4_sep_cls5': 'sep, class weight 5', 'p4_s50_long': 's50, 60 epochs, batch 32'}


def table_all(*phases):
    """Appendix A: every attempt with validation, test and decision (landscape)."""
    rows = [['No.', 'Experiment', 'Change', 'Reference', 'Parameters', 'Seeds', 'Val. accuracy', 'Val. mean IoU', 'Val. ≥ 0.75', 'Δ ± 2 SE', 'Decision', 'Test accuracy', 'Test mean IoU']]
    for n, a in ATT.iterrows():
        if str(int(a.phase)) not in phases:
            continue
        ph1 = a.phase == 1
        rows.append([f'{int(a.no)}', f'`{n}`', 'unchanged course baseline' if ph1 else CHANGE[n], f'`{a.reference}`' if isinstance(a.reference, str) else '–', f'{int(a.parameters):,}', '–' if ph1 else f'{int(a.dev_seeds)}',
                     '–' if ph1 else f'{a.val_class_accuracy:.4f}', '–' if ph1 else _pm(a.val_mean_IoU, a.val_mean_IoU_sd), '–' if ph1 else f"{a['val_IoU_ge_0.75']:.3f}",
                     '–' if pd.isna(a.delta) else f'{signed(a.delta)} ± {a.two_se:.4f}', {'ablation': 'ablation'}.get(a.outcome, _dec(a)),
                     '–' if pd.isna(a.test_class_accuracy) else f'{a.test_class_accuracy:.4f}', '–' if pd.isna(a.test_mean_IoU) else _pm(a.test_mean_IoU, a.test_mean_IoU_sd)])
    return rows, dict(widths='0.8,2.9,4.3,2.2,1.9,1.0,1.5,2.5,1.3,2.8,2.5,1.5,2.6', align='clllrcccccl' + 'cc', size='7.6', status='10', keep='no')


def table_history(*phases):
    """Appendix B: the training recipe and cost of every configuration (landscape)."""
    rows = [['Experiment', 'Model', 'Loss', 'Epochs × batch', 'Updates dev / full', 'Schedule', 'Seeds dev / full', 'Dev hardware (s)', 'Full hardware (s)']]

    def hw(r):
        out = []
        for h, g in r.groupby('hardware', sort=False):
            short = 'T4' if 'T4' in h else 'PC' if 'local' in h else 'cloud CPU'
            out.append(f'{short} ({g.training_time_s.mean():.0f})')
        return ' + '.join(out) or '–'
    for n, a in ATT.iterrows():
        if str(int(a.phase)) not in phases or a.phase == 1:
            continue
        r = RUNS[(RUNS.experiment == n) & RUNS.run_type.isin(['development', 'full-data'])]
        d, f = r[r.split == 'dev'], r[r.split == 'full']
        ex = [] if a.augmentation == 'none' else ['flips h' + ('+v' if 'vertical' in a.augmentation.replace('horizontal', '') else '')]
        if a.optimiser == 'AdamW':
            ex.append('AdamW wd 0.05')
        if a.learning_rate != 0.001:
            ex.append(f'lr {a.learning_rate:g}')
        if n.endswith('_kd'):
            ex.append('teacher p3_d seed 0')
        loss = a.loss.replace(' (β 0.05)', '').replace('smooth-L1', 'SL1')
        rows.append([f'`{n}`', re.sub(r'(\d)x(\d)', r'\1×\2', a.model).replace('regressed centre', 'regress').replace('soft-argmax', 'SA').replace(' convs/block', ' conv'), loss + (('; ' + ', '.join(ex)) if ex else ''), f'{int(a.epochs)} × {int(a.batch_size)}',
                     f'{int(a.updates_dev):,} / {int(a.updates_full):,}' if len(f) else f'{int(a.updates_dev):,} / –', a.schedule,
                     f'{"0–" + str(int(d.training_seed.max())) if len(d) else "–"} / {"0–2" if len(f) else "–"}', hw(d), hw(f)])
    return rows, dict(widths='2.9,6.2,4.9,1.6,2.4,1.5,1.9,2.9,2.4', align='lllccccll', size='7.6', keep='no')


def table_cloud():
    rows = [['Local time', 'Workspace', 'Work', 'Hardware', 'Jobs requested', 'Completed', 'Container seconds', 'Estimated USD']]
    names = {'p2_baseline': 'smoke test: baseline, 1 epoch', 'phase2': None}
    for r in LEDGER.itertuples(index=False):
        cf = r.configurations.split(',')
        what = {'phase2': 'Phase 2, all configurations', 'phase3': 'Phase 3 stage A'}.get(r.configurations) or (f'`{cf[0]}`' if len(cf) == 1 else f'{len(cf)} configurations (`{cf[0]}` …)')
        what += {'dev': ', development', 'full': ', full data'}[r.split] + {'smoke test': ' (smoke test)', 'timing': ' (timing only)'}.get(r.kind, '')
        rows.append([r.time_local[11:16], r.workspace, what, 'T4 + 2 cores' if r.gpu == 'T4' else 'CPU, 4 cores', f'{r.jobs_requested}', f'{r.jobs_completed}', f'{r.container_seconds:,.0f}', f'{r.estimated_cost_usd:.4f}'])
    rows.append(['', '', '**Total**', '', f'**{LEDGER.jobs_requested.sum()}**', f'**{LEDGER.jobs_completed.sum()}**', f'**{LEDGER.container_seconds.sum():,.0f}**', f'**{LEDGER.estimated_cost_usd.sum():.4f}**'])
    return rows, dict(widths='1.5,1.7,5.9,2.1,1.6,1.6,1.8,1.8', align='lllcrrrr', size='8.2', keep='no')


def table_glossary():
    with open(os.path.join(HERE, 'glossary.txt'), encoding='utf-8') as f:
        items = [x.strip().split(' :: ') for x in f if ' :: ' in x]
    return [['Term', 'Meaning in this project']] + [[f'**{a}**', b] for a, b in sorted(items, key=lambda t: t[0].lower())], dict(widths='3.6,13.4', align='ll', size='8.2', keep='no')


def table_milestones():
    """Chapter 11: the training recipe of the milestone models, from the run records (landscape)."""
    rows = [['Model', 'Images: train / val / test', 'Augm.', 'Epochs × batch', 'Batches per epoch', 'Updates per run', 'Optimiser, rate, schedule', 'Loss', 'Seeds', 'Hardware', 'Train time per run',
             'Validation mean IoU', 'Test mean IoU']]
    spec = [('baseline.py', 'Phase 1 reproduction'), ('p2_baseline', None), ('p2_epochs30', None), ('p3_comb', None), ('p3_d', None), ('p4_s50', None), ('p4_s50_kd', None), ('p4_s50_long', None)]
    for name, kind in spec:
        r = RUNS[(RUNS.experiment == name) & (RUNS.run_type.isin([kind] if kind else ['development', 'full-data']))]
        loss = r.loss.iloc[0].replace(' (β 0.05)', '').replace('smooth-L1', 'SL1')
        if name.endswith('_kd'):
            loss += ' + KL·T² + 5·SL1 to teacher'
        sched = f"{r.optimiser.iloc[0]}, {r.learning_rate.iloc[0]:g}, {r.schedule.iloc[0]}"
        if kind:
            rows.append(['`baseline.py`', '6,000 / – / 1,000', 'none', '6 × 64', '94', '564', sched, loss, '0 (+ 0–9)', 'local PC', '17.6 s', '–', '0.8385 (seed 0)'])
            continue
        d, f = r[r.split == 'dev'], r[r.split == 'full']
        a = ATT.loc[name]
        hw = lambda q: ' / '.join(dict.fromkeys('T4' if 'T4' in h else 'PC' if 'local' in h else 'cloud CPU' for h in q.hardware))
        rows.append([f'`{name}`', f'5,000 / 1,000 / – (dev)<br>6,000 / – / 1,000 (full)', r.augmentation.iloc[0], f"{int(d.epochs.iloc[0])} × {int(d.batch_size.iloc[0])}",
                     f"{int(d.batches_per_epoch.iloc[0])} / {int(f.batches_per_epoch.iloc[0])}", f"{int(d.total_updates.iloc[0]):,} / {int(f.total_updates.iloc[0]):,}", sched, loss,
                     f"dev {', '.join(str(s) for s in sorted(d.training_seed))}; full 0–2", f"{hw(d)} / {hw(f)}",
                     f"{d.training_time_s.mean():.0f} s / {f.training_time_s.mean():.0f} s", _pm(a.val_mean_IoU, a.val_mean_IoU_sd), _pm(a.test_mean_IoU, a.test_mean_IoU_sd)])
    return rows, dict(widths='2.3,2.9,1.2,1.5,1.6,1.9,2.6,3.3,2.0,1.9,1.7,2.0,2.0', align='lllcccllllccc', size='7.6', keep='yes')


def table_runcounts():
    c = RUNS[RUNS.run_type.isin(['development', 'full-data'])]
    rows = [['Phase', 'Kind', 'Runs', 'Configurations', 'Updates', 'Images shown', 'Training hours']]
    for (ph, sp), g in c.groupby(['phase', 'split']):
        rows.append([str(ph), {'dev': 'development (5,000 images)', 'full': 'full data (6,000 images)'}[sp], f'{len(g)}', f'{g.experiment.nunique()}', f'{g.total_updates.sum():,}',
                     f'{g.image_presentations.sum() / 1e6:.2f} M', f'{g.training_time_s.sum() / 3600:.2f}'])
    rows.append(['', '**total**', f'**{len(c)}**', f'**{c.experiment.nunique()}**', f'**{c.total_updates.sum():,}**', f'**{c.image_presentations.sum() / 1e6:.1f} M**', f'**{c.training_time_s.sum() / 3600:.1f}**'])
    return rows, dict(widths='1.4,5.0,1.5,2.4,2.4,2.4,2.4', align='clrrrrr', size='8.8')


def table_records():
    c = RUNS.run_type.value_counts()
    order = [('Phase 1 reproduction', '`baseline.py` run twice, unchanged', 'test, by the course file itself'), ('Phase 1 seed study', '`baseline.py` with seeds 0–9', 'test, descriptive only'),
             ('Phase 1 metric check', '`baseline.py` once more for `verify_metrics.py`', 'test, metrics recomputed'), ('development', 'decisions of Phases 2–4', 'validation'),
             ('full-data', 'retrained recipes for the final evaluation', 'test, once, after the freeze'), ('timing only', 'retrained on a T4 only to measure time', 'never evaluated'),
             ('superseded', 'local `p4_s150` runs, replaced by cloud runs', 'validation, not used'), ('smoke test', '1–2 epoch checks of the pipeline', 'not used')]
    rows = [['Kind of record', 'Number', 'Purpose', 'Evaluated on']]
    rows += [[k, f'{c[k]}', p, e] for k, p, e in order]
    rows.append(['**all records**', f'**{len(RUNS)}**', '', ''])
    return rows, dict(widths='3.4,1.6,7.0,5.0', align='lrll', size='8.8')
