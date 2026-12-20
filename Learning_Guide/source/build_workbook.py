"""Build Learning_Guide/Complete_Experiment_History.xlsx from the run database in source/data/.

    python build_workbook.py <out.xlsx>

The tables come from build_history.py (354 run records, 61 attempts, 18 cloud batches, 7,938 epoch rows).
Counts and totals on the Summary sheet are Excel formulas over the data sheets, each next to the number
the guide states, so that the workbook checks the guide. Open the file in Excel once (or let
finish_workbook.ps1 do it) so that the formulas have values.
"""
import json
import os
import sys

import pandas as pd
from openpyxl import Workbook

from guide_data import CHANGE
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
FONT = 'Arial'
BLUE, INK, GREY = '12436D', '1A1A1A', '5A6169'
INPUT = '0000FF'                                     # hard-coded numbers taken from the guide (inputs)
VERDICT = {                                          # verdict: (text colour, fill)
    'Accepted': ('1B7F4B', 'E3F2E8'), 'Rejected': ('B3261E', 'FBE6E4'), 'Inconclusive': ('9A5200', 'FFF1DC'),
    'Reference': (BLUE, 'E8EEF5'), 'Ablation': ('5B3FA8', 'EEE9F8'), 'Screening only': (GREY, 'F0F1F3'),
    'Size ladder': (GREY, 'F0F1F3')}
OUTCOME = {'accepted': 'Accepted', 'rejected': 'Rejected', 'inconclusive': 'Inconclusive', 'reference': 'Reference',
           'ablation': 'Ablation', 'screening only': 'Screening only', 'size ladder (no single reference)': 'Size ladder'}

thin = Side(style='thin', color='C9CED6')
HEAD_FONT = Font(name=FONT, size=9, bold=True, color='FFFFFF')
HEAD_FILL = PatternFill('solid', fgColor=BLUE)
BODY = Font(name=FONT, size=9, color=INK)


def font(**kw):
    base = dict(name=FONT, size=9, color=INK)
    base.update(kw)
    return Font(**base)


def header(ws, row, names, height=30):
    for j, n in enumerate(names, 1):
        c = ws.cell(row, j, n)
        c.font, c.fill = HEAD_FONT, HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
        c.border = Border(bottom=thin)
    ws.row_dimensions[row].height = height


BASE_CELL = "'Read me'!$C$23"                      # set by read_me()


def number_format(name, series):
    """Number format of a data column, chosen from its name and its values."""
    low = name.lower()
    if not pd.api.types.is_numeric_dtype(series):
        return 'General'
    vals = series.dropna()
    whole = len(vals) and vals.mod(1).eq(0).all()
    if 'seed' in low or low in ('phase', 'epoch', 'run no', 'no.', 'test models', 'threads', 'runs in parallel', 'cpu cores',
                                'selected epoch', 'best validation epoch', 'epochs', 'batch size'):
        return '0'
    if 'seconds' in low or low.endswith(' s') or '(s)' in low:
        return '#,##0.0'
    if 'usd' in low:
        return '0.0000'
    if 'learning rate' in low or 'weight decay' in low or low == 'lr last':
        return 'General'
    if 'iou' in low or 'accuracy' in low or low in ('se', 'two se', 'z = δ / se') or low.endswith(' sd'):
        return '0.0000'
    if whole:
        return '#,##0' if vals.abs().max() >= 1000 else '0'
    return '0.0000'


def write_frame(ws, df, start_row=1, widths=None, wrap=(), freeze_col=3):
    header(ws, start_row, list(df.columns))
    fmts = [number_format(c, df[c]) for c in df.columns]
    for i, row in enumerate(df.itertuples(index=False), start_row + 1):
        for j, v in enumerate(row, 1):
            if isinstance(v, float) and pd.isna(v):
                v = None
            elif hasattr(v, 'item'):
                v = v.item()
            c = ws.cell(i, j, v)
            c.font = BODY
            if fmts[j - 1] != 'General':
                c.number_format = fmts[j - 1]
            if df.columns[j - 1] in wrap:
                c.alignment = Alignment(wrap_text=True, vertical='top')
            else:
                c.alignment = Alignment(vertical='top')
    for j, col in enumerate(df.columns, 1):
        w = (widths or {}).get(col)
        if w is None:
            longest = max([len(str(col)) * 0.8] + [len(str(x)) for x in df[col].head(400) if x == x])
            w = min(max(8, longest + 2), 45)
        ws.column_dimensions[get_column_letter(j)].width = w
    last = get_column_letter(len(df.columns)) + str(start_row + len(df))
    ws.auto_filter.ref = f'A{start_row}:{last}'
    ws.freeze_panes = ws.cell(start_row + 1, freeze_col)
    return start_row + len(df)


def verdict_colours(ws, col, first, last, ncols):
    """Colour each data row by its verdict (conditional formatting, so sorting and filtering keep it)."""
    rng = f'A{first}:{get_column_letter(ncols)}{last}'
    for v, (fg, bg) in VERDICT.items():
        ws.conditional_formatting.add(rng, FormulaRule(formula=[f'${col}{first}="{v}"'], fill=PatternFill('solid', fgColor=bg, bgColor=bg)))
    cell_rng = f'{col}{first}:{col}{last}'
    for v, (fg, bg) in VERDICT.items():
        ws.conditional_formatting.add(cell_rng, FormulaRule(formula=[f'${col}{first}="{v}"'], font=Font(bold=True, color=fg)))


def attempts_sheet(wb):
    a = pd.read_csv(os.path.join(DATA, 'attempts.csv'))
    a['verdict'] = a.outcome.map(OUTCOME)
    a['change'] = [('unchanged course baseline' if p == 1 else CHANGE[e]) for e, p in zip(a.experiment, a.phase)]   # the labels of Appendix A
    cols = [('no', 'No.'), ('experiment', 'Experiment'), ('phase', 'Phase'), ('category', 'Category'), ('title', 'Title'),
            ('reference', 'Reference'), ('change', 'Change'), ('verdict', 'Verdict'), ('decision', 'Decision (rule output)'),
            ('hypothesis', 'Hypothesis'), ('model', 'Model'), ('parameters', 'Parameters'), ('MACs', 'MACs'), ('loss', 'Loss'),
            ('augmentation', 'Augmentation'), ('optimiser', 'Optimiser'), ('learning_rate', 'Learning rate'), ('schedule', 'Schedule'),
            ('weight_decay', 'Weight decay'), ('epochs', 'Epochs'), ('batch_size', 'Batch size'), ('updates_dev', 'Updates (dev)'),
            ('updates_full', 'Updates (full)'), ('dev_seeds', 'Dev seeds'), ('val_class_accuracy', 'Val accuracy'),
            ('val_class_accuracy_sd', 'Val accuracy SD'), ('val_mean_IoU', 'Val mean IoU'), ('val_mean_IoU_sd', 'Val mean IoU SD'),
            ('val_IoU_ge_0.5', 'Val IoU ≥ 0.5'), ('val_IoU_ge_0.75', 'Val IoU ≥ 0.75'), ('delta', 'Δ mean IoU'), ('se', 'SE'),
            ('two_se', 'Two SE'), ('z', 'z = Δ / SE'), ('delta_IoU_ge_0.75', 'Δ IoU ≥ 0.75'), ('accuracy_change', 'Accuracy change'),
            ('seeds_compared', 'Seeds compared'), ('train_time_s_dev_mean', 'Dev train time (s)'), ('hardware_dev', 'Dev hardware'),
            ('trained_itself', 'Trained itself'), ('kept_in_results_template', 'In results_template.csv'), ('test_models', 'Test models'),
            ('test_class_accuracy', 'Test accuracy'), ('test_mean_IoU', 'Test mean IoU'), ('test_mean_IoU_sd', 'Test mean IoU SD'),
            ('test_IoU_ge_0.5', 'Test IoU ≥ 0.5'), ('test_IoU_ge_0.75', 'Test IoU ≥ 0.75'), ('test_note', 'Test note')]
    df = a[[c for c, _ in cols]].rename(columns=dict(cols))
    ws = wb.create_sheet('Attempts')
    widths = {'No.': 5, 'Experiment': 19, 'Phase': 6, 'Category': 12, 'Title': 34, 'Reference': 14, 'Change': 30, 'Verdict': 13,
              'Decision (rule output)': 22, 'Hypothesis': 50, 'Model': 34, 'Loss': 30, 'Test note': 40, 'Dev hardware': 30}
    last = write_frame(ws, df, widths=widths, wrap=('Title', 'Change', 'Hypothesis', 'Model', 'Loss', 'Test note', 'Decision (rule output)'))
    n = len(df.columns)
    # two formula columns: the decision rule recomputed, and the parameter share of the baseline
    extra = ['Rule check (formula)', 'Parameters vs baseline (formula)']
    for k, name in enumerate(extra, n + 1):
        c = ws.cell(1, k, name)
        c.font, c.fill, c.alignment = HEAD_FONT, HEAD_FILL, Alignment(wrap_text=True, vertical='center', horizontal='center')
        ws.column_dimensions[get_column_letter(k)].width = 18
    L = {name: get_column_letter(j) for j, name in enumerate(df.columns, 1)}
    for i in range(2, last + 1):
        d, s2, acc = f"{L['Δ mean IoU']}{i}", f"{L['Two SE']}{i}", f"{L['Accuracy change']}{i}"
        c = ws.cell(i, n + 1, f'=IF(ISNUMBER({d}),IF(AND(ISNUMBER({acc}),{acc}<-0.005),"accuracy falls",'
                              f'IF({d}>{s2},"Δ > 2 SE",IF({d}>0,"0 < Δ ≤ 2 SE","Δ ≤ 0"))),"–")')
        c.font = BODY
        c = ws.cell(i, n + 2, f"=IF(ISNUMBER({L['Parameters']}{i}),{L['Parameters']}{i}/{BASE_CELL},\"\")")
        c.font, c.number_format = BODY, '0.0%'
    ws.auto_filter.ref = f'A1:{get_column_letter(n + 2)}{last}'
    verdict_colours(ws, L['Verdict'], 2, last, n + 2)
    for i in range(2, last + 1):
        ws.row_dimensions[i].height = 36
    return df, L, last


def runs_sheet(wb, L_att, last_att):
    r = pd.read_csv(os.path.join(DATA, 'runs.csv'))
    r.columns = [c.replace('_ge_', ' ≥ ').replace('_', ' ') for c in r.columns]
    ws = wb.create_sheet('Runs')
    widths = {'title': 30, 'model': 34, 'data generator': 30, 'loss': 30, 'hardware': 34, 'raw record': 48, 'checkpoint': 40,
              'configuration file': 34, 'teacher checkpoint': 30, 'data fingerprint': 18, 'config hash': 14, 'distillation': 24}
    last = write_frame(ws, r, widths=widths, freeze_col=4)
    n = len(r.columns)
    L = {name: get_column_letter(j) for j, name in enumerate(r.columns, 1)}
    c = ws.cell(1, n + 1, 'Verdict of the experiment (formula)')
    c.font, c.fill, c.alignment = HEAD_FONT, HEAD_FILL, Alignment(wrap_text=True, vertical='center', horizontal='center')
    ws.column_dimensions[get_column_letter(n + 1)].width = 16
    for i in range(2, last + 1):
        c = ws.cell(i, n + 1, f"=IFERROR(INDEX(Attempts!${L_att['Verdict']}$2:${L_att['Verdict']}${last_att},MATCH({L['experiment']}{i},Attempts!${L_att['Experiment']}$2:${L_att['Experiment']}${last_att},0)),\"–\")")
        c.font = BODY
    ws.auto_filter.ref = f'A1:{get_column_letter(n + 1)}{last}'
    verdict_colours(ws, get_column_letter(n + 1), 2, last, n + 1)
    return r, L, last


def epochs_sheet(wb):
    e = pd.read_csv(os.path.join(DATA, 'epochs.csv'))
    e.columns = [c.replace('_ge_', ' ≥ ').replace('_', ' ') for c in e.columns]
    ws = wb.create_sheet('Epochs')
    write_frame(ws, e, widths={'experiment': 19})
    for col in ('lr last',):
        j = list(e.columns).index(col) + 1
        for i in range(2, len(e) + 2):
            ws.cell(i, j).number_format = '0.000000'
    for name in e.columns:
        if name.startswith(('train ', 'val loss')) and name != 'train time s':
            j = list(e.columns).index(name) + 1
            for i in range(2, len(e) + 2):
                ws.cell(i, j).number_format = '0.000000'
    return e


def ledger_sheet(wb):
    g = pd.read_csv(os.path.join(DATA, 'ledger.csv'))
    g.columns = ['Local time', 'Workspace', 'Kind', 'Split', 'GPU', 'CPU cores', 'Jobs requested', 'Jobs completed',
                 'Container seconds', 'Wall seconds', 'USD per container-hour', 'Estimated cost (USD)', 'Configurations']
    ws = wb.create_sheet('Cloud batches')
    last = write_frame(ws, g, widths={'Local time': 18, 'Workspace': 12, 'Kind': 11, 'Configurations': 44})
    t = last + 1
    ws.cell(t, 1, 'Total (formulas)').font = font(bold=True)
    for name in ('Jobs requested', 'Jobs completed', 'Container seconds', 'Wall seconds', 'Estimated cost (USD)'):
        j = list(g.columns).index(name) + 1
        col = get_column_letter(j)
        c = ws.cell(t, j, f'=SUM({col}2:{col}{last})')
        c.font, c.number_format = font(bold=True), '0.0000' if 'USD' in name else '#,##0.0' if 'seconds' in name else '#,##0'
        c.border = Border(top=Side(style='thin', color=BLUE))
    ws.auto_filter.ref = f'A1:{get_column_letter(len(g.columns))}{last}'
    note = t + 2
    rows = [('Billed by Modal, first workspace (USD)', 1.2148), ('Billed by Modal, second workspace (USD)', 1.0127)]
    ws.cell(note, 1, 'Bills read from Modal at the time (inputs, blue; source: docs/PHASE_3_RESULTS.md, outputs/modal/usage_ledger.jsonl billing_check entries)').font = font(italic=True, color=GREY)
    for k, (label, v) in enumerate(rows, note + 1):
        ws.cell(k, 1, label).font = BODY
        c = ws.cell(k, 6, v)
        c.font, c.number_format = font(color=INPUT), '0.0000'
    ws.cell(note + 3, 1, 'Billed in total (formula)').font = font(bold=True)
    c = ws.cell(note + 3, 6, f'=F{note + 1}+F{note + 2}')
    c.font, c.number_format = font(bold=True), '0.0000'
    ws.cell(note + 4, 1, 'Share of the 5 USD budget (formula)').font = BODY
    c = ws.cell(note + 4, 6, f'=F{note + 3}/5')
    c.font, c.number_format = BODY, '0.0%'
    ws.cell(note + 5, 1, 'Workspace names are replaced by "first" and "second". Each row is one batch of cloud jobs; '
                         'the estimate is the project\'s own, not the bill.').font = font(italic=True, color=GREY)
    return g, last


def read_me(wb, counts):
    ws = wb.active
    ws.title = 'Read me'
    ws.sheet_view.showGridLines = False
    ws.column_dimensions['A'].width = 2
    ws.column_dimensions['B'].width = 30
    ws.column_dimensions['C'].width = 100
    ws['B2'] = 'ShapeVision AI: complete experiment history'
    ws['B2'].font = Font(name=FONT, size=16, bold=True, color=BLUE)
    ws['B3'] = ('Every training run, every attempt and every cloud batch of the project, with the full training settings. '
                'Companion of ShapeVision_Complete_Development_Guide (Chapter 11 and Appendices A and B).')
    ws['B3'].font = font(size=10, color=GREY)
    ws['B3'].alignment = Alignment(wrap_text=True)
    ws.merge_cells('B3:C3')
    ws.row_dimensions[3].height = 28
    rows = [
        ('Sheet', 'What it contains'),
        ('Summary', 'Counts and totals computed with formulas from the other sheets, each next to the number the guide states.'),
        ('Attempts', '61 attempts (the unchanged baseline and 60 registered configurations): the change, the verdict, all settings, '
                     'validation result (mean and SD over seeds), the difference to the reference with 2 SE, and the test result.'),
        ('Runs', '354 run records: one row per training run (development, full-data, Phase 1, timing, superseded, smoke tests) '
                 'with data, seeds, optimiser, schedule, loss, hardware, time and metrics.'),
        ('Epochs', '7,938 rows: the learning curve of every run, one row per epoch (training losses, validation metrics).'),
        ('Cloud batches', '18 batches of cloud jobs with jobs, container seconds and estimated cost; totals by formula.'),
        ('', ''),
        ('How to read the colours', ''),
        ('Accepted', 'kept by the decision rule (Δ > 2 SE and accuracy falls by at most 0.5 points), or kept for free'),
        ('Rejected', 'no gain, or a gain bought with lower accuracy'),
        ('Inconclusive', 'a positive difference that is not larger than 2 SE ("no clear benefit")'),
        ('Reference', 'the baselines that every change is compared with'),
        ('Ablation', 'a part removed on purpose to measure its contribution'),
        ('Screening only', 'two seeds, used only to rank ideas; not judged'),
        ('Size ladder', 'the compact students of Phase 4; selected by the size rule, no single reference'),
        ('Blue numbers', 'inputs typed in from the guide or the bills (on Summary: the numbers the guide states)'),
        ('', ''),
        ('Important', 'Validation numbers (1,000 images held out from the 6,000 training images) made every decision. Test numbers '
                      '(make_shapes(1000, seed=1)) were measured once, on 15 December 2026 at 20:48, after all decisions were frozen.'),
        ('Baseline parameters', 548615),
        ('Sources', 'outputs/experiments/runs/*/metrics.json and the Phase 1 logs, compiled by Learning_Guide/source/build_history.py; '
                    'results_template.csv; outputs/modal/usage_ledger.jsonl. Times are comparable only on the same hardware.'),
        ('Filters', 'Every data sheet has filters in its header row and frozen panes. Sorting keeps the colours.'),
    ]
    r0 = 5
    for k, (a, b) in enumerate(rows, r0):
        ws.cell(k, 2, a)
        ws.cell(k, 3, b)
        ws.cell(k, 2).font = font(size=10, bold=bool(a))
        ws.cell(k, 3).font = font(size=10)
        ws.cell(k, 3).alignment = Alignment(wrap_text=True, vertical='top')
        ws.cell(k, 2).alignment = Alignment(vertical='top')
        if a in VERDICT:
            fg, bg = VERDICT[a]
            ws.cell(k, 2).font = font(size=10, bold=True, color=fg)
            ws.cell(k, 2).fill = PatternFill('solid', fgColor=bg)
        if a in ('Sheet', 'How to read the colours'):
            ws.cell(k, 2).font = font(size=10, bold=True, color=BLUE)
            ws.cell(k, 3).font = font(size=10, bold=True, color=BLUE)
    for k in range(r0, r0 + len(rows)):
        if len(str(ws.cell(k, 3).value or '')) > 110:
            ws.row_dimensions[k].height = 28
    global BASE_CELL
    at = {a: k for k, (a, b) in enumerate(rows, r0) if a}
    base = ws.cell(at['Baseline parameters'], 3)
    base.font, base.number_format, base.alignment = font(size=10, color=INPUT), '#,##0', Alignment(horizontal='left')
    BASE_CELL = f"'Read me'!$C${at['Baseline parameters']}"
    ws.cell(at['Blue numbers'], 2).font = font(size=10, bold=True, color=INPUT)


def summary(wb, L_att, last_att, L_run, last_run, counts):
    ws = wb.create_sheet('Summary', 1)
    ws.sheet_view.showGridLines = False
    for col, w in zip('ABCDE', (52, 16, 16, 10, 60)):
        ws.column_dimensions[col].width = w
    ws['A1'] = 'Summary: counts from the data sheets (formulas) against the numbers stated in the guide'
    ws['A1'].font = Font(name=FONT, size=13, bold=True, color=BLUE)
    R = lambda name: f"Runs!${L_run[name]}$2:${L_run[name]}${last_run}"
    A = lambda name: f"Attempts!${L_att[name]}$2:${L_att[name]}${last_att}"
    row = 3

    def block(title, items):
        nonlocal row
        header(ws, row, [title, 'From the data', 'In the guide', 'Check', 'Note'], height=20)
        ws.cell(row, 1).alignment = Alignment(horizontal='left', vertical='center')
        row += 1
        first = row
        for label, formula, expected, fmt, note in items:
            ws.cell(row, 1, label).font = BODY
            c = ws.cell(row, 2, formula)
            c.font, c.number_format = BODY, fmt
            c = ws.cell(row, 3, expected)
            c.font, c.number_format = font(color=INPUT), fmt
            if expected is None or expected == '':
                ws.cell(row, 4, '').font = BODY
            else:
                tol = 0.5 if fmt == '#,##0' else 0.0005
                ws.cell(row, 4, f'=IF(ABS(B{row}-C{row})<={tol},"OK","CHECK")').font = font(bold=True)
            ws.cell(row, 5, note).font = font(color=GREY)
            row += 1
        ws.conditional_formatting.add(f'D{first}:D{row - 1}', FormulaRule(formula=[f'$D{first}="OK"'], font=Font(bold=True, color='1B7F4B')))
        ws.conditional_formatting.add(f'D{first}:D{row - 1}', FormulaRule(formula=[f'$D{first}="CHECK"'], font=Font(bold=True, color='B3261E'), fill=PatternFill('solid', fgColor='FBE6E4', bgColor='FBE6E4')))
        row += 1

    types = [('development', 193, 'Phases 2 to 4, 5,000 training images, judged on validation'),
             ('full-data', 129, 'the 43 kept recipes retrained on all 6,000 images, seeds 0 to 2'),
             ('Phase 1 reproduction', 2, 'baseline.py run twice, unchanged'), ('Phase 1 seed study', 10, 'baseline.py with seeds 0 to 9'),
             ('Phase 1 metric check', 1, 'metrics recomputed once'), ('timing only', 5, 'retrained on a T4 only to measure time'),
             ('superseded', 3, 'local runs replaced by cloud runs'), ('smoke test', 11, 'one- or two-epoch pipeline checks')]
    items = [(f'Run records: {t}', f'=COUNTIF({R("run type")},"{t}")', e, '#,##0', n) for t, e, n in types]
    items.append(('All run records', f'=COUNTA({R("run no")})', 354, '#,##0', 'one row per metrics.json or Phase 1 log entry'))
    items.append(('Counted training runs (development + full-data)', f'=COUNTIF({R("run type")},"development")+COUNTIF({R("run type")},"full-data")', 322, '#,##0', ''))
    block('Run records', items)

    hw = [('Modal CPU container, 4 cores / 8 threads', 98, 51), ('Modal T4 GPU + 2 CPU cores', 60, 68),
          ('local PC (Ryzen 5 7600X), 2 threads', 35, 10)]
    items = []
    for h, dev, full in hw:
        items.append((f'Development runs on {h}', f'=COUNTIFS({R("run type")},"development",{R("hardware")},"{h}")', dev, '#,##0', ''))
        items.append((f'Full-data runs on {h}', f'=COUNTIFS({R("run type")},"full-data",{R("hardware")},"{h}")', full, '#,##0', ''))
    block('Hardware of the counted runs', items)

    def counted(col):
        return f'SUMIFS({R(col)},{R("run type")},"development")+SUMIFS({R(col)},{R("run type")},"full-data")'
    items = [('Parameter updates of the counted runs', '=' + counted('total updates'), 749052, '#,##0', ''),
             ('Image presentations of the counted runs', '=' + counted('image presentations'), 42816000, '#,##0', 'images shown, repeats included'),
             ('Training hours of the counted runs', f'=({counted("training time s")})/3600', 9.702, '0.000', 'sum of per-run training time; hardware differs')]
    block('Training effort', items)

    verdicts = [('Accepted', 15), ('Rejected', 17), ('Inconclusive', 8), ('Reference', 2), ('Ablation', 5), ('Screening only', 7), ('Size ladder', 7)]
    items = [(f'Attempts: {v}', f'=COUNTIF({A("Verdict")},"{v}")', e, '#,##0', '') for v, e in verdicts]
    items.append(('All attempts', f'=COUNTA({A("Experiment")})', 61, '#,##0', 'the unchanged baseline and 60 registered configurations'))
    items.append(('Configurations in the official test evaluation', f'=COUNTIFS({A("Test models")},">0",{A("Phase")},">1")', 44, '#,##0', '43 retrained recipes plus p2_square; baseline.py scored the test set itself in Phase 1'))
    items.append(('Models in the official test evaluation', f'=SUMIFS({A("Test models")},{A("Phase")},">1")', 132, '#,##0', 'three trainings per configuration'))
    block('Attempts and verdicts', items)

    def att(name, col):
        return f'INDEX({A(col)},MATCH("{name}",{A("Experiment")},0))'
    items = [('Baseline (p2_baseline): validation mean IoU', '=' + att('p2_baseline', 'Val mean IoU'), 0.8066, '0.0000', 'five seeds, 5,000 training images'),
             ('Baseline (p2_baseline): test mean IoU', '=' + att('p2_baseline', 'Test mean IoU'), 0.8364, '0.0000', 'three trainings on all 6,000 images'),
             ('Teacher D (p3_d): validation mean IoU', '=' + att('p3_d', 'Val mean IoU'), 0.9590, '0.0000', ''),
             ('Teacher D (p3_d): test mean IoU', '=' + att('p3_d', 'Test mean IoU'), 0.9598, '0.0000', ''),
             ('Final model (p4_s50_long): validation mean IoU', '=' + att('p4_s50_long', 'Val mean IoU'), 0.9506, '0.0000', ''),
             ('Final model (p4_s50_long): test mean IoU', '=' + att('p4_s50_long', 'Test mean IoU'), 0.9523, '0.0000', 'mean of seeds 0, 1, 2'),
             ('Final model: test accuracy', '=' + att('p4_s50_long', 'Test accuracy'), 0.9997, '0.0000', ''),
             ('Final model: parameters', '=' + att('p4_s50_long', 'Parameters'), 44326, '#,##0', ''),
             ('Final model: parameter reduction against the baseline', '=1-' + att('p4_s50_long', 'Parameters') + '/' + BASE_CELL, 0.919, '0.0%', '548,615 → 44,326')]
    block('Milestones (looked up in Attempts)', items)

    items = [('Cloud jobs requested', "='Cloud batches'!G20", 300, '#,##0', 'plus 188 jobs in reservations = 488 in the audit'),
             ('Cloud jobs completed', "='Cloud batches'!H20", 288, '#,##0', ''),
             ('Own cost estimate of the batches (USD)', "='Cloud batches'!L20", 2.9592, '0.0000', 'not the bill'),
             ('Billed by Modal in total (USD)', "='Cloud batches'!F25", 2.2275, '0.0000', '1.2148 + 1.0127; budget 5 USD')]
    block('Cloud', items)
    ws.freeze_panes = 'A3'


def finish(path):
    wb = Workbook()
    counts = json.load(open(os.path.join(DATA, 'counts.json'), encoding='utf-8'))
    read_me(wb, counts)
    _, L_att, last_att = attempts_sheet(wb)
    _, L_run, last_run = runs_sheet(wb, L_att, last_att)
    epochs_sheet(wb)
    g, last_g = ledger_sheet(wb)
    assert last_g == 19, last_g                     # totals in row 20, bills in rows 23 and 24, total bill in 25
    summary(wb, L_att, last_att, L_run, last_run, counts)
    for ws in wb.worksheets:
        ws.sheet_properties.tabColor = {'Read me': BLUE, 'Summary': '1F6F78'}.get(ws.title, 'A0A7B0')
    wb.properties.title = 'ShapeVision AI: complete experiment history'
    wb.properties.creator = 'ShapeVision AI learning guide'
    wb.save(path)
    print('written', path)


if __name__ == '__main__':
    finish(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'Complete_Experiment_History.xlsx'))
