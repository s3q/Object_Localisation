"""Build Learning_Guide/Reproduction_Cheat_Sheet.pdf: commands, equations, architectures and results on four pages.

    python build_cheatsheet.py [out.pdf]

Everything is taken from the same sources as the guide, so that the two cannot disagree: numbers from
guide_data.value() and the result files in outputs/, the commands and lists from the chapter files, the code
from reproduce/my_shapevision.py. Parameter counts and multiply-accumulates are computed here and checked
against the totals. The HTML is printed to PDF by Microsoft Edge (headless, with its own temporary profile).
"""
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
from latex2mathml.converter import convert
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PowerShellLexer, PythonLexer

from guide_data import value

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CH = os.path.join(HERE, 'chapters')
EDGE = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'


# ------------------------------------------------------------------------------------------------ helpers
def md(text):
    """The inline markup of the chapters: `code`, **bold**, *italic*."""
    t = html.escape(text, quote=False)
    t = re.sub(r'`([^`]+)`', r'<code>\1</code>', t)
    t = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', t)
    t = re.sub(r'(?<![\w*])\*([^*]+)\*(?!\w)', r'<i>\1</i>', t)
    return t


def math(latex, block=False):
    return convert(latex, display='block' if block else 'inline')


def code(src, lang='python', start=None):
    lexer = PythonLexer() if lang == 'python' else PowerShellLexer()
    fmt = HtmlFormatter(noclasses=True, style='default', nowrap=False, linenos='inline' if start else False,
                        linenostart=start or 1, cssstyles='margin:0', prestyles='margin:0')
    return f'<div class="code">{highlight(src.rstrip(), lexer, fmt)}</div>'


def chapter(name):
    with open(os.path.join(CH, name), encoding='utf-8') as f:
        return f.read()


def block_after(text, marker):
    """The lines of the ::snippet / ::output block whose header line contains `marker`."""
    lines = text.split('\n')
    i = next(k for k, l in enumerate(lines) if l.startswith('::') and marker in l)
    out = []
    for l in lines[i + 1:]:
        if l.strip() == '::end':
            return '\n'.join(out)
        out.append(l)
    raise ValueError(marker)


def table_rows(text, key):
    """Rows of the ::table block `key` (header row first)."""
    lines = text.split('\n')
    i = next(k for k, l in enumerate(lines) if l.startswith('::table ' + key + ' '))
    rows = []
    for l in lines[i + 1:]:
        if l.strip() == '::end':
            return rows
        rows.append([c.strip() for c in l.strip().strip('|').split('|')])
    raise ValueError(key)


def html_table(rows, cls='', head=True, widths=None, aligns=None):
    out = [f'<table class="{cls}">']
    if widths:
        out.append('<colgroup>' + ''.join(f'<col style="width:{w}%">' for w in widths) + '</colgroup>')
    for i, r in enumerate(rows):
        tag = 'th' if head and i == 0 else 'td'
        cells = []
        for j, c in enumerate(r):
            al = f' style="text-align:{dict(r="right", c="center")[aligns[j]]}"' if aligns and aligns[j] != 'l' and tag == 'td' else ''
            cells.append(f'<{tag}{al}>{c}</{tag}>')
        cls_r = ' class="total"' if r and str(r[0]).startswith('<b>total') else ''
        out.append(f'<tr{cls_r}>' + ''.join(cells) + '</tr>')
    out.append('</table>')
    return '\n'.join(out)


# ------------------------------------------------------------------------------------------------ verified numbers
def architectures():
    """Layer tables of the baseline and the final model; the sums are checked against the known totals."""
    conv = lambda cin, cout, k=3: cout * (cin * k * k + 1)
    dense = lambda nin, nout: nin * nout + nout
    macs_conv = lambda h, cin, cout, k=3: h * h * cout * cin * k * k
    base = [('conv 1, 3 × 3, ReLU', '16 × 64 × 64', '16·(1·9) + 16', conv(1, 16), macs_conv(64, 1, 16)),
            ('max-pool 2 × 2', '16 × 32 × 32', '–', 0, 0),
            ('conv 2, 3 × 3, ReLU', '32 × 32 × 32', '32·(16·9) + 32', conv(16, 32), macs_conv(32, 16, 32)),
            ('max-pool 2 × 2', '32 × 16 × 16', '–', 0, 0),
            ('conv 3, 3 × 3, ReLU', '64 × 16 × 16', '64·(32·9) + 64', conv(32, 64), macs_conv(16, 32, 64)),
            ('max-pool 2 × 2, flatten', '4,096', '–', 0, 0),
            ('dense, ReLU', '128', '4,096·128 + 128', dense(4096, 128), 4096 * 128),
            ('class head', '3 scores', '128·3 + 3', dense(128, 3), 128 * 3),
            ('box head, sigmoid', '4 (x, y, w, h)', '128·4 + 4', dense(128, 4), 128 * 4)]
    final = [('conv 1–3 as baseline', '64 × 16 × 16', '160 + 4,640 + 18,496', conv(1, 16) + conv(16, 32) + conv(32, 64),
              macs_conv(64, 1, 16) + macs_conv(32, 16, 32) + macs_conv(16, 32, 64)),
             ('heat map: 1 × 1 conv on conv 3', '1 × 16 × 16', '64·1 + 1', conv(64, 1, 1), 16 * 16 * 64),
             ('soft-argmax over 256 cells', 'centre x, y', 'none', 0, 2 * 256),
             ('max-pool 2 × 2', '64 × 8 × 8', '–', 0, 0),
             ('average pool to 2 × 2, flatten', '256', '–', 0, 0),
             ('dense, ReLU', '80', '256·80 + 80', dense(256, 80), 256 * 80),
             ('class head', '3 scores', '80·3 + 3', dense(80, 3), 80 * 3),
             ('size head, sigmoid', 'w, h', '80·2 + 2', dense(80, 2), 80 * 2)]
    pb, mb = sum(r[3] for r in base), sum(r[4] for r in base)
    pf, mf = sum(r[3] for r in final), sum(r[4] for r in final)
    assert (pb, mb) == (548615, 10552192), (pb, mb)
    assert (pf, mf) == (44326, 10064784), (pf, mf)
    assert pb == int(value('p:p2_baseline').replace(',', '')) and pf == int(value('p:p4_s50_long').replace(',', ''))
    fmt = lambda rows, p, m: ([['Layer', 'Output', 'Calculation', 'Parameters', 'MACs']] +
                              [[a, b, c, f'{d:,}' if d else '0', f'{e:,}' if e else '0'] for a, b, c, d, e in rows] +
                              [['<b>total</b>', '', '', f'<b>{p:,}</b>', f'<b>{m:,}</b>']])
    return fmt(base, pb, mb), fmt(final, pf, mf)


def results():
    bench = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')).set_index('config')
    dep = pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'test_deployed_models.csv')).set_index('file')
    kib = lambda b: f'{b / 1024:,.1f} KiB'
    rows = [['Model', 'Change', 'Parameters', 'Validation mean IoU', 'Test accuracy', 'Test mean IoU', 'Test IoU ≥ 0.75', 'ONNX file', 'Latency']]
    spec = [('baseline', 'p2_baseline', 'controlled baseline, 6 epochs'), ('R', 'p2_epochs30', '30 epochs'),
            ('C', 'p3_comb', 'R + cosine + soft-argmax + GIoU'), ('teacher D', 'p3_d', 'C + 2 conv/block + 60 epochs + batch 32'),
            ('<b>final model</b>', 'p4_s50_long', '2 × 2 grid, 80 units, 60 epochs, batch 32')]
    for label, n, change in spec:
        b = bench.loc[n] if n in bench.index else None
        rows.append([label, change, value('p:' + n), value('v:' + n), value('ta:' + n), value('t:' + n), value('t75:' + n),
                     kib(b.onnx_fp32_bytes) if b is not None else '–', f'{b.onnx_fp32_median_ms:.3f} ms' if b is not None else '–'])
    f = bench.loc['p4_s50_long']
    for label, key, ms in (('deployed file (seed 0)', 'models/recommended.onnx', f.onnx_fp32_median_ms),
                           ('INT8 file (seed 0), not deployed', 'models/recommended_int8.onnx', f.onnx_int8_median_ms)):
        d = dep.loc[key]
        rows.append([label, key.split('/')[-1], '44,326', '–', f'{d.class_accuracy:.4f}', f'{d.mean_IoU:.4f}', f'{d["IoU_ge_0.75"]:.3f}',
                     kib(d.size_bytes), f'{ms:.3f} ms'])
    assert int(f.onnx_fp32_bytes) == 184215 and round(f.onnx_fp32_median_ms, 3) == 0.148
    return rows


# ------------------------------------------------------------------------------------------------ the page
CSS = """
@page { size: A4; margin: 11mm 12mm 12mm 12mm;
  @bottom-left { content: "ShapeVision AI · reproduction cheat sheet"; font: 7pt Calibri, sans-serif; color: #5A6169; }
  @bottom-right { content: "page " counter(page) " of " counter(pages); font: 7pt Calibri, sans-serif; color: #5A6169; } }
* { box-sizing: border-box; }
body { font-family: Calibri, 'Segoe UI', sans-serif; font-size: 8.6pt; line-height: 1.28; color: #1A1A1A; margin: 0; }
h1 { font-size: 19pt; color: #12436D; margin: 0 0 1mm 0; }
.sub { color: #5A6169; font-size: 9pt; margin-bottom: 3mm; border-bottom: 1.4pt solid #1F6F78; padding-bottom: 2mm; }
h2 { font-size: 11.5pt; color: #12436D; margin: 3.2mm 0 1.4mm 0; border-bottom: 0.6pt solid #C9CED6; padding-bottom: 0.6mm; }
h2 .ref { float: right; font-size: 7.6pt; color: #5A6169; font-weight: normal; padding-top: 2.5pt; }
h3 { font-size: 9pt; color: #1F6F78; margin: 2.2mm 0 0.8mm 0; }
p { margin: 0.8mm 0; }
code { font-family: Consolas, monospace; font-size: 7.8pt; color: #12436D; }
.code { background: #F4F6F8; border: 0.5pt solid #DDE1E6; border-radius: 2pt; padding: 1.2mm 1.8mm; margin: 0.8mm 0 1.6mm 0; break-inside: avoid; }
.code pre { font-family: Consolas, monospace; font-size: 7.2pt; line-height: 1.25; white-space: pre-wrap; margin: 0; }
.code .linenos, .code span.linenos { color: #A0A7B0 !important; }
table { border-collapse: collapse; width: 100%; margin: 0.8mm 0 1.6mm 0; break-inside: avoid; }
th { background: #E8EEF5; color: #12436D; font-weight: bold; text-align: left; border-bottom: 0.8pt solid #12436D; padding: 0.8mm 1.2mm; font-size: 7.8pt; vertical-align: bottom; }
td { border-bottom: 0.4pt solid #DDE1E6; padding: 0.6mm 1.2mm; font-size: 7.8pt; vertical-align: top; }
tr.total td { border-top: 0.8pt solid #12436D; border-bottom: 0.8pt solid #12436D; }
.two { display: grid; grid-template-columns: 1fr 1fr; column-gap: 5mm; }
.cols { column-count: 2; column-gap: 6mm; }
.eq { break-inside: avoid; margin: 0 0 2.2mm 0; }
.eq .name { font-weight: bold; color: #1F6F78; font-size: 8.4pt; }
.eq .where { color: #5A6169; font-size: 7.8pt; }
math { font-family: 'Cambria Math', math; font-size: 10.5pt; }
math[display="block"] { margin: 0.6mm 0 0.4mm 0; }
.box { border-left: 2.4pt solid #1F6F78; background: #EEF5F5; padding: 1.4mm 2.4mm; margin: 1.4mm 0; break-inside: avoid; }
.warn { border-left-color: #9A5200; background: #FFF6E8; }
.page { break-after: page; }
.v-accepted { color: #1B7F4B; font-weight: bold; } .v-rejected { color: #B3261E; font-weight: bold; }
.v-inconclusive { color: #9A5200; font-weight: bold; } .v-screening { color: #5A6169; font-weight: bold; } .v-ablation { color: #5B3FA8; font-weight: bold; }
ol, ul { margin: 0.6mm 0 0.6mm 4.5mm; padding: 0; } li { margin: 0.3mm 0; }
.small { font-size: 7.6pt; color: #5A6169; }
"""


def page_commands():
    c15, c12, c14 = chapter('15_reproduction.md'), chapter('12_modal.md'), chapter('14_dashboard.md')
    pip = block_after(c15, 'versions are those of the project')
    lines = c15.split('\n')
    data_cmd = next(l for l in lines if l.startswith('python -c "from shapes import make_shapes'))
    expected = block_after(c15, '::output Expected')
    route_a = block_after(c15, 'Route A (project files)')
    route_b = block_after(c15, 'copy shapes.py and my_shapevision.py into the folder')
    app = block_after(c14, 'Starting the dashboard')
    cloud = block_after(c12, 'Example commands')
    cloud_sel = '\n'.join(l for l in cloud.split('\n') if l.startswith(('pip install modal', 'modal token new', 'modal profile current')) or '--dry-run' in l
                          or ('p3_d' in l and '--split full' not in l) or '--download' in l)
    data_rows = [['Set', 'How it is made', 'Content'],
                 ['training pool', '<code>make_shapes(6000, seed=0)</code>', 'X (6000, 1, 64, 64) float32, values 0 … 1.2; y int64: 0 circle, 1 square, 2 triangle; B float32 (x<sub>c</sub>, y<sub>c</sub>, w, h) / 64'],
                 ['development split', '<code>stratified_split(y, n_val=1000, seed=4216)</code>', '5,000 training + 1,000 validation images (334 / 336 / 330 per class); every decision is made on validation'],
                 ['full data', 'all 6,000 images', 'the final retraining of a fixed recipe (seeds 0, 1, 2), no validation'],
                 ['test set', '<code>make_shapes(1000, seed=1)</code>', 'opened once, after all decisions were frozen (15 Dec 2026, 20:48); never train or tune on it'],
                 ['pixels ↔ fractions', 'multiply / divide by 64', 'corners = centre ± size / 2; pixel (row r, column c) is centred at (c, r)']]
    return f"""
<div class="page">
<h1>ShapeVision AI · reproduction cheat sheet</h1>
<div class="sub">Commands, equations, architectures and results of the project on four pages. Companion of the guide
<i>ShapeVision AI – Complete Development Journey, Technical Explanation and Reproduction Guide</i>; chapter numbers refer to it.
All numbers come from the project's records; validation numbers decided, test numbers were measured once.</div>
<h2>1 Data <span class="ref">Chapters 2, 5.1, 11</span></h2>
{html_table(data_rows, widths=[13, 29, 58])}
<h2>2 Commands <span class="ref">Chapter 15 (Windows PowerShell, project folder)</span></h2>
<h3>Python 3.13, a virtual environment and the packages of the project</h3>
{code('py -3.13 -m venv .venv' + chr(10) + '.venv\\Scripts\\Activate.ps1                       # the prompt now starts with (.venv)' + chr(10) + pip, 'ps')}
<h3>Check the data and train the baseline</h3>
{code(data_cmd + chr(10) + '# expected: ' + expected.strip() + chr(10) + 'python baseline.py                                 # about 20 s on a modern CPU; mean IoU between about 0.81 and 0.85', 'ps')}
<h3>Route A: the project's experiment pipeline</h3>
{code(route_a, 'ps')}
<h3>Route B: your own compact implementation (<code>Learning_Guide/source/reproduce/my_shapevision.py</code>)</h3>
{code(route_b + chr(10) + 'python Learning_Guide/source/reproduce/check_reproduce.py   # split, model, weights, loss and ONNX equal to the project: ALL CHECKS PASSED', 'ps')}
<h3>Tests, deployment and the dashboard</h3>
{code('python -m unittest discover -s tests                     # 91 tests' + chr(10) + 'python -m shapevision_ai predict --n 8                   # the deployed ONNX model on 8 new generated scenes' + chr(10) + 'python -m shapevision_ai benchmark                       # batch-1 CPU latency' + chr(10) + app, 'ps')}
<h3>Cloud training on Modal (optional; costs money; never print or commit the token)</h3>
{code(cloud_sel, 'ps')}
<div class="box warn"><b>The single test evaluation</b> (<code>final_evaluation.py --freeze</code>, then <code>--evaluate</code>) has already run once in the project.
The script refuses a second evaluation. In your own project, run it only after every choice is written down, and keep a log of every access.</div>
</div>"""


EQS = [
    ('Network arithmetic', [
        ('Output size of a convolution or pooling', r'n_{out} = \left\lfloor \frac{n_{in} + 2p - k}{s} \right\rfloor + 1', 'p padding, k kernel, s stride; 3 × 3, p = 1, s = 1 keeps 64 → 64'),
        ('Parameters', r'P_{conv} = C_{out}\,(C_{in} k^{2} + 1), \qquad P_{dense} = n_{in} n_{out} + n_{out}', 'one bias per filter or neuron; pooling, ReLU, softmax have none'),
        ('Multiply–accumulates', r'\text{MACs}_{conv} = H_{out} W_{out} C_{out} C_{in} k^{2}, \qquad \text{MACs}_{dense} = n_{in} n_{out}', 'FLOPs ≈ 2 × MACs'),
        ('Updates of one training', r'\text{updates} = \text{epochs} \times \left\lceil N / \text{batch} \right\rceil', 'final model: 60 × ⌈5,000 / 32⌉ = 9,420 (dev), 60 × 188 = 11,280 (full)'),
    ]),
    ('Class: softmax and cross-entropy', [
        ('Softmax and cross-entropy', r'p_{i} = \frac{e^{z_{i}}}{\sum_{j} e^{z_{j}}}, \qquad \text{CE} = -\ln\, p_{t}', 'z logits, t the true class; guessing among 3 classes gives ln 3 = 1.099'),
        ('Gradient of CE with respect to the logits', r'\frac{\partial \text{CE}}{\partial z_{i}} = p_{i} - \mathbb{1}[i = t]', 'probability minus truth'),
        ('Precision, recall, F1', r'P = \frac{TP}{TP + FP}, \quad R = \frac{TP}{TP + FN}, \quad F_{1} = \frac{2PR}{P + R}', 'per class; macro F1 averages the classes'),
    ]),
    ('Box: losses and IoU', [
        ('Smooth-L1 (β = 0.05, fractions of the image)', r'\ell(e) = \begin{cases} \frac{e^{2}}{2\beta} & \left| e \right| < \beta \\ \left| e \right| - \frac{\beta}{2} & \text{otherwise} \end{cases}', 'e = prediction − label per coordinate; mean over the 4 coordinates and the batch'),
        ('Intersection over union', r'\text{IoU} = \frac{I}{A_{P} + A_{T} - I}', 'hit at IoU ≥ 0.5; strict at ≥ 0.75; mean IoU is the main measure'),
        ('GIoU and DIoU losses', r'L_{GIoU} = 1 - \text{IoU} + \frac{\left| C \right| - \left| P \cup T \right|}{\left| C \right|}, \qquad L_{DIoU} = 1 - \text{IoU} + \frac{d^{2}}{c^{2}}', 'C smallest box around both; d distance of the centres; c diagonal of C'),
        ('Loss of the final model', r'L = \text{CE} + 5\,\text{SL1}_{\beta = 0.05} + 2\,L_{GIoU}', 'baseline: CE + 5 SL1'),
    ]),
    ('Optimisation', [
        ('Gradient descent', r'w \leftarrow w - \eta \frac{\partial L}{\partial w}', 'η = 0.001 in every run of the project'),
        ('Adam (β₁ = 0.9, β₂ = 0.999): running averages', r'm \leftarrow 0.9\, m + 0.1\, g, \qquad v \leftarrow 0.999\, v + 0.001\, g^{2}', 'g gradient of this step; m and v start at 0'),
        ('Adam: the step', r'w \leftarrow w - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + 10^{-8}}, \qquad \hat{m} = \frac{m}{1 - 0.9^{k}}, \quad \hat{v} = \frac{v}{1 - 0.999^{k}}', 'k number of steps so far; the first step is ±η for every weight'),
        ('Cosine decay per update', r'\eta_{k} = \frac{\eta_{0}}{2} \left( 1 + \cos \frac{\pi k}{K} \right)', 'k update, K all updates; from 0.001 to 0'),
    ]),
    ('Soft-argmax centre', [
        ('Weights and expected position', r'p_{i} = \frac{e^{z_{i}}}{\sum_{j} e^{z_{j}}}, \qquad \hat{x} = \sum_{i} p_{i} x_{i}, \quad \hat{y} = \sum_{i} p_{i} y_{i}', '256 cells of the 16 × 16 heat map'),
        ('Cell centres (pixels)', r'x_{k} = (k + 0.5) \cdot 4 - 0.5, \qquad k = 0, 1, \dots, 15', '1.5, 5.5, …, 61.5 px; divided by 64 in the code'),
        ('Gradient', r'\frac{\partial \hat{x}}{\partial z_{i}} = p_{i} (x_{i} - \hat{x})', 'cells right of the estimate pull it right'),
    ]),
    ('Comparing configurations', [
        ('Mean and standard deviation over seeds', r'\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_{i}, \qquad s = \sqrt{\frac{1}{n - 1} \sum_{i=1}^{n} (x_{i} - \bar{x})^{2}}', ''),
        ('Difference and its standard error', r'\Delta = \bar{x}_{new} - \bar{x}_{ref}, \qquad SE = \sqrt{\frac{s_{new}^{2}}{n_{new}} + \frac{s_{ref}^{2}}{n_{ref}}}', 'validation mean IoU, same seeds and split'),
        ('Decision rule (fixed before Phase 2)', r'\text{keep if } \Delta > 2\,SE \text{ and accuracy falls by at most } 0.005', 'inconclusive if 0 < Δ ≤ 2 SE (then seeds 3 and 4); reject otherwise'),
    ]),
    ('Distillation and quantisation', [
        ('Softmax with temperature', r'p_{i}(T) = \frac{e^{z_{i} / T}}{\sum_{j} e^{z_{j} / T}}, \qquad \text{KL}(p \,\|\, q) = \sum_{i} p_{i} \ln \frac{p_{i}}{q_{i}}', 'T = 4 in the project'),
        ('Distillation loss (tested; not adopted in this project)', r'L_{KD} = L + T^{2}\,\text{KL}\left(p^{t}(T) \,\|\, p^{s}(T)\right) + 5\,\text{SL1}(b, b^{t})', 'L the loss above; t teacher, s student, b box; T² keeps the gradient size'),
        ('Quantisation to 8 bits', r'q = \text{clip}\left( \text{round}\left( \frac{x}{s} \right) + z,\; q_{min},\; q_{max} \right), \qquad \hat{x} = s (q - z)', 'weights: symmetric, s = max|w| / 127, z = 0; error ≤ s / 2'),
    ]),
]


def page_equations():
    parts = ['<div class="page"><h2>3 Equations <span class="ref">Chapters 1, 3–10</span></h2><div class="cols">']
    for group, items in EQS:
        for k, (name, latex, where) in enumerate(items):
            head = f'<h3>{group}</h3>' if k == 0 else ''
            parts.append(f'<div class="eq">{head}<div class="name">{name}</div>{math(latex, True)}'
                         + (f'<div class="where">{where}</div>' if where else '') + '</div>')
    parts.append('</div></div>')
    return '\n'.join(parts)


def page_architectures():
    base, final = architectures()
    with open(os.path.join(HERE, 'reproduce', 'my_shapevision.py'), encoding='utf-8') as f:
        src = f.read().split('\n')
    student = '\n'.join(src[36:66])                            # lines 37 to 66: the class Student
    assert student.startswith('class Student') and 'return self.cls(h)' in student
    export = block_after(chapter('15_reproduction.md'), '::snippet python | export.py')
    al = ['l', 'l', 'l', 'r', 'r']
    return f"""
<div class="page">
<h2>4 Architectures <span class="ref">Chapters 3, 7, 8</span></h2>
<div class="two">
<div><h3>Baseline (<code>baseline.py</code>): regression of the centre by a dense layer</h3>
{html_table(base, widths=[31, 19, 24, 13, 13], aligns=al)}
<p class="small">The dense layer holds 95.6 % of the parameters but only 5 % of the multiply–accumulates.</p></div>
<div><h3>Final model (<code>p4_s50_long</code>): centre by soft-argmax, size and class from a small dense part</h3>
{html_table(final, widths=[34, 17, 23, 13, 13], aligns=al)}
<p class="small">The trunk is the same. Average pooling shrinks the dense input from 4,096 to 256 values: −91.9 % parameters, −4.6 % arithmetic.</p></div>
</div>
<p><b>Teacher D</b> (<code>p3_d</code>, 596,918 parameters): two 3 × 3 convolutions per block (16-32-64), soft-argmax centre, dense 128 on the 8 × 8 map, 60 epochs, batch 32.
<b>Students of Phase 4</b>: the same trunk with a 4 × 4 grid (155k or 73k parameters), a 2 × 2 grid (44k, the final model) or a 1 × 1 grid (26k), and narrower or separable trunks (7k, 6k).</p>
<h3>The final model in code (<code>my_shapevision.py</code>, lines 37–66; identical outputs to the project model, checked by <code>check_reproduce.py</code>)</h3>
{code(student, 'python', start=37)}
<h3>Export to ONNX (Chapter 15, step 16): the file is about 180 KiB</h3>
{code(export, 'python')}
</div>"""


def page_results():
    c13, c15 = chapter('13_results.md'), chapter('15_reproduction.md')
    recipe = [['Setting', 'Final model (<code>p4_s50_long</code>)', 'Why'],
              ['data', 'development: 5,000 training + 1,000 validation images; final: all 6,000 images', 'decide on validation, then retrain the fixed recipe'],
              ['model', '<code>Student(grid=2, hidden=80)</code>, 44,326 parameters', 'smallest model that met the selection rule'],
              ['initialisation', '<code>torch.manual_seed(seed)</code>, then build the model; seeds 0, 1, 2', 'same random start as <code>baseline.py</code>'],
              ['optimiser', 'Adam, learning rate 0.001, no weight decay', 'AdamW was tested and rejected'],
              ['schedule', 'cosine from 0.001 to 0, recomputed at every update; no warm-up', 'accepted at 30 epochs'],
              ['epochs, batch', '60 epochs, batch 32: 9,420 updates (dev), 11,280 (full)', 'more updates helped every model'],
              ['loss', 'CE + 5 smooth-L1 (β 0.05) + 2 GIoU', 'GIoU optimises the measured quantity'],
              ['augmentation, stopping', 'none; the last epoch is kept', 'flips and early stopping gave no clear benefit'],
              ['hardware, time', f'cloud T4 GPU: {value("time:p4_s50_long")} per development run (60 epochs); a CPU is enough', 'times differ between machines'],
              ['deployment', 'ONNX FP32, opset 18, dynamic batch, metadata removed; run by ONNX Runtime on one CPU thread', 'INT8 lost 0.0051 validation IoU (limit 0.005)']]
    verdicts = table_rows(c13, 'tab-verdicts')
    vt = [['Verdict', 'Ideas of Phases 2 to 4']]
    cls = {'accepted': 'accepted', 'rejected': 'rejected', 'inconclusive': 'inconclusive', 'screening only': 'screening', 'ablation': 'ablation'}
    for v, text in verdicts:
        vt.append([f'<span class="v-{cls[v]}">{v}</span>', md(text)])
    checks = table_rows(c15, 'tab-verify')
    checks = [[md(c) for c in r] for r in checks]
    w = chapter('15_reproduction.md').split('::warn The five most common mistakes')[1].split('::end')[0].strip().split('\n')
    mistakes = ''.join(f'<li>{md(re.sub(r"^[0-9]+[.] ", "", l))}</li>' for l in w)
    res = results()
    return f"""
<div class="page" style="break-after:auto">
<h2>5 Recipe of the final model <span class="ref">Chapters 6, 8, 11</span></h2>
{html_table(recipe, widths=[15, 52, 33])}
<h2>6 Results <span class="ref">Chapter 13; test: mean ± SD of three trainings on all 6,000 images</span></h2>
{html_table(res, widths=[15, 22, 8, 12, 8, 11, 8, 8, 8], aligns=['l', 'l', 'r', 'c', 'c', 'c', 'c', 'r', 'r'])}
<p class="small">Validation: 5,000 training images, mean ± SD over the development seeds. Latency: median of 500 batch-1 calls, ONNX Runtime, one thread of a Ryzen 5 7600X.
Baseline → final model: test mean IoU 0.836 → 0.952 with 91.9 % fewer parameters (548,615 → 44,326) and a 92 % smaller file (2,146.5 → 179.9 KiB).</p>
<h2>7 What worked, what did not <span class="ref">Chapters 5, 6, 8–10, Appendix A</span></h2>
{html_table(vt, widths=[13, 87])}
<div class="two">
<div><h2>8 Checks at the end <span class="ref">Chapter 15</span></h2>
{html_table(checks, widths=[34, 66])}</div>
<div><h2>9 The five most common mistakes <span class="ref">Section 15.3</span></h2>
<div class="box warn"><ol>{mistakes}</ol></div>
<p class="small">Measured findings hold for this generator only: synthetic pictures, one object, three classes, few seeds.
A difference below about 0.01 mean IoU cannot be separated from the noise of the seeds.</p></div>
</div>
</div>"""


def build(out_pdf):
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ShapeVision AI · reproduction cheat sheet</title>
<style>{CSS}</style></head><body>
{page_commands()}
{page_equations()}
{page_architectures()}
{page_results()}
</body></html>"""
    tmp = tempfile.mkdtemp(prefix='cheat_')
    try:
        page = os.path.join(tmp, 'cheat_sheet.html')
        with open(page, 'w', encoding='utf-8') as f:
            f.write(doc)
        pdf = os.path.join(tmp, 'cheat_sheet.pdf')
        profile = os.path.join(tmp, 'profile')
        subprocess.run([EDGE, '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check', f'--user-data-dir={profile}',
                        '--no-pdf-header-footer', f'--print-to-pdf={pdf}', 'file:///' + page.replace(os.sep, '/')],
                       check=True, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.copyfile(pdf, out_pdf)
        shutil.copyfile(page, os.path.splitext(out_pdf)[0] + '.html') if os.environ.get('KEEP_HTML') else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('written', out_pdf)


if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'Reproduction_Cheat_Sheet.pdf'))
