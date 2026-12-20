"""Build ShapeVision_Complete_Development_Guide.docx from the chapter files.

    python build_guide.py                       all chapters -> Learning_Guide/ShapeVision_Complete_Development_Guide.docx
    python build_guide.py --only 03,04 --out x.docx     some chapters, for a quick look

Then finish_docx.ps1 lets Word update the contents, the lists and the fields, and exports the PDF.

Chapter files (chapters/NN_name.md) use a small markup:
  # / ## / ###  headings ({#sec-key} at the end sets a label)      - / 1.  lists       blank line = new paragraph
  **bold** *italic* `code` $LaTeX$ [text](url) @fig-key @tab-key @eq-key @sec-key [@reference] {{value}} {M} {P}
  ::fig key | file | width | caption | alternative text            ::code file:first-last | title | hl=...
  ::table key | caption | widths=.. align=.. ... ::end             ::snippet lang | title ... ::end
  ::eq key ... ::end     ::goals / key / summary / warn / example / note / check | title ... ::end
  ::data key | caption | function args | options                    ::card experiment        ::q level | question ... ::end
Every code excerpt is read from the real project file when the guide is built, so it always matches the code.
"""
import argparse
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GUIDE = os.path.dirname(HERE)
ROOT = os.path.dirname(GUIDE)
sys.path.insert(0, HERE)

import guide_data                                                             # noqa: E402
from guide_docx import (BLUE, GREEN, HEAD, INK2, RED, TEAL, AMBER, TEXT_W, WIDE_W, Cm, Guide, Pt, RGBColor,    # noqa: E402
                        WD_ALIGN_PARAGRAPH, WD_SECTION, nsdecls, parse_xml, qn, set_fonts, shade)

TITLE = 'ShapeVision AI: Complete Development Journey, Technical Explanation and Reproduction Guide'
SHORT = 'ShapeVision AI – development and reproduction guide'
BOX_KINDS = ('goals', 'key', 'summary', 'warn', 'example', 'note', 'check', 'measured')


# ------------------------------------------------------------------------------------------------ parsing
def options(text):
    out = {}
    for m in re.finditer(r'(\w+)(?:=("[^"]*"|\S+))?', text or ''):
        out[m.group(1)] = (m.group(2) or 'yes').strip('"')
    return out


def split_row(line):
    cells = re.split(r'(?<!\\)\|', line.strip().strip('|') if not line.strip().endswith('\\|') else line.strip()[1:])
    return [c.strip().replace('\\|', '|') for c in cells]


def parse(text):
    """Chapter text -> list of blocks."""
    lines, blocks, i = text.replace('\r\n', '\n').split('\n'), [], 0
    para = []

    def flush():
        if para:
            blocks.append({'t': 'p', 'text': ' '.join(para)})
            para.clear()
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush()
        elif s.startswith('::'):
            flush()
            name, _, rest = s[2:].partition(' ')
            rest = rest.strip()
            if name in BOX_KINDS or name in ('table', 'snippet', 'output', 'eq', 'q', 'where'):
                body, depth = [], 1
                i += 1
                while i < len(lines):
                    t = lines[i].strip()
                    if t == '::end':
                        depth -= 1
                        if not depth:
                            break
                    elif t.startswith('::') and t[2:].split(' ')[0] in BOX_KINDS + ('table', 'snippet', 'output', 'eq', 'q', 'where'):
                        depth += 1
                    body.append(lines[i])
                    i += 1
                else:
                    raise ValueError(f'::{name} {rest[:40]} is not closed')
                if name in BOX_KINDS:
                    blocks.append({'t': 'box', 'kind': name, 'title': rest or None, 'blocks': parse('\n'.join(body))})
                elif name == 'q':
                    q, _, a = '\n'.join(body).partition('\n::a')
                    blocks.append({'t': 'q', 'level': rest, 'question': parse(q), 'answer': parse(a)})
                elif name == 'table':
                    key, cap, opt = ([x.strip() for x in rest.split('|')] + ['', ''])[:3]
                    blocks.append({'t': 'table', 'key': key, 'caption': cap, 'opt': options(opt),
                                   'rows': [split_row(r) for r in body if r.strip().startswith('|')]})
                elif name == 'eq':
                    blocks.append({'t': 'eq', 'key': rest, 'latex': ' '.join(x.strip() for x in body)})
                elif name == 'where':
                    blocks.append({'t': 'where', 'items': [x.strip() for x in body if x.strip()]})
                else:
                    parts = [x.strip() for x in rest.split('|')] + ['', '']
                    blocks.append({'t': name, 'lang': parts[0] if name == 'snippet' else 'text', 'title': parts[1] if name == 'snippet' else parts[0],
                                   'opt': options(parts[2] if name == 'snippet' else parts[1]), 'lines': body})
            else:
                parts = [x.strip() for x in re.split(r'(?<!\\)\|', rest)]
                blocks.append({'t': name, 'args': parts})
        elif s.startswith('#') and re.match(r'#{1,4}A? ', s):
            flush()
            m = re.match(r'(#{1,4})(A?) (.*?)(?:\s*\{#([a-z0-9-]+)\})?$', s)
            blocks.append({'t': 'h', 'level': len(m.group(1)), 'appendix': bool(m.group(2)), 'text': m.group(3), 'key': m.group(4)})
        elif re.match(r'\s*[-*] ', ln) or re.match(r'\s*\d+\. ', ln):
            flush()
            items = []
            while i < len(lines) and (re.match(r'\s*([-*]|\d+\.) ', lines[i]) or (lines[i].startswith('  ') and lines[i].strip())):
                m = re.match(r'(\s*)([-*]|\d+\.) (.*)', lines[i])
                if m:
                    items.append({'level': min(len(m.group(1)) // 2, 1), 'num': m.group(2)[0].isdigit(), 'text': m.group(3).strip()})
                else:
                    items[-1]['text'] += ' ' + lines[i].strip()
                i += 1
            blocks.append({'t': 'list', 'items': items})
            continue
        else:
            para.append(s)
        i += 1
    flush()
    return blocks


# ------------------------------------------------------------------------------------------------ numbering (first pass)
class Numbers:
    def __init__(self):
        self.ch, self.sec, self.sub, self.app = 0, 0, 0, 0
        self.n = {}
        self.q = 0
        self.figures, self.tables = [], []

    @property
    def chapter(self):
        return chr(64 + self.app) if self.app else str(self.ch)

    def heading(self, b, labels):
        if b['level'] == 1:
            if b['appendix']:
                self.app += 1
            else:
                self.ch += 1
            self.sec = self.sub = 0
            self.n = {}
            label = f'Appendix {self.chapter}' if b['appendix'] else f'Chapter {self.chapter}'
        elif b['level'] == 2:
            self.sec, self.sub = self.sec + 1, 0
            label = f'Section {self.chapter}.{self.sec}'
        else:
            self.sub += 1
            label = f'Section {self.chapter}.{self.sec}.{self.sub}'
        if b['key']:
            labels[b['key']] = label

    def item(self, kind, key, labels):
        self.n[kind] = self.n.get(kind, 0) + 1
        num = f'{self.chapter}.{self.n[kind]}'
        if key:
            labels[key] = {'Figure': 'Figure ', 'Table': 'Table ', 'Equation': 'Equation '}[kind] + (f'({num})' if kind == 'Equation' else num)
        return self.chapter, self.n[kind], num


def number(blocks, nums, labels):
    for b in blocks:
        if b['t'] == 'h':
            nums.heading(b, labels)
        elif b['t'] in ('fig', 'figs'):
            b['num'] = nums.item('Figure', b['args'][0] or None, labels)
            nums.figures.append((b['num'][2], b['args'][3]))
        elif b['t'] == 'table' and b['caption']:
            b['num'] = nums.item('Table', b['key'] or None, labels)
            nums.tables.append((b['num'][2], b['caption']))
        elif b['t'] == 'data' and b['args'][1]:
            b['num'] = nums.item('Table', b['args'][0] or None, labels)
            nums.tables.append((b['num'][2], b['args'][1]))
        elif b['t'] == 'eq' and b['key']:
            b['num'] = nums.item('Equation', b['key'], labels)
        elif b['t'] == 'box':
            number(b['blocks'], nums, labels)
        elif b['t'] == 'q':
            nums.q += 1
            b['num'] = nums.q
            number(b['question'], nums, labels)
            number(b['answer'], nums, labels)


# ------------------------------------------------------------------------------------------------ rendering (second pass)
def widths_of(spec, total, n):
    if not spec:
        return [total / n] * n
    w = [float(x) for x in spec.split(',')]
    if len(w) != n:
        raise ValueError(f'{len(w)} widths for {n} columns')
    return [x * total / sum(w) for x in w]


def excerpt(spec):
    """'file:first-last' -> (file, first, last, lines) read from the project."""
    f, _, rng = spec.rpartition(':')
    first, _, last = rng.partition('-')
    first, last = int(first), int(last or first)
    with open(os.path.join(ROOT, f), encoding='utf-8') as fh:
        src = fh.read().split('\n')
    if last > len(src):
        raise ValueError(f'{spec}: the file has {len(src)} lines')
    return f, first, last, src[first - 1:last]


def find_figure(name):
    for base in (os.path.join(GUIDE, 'figures'), ROOT):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


class Renderer:
    def __init__(self, g):
        self.g = g
        self.excerpts, self.figures_used = [], []

    def run(self, blocks):
        g = self.g
        in_app = False
        for b in blocks:
            t = b['t']
            if t == 'p':
                p = g.par(b['text'])
                if b['text'].rstrip().endswith(':'):
                    p.paragraph_format.keep_with_next = True
            elif t == 'h':
                if b['level'] == 1:
                    in_app = b['appendix']
                g.heading(b['text'], b['level'], b['key'], appendix=in_app)
            elif t == 'list':
                num = g.new_number() if any(i['num'] and i['level'] == 0 for i in b['items']) else None
                for it in b['items']:
                    p = g.list_item(it['text'], it['level'], number=num if it['num'] else None)
                p.paragraph_format.space_after = Pt(6)
            elif t == 'eq':
                g.equation(b['latex'], b['num'][2] if b.get('num') else None, b['key'])
            elif t == 'where':
                p = g.par()
                p.paragraph_format.left_indent = Cm(0.6)
                g.inline(p, 'where ' + '; '.join(re.sub(r'\s+:\s+', ' is ', i, count=1) for i in b['items']) + '.')
            elif t == 'table':
                self.table(b)
            elif t == 'data':
                self.data(b)
            elif t in ('fig', 'figs'):
                self.figure(b)
            elif t == 'code':
                self.code(b)
            elif t == 'snippet':
                g.code(self.trim(b['lines']), b['lang'] or 'python', None, b['title'], self.hl(b['opt']))
            elif t == 'output':
                g.code(self.trim(b['lines']), 'text', None, b['title'] or None)
            elif t == 'box':
                g.box(b['kind'], b['title'])
                self.run(b['blocks'])
                g.close_box()
            elif t == 'card':
                guide_data.card(g, b['args'][0])
            elif t == 'q':
                self.question(b)
            elif t == 'landscape':
                s = g.section(landscape=True)
                g.header_footer(s, SHORT)
            elif t == 'portrait':
                s = g.section(landscape=False)
                g.header_footer(s, SHORT)
            elif t == 'pagebreak':
                g.doc.add_paragraph().paragraph_format.page_break_before = True
            elif t == 'space':
                g._after_table(float(b['args'][0] or 4))
            elif t == 'front':
                p = g.doc.add_paragraph(' '.join(b['args']), style='Front Heading')
                p.paragraph_format.page_break_before = True
            elif t == 'references':
                self.references()
            else:
                raise ValueError(f'unknown directive ::{t}')

    @staticmethod
    def trim(lines):
        while lines and not lines[0].strip():
            lines = lines[1:]
        while lines and not lines[-1].strip():
            lines = lines[:-1]
        return lines

    @staticmethod
    def hl(opt):
        out = set()
        for part in (opt.get('hl') or '').split(','):
            if part:
                a, _, z = part.partition('-')
                out |= set(range(int(a), int(z or a) + 1))
        return out

    def table(self, b):
        g, o = self.g, b['opt']
        if b['caption']:
            g.caption('Table', b['caption'], b['key'] or None, b['num'][0], b['num'][1], keep_next=True)
            g.container.paragraphs[-1].paragraph_format.space_before = Pt(7)
            g.container.paragraphs[-1].paragraph_format.space_after = Pt(3)
        rows = [r for r in b['rows'] if not all(re.fullmatch(r':?-+:?', c) for c in r)]
        n = len(rows[0])
        for r in rows:
            if len(r) != n:
                raise ValueError(f'table {b["key"]}: a row has {len(r)} instead of {n} cells: {r}')
        total = g.width - (0.7 if g.container is not g.doc else 0)
        total = min(total, float(o['total'])) if 'total' in o else total
        g.table(rows, widths_of(o.get('widths'), total, n), list(o['align']) if 'align' in o else None, size=float(o.get('size', 8.8)),
                bold_first='bold1' in o, status_col=int(o['status']) if 'status' in o else None,
                keep={'yes': True, 'no': False}.get(o.get('keep')), shade_rows=[int(x) for x in o['shade'].split(',')] if 'shade' in o else None)

    def data(self, b):
        key, cap, call = b['args'][:3]
        o = options(b['args'][3] if len(b['args']) > 3 else '')
        name, *args = call.split()
        rows, extra = getattr(guide_data, 'table_' + name)(*args)
        self.table({'key': key, 'caption': cap, 'num': b.get('num'), 'rows': rows, 'opt': {**extra, **o}})

    def figure(self, b):
        g = self.g
        key, files, width, cap = b['args'][:4]
        alt = b['args'][4] if len(b['args']) > 4 else cap
        names = [f.strip() for f in files.split(';')]
        ws = [float(w) for w in width.split(';')]
        p = None
        for name, w in zip(names, ws):
            path = find_figure(name)
            self.figures_used.append(os.path.relpath(path, ROOT).replace('\\', '/'))
            svg = path[:-4] + '.svg' if os.path.exists(path[:-4] + '.svg') else None
            if len(names) == 1:
                g.picture(path, w, alt, svg)
            else:
                p = p or None
                g.picture(path, w, alt, svg)
        g.caption('Figure', cap, key or None, b['num'][0], b['num'][1])

    def code(self, b):
        spec = b['args'][0]
        title = b['args'][1] if len(b['args']) > 1 else ''
        o = options(b['args'][2] if len(b['args']) > 2 else '')
        f, first, last, lines = excerpt(spec)
        self.excerpts.append({'file': f, 'first': first, 'last': last})
        if 'dedent' in o:
            k = min(len(x) - len(x.lstrip()) for x in lines if x.strip())
            lines = [x[k:] for x in lines]
        head = f'`{f}`, ' + (f'line {first}' if first == last else f'lines {first}–{last}') + (f'. {title}' if title else '')
        lang = 'python' if f.endswith('.py') else 'json' if f.endswith('.json') else 'text'
        self.g.code(lines, lang, first, head, self.hl(o))

    def question(self, b):
        g = self.g
        for i, q in enumerate(b['question']):
            if i == 0:
                p = g.doc.add_paragraph()
                p.paragraph_format.keep_with_next, p.paragraph_format.space_before, p.paragraph_format.space_after = True, Pt(7), Pt(2)
                p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.9), Cm(-0.9)
                r = p.add_run(f"{'E' if b['level'].startswith('E') else 'Q'}{b['num'] if not b['level'].startswith('E') else b['level'][1:]}")
                r.font.bold, r.font.color.rgb, r.font.name = True, RGBColor.from_string(TEAL), HEAD
                set_fonts(r._r.get_or_add_rPr(), HEAD)
                p.add_run('\t')
                p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
                g.inline(p, q['text'], bold=True)
            else:
                self.run([q])
        before = len(g.doc.paragraphs)
        self.run(b['answer'])
        for p in g.doc.paragraphs[before:]:
            if p.style.name == 'Normal' and not p.paragraph_format.left_indent:
                p.paragraph_format.left_indent = Cm(0.9)

    def references(self):
        g = self.g
        refs = {r['key']: r for r in guide_data.REFERENCES}
        for i, key in enumerate(g.cite_order, start=1):
            r = refs[key]
            p = g.doc.add_paragraph(style='Reference')
            p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.9), Cm(-0.9)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
            p.add_run(f'[{i}]\t')
            p.add_run(f"{r['authors']}, “{r['title']},” ")
            x = p.add_run(r['venue'])
            x.font.italic = True
            p.add_run(f", {r['year']}. " if str(r['year']) not in r['venue'] else '. ')
            g.link(p, r['link'], url=r['link'], size=9)
            g.bookmark(p, f'ref_{key}')
        unused = sorted(set(refs) - set(g.cite_order))
        if unused:
            print('references never cited:', unused)


# ------------------------------------------------------------------------------------------------ front matter
def cover(g):
    d = g.doc
    for _ in range(2):
        g._after_table(24)
    p = d.add_paragraph()
    r = p.add_run('ECCE4216  ·  Case Study 6  ·  Object Localisation')
    r.font.name, r.font.size, r.font.color.rgb = HEAD, Pt(12), RGBColor.from_string(INK2)
    set_fonts(r._r.get_or_add_rPr(), HEAD)
    p.paragraph_format.space_after = Pt(14)
    d.add_paragraph('ShapeVision AI', style='Cover Title')
    d.add_paragraph('Complete Development Journey, Technical Explanation and Reproduction Guide', style='Cover Subtitle')
    g.picture(find_figure('cover.png'), 17.0, 'One generated image, its learned heat map and the predicted box', keep=False)
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    g.inline(p, 'A learning document: how a small neural network was understood, measured, improved, compressed and deployed, '
                'why every decision was made, and how to repeat all of it from an empty folder.', size=11.5)
    rows = [['', 'Baseline', 'Final model'],
            ['Mean IoU on the 1,000 test images (three trainings)', '{{t:p2_baseline}}', '**{{t:p4_s50_long}}**'],
            ['Boxes with IoU ≥ 0.75', '{{t75pct:p2_baseline}}', '**{{t75pct:p4_s50_long}}**'],
            ['Learned parameters', '548,615', '**44,326** (−91.9 %)'],
            ['Model file (ONNX, 32-bit)', '2,146.5 KiB', '**179.9 KiB**']]
    g.table(rows, [8.6, 4.1, 4.3], ['l', 'c', 'c'], size=10)
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    g.inline(p, 'Based on the recorded project files of 15–19 December 2026. No model was trained and no test evaluation was repeated for this guide.',
             size=9.5, colour=INK2)


def build(only, out):
    g = Guide(ROOT)
    g.values = guide_data.value
    g.cites = {r['key']: r for r in guide_data.REFERENCES}
    files = sorted(f for f in os.listdir(os.path.join(HERE, 'chapters')) if f.endswith('.md'))
    if only:
        files = [f for f in files if f[:2] in only]
    chapters, nums = [], Numbers()
    for f in files:
        with open(os.path.join(HERE, 'chapters', f), encoding='utf-8') as fh:
            blocks = parse(fh.read())
        if only and f[:2].isdigit() and 1 <= int(f[:2]) <= 16:
            nums.ch, nums.app = int(f[:2]) - 1, 0
        number(blocks, nums, g.labels)
        chapters.append((f, blocks))
    if only:
        class Loose(dict):
            def __contains__(self, k):
                return True

            def __missing__(self, k):
                return '[' + k + ']'
        g.labels = Loose(g.labels)
    r = Renderer(g)
    sec = g.doc.sections[0]
    if not only:
        cover(g)
        sec = g.section(start=WD_SECTION.NEW_PAGE)
        g.doc.sections[0].header.is_linked_to_previous = False
        g.header_footer(sec, SHORT, chapter=False)
        front = [b for f, b in chapters if f.startswith('00')]
        g.doc.add_paragraph('Contents', style='Front Heading')
        g.toc('TOC \\o "1-2" \\h \\z \\u')
        p = g.doc.add_paragraph('List of figures', style='Front Heading')
        p.paragraph_format.page_break_before = True
        g.toc('TOC \\h \\z \\c "Figure"')
        p = g.doc.add_paragraph('List of tables', style='Front Heading')
        p.paragraph_format.page_break_before = True
        g.toc('TOC \\h \\z \\c "Table"')
        for b in front:
            r.run(b)
        g.header_footer(g.section(), SHORT)
        chapters = [(f, b) for f, b in chapters if not f.startswith('00')]
    else:
        g.header_footer(sec, SHORT, chapter=not only[0].startswith('00'))
    for f, blocks in chapters:
        try:
            r.run(blocks)
        except Exception:
            print('error in', f)
            raise
    cp = g.doc.core_properties
    cp.title, cp.subject, cp.author, cp.keywords, cp.comments = TITLE, 'ECCE4216 Case Study 6: object localisation', 'ShapeVision AI project', 'object localisation, CNN, soft-argmax, model compression, reproduction', ''
    cp.last_modified_by = 'ShapeVision AI project'
    g.doc.save(out)
    with open(os.path.join(HERE, 'data', 'build_info.json'), 'w', encoding='utf-8') as f:
        json.dump({'figures': nums.figures, 'tables': nums.tables, 'excerpts': r.excerpts, 'figures_used': r.figures_used, 'questions': nums.q,
                   'references': g.cite_order}, f, indent=1, ensure_ascii=False)
    print(f'{os.path.basename(out)}: {len(chapters)} chapter files, {len(nums.figures)} figures, {len(nums.tables)} tables, {len(r.excerpts)} code excerpts, {nums.q} questions')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--out', default=os.path.join(GUIDE, 'ShapeVision_Complete_Development_Guide.docx'))
    a = ap.parse_args()
    build([x for x in a.only.split(',') if x], a.out)
