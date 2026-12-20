"""Word building blocks for the learning guide: styles, numbering, inline markup, code, equations, tables, boxes.

Used by build_guide.py. Needs python-docx, lxml, latex2mathml and Pygments, plus Microsoft Office's
MML2OMML.XSL, which turns MathML into native, editable Word equations.
"""
import copy
import glob
import os
import re

import latex2mathml.converter
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Emu, Pt, RGBColor
from lxml import etree
from pygments import lex
from pygments.lexers import BashLexer, JsonLexer, PowerShellLexer, PythonLexer, TextLexer
from pygments.token import Token

BODY, HEAD, MONO = 'Cambria', 'Calibri', 'Consolas'
INK, INK2, BLUE, TEAL = '1A1A1A', '5A6169', '12436D', '1F6F78'
GREEN, AMBER, RED, VIOLET = '1B7F4B', '9A5200', 'B3261E', '5B3FA8'
PAGE_W, PAGE_H, MARGIN = 21.0, 29.7, 2.0                    # cm
TEXT_W = PAGE_W - 2 * MARGIN                                 # 17.0 cm
WIDE_W = PAGE_H - 2 * MARGIN                                 # 25.7 cm (landscape)

LEXERS = {'python': PythonLexer, 'bash': BashLexer, 'powershell': PowerShellLexer, 'json': JsonLexer, 'text': TextLexer}
TOKEN_STYLE = [(Token.Comment, ('6A737D', False, True)), (Token.Literal.String.Doc, ('6A737D', False, True)),
               (Token.Literal.String, ('0A6E2D', False, False)), (Token.Literal.Number, ('8A3FFC', False, False)),
               (Token.Keyword, ('0B4F9E', True, False)), (Token.Operator.Word, ('0B4F9E', True, False)),
               (Token.Name.Function, ('7A3E00', False, False)), (Token.Name.Class, ('7A3E00', True, False)),
               (Token.Name.Builtin, ('00627A', False, False)), (Token.Name.Decorator, ('7A3E00', False, False))]


def _xsl():
    for p in glob.glob('C:/Program Files*/Microsoft Office/root/Office*/MML2OMML.XSL') + glob.glob('C:/Program Files*/Microsoft Office/Office*/MML2OMML.XSL'):
        return etree.XSLT(etree.parse(p))
    raise RuntimeError('MML2OMML.XSL (part of Microsoft Office) was not found')


_XSL = None
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'


def omml(latex, display=False):
    """LaTeX -> <m:oMath> element."""
    global _XSL
    _XSL = _XSL or _xsl()
    latex = re.sub(r'\\(max|min|exp|ln|log|cos|sin|softmax)(?![a-zA-Z])', lambda m: '\\text{' + m.group(1) + '\u2009}', latex)
    latex = latex.replace('\\qquad', '\\text{\u2003\u2003}').replace('\\quad', '\\text{\u2003}')
    mml = etree.fromstring(latex2mathml.converter.convert(latex))
    el = copy.deepcopy(_XSL(mml).getroot())
    if display:                                              # sum limits above and below the sign
        for lim in el.iter(f'{{{M}}}limLoc'):
            lim.set(f'{{{M}}}val', 'undOvr')
    for r in el.iter(f'{{{M}}}r'):                            # Word needs the maths font on every run
        rpr = r.find(qn('w:rPr'))
        if rpr is None:
            rpr = OxmlElement('w:rPr')
            fonts = OxmlElement('w:rFonts')
            fonts.set(qn('w:ascii'), 'Cambria Math')
            fonts.set(qn('w:hAnsi'), 'Cambria Math')
            rpr.append(fonts)
            t = r.find(f'{{{M}}}t')
            t.addprevious(rpr) if t is not None else r.append(rpr)
    return parse_xml(etree.tostring(el))


def shade(el_pr, fill):
    s = OxmlElement('w:shd')
    s.set(qn('w:val'), 'clear')
    s.set(qn('w:color'), 'auto')
    s.set(qn('w:fill'), fill)
    el_pr.append(s)


def set_fonts(rpr, name):
    f = rpr.find(qn('w:rFonts'))
    if f is None:
        f = OxmlElement('w:rFonts')
        rpr.insert(0, f)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        f.set(qn(a), name)
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if f.get(qn(a)) is not None:
            del f.attrib[qn(a)]


def field(par, instr, text='', style=None, dirty=False):
    """A complex field (PAGE, SEQ, TOC, STYLEREF ...) with a cached result."""
    runs = []
    for kind in ('begin', 'instr', 'separate', 'text', 'end'):
        r = par.add_run()
        if style:
            style(r)
        if kind == 'instr':
            it = OxmlElement('w:instrText')
            it.set(qn('xml:space'), 'preserve')
            it.text = f' {instr} '
            r._r.append(it)
        elif kind == 'text':
            r.text = text
        else:
            fc = OxmlElement('w:fldChar')
            fc.set(qn('w:fldCharType'), kind)
            if dirty and kind == 'begin':
                fc.set(qn('w:dirty'), 'true')
            r._r.append(fc)
        runs.append(r)
    return runs


class Guide:
    """A python-docx document with the guide's styles and helpers. Cross-references are resolved through
    self.labels (key -> text), which build_guide.py fills in a first pass."""

    def __init__(self, root):
        self.root = root
        self.doc = Document()
        self.labels, self.cites, self.cite_order = {}, {}, []
        self.values = lambda expr: f'?{expr}?'
        self._bm = 100
        self._pic = 0
        self.wide = False
        self._styles()
        self._numbering()
        self._settings()
        self.container = self.doc                            # where blocks are added (document or table cell)

    # ---------------------------------------------------------------- styles
    def _styles(self):
        st = self.doc.styles
        n = st['Normal']
        n.font.name, n.font.size, n.font.color.rgb = BODY, Pt(10), RGBColor.from_string(INK)
        set_fonts(n.element.get_or_add_rPr(), BODY)
        pf = n.paragraph_format
        pf.space_after, pf.space_before, pf.line_spacing, pf.widow_control = Pt(5), Pt(0), 1.08, True
        lang = OxmlElement('w:lang')
        lang.set(qn('w:val'), 'en-GB')
        n.element.get_or_add_rPr().append(lang)

        def heading(name, size, colour, before, after, page_break=False):
            s = st[name]
            s.font.name, s.font.size, s.font.bold, s.font.italic = HEAD, Pt(size), True, False
            s.font.color.rgb = RGBColor.from_string(colour)
            set_fonts(s.element.get_or_add_rPr(), HEAD)
            p = s.paragraph_format
            p.space_before, p.space_after, p.keep_with_next, p.line_spacing, p.page_break_before = Pt(before), Pt(after), True, 1.0, page_break
            return s
        h1 = heading('Heading 1', 22, BLUE, 0, 10, True)
        bdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="4" w:color="{TEAL}"/></w:pBdr>')
        h1.element.get_or_add_pPr().append(bdr)
        heading('Heading 2', 14.5, BLUE, 13, 4)
        heading('Heading 3', 11.5, TEAL, 9, 3)
        heading('Heading 4', 10.5, INK, 7, 2)

        def new(name, base='Normal', font=None, size=None, colour=None, bold=None, italic=None, before=None, after=None, line=None, align=None, keep=None, kind=1):
            s = st.add_style(name, kind) if name not in [x.name for x in st] else st[name]
            if base:
                s.base_style = st[base]
            if font:
                s.font.name = font
                set_fonts(s.element.get_or_add_rPr(), font)
            if size:
                s.font.size = Pt(size)
            if colour:
                s.font.color.rgb = RGBColor.from_string(colour)
            if bold is not None:
                s.font.bold = bold
            if italic is not None:
                s.font.italic = italic
            if kind == 1:
                p = s.paragraph_format
                for a, v in (('space_before', before), ('space_after', after)):
                    if v is not None:
                        setattr(p, a, Pt(v))
                if line:
                    p.line_spacing = line
                if align is not None:
                    p.alignment = align
                if keep is not None:
                    p.keep_with_next = keep
            return s
        new('Front Heading', None, HEAD, 20, BLUE, True, None, 0, 10, 1.0, None, True)
        cap = new('Caption', 'Normal', HEAD, 9, INK2, False, False, 3, 9, 1.0)
        cap.paragraph_format.keep_together = True
        new('Table Text', 'Normal', HEAD, 9, INK, None, None, 1.2, 1.2, 1.0)
        code = new('Code', 'Normal', MONO, 7.8, INK, None, None, 0, 0, 1.0)
        code.element.get_or_add_rPr().append(OxmlElement('w:noProof'))
        code.paragraph_format.left_indent, code.paragraph_format.first_line_indent = Cm(1.15), Cm(-1.05)
        code.paragraph_format.right_indent = Cm(0.1)
        ppr = code.element.get_or_add_pPr()
        ppr.append(parse_xml(f'<w:pBdr {nsdecls("w")}>' + ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="3" w:color="D5DBE1"/>' for s in ('top', 'left', 'bottom', 'right')) + '</w:pBdr>'))
        shade(ppr, 'F5F7F9')
        ppr.append(parse_xml(f'<w:wordWrap {nsdecls("w")} w:val="0"/>'))
        self._order_ppr(ppr)
        new('Code Title', 'Normal', HEAD, 8.5, INK2, True, None, 6, 2, 1.0, None, True)
        new('Box Title', 'Normal', HEAD, 9.5, BLUE, True, None, 2, 2, 1.0, None, True)
        new('Box Text', 'Normal', BODY, 9.5, INK, None, None, 0, 3, 1.05)
        new('Cover Title', None, HEAD, 34, BLUE, True, None, 0, 4, 1.0)
        new('Cover Subtitle', None, HEAD, 17, TEAL, False, None, 0, 8, 1.05)
        new('Reference', 'Normal', BODY, 9, INK, None, None, 0, 3, 1.0)
        for lvl, (left, size, bold, before) in {1: (0, 10, True, 5), 2: (0.7, 9.5, False, 0), 3: (1.6, 9, False, 0)}.items():
            s = new(f'TOC {lvl}', None, HEAD, size, INK, bold, None, before, 1, 1.0)
            s.paragraph_format.left_indent = Cm(left + (0.9 if lvl == 2 else 0.7))
            s.paragraph_format.first_line_indent = Cm(-(0.9 if lvl == 2 else 0.7))
            s.paragraph_format.tab_stops.add_tab_stop(Cm(left + (0.9 if lvl == 2 else 0.7)))
            s.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        tof = new('Table of Figures', None, HEAD, 9, INK, None, None, 0, 1.5, 1.0)
        tof.paragraph_format.left_indent, tof.paragraph_format.first_line_indent = Cm(0.6), Cm(-0.6)
        tof.paragraph_format.right_indent = Cm(1.0)
        tof.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        hl = new('Hyperlink', None, None, None, '0B57A4', kind=2)
        hl.font.underline = False
        for name in ('List Bullet', 'List Bullet 2', 'List Number'):
            p = st[name].paragraph_format
            p.space_after, p.line_spacing = Pt(2.5), 1.06
            c = st[name].element.get_or_add_pPr().find(qn('w:contextualSpacing'))
            if c is not None:
                c.getparent().remove(c)
        for name in ('Header', 'Footer'):
            s = st[name]
            s.font.name, s.font.size, s.font.color.rgb = HEAD, Pt(8.5), RGBColor.from_string(INK2)
            set_fonts(s.element.get_or_add_rPr(), HEAD)
            tabs = s.element.get_or_add_pPr().find(qn('w:tabs'))
            if tabs is not None:
                tabs.getparent().remove(tabs)

    @staticmethod
    def _order_ppr(ppr):
        """Children of w:pPr in schema order."""
        order = ['pStyle', 'keepNext', 'keepLines', 'pageBreakBefore', 'framePr', 'widowControl', 'numPr', 'suppressLineNumbers', 'pBdr', 'shd', 'tabs',
                 'suppressAutoHyphens', 'kinsoku', 'wordWrap', 'overflowPunct', 'topLinePunct', 'autoSpaceDE', 'autoSpaceDN', 'bidi', 'adjustRightInd',
                 'snapToGrid', 'spacing', 'ind', 'contextualSpacing', 'mirrorIndents', 'suppressOverlap', 'jc', 'textDirection', 'textAlignment',
                 'textboxTightWrap', 'outlineLvl', 'divId', 'cnfStyle', 'rPr', 'sectPr', 'pPrChange']
        kids = sorted(list(ppr), key=lambda e: order.index(etree.QName(e).localname) if etree.QName(e).localname in order else 99)
        for k in kids:
            ppr.append(k)

    def _numbering(self):
        num = self.doc.part.numbering_part.element

        def abstract(aid, levels):
            x = f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{aid}"><w:multiLevelType w:val="multilevel"/>'
            for i, (fmt, text, left, hang, style) in enumerate(levels):
                x += (f'<w:lvl w:ilvl="{i}"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/>' + (f'<w:pStyle w:val="{style}"/>' if style else '')
                      + f'<w:lvlText w:val="{text}"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="{left}"/></w:tabs><w:ind w:left="{left}" w:hanging="{hang}"/></w:pPr></w:lvl>')
            el = parse_xml(x + '</w:abstractNum>')
            first = num.find(qn('w:num'))
            first.addprevious(el) if first is not None else num.append(el)

        def inst(nid, aid, restart=False):
            o = '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>' if restart else ''
            num.append(parse_xml(f'<w:num {nsdecls("w")} w:numId="{nid}"><w:abstractNumId w:val="{aid}"/>{o}</w:num>'))
        self._num_inst = inst
        abstract(60, [('decimal', '%1', 680, 680, 'Heading1'), ('decimal', '%1.%2', 680, 680, 'Heading2'), ('decimal', '%1.%2.%3', 794, 794, 'Heading3')])
        abstract(61, [('upperLetter', 'Appendix %1', 2211, 2211, None), ('decimal', '%1.%2', 680, 680, None), ('decimal', '%1.%2.%3', 794, 794, None)])
        abstract(62, [('decimal', '%1.', 454, 397, None), ('lowerLetter', '%2)', 851, 397, None)])
        abstract(63, [('bullet', '•', 397, 284, None), ('bullet', '–', 794, 284, None)])
        inst(60, 60)
        inst(61, 61)
        inst(63, 63)
        self._next_num = 100
        for i, name in enumerate(('Heading 1', 'Heading 2', 'Heading 3')):
            ppr = self.doc.styles[name].element.get_or_add_pPr()
            old = ppr.find(qn('w:numPr'))
            if old is not None:
                ppr.remove(old)
            ppr.append(parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{i}"/><w:numId w:val="60"/></w:numPr>'))
            self._order_ppr(ppr)
        for name in ('Code', 'Caption'):
            self._order_ppr(self.doc.styles[name].element.get_or_add_pPr())

    def _settings(self):
        s = self.doc.settings.element
        for tag in ('w:doNotAutoCompressPictures',):
            s.insert(0, OxmlElement(tag))
        compat = s.find(qn('w:compat'))
        if compat is None:
            compat = OxmlElement('w:compat')
            s.append(compat)
        for c in list(compat):
            if c.get(qn('w:name')) == 'compatibilityMode':
                compat.remove(c)
        compat.append(parse_xml(f'<w:compatSetting {nsdecls("w")} w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/>'))
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(PAGE_W), Cm(PAGE_H)
        sec.left_margin = sec.right_margin = Cm(MARGIN)
        sec.top_margin, sec.bottom_margin, sec.header_distance, sec.footer_distance = Cm(2.1), Cm(1.9), Cm(1.0), Cm(0.9)

    # ---------------------------------------------------------------- inline markup
    INLINE = re.compile(r'(\*\*.+?\*\*|\*[^*\s][^*]*?\*|`[^`]+`|\$[^$]+\$|\[@[a-z0-9, @]+\]|\[[^\]]+\]\([^)]+\)|@(?:fig|tab|eq|sec|ch|app)-[a-z0-9-]+|\{\{[^}]+\}\}|\{[MP]\})')

    def inline(self, par, text, size=None, colour=None, bold=None, italic=None, font=None):
        """Parse **bold**, *italic*, `code`, $maths$, links, @references, [@citations], {{values}}, {M} / {P} tags."""
        text = re.sub(r'\{\{([^}]+)\}\}', lambda m: self.values(m.group(1).strip()), text)

        def fmt(r, b=None, i=None):
            if size:
                r.font.size = Pt(size)
            if colour:
                r.font.color.rgb = RGBColor.from_string(colour)
            if b if b is not None else bold:
                r.font.bold = True
            if i if i is not None else italic:
                r.font.italic = True
            if font:
                r.font.name = font
                set_fonts(r._r.get_or_add_rPr(), font)
            return r
        for tok in self.INLINE.split(text):
            if not tok:
                continue
            if tok.startswith('**') and tok.endswith('**') and len(tok) > 4:
                inner = tok[2:-2]
                if re.search(r'[`$@\[{*]', inner):
                    self.inline(par, inner, size, colour, True, italic, font)
                else:
                    fmt(par.add_run(inner), b=True)
            elif tok.startswith('`'):
                r = par.add_run(tok[1:-1])
                r.font.name = MONO
                rpr = r._r.get_or_add_rPr()
                set_fonts(rpr, MONO)
                r.font.size = Pt((size or self._base_size(par)) * 0.9)
                rpr.append(OxmlElement('w:noProof'))
                if bold:
                    r.font.bold = True
                r.font.color.rgb = RGBColor.from_string(colour or '24364B')
            elif tok.startswith('$') and tok.endswith('$') and len(tok) > 2:
                par._p.append(omml(tok[1:-1]))
            elif tok.startswith('[@'):
                keys = [k.strip().lstrip('@') for k in tok[1:-1].split(',')]
                fmt(par.add_run('['))
                for k, key in enumerate(keys):
                    if key not in self.cites:
                        raise KeyError(f'unknown reference {key}')
                    if key not in self.cite_order:
                        self.cite_order.append(key)
                    if k:
                        fmt(par.add_run(', '))
                    self.link(par, str(self.cite_order.index(key) + 1), anchor=f'ref_{key}', size=size)
                fmt(par.add_run(']'))
            elif tok.startswith('[') and '](' in tok:
                t, url = re.match(r'\[([^\]]+)\]\(([^)]+)\)', tok).groups()
                self.link(par, t, url=url, size=size)
            elif tok.startswith('@'):
                key = tok[1:]
                if key not in self.labels:
                    raise KeyError(f'unknown cross-reference {tok}')
                self.link(par, self.labels[key], anchor=key.replace('-', '_'), size=size, bold=bold)
            elif tok in ('{M}', '{P}'):
                r = par.add_run('Measured.' if tok == '{M}' else 'Plausible.')
                r.font.bold = True
                r.font.name = HEAD
                set_fonts(r._r.get_or_add_rPr(), HEAD)
                r.font.size = Pt((size or self._base_size(par)) * 0.95)
                r.font.color.rgb = RGBColor.from_string(GREEN if tok == '{M}' else AMBER)
            elif tok.startswith('*') and tok.endswith('*') and len(tok) > 2:
                fmt(par.add_run(tok[1:-1]), i=True)
            else:
                fmt(par.add_run(tok))
        if text.startswith('$') and text.endswith('$') and text.count('$') == 2:
            par.add_run('\u200b')                            # otherwise Word centres a paragraph that is only a formula
        return par

    @staticmethod
    def _base_size(par):
        s = par.style
        while s is not None:
            if s.font.size:
                return s.font.size.pt
            s = s.base_style
        return 10

    def link(self, par, text, url=None, anchor=None, size=None, bold=None):
        h = OxmlElement('w:hyperlink')
        if url:
            h.set(qn('r:id'), par.part.relate_to(url, RT.HYPERLINK, is_external=True))
        else:
            h.set(qn('w:anchor'), anchor)
        h.set(qn('w:history'), '1')
        r = par.add_run(text)
        r.style = self.doc.styles['Hyperlink']
        if size:
            r.font.size = Pt(size)
        if bold:
            r.font.bold = True
        h.append(r._r)
        par._p.append(h)

    def bookmark(self, par, name):
        self._bm += 1
        a, b = OxmlElement('w:bookmarkStart'), OxmlElement('w:bookmarkEnd')
        a.set(qn('w:id'), str(self._bm))
        a.set(qn('w:name'), name[:40])
        b.set(qn('w:id'), str(self._bm))
        ppr = par._p.pPr
        (ppr.addnext(a) if ppr is not None else par._p.insert(0, a))
        par._p.append(b)

    # ---------------------------------------------------------------- blocks
    @property
    def width(self):
        return WIDE_W if self.wide else TEXT_W

    def par(self, text='', style=None, **kw):
        c = self.container
        if c is not self.doc and not getattr(c, '_used', False) and len(c.paragraphs) == 1 and not c.paragraphs[0].runs and not len(c.tables):
            p = c.paragraphs[0]                              # the empty first paragraph of a table cell
            c._used = True
            p.style = self.doc.styles[style or ('Box Text' if c is not self.doc else 'Normal')]
        else:
            p = c.add_paragraph(style=self.doc.styles[style or ('Box Text' if c is not self.doc else 'Normal')])
        if text:
            self.inline(p, text, **kw)
        return p

    def heading(self, text, level, key=None, appendix=False):
        p = self.doc.add_paragraph(style=f'Heading {level}')
        self.inline(p, text)
        if appendix:
            p._p.get_or_add_pPr().append(parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{level - 1}"/><w:numId w:val="61"/></w:numPr>'))
            if level <= 3:
                left = {1: 2211, 2: 680, 3: 794}[level]
                p._p.pPr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="{left}" w:hanging="{left}"/>'))
            self._order_ppr(p._p.pPr)
        if key:
            self.bookmark(p, key.replace('-', '_'))
        return p

    def list_item(self, text, level=0, number=None):
        base = None if self.container is self.doc else 9.5
        p = self.container.add_paragraph(style=self.doc.styles['List Number' if number else 'List Bullet'])
        ppr = p._p.get_or_add_pPr()
        ppr.append(parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{level}"/><w:numId w:val="{number or 63}"/></w:numPr>'))
        left, hang = ((454, 397), (851, 397))[level] if number else ((397, 284), (794, 284))[level]
        ppr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="{left}" w:hanging="{hang}"/>'))
        self._order_ppr(ppr)
        return self.inline(p, text, size=base)

    def new_number(self):
        self._next_num += 1
        self._num_inst(self._next_num, 62, restart=True)
        return self._next_num

    def caption(self, kind, text, key, chapter, index, style='Caption', keep_next=False):
        p = self.container.add_paragraph(style=self.doc.styles[style])

        def bold(r):
            r.font.bold = True
            r.font.color.rgb = RGBColor.from_string(BLUE)
        bold(p.add_run(f'{kind} {chapter}.'))
        field(p, f'SEQ {kind} \\* ARABIC \\s 1', str(index), style=bold)
        bold(p.add_run('  '))
        self.inline(p, text)
        p.paragraph_format.keep_with_next = keep_next
        if key:
            self.bookmark(p, key.replace('-', '_'))
        return p

    def picture(self, png, width_cm, alt='', svg=None, align='center', keep=True):
        p = self.par(style='Normal') if self.container is self.doc else self.par()
        p.alignment = {'center': WD_ALIGN_PARAGRAPH.CENTER, 'left': WD_ALIGN_PARAGRAPH.LEFT}[align]
        p.paragraph_format.space_before, p.paragraph_format.space_after, p.paragraph_format.line_spacing = Pt(5), Pt(1), 1.0
        p.paragraph_format.keep_with_next = keep
        r = p.add_run()
        shape = r.add_picture(png, width=Cm(width_cm))
        doc_pr = shape._inline.docPr
        self._pic += 1
        doc_pr.set('id', str(self._pic))
        doc_pr.set('name', f'Picture {self._pic}')
        doc_pr.set('descr', re.sub(r'[*`$]|\{\{.*?\}\}', '', alt)[:400])
        if svg and os.path.exists(svg):
            part = Part(PackURI(f'/word/media/guide_{self._pic}.svg'), 'image/svg+xml', open(svg, 'rb').read(), self.doc.part.package)
            rid = self.doc.part.relate_to(part, RT.IMAGE)
            blip = shape._inline.graphic.graphicData.pic.blipFill.find(qn('a:blip'))
            blip.append(parse_xml('<a:extLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:ext uri="{96DAC541-7B7A-43D3-8B79-37D633B846F1}">'
                                  '<asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
                                  f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:embed="{rid}"/></a:ext></a:extLst>'))
        return p

    def equation(self, latex, number=None, key=None):
        t = self.container.add_table(rows=1, cols=2)
        t.autofit = False
        w = self.width if self.container is self.doc else self.width - 0.8
        self._grid(t, [w - 1.5, 1.5])
        a, b = t.rows[0].cells
        pa = a.paragraphs[0]
        pa.paragraph_format.space_before = pa.paragraph_format.space_after = Pt(3)
        box = OxmlElement('m:oMathPara')
        box.append(parse_xml(f'<m:oMathParaPr xmlns:m="{M}"><m:jc m:val="center"/></m:oMathParaPr>'))
        box.append(omml(latex, display=True))
        pa._p.append(box)
        pb = b.paragraphs[0]
        pb.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        pb.paragraph_format.space_after = Pt(0)
        b.vertical_alignment = 1
        if number:
            pb.add_run(f'({number})')
            if key:
                self.bookmark(pb, key.replace('-', '_'))
        self._after_table(2)
        return t

    def code(self, lines, lang='python', first=None, title=None, highlight=()):
        """lines: list of source lines; first: number of the first line (None = no line numbers)."""
        if title:
            p = self.container.add_paragraph(style=self.doc.styles['Code Title'])
            self.inline(p, title, size=8.5)
        toks, row = [[]], 0
        for ttype, val in lex('\n'.join(lines) + '\n', LEXERS[lang](stripnl=False, ensurenl=False)):
            for k, piece in enumerate(val.split('\n')):
                if k:
                    toks.append([])
                if piece:
                    toks[-1].append((ttype, piece))
        toks = toks[:len(lines)]
        for i, parts in enumerate(toks):
            p = self.container.add_paragraph(style=self.doc.styles['Code'])
            if len(lines) <= 26 and i < len(lines) - 1:
                p.paragraph_format.keep_with_next = True
            elif i in (0, 1) or i == len(lines) - 2:
                p.paragraph_format.keep_with_next = True
            if first is None:
                p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.5), Cm(-0.4)
            else:
                r = p.add_run(f'{first + i:>3}  ')
                r.font.color.rgb = RGBColor.from_string('8A939B')
            mark = first is not None and (first + i) in highlight or first is None and (i + 1) in highlight
            for ttype, piece in parts:
                r = p.add_run(piece)
                for t, (col, b, it) in TOKEN_STYLE:
                    if ttype in t:
                        r.font.color.rgb = RGBColor.from_string(col)
                        r.font.bold, r.font.italic = b or None, it or None
                        break
                if mark:
                    shade(r._r.get_or_add_rPr(), 'FFF1C2')
        self.container.add_paragraph(style=self.doc.styles['Normal']).paragraph_format.space_after = Pt(0)
        last = self.container.paragraphs[-1]
        last.paragraph_format.line_spacing = Pt(6)
        last.paragraph_format.space_before = Pt(0)

    # ---------------------------------------------------------------- tables
    @staticmethod
    def _grid(t, widths):
        grid = t._tbl.tblGrid
        for g, w in zip(grid.findall(qn('w:gridCol')), widths):
            g.set(qn('w:w'), str(int(w * 567)))
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w)
        pr = t._tbl.tblPr
        lay = pr.find(qn('w:tblLayout'))
        if lay is None:
            lay = OxmlElement('w:tblLayout')
            pr.append(lay)
        lay.set(qn('w:type'), 'fixed')
        tw = pr.find(qn('w:tblW'))
        if tw is None:
            tw = OxmlElement('w:tblW')
            pr.append(tw)
        tw.set(qn('w:w'), str(int(sum(widths) * 567)))
        tw.set(qn('w:type'), 'dxa')

    @staticmethod
    def _cell_margins(t, top=40, bottom=40, left=85, right=85):
        t._tbl.tblPr.append(parse_xml(f'<w:tblCellMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/>'
                                      f'<w:bottom w:w="{bottom}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tblCellMar>'))

    @staticmethod
    def _borders(t, spec):
        old = t._tbl.tblPr.find(qn('w:tblBorders'))
        if old is not None:
            t._tbl.tblPr.remove(old)
        t._tbl.tblPr.append(parse_xml(f'<w:tblBorders {nsdecls("w")}>' + ''.join(
            f'<w:{side} w:val="{"single" if sz else "nil"}" w:sz="{sz}" w:space="0" w:color="{col}"/>' for side, sz, col in spec) + '</w:tblBorders>'))

    @staticmethod
    def _order_tblpr(t):
        order = ['tblStyle', 'tblpPr', 'tblOverlap', 'bidiVisual', 'tblStyleRowBandSize', 'tblStyleColBandSize', 'tblW', 'jc', 'tblCellSpacing', 'tblInd',
                 'tblBorders', 'shd', 'tblLayout', 'tblCellMar', 'tblLook', 'tblCaption', 'tblDescription']
        pr = t._tbl.tblPr
        for k in sorted(list(pr), key=lambda e: order.index(etree.QName(e).localname)):
            pr.append(k)

    def _after_table(self, pts=5):
        p = self.container.add_paragraph(style=self.doc.styles['Normal'])
        p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = Pt(max(pts, 1))
        return p

    def table(self, rows, widths, align=None, header=1, size=8.8, keep=None, shade_rows=None, bold_first=False, status_col=None, after=7):
        """rows: list of lists of inline-markup strings. widths in cm. align: list of l / c / r."""
        n = len(rows[0])
        widths = list(widths)
        t = self.container.add_table(rows=len(rows), cols=n)
        t.autofit = False
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._grid(t, widths)
        self._borders(t, [('top', 8, BLUE), ('left', 0, 'auto'), ('bottom', 8, BLUE), ('right', 0, 'auto'), ('insideH', 4, 'D9DFE5'), ('insideV', 0, 'auto')])
        self._cell_margins(t, 25, 25, 70, 70)
        self._order_tblpr(t)
        align = align or ['l'] * n
        keep = len(rows) <= 14 if keep is None else keep
        amap = {'l': WD_ALIGN_PARAGRAPH.LEFT, 'c': WD_ALIGN_PARAGRAPH.CENTER, 'r': WD_ALIGN_PARAGRAPH.RIGHT}
        tone = {'accepted': ('E3F3EA', GREEN), 'rejected': ('FBE9E7', RED), 'inconclusive': ('FDF1DF', AMBER), 'screening': ('EEF1F4', INK2), 'reference': ('E8EEF5', BLUE), 'ablation': ('EEEAF8', VIOLET)}
        for i, row in enumerate(rows):
            tr = t.rows[i]._tr
            trpr = tr.get_or_add_trPr()
            trpr.append(OxmlElement('w:cantSplit'))
            if i < header:
                trpr.append(OxmlElement('w:tblHeader'))
            for j, text in enumerate(row):
                c = t.cell(i, j)
                c.vertical_alignment = 1 if i < header else 0
                first = True
                for part in str(text).split('<br>'):
                    p = c.paragraphs[0] if first else c.add_paragraph()
                    first = False
                    p.style = self.doc.styles['Table Text']
                    p.alignment = amap[align[j]]
                    self.inline(p, part, size=size, bold=True if (i < header or (bold_first and j == 0)) else None, colour=BLUE if i < header else None)
                    if keep and i < len(rows) - 1 or i < header:
                        p.paragraph_format.keep_with_next = True
                if i < header:
                    shade(c._tc.get_or_add_tcPr(), 'E8EEF5')
                elif shade_rows and i in shade_rows:
                    shade(c._tc.get_or_add_tcPr(), 'F4F8F1')
                elif status_col == j:
                    for k, (bg, fg) in tone.items():
                        if str(text).lower().startswith(k):
                            shade(c._tc.get_or_add_tcPr(), bg)
                            for r in c.paragraphs[0].runs:
                                r.font.color.rgb = RGBColor.from_string(fg)
                                r.font.bold = True
        self._after_table(after)
        return t

    BOXES = {'goals': ('EAF1F8', BLUE, 'In this chapter'), 'key': ('E9F3F1', TEAL, 'Key point'), 'summary': ('EAF1F8', BLUE, 'Chapter summary'),
             'warn': ('FDF1DF', AMBER, 'Common mistake'), 'example': ('F3F0FA', VIOLET, 'Worked example'), 'note': ('F2F4F6', INK2, 'Note'),
             'answer': ('F2F4F6', INK2, ''), 'measured': ('E6F4EC', GREEN, 'Measured'), 'check': ('FBE9E7', RED, 'Discrepancy')}

    def box(self, kind, title=None):
        """Open a tinted one-cell table; blocks added until close_box() go inside."""
        fill, colour, default = self.BOXES[kind]
        t = self.doc.add_table(rows=1, cols=1)
        t.autofit = False
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._grid(t, [self.width])
        self._borders(t, [(s, 4, 'CFD8E0') for s in ('top', 'left', 'bottom', 'right')])
        self._cell_margins(t, 70, 60, 170, 170)
        self._order_tblpr(t)
        c = t.cell(0, 0)
        shade(c._tc.get_or_add_tcPr(), fill)
        self.container = c
        title = default if title is None else title
        if title:
            p = self.par(style='Box Title')
            self.inline(p, title, size=9.5, colour=colour, bold=True)
        return c

    def close_box(self, after=7):
        c = self.container
        if c.paragraphs and not c.paragraphs[-1].runs and len(c.paragraphs) > 1 and c.paragraphs[-1].paragraph_format.line_spacing:
            pass                                             # spacer after a nested table: Word needs a last paragraph
        self.container = self.doc
        self._after_table(after)

    # ---------------------------------------------------------------- sections, header, footer
    def section(self, landscape=False, start=WD_SECTION.NEW_PAGE):
        s = self.doc.add_section(start)
        w, h = (PAGE_H, PAGE_W) if landscape else (PAGE_W, PAGE_H)
        s.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
        s.page_width, s.page_height = Cm(w), Cm(h)
        s.left_margin = s.right_margin = Cm(MARGIN)
        self.wide = landscape
        return s

    def header_footer(self, sec, title, chapter=True):
        width = (sec.page_width - sec.left_margin - sec.right_margin) / 360000
        sec.header.is_linked_to_previous = sec.footer.is_linked_to_previous = False
        h = sec.header.paragraphs[0]
        h.paragraph_format.tab_stops.add_tab_stop(Cm(width), WD_TAB_ALIGNMENT.RIGHT)
        if chapter:
            field(h, 'STYLEREF "Heading 1" \\n', '')
            h.add_run('  ')
            field(h, 'STYLEREF "Heading 1"', '')
        h.add_run('\t' + title)
        ppr = h._p.get_or_add_pPr()
        ppr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="3" w:color="C9D2DA"/></w:pBdr>'))
        self._order_ppr(ppr)
        f = sec.footer.paragraphs[0]
        f.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field(f, 'PAGE', '1')

    def toc(self, instr, placeholder='(updated by Word)'):
        p = self.doc.add_paragraph()
        field(p, instr, placeholder, dirty=False)
        return p


__all__ = ['Guide', 'TEXT_W', 'WIDE_W', 'Cm', 'Pt', 'Emu', 'WD_ALIGN_PARAGRAPH', 'WD_SECTION', 'field', 'OxmlElement', 'qn', 'parse_xml', 'nsdecls',
           'BLUE', 'TEAL', 'GREEN', 'AMBER', 'RED', 'INK2', 'HEAD', 'RGBColor', 'shade', 'set_fonts']
