"""Architecture diagrams as SVG text, drawn from a model's entry in models/model_config.json.

Every number in the drawing (shapes, filters, parameters) is read from the recorded architecture of that model, so
the diagram cannot disagree with the model. Used by the CNN architecture page and, rendered to PNG by
tools/build_figures.py, by the report and the slides. Standard library only.
"""
from html import escape

FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
LIGHT = {'ink': '#1f2430', 'muted': '#5b6472', 'line': '#8a93a3', 'trunk': '#257de0', 'centre': '#f47230', 'class': '#00956f',
         'plate': '#ffffff', 'soft': 0.16}
DARK = {'ink': '#f2f4f8', 'muted': '#aab2c0', 'line': '#7f8898', 'trunk': '#338ced', 'centre': '#e76624', 'class': '#00a888',
        'plate': '#1b1f2a', 'soft': 0.30}
SIDE = {64: 104, 32: 76, 16: 54, 8: 38, 4: 28, 2: 20, 1: 12}      # drawn side of a feature map (compressed scale)


class _Svg:
    def __init__(self, w, h, c, background=None):
        self.w, self.h, self.c, self.parts = w, h, c, []
        if background:
            self.parts.append(f'<rect width="{w}" height="{h}" fill="{background}"/>')

    def text(self, x, y, s, size=13, colour=None, anchor='middle', weight=400):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{colour or self.c["ink"]}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')

    def rect(self, x, y, w, h, stroke, fill, opacity=1.0, r=3, width=1.4):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" '
                          f'fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{width}"/>')

    def arrow(self, pts, colour=None):
        col = colour or self.c['line']
        d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in pts)
        self.parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.8" stroke-linejoin="round"/>')
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        dx, dy = x1 - x0, y1 - y0
        n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        ux, uy = dx / n, dy / n
        bx, by = x1 - 8 * ux, y1 - 8 * uy
        self.parts.append(f'<path d="M{x1:.1f} {y1:.1f} L{bx - 4.5 * uy:.1f} {by + 4.5 * ux:.1f} '
                          f'L{bx + 4.5 * uy:.1f} {by - 4.5 * ux:.1f} Z" fill="{col}"/>')

    def stack(self, x, yc, side, n, colour, step=5):
        """A stack of n feature-map plates; returns the x of its right edge."""
        for k in range(n - 1, -1, -1):
            px, py = x + k * step, yc - side / 2 - k * step + (n - 1) * step / 2
            self.rect(px, py, side, side, colour, self.c['plate'])
            self.rect(px, py, side, side, colour, colour, self.c['soft'])
        return x + side + (n - 1) * step

    def out(self, title):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
                f'font-family="{FONT}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>'
                + ''.join(self.parts) + '</svg>')


def architecture_svg(entry, dark=False, background=None, title=None):
    """SVG of one registered model: convolution trunk, then the soft-argmax branch (if any) and the dense branch."""
    c = DARK if dark else LIGHT
    cfg, layers = entry['model_config'], entry['architecture']
    n_blocks, per_block = len(cfg['channels']), cfg['convs_per_block']
    params = {}
    for r in layers:
        key = '.'.join(r['layer'].split('.')[:2]) if r['layer'].startswith('blocks') else r['layer'].split('.')[0]
        params[key] = params.get(key, 0) + r['parameters']
    softargmax = cfg['centre'] == 'softargmax'
    grid, hidden = cfg['pool_grid'], cfg['hidden']
    n_dense_in = cfg['channels'][-1] * grid * grid
    s = _Svg(1220, 400 if softargmax else 250, c, background)
    mid = 200 if softargmax else 110
    gap = 84

    # trunk
    x = s.stack(14, mid, SIDE[64], 1, c['line'])
    s.text(14 + SIDE[64] / 2, mid + SIDE[64] / 2 + 19, 'image', 13, weight=600)
    s.text(14 + SIDE[64] / 2, mid + SIDE[64] / 2 + 35, '1 × 64 × 64', 12, c['muted'])
    res = 64
    for i, ch in enumerate(cfg['channels']):
        nx = x + gap
        s.arrow([(x + 8, mid), (nx - 8, mid)])
        if i:
            s.text((x + nx) / 2, mid - 26, 'max-pool 2×2', 11.5, c['muted'])
        s.text((x + nx) / 2, mid - 11, f'conv 3×3, {ch}', 11.5)
        s.text((x + nx) / 2, mid + 18, '+ ReLU' + (f', ×{per_block}' if per_block > 1 else ''), 11.5, c['muted'])
        n = 4 + i
        right = s.stack(nx, mid, SIDE[res], n, c['trunk'])
        low = mid + SIDE[res] / 2 + (n - 1) * 2.5
        cx = (nx + right) / 2
        s.text(cx, low + 19, f'{ch} × {res} × {res}', 12.5, weight=600)
        s.text(cx, low + 35, f"{params[f'blocks.{i}']:,} parameters", 11.5, c['muted'])
        x = right
        if i < n_blocks - 1:
            res //= 2
    out_x = 1050

    # branch 1: soft-argmax centre
    if softargmax:
        yt = 82
        hx = x + 118
        s.arrow([(x + 8, mid - 14), (x + 34, mid - 14), (x + 34, yt), (hx - 8, yt)], c['centre'])
        s.text((x + 34 + hx) / 2 + 2, yt - 10, 'conv 1×1', 11.5)
        side = 72
        s.rect(hx, yt - side / 2, side, side, c['centre'], c['plate'])
        cell = side / 16
        for r in range(16):
            for q in range(16):
                w = 2.718281828 ** (-((q - 9) ** 2 + (r - 6) ** 2) / 5.0)
                if w > 0.02:
                    s.parts.append(f'<rect x="{hx + q * cell:.2f}" y="{yt - side / 2 + r * cell:.2f}" width="{cell:.2f}" '
                                   f'height="{cell:.2f}" fill="{c["centre"]}" fill-opacity="{w:.2f}"/>')
        s.text(hx + side / 2, yt + side / 2 + 17, '16 × 16 heat map', 12.5, weight=600)
        s.text(hx + side / 2, yt + side / 2 + 32, f"{params['heat']} parameters", 11.5, c['muted'])
        bx = hx + side + 34
        s.arrow([(hx + side + 6, yt), (bx - 4, yt)], c['centre'])
        s.rect(bx, yt - 30, 132, 60, c['centre'], c['centre'], c['soft'], r=8)
        s.text(bx + 66, yt - 8, 'softmax, then', 12)
        s.text(bx + 66, yt + 8, 'mean position', 12)
        s.text(bx + 66, yt + 23, 'x = Σ p·x, y = Σ p·y', 11, c['muted'])
        s.arrow([(bx + 136, yt), (out_x - 4, yt)], c['centre'])
        s.rect(out_x, yt - 24, 156, 48, c['centre'], c['centre'], c['soft'], r=24)
        s.text(out_x + 78, yt - 3, 'centre (x, y)', 13.5, weight=600)
        s.text(out_x + 78, yt + 14, 'sub-pixel, 0 parameters', 11, c['muted'])

    # branch 2: pooled features -> dense layer -> heads
    yb = 296 if softargmax else mid
    px = x + (92 if softargmax else 84)
    if softargmax:
        s.arrow([(x + 8, mid + 14), (x + 34, mid + 14), (x + 34, yb), (px - 8, yb)], c['class'])
        s.text(x + 62, yb - 10, 'max-pool', 11.5, c['muted'])
    else:
        s.arrow([(x + 8, mid), (px - 8, mid)], c['class'])
        s.text((x + px) / 2, mid - 11, 'max-pool 2×2', 11.5, c['muted'])
    right = s.stack(px, yb, SIDE[8], 6, c['class'], step=4)
    s.text((px + right) / 2, yb + SIDE[8] / 2 + 28, f"{cfg['channels'][-1]} × 8 × 8", 12.5, weight=600)
    if grid < 8:
        gx = right + 62
        s.arrow([(right + 6, yb), (gx - 6, yb)], c['class'])
        s.text((right + gx) / 2, yb - 10, 'avg-pool', 11.5, c['muted'])
        right = s.stack(gx, yb, SIDE[grid], 6, c['class'], step=4)
        s.text((gx + right) / 2, yb + SIDE[grid] / 2 + 28, f"{cfg['channels'][-1]} × {grid} × {grid}", 12.5, weight=600)
    dx = max(right + 64, 900)
    s.arrow([(right + 6, yb), (dx - 6, yb)], c['class'])
    s.text((right + dx) / 2, yb - 10, f'flatten {n_dense_in:,}', 11.5, c['muted'])
    s.rect(dx, yb - 52, 22, 104, c['class'], c['class'], 0.45 if hidden > 100 else 0.28, r=5)
    s.text(dx + 11, yb + 70, f'dense {hidden}', 12.5, weight=600)
    heavy = params['dense'] > 100_000
    s.text(dx + 11, yb + 86, f"{params['dense']:,} parameters", 11.5, c['centre'] if heavy else c['muted'], weight=600 if heavy else 400)
    ys = (yb - 38, yb + 38)
    heads = [('class: 3 scores', f"softmax · {params['cls']} parameters"),
             ('size (w, h)' if softargmax else 'box (x, y, w, h)', f"sigmoid · {params['box']} parameters")]
    for y, (a, b) in zip(ys, heads):
        s.arrow([(dx + 28, yb), (dx + 44, yb), (dx + 44, y), (out_x - 4, y)], c['class'])
        s.rect(out_x, y - 24, 156, 48, c['class'], c['class'], c['soft'], r=24)
        s.text(out_x + 78, y - 3, a, 13.5, weight=600)
        s.text(out_x + 78, y + 14, b, 11, c['muted'])
    return s.out(title or f"Architecture of {entry['config']}: {entry['parameters']:,} parameters")
