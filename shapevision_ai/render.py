"""PNG rendering with Pillow (no matplotlib): images with the true box (green, dashed) and the predicted
box (blue, solid). Used by the command line and for the thumbnails of the dashboard, whose large charts draw the
same boxes with Plotly."""
import numpy as np

from .engine import CLASSES, SIZE, corners_px

TRUE_COLOUR = (34, 197, 94)          # green  #22c55e, dashed
PRED_COLOUR = (59, 130, 246)         # blue   #3b82f6, solid


def to_rgb(image, scale=6):
    """(64, 64) generator-scale image -> upscaled RGB PIL image (values 0-1.2 -> 0-255)."""
    from PIL import Image
    g = np.clip(np.asarray(image, np.float64) / 1.2, 0, 1)
    im = Image.fromarray((g * 255).round().astype(np.uint8)).convert('RGB')
    return im.resize((SIZE * scale, SIZE * scale), Image.Resampling.NEAREST)


def _xy(c, scale):
    """Pixel-centre coordinates -> upscaled image coordinates (pixel i spans [i*scale, (i+1)*scale))."""
    return [(v + 0.5) * scale for v in c]


def draw_box(draw, box, colour, scale, dashed=False, width=2):
    x0, y0, x1, y1 = _xy(corners_px(box), scale)
    if not dashed:
        draw.rectangle([x0, y0, x1, y1], outline=colour, width=width)
        return
    dash = 3 * scale / 2
    for (ax, ay, bx, by) in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
        length = max(abs(bx - ax), abs(by - ay))
        n = max(int(length // (2 * dash)), 1)
        for k in range(n + 1):
            t0, t1 = min(2 * k * dash / length, 1), min((2 * k + 1) * dash / length, 1)
            if t0 >= 1:
                break
            draw.line([ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1],
                      fill=colour, width=width)


def annotate(image, pred_box=None, true_box=None, scale=6, width=2):
    """Upscaled image with its boxes; width = line width in pixels of the upscaled image."""
    from PIL import ImageDraw
    im = to_rgb(image, scale)
    d = ImageDraw.Draw(im)
    if true_box is not None:
        draw_box(d, true_box, TRUE_COLOUR, scale, dashed=True, width=width)
    if pred_box is not None:
        draw_box(d, pred_box, PRED_COLOUR, scale, width=width)
    return im


def grid(X, prediction, path, scale=4, cols=8):
    """Save a grid of annotated images with a caption line each, plus a legend."""
    from PIL import Image, ImageDraw
    n = prediction.n
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    cell, cap = SIZE * scale, 30
    sheet = Image.new('RGB', (cols * (cell + 8) + 8, rows * (cell + cap + 8) + 40), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i in range(n):
        r, c = divmod(i, cols)
        x, y = 8 + c * (cell + 8), 8 + r * (cell + cap + 8)
        tb = None if prediction.true_boxes is None else prediction.true_boxes[i]
        sheet.paste(annotate(np.asarray(X)[i].reshape(SIZE, SIZE), prediction.boxes[i], tb, scale), (x, y))
        row = prediction.row(i)
        text = f"{row['class']} {row['confidence']:.2f}"
        if 'iou' in row:
            text += f" | IoU {row['iou']:.2f}"
        d.text((x, y + cell + 4), text, fill=(20, 20, 20))
    ly = sheet.height - 28
    d.line([10, ly + 7, 40, ly + 7], fill=PRED_COLOUR, width=3)
    d.text((46, ly), 'predicted box', fill=(20, 20, 20))
    if prediction.true_boxes is not None:
        d.line([170, ly + 7, 180, ly + 7], fill=TRUE_COLOUR, width=3)
        d.line([186, ly + 7, 196, ly + 7], fill=TRUE_COLOUR, width=3)
        d.text((204, ly), 'true box', fill=(20, 20, 20))
    sheet.save(path)
    return path


__all__ = ['annotate', 'grid', 'to_rgb', 'TRUE_COLOUR', 'PRED_COLOUR', 'CLASSES']
