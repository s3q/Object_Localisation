"""Synthetic object-localisation data for ECCE4216 Chapter 7.
Each 64x64 grey image contains ONE object: 0 = circle, 1 = square, 2 = triangle,
with random size and position, on a noisy background with faint clutter.
Boxes are (x_centre, y_centre, width, height) divided by the image size (0..1)."""
import numpy as np

CLASSES = ['circle', 'square', 'triangle']

def make_shapes(n, size=64, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    X = np.zeros((n, 1, size, size), np.float32); y = np.zeros(n, np.int64); B = np.zeros((n, 4), np.float32)
    for i in range(n):
        c = rng.integers(3); s = rng.uniform(10, 26)                    # class and object size (pixels)
        cx, cy = rng.uniform(s / 2 + 1, size - s / 2 - 1, 2)            # centre inside the image
        img = rng.normal(0.15, 0.08, (size, size))                      # sensor noise
        for _ in range(3):                                              # faint clutter blobs
            bx, by = rng.uniform(0, size, 2); img += 0.15 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / 20)
        if c == 0:
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= (s / 2) ** 2
        elif c == 1:
            m = (np.abs(xx - cx) <= s / 2) & (np.abs(yy - cy) <= s / 2)
        else:
            m = (yy >= cy - s / 2) & (yy <= cy + s / 2) & (np.abs(xx - cx) <= (yy - (cy - s / 2)) / 2)
        img[m] += rng.uniform(0.5, 0.8)
        X[i, 0] = np.clip(img, 0, 1.2); y[i] = c; B[i] = [cx / size, cy / size, s / size, s / size]
    return X, y, B

def iou(a, b):
    """IoU of boxes given as (xc, yc, w, h) arrays of shape (..., 4)."""
    ax1, ay1, ax2, ay2 = a[..., 0] - a[..., 2] / 2, a[..., 1] - a[..., 3] / 2, a[..., 0] + a[..., 2] / 2, a[..., 1] + a[..., 3] / 2
    bx1, by1, bx2, by2 = b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None); ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    return inter / (a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter)
