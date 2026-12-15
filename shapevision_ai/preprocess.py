"""Uploaded files -> model input (1, 1, 64, 64) on the generator scale, with every step reported.

Accepted files:
- .npy  64 x 64 images already on the generator scale (as saved by the app or by shapes.make_shapes):
        shapes (64, 64), (N, 64, 64), (1, 64, 64) or (N, 1, 64, 64). Used as they are; no ground truth.
- .npz  key 'X' (or 'images') as above, optional true labels 'y' (0/1/2) and boxes 'B' (N, 4: xc, yc, w, h as
        fractions). Only with these annotations does the application compute IoU and accuracy.
- PNG, JPEG, BMP, GIF (first frame), TIFF, WebP: any size and colour; converted as described in
        prepare_photo(). Photographs are far outside the training data (synthetic shapes on noise), so the
        prediction is a demonstration of the pipeline, not a measured result.
"""
import io
import os

import numpy as np

SIZE = 64
IMAGE_TYPES = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tif', '.tiff', '.webp')
ARRAY_TYPES = ('.npy', '.npz')
MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 40_000_000
BACKGROUND_LEVEL, OBJECT_LEVEL = 0.15, 0.80        # generator: background 0.15; objects 0.15 + U(0.5, 0.8)


class UploadError(ValueError):
    """The file cannot be read as an image or an image array."""


def _ext(filename):
    return os.path.splitext(str(filename).lower())[1]


def read_array_file(data, filename):
    """(.npy / .npz bytes) -> (X (N, 1, 64, 64) float32, y or None, B or None)."""
    ext = _ext(filename)
    try:
        obj = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as e:                                          # noqa: BLE001
        raise UploadError(f'{filename}: not a readable {ext} file ({type(e).__name__})') from None
    y = B = None
    if ext == '.npz':
        keys = set(obj.files)
        xk = 'X' if 'X' in keys else ('images' if 'images' in keys else None)
        if xk is None:
            raise UploadError(f"{filename}: the .npz file needs an array 'X' (images); found {sorted(keys)}")
        X = obj[xk]
        y = obj['y'] if 'y' in keys else None
        B = obj['B'] if 'B' in keys else None
    else:
        X = obj
    X = np.asarray(X)
    if X.dtype.kind not in 'fiu':
        raise UploadError(f'{filename}: images must be numeric (dtype {X.dtype})')
    if X.ndim == 2:
        X = X[None, None]
    elif X.ndim == 3:
        X = X[:, None]
    if X.ndim != 4 or X.shape[1:] != (1, SIZE, SIZE) or len(X) == 0:
        raise UploadError(f'{filename}: expected 64 x 64 images, shape (N, 64, 64) or (N, 1, 64, 64); got {np.shape(obj if ext == ".npy" else X)}')
    if len(X) > 4096:
        raise UploadError(f'{filename}: at most 4096 images per file ({len(X)} given)')
    if y is not None:
        y = np.asarray(y).reshape(-1)
        if len(y) != len(X) or y.dtype.kind not in 'iu' or ((y < 0) | (y > 2)).any():
            raise UploadError(f"{filename}: 'y' must hold one class index 0-2 per image")
    if B is not None:
        B = np.asarray(B, np.float64).reshape(-1, 4) if np.size(B) == 4 * len(X) else None
        if B is None or not np.isfinite(B).all() or (B[:, 2:] <= 0).any():
            raise UploadError(f"{filename}: 'B' must hold one box (xc, yc, w, h; fractions of the image) per image")
    return X.astype(np.float32), y, (None if B is None else B.astype(np.float32))


def read_image_file(data, filename):
    """Image bytes -> greyscale float array in [0, 1] (H, W) and a description of the file."""
    from PIL import Image, UnidentifiedImageError
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        raise UploadError(f'{filename}: not a readable image ({type(e).__name__})') from None
    info = f'{im.format or "image"}, {im.width} x {im.height}, mode {im.mode}'
    if getattr(im, 'n_frames', 1) > 1:
        im.seek(0)
        info += ', first frame used'
    if im.mode in ('RGBA', 'LA', 'PA') or (im.mode == 'P' and 'transparency' in im.info):
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert('RGBA'))         # transparent parts shown as white
        info += ', transparency flattened onto white'
    if im.mode in ('I;16', 'I;16B', 'I;16L', 'I'):
        a = np.asarray(im, np.float64)
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9)
    elif im.mode == 'F':
        a = np.asarray(im, np.float64)
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9)
    else:
        a = np.asarray(im.convert('L'), np.float64) / 255.0
    if min(a.shape) < 8:
        raise UploadError(f'{filename}: image too small ({a.shape[1]} x {a.shape[0]} px)')
    return a, info


def _resize(a, size=SIZE):
    from PIL import Image
    im = Image.fromarray(a.astype(np.float32))          # float32 -> PIL mode 'F'
    filt = Image.Resampling.BOX if min(a.shape) >= size else Image.Resampling.BILINEAR
    return np.asarray(im.resize((size, size), filt), np.float64)


def prepare_photo(grey, invert='auto', fit='pad'):
    """Greyscale [0, 1] array of any size -> (64, 64) float32 on the generator scale, steps, warnings.

    1. Square: 'pad' adds a border in the image's edge colour (keeps the whole picture and its aspect ratio);
       'crop' keeps the central square.
    2. Resize to 64 x 64 (area averaging when shrinking, bilinear when enlarging).
    3. Polarity: the models expect a bright object on a dark background. 'auto' inverts the image when its
       median (taken as the background) is brighter than 0.5; True / False force it.
    4. Intensity: a linear map sends the median (background) to 0.15 and the 99.5th percentile (object) to
       0.80, the generator's typical levels; values are then clipped to [0, 1.2].
    """
    a = np.asarray(grey, np.float64)
    steps, warnings = [], []
    h, w = a.shape
    if h != w:
        if fit == 'crop':
            k = min(h, w)
            t, l = (h - k) // 2, (w - k) // 2
            a = a[t:t + k, l:l + k]
            steps.append(f'cropped the central {k} x {k} px square')
        else:
            k = max(h, w)
            edge = float(np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])))
            sq = np.full((k, k), edge)
            t, l = (k - h) // 2, (k - w) // 2
            sq[t:t + h, l:l + w] = a
            a = sq
            steps.append(f'padded to {k} x {k} px with the edge colour (aspect ratio kept)')
    if a.shape != (SIZE, SIZE):
        steps.append(f'resized {a.shape[1]} x {a.shape[0]} -> 64 x 64 px')
        a = _resize(a)
    med = float(np.median(a))
    do_invert = (med > 0.5) if invert == 'auto' else bool(invert)
    if do_invert:
        a = 1.0 - a
        med = 1.0 - med
        steps.append('inverted (models expect a bright object on a dark background)')
    hi = float(np.percentile(a, 99.5))
    if hi - med < 0.02:
        warnings.append('the image is almost uniform: there is no clear object to find')
        hi = med + 0.02
    a = BACKGROUND_LEVEL + (a - med) * ((OBJECT_LEVEL - BACKGROUND_LEVEL) / (hi - med))
    a = np.clip(a, 0.0, 1.2)
    steps.append(f'intensity mapped: background {med:.2f} -> 0.15, bright pixels {hi:.2f} -> 0.80, clipped to [0, 1.2]')
    warnings.append('a real photograph or drawing is outside the training data (synthetic shapes on noise); '
                    'treat the prediction as a demonstration, not a measured result')
    return a.astype(np.float32), steps, warnings


def load_upload(data, filename, invert='auto', fit='pad'):
    """Any accepted upload -> dict(X (N, 1, 64, 64), y, B, kind, steps, warnings, info)."""
    if not data:
        raise UploadError(f'{filename}: the file is empty')
    if len(data) > MAX_BYTES:
        raise UploadError(f'{filename}: larger than {MAX_BYTES // (1024 * 1024)} MB')
    ext = _ext(filename)
    if ext in ARRAY_TYPES:
        X, y, B = read_array_file(data, filename)
        warnings = []
        lo, hi = float(X.min()), float(X.max())
        if lo < -1e-6 or hi > 1.2 + 1e-6:
            warnings.append(f'values {lo:.2f} to {hi:.2f} lie outside the generator range [0, 1.2]; clipped')
            X = np.clip(X, 0, 1.2)
        return {'X': X, 'y': y, 'B': B, 'kind': 'annotated array' if B is not None else 'array',
                'steps': ['used as stored (generator scale)'], 'warnings': warnings,
                'info': f'{ext} file, {len(X)} image(s)' + (', with true boxes' if B is not None else '')
                        + (', with true classes' if y is not None else '')}
    if ext in IMAGE_TYPES:
        grey, info = read_image_file(data, filename)
        x, steps, warnings = prepare_photo(grey, invert, fit)
        return {'X': x[None, None], 'y': None, 'B': None, 'kind': 'image', 'steps': steps, 'warnings': warnings,
                'info': info}
    raise UploadError(f'{filename}: unsupported file type {ext or "(none)"}; use PNG, JPEG, BMP, GIF, TIFF, WebP, '
                      '.npy or .npz')
