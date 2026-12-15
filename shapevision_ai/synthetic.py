"""Synthetic scenes: an exact, controllable replica of the course generator shapes.make_shapes.

With default settings, make_batch(n, seed) returns arrays bit-identical to shapes.make_shapes(n, seed=seed)
(checked in tests/test_engine.py). It draws the same random numbers in the same order. A fixed control
(class, size, position, noise, clutter, contrast) replaces the drawn value after the draw, so the random
stream stays aligned: changing one control leaves everything else in the scene unchanged.

Numpy only, so it runs in the deployment environment without PyTorch and without the research code.

Seeds 0 and 1 are reserved:
- seed 0 is the training stream (make_shapes(6000, seed=0));
- seed 1 is the test stream (make_shapes(1000, seed=1)).
The demo functions refuse both. The training images are available on purpose through training_pool().
The test images are never generated here.
"""
from dataclasses import dataclass, field

import numpy as np

SIZE = 64
CLASSES = ('circle', 'square', 'triangle')
RESERVED_SEEDS = {0: 'training images (make_shapes(6000, seed=0))', 1: 'test images (make_shapes(1000, seed=1))'}

# The generator's own distribution (shapes.py), used to flag out-of-distribution scenes.
TRAINING_RANGE = {'size_px': (10.0, 26.0), 'noise_sd': (0.08, 0.08), 'clutter': (1.0, 1.0), 'n_blobs': (3, 3),
                  'contrast': (0.5, 0.8)}
BACKGROUND, NOISE_SD, BLOB_PEAK, BLOB_SCALE = 0.15, 0.08, 0.15, 20.0
CLIP = (0.0, 1.2)


@dataclass
class SceneControls:
    """Optional overrides. None keeps the generator's random draw for that quantity.

    shape     0 circle, 1 square, 2 triangle
    size      object side in pixels (training: 10-26)
    cx, cy    object centre in pixels (kept inside the image: s/2 + 1 <= c <= 63 - s/2)
    noise_sd  background noise SD (training: 0.08)
    clutter   multiplier of the clutter-blob brightness (training: 1 = peak 0.15)
    n_blobs   number of clutter blobs (training: 3; blobs beyond 3 come from a second stream)
    contrast  brightness added to the object pixels (training: uniform 0.5-0.8)
    """
    shape: int | None = None
    size: float | None = None
    cx: float | None = None
    cy: float | None = None
    noise_sd: float | None = None
    clutter: float | None = None
    n_blobs: int | None = None
    contrast: float | None = None

    def is_default(self):
        return all(v is None for v in self.__dict__.values())


@dataclass
class Scene:
    image: np.ndarray            # (64, 64) float32, clipped to [0, 1.2] like the generator
    label: int                   # class index
    box: np.ndarray              # (4,) float32: xc, yc, w, h as fractions of the image (the generator's label)
    params: dict = field(default_factory=dict)   # every value actually used, and whether it is in the training range

    @property
    def class_name(self):
        return CLASSES[self.label]


def _check_seed(seed, allow_reserved=False):
    seed = int(seed)
    if seed < 0:
        raise ValueError('seed must be a non-negative integer')
    if seed in RESERVED_SEEDS and not allow_reserved:
        raise ValueError(f'seed {seed} is reserved for the {RESERVED_SEEDS[seed]}; use another seed (e.g. 2026)')
    return seed


def _one(rng, c: SceneControls, extra_rng, size=SIZE):
    """One scene; consumes exactly the random numbers shapes.make_shapes consumes for one image."""
    yy, xx = np.mgrid[0:size, 0:size]
    cls = rng.integers(3)
    s = rng.uniform(10, 26)
    if c.shape is not None:
        cls = int(c.shape)
    if c.size is not None:
        s = float(c.size)
    lo, hi = s / 2 + 1, size - s / 2 - 1
    cx, cy = rng.uniform(lo, hi, 2)
    if c.cx is not None:
        cx = float(np.clip(c.cx, lo, hi))
    if c.cy is not None:
        cy = float(np.clip(c.cy, lo, hi))
    img = rng.normal(BACKGROUND, NOISE_SD, (size, size))
    if c.noise_sd is not None and c.noise_sd != NOISE_SD:          # same noise pattern, rescaled
        img = BACKGROUND + (img - BACKGROUND) * (float(c.noise_sd) / NOISE_SD)
    blobs = [rng.uniform(0, size, 2) for _ in range(3)]             # always draw 3 (keeps the stream aligned)
    n_blobs = 3 if c.n_blobs is None else int(c.n_blobs)
    if n_blobs > 3:
        blobs += [extra_rng.uniform(0, size, 2) for _ in range(n_blobs - 3)]
    peak = BLOB_PEAK * (1.0 if c.clutter is None else float(c.clutter))
    for bx, by in blobs[:n_blobs]:
        img += peak * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / BLOB_SCALE)
    if cls == 0:
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= (s / 2) ** 2
    elif cls == 1:
        m = (np.abs(xx - cx) <= s / 2) & (np.abs(yy - cy) <= s / 2)
    else:
        m = (yy >= cy - s / 2) & (yy <= cy + s / 2) & (np.abs(xx - cx) <= (yy - (cy - s / 2)) / 2)
    step = rng.uniform(0.5, 0.8)
    if c.contrast is not None:
        step = float(c.contrast)
    img[m] += step
    image = np.clip(img, *CLIP).astype(np.float32)
    box = np.array([cx / size, cy / size, s / size, s / size], np.float32)
    noise = NOISE_SD if c.noise_sd is None else float(c.noise_sd)
    clutter = 1.0 if c.clutter is None else float(c.clutter)
    params = {'class': CLASSES[cls], 'size_px': float(s), 'cx_px': float(cx), 'cy_px': float(cy), 'noise_sd': noise,
              'clutter': clutter, 'n_blobs': n_blobs, 'contrast': float(step), 'object_pixels': int(m.sum())}
    out = []
    for key, (a, b) in TRAINING_RANGE.items():
        v = params[key]
        if not (a - 1e-9 <= v <= b + 1e-9):
            out.append(key)
    params['outside_training_range'] = out
    return Scene(image, int(cls), box, params)


def iter_scenes(n, seed, controls: SceneControls | None = None, allow_reserved=False):
    """n scenes from one random stream, one at a time (constant memory), like make_shapes(n, seed=seed)."""
    seed = _check_seed(seed, allow_reserved)
    c = controls or SceneControls()
    rng = np.random.default_rng(seed)
    extra = np.random.default_rng([seed, 4216])
    for _ in range(int(n)):
        yield _one(rng, c, extra)


def make_batch(n, seed, controls: SceneControls | None = None, allow_reserved=False):
    """n scenes as arrays: X (n,1,64,64) float32, y (n,) int64, B (n,4) float32, and the list of parameters."""
    scenes = list(iter_scenes(n, seed, controls, allow_reserved))
    X = np.stack([s.image for s in scenes])[:, None]
    y = np.array([s.label for s in scenes], np.int64)
    B = np.stack([s.box for s in scenes]).astype(np.float32)
    return X, y, B, [s.params for s in scenes]


def make_scene(seed, controls: SceneControls | None = None):
    """One scene: with default controls exactly make_shapes(1, seed=seed)."""
    X, y, B, params = make_batch(1, seed, controls)
    return Scene(X[0, 0], int(y[0]), B[0], params[0])


def training_pool(n=6000):
    """The first n training images (make_shapes(6000, seed=0) is a prefix-stable stream)."""
    X, y, B, _ = make_batch(n, 0, allow_reserved=True)
    return X, y, B
