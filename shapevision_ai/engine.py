"""Offline inference engine shared by the dashboard and the command line.

Runtime: numpy + ONNX Runtime (CPU). No PyTorch, no GPU, no network access.

Model contract (models/model_config.json, checked when a model is loaded):
  input   'image'   float32 (N, 1, 64, 64), on the generator scale: background about 0.15, objects
                    0.5-0.8 brighter, values clipped to [0, 1.2]
  output  'logits'  (N, 3) class scores for circle, square, triangle (softmax -> probabilities)
          'box'     (N, 4) xc, yc, w, h as fractions of the image (sigmoid outputs; x 64 = pixels)
Pixel convention (as shapes.py): pixel (row r, column c) has its centre at (x, y) = (c, r). A box
(xc, yc, w, h) covers x from 64 * (xc - w / 2) to 64 * (xc + w / 2) in these coordinates.
"""
import hashlib
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

CLASSES = ('circle', 'square', 'triangle')
SIZE = 64
INPUT_NAME = 'image'
VALUE_RANGE = (0.0, 1.2)
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PACKAGE_ROOT, 'models', 'model_config.json')


class ModelError(RuntimeError):
    """A model file is missing, corrupt, altered or does not follow the model contract."""


class InputError(ValueError):
    """The input cannot be turned into a valid (N, 1, 64, 64) image batch."""


# ------------------------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------------------------
def iou(a, b):
    """IoU of (xc, yc, w, h) boxes, shape (..., 4); the formula of shapes.iou."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ax1, ay1, ax2, ay2 = a[..., 0] - a[..., 2] / 2, a[..., 1] - a[..., 3] / 2, a[..., 0] + a[..., 2] / 2, a[..., 1] + a[..., 3] / 2
    bx1, by1, bx2, by2 = b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    return inter / (a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter)


def corners_px(box, size=SIZE):
    """(xc, yc, w, h) fractions -> (x0, y0, x1, y1) in pixel coordinates (pixel centres at integers)."""
    xc, yc, w, h = (np.asarray(box, np.float64) * size).T
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], -1)


def clip_corners(c, size=SIZE):
    """Clip corners to the visible image, which spans -0.5 ... size - 0.5 in pixel coordinates."""
    return np.clip(np.asarray(c, np.float64), -0.5, size - 0.5)


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# ------------------------------------------------------------------------------------------------
# Input validation
# ------------------------------------------------------------------------------------------------
def as_batch(X):
    """Any of (64, 64), (N, 64, 64), (1, 64, 64), (N, 1, 64, 64) -> float32 (N, 1, 64, 64), plus warnings.
    Values outside [0, 1.2] are clipped (the generator's range) and reported."""
    try:
        a = np.asarray(X)
    except Exception as e:                                          # noqa: BLE001
        raise InputError(f'not an array: {type(e).__name__}') from None
    if a.dtype == object or a.dtype.kind not in 'fiu':
        raise InputError(f'images must be numeric arrays (got dtype {a.dtype})')
    if a.ndim == 2:
        a = a[None, None]
    elif a.ndim == 3:
        a = a[:, None]
    if a.ndim != 4 or a.shape[1:] != (1, SIZE, SIZE):
        raise InputError(f'expected 64 x 64 greyscale images, shape (N, 1, 64, 64) or (N, 64, 64); got {np.shape(X)}')
    if a.shape[0] == 0:
        raise InputError('no images')
    a = a.astype(np.float32)
    if not np.isfinite(a).all():
        raise InputError('images contain NaN or infinite values')
    warnings = []
    lo, hi = float(a.min()), float(a.max())
    if lo < VALUE_RANGE[0] - 1e-6 or hi > VALUE_RANGE[1] + 1e-6:
        warnings.append(f'pixel values {lo:.2f} to {hi:.2f} lie outside the training range [0, 1.2]; clipped')
        a = np.clip(a, *VALUE_RANGE)
    return a, warnings


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------
# Results
# ------------------------------------------------------------------------------------------------
@dataclass
class Prediction:
    """Predictions for a batch. Ground-truth fields are None unless true labels were supplied."""
    model: str
    probabilities: np.ndarray            # (N, 3)
    boxes: np.ndarray                    # (N, 4) xc, yc, w, h fractions (raw model output)
    latency_ms: float                    # wall time of the batch call
    true_labels: np.ndarray | None = None
    true_boxes: np.ndarray | None = None
    warnings: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.boxes)

    @property
    def class_ids(self):
        return self.probabilities.argmax(1)

    @property
    def confidence(self):
        return self.probabilities.max(1)

    @property
    def iou(self):
        return None if self.true_boxes is None else iou(self.boxes, self.true_boxes)

    def row(self, i):
        """One image as a plain dict (for tables and JSON)."""
        c = int(self.class_ids[i])
        x0, y0, x1, y1 = corners_px(self.boxes[i])
        out = {'index': i, 'class': CLASSES[c], 'confidence': float(self.confidence[i]),
               'probabilities': {k: float(p) for k, p in zip(CLASSES, self.probabilities[i])},
               'box': {'xc': float(self.boxes[i, 0]), 'yc': float(self.boxes[i, 1]), 'w': float(self.boxes[i, 2]),
                       'h': float(self.boxes[i, 3])},
               'box_px': {'x0': float(x0), 'y0': float(y0), 'x1': float(x1), 'y1': float(y1)},
               'box_inside_image': bool(x0 >= -0.5 and y0 >= -0.5 and x1 <= SIZE - 0.5 and y1 <= SIZE - 0.5)}
        if self.true_boxes is not None:
            out['iou'] = float(self.iou[i])
        if self.true_labels is not None:
            out['true_class'] = CLASSES[int(self.true_labels[i])]
            out['correct'] = bool(int(self.true_labels[i]) == c)
        return out

    def summary(self):
        s = {'model': self.model, 'images': self.n, 'latency_ms_batch': self.latency_ms,
             'latency_ms_per_image': self.latency_ms / self.n}
        if self.true_labels is not None:
            s['accuracy'] = float((self.class_ids == self.true_labels).mean())
        if self.true_boxes is not None:
            io = self.iou
            s.update({'mean_IoU': float(io.mean()), 'IoU_ge_0.5': float((io >= 0.5).mean()),
                      'IoU_ge_0.75': float((io >= 0.75).mean())})
        return s


# ------------------------------------------------------------------------------------------------
# Engine
# ------------------------------------------------------------------------------------------------
class Engine:
    """One ONNX model on the CPU. Raises ModelError if the file is missing, corrupt or breaks the contract."""

    def __init__(self, path, name=None, threads=1, expected_sha256=None):
        self.path, self.name, self.threads = path, name or os.path.basename(path), int(threads)
        if not os.path.isfile(path):
            raise ModelError(f'{self.name}: model file not found ({os.path.basename(path)})')
        if expected_sha256 and sha256(path) != expected_sha256:
            raise ModelError(f'{self.name}: file content differs from the registered model (SHA-256 mismatch); '
                             'it may be corrupt or replaced')
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ModelError('onnxruntime is not installed (pip install -r requirements-inference.txt)') from e
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads, so.log_severity_level = self.threads, 1, 3
        try:
            self.session = ort.InferenceSession(path, sess_options=so, providers=['CPUExecutionProvider'])
        except Exception as e:                                      # noqa: BLE001  (ORT raises several types)
            raise ModelError(f'{self.name}: not a valid ONNX model ({type(e).__name__})') from None
        ins, outs = self.session.get_inputs(), self.session.get_outputs()
        shape = list(ins[0].shape) if ins else []
        if len(ins) != 1 or ins[0].name != INPUT_NAME or ins[0].type != 'tensor(float)' or shape[1:] != [1, SIZE, SIZE]:
            raise ModelError(f'{self.name}: unexpected input {[(i.name, i.type, i.shape) for i in ins]}; '
                             "expected 'image' float32 (N, 1, 64, 64)")
        self.output_names = [o.name for o in outs]
        if self.output_names[:2] != ['logits', 'box']:
            raise ModelError(f"{self.name}: outputs {self.output_names} do not start with 'logits', 'box'")

    def run(self, X):
        """All model outputs for a validated batch, as a dict of numpy arrays."""
        a, _ = as_batch(X)
        return dict(zip(self.output_names, self.session.run(None, {INPUT_NAME: a})))

    def predict(self, X, true_labels=None, true_boxes=None, batch=64):
        """Predictions for any number of images. They run in chunks of `batch`: on the project PC, 64 is faster than 512
        (better cache use) and keeps ONNX Runtime's work memory near 150 MB instead of 1 GB."""
        a, warnings = as_batch(X)
        t0 = time.perf_counter()
        logits, boxes = [], []
        for i in range(0, len(a), batch):
            lg, bx = self.session.run(['logits', 'box'], {INPUT_NAME: a[i:i + batch]})
            logits.append(lg)
            boxes.append(bx)
        ms = (time.perf_counter() - t0) * 1000
        boxes = np.concatenate(boxes).astype(np.float32)
        if not np.isfinite(boxes).all():
            raise ModelError(f'{self.name}: the model produced non-finite boxes')
        tl = None if true_labels is None else np.asarray(true_labels, np.int64).reshape(-1)
        tb = None if true_boxes is None else np.asarray(true_boxes, np.float32).reshape(-1, 4)
        for t, what in [(tl, 'labels'), (tb, 'boxes')]:
            if t is not None and len(t) != len(a):
                raise InputError(f'{len(t)} true {what} for {len(a)} images')
        if tl is not None and ((tl < 0) | (tl > 2)).any():
            raise InputError('true labels must be 0 (circle), 1 (square) or 2 (triangle)')
        if tb is not None and (not np.isfinite(tb).all() or (tb[:, 2:] <= 0).any()):
            raise InputError('true boxes must be finite with positive width and height')
        return Prediction(self.name, softmax(np.concatenate(logits)).astype(np.float32), boxes, ms, tl, tb, warnings)

    def latency(self, x=None, repeats=200, warmup=20):
        """Batch-1 latency in ms (median, p95, mean) with this engine's thread setting."""
        if x is None:
            x = np.full((1, 1, SIZE, SIZE), 0.15, np.float32)
        a, _ = as_batch(x)
        a = a[:1]
        for _ in range(warmup):
            self.session.run(None, {INPUT_NAME: a})
        t = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            self.session.run(['logits', 'box'], {INPUT_NAME: a})
            t.append(time.perf_counter_ns() - t0)
        t = np.asarray(t) / 1e6
        return {'median_ms': float(np.median(t)), 'p95_ms': float(np.percentile(t, 95)), 'mean_ms': float(t.mean()),
                'repeats': repeats, 'threads': self.threads}


# ------------------------------------------------------------------------------------------------
# Model registry (models/model_config.json)
# ------------------------------------------------------------------------------------------------
class Registry:
    """The models the application may use, from model_config.json. Paths are relative to the folder that
    holds models/ (the project or the deployment package)."""

    def __init__(self, config_path=None):
        self.config_path = config_path or os.environ.get('SHAPEVISION_MODEL_CONFIG') or DEFAULT_CONFIG
        if not os.path.isfile(self.config_path):
            raise ModelError(f'model configuration not found: {os.path.basename(self.config_path)}')
        try:
            with open(self.config_path, encoding='utf-8') as f:
                self.config = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise ModelError(f'model configuration unreadable ({type(e).__name__})') from None
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(self.config_path)))
        self.models = self.config['models']
        self.default = self.config['default']
        self._engines = {}

    def path(self, name):
        return os.path.join(self.root, *self.models[name]['file'].split('/'))

    def status(self, name):
        """'ok', or the reason why the model cannot be used (missing / altered file)."""
        p = self.path(name)
        if not os.path.isfile(p):
            return 'missing'
        want = self.models[name].get('sha256')
        if want and sha256(p) != want:
            return 'altered (SHA-256 mismatch)'
        return 'ok'

    def available(self):
        return [n for n in self.models if self.status(n) == 'ok']

    def engine(self, name=None, threads=1):
        name = name or self.default
        if name not in self.models:
            raise ModelError(f'unknown model {name!r}; choose from {list(self.models)}')
        key = (name, threads)
        if key not in self._engines:
            self._engines[key] = Engine(self.path(name), name, threads, self.models[name].get('sha256'))
        return self._engines[key]

    def explain_engine(self, threads=1):
        """The recommended model with extra outputs (heat map and activations), if packaged."""
        e = self.config.get('explain')
        if not e:
            raise ModelError('no explain model in the configuration')
        key = ('__explain__', threads)
        if key not in self._engines:
            self._engines[key] = Engine(os.path.join(self.root, *e['file'].split('/')), 'explain', threads, e.get('sha256'))
        return self._engines[key]
