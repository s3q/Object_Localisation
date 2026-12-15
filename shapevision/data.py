"""Data for every experiment.

* The images come from the course generator shapes.make_shapes (unchanged), with the seeds of
  baseline.py: training pool make_shapes(6000, seed=0), test set make_shapes(1000, seed=1).
* A fixed validation split (1000 images, stratified by class) is taken from the training pool.
  Development runs train on the other 5000 images ("dev-train") and choose everything on validation.
* fingerprint() hashes the generated arrays, so a cloud machine can prove that it generated
  exactly the same images as the local PC.
* augment() changes training batches only and moves the box together with the image.
* load_test() is the only way project code reads the test images: it refuses until the
  model-selection decisions are frozen, and it logs every access.
"""
import functools
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:                       # shapes.py lives in the project root
    sys.path.insert(0, ROOT)
from shapes import make_shapes                 # noqa: E402  (course generator, unchanged)

IMAGE_SIZE = 64
TRAIN_SEED, N_TRAIN = 0, 6000                  # as in baseline.py
TEST_SEED, N_TEST = 1, 1000                    # as in baseline.py (never used for training or tuning)
VAL_SIZE, SPLIT_SEED = 1000, 4216              # fixed validation split (seed = course code)
FLIP_OFFSET = (IMAGE_SIZE - 1) / IMAGE_SIZE    # 63/64: pixel i -> 63 - i, labels are pixel coordinates / 64

FREEZE_FILE = os.path.join(ROOT, 'outputs', 'final', 'decisions_frozen.json')
TEST_LOG = os.path.join(ROOT, 'outputs', 'final', 'test_access_log.jsonl')


def fingerprint(*arrays):
    """SHA-256 of the raw bytes of the arrays (identical arrays <=> identical hash)."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def training_pool():
    """The 6000 training images of baseline.py, generated once per process (read-only arrays)."""
    X, y, B = make_shapes(N_TRAIN, seed=TRAIN_SEED)
    for a in (X, y, B):
        a.setflags(write=False)
    return X, y, B


def stratified_split(y, n_val=VAL_SIZE, seed=SPLIT_SEED):
    """Indices (train, val) with the class proportions of y kept in the validation part.
    Each class gets round(n_val * share) images (largest-remainder rounding); the images of a
    class are drawn without replacement by a seeded generator, so the split never changes."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    counts = np.array([(y == c).sum() for c in classes])
    exact = n_val * counts / counts.sum()
    quota = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - quota), kind='stable')[: n_val - quota.sum()]:
        quota[k] += 1
    val = np.concatenate([rng.choice(np.flatnonzero(y == c), q, replace=False) for c, q in zip(classes, quota)])
    val = np.sort(val)
    train = np.setdiff1d(np.arange(len(y)), val)
    return train, val


def load_split(split):
    """'dev': train on 5000 images, validate on the fixed 1000. 'full': all 6000 for training
    (used only to retrain configurations whose settings are already frozen; no validation)."""
    X, y, B = training_pool()
    if split == 'full':
        return {'train': (X, y, B), 'val': None, 'train_idx': np.arange(len(y)), 'val_idx': None}
    if split == 'dev':
        tr, va = stratified_split(y)
        return {'train': (X[tr], y[tr], B[tr]), 'val': (X[va], y[va], B[va]), 'train_idx': tr, 'val_idx': va}
    raise ValueError(f"unknown split {split!r} (use 'dev' or 'full')")


def load_test(purpose):
    """Return make_shapes(1000, seed=1). Only allowed after the decisions are frozen; logged."""
    if not os.path.exists(FREEZE_FILE):
        raise PermissionError('The test set is locked until the model-selection decisions are frozen '
                              f'({os.path.relpath(FREEZE_FILE, ROOT)} does not exist).')
    os.makedirs(os.path.dirname(TEST_LOG), exist_ok=True)
    with open(TEST_LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'purpose': purpose}) + '\n')
    return make_shapes(N_TEST, seed=TEST_SEED)


def augment(x, b, aug, gen):
    """Training-only augmentation of a batch x (N,1,64,64) with boxes b (N,4) = (xc, yc, w, h).

    hflip : mirror left-right with probability 0.5; column i -> 63 - i, so xc -> 63/64 - xc.
    vflip : mirror up-down with probability 0.5; yc -> 63/64 - yc. Note: this turns the
            upward-pointing triangles upside down, a shape that never occurs in the data.
    noise_sd : add N(0, noise_sd^2) pixel noise, then clip to the generator range [0, 1.2].
    contrast : (lo, hi) multiply the deviation of every pixel from the image median by U(lo, hi).
    Random numbers come from the CPU generator gen, so the data order and the model's random
    stream (torch's global generator) are not disturbed by augmentation."""
    n, dev = x.shape[0], x.device
    b = b.clone()
    if aug.get('hflip'):
        m = (torch.rand(n, generator=gen) < 0.5).to(dev)
        x = torch.where(m[:, None, None, None], x.flip(-1), x)
        b[:, 0] = torch.where(m, FLIP_OFFSET - b[:, 0], b[:, 0])
    if aug.get('vflip'):
        m = (torch.rand(n, generator=gen) < 0.5).to(dev)
        x = torch.where(m[:, None, None, None], x.flip(-2), x)
        b[:, 1] = torch.where(m, FLIP_OFFSET - b[:, 1], b[:, 1])
    if aug.get('contrast'):
        lo, hi = aug['contrast']
        k = torch.empty(n).uniform_(lo, hi, generator=gen).to(dev)[:, None, None, None]
        med = x.flatten(1).median(dim=1).values[:, None, None, None]
        x = ((x - med) * k + med).clamp(0, 1.2)
    if aug.get('noise_sd', 0) > 0:
        x = (x + aug['noise_sd'] * torch.randn(x.shape, generator=gen).to(dev)).clamp(0, 1.2)
    return x, b
