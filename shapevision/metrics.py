"""Evaluation: the four project metrics exactly as baseline.py computes them, plus model-size counts.

IoU uses shapes.iou on float32 arrays, the same function and precision as baseline.py.
MACs (multiply-accumulate operations) per image are counted analytically from the layer shapes:
  Conv2d: output pixels x out_channels x (in_channels / groups) x kernel_h x kernel_w
  Linear: in_features x out_features
  soft-argmax: 2 x (heat-map cells) for the two weighted sums
Biases, ReLU, pooling, softmax and BatchNorm (folded into the convolution at inference) are not
counted; together they add well under 2 % for these models.
"""
import numpy as np
import torch
import torch.nn as nn

from . import data as _data          # noqa: F401  (puts the project root on sys.path for shapes.py)
from shapes import iou               # noqa: E402

METRICS = ['class_accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75']


@torch.no_grad()
def predict(model, X, device=None, batch=1000):
    """Class scores and boxes (numpy float32) for images X (N, 1, 64, 64), in eval mode."""
    model.eval()
    device = device or next(model.parameters()).device
    logits, boxes = [], []
    for i in range(0, len(X), batch):
        xb = torch.tensor(np.asarray(X[i:i + batch]), dtype=torch.float32, device=device)
        c, b = model(xb)
        logits.append(c.float().cpu().numpy())
        boxes.append(b.float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(boxes)


def square_boxes(boxes):
    """Post-processing: replace w and h by their mean (every true box is square)."""
    s = boxes[:, 2:].mean(1, keepdims=True)
    return np.concatenate([boxes[:, :2], s, s], 1).astype(np.float32)


def summarise(logits, boxes, y, B):
    """The four metrics of baseline.py and the per-image IoU."""
    io = iou(np.asarray(boxes, np.float32), np.asarray(B, np.float32))
    correct = np.asarray(logits).argmax(1) == np.asarray(y)
    m = {'class_accuracy': float(correct.mean()), 'mean_IoU': float(io.mean()),
         'IoU_ge_0.5': float((io >= 0.5).mean()), 'IoU_ge_0.75': float((io >= 0.75).mean())}
    return m, io


def count_macs(model, input_shape=(1, 1, 64, 64)):
    """Multiply-accumulates for one image (see module docstring for the counting rules)."""
    total = 0

    def conv_hook(m, inp, out):
        nonlocal total
        total += (out.numel() // out.shape[0]) * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def linear_hook(m, inp, out):
        nonlocal total
        total += m.in_features * m.out_features

    hooks = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hooks += [m.register_forward_hook(linear_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    model.train(was_training)
    if getattr(model, 'softargmax', False):
        total += 2 * model.grid_x.numel()
    return int(total)
