"""A compact re-implementation of the ShapeVision method, written for the learning guide (Chapter 15).

It needs only numpy, torch and the course file shapes.py in the same folder. It reproduces the essential parts of
the project package `shapevision/` in one file: the validation split, the final model, the loss, the learning-rate
schedule and the training loop. `check_reproduce.py` proves, without training, that the split, the model and the
loss are identical to the project code.

    python my_shapevision.py --epochs 60 --batch 32 --seed 0      # trains the final model on 5,000 images
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shapes import iou, make_shapes


# ---------------------------------------------------------------- 1. data: a fixed, stratified validation split
def stratified_split(y, n_val=1000, seed=4216):
    """Indices (train, val): every class keeps its share in the 1,000 validation images."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    counts = np.array([(y == c).sum() for c in classes])
    exact = n_val * counts / counts.sum()
    quota = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - quota), kind='stable')[: n_val - quota.sum()]:
        quota[k] += 1                                    # largest remainders get the missing images
    val = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), q, replace=False) for c, q in zip(classes, quota)]))
    return np.setdiff1d(np.arange(len(y)), val), val


# ---------------------------------------------------------------- 2. the final model (44,326 parameters)
class Student(nn.Module):
    """16-32-64 convolution trunk; centre by soft-argmax on the 16 x 16 map; class and size from a small dense part."""

    def __init__(self, grid=2, hidden=80):
        super().__init__()
        blocks, cin = [], 1
        for cout in (16, 32, 64):
            blocks.append(nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU()))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.MaxPool2d(2)
        self.reduce = nn.AdaptiveAvgPool2d(grid)          # 8 x 8 -> grid x grid
        self.dense = nn.Sequential(nn.Linear(64 * grid * grid, hidden), nn.ReLU())
        self.cls = nn.Linear(hidden, 3)                   # class scores
        self.box = nn.Linear(hidden, 2)                   # width and height
        self.heat = nn.Conv2d(64, 1, 1)                   # heat map: 64 weights + 1 bias
        c = ((torch.arange(16) + 0.5) * 4 - 0.5) / 64     # cell centres 1.5, 5.5, ..., 61.5 px, as fractions
        self.register_buffer('grid_x', c.repeat(16), persistent=False)              # x varies fastest
        self.register_buffer('grid_y', c.repeat_interleave(16), persistent=False)

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == 2:
                feat = x                                  # 64 x 16 x 16: last block before its pooling
            x = self.pool(x)
        p = torch.softmax(torch.flatten(self.heat(feat), 1), 1)          # 256 weights per image
        xy = torch.stack([(p * self.grid_x).sum(1), (p * self.grid_y).sum(1)], 1)
        h = self.dense(torch.flatten(self.reduce(x), 1))
        return self.cls(h), torch.cat([xy, torch.sigmoid(self.box(h))], 1)


# ---------------------------------------------------------------- 3. the loss: CE + 5 smooth-L1 + 2 GIoU
def giou_loss(p, t, eps=1e-7):
    """Mean GIoU loss of boxes (xc, yc, w, h)."""
    a = torch.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    b = torch.stack([t[:, 0] - t[:, 2] / 2, t[:, 1] - t[:, 3] / 2, t[:, 0] + t[:, 2] / 2, t[:, 1] + t[:, 3] / 2], 1)
    iw = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp(min=0)
    ih = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp(min=0)
    inter = iw * ih
    union = p[:, 2] * p[:, 3] + t[:, 2] * t[:, 3] - inter
    cw = torch.maximum(a[:, 2], b[:, 2]) - torch.minimum(a[:, 0], b[:, 0])
    ch = torch.maximum(a[:, 3], b[:, 3]) - torch.minimum(a[:, 1], b[:, 1])
    area_c = cw * ch
    return (1 - inter / (union + eps) + (area_c - union) / (area_c + eps)).mean()


def loss_fn(logits, box, y, b):
    return F.cross_entropy(logits, y) + 5 * F.smooth_l1_loss(box, b, beta=0.05) + 2 * giou_loss(box, b)


# ---------------------------------------------------------------- 4. cosine learning rate and the training loop
def lr_at(step, total, lr=1e-3):
    return 0.5 * lr * (1 + math.cos(math.pi * step / total))


def train(epochs=60, batch=32, seed=0, full=False):
    X, y, B = make_shapes(6000, seed=0)                  # never seed=1: that is the test set
    tr, va = (np.arange(6000), None) if full else stratified_split(y)
    Xt, yt, Bt = (torch.tensor(a[tr]) for a in (X, y, B))
    torch.manual_seed(seed)                              # seed first, then build: as baseline.py
    model = Student()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    steps = math.ceil(len(tr) / batch)
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for k, j in enumerate(torch.randperm(len(tr)).split(batch)):
            for g in opt.param_groups:
                g['lr'] = lr_at(epoch * steps + k, epochs * steps)
            logits, box = model(Xt[j])
            loss = loss_fn(logits, box, yt[j], Bt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if va is not None and (epoch + 1) % 10 == 0:
            print(f'epoch {epoch + 1}: validation', evaluate(model, X[va], y[va], B[va]))
    print(f'training time {time.time() - t0:.0f} s')
    return model


@torch.no_grad()
def evaluate(model, X, y, B):
    model.eval()
    logits, box = model(torch.tensor(X))
    io = iou(box.numpy(), B)
    return {'accuracy': float((logits.argmax(1).numpy() == y).mean()), 'mean_IoU': float(io.mean()),
            'IoU_ge_0.75': float((io >= 0.75).mean())}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--full', action='store_true', help='train on all 6,000 images (no validation)')
    a = ap.parse_args()
    m = train(a.epochs, a.batch, a.seed, a.full)
    torch.save(m.state_dict(), f"my_student_{'full' if a.full else 'dev'}_s{a.seed}.pt")
