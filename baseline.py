"""
ECCE4216 Project - Case Study 6: Object Localisation
Baseline: a small CNN with two heads classifies the object in a 64x64 image
(circle, square, triangle) and regresses its bounding box (x_centre, y_centre, w, h).
Images are synthetic (shapes.py), so the data set is the same on every computer.

Rules for a fair comparison
  * Training images: make_shapes(6000, seed=0). Test images: make_shapes(1000, seed=1)
    (fixed - do not train or tune on them). For tuning, hold out part of the
    training images as a validation set.
  * Report class accuracy, mean IoU, the share of boxes with IoU >= 0.5 and IoU >= 0.75,
    and the training time.
Run:  python baseline.py      (about 1 minute on a laptop CPU; results in outputs/)
"""
import json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from shapes import make_shapes, iou

os.makedirs('outputs', exist_ok=True)
torch.manual_seed(0)
Xtr, ytr, Btr = map(torch.tensor, make_shapes(6000, seed=0))
Xte, yte, Bte = make_shapes(1000, seed=1)

class Localiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # 64 -> 32
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 16 -> 8
            nn.Flatten(), nn.Linear(64*8*8, 128), nn.ReLU())
        self.cls = nn.Linear(128, 3)        # class scores
        self.box = nn.Linear(128, 4)        # box, squashed to 0..1 by a sigmoid
    def forward(self, x):
        h = self.body(x); return self.cls(h), torch.sigmoid(self.box(h))

model = Localiser(); opt = torch.optim.Adam(model.parameters(), 1e-3)
EPOCHS, hist = 6, []
t0 = time.time()
for epoch in range(EPOCHS):
    model.train()
    for j in torch.randperm(len(Xtr)).split(64):
        c, b = model(Xtr[j])
        loss = F.cross_entropy(c, ytr[j]) + 5*F.smooth_l1_loss(b, Btr[j], beta=0.05)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): c, b = model(torch.tensor(Xte))
    io = iou(b.numpy(), Bte); hist.append(io.mean())
    print(f'epoch {epoch+1}: accuracy {(c.argmax(1).numpy() == yte).mean():.3f}  mean IoU {io.mean():.3f}')

results = {'class accuracy': round(float((c.argmax(1).numpy() == yte).mean()), 4), 'mean IoU': round(float(io.mean()), 4),
           'IoU >= 0.5': round(float((io >= 0.5).mean()), 4), 'IoU >= 0.75': round(float((io >= 0.75).mean()), 4),
           'training time (s)': round(time.time() - t0, 1), 'parameters': sum(p.numel() for p in model.parameters())}
plt.plot(range(1, EPOCHS + 1), hist, 'o-'); plt.xlabel('epoch'); plt.ylabel('test mean IoU')
plt.savefig('outputs/baseline_iou.png', dpi=120)
json.dump(results, open('outputs/baseline_results.json', 'w'), indent=2)
print(json.dumps(results, indent=2))
