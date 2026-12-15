# Task 2 — Understanding the code and the model

**Reproduce:** `python inspect_model.py` (about 6 s, **no training**). It writes [`outputs/model/`](../outputs/model/):
- `shape_trace.csv`
- `parameter_breakdown.csv`
- `model_inspection.json`
- two figures

The script reads the `Localiser` class straight from the unchanged `baseline.py` (only the `class` statement is executed). It initialises it exactly as the baseline does, with `torch.manual_seed(0)`, and pushes the **first training mini-batch** through it.
Every shape below was checked by an assertion in the script, and every number is copied from its output.

---

## 0. The big picture

```
image 1×64×64 ─► [conv 3×3 → ReLU → max-pool] ×3 ─► flatten 4096 ─► dense 128 + ReLU ─┬─► class head: 3 scores ─► cross-entropy
                     16, 32, 64 filters                                               └─► box head: 4 numbers ─► sigmoid ─► smooth-L1 (×5)
```

One network answers two questions at once:
- **what** is in the image (classification: circle, square or triangle);
- **where** it is (regression: the box centre x and y, width and height, as fractions of the image side).

Both answers are computed from the **same 128 features** (the shared "body"). Training improves both through one combined loss.

---

## 1. `shapes.py`, line by line

| Line(s) | Code (shortened) | What it does and why |
|---|---|---|
| 1–4 | docstring | Explains the data: one object per 64 × 64 grey image; class 0 circle, 1 square, 2 triangle; box = (x-centre, y-centre, width, height) divided by the image size. |
| 5 | `import numpy as np` | All data are made with NumPy. |
| 7 | `CLASSES = ['circle', 'square', 'triangle']` | Turns a class number into a name: `CLASSES[2]` is `'triangle'`. |
| 9 | `def make_shapes(n, size=64, seed=0):` | Makes `n` images of `size × size` pixels. The `seed` decides every random number. |
| 10 | `rng = np.random.default_rng(seed)` | A private random-number generator. The same seed gives the same sequence on every computer, so everyone gets the same images. It does not touch PyTorch's generator. |
| 11 | `yy, xx = np.mgrid[0:size, 0:size]` | Two 64 × 64 grids holding each pixel's row number (`yy`) and column number (`xx`). They are used to ask "is this pixel inside the shape?" for all pixels at once. Pixel centres sit at whole-number coordinates. |
| 12 | `X = np.zeros((n, 1, size, size), np.float32)` … | Empty outputs. `X` has an extra dimension of length 1, the **channel** (grey image), because PyTorch's `Conv2d` expects *(batch, channels, height, width)*. `y` is `int64`, the type `cross_entropy` expects for class targets. `B` holds 4 box numbers per image. |
| 13 | `for i in range(n):` | Builds the images one after another. Image *i* always uses the same random numbers, which is why the first 12 of 6000 equal `make_shapes(12)`. |
| 14 | `c = rng.integers(3); s = rng.uniform(10, 26)` | Random class (0, 1 or 2, equally likely) and random object size *s* between 10 and 26 px. *s* is a real number, not a whole number of pixels. |
| 15 | `cx, cy = rng.uniform(s/2 + 1, size - s/2 - 1, 2)` | Random centre. The limits keep the whole *s* × *s* box at least 1 px inside the image: left edge `cx − s/2 ≥ 1`, right edge `cx + s/2 ≤ 63`. |
| 16 | `img = rng.normal(0.15, 0.08, (size, size))` | Background = "sensor noise": every pixel gets 0.15 plus Gaussian noise with SD 0.08. |
| 17–18 | `for _ in range(3): … img += 0.15*np.exp(-((xx-bx)**2 + (yy-by)**2)/20)` | Three faint clutter blobs at random positions (possibly partly outside the image). Each is a Gaussian bump of height 0.15. exp(−d²/20) = exp(−d²/(2·10)), so its SD is √10 ≈ 3.2 px. |
| 19–20 | `m = (xx-cx)**2 + (yy-cy)**2 <= (s/2)**2` | **Circle**: pixels whose distance from the centre is at most the radius *s*/2. `m` is a True/False mask. |
| 21–22 | `m = (abs(xx-cx) <= s/2) & (abs(yy-cy) <= s/2)` | **Square**: pixels within *s*/2 of the centre both horizontally and vertically. |
| 23–24 | `m = (yy >= cy-s/2) & (yy <= cy+s/2) & (abs(xx-cx) <= (yy-(cy-s/2))/2)` | **Triangle** pointing up. Rows run from the top `cy − s/2` to the bottom `cy + s/2`. In each row the half-width is (distance below the top)/2, so it grows from 0 at the apex to *s*/2 at the base. Base *s*, height *s*. |
| 25 | `img[m] += rng.uniform(0.5, 0.8)` | Makes the object brighter by one random step (0.5–0.8), added on top of noise and clutter. |
| 26 | `X[i, 0] = np.clip(img, 0, 1.2); y[i] = c; B[i] = [cx/size, cy/size, s/size, s/size]` | Clip intensities to [0, 1.2]. Store the class. Store the box **divided by the image size**, so all four numbers lie between 0 and 1. Width and height are the **same number** *s*/64. |
| 27 | `return X, y, B` | NumPy arrays: images, classes, boxes. |
| 29–30 | `def iou(a, b):` | Intersection over union of boxes given as (xc, yc, w, h). The `[..., k]` indexing works for one box or a whole array of boxes at once. |
| 31–32 | `ax1, ay1, ax2, ay2 = a[...,0] - a[...,2]/2, …` | Converts centre/size format to corner format: left = xc − w/2, top = yc − h/2, right = xc + w/2, bottom = yc + h/2. The same is done for `b`. |
| 33 | `iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)` … | Width of the overlap = (smaller right edge) − (larger left edge). If the boxes do not overlap this is negative, and `clip(…, 0)` makes it 0. The same is done for the height. |
| 34 | `inter = iw * ih` | Overlap (intersection) area. |
| 35 | `return inter / (a_w*a_h + b_w*b_h - inter)` | IoU = overlap / union. The union is "area A + area B − overlap", so the overlap is counted only once. |

## 2. `baseline.py`, line by line

| Line(s) | Code (shortened) | What it does and why |
|---|---|---|
| 1–14 | docstring | Task description and the fair-comparison rules: fixed train/test seeds; tune only on a validation part of the training data; the metrics to report. |
| 15–17 | `import json, os, time` … `from shapes import make_shapes, iou` | `json` saves results, `os` makes the folder and `time` measures training time. `torch.nn` provides layers and `torch.nn.functional` (`F`) provides losses. `matplotlib` draws the plot. |
| 19 | `os.makedirs('outputs', exist_ok=True)` | Creates `outputs/` if it is missing. |
| 20 | `torch.manual_seed(0)` | Fixes PyTorch's random numbers: the **initial weights** and the **mini-batch order** are the same in every run. The images use NumPy's own seeds (0 and 1). |
| 21 | `Xtr, ytr, Btr = map(torch.tensor, make_shapes(6000, seed=0))` | 6000 training images, converted to PyTorch tensors: `Xtr` [6000, 1, 64, 64] float32, `ytr` [6000] int64, `Btr` [6000, 4] float32. |
| 22 | `Xte, yte, Bte = make_shapes(1000, seed=1)` | 1000 test images with a different seed, so they are different images. They stay NumPy arrays until needed. |
| 24–26 | `class Localiser(nn.Module): def __init__(self): super().__init__()` | Defines the network as a PyTorch module. `super().__init__()` lets PyTorch register the layers and their parameters. |
| 27–31 | `self.body = nn.Sequential(Conv2d(1,16,3,padding=1), ReLU(), MaxPool2d(2), …, Flatten(), Linear(64*8*8, 128), ReLU())` | The **shared body**: three blocks of convolution → ReLU → max-pooling (image side 64 → 32 → 16 → 8), then flatten to one vector of 64 · 8 · 8 = 4096 numbers, a dense layer down to 128 numbers, and ReLU. |
| 32 | `self.cls = nn.Linear(128, 3)` | **Classification head**: 3 scores (logits), one per class. |
| 33 | `self.box = nn.Linear(128, 4)` | **Box head**: 4 raw numbers for (xc, yc, w, h). |
| 34–35 | `def forward(self, x): h = self.body(x); return self.cls(h), torch.sigmoid(self.box(h))` | Forward pass: compute the shared features `h` once, then both heads. The box numbers go through a **sigmoid**, so they lie between 0 and 1 like the labels. |
| 37 | `model = Localiser(); opt = torch.optim.Adam(model.parameters(), 1e-3)` | Builds the model. Its initial weights are drawn at random with the seeded generator using PyTorch's default (Kaiming-uniform) rule. Creates an **Adam** optimiser with learning rate 0.001 for all 548,615 parameters. |
| 38–39 | `EPOCHS, hist = 6, []` and `t0 = time.time()` | 6 passes over the training set; `hist` collects the test mean IoU per epoch; the clock starts *after* data generation. |
| 40–41 | `for epoch in range(EPOCHS): model.train()` | Training mode. This changes nothing here (no dropout or batch normalisation), but it is good practice. |
| 42 | `for j in torch.randperm(len(Xtr)).split(64):` | Shuffle the 6000 indices, then cut them into **mini-batches of 64**: 94 batches per epoch, the last with 48 images. |
| 43 | `c, b = model(Xtr[j])` | Forward pass on one batch: `c` [64, 3] class scores, `b` [64, 4] boxes. |
| 44 | `loss = F.cross_entropy(c, ytr[j]) + 5*F.smooth_l1_loss(b, Btr[j], beta=0.05)` | **Total loss** = classification loss + 5 × box loss. Cross-entropy is averaged over the 64 images; smooth-L1 over the 64 × 4 coordinates. |
| 45 | `opt.zero_grad(); loss.backward(); opt.step()` | Clear the old gradients, **back-propagate** (compute ∂loss/∂weight for every weight), then let Adam update the weights. |
| 46–47 | `model.eval()` and `with torch.no_grad(): c, b = model(torch.tensor(Xte))` | After each epoch, predict all 1000 **test** images. `no_grad` skips the gradient bookkeeping, which is faster and uses less memory. |
| 48 | `io = iou(b.numpy(), Bte); hist.append(io.mean())` | IoU of every predicted box with its true box (1000 values); store the mean. |
| 49 | `print(f'epoch …: accuracy … mean IoU …')` | Accuracy = share of images where the highest score (`argmax`) is the true class. |
| 51–53 | `results = {...}` | Final metrics, from the **last epoch's** test predictions: class accuracy, mean IoU, share with IoU ≥ 0.5, share with IoU ≥ 0.75 (rounded to 4 decimals), training time (time since `t0`, which **includes the six test evaluations**) and the number of parameters. |
| 54–55 | `plt.plot(…); plt.savefig('outputs/baseline_iou.png', dpi=120)` | Plots test mean IoU against epoch. |
| 56–57 | `json.dump(results, …)` and `print(…)` | Saves `outputs/baseline_results.json` and prints it. |

**Where randomness comes from.**
- Images come from NumPy seeds 0 (training) and 1 (test).
- Initial weights and batch order come from PyTorch seed 0.
- Nothing else is random. On this CPU, repeated runs printed identical epoch lines and final metrics ([`BASELINE_RESULTS.md`](BASELINE_RESULTS.md)).

---

## 3. The building blocks

**Convolution (`Conv2d(in, out, 3, padding=1)`).**
- A 3 × 3 filter slides over the image. At each position it multiplies the 9 pixels (per input channel) by its 9 weights, adds them up and adds a bias:
  out[k, i, j] = b_k + Σ_c Σ_{u,v ∈ {−1,0,1}} w[k, c, u, v] · in[c, i+u, j+v].
- The **same weights are used everywhere** (weight sharing), so a filter that detects, say, a vertical edge detects it anywhere in the image.
- `padding=1` adds a 1-pixel border of zeros so the output keeps the input's height and width.
- Each layer has `out` filters, which gives `out` output channels ("feature maps").
- Parameters: out × in × 3 × 3 weights + out biases.

**ReLU (rectified linear unit).**
- ReLU(z) = max(0, z): negative values become 0 and positive values pass unchanged.
- It is the non-linearity. Without it, the stacked linear layers would collapse into one linear map and could not learn complex shapes.
- It is cheap, and its gradient is 1 for every positive input, so gradients do not shrink as they pass back.

**Max pooling (`MaxPool2d(2)`).**
- Keeps the largest value of every 2 × 2 block, so height and width halve (64 → 32 → 16 → 8) and the number of values drops 4×.
- It has no parameters.
- It cuts computation, makes the features slightly tolerant to small shifts, and lets the next layer see a larger part of the image (Section 4).

**Flatten.**
- Reshapes each image's 64 feature maps of 8 × 8 into one vector of 4096 numbers.
- Each number still belongs to one particular channel and **one particular cell of the 8 × 8 grid**. This position information is what lets the next layer say *where* the object is.

**Dense (fully connected, `Linear`) layers.**
- out = W · in + b: every output is a weighted sum of *all* inputs.
- `Linear(4096, 128)` combines evidence from the whole image into 128 features, followed by ReLU.
- The two heads are dense layers too: `Linear(128, 3)` and `Linear(128, 4)`.

**Two heads: multi-task learning.**
- Both heads read the same 128 features, so the body must learn features that are useful for both "what" and "where".
- Their gradients add up in the shared layers (Section 3, back-propagation).

**Sigmoid.**
- σ(z) = 1 / (1 + e^(−z)) squashes any real number into (0, 1); σ(0) = 0.5, and its slope is at most 0.25.
- Applied to the 4 box outputs, it guarantees valid normalised coordinates and a **positive** width and height. Report Question 3 explains why this matters.

**Softmax and cross-entropy (classification loss).**
- The 3 scores *z* become probabilities with softmax: p_k = e^{z_k} / Σ_j e^{z_j}.
- Cross-entropy is −ln(p of the true class): 0 when the model is certain and right, and large when it is confident and wrong.
- Worked example (computed by `inspect_model.py`):
  - scores (2.0, 0.5, −1.0) → probabilities (0.786, 0.175, 0.039);
  - cross-entropy 0.241 if the image is a circle, but 3.241 if it is a triangle.
- A blind guess (p = 1/3 for every class) gives ln 3 = 1.099. The untrained baseline's first batch gives **1.090**, essentially a blind guess.

**Smooth-L1 loss with β = 0.05 (box loss).**
- For the error *e* = prediction − target of one box number:

  smooth-L1(e) = 0.5 · e² / β  if |e| < β;  |e| − 0.5 · β  if |e| ≥ β.

- β = 0.05 of the image side = **3.2 px**:
  - Errors smaller than 3.2 px are punished quadratically, so the push shrinks smoothly as the error goes to 0, which gives fine adjustment.
  - Larger errors are punished linearly, so the push is constant (gradient ±1). One very wrong box cannot dominate the batch.
- The loss is averaged over the 4 numbers and the 64 images. Report Question 4 compares it with mean squared error.

**Total loss and the factor 5.**
- loss = CE + 5 · smooth-L1. The weight sets how much the shared body cares about the box relative to the class (Report Question 3).

**Back-propagation.**
- During the forward pass PyTorch records every operation. `loss.backward()` then applies the chain rule from the loss back to every weight and stores ∂loss/∂w in `w.grad`.
- For a shared-body weight, the gradient is the sum of the two tasks' contributions: ∂CE/∂w + 5 · ∂smooth-L1/∂w.
- `opt.zero_grad()` is needed first because PyTorch *adds* new gradients to old ones.

**Adam (the optimiser).**
- Adam keeps, for every parameter, a running average of its gradient (m, "momentum", β₁ = 0.9) and of its squared gradient (v, β₂ = 0.999). It updates

  w ← w − lr · m̂ / (√v̂ + ε)

  where m̂ and v̂ are corrected for starting at zero.
- Each parameter therefore gets its own step size: about `lr` when its gradient is consistent, and smaller when its gradient is noisy.
- Settings used (PyTorch defaults, read from the optimiser): lr = 0.001, betas (0.9, 0.999), ε = 1e−8, no weight decay.
- **Consequence:** multiplying *all* the gradients of a parameter by a constant barely changes Adam's step, because m̂ and √v̂ scale together. This matters for the factor 5 (Report Question 3).

**Learning rate, batch size and epochs.**
- The **learning rate** 0.001 sets the step size: too large makes training unstable; too small makes it slow.
- The **batch size** 64 sets how many images are averaged into one gradient: smaller batches give noisier gradients but more updates.
- With 6000 images there are 94 updates per epoch (the last batch has 48 images), and **6 epochs = 564 updates**. Every training image is seen 6 times.

---

## 4. Tensor shapes for one batch of 64 images (verified)

All shapes were produced by `inspect_model.py` and checked against the formula out = ⌊(in + 2·padding − kernel)/stride⌋ + 1.

| Step | Layer | Output shape | Values per image | Parameters | Multiply-adds per image | Receptive field |
|---|---|---|---|---|---|---|
| input | image batch | 64 × 1 × 64 × 64 | 4,096 | 0 | 0 | 1 px |
| body[0] | Conv2d 1→16, 3×3, pad 1 | 64 × 16 × 64 × 64 | 65,536 | 160 | 589,824 | 3 px |
| body[1] | ReLU | 64 × 16 × 64 × 64 | 65,536 | 0 | 0 | 3 px |
| body[2] | MaxPool 2×2 | 64 × 16 × 32 × 32 | 16,384 | 0 | 0 | 4 px |
| body[3] | Conv2d 16→32, 3×3, pad 1 | 64 × 32 × 32 × 32 | 32,768 | 4,640 | 4,718,592 | 8 px |
| body[4] | ReLU | 64 × 32 × 32 × 32 | 32,768 | 0 | 0 | 8 px |
| body[5] | MaxPool 2×2 | 64 × 32 × 16 × 16 | 8,192 | 0 | 0 | 10 px |
| body[6] | Conv2d 32→64, 3×3, pad 1 | 64 × 64 × 16 × 16 | 16,384 | 18,496 | 4,718,592 | 18 px |
| body[7] | ReLU | 64 × 64 × 16 × 16 | 16,384 | 0 | 0 | 18 px |
| body[8] | MaxPool 2×2 | 64 × 64 × 8 × 8 | 4,096 | 0 | 0 | 22 px |
| body[9] | Flatten | 64 × 4096 | 4,096 | 0 | 0 | 22 px |
| body[10] | Linear 4096→128 | 64 × 128 | 128 | 524,416 | 524,288 | whole image |
| body[11] | ReLU | 64 × 128 | 128 | 0 | 0 | whole image |
| cls | Linear 128→3 (class scores) | 64 × 3 | 3 | 387 | 384 | whole image |
| box | Linear 128→4 (raw box values) | 64 × 4 | 4 | 516 | 512 | whole image |
| sigmoid | box → (0, 1) | 64 × 4 | 4 | 0 | 0 | whole image |

- The **receptive field** is the region of the input that one value can "see".
  - After the third pooling layer, each of the 8 × 8 cells sees a 22 × 22 px window, with neighbouring cells 8 px apart.
  - The largest objects (26 px) do not fit inside one window. The dense layer, which combines all cells, gives every output a view of the whole image.
- The first 64 in every shape is the batch. The model processes the 64 images in parallel, and nothing mixes information *between* images.

## 5. Parameter count

| Layer | Weight shape | Formula | Parameters | Share |
|---|---|---|---|---|
| conv1 | 16 × 1 × 3 × 3 | 16·1·3·3 + 16 | 160 | 0.03 % |
| conv2 | 32 × 16 × 3 × 3 | 32·16·3·3 + 32 | 4,640 | 0.85 % |
| conv3 | 64 × 32 × 3 × 3 | 64·32·3·3 + 64 | 18,496 | 3.37 % |
| dense | 128 × 4096 | 128·4096 + 128 | **524,416** | **95.59 %** |
| class head | 3 × 128 | 3·128 + 3 | 387 | 0.07 % |
| box head | 4 × 128 | 4·128 + 4 | 516 | 0.09 % |
| **Total** | | | **548,615** | 100 % |

The total equals both `sum(p.numel() for p in model.parameters())` and the brief's value.
**The dense layer holds 95.6 % of the parameters but does only 5.0 % of the computation.**
- Total compute: 10,552,192 multiply-adds per image.
- The three convolutions do 95.0 % of the work with 4.3 % of the parameters.
- So "fewer parameters" (one of the brief's efficiency ideas) and "faster" are different goals.

## 6. Evaluation: IoU, thresholds and the metrics

- **IoU** (intersection over union) = overlap area / union area of the predicted and true box. It is 1 for a perfect box and 0 for no overlap. It does not depend on the object size, so a 2-px error costs more on a 10-px object than on a 26-px one (Report Question 2).
- **Thresholds.**
  - A box with IoU ≥ 0.5 is a "hit", which is the classic PASCAL VOC criterion.
  - IoU ≥ 0.75 is the strict criterion (as in the COCO AP75 metric).
  - No threshold is used for the class: the predicted class is simply the highest score (`argmax`).
- **Metrics reported by the baseline**, all on the 1000 test images after epoch 6:

| Metric | Meaning |
|---|---|
| class accuracy | share of images whose highest score is the true class |
| mean IoU | average IoU over all 1000 images (main metric) |
| IoU ≥ 0.5 | share of images whose box is a hit |
| IoU ≥ 0.75 | share of images whose box is accurate (main metric) |
| training time (s) | wall-clock time from `t0`: 6 epochs of training **plus** 6 test evaluations; depends on the computer |
| parameters | number of trainable numbers (548,615) |

- The box metrics are **class-agnostic**: IoU is computed even if the class is wrong. Standard detection benchmarks count a detection only when class *and* box are right. Since accuracy is 1.000 here, this makes no practical difference.
- **Methodological note.** The baseline evaluates the *test* set after every epoch and plots it. That curve is not used to stop or tune anything, so the final numbers are still an honest test of a fixed recipe. But choosing the number of epochs (or anything else) from it would be tuning on the test set. In Phase 2 such choices must use a validation split taken from the training images.

## 7. Non-maximum suppression (NMS), and why the baseline does not need it

- **What NMS does.** Many detectors propose *many* candidate boxes with scores, for example one per sliding-window position or anchor. Several of them land on the same object. Greedy NMS:
  1. Sort the boxes by score.
  2. Keep the best one.
  3. Delete every remaining box whose IoU with it is ≥ a threshold (often 0.5).
  4. Repeat with the best box that is left.

  The result is one box per object.
- **Worked example** (`inspect_model.py`, threshold 0.5). Candidate boxes, given as centre and size in px with their score:
  - A (20, 20; 14 px) score 0.92
  - B (21, 19; 15 px) score 0.85
  - C (19, 22; 12 px) score 0.60
  - D (45, 44; 18 px) score 0.88
  - E (47, 46; 16 px) score 0.40

  Overlaps: IoU(A, B) = 0.763, IoU(A, C) = 0.635, IoU(B, C) = 0.486, IoU(D, E) = 0.634.

  Steps:
  1. Keep A (best score); delete B and C (IoU with A ≥ 0.5).
  2. Keep D; delete E.

  **Kept: A and D**, one box per object.
- **Why the baseline does not need it.** Every image contains exactly **one** object, and the network outputs exactly **one** box per image. With one candidate there is nothing to suppress. NMS becomes necessary only if the model is changed to propose several boxes, for example to find several objects or to score many windows.

## 8. The first training step, measured (no training performed)

With the baseline's seed and the first mini-batch of 64 training images (17 circles, 26 squares, 21 triangles):

| Quantity | Value |
|---|---|
| Cross-entropy | 1.0902 (blind guess ln 3 = 1.0986) |
| Mean class probabilities | (0.312, 0.361, 0.327): almost uniform |
| Mean predicted box (xc, yc, w, h) | (0.523, 0.473, 0.525, 0.496): a centred box about 33 px wide |
| Mean true box | (0.531, 0.490, 0.286, 0.286) |
| Mean absolute error per coordinate | 10.4, 12.0, 15.3, 13.5 px |
| Box errors larger than β (3.2 px) | 92 %, so smooth-L1 is in its linear part |
| Smooth-L1 / 5 × smooth-L1 | 0.1755 / 0.8774 |
| Total loss | 1.9676 |
| Gradient size on the shared layers: from CE / from 5 × box loss | 0.108 / 0.717, so the box term is **6.7×** larger |

Before training, the raw box outputs are close to 0 (mean 0.017, SD 0.086), so the sigmoid gives about 0.5 for every coordinate.
Training must move the width and height from 0.5 down to about 0.16–0.41. That needs raw values between −1.69 and −0.38, comfortably inside the sigmoid's sensitive range.

## 9. Which hyper-parameters matter

| Hyper-parameter | Baseline | Why it matters |
|---|---|---|
| Epochs | 6 (564 updates) | With seed 0 the test mean IoU still rose in the last epoch (0.823 → 0.838). Across 10 seeds, however, the change from epoch 5 to 6 ranged from −0.017 to +0.040 ([`BASELINE_RESULTS.md`](BASELINE_RESULTS.md) §6). Whether longer training helps must be tested on a *validation* split, not read from the test curve. |
| Learning rate | 0.001 (constant) | Step size; there is no schedule, so the final updates are as large as the first. |
| Box-loss weight | 5 | Balance of "where" vs "what" in the shared features. |
| Smooth-L1 β | 0.05 (3.2 px) | Where the box loss switches from quadratic to linear. PyTorch's default β = 1 would make it purely quadratic for every possible error (all errors < 1). |
| Batch size | 64 | Gradient noise vs number of updates. |
| Architecture | 16-32-64 filters, dense 4096→128 | Capacity and position information. The dense layer is 95.6 % of the parameters. |
| Seed | 0 | Not a hyper-parameter to tune, but it changes results noticeably. Across 10 seeds, the SD is 0.013 for mean IoU and 0.040 for IoU ≥ 0.75 ([`BASELINE_RESULTS.md`](BASELINE_RESULTS.md)). |

---

*Prepared with AI assistance (Claude, Anthropic). Every number comes from `inspect_model.py` or `reproduce_baseline.py` outputs; see [`HANDOFF.md`](../HANDOFF.md) for the contribution statement.*
