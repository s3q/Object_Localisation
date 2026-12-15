# Answers to the report questions (Project Brief, Section 5)

Every number below comes from the scripts in this repository:
- [`analysis.py`](../analysis.py) (data set, training images only);
- [`inspect_model.py`](../inspect_model.py) (model, no training);
- the unchanged `baseline.py`, run through [`reproduce_baseline.py`](../reproduce_baseline.py) and [`verify_metrics.py`](../verify_metrics.py).

**Measured baseline** (test set, after 6 epochs): accuracy 1.000, mean IoU 0.8385, IoU ≥ 0.5 0.990, IoU ≥ 0.75 0.868 ([`BASELINE_RESULTS.md`](BASELINE_RESULTS.md)).

---

## Question 1

> *Generate and plot 12 images with their boxes. Which images look hardest (small objects, clutter)?*

![Twelve training images with their ground-truth boxes](../outputs/dataset/fig1_sample_images.png)

**How the 12 images were chosen.** They are a fixed-seed random sample of the training set: `np.random.default_rng(2026).choice(6000, 12, replace=False)`. They are therefore representative and not picked by eye. Each panel shows:
- the class and the ground-truth box (in the class colour);
- the box size and centre in pixels;
- the local contrast and the clutter beside the object.

**How "hard" is measured.** Three properties are computed from the generator's ground truth, without any model ([`DATASET_ANALYSIS.md`](DATASET_ANALYSIS.md) §11):
- **size**: the object side *s*;
- **clutter beside the object**: the brightest clutter-blob value in a 4-px frame around the box;
- **local contrast**: object mean minus the mean of that frame.

The **combined rank** is the mean of the three percentile ranks within the 6000 training images (1.0 = hardest).

| Image | Class | Size (px) | Visible pixels | Contrast | Clutter beside | Border margin (px) | Combined rank |
|---|---|---|---|---|---|---|---|
| #2221 | circle | 12.6 | 122 | 0.50 | 0.00 | 14.1 | 0.69 |
| #158 | square | 10.9 | 110 | 0.60 | 0.06 | 23.5 | 0.68 |
| #2190 | triangle | 22.5 | 242 | 0.57 | 0.15 | 1.3 | 0.59 |
| #5101 | square | 20.6 | 441 | 0.57 | 0.02 | 4.8 | 0.48 |
| #4743 | square | 23.8 | 552 | 0.57 | 0.10 | 1.4 | 0.48 |
| #2800 | triangle | 24.3 | 288 | 0.50 | 0.01 | 8.5 | 0.46 |
| #2128 | triangle | 13.4 | 91 | 0.63 | 0.00 | 1.2 | 0.45 |
| #3834 | circle | 19.1 | 287 | 0.71 | 0.13 | 1.8 | 0.45 |
| #4985 | circle | 24.3 | 462 | 0.64 | 0.11 | 9.6 | 0.40 |
| #1071 | triangle | 20.4 | 200 | 0.57 | 0.00 | 4.4 | 0.38 |
| #478 | triangle | 12.7 | 78 | 0.77 | 0.00 | 7.7 | 0.32 |
| #3858 | circle | 19.4 | 295 | 0.77 | 0.00 | 1.3 | 0.19 |

*Visible pixels* is the number of pixels drawn as the object. *Border margin* is the shortest distance from the box to the image edge.

**Answer: which images look hardest.**
1. **Small objects: #158, #2221, #478, #2128.**
   - #158 is a 10.9-px square, the smallest object in the sample.
   - #2221 is a 12.6-px circle that also has the lowest contrast in the sample. These two are the hardest by the combined rank.
   - The small triangles #478 (12.7 px) and #2128 (13.4 px) have the fewest visible pixels of all, 78 and 91, because a triangle fills only half of its box and its tip is only one or two pixels wide. #2128 also sits 1.2 px from the bottom edge.
   - **Why size matters** (numbers from Question 2):
     - For a 10-px object, IoU ≥ 0.75 tolerates a shift of only 1.4 px; for a 26-px object it tolerates 3.7 px.
     - Pixelation alone costs more IoU on small objects: the tightest whole-pixel box agrees with the label at mean IoU 0.908 for 10–14 px objects and 0.953 for 22–26 px objects.
2. **Clutter: #2190, #3834, #4743 and #4985.**
   - In **#2190**, **#3834** and **#4743**, a clutter-blob centre lies inside the object's box.
     - #2190 is a 22.5-px triangle with the highest clutter in the sample (0.15). It is also only 1.3 px from the bottom edge.
     - #3834 has clutter 0.13 and #4743 has 0.10.
   - **#4985** has clutter 0.11 from a blob 6.7 px away.
   - The blobs are faint: their peak of 0.15 is about 0.3 × the smallest object brightness step. They blur part of the outline rather than create a second object.
3. **Low contrast: #2221 and #2800** (0.50, against 0.77 for the clearest objects in the sample).
   - Even these have a contrast-to-noise ratio of 6.9 and 6.4, so they are clearly visible.
   - In this data set "low contrast" is relative (all 12 images: CNR 6.4–10.1).
4. **Easiest: #3858**, a 19.4-px circle with contrast 0.77 and no clutter nearby.

**Caveats.**
- These are *visual* difficulty indicators computed from the ground truth, not measured model failures. Whether the CNN really struggles on such images must be measured on a validation split in Phase 2 ([`DATASET_ANALYSIS.md`](DATASET_ANALYSIS.md) §11).
- Four objects lie within 1.4 px of an image edge (#2128, #3858, #2190, #4743). Whether edges hurt the CNN, for example because of the zero padding of the convolutions, is a hypothesis, not a finding.
- The most extreme cases in the whole training set are shown in [figure 7](../outputs/dataset/fig7_challenging_examples.png). They are objects of 10.0 px, clutter of 0.29–0.30 next to the object, and contrast of 0.48.

---

## Question 2

> *Explain IoU and why a box is counted as a hit when IoU ≥ 0.5. Why is IoU ≥ 0.75 a stricter test?*

**Definition.** For a predicted box P and the true box T:

  IoU(P, T) = area(P ∩ T) / area(P ∪ T) = I / (area(P) + area(T) − I),  where I is the overlap area.

- IoU is 1 for a perfect box and 0 when the boxes do not overlap.
- It judges position and size errors together, in one number.
- It measures *relative* overlap, so the same pixel error costs more on a small object than on a large one.
- `shapes.iou` converts (x-centre, y-centre, w, h) into corners, clips negative overlaps to 0 and divides.

**Worked example** (checked by `inspect_model.py`; normalised values × 64 = pixels):

| Box | x-centre | y-centre | width | height | left – right | top – bottom |
|---|---|---|---|---|---|---|
| Truth (0.50, 0.50, 0.25, 0.25) | 32.00 | 32.00 | 16.00 | 16.00 | 24.00 – 40.00 | 24.00 – 40.00 |
| Prediction (0.52, 0.49, 0.27, 0.23) | 33.28 | 31.36 | 17.28 | 14.72 | 24.64 – 41.92 | 24.00 – 38.72 |

1. **Overlap width** = min(40.00, 41.92) − max(24.00, 24.64) = 15.36 px. **Overlap height** = min(40.00, 38.72) − max(24.00, 24.00) = 14.72 px.
2. **I** = 15.36 × 14.72 = 226.10 px².
3. **Union** = 256.00 + 254.36 − 226.10 = 284.26 px².
4. **IoU** = 226.10 / 284.26 = **0.795**.

Every coordinate is off by only 0.6–1.3 px. The prediction passes 0.75, but already loses about a fifth of the IoU.

**Two simple formulas** for an *s* × *s* box:
- **Same size, shifted by *d* along one axis.**
  - I = *s*(*s* − *d*) and union = *s*(*s* + *d*), so IoU = (*s* − *d*)/(*s* + *d*).
  - IoU ≥ *t* exactly when *d* ≤ *s*(1 − *t*)/(1 + *t*).
  - That gives **d ≤ s/3 for t = 0.5** and **d ≤ s/7 for t = 0.75**.
- **Same centre, predicted size *r*·*s*.**
  - IoU = *r*² if *r* < 1 and 1/*r*² if *r* > 1.
  - So IoU ≥ *t* exactly when √*t* ≤ *r* ≤ 1/√*t*.
  - That gives **0.71–1.41 for t = 0.5** and **0.87–1.15 for t = 0.75**.

| Object size *s* | Largest shift for IoU ≥ 0.5 | for IoU ≥ 0.75 | for IoU ≥ 0.9 |
|---|---|---|---|
| 10 px | 3.33 px | 1.43 px | 0.53 px |
| 18 px | 6.00 px | 2.57 px | 0.95 px |
| 26 px | 8.67 px | 3.71 px | 1.37 px |

![IoU against shift and size error](../outputs/model/iou_tolerance.png)

**Why IoU ≥ 0.5 counts as a hit.**
- **The common part dominates.** At IoU = 0.5 the overlap equals everything that is *not* shared: I = U − I. Above it, more than half of the area covered by either box is common to both, so the box is clearly on the right object, even if it is not precise.
- **It tolerates imprecision.** It allows a shift of a third of the object size, or a size error of about ±40 %. That tolerates the ambiguity of where an object "ends" and imperfect labels.
- **It makes matching unambiguous.** A box with IoU > 0.5 can match at most one of several non-overlapping objects. If it matched two (T₁ and T₂), each overlap would exceed half of the box's own area (I > 0.5·U ≥ 0.5·area(P)), and the two overlaps together would exceed the box, which is impossible.
- **It is the standard convention.** It is the rule of the PASCAL VOC benchmark (Everingham et al., 2010), so results are comparable with the literature. The threshold is a convention: a deliberately lenient "found it" test.

**Why IoU ≥ 0.75 is stricter.**
- **The allowed error shrinks.**
  - The allowed shift falls from *s*/3 to *s*/7, 2.3 times smaller.
  - The allowed size ratio narrows from 0.71–1.41 to 0.87–1.15.
- **Errors add up.** A 2-px error in *both* x and y on an 18-px object gives IoU 0.653: a hit at 0.5 but a miss at 0.75.
- **It is hardest for small objects.** It allows 1.43 px for a 10-px object but 3.71 px for a 26-px one. Pixelation (about ±0.5 px per edge) already uses a large part of that budget ([`DATASET_ANALYSIS.md`](DATASET_ANALYSIS.md) §9).
- **It separates good from very good localisation.**
  - On the baseline, 99.0 % of the test boxes are hits at 0.5, but only 86.8 % pass 0.75.
  - Across 10 seeds the share at 0.5 hardly moves (SD 0.0036), while the share at 0.75 varies 11 times more (SD 0.040).
  - This is why the brief uses mean IoU and IoU ≥ 0.75 as the main metrics. COCO-style evaluation (Lin et al., 2014) averages over thresholds from 0.5 to 0.95 for the same reason.

---

## Question 3

> *Why is the box output passed through a sigmoid? Why is the box loss multiplied by 5?*

**The sigmoid** σ(z) = 1/(1 + e^(−z)) maps any real number into (0, 1).
1. **It gives the same range as the labels.**
   - All box labels are divided by 64, so they are fractions: in the training set, centres are 0.102–0.899 and sizes 0.156–0.406.
   - With the sigmoid, every prediction is a valid fraction of the image. A plain linear output could be anything, for example a centre outside the image.
2. **Width and height stay positive.** A raw linear output can be negative, and then the IoU formula breaks:
   - Take the prediction (0.5, 0.5, −0.25, 0.25) against the truth (0.5, 0.5, 0.25, 0.25).
   - The overlap is 0, and the "area" of the prediction is −0.0625. This cancels the true area of +0.0625.
   - The union is therefore 0, and `iou` returns 0/0 = **NaN** (`inspect_model.py`).
3. **It gives a sensible start.**
   - At initialisation the raw outputs are close to 0 (mean 0.017, SD 0.086), so σ gives about 0.5.
   - The first guess is therefore a 32-px box in the middle of the image. The measured mean on the first batch is (0.52, 0.47, 0.53, 0.50).
4. **It does not saturate in the range needed.**
   - The extreme targets need raw values of only ±2.27 for the centres (design limits 0.094 and 0.906) and −1.69 to −0.38 for the sizes (0.156–0.406).
   - There the slope σ′(z) = σ(z)(1 − σ(z)) is between 0.094 × 0.906 = 0.085 and 0.25, so gradients still flow.
   - The cost is that near the image edges the slope is about a third of its value at the centre, so the box head needs larger raw changes there.

**The factor 5** in `loss = cross_entropy + 5 × smooth_L1`:
1. **It sets the balance between the two tasks.**
   - Both heads share the body, so a shared weight *w* receives the sum ∂CE/∂*w* + 5·∂smooth-L1/∂*w*.
   - The factor decides how strongly the shared features are shaped by "where" rather than "what".
2. **The box loss is numerically small.**
   - Coordinates are fractions of the image, and smooth-L1 is averaged over the 4 coordinates.
   - A box that is off by 1 px in every coordinate gives smooth-L1 = 0.00244 (×5 = 0.0122).
   - By comparison, a classifier that is only 90 % sure of the right class still has CE = −ln 0.9 = 0.105.
   - Averaging over 4 coordinates means that 5 × the mean equals 1.25 × the per-image sum over the 4 coordinates.
3. **Localisation is the harder task.** Accuracy reaches 0.986 after 2 epochs, while mean IoU climbs from 0.565 to 0.838 over all six epochs. Weighting the box loss more steers the shared features towards precise localisation.
4. **Measured at the first training step.**
   - The loss terms are of similar size: CE 1.090 against 5 × smooth-L1 = 0.877.
   - On the shared layers, the gradient from the weighted box loss is 0.717 against 0.108 from CE, a ratio of **6.7 : 1**.
   - Without the factor, the box gradient would be 0.717/5 = 0.143, a ratio of only about 1.3 : 1.
5. **What the factor does *not* do.**
   - Adam divides each parameter's step by the running size of that parameter's own gradient.
   - The box-head weights receive only the box loss, so multiplying their gradient by 5 leaves their steps almost unchanged.
   - The factor therefore acts only in the shared layers, where it changes the *mix* of the two tasks' gradients.
6. **It is a hand-chosen hyper-parameter.** Nothing in the data dictates the value 5. Tuning it is one of the brief's enhancement ideas, and it must be tuned on validation data in Phase 2, never on the test set.

---

## Question 4

> *Explain smooth-L1 loss and why it is preferred to mean squared error for boxes.*

**Definition.** For one box coordinate with error *e* = prediction − target (as a fraction of the image side):

  smooth-L1_β(e) = 0.5·e²/β  if |e| < β,  and  |e| − 0.5·β  otherwise.

- Its gradient is e/β inside the band and ±1 outside it.
- At |e| = β both pieces have the same value (0.5β) and the same slope (1), hence "smooth".
- With the baseline's β = 0.05, the switch happens at 0.05 × 64 = **3.2 px**.
- PyTorch averages the loss over all 64 × 4 coordinates of a batch.

**Mean squared error** for the same coordinate is e², with gradient 2e.

| Error (px) | Error (fraction of side) | Smooth-L1, β = 0.05 | Its gradient | MSE | Its gradient | Smooth-L1, β = 1 (PyTorch default) |
|---|---|---|---|---|---|---|
| 0.5 | 0.00781 | 0.000610 | 0.156 | 0.0000610 | 0.0156 | 0.0000305 |
| 1 | 0.0156 | 0.00244 | 0.313 | 0.000244 | 0.0313 | 0.000122 |
| 2 | 0.0313 | 0.00977 | 0.625 | 0.000977 | 0.0625 | 0.000488 |
| 3.2 | 0.0500 | 0.0250 | 1 | 0.00250 | 0.100 | 0.00125 |
| 5 | 0.0781 | 0.0531 | 1 | 0.00610 | 0.156 | 0.00305 |
| 10 | 0.156 | 0.131 | 1 | 0.0244 | 0.313 | 0.0122 |
| 20 | 0.313 | 0.288 | 1 | 0.0977 | 0.625 | 0.0488 |
| 32 | 0.500 | 0.475 | 1 | 0.250 | 1.00 | 0.125 |

![Smooth-L1 and MSE: loss and gradient](../outputs/model/smooth_l1_vs_mse.png)

**Why it is preferred to MSE for boxes.**
1. **Large errors do not dominate.**
   - The gradient of MSE grows with the error: a 20-px error pulls 0.625, which is 20 times the pull of a 1-px error (0.031).
   - With smooth-L1, every error above 3.2 px pulls with the same strength, 1.
   - Early in training, when 92 % of the first batch's coordinate errors exceed β, and on confusing images, the update is therefore not hijacked by the few worst boxes.
   - This is the reason given in Fast R-CNN (Girshick, 2015), which introduced the loss: it is less sensitive to outliers than squared error and avoids exploding gradients.
2. **Small errors still get a strong push, with this β.**
   - Coordinates are fractions, so every error is below 1 and MSE becomes tiny near the target: at 1 px its gradient is only 0.031.
   - Below β, smooth-L1 = 0.5·e²/0.05 = 10·e². That is 10 times the MSE, with a 10 times larger gradient (0.313 at 1 px).
   - It keeps pulling boxes towards pixel precision, which IoU ≥ 0.75 needs (1.4 px for a 10-px object).
3. **It behaves better than plain L1 near zero.**
   - L1 = |e| has gradient ±1 even for a 0.1-px error, so the steps do not shrink as the box gets close, and the prediction can jitter around the target.
   - In smooth-L1's quadratic part the gradient fades smoothly to 0.
4. **The value of β matters.**
   - PyTorch's default β = 1 would be quadratic for every possible error here, because all errors are below 1. Smooth-L1 would then be just 0.5·e², half the MSE (0.000122 at 1 px).
   - The baseline's β = 0.05 is what makes the loss behave as described above.

**Limitation.**
- Neither smooth-L1 nor MSE is IoU. Both score the 4 coordinates independently and in absolute units, so a 1-px error costs the same on a 10-px and on a 26-px object, whereas IoU punishes it more on the small one.
- IoU-based losses (GIoU, Rezatofighi et al., 2019; DIoU, Zheng et al., 2020) address this. They are a candidate for Phase 2 and have not been tested here.

---

## Question 5

> *Trace the tensor shapes through the network for one batch (64 × 1 × 64 × 64 → ...).*

Traced with the first real training batch by `inspect_model.py`. Every shape is checked by an assertion against the formulas below ([`shape_trace.csv`](../outputs/model/shape_trace.csv)).
- **Convolution** 3 × 3, padding 1, stride 1: H_out = (H_in + 2·1 − 3)/1 + 1 = H_in. The number of channels becomes the number of filters.
- **Max pooling** 2 × 2, stride 2: H_out = ⌊(H_in − 2)/2⌋ + 1 = H_in / 2.
- **Flatten**: channels × height × width = 64 × 8 × 8 = 4096.

```
input                  64 × 1  × 64 × 64     a batch of 64 grey images
Conv2d 1→16, 3×3       64 × 16 × 64 × 64     padding 1 keeps 64 × 64
ReLU                   64 × 16 × 64 × 64
MaxPool 2×2            64 × 16 × 32 × 32
Conv2d 16→32, 3×3      64 × 32 × 32 × 32
ReLU                   64 × 32 × 32 × 32
MaxPool 2×2            64 × 32 × 16 × 16
Conv2d 32→64, 3×3      64 × 64 × 16 × 16
ReLU                   64 × 64 × 16 × 16
MaxPool 2×2            64 × 64 × 8  × 8
Flatten                64 × 4096             64 · 8 · 8 = 4096
Linear 4096→128        64 × 128
ReLU                   64 × 128              the shared features h
 ├─ class head Linear 128→3    64 × 3        logits → cross_entropy with the labels (64,)   → one number
 └─ box head   Linear 128→4    64 × 4        → sigmoid → 64 × 4 → smooth_l1 with the boxes (64 × 4) → one number
total loss = CE + 5 × smooth-L1              a single number (0-dimensional tensor)
```

- The **first dimension** is always the batch. The 64 images are processed in parallel and never mix.
- The **last batch** of each epoch has 48 images (6000 = 93 × 64 + 48), so its first dimension is 48.
- **At test time**, `baseline.py` sends all 1000 test images through at once: 1000 × 1 × 64 × 64 → 1000 × 3 and 1000 × 4.
- **The shapes explain the parameter count.** The dense layer joins 4096 inputs to 128 outputs: 4096 × 128 + 128 = 524,416 parameters, 95.6 % of the 548,615 total.
- The full table, with parameters, multiply-adds and receptive fields, is in [`MODEL_UNDERSTANDING.md`](MODEL_UNDERSTANDING.md#4-tensor-shapes-for-one-batch-of-64-images-verified) §4–5.

---

## References

- Everingham, M., Van Gool, L., Williams, C. K. I., Winn, J., & Zisserman, A. (2010). The PASCAL Visual Object Classes (VOC) Challenge. *International Journal of Computer Vision*, 88(2), 303–338.
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common Objects in Context. *ECCV 2014*.
- Girshick, R. (2015). Fast R-CNN. *ICCV 2015*.
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
- Rezatofighi, H., et al. (2019). Generalized Intersection over Union: A Metric and a Loss for Bounding Box Regression. *CVPR 2019*.
- Zheng, Z., et al. (2020). Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. *AAAI 2020*.

*Prepared with AI assistance (Claude, Anthropic). The team must check these answers and be able to explain them in its own words; see [`HANDOFF.md`](../HANDOFF.md).*
