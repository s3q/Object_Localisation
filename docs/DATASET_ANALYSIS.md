# Task 1 — Dataset analysis

**Reproduce:** `python analysis.py` (about 11 s on the project PC). It writes every figure and statistic to [`outputs/dataset/`](../outputs/dataset/).
All numbers below are copied from [`dataset_stats.json`](../outputs/dataset/dataset_stats.json) and the CSV files next to it. Nothing is typed in by hand.

**Scope.** Exploration, figures and example selection use the **6,000 training images** only (`make_shapes(6000, seed=0)`).
The 1,000 test images (`make_shapes(1000, seed=1)`) are only *summarised*: size, value ranges, class balance and a distribution check.
No decision in this project is made with the test set.

---

## 1. How the data are generated

`shapes.py` draws every image independently. The order of the random draws is fixed, so the same seed gives the same images on every computer.

| Quantity | Design in `shapes.py` | Observed (training set) |
|---|---|---|
| Class | uniform over {0 circle, 1 square, 2 triangle} | 2003 / 2015 / 1982 |
| Object size *s* | uniform(10, 26) px | mean 18.07 px (design 18.00), SD 4.58 (design 4.62) |
| Centre (x and y) | uniform(*s*/2 + 1, 63 − *s*/2) px, independently | 0.102–0.899 (fraction of side) |
| Background | Gaussian noise, mean 0.15, SD 0.08 per pixel | background pixels 0.157 ± 0.081 |
| Clutter | 3 faint Gaussian blobs, peak 0.15, SD √10 = 3.16 px | — |
| Object brightness | uniform(0.5, 0.8) added to the object's pixels | mean step 0.648 (design 0.65) |
| Clipping | `np.clip(image, 0, 1.2)` | 2.60 % of pixels clipped to 0, 0.0017 % to 1.2 |
| Box label | (*cx*/64, *cy*/64, *s*/64, *s*/64) | w = h for every image |

**Reproducibility checks.**
- Calling `make_shapes` twice with the same seed returns identical arrays.
- The SHA-256 fingerprints of the arrays are stored in `dataset_stats.json`, so another computer can check that it has the same data.
- The first 12 training images equal `make_shapes(12, seed=0)`, because images are drawn one after another.

**Hidden quantities.** To measure contrast and clutter, `analysis.py` *replays* the generator's random draws in the same order. This recovers values that `make_shapes` does not return: the object mask, the brightness step and the blob positions.
Every replayed image was checked to be **bit-identical** to the generator's output (7,000 of 7,000). This is a check, not a second data generator.

## 2. Size, variables, types, units and value ranges

| Variable | Array | dtype | Shape (train) | Kind | Unit | Design range | Observed range (train / test) |
|---|---|---|---|---|---|---|---|
| Image | `X` | float32 | 6000 × 1 × 64 × 64 | continuous | dimensionless intensity (arbitrary units, **not** 0–255, **not** 0–1) | [0, 1.2] | [0, 1.2] / [0, 1.2] |
| Class | `y` | int64 | 6000 | **nominal** categorical | none: 0 circle, 1 square, 2 triangle | {0, 1, 2} | {0, 1, 2} / {0, 1, 2} |
| x-centre | `B[:,0]` | float32 | 6000 | continuous | fraction of the image side (× 64 → pixels) | [0.094, 0.906] | [0.102, 0.899] / [0.112, 0.889] |
| y-centre | `B[:,1]` | float32 | 6000 | continuous | fraction of the side; rows grow downwards | [0.094, 0.906] | [0.103, 0.900] / [0.105, 0.890] |
| Width | `B[:,2]` | float32 | 6000 | continuous | fraction of the side | [0.156, 0.406] | [0.156, 0.406] / [0.157, 0.406] |
| Height | `B[:,3]` | float32 | 6000 | continuous | fraction of the side; **always equal to width** | [0.156, 0.406] | [0.156, 0.406] / [0.157, 0.406] |

The training set has 6,000 images (98.4 MB in memory) and the test set has 1,000 (16.4 MB).
Each image has 4,096 pixels in one channel.
Derived variables used below:
- size *s* = width × 64: 10–26 px;
- box area *s*²: 100–676 px², which is 2.4–16.5 % of the image;
- visible object pixels: 45–676 px.

## 3. Missing values and data integrity

All 13 checks pass on both splits (`integrity_checks` in the JSON):

| Check | Training | Test |
|---|---|---|
| Missing (NaN) or infinite values in `X` and `B`; invalid labels | 0 | 0 |
| Pixel values inside [0, 1.2] | yes | yes |
| **Every ground-truth box lies inside the image** | yes: x_min ≥ 0.0157, x_max ≤ 0.9844 | yes: x_min ≥ 0.0164, x_max ≤ 0.9840 |
| Designed 1-px margin to the border kept | smallest margin 1.000 px | 1.023 px |
| Width = height for every box | max \|w − h\| = 0 | 0 |
| Every object has visible pixels; every object pixel lies inside its box | yes (smallest object: 45 px; 0 violations) | yes |
| Duplicate images within a split / shared between train and test | 0 / 0 | 0 |

There is nothing to impute or clean. The only "processing" in the data is the clipping to [0, 1.2] (Section 5).

## 4. Class balance

![Class balance](../outputs/dataset/fig2_class_balance.png)

| Split | circle | square | triangle | χ² vs equal shares (2 d.o.f.) | p |
|---|---|---|---|---|---|
| Training | 2003 (33.4 %) | 2015 (33.6 %) | 1982 (33.0 %) | 0.28 | 0.87 |
| Test | 339 (33.9 %) | 343 (34.3 %) | 318 (31.8 %) | 1.08 | 0.58 |

The classes are balanced, as the uniform design intends. The largest/smallest ratio is 1.02 in training and 1.08 in test.
Accuracy is therefore a fair summary of classification, and no resampling or class weighting is needed.

## 5. Pixel intensities, contrast and clutter

![Pixel intensities, contrast and mean image](../outputs/dataset/fig6_pixel_intensity.png)

- **Bimodal intensities.**
  - Background pixels (93.5 % of all pixels): mean 0.157, SD 0.081.
  - Object pixels (6.46 %): mean 0.805, SD 0.120.
  - Overall: mean 0.199, median 0.163.
  - The two groups overlap only in their tails (around 0.45–0.5, figure 6a).
- **Clipping.**
  - About 2.60 % of pixels are clipped to exactly 0, because the noise sometimes goes negative. This causes the spike at 0.
  - Only 0.0017 % of pixels reach the 1.2 cap.
  - Clipping slightly changes the noise distribution but removes no information about the object.
- **Contrast.** Local contrast is the mean of the object pixels minus the mean of a 4-px frame around the box.
  - Range 0.476–0.863, median 0.646.
  - It correlates r = 0.988 with the designed brightness step (0.5–0.8). The measured contrast is therefore almost exactly the generator's step.
  - The contrast-to-noise ratio (CNR) is 4.8–11.8 (median 8.0). Even the faintest object is almost 5 noise SDs brighter than its surroundings, and 99 % of objects exceed 5.7.
  - **"Low contrast" in this data set is therefore relative.** No object is truly hard to see.
- **Clutter** blobs peak at 0.15:
  - 1.9 × the noise SD;
  - only 0.3 × the smallest object step;
  - 22.2 % of images have a blob centre inside the object's box;
  - 40.9 % have a blob within 4 px of the box.
  - Two overlapping blobs reach 0.30 at most.
  - Blobs are faint and smooth (SD 3.16 px), so they mainly *blur the outline* of an object they touch rather than imitate an object.
- **Mean image** (figure 6c): the bright central square shows the centre prior of Section 7. Objects never appear in the outer 6 px.

## 6. Object size, box area and aspect ratio

![Size and area distributions](../outputs/dataset/fig3_size_area_distributions.png)

- **Size** *s* follows the designed uniform distribution on 10–26 px (figure 3a): mean 18.07 px, SD 4.58 px, median 18.25 px.
- **Box area** *s*² is right-skewed even though *s* is uniform (figure 3b):
  - mean 347 px² (design 345.3);
  - median 333 px²;
  - range 100–676 px².
  - A uniform size gives more small areas, because area grows with the square of size.
- **Aspect ratio** w/h is exactly 1 for every box. It has zero variance and carries no information.
- **Visible pixels depend on the class** (figure 3c). For the same box:
  - a square fills 100 % of it;
  - a circle fills 78.5 % (π/4);
  - a triangle fills 50.0 %.
  - Mean visible pixels: square 345, circle 272, triangle 175.
  - A triangle is therefore a "smaller" object than a square with the same box. Its centre of mass is also *s*/6 below the box centre, because the apex points up.

## 7. Object positions

![Centre distribution](../outputs/dataset/fig5_centre_distribution.png)

- **Centres are not uniform over the image.** For a given size, the centre is uniform on [*s*/2 + 1, 63 − *s*/2], so it can never be closer than 6 px to the border.
  - Averaging over sizes gives a **flat middle (14–50 px) with linearly sloping edges (6–14 and 50–58 px)**.
  - The observed histograms of x and y match this theoretical shape (figure 5b).
- **Large objects stay near the centre** (figure 5c):
  - The correlation between size and the distance of the centre from the image centre is r = −0.26.
  - The mean distance from the image centre is 0.293 for 10–14 px objects and 0.226 for 22–26 px objects, as a fraction of the side.
- **Border margin** (shortest box-to-border distance): minimum 1.0 px, median 7.5 px.
  - 17.5 % of objects are within 3 px of a border.
  - They are still fully visible: no object is cut off.

## 8. Correlations between box variables

![Correlation heatmap](../outputs/dataset/fig4_box_correlation_heatmap.png)

| Pearson r (training) | x-centre | y-centre | width | height | area | centre offset |
|---|---|---|---|---|---|---|
| x-centre | 1 | 0.015 | −0.011 | −0.011 | −0.010 | 0.004 |
| y-centre | | 1 | 0.010 | 0.010 | 0.009 | −0.019 |
| width | | | 1 | **1.000** | 0.994 | **−0.259** |
| height | | | | 1 | 0.994 | −0.259 |
| area | | | | | 1 | −0.259 |

Spearman rank correlations are in `correlation_spearman.csv`. They are identical in pattern; area vs width is exactly 1.

- **Why width and height are perfectly correlated (r = 1).**
  - The generator writes the *same* random number into both: `B[i] = [cx/64, cy/64, s/64, s/64]`. Every shape is drawn inside an *s* × *s* square: a circle of diameter *s*, a square of side *s*, and a triangle with base *s* and height *s*.
  - Width and height are therefore not two correlated measurements but **one variable stored twice**. The label has only three independent numbers (x-centre, y-centre, *s*), and the aspect ratio is constant.
  - Pearson r for area vs width is 0.994, not 1, only because area = width² is curved. Spearman's rank correlation is exactly 1.
- **Centre and size are uncorrelated** (|r| ≤ 0.02): any position is possible for any size, within the allowed range.
  - The **centre offset** is still negatively related to size (r = −0.26), because big objects must stay away from the border. This is a dependence that the plain x/y correlations do not show, since it is non-linear and symmetric.
- **Why class IDs must not be treated as continuous numbers.**
  - The labels 0/1/2 are *names*. The order (is a square "between" a circle and a triangle?) and the spacing are arbitrary, so a Pearson correlation with the class ID measures the arbitrary numbering, not the data.
  - Renumbering the classes changes the result completely, while the correlation ratio η², the correct measure for a category vs a number, does not change:

| Variable | Pearson r, coding of `shapes.py` (circle 0, square 1, triangle 2) | Pearson r, recoded (triangle 0, circle 1, square 2) | η² (independent of coding) |
|---|---|---|---|
| Fill ratio (visible / box pixels) | −0.56 | **+0.99** | 0.986 |
| Visible object pixels | −0.27 | +0.47 | 0.221 |
| Size, x-centre, y-centre, contrast | all \|r\| < 0.01 | all \|r\| < 0.01 | all ≤ 0.0003 |

  η² confirms that class is independent of size, position and contrast (≤ 0.03 % of their variance) but almost fully determines the fill ratio (98.6 %).
  For the same reason the CNN predicts the class with **three separate scores and cross-entropy** (one score per class), not by regressing a single number 0/1/2.

## 9. Pixelation limits how exactly a box can be read

The labels are continuous (e.g. *s* = 12.63 px), but the object is drawn with whole pixels: a pixel is either inside or outside the shape.
The tightest box made of whole pixels around the drawn shape agrees with the label box at a **mean IoU of 0.934**:

| Group | Mean IoU (label box vs tightest pixel box) |
|---|---|
| 10–14 px objects / 22–26 px objects | 0.908 / 0.953 |
| circle / square / triangle | 0.943 / 0.942 / 0.916 |

An estimator that only sees which pixels are lit cannot know an edge position to better than about ±0.5 px. That error costs more IoU on small objects.
Triangles score lowest because their apex rows contain few or no pixels.
This is not a hard upper limit for the CNN, which can use the whole outline (for example, extrapolate the triangle's sides). But it explains why IoU ≥ 0.75 is demanding for small objects (see Report Question 2).

## 10. Twelve sample images (Report Question 1)

![Twelve sample images](../outputs/dataset/fig1_sample_images.png)

**Selection rule:** `np.random.default_rng(2026).choice(6000, 12, replace=False)`, sorted. This is a fixed-seed random sample of the training set, so it is reproducible and not chosen by eye.
Indices: 158, 478, 1071, 2128, 2190, 2221, 2800, 3834, 3858, 4743, 4985, 5101.
Each panel shows the class, the ground-truth box in the class colour, the box size and centre in pixels, the local contrast and the clutter beside the object.
The values are in [`selected_examples.csv`](../outputs/dataset/selected_examples.csv).

The answer to Question 1 ("which images look hardest?") is in [`REPORT_QUESTIONS.md`](REPORT_QUESTIONS.md#question-1).

## 11. Challenging examples: how they are chosen, and what they do *not* show

![Challenging examples](../outputs/dataset/fig7_challenging_examples.png)

**Selection (training set, no model involved).** Three image properties are computed from the generator's ground truth for each image:

| Indicator | Definition | "Hard" when |
|---|---|---|
| Size | object side *s* in px | small |
| Clutter beside the object | largest clutter-blob intensity in the 4-px frame around the box, excluding the object's own pixels | high: a blob touches or overlaps the outline |
| Local contrast | mean(object pixels) − mean(4-px frame around the box) | low |
| Combined | mean of the three percentile ranks (1.0 = hardest) | high |

Each row of figure 7 shows the four most extreme images on one indicator (ties broken by image index).
- **Smallest:** *s* = 10.0 px.
- **Most clutter:** 0.29–0.30, where two blobs overlap next to the object.
- **Lowest contrast:** 0.476–0.479.
- **Combined:** 10.0–11.3 px objects that also have contrast 0.49–0.51 and clutter ≥ 0.15.

Proportions in the training set:
- 11.6 % of images have *s* < 12 px;
- 17.0 % have contrast < 0.55;
- 46.3 % have clutter beside the object > 0.10.

**A measurement caveat.**
- All four "most clutter" examples and three of the four "lowest contrast" examples are triangles.
- A triangle fills only half of its box, so its frame of background pixels is larger: more chance that a blob falls in it.
- Its contrast is also averaged over fewer pixels, so it is noisier and reaches more extreme values.
- Among the hardest 5 % (300 images) on each indicator, each class still makes up 28–38 % (overall 33 %). The triangle excess is an effect of the extreme tail, not a large bias.

**Visual difficulty is not the same as model failure.**
- **Visual difficulty** is a property of the *image alone*: small, cluttered or faint objects *might* be harder. It is a hypothesis, measured here without any model.
- **Measured model failure** is a property of a *trained model's prediction*: a low IoU or a wrong class. It depends on the model, the training run and the seed, and it can only be found by running the model.
- The two need not agree:
  - a CNN may localise a small but sharp square perfectly;
  - it may fail for reasons no indicator above captures, for example the triangle's centre of mass lying *s*/6 below its box centre, or objects next to the zero-padded border.
- Phase 2 should test these hypotheses by measuring IoU against size, contrast, clutter, class and border margin on a **validation split taken from the training images**, never on the test set. Then a weakness found there can be targeted without leaking test information.

## 12. Training and test sets come from the same distribution

| Two-sample Kolmogorov–Smirnov D (train vs test) | size | x-centre | y-centre | contrast | clutter |
|---|---|---|---|---|---|
| D (critical value at α = 0.05: 0.046) | 0.020 | 0.035 | 0.015 | 0.025 | 0.019 |

All statistics are below the critical value, so there is no evidence of a train/test shift. This is expected: both splits come from the same generator with different seeds.
This is a descriptive check only.

## 13. What this means for the modelling (observations, not yet tested)

These are hypotheses for Phase 2. None of them has been implemented.
- **Localisation is the hard part.** Classes are balanced and shapes are bright (CNR ≥ 4.8), so classification should be easy; the baseline reaches accuracy 1.000.
- **Precision matters most for small objects.** With *s* = 10 px, IoU ≥ 0.75 allows only a 1.4 px shift, and pixelation alone costs about 0.09 IoU (Section 9).
- **The four box outputs are redundant**, because w = h always. The network is not told this, but it should learn it from the labels.
- **Strong position prior.** Centres are confined to a size-dependent window (Section 7), and only 1 px separates the largest objects from the border.

## Limitations

- The difficulty indicators are heuristics computed with the ground-truth box. They describe the image, not the model.
- The data are synthetic: conclusions describe this generator, not real photographs.
- Width and height are identical by construction, so any analysis that treats them as two variables double-counts one.

---

*Prepared with AI assistance (Claude, Anthropic). Every number comes from `analysis.py` outputs; see [`HANDOFF.md`](../HANDOFF.md) for the contribution statement.*
