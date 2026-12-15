# Phase 2 — Individual enhancements (Task 4, part 1)

**Status (15 Dec 2026).** Complete: 16 trained configurations plus 2 derived ones; 60 development runs; every decision made on validation data only. The test set is still locked: `shapevision/data.py` refuses to load it until the decisions of all phases are frozen.

```
python -m unittest discover -s tests                         # 18 correctness tests, ~8 s
modal run modal_train.py --configs phase2 --seeds 0,1,2      # 48 development runs in parallel (~3 min)
modal run modal_train.py --configs p2_baseline,p2_epochs30,p2_boxw10,p2_boxw20,p2_giou,p2_hflip --seeds 3,4
python phase2_report.py                                      # tables and figures -> outputs/phase2/
```
Every run can also be executed locally, for example `python run_experiments.py p2_giou --seeds 0 1 2`.

---

## 1. Set-up

| Item | Setting |
|---|---|
| Data | The 6000 training images of `baseline.py` (`make_shapes(6000, seed=0)`), split once into 5000 *dev-train* images and 1000 *validation* images. The split is stratified by class (334 / 336 / 330 circles / squares / triangles), with split seed 4216. The indices are saved in `outputs/experiments/split_indices.json`. |
| Controlled baseline | The `baseline.py` recipe re-implemented in `shapevision/` (Section 2). |
| Seeds | PyTorch seeds 0, 1, 2. Comparisons that were inconclusive were re-run with seeds 3 and 4, for both the configuration and its reference. |
| Hardware | Modal CPU containers: 4 physical cores and 8 threads each, up to 16 in parallel; PyTorch 2.15.0 and NumPy 2.5.5. |
| Data check | Every container regenerated the data and checked its SHA-256 fingerprint against the local PC before training. |
| Metrics | The four metrics of `baseline.py`, computed with `shapes.iou` in float32 on the validation images: class accuracy, mean IoU, IoU ≥ 0.5 and IoU ≥ 0.75. |
| Decision rule | Fixed in [DEVELOPMENT_PLAN.md](../DEVELOPMENT_PLAN.md) before the first run (see below). |

**Decision rule.** Δ is the difference in mean validation mean IoU (configuration − reference, same seeds), and SE is its standard error.

| Outcome | Condition |
|---|---|
| **Keep** | Δ > 2 SE, and accuracy falls by at most 0.5 percentage points. |
| **Inconclusive** | 0 < Δ ≤ 2 SE. Re-run on 5 seeds; if still inconclusive, the result is "no clear benefit". Free post-processing is the exception and is kept. |
| **Reject** | Δ ≤ 0, or the accuracy guard fails. |

**Why CPU containers and not a GPU.**
- The smoke test on a T4 GPU was refused by Modal: "Please add a payment method to use T4 GPU functions".
- `modal_train.py` therefore runs in CPU containers by default. These networks are small, so a 6-epoch run takes about 20 s of training in a container.
- `--gpu T4` works as soon as the workspace has a payment method.

**Why the controlled baseline can be trusted.** `tests/test_training.py` trains the default configuration and an exact copy of the `baseline.py` loop with the same seed. After two epochs, every weight is **bit-identical**.

---

## 2. What the controlled baseline gets wrong (failure analysis)

On validation (5 seeds), the controlled baseline reaches:
- accuracy 0.998 ± 0.001;
- mean IoU 0.807 ± 0.016;
- IoU ≥ 0.75 0.770 ± 0.071.

These are a little lower than the test scores of Phase 1 because the model sees 5000 training images instead of 6000.

**Rank correlation between image properties and IoU.** This uses the per-image IoU of the baseline, averaged over 5 seeds, against the image properties measured in Phase 1 (`outputs/phase2/baseline_failure_correlates.csv`).

| Property | Spearman ρ with IoU |
|---|---|
| Object size | **+0.67** |
| Label vs whole-pixel box agreement | +0.41 |
| Distance to the nearest clutter blob | −0.20 |
| Clutter near the object | +0.16 |
| Contrast / contrast-to-noise ratio | −0.13 / −0.12 |
| Distance to the image border | −0.00 |

**Mean IoU by object size** (validation, all seeds; `phase2_breakdown.csv`):

| Size | Baseline | 30 epochs | GIoU | Soft-argmax |
|---|---|---|---|---|
| 10–14 px | 0.733 | 0.822 | 0.790 | 0.811 |
| 14–18 px | 0.801 | 0.872 | 0.832 | 0.863 |
| 18–22 px | 0.840 | 0.895 | 0.863 | 0.873 |
| 22–26 px | 0.852 | 0.903 | 0.881 | 0.877 |

**Findings.**
1. **Size is the dominant factor.** A fixed error of one pixel costs far more IoU on a 10-px box than on a 26-px box (Phase 1, Question 2). Contrast, clutter and border distance have little or no effect.
   - The pre-registered rule therefore does **not** add noise or contrast augmentation: there are no contrast-related failures to target.
2. **The worst predictions are small triangles near the bottom edge** ([worst predictions](../outputs/phase2/fig_p2_worst_p2_baseline.png)). The predicted boxes are shifted, and the worst one does not overlap the object at all.
3. **The information is in the image; the CNN does not use it precisely.**
   - A *non-learned reference* finds the box with a simple pipeline: threshold the image, keep the largest bright region, take its whole-pixel bounding box. The threshold (0.50) was chosen on 1000 dev-train images.
   - On validation it reaches **mean IoU 0.933 and IoU ≥ 0.75 of 100 %**.
   - So the baseline's weakness is coordinate *regression*, not detection. The 0.90 target of Phase 3 is realistic.
   - The reference is used only as a diagnostic. It is not an enhancement and is not part of any model.

---

## 3. Results

Validation mean ± SD over the seeds. The last column is training time on a 4-core Modal CPU container. Generated in [outputs/phase2/phase2_comparison.md](../outputs/phase2/phase2_comparison.md).

| ID | Change (one per row) | Ref. | Seeds | Accuracy | Mean IoU | IoU ≥ 0.75 | Δ mean IoU ± 2 SE | Decision | Params | Train s |
|---|---|---|---|---|---|---|---|---|---|---|
| `p2_baseline` | — (baseline recipe) | — | 5 | 0.9984 ± 0.0013 | 0.8066 ± 0.0160 | 0.770 ± 0.071 | — | reference | 548,615 | 21.5 |
| `p2_epochs30` | 30 epochs instead of 6 | baseline | 5 | 0.9994 ± 0.0005 | **0.8727** ± 0.0091 | **0.951** ± 0.014 | **+0.0661 ± 0.0165** | **keep** | 548,615 | 91.4 |
| `p2_earlystop` | best validation epoch of `p2_epochs30` | epochs30 | 5 | 0.9992 ± 0.0004 | 0.8850 ± 0.0031 | 0.962 ± 0.004 | +0.0123 ± 0.0086 | keep* | 548,615 | (same runs) |
| `p2_cosine` | cosine learning-rate decay (6 epochs) | baseline | 3 | 0.9943 ± 0.0057 | 0.8072 ± 0.0100 | 0.794 ± 0.041 | −0.0022 ± 0.0276 | reject | 548,615 | 18.1 |
| `p2_adamw` | AdamW, weight decay 0.05 (30 epochs) | epochs30 | 3 | 1.0000 ± 0.0000 | 0.8731 ± 0.0267 | 0.945 ± 0.038 | −0.0017 ± 0.0335 | reject | 548,615 | 86.4 |
| `p2_boxw1` | box-loss weight 1 | baseline | 3 | 0.9967 ± 0.0049 | 0.7471 ± 0.0128 | 0.572 ± 0.054 | −0.0623 ± 0.0291 | reject | 548,615 | 19.2 |
| `p2_boxw2` | box-loss weight 2 | baseline | 3 | 0.9993 ± 0.0006 | 0.7870 ± 0.0298 | 0.710 ± 0.113 | −0.0224 ± 0.0425 | reject | 548,615 | 17.8 |
| `p2_boxw10` | box-loss weight 10 | baseline | 5 | 0.9984 ± 0.0021 | 0.8212 ± 0.0187 | 0.820 ± 0.060 | +0.0146 ± 0.0220 | no clear benefit | 548,615 | 19.9 |
| `p2_boxw20` | box-loss weight 20 | baseline | 5 | 0.9976 ± 0.0013 | 0.8255 ± 0.0204 | 0.833 ± 0.066 | +0.0189 ± 0.0232 | no clear benefit | 548,615 | 20.1 |
| `p2_giou` | GIoU loss (weight 2) instead of smooth-L1 | baseline | 5 | 0.9966 ± 0.0049 | **0.8417** ± 0.0187 | **0.888** ± 0.045 | **+0.0351 ± 0.0220** | **keep** | 548,615 | 15.3 |
| `p2_diou` | DIoU loss (weight 2) instead of smooth-L1 | baseline | 3 | 0.9907 ± 0.0137 | 0.8408 ± 0.0094 | 0.888 ± 0.017 | +0.0314 ± 0.0274 | reject (accuracy) | 548,615 | 21.1 |
| `p2_sl1_giou` | smooth-L1 (5) + GIoU (2) | baseline | 3 | 0.9903 ± 0.0058 | 0.8544 ± 0.0189 | 0.921 ± 0.043 | +0.0450 ± 0.0333 | reject (accuracy) | 548,615 | 15.4 |
| `p2_bn` | BatchNorm after every convolution | baseline | 3 | 0.9657 ± 0.0586 | 0.6524 ± 0.1054 | 0.290 ± 0.270 | −0.1570 ± 0.1243 | reject (accuracy) | 548,727 | 38.8 |
| `p2_coordconv` | CoordConv (x, y input channels) | baseline | 3 | 0.9983 ± 0.0006 | 0.7735 ± 0.0282 | 0.654 ± 0.106 | −0.0359 ± 0.0411 | reject | 548,903 | 15.0 |
| `p2_softargmax` | soft-argmax centre head | baseline | 3 | 0.9980 ± 0.0010 | **0.8554** ± 0.0108 | **0.930** ± 0.018 | **+0.0460 ± 0.0280** | **keep** | 548,422 | 17.6 |
| `p2_hflip` | horizontal flips | baseline | 5 | 0.9980 ± 0.0019 | 0.8111 ± 0.0068 | 0.787 ± 0.022 | +0.0045 ± 0.0156 | no clear benefit | 548,615 | 19.2 |
| `p2_hvflip` | horizontal + vertical flips | baseline | 3 | 0.9693 ± 0.0419 | 0.7919 ± 0.0041 | 0.728 ± 0.017 | −0.0175 ± 0.0255 | reject (accuracy) | 548,615 | 18.9 |
| `p2_square` | w = h = mean(ŵ, ĥ) (post-processing) | baseline | 5 | 0.9984 ± 0.0013 | 0.8083 ± 0.0157 | 0.772 ± 0.071 | +0.0017 ± 0.0201 | keep (free) | 548,615 | (same runs) |

\* **Early stopping is optimistic by construction.** The same validation set chooses the epoch and scores it. See Section 4.1.

When a configuration has 3 seeds, Δ is computed against the baseline's seeds 0–2. IoU ≥ 0.5 is in the full table.

![Effects](../outputs/phase2/fig_p2_effects.png)

**Figure 1.** Effect of each single change on validation mean IoU and IoU ≥ 0.75. Filled dots are kept changes; bars show ± 2 SE.

---

## 4. Each enhancement: hypothesis, result, explanation, decision

### 4.1 Training

| Change | Hypothesis | Result and explanation | Decision |
|---|---|---|---|
| **30 epochs** | The baseline is undertrained: the best Phase 1 epoch was 5–6 of 6. | **+0.066 mean IoU** (z = 8.0) and **+0.18 IoU ≥ 0.75**. The largest single gain. Validation IoU keeps rising slowly to epoch 30 ([long training](../outputs/phase2/fig_p2_long_training.png)). Training box loss keeps falling while validation box loss levels off after about 20 epochs, which is mild overfitting. Validation IoU fluctuates by about ±0.02 from epoch to epoch at the constant learning rate. | **Keep** |
| **Early stopping** | Choosing the best validation epoch avoids late overfitting. | +0.012 against the last epoch (z = 2.8); best epochs 26–30 (median 28). Most of this is **selection bias**: with ±0.02 epoch-to-epoch noise, the maximum of several noisy epochs is optimistic on the set that chose it. When retraining on all 6000 images there is no validation set, so the gain cannot be realised there. The predetermined substitute is a fixed **28 epochs**. | Kept for the record. The final models use a schedule instead (Phase 3). |
| **Cosine decay** (6 epochs) | Smaller final steps reduce end-of-training noise. | −0.002 (no effect). Accuracy fell to 0.994: within 6 epochs the decay shrinks the steps before classification has converged (epoch-3 accuracy 0.967 against 0.991, seeds 0–2). | Reject at 6 epochs. The noise it targets only appears in long training, so it is re-tested on the 30-epoch schedule in Phase 3. |
| **AdamW** (wd 0.05, 30 epochs) | Regularise the 524k-weight dense layer. | −0.002 (no effect). The training/validation gap at 30 epochs is small, so there is little overfitting to remove. | Reject |

### 4.2 Loss

| Change | Hypothesis | Result and explanation | Decision |
|---|---|---|---|
| **Box-loss weight** 1 / 2 / 10 / 20 | The hand-chosen 5 sets how much the shared layers serve the box head. | Monotonic: 0.747 / 0.787 / **0.807** (5) / 0.821 / 0.826. A lower weight is clearly worse. A higher weight helps a little, but within noise on 5 seeds (z = 1.3 and 1.6). | Weights 1 and 2 rejected; 10 and 20 show no clear benefit |
| **GIoU** (replaces smooth-L1) | Optimise IoU directly. IoU is scale-invariant, so small boxes count as much as large ones. | **+0.035** (z = 3.2) and **+0.12 IoU ≥ 0.75**, with gains at every size, largest on small objects (0.733 → 0.790 at 10–14 px). | **Keep** |
| **DIoU** | Add a centre-distance penalty: centre errors dominate. | +0.031 IoU, but accuracy fell by 0.7 points (0.991). | Reject (accuracy guard) |
| **Smooth-L1 + GIoU** (DETR weights) | Combine fine L1 gradients with IoU alignment. | The best loss for IoU (**+0.045**, 0.921 IoU ≥ 0.75), but accuracy fell by 0.8 points (0.990). | Reject (accuracy guard) |

**Why DIoU and smooth-L1 + GIoU lost accuracy.**
- At 6 epochs, classification is still converging: the baseline's accuracy is 0.53 after epoch 1 and 0.99 only after epoch 3.
- Adding a second box term increases the box share of the gradient in the shared layers, which slows classification.
- So the accuracy failure is tied to the 6-epoch budget. Phase 3 re-tests smooth-L1 + GIoU on the 30-epoch schedule, where accuracy converges. This is a documented expansion, permitted by the plan, because an IoU loss clearly helped.

### 4.3 Architecture

| Change | Hypothesis | Result and explanation | Decision |
|---|---|---|---|
| **BatchNorm** | Better-conditioned, faster optimisation. | **−0.157**, with unstable validation: accuracy fell to 0.84 at epoch 4, and the final IoU ranged 0.54–0.75 across seeds. Training losses fall normally, but the *validation* losses jump from epoch to epoch (classification loss 2.67 → 0.03 → 0.04 → 0.40 …, mean of seeds 0–2). | Reject |
| **CoordConv** | Explicit coordinates make position directly available. | **−0.036**, caused by slower early learning: accuracy 0.46 / 0.54 / 0.77 in epochs 1–3, against 0.53 / 0.85 / 0.99 for the baseline (seeds 0–2). | Reject |
| **Soft-argmax centre** | Translation-equivariant, sub-pixel centre estimate. | **+0.046** (z = 3.3) and **+0.15 IoU ≥ 0.75**, with **193 fewer parameters**. Better than the baseline at every epoch from epoch 3 on. | **Keep** |

**Why BatchNorm failed.** The training/validation mismatch is the signature of BatchNorm's two modes.
- In training it normalises with the statistics of the current batch. In evaluation it uses running averages.
- At a constant learning rate of 0.001 the weights change quickly, so the running averages lag behind the current network.
- Batch statistics also add noise to the features that the box head must turn into sub-pixel coordinates.
- Re-testing BatchNorm makes sense only with a decaying learning rate, where the weights settle at the end.

**Why CoordConv failed.**
- The two coordinate channels, with values −1 to 1, dominate the faint image (background 0.15) in the first convolution at initialisation. Early features are therefore mostly about position, which is irrelevant to the class.
- The baseline's flattened 8 × 8 map already tells the dense layer *where* each feature is. CoordConv adds no new information to this architecture.
- It remains relevant for Phase 4 heads that pool away position (global average pooling).

**Why soft-argmax works.**
- The last convolution block, before its final pooling, produces a 16 × 16 "heat map". The predicted centre is the softmax-weighted average of the cell centres (Levine et al., 2016).
- This turns localisation into finding the object, which convolutions do equally well everywhere (translation equivariance), followed by exact coordinate arithmetic.
- The dense layer then only has to predict the size and the class.

### 4.4 Data and post-processing

| Change | Hypothesis | Result and explanation | Decision |
|---|---|---|---|
| **Horizontal flips** | Mirrored images are valid samples; twice the effective data. | +0.005 (z = 0.6). With 6 epochs there is little overfitting for extra data to fix: the final box loss is 0.0025 in training and 0.0032 in validation. The mapping x′ = 63/64 − x is verified exactly in `tests/test_core.py`. | No clear benefit. Phase 3 re-tests it on the 30-epoch schedule, where the overfitting gap appears. |
| **Horizontal + vertical flips** | Tests the Phase 1 warning. | Accuracy fell to 0.969 ± 0.042 and IoU by 0.018. Vertical flips create upside-down triangles that never occur in the data, which confuses the classifier. | Reject. The warning is confirmed. |
| **Square boxes** | True boxes are always square, so average ŵ and ĥ. | +0.002 (within noise). The model's ŵ and ĥ are already almost equal. | Kept as free post-processing (rule), with a negligible effect |

---

## 5. Single-factor ablation

Each row varies one factor of the controlled baseline and holds everything else fixed (validation mean IoU, mean over seeds).

| Factor | Levels → validation mean IoU |
|---|---|
| Training length | 6 epochs **0.807** → 30 epochs **0.873** (last epoch) / 0.885 (best epoch, optimistic) |
| Box-loss weight | 1: 0.747 · 2: 0.787 · **5: 0.807** · 10: 0.821 · 20: 0.826 |
| Box-loss type | smooth-L1: **0.807** · GIoU: 0.842 · DIoU: 0.841 · smooth-L1 + GIoU: 0.854 |
| Centre head | dense + sigmoid: **0.807** · soft-argmax: 0.855 |
| Input channels | image: **0.807** · image + x, y (CoordConv): 0.774 |
| Normalisation | none: **0.807** · BatchNorm: 0.652 |
| Flips | none: **0.807** · horizontal: 0.811 · horizontal + vertical: 0.792 |

Bold marks the controlled baseline.

---

## 6. Figures (all validation data, 300 dpi, in `outputs/phase2/`)

| Figure | Content |
|---|---|
| [fig_p2_effects.png](../outputs/phase2/fig_p2_effects.png) | Δ mean IoU and Δ IoU ≥ 0.75 with ± 2 SE (Figure 1) |
| [fig_p2_learning_curves.png](../outputs/phase2/fig_p2_learning_curves.png) | Validation mean IoU per epoch for every 6-epoch configuration (5 panels) |
| [fig_p2_long_training.png](../outputs/phase2/fig_p2_long_training.png) | 30-epoch runs: validation IoU with best epochs marked; training vs validation box loss |
| [fig_p2_iou_distribution.png](../outputs/phase2/fig_p2_iou_distribution.png) | Per-image IoU distributions (cumulative and histogram): baseline vs kept changes |
| [fig_p2_breakdown.png](../outputs/phase2/fig_p2_breakdown.png) | Mean IoU by object size, class, border margin and contrast-to-noise quartile |
| [fig_p2_worst_p2_baseline.png](../outputs/phase2/fig_p2_worst_p2_baseline.png), [fig_p2_worst_p2_epochs30.png](../outputs/phase2/fig_p2_worst_p2_epochs30.png) | The 12 worst validation predictions (seed 0) with true and predicted boxes |

![Learning curves](../outputs/phase2/fig_p2_learning_curves.png)
![Breakdown](../outputs/phase2/fig_p2_breakdown.png)

---

## 7. Carried into Phase 3

1. **Kept enhancements:** 30 epochs, soft-argmax centre and GIoU loss. Square-box post-processing is free, and early stopping is used only as a diagnostic.
2. **Re-tests justified by an interaction with training length.** Each is a documented expansion with a stated mechanism, run as a single change on the 30-epoch schedule:
   - **Cosine decay:** it targets end-of-training noise that only appears in long runs.
   - **Smooth-L1 + GIoU:** the accuracy guard failed only before classification had converged.
   - **Horizontal flips:** they target overfitting, which only appears after about 20 epochs.
   - **BatchNorm:** only together with a decaying learning rate.
3. **Not re-tested in Phase 3:**
   - **AdamW, low box weights and vertical flips.** AdamW had no effect, the low weights were clearly worse, and vertical flips produce out-of-distribution triangles.
   - **CoordConv** for the dense-head models. It moves to Phase 4, where pooled heads lose position.

## 8. Resource use

- **Development batches:** smoke test 1 job; Phase 2 48 jobs; re-runs 12 jobs. Wall times were 33 s, 182 s and 152 s.
- **Estimated cost:** $0.258 cumulative, from container seconds at $0.2212 per container-hour plus start-up and idle allowances (`outputs/modal/usage_ledger.jsonl`).
- **Full-data retraining** of every Phase 2 attempt (51 jobs, for the frozen final test evaluation) is logged separately in the ledger.
- **Actual billing:** Modal's own report (`modal billing report`) is checked against the ledger in the handoff.

## 9. Limitations

- **The 6-epoch budget favours changes that speed up convergence.** It penalises changes that need time (cosine decay, augmentation) or that shift the balance between losses. This is why those changes are re-tested on the long schedule in Phase 3.
- **Three to five seeds give modest statistical power.** With n = 3, the "2 SE" rule is roughly a 90 % interval under a t-distribution. Several "no clear benefit" results (weights 10 and 20) may hide small real gains.
- **Validation scores are used both to select and to report.** This is unavoidable within a phase. The frozen test evaluation at the end gives unbiased estimates.
- **CPU-container arithmetic differs slightly from the local PC** (thread counts). The effects are random-seed-like and are averaged over seeds.

*AI assistance: the experiment code, runs and this document were produced with Claude Code (Opus 5.5); see the handoff for details. No external code was copied. Soft-argmax (Levine et al., 2016), GIoU (Rezatofighi et al., 2019), DIoU (Zheng et al., 2020), CoordConv (Liu et al., 2018), BatchNorm (Ioffe & Szegedy, 2015) and AdamW (Loshchilov & Hutter, 2019) were implemented from their published definitions.*
