# Phase 3 — Combination and optimisation (Task 4, part 2)

**Status (15 Dec 2026).** Complete on validation. The teacher is **D** (`p3_d`): validation mean IoU **0.959**, IoU ≥ 0.75 = 1.000, accuracy 0.9997. All decisions use validation data only, and the test set is still locked; test results come from the single final evaluation.

```
python phase3_report.py      # tables, figures and outputs/phase3/teacher.json
modal run modal_train.py --configs p3_d --seeds 0,1,2 --gpu T4 --cpu 2 --workspace <workspace>   # training (Modal)
python run_experiments.py p3_d --seeds 0 1 2                                                # or locally
```

---

## 1. Set-up and what changed during the phase

| Item | Setting |
|---|---|
| Data and split | As in Phase 2: 5000 dev-train and 1000 validation images (stratified, split seed 4216), drawn from the 6000 training images of `baseline.py`. |
| Reference R | `p2_epochs30`: the baseline recipe with 30 epochs, the largest Phase 2 gain (validation mean IoU 0.873 ± 0.009, 5 seeds). |
| Decision rule | Unchanged (Phase 2, Section 1): keep if Δ > 2 SE with an accuracy drop of at most 0.5 points. Inconclusive results get seeds 3–4. |
| Plan | [DEVELOPMENT_PLAN.md](../DEVELOPMENT_PLAN.md), Section 4, including the amendments of 15 Dec. Each amendment records when it was made and what was known at that point. |
| Hardware | Stages A and B (20 of 32 jobs): Modal CPU containers with 4 cores. The rest of stages A–C, and the full-data retrains of C and the stage A keeps, ran on the local PC: AMD Ryzen 5 7600X, 6 runs in parallel × 2 threads each (48 runs, labelled `platform: local`). From stage D on, everything trains on **Modal T4 GPUs** in a new workspace. |

**Why the hardware changed.**
- During stage B, Modal **disabled the workspace** ("ConflictError: workspace … is disabled").
- `modal billing summary` shows about **$1.35** of app usage this month against **$1.00** of free credit, which leaves $0.35 billed. The workspace has no payment method.
- The billed cost is about 1.3–1.4× the ledger's container-second estimate, because CPU use above the 4-core request is billed. The reconciliation is in [usage_ledger.jsonl](../outputs/modal/usage_ledger.jsonl) as a `billing_check` entry.
- The 12 missing stage B jobs and every later run were trained locally with the same code, data fingerprint and seeds.
- Local training times are measured with 6–9 runs sharing the CPU, so they are **not comparable** with the Modal times. Each run records its concurrency in `metrics.json`. Section 9 explains how the final training times were measured.
- At the user's instruction, local training then stopped, and all remaining training moved to a new Modal workspace. A measured benchmark there found a T4 with 2 CPU cores cheaper per epoch than a CPU container.

---

## 2. Stage A — forward selection on R (one change each)

| Change on R | Seeds | Accuracy | Mean IoU | IoU ≥ 0.75 | Δ ± 2 SE | Decision |
|---|---|---|---|---|---|---|
| R = 30 epochs (`p2_epochs30`) | 5 | 0.9994 | 0.8727 ± 0.0091 | 0.951 | — | reference |
| + cosine decay (`p3_cos`) | 3 | 0.9993 | 0.8941 ± 0.0061 | 0.968 | +0.0192 ± 0.0149 | **keep** |
| + soft-argmax centre (`p3_sa`) | 3 | 0.9993 | **0.9119** ± 0.0081 | 0.994 | +0.0370 ± 0.0161 | **keep** |
| GIoU instead of smooth-L1 (`p3_giou`) | 3 | 0.9997 | 0.9018 ± 0.0123 | 0.991 | +0.0270 ± 0.0194 | **keep** |
| + GIoU added to smooth-L1 (`p3_sl1giou`) | 3 | 0.9990 | 0.9066 ± 0.0039 | 0.993 | +0.0318 ± 0.0139 | **keep** |
| + horizontal flips (`p3_hflip`) | 5 | 0.9990 | 0.8760 ± 0.0119 | 0.954 | +0.0033 ± 0.0135 | no clear benefit |
| + BatchNorm, on `p3_cos` (`p3_cos_bn`) | 3 | 1.0000 | 0.8730 ± 0.0079 | 0.935 | −0.0211 ± 0.0115 | reject |

**What the re-tests show.** Each of these Phase 2 results was tied to the 6-epoch budget:
- **Cosine decay** was useless at 6 epochs but helps on the long schedule. It removes the ±0.02 epoch-to-epoch noise seen at a constant learning rate ([learning curves](../outputs/phase3/fig_p3_learning_curves.png)).
- **Smooth-L1 + GIoU** failed the accuracy guard at 6 epochs; at 30 epochs accuracy is 0.999. It was chosen for the combination over GIoU alone because its mean is higher and its seed SD is a third of GIoU's. That choice was made before any combination result.
- **Horizontal flips** remain no clear benefit, also on the long schedule.
- **BatchNorm** still hurts, even with a decaying learning rate (−0.021). Accuracy is perfect, but the boxes are worse. This is consistent with the batch-statistics noise that Phase 2 identified, which the box head must turn into sub-pixel coordinates.

---

## 3. Stage B — the combination C and a leave-one-out ablation (5 seeds)

**C = R + cosine decay + soft-argmax centre + smooth-L1 + GIoU.**

| Configuration | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Δ ± 2 SE | Decision |
|---|---|---|---|---|---|---|
| **C** (`p3_comb`) vs R | 0.9974 ± 0.0019 | **0.9309** ± 0.0032 | 1.0000 | **0.9998** | **+0.0582 ± 0.0087** | **keep** |
| C with GIoU only (`p3_comb_giou`) vs C | 0.9976 | 0.9313 ± 0.0036 | 1.0000 | 0.9992 | +0.0004 ± 0.0043 | no clear benefit |
| C + horizontal flips (`p3_comb_hflip`) vs C | 0.9994 | 0.9330 ± 0.0018 | 1.0000 | 0.9996 | +0.0022 ± 0.0033 | no clear benefit |
| C without cosine (`p3_loo_cos`) | 0.9988 | 0.9175 ± 0.0105 | 1.0000 | 0.9946 | −0.0133 ± 0.0098 | cosine is needed |
| C without soft-argmax (`p3_loo_sa`) | 0.9992 | 0.9298 ± 0.0046 | 0.9998 | 0.9978 | −0.0011 ± 0.0050 | soft-argmax adds little inside C |
| C without GIoU (`p3_loo_giou`) | 0.9994 | 0.9073 ± 0.0017 | 1.0000 | 0.9910 | −0.0235 ± 0.0032 | GIoU is needed |

**C already meets all three Phase 3 targets on validation:**
- accuracy 0.997 against a target of ≥ 0.99;
- mean IoU 0.931 against ≥ 0.90;
- IoU ≥ 0.75 at 0.9998 against ≥ 0.95.

It also matches the non-learned threshold reference of Phase 2 (0.933).

**Accuracy fell slightly** in the combination, from 0.9994 to 0.9974 (well within the guard). The learning curves show why: the box terms dominate the early gradient, so mean accuracy first reaches 0.99 at epoch 10 instead of epoch 5 ([learning curves](../outputs/phase3/fig_p3_learning_curves.png), middle panel).

### 3.1 Interactions: are the gains additive?

![Additivity](../outputs/phase3/fig_p3_additivity.png)

**Figure 1.** Gain of each component added alone to R (blue) and its contribution inside C, measured as C minus C without it (orange); bars show ± 2 SE.

| Component | Gain alone (on R) | Contribution inside C | Interaction |
|---|---|---|---|
| Cosine decay | +0.019 ± 0.015 | +0.013 ± 0.010 | −0.006 ± 0.018 |
| Soft-argmax centre | +0.037 ± 0.016 | +0.001 ± 0.005 | **−0.036 ± 0.017** |
| GIoU term | +0.032 ± 0.014 | +0.024 ± 0.003 | −0.008 ± 0.014 |
| **All three** | sum of single gains +0.088 ± 0.026 | **C − R = +0.058 ± 0.009** | sub-additive |

**The gains are sub-additive. The overlap is almost entirely between soft-argmax and the GIoU term.**
- Both attack the same weakness of R: an imprecise centre from the dense layer.
  - **Soft-argmax** fixes it architecturally, by reading the centre from a heat map.
  - **GIoU**, together with smooth-L1, fixes it through the loss, by giving strong, scale-normalised gradients for small offsets.
- Once GIoU and cosine decay are present, the dense-layer centre is as good as the soft-argmax centre (0.930 against 0.931).
- **Cosine decay** is close to additive: it acts on optimisation noise, which neither of the others targets.
- **Soft-argmax stays in C.**
  - Removing it does not help (Δ = −0.001).
  - It has 193 fewer parameters.
  - Phase 4 shows that it becomes essential once the dense layer is shrunk.

---

## 4. Stage C — targeted hyper-parameter search around C

**Screening.** 10 one-change variants of C, seeds 0 and 1, each compared with C on the same seed (paired differences).

| Variant of C | Mean IoU | Δ vs C (range over 2 seeds) | Compute per run vs C |
|---|---|---|---|
| **two 3×3 convolutions per block** (`p3_hp_deep`, 596,918 params) | 0.9509 | **+0.019** (+0.017 … +0.021) | 3.7× MACs (38.9 M) |
| **60 epochs** (`p3_hp_ep60`) | 0.9438 | **+0.012** (+0.011 … +0.012) | 2× |
| **batch size 32** (`p3_hp_bs32`) | 0.9420 | **+0.010** (+0.007 … +0.013) | 2× optimiser steps |
| channels 32-64-128 (`p3_hp_wide`, 1,142,150 params) | 0.9411 | +0.009 (+0.008 … +0.010) | 3.8× MACs (40.0 M) |
| learning rate 0.002 (`p3_hp_lr2e3`) | 0.9406 | +0.008 (+0.008 … +0.009) | 1× |
| smooth-L1 weight 10 | 0.9311 | −0.001 | 1× |
| GIoU weight 4 / 1 | 0.9308 / 0.9306 | −0.001 / −0.002 | 1× |
| learning rate 0.0005 | 0.9189 | −0.013 | 1× |
| batch size 128 | 0.9160 | −0.016 | 1× |

![Screening](../outputs/phase3/fig_p3_hp_screening.png)

**Reading the screen.**
- **The loss weights are at a flat optimum.** Doubling or halving the GIoU weight, or doubling the smooth-L1 weight, changes nothing.
- **Every change that helps either adds capacity or adds optimisation.**
  - Depth and width add capacity at about the same compute. Depth helps twice as much with less than a tenth of width's extra parameters (+48k against +594k).
  - More epochs, smaller batches (twice the updates per epoch) and a larger learning rate all increase the amount of optimisation.
  - The opposite changes, a smaller learning rate and larger batches, hurt.
- So C is still slightly under-optimised, and its 16-32-64 single-convolution trunk limits how precisely it can localise.

**Finalists and stage D.** Following the amended plan, the top 3 screening changes (deep, 60 epochs, batch size 32) are completed to seeds 0–2 and judged with the decision rule. Their combination is stage D.

---

## 5. Finalists (seeds 0–2, decision rule)

| Finalist (vs C, same seeds) | Accuracy | Mean IoU | Δ ± 2 SE | z | Decision |
|---|---|---|---|---|---|
| two 3×3 convolutions per block (`p3_hp_deep`) | 0.9997 | **0.9512** ± 0.0031 | +0.0189 ± 0.0037 | 10.2 | **keep** |
| 60 epochs (`p3_hp_ep60`) | 0.9983 | 0.9444 ± 0.0012 | +0.0121 ± 0.0018 | 13.6 | **keep** |
| batch size 32 (`p3_hp_bs32`) | 0.9990 | 0.9419 ± 0.0041 | +0.0096 ± 0.0048 | 4.0 | **keep** |

All three finalists pass the rule, and none costs accuracy. Width and a learning rate of 0.002 were not completed: they were fourth and fifth in the screen, and the plan takes the top three.

---

## 6. Stage D — combining the finalists

**D = C + two convolutions per block + 60 epochs + batch size 32** (`p3_d`, defined before the finalists' seed-2 runs).

| Configuration | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Δ ± 2 SE | Decision |
|---|---|---|---|---|---|---|
| C (`p3_comb`, 5 seeds) | 0.9974 | 0.9309 ± 0.0032 | 1.0000 | 0.9998 | — | reference |
| **D** (`p3_d`, 3 seeds) vs C | **0.9997** | **0.9590** ± 0.0004 | 1.0000 | **1.0000** | **+0.0267 ± 0.0013** (z = 42.6) | **keep** |
| D vs the best single finalist (`p3_hp_deep`) | | | | | +0.0078 ± 0.0036 (z = 4.4) | combination helps |

**What stage D shows.**
- **The gains are again sub-additive, but they still add up to something worthwhile.** The three single gains sum to +0.041, and D gains +0.027 (about two thirds of that sum). More epochs and smaller batches both buy more optimisation steps, so they overlap; depth adds capacity, which they do not.
- **D is also the most stable configuration so far.** Its seed SD is 0.0004 against 0.0032 for C. All three seeds reach accuracy ≥ 0.999 and IoU ≥ 0.75 = 1.000.
- **Its learning curves** ([figure](../outputs/phase3/fig_p3_learning_curves.png)) pass 0.95 by epoch 25 and are flat for the last 15 epochs. The training/validation smooth-L1 gap stays small, so 60 epochs do not over-fit.

---

## 7. The teacher

**Rule** (plan, Section 4): the highest mean validation IoU among C, the kept stage C changes and stage D. Accuracy must be ≥ 0.99 and within 0.005 of C, on the same seeds 0–2. The selection is coded in `phase3_report.select_teacher()` and recorded in [teacher.json](../outputs/phase3/teacher.json), which cannot be overwritten with a different choice.

| Candidate (seeds 0–2) | Mean IoU | Accuracy | Eligible |
|---|---|---|---|
| C (`p3_comb`) | 0.9323 | 0.9980 | yes |
| 60 epochs | 0.9444 | 0.9983 | yes |
| batch size 32 | 0.9419 | 0.9990 | yes |
| deep | 0.9512 | 0.9997 | yes |
| **D (`p3_d`)** | **0.9590** | 0.9997 | yes → **teacher** |

**The teacher is D:**
- 596,918 parameters and 38.9 M MACs per image (C: 548,422 and 10.6 M);
- 2.3 MB as FP32;
- 60 epochs at batch size 32;
- about 93 s of training on a Modal T4.

It is the reference for Phase 4 distillation and for the "combined / teacher" rows of the final table.

---

## 8. What errors remain

The error decomposition below is computed on validation predictions, averaged over seeds 0–2. "Centre only" means the predicted centre with the true size, and "size only" means the reverse.

| Model | Mean IoU | IoU, centre error only | IoU, size error only | MAE x / y (px) | MAE w / h (px) | Train mean IoU |
|---|---|---|---|---|---|---|
| C | 0.931 | 0.953 | 0.949 | ≈ 0.2 / 0.2 | ≈ 0.45 / 0.45 | 0.938 |
| **D** | **0.959** | **0.973** | **0.970** | **0.11 / 0.13** | **0.26 / 0.25** | 0.967 |

![Teacher errors](../outputs/phase3/fig_p3_teacher_errors_p3_d.png)

**Figure 2.** Left: per-image IoU of D against object size, mean over seeds. Right: per-image IoU of D (purple) and of the non-learned threshold reference (grey) against how well the label box matches the whole-pixel box of the drawn shape.

**Reading the errors.**
- **The remaining errors are sub-pixel and spread evenly** between centre and size. D roughly halves C's errors on all four coordinates. No validation image is below IoU 0.75, and 0–5 of 1000 images (depending on the seed) are below 0.85.
- **Small objects are hardest** (Spearman ρ between size and IoU = 0.47). A 0.25 px error on each edge costs much more IoU on a 10 px square than on a 25 px one. The 12 worst images ([figure](../outputs/phase3/fig_p3_worst_p3_d.png)) are all 10–14 px squares and triangles; in each, the predicted box is visibly correct to within a pixel.
- **Part of the remaining error lies in the labels.** `shapes.py` draws a pixel when its centre falls inside the continuous shape, so the label box is ambiguous by up to about ±0.5 px per edge. IoU correlates with how well the label box matches the drawn pixels (ρ = 0.54, right panel). D beats the threshold reference on almost every image because it has learned the label convention (the continuous shape), not just the pixel extent.
- **Circles are easiest** (0.978). Squares and triangles are 0.949–0.950: their corners are where rasterisation removes the most area. Only 1 misclassification occurred in 3000 validation predictions.
- **Over-fitting is small.** Training IoU exceeds validation IoU by 0.008, so more capacity or epochs would mostly improve the training fit.

---

## 9. Baseline versus enhanced, and resources

| Model | Params | MACs | Epochs | Accuracy | Mean IoU | IoU ≥ 0.75 | Train time (s) | Trained on |
|---|---|---|---|---|---|---|---|---|
| Baseline (`p2_baseline`, 5 seeds) | 548,615 | 10.6 M | 6 | 0.9984 | 0.8066 ± 0.0160 | 0.770 | 21 | Modal CPU (8 threads) |
| R: 30 epochs (`p2_epochs30`, 5 seeds) | 548,615 | 10.6 M | 30 | 0.9994 | 0.8727 ± 0.0091 | 0.951 | 91 | Modal CPU (8 threads) |
| C (`p3_comb`, 5 seeds) | 548,422 | 10.6 M | 30 | 0.9974 | 0.9309 ± 0.0032 | 0.9998 | 114 | Modal CPU (8 threads) |
| **D = teacher** (`p3_d`, 3 seeds) | 596,918 | 38.9 M | 60 | **0.9997** | **0.9590** ± 0.0004 | **1.000** | **93** | Modal T4 |

All values are validation results on the dev split (5000 training images).

**Gain over the baseline.** D raises mean IoU by **+0.152** and IoU ≥ 0.75 from 0.77 to 1.00, with 9 % more parameters and 3.7× the compute per image. Its training costs 4.4× the baseline's in seconds, but it ran on a different device; Section 1 explains why.

**Training times are only comparable within one device.**
- The CPU containers ran stages A–B.
- Some runs were trained on the local PC with 6 jobs sharing the CPU. They are marked "local CPU" in the `phase3_stage*.md` tables, and their times are 3–8× longer.
- Stage D and everything after it ran on a T4 in the new workspace.

For a like-for-like comparison, the final comparison table gives every configuration's training time on a Modal T4 (6000 images, seed 0). Configurations whose full-data models trained elsewhere (baseline, R, soft-argmax, GIoU, C) were re-timed on a T4 for this purpose only (`modal_train.py --timing`); those runs are never evaluated. On a T4: baseline 3.5 s, R 13.7 s, C 22.0 s, D 100 s.

**Modal use in Phase 3.**
- Stages A–B used CPU containers in the first workspace, which Modal disabled after its $1.00 of credit; the actual cost was $1.21 (Section 1).
- Stage D (dev and full, 6 runs) and the remaining full-data retrains use T4 GPUs in the new workspace. The 6 stage D runs cost an estimated $0.29.
- The ledger is [usage_ledger.jsonl](../outputs/modal/usage_ledger.jsonl).

---

## 10. Full-data retraining, and limitations

**Retraining on all 6000 training images.** Each configuration is retrained with exactly its dev recipe (no early stopping, so nothing needs re-tuning). Scope:
- C;
- the stage A keeps (cosine, soft-argmax, GIoU, smooth-L1 + GIoU);
- the three finalists;
- D.

Each uses seeds 0–2. These models are evaluated on the test set once, after Phase 4 and the freeze ([final_evaluation.py](../final_evaluation.py)). Ablations and 2-seed screening runs stay validation-only.

**Limitations.**
- **Three seeds** for the finalists and D, five for stages A–B. D's seed SD is tiny, but a 3-seed SE still rests on few points.
- **Sequential, greedy search.** The search changed one hyper-parameter at a time around C. Interactions were measured only where combinations were run (stage B, stage D), and a joint search could find a slightly better point.
- **Mixed training hardware** (Section 1). Results are unaffected: the same code, data fingerprint and seeds were used everywhere, and comparisons are paired on seeds. Wall-clock times are only comparable within one device.
- **All decisions use one validation split.** It is fixed and stratified (1000 images), so with many comparisons some selection optimism remains; the locked test set measures it at the end.
- **Labels limit the achievable IoU.** About ±0.5 px of label ambiguity per edge (Section 8) puts a ceiling on mean IoU below 1.0, more so for small objects. D is probably close to that ceiling for 10–14 px shapes.

---

## 11. Test results (single final evaluation, after the freeze)

The decisions were frozen on 15 Dec 2026 ([decisions_frozen.json](../outputs/final/decisions_frozen.json)). Every configuration retrained on all 6000 training images (seeds 0–2) was then evaluated **once** on the 1000 test images ([test_summary.csv](../outputs/final/test_summary.csv); one logged access in `outputs/final/test_access_log.jsonl`).

| Model | Validation mean IoU | Test accuracy | Test mean IoU ± SD | Test IoU ≥ 0.5 | Test IoU ≥ 0.75 |
|---|---|---|---|---|---|
| Controlled baseline (`p2_baseline`) | 0.8066 | 0.9993 | 0.8364 ± 0.0124 | 0.989 | 0.869 |
| R: 30 epochs (`p2_epochs30`) | 0.8727 | 1.0000 | 0.8863 ± 0.0078 | 0.998 | 0.967 |
| + cosine (`p3_cos`) | 0.8941 | 0.9993 | 0.8980 ± 0.0073 | 0.996 | 0.972 |
| + soft-argmax (`p3_sa`) | 0.9119 | 1.0000 | 0.9127 ± 0.0031 | 1.000 | 0.995 |
| GIoU (`p3_giou`) | 0.9018 | 1.0000 | 0.9202 ± 0.0062 | 0.998 | 0.995 |
| + smooth-L1 + GIoU (`p3_sl1giou`) | 0.9066 | 0.9997 | 0.9160 ± 0.0073 | 0.999 | 0.993 |
| **C** (`p3_comb`) | 0.9309 | 0.9990 | 0.9347 ± 0.0019 | 1.000 | 1.000 |
| C + 60 epochs | 0.9444 | 0.9990 | 0.9456 ± 0.0015 | 1.000 | 0.9997 |
| C + batch 32 | 0.9419 | 0.9997 | 0.9459 ± 0.0031 | 1.000 | 1.000 |
| C + deep | 0.9512 | 0.9997 | 0.9548 ± 0.0021 | 1.000 | 1.000 |
| **D = teacher** (`p3_d`) | 0.9590 | **1.0000** | **0.9598 ± 0.0004** | **1.000** | **1.000** |

**The validation decisions hold on the test set.**
- The ranking is the same, and every model scores at least as high on the test set as on validation. The full-data models train on 6000 images rather than 5000, which explains a small upward shift.
- There is no sign of optimism from selecting on one validation split.
- The teacher meets all three Phase 3 targets on the test set: accuracy 1.000, mean IoU 0.960, IoU ≥ 0.75 = 1.000.
