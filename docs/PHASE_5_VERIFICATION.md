# Phase 5 — Final research verification

**Purpose.** This document checks, before anything is presented, that every reported number traces back to a saved record, that the test set was used once and only after the freeze, and that the documents say what the data say.

**Method.**
- `tools/audit_project.py` recomputes the numbers from the saved run records and the saved test predictions.
- It never trains a model and never loads the test images.
- The test numbers come from `outputs/final/test_predictions.npz`, written by the single logged evaluation.

**Verdict.**
- 24 automated checks: **23 pass, 1 warning, 0 failures.** (22 checks belong to Phase 5. K1 and K2 were added on 19 December 2026 with the [classification metrics](CLASSIFICATION_METRICS.md).)
- The warning: raw console logs contain the local home-folder path and the Modal account names (Section 4.9). No credentials were found.
- Nothing in the frozen models, the test results or the selections had to change.
- One drawing error was found and corrected: five example figures showed both boxes half a pixel up and to the left (Section 4.10).

```
.venv\Scripts\python.exe tools\audit_project.py      # about 1 minute; writes outputs/audit/
```

Outputs:
- `outputs/audit/audit_report.md`: one line per check;
- `outputs/audit/audit_results.json`: every detail;
- `outputs/audit/recomputed_template.csv`: the 61 table rows recomputed beside the recorded ones.

---

## 1. Five kinds of numbers, and which one each claim uses

The project reports one model in five different ways, and each answers a different question.

| Kind of number | Recommended model (`p4_s50_long`) | Where it comes from | What it is for |
|---|---|---|---|
| **Validation (selection)** | mean IoU **0.9506 ± 0.0027**, accuracy 0.999 (3 seeds) | dev split: 5000 train / 1000 validation images from `make_shapes(6000, seed=0)` | every keep/reject decision and the deployment rule |
| **Test, three-seed mean ± SD** | mean IoU **0.9523 ± 0.0024**, accuracy 0.9997 | 3 retrains on all 6000 images (seeds 0, 1, 2), evaluated once on `make_shapes(1000, seed=1)` | how good the **recipe** is |
| **Test, deployed checkpoint** | mean IoU **0.9539**, accuracy 1.000, IoU ≥ 0.75 = 1.000 | `models/recommended.onnx` = the seed-0 retrain | how good the **shipped file** is |
| **Theoretical storage** | 44,326 parameters × 4 B = **177,304 B (173.1 KiB)**; INT8: 44,326 B (43.3 KiB) | parameter count | size of the weights alone |
| **Actual file size** | ONNX FP32 **184,215 B (179.9 KiB)**; PyTorch `.pt` 182,605 B; ONNX INT8 62,979 B (61.5 KiB) | bytes on disk | what is deployed |

**How to quote them.**
- "95.4 %" describes the deployed file.
- "95.2 % ± 0.24" describes the method.
- The three seeds score 0.9539, 0.9496 and 0.9535. The deployed seed-0 file is therefore slightly above the mean by chance, not by selection: seed 0 was fixed for deployment before the test.
- The same holds for the teacher: deployed file 0.9597, three-seed mean 0.9598 ± 0.0004.

**Units.** In this project kB means 1024 bytes (KiB), so "180 kB" = 184,215 B. In decimal units the file is 184 kB. Either way it is below the 200 KB target.

**INT8 has three sizes, all true:**
- 43.3 KiB at 1 byte per parameter;
- 48.5 KiB of stored tensors: the biases stay 32-bit, and scales and zero points are added;
- 61.5 KiB for the whole file: graph, quantise/dequantise nodes and the FP32 soft-argmax tail.

The < 50 KB INT8 *file* target is therefore missed.

---

## 2. Summary of the checks

| ID | Check | Result |
|---|---|---|
| A1 | Test access | **1** logged access, 2 s after the freeze (20:48:16 → 20:48:18) |
| A2 | Frozen files | **139/139** SHA-256 match: 132 full-data models of 44 configurations and 7 deployed files |
| A3 | Course files | `baseline.py` and `shapes.py` equal the SHA-256 recorded at the start of Phase 1. The brief is unchanged. The original template row (0.8305 / 0.874 / 35 s) is preserved. |
| A4 | Saved predictions | 132 models + 6 deployed files; 1000 test labels (339 / 343 / 318 per class) |
| B1 | `results_template.csv` | **All 61 rows re-derived**:<br>• row 0 from the logged `baseline.py` run;<br>• 44 rows from the saved test predictions;<br>• 16 rows (ablations, screening runs) correctly without test numbers.<br>Metrics agree with an independent float64 IoU, parameters with rebuilt models, validation summaries and *kept* flags with the run records. |
| B2 | `final_comparison.csv` | All 27 rows trace to predictions, benchmark and run records |
| B3 | Seed mean vs deployed | ONNX = frozen PyTorch seed-0 model (max box difference 1.9 × 10⁻⁵ px; identical classes) |
| C1 | Training data | **327/327** finished runs carry the fingerprint of the local regeneration of `make_shapes(6000, seed=0)` |
| C2 | Validation split | Stratified 5000 / 1000 split (seed 4216; 334 / 336 / 330 per class), disjoint. All 193 development runs saved exactly these indices. |
| C3 | Test separation | All 20 code references to the test seed are expected (Section 4.1). No test label equals a training label. |
| D1 | Decision rule | **45/45** recorded keep/reject decisions reproduced from the run records |
| D1b | Screening | Finalists = the three largest 2-seed gains (deep +0.0186, 60 epochs +0.0116, batch 32 +0.0098; next: width +0.0089) |
| D2 | Teacher rule | `p3_d` (validation 0.9590) |
| D3 | Deployment rule | Eligible: only `p4_s50_long` (Section 4.3) |
| D4 | INT8 rule | Drop 0.0051 > 0.005: fails, so FP32 is deployed |
| E1 | Reproducibility | `configs/` equals the registry. 327/327 runs kept a configuration whose hash matches. No run differs from the current registry. |
| F1 | Size and compute | Parameters −91.9 %, file −91.6 % vs the baseline ONNX; MACs only −4.6 % (Section 4.6) |
| F2 | ONNX | All 4 deployed ONNX files:<br>• pass `onnx.checker`;<br>• take `image` float32 (N, 1, 64, 64);<br>• contain no paths or debug metadata;<br>• FP32 files equal PyTorch (≤ 2.3 × 10⁻⁵ px; identical classes). |
| F3 | Latency | Re-measured 0.16–0.18 ms vs the recorded 0.148 ms (same order; normal run-to-run variation) |
| G1 | Cost | Billed **2.2275 USD** (1.2148 + 1.0127) of the 5 USD budget; conservative ledger estimate 3.313 USD; 488 container jobs |
| H1 | Documents | Headline numbers present in README, HANDOFF and the Phase 4 document; no contradicting values |
| I1 | Privacy | **Warning**: no credentials; home path and account names in raw logs (Section 4.9) |
| J1 | Validation vs test | Test − validation from −0.0011 to +0.0298 (Section 4.8) |
| K1 | Classification metrics | All 339 runs re-derived from the saved predictions with scikit-learn: identical confusion matrices; precision, recall, F1, support and averages equal up to rounding |
| K2 | Classification tables | The tables in `docs/CLASSIFICATION_METRICS.md` and Table 6 of the report equal the data |

---

## 3. Data separation

| Data | Images | Generated by | Used for |
|---|---|---|---|
| Dev-train | 5000 | `make_shapes(6000, seed=0)` minus the validation indices | training of every development run |
| Validation | 1000 | fixed stratified subset of the same pool (split seed 4216) | every decision, the teacher, the deployment rule, the INT8 rule |
| Full training | 6000 | `make_shapes(6000, seed=0)` | retraining frozen configurations only (no validation, no choice) |
| Test | 1000 | `make_shapes(1000, seed=1)` | Phase 1 baseline reproduction (as the brief prescribes); **one** logged evaluation after the freeze |
| Demo | any | seed 2026 and other non-0/1 seeds | figures, deployment checks, the dashboard |

The generator draws every image from a seeded stream (PCG64). Different seeds give independent streams, and no test label equals a training label (C3).

---

## 4. Findings, with the reasoning behind them

### 4.1 Where the test images were touched (disclosed, no influence on any choice)

1. **Phase 1, by design of the course baseline.**
   - `baseline.py` (unchanged) evaluates on the test set after every epoch.
   - `reproduce_baseline.py` ran it (2 runs + 10 seeds), and `verify_metrics.py` recomputed its metrics.
   - `analysis.py` generated the test set for the integrity checks and summary statistics of Task 1 (class balance, box ranges, determinism).
   - None of these trains or selects anything for Phases 2–4. They are recorded in HANDOFF §5.
2. **After the freeze.** `final_evaluation.py --evaluate` made the single logged access.
3. **Note for later use.** `enhanced.py`, the end-to-end reproduction script, reads the test set through the same logged loader. Running it adds a log entry; it cannot change a frozen decision.

### 4.2 Decisions are reproducible from the raw run records

**All 45 judged comparisons** recompute to the recorded decision, applying the rule fixed before the experiments:
- keep if Δ > 2 SE and the accuracy falls by at most 0.005;
- re-run inconclusive cases to 5 seeds.

Stage C was a screen: 10 one-change variants, 2 seeds each, and the 3 largest paired gains were completed. The two variants left out were next in line:
- width: +0.0089;
- learning rate 0.002: +0.0084, against +0.0098 for the third finalist.

They look positive on 2 seeds, but were never judged. They are reported as screening only.

### 4.3 The Phase 4 selection and its recorded correction

| Reading of "within 0.010 of the best" | Before `p4_s50_long` existed | Final |
|---|---|---|
| Best model overall = teacher, 0.9590 (**what the code says**) | no student qualifies → Pareto fallback → `p4_s50` | **`p4_s50_long`** (only eligible model) |
| Best compact model | `p4_s150` 0.9360 → smallest within 0.010 = `p4_s50` | **`p4_s50_long`** |

`p4_s50` was first called "selected by the rule" under the second reading. The code fixed before Phase 4 uses the first reading. This was corrected openly in `docs/PHASE_4_RESULTS.md` §7.2 and `shapevision/experiments.py`.

**Both readings end at the same deployed model**, and that model satisfies the coded rule on validation data alone.

### 4.4 Training times: two measurements, both labelled

**Controlled baseline.** The results table gives 26.3 s; the final comparison table gives 3.5 s.
- 26.3 s is the mean of the three full-data runs on a Modal CPU container.
- 3.5 s is a dedicated timing run on a Modal T4, used so that every row of the final table is timed on the same hardware.

**Phase 1 baseline row.** It gives 17.6 s (run 1). `outputs/baseline_results.json` shows 17.5 s, because `baseline.py` rewrites that file on every run and run 2 was last. The metrics are identical.

**Comparing times.** Times from different hardware are not comparable. Each table names its hardware.

### 4.5 Deployed checkpoint vs three-seed mean

The deployed model is seed 0, chosen as the deployment seed before the test.

| Seeds (test mean IoU) | 0 | 1 | 2 | Mean ± SD |
|---|---|---|---|---|
| `p4_s50_long` | **0.9539** | 0.9496 | 0.9535 | 0.9523 ± 0.0024 |
| teacher `p3_d` | **0.9597** | 0.9594 | 0.9601 | 0.9598 ± 0.0004 |

**How to read the differences.**
- The teacher–student gap is 0.0075 on the means and 0.0058 between the deployed files.
- The method comparison should use the means.
- The deployed file's number describes only that file.

### 4.6 Compression removed storage, not computation

| | Baseline | Recommended | Change |
|---|---|---|---|
| Parameters | 548,615 | 44,326 | **−91.9 %** |
| ONNX FP32 file | 2,198,018 B | 184,215 B | **−91.6 %** |
| Multiply-accumulates per image | 10.55 M | 10.06 M | **−4.6 %** |
| CPU latency (ONNX Runtime, 1 thread) | 0.202 ms | 0.148 ms | −27 % |

**Where the parameters were.** 95.6 % of the baseline's parameters sit in the 4096 → 128 dense layer, which does only 5 % of the computation (Phase 1). The student keeps the same convolution trunk.

**Consequences.**
- Storage, memory and loading time fall by an order of magnitude.
- Arithmetic barely changes. The 27 % latency gain comes from reading 12× fewer weights.

### 4.7 Optional INT8: smaller, not faster, slightly worse

**Size.** The INT8 file is 2.9× smaller than FP32 (61.5 vs 179.9 KiB).

**Speed.** It is **slower** on this CPU: 0.209 vs 0.148 ms. The model is so small that the quantise/dequantise steps and the per-call overhead outweigh the cheaper integer arithmetic.

**Accuracy.** It loses 0.0051 validation IoU (0.0022 on the deployed file's test score: 0.9539 → 0.9517).

**Decision.** The pre-registered rule rejects it by 0.0001. Even without the rule, there is no reason to prefer it at 180 KiB.

### 4.8 Validation vs test

| Configuration | Validation (dev) | Test (3 full-data seeds) | Test − validation |
|---|---|---|---|
| Controlled baseline | 0.8066 ± 0.0160 (5 seeds) | 0.8364 ± 0.0124 | +0.030 |
| 30 epochs | 0.8727 ± 0.0091 | 0.8863 ± 0.0078 | +0.014 |
| Soft-argmax (6 epochs) | 0.8554 ± 0.0108 | 0.8747 ± 0.0074 | +0.019 |
| C | 0.9309 ± 0.0032 | 0.9347 ± 0.0019 | +0.004 |
| Teacher `p3_d` | 0.9590 ± 0.0004 | 0.9598 ± 0.0004 | +0.001 |
| `p4_s50` | 0.9314 ± 0.0032 | 0.9348 ± 0.0022 | +0.003 |
| `p4_s50_kd` | 0.9090 ± 0.0126 | 0.9079 ± 0.0026 | −0.001 |
| **`p4_s50_long`** | **0.9506 ± 0.0027** | **0.9523 ± 0.0024** | +0.002 |

**Why the test scores are slightly higher.** Test models train on 6000 instead of 5000 images. This helps most when training is short (the 6-epoch baseline gains most).

**The ranking is unchanged.** Distillation is worse than direct training, the long student is close to the teacher, and the gaps match validation. There is no sign of overfitting to the validation set.

**One instability to keep in mind.** `p4_s25` reaches 0.726 validation accuracy (one of three seeds never leaves the classification plateau) but 0.955 on test (its full-data seeds happened to escape). That model is unreliable, which is why the accuracy guard excluded it.

### 4.9 Privacy and secrets

**Credentials.** None found in any of the 1709 project files (595 MB, `.venv` and `.git` excluded). The scan covered Modal token ids and secrets, API keys, GitHub and AWS keys.

**Personal strings.** These were found:
- **Home-folder path and Windows user name**: 30–31 files. All are raw console logs (`outputs/baseline/run_*.log`, `outputs/baseline/seed_runs/*/console.log`, `outputs/modal/*.log`, `outputs/final/tables_console.txt`) and `outputs/baseline/environment.json`.
- **Modal workspace and profile names**: 15 and 7 files, mainly the Modal console logs and the cost ledger, plus `HANDOFF.md` and `DEVELOPMENT_PLAN.md`.
- The e-mail address: in no file.

**What is clean.** Code, documents, CSV tables and model files contain no paths. The ONNX files were cleaned in Phase 4 and stay clean (F2).

**Action.**
- The original logs are research records and stay unchanged.
- The submission package gets redacted copies: home path → `~`, user name → `<user>`, account names → `<workspace>` (Phase 8).
- Before any public upload, the student should decide whether the raw logs belong in the repository at all.

### 4.10 A drawing error in the example figures (corrected)

**The error.** `shapevision/plots.draw_box` shifted every drawn box by −0.5 px in x and y, and so did `infer.py`. `shapes.py` and `imshow` both place pixel (row r, column c) at (c, r), so no offset belongs there. The Phase 1 figures already drew boxes correctly.

**What it affected.**
- Five example figures: `outputs/phase2/fig_p2_worst_*.png` (3) and `outputs/phase3/fig_p3_worst_*.png` (2).
- It moved the true and predicted boxes alike, so the comparison between them was never wrong.
- No metric, table or decision depends on drawing.

**The fix.**
- `draw_box` was fixed.
- The five figures were redrawn by calling the unchanged figure function on the saved validation predictions. Nothing else was re-run.
- The new inference engine (Phase 6) uses the correct convention.

---

## 5. Why the results came out as they did

### 5.1 Why soft-argmax made compression possible

The baseline regresses the centre from the dense layer after flattening the 8 × 8 × 64 map.
- To output *where* the object is, that layer must learn a position-specific weight pattern for every location: 524,416 of the 548,615 parameters.
- Soft-argmax reads the centre directly from a 16 × 16 heat map (a 1 × 1 convolution on the last block before pooling): x = Σ pᵢ xᵢ, y = Σ pᵢ yᵢ.
- The convolution is translation-equivariant, so position needs no dedicated parameters.

**Evidence.**
- **The dense layer may be pooled away.** With soft-argmax, pooling the map to 2 × 2 (`p4_s50`) or even 1 × 1 keeps localisation.
- **Without soft-argmax, pooling destroys localisation.** `p4_s25_regress` falls from 0.9085 to **0.3055** (−0.603 ± 0.085). CoordConv recovers only part of it (0.69) and breaks classification.
- **In the large model the head adds little.** Removing it from C costs only −0.0011 ± 0.0050 (`p3_loo_sa`; not significant). Its value is not extra accuracy but the decoupling of localisation from the dense layer.

### 5.2 Why aggressively pooled models lose classification accuracy

**Global average pooling keeps *which* features occur but not *where*.**
- The trunk's receptive field is about 22 px, smaller than the largest objects (26 px).
- Each final feature sees part of a shape: a corner, an edge or a curve.
- After averaging, the class must be read from a 64-number summary that also contains background and clutter.

**A 2 × 2 grid keeps enough coarse layout.** `p4_s50` reaches 0.995 accuracy on validation. Every GAP student (`p4_s25`, `p4_d25`, `p4_n7`, `p4_sep`) has seeds far below 0.99.

**Optimisation makes it worse.** The class loss of the GAP students stays at chance (ln 3 ≈ 1.10) for many epochs while the weighted box losses dominate the shared gradients:
- `p4_s25` seed 0 never escapes (0.44);
- seed 2 escapes around epoch 12.

Raising the class weight to 5 restores accuracy (`p4_s25_cls5`: 0.993), but costs IoU (0.8717 vs 0.9085). The small trunk cannot serve both heads at full strength.

### 5.3 Why distillation improved classification but hurt localisation

**The soft-label term dominates the loss.** The term, KL × T² = 16 × KL at T = 4, is the largest term in the loss: about 12 at the start and 0.35–1.2 at the end.
- Adam normalises step sizes per parameter. A larger classification share means a smaller share for the box terms in every shared weight.
- Result: accuracy recovers (`p4_d25` 0.722 → 0.999; `p4_sep` 0.493 → 0.960), but IoU falls in 4 of 5 students (`p4_s50` 0.9314 → 0.9090; reject).

**The fit gets worse on the training images too.** The distilled `p4_s50` fits worse even there: smooth-L1 0.0008 vs 0.0006, GIoU 0.086 vs 0.070.

**The teacher adds no box information.** On synthetic data the labels are exact, and the student's box loss against the teacher (0.0007) equals its loss against the labels (0.0008).

**Conclusion.** The small students are limited by localisation capacity, not by the class signal. Only one distillation setting was tried, as pre-registered.

### 5.4 Why INT8 was rejected

Three reasons, in order of force:
1. The pre-registered rule fails: a 0.0051 drop against a 0.005 limit.
2. INT8 is slower here (Section 4.7).
3. The FP32 file already meets the 200 KB target.

Quantisation hurts most where precision matters most:
- The sub-pixel box output has little slack.
- Deeper models lose more (teacher 0.0077, `p4_d25` 0.027), because every extra layer adds a requantisation step.

### 5.5 Why longer training and smaller batches helped

**The 30-epoch models were stopped by the schedule, not by convergence.**
- With cosine decay, the learning rate reaches 0 at epoch 30. The curve flattens because steps become tiny: `p4_s50` gains only 0.0004 between epochs 25 and 30.
- The 60-epoch run of the same model is already at 0.9438 by epoch 30 and keeps improving to 0.9524 at epoch 60.

**Batch 32 doubles the updates per epoch.** 60 epochs at batch 32 is 9,420 updates on the dev split, against 2,370 for 30 epochs at batch 64: **4× more steps**.

**Smaller batches also add gradient noise.** Combined with the long low-learning-rate tail of the cosine schedule, this suits the sub-pixel refinement that IoU ≥ 0.9 needs.

**The same package helped every model tested.**

| Model | Gain from the package | Result |
|---|---|---|
| Teacher (stage C) | 60 epochs +0.0121; batch 32 +0.0096 | — |
| Student | +0.0191 ± 0.0048 (z = 8.0) | gap to the teacher shrinks from 0.028 to 0.008 |

### 5.6 Why the FP32 recommended model is the best trade-off

| | Teacher `p3_d` | **Recommended (FP32)** | Optional INT8 |
|---|---|---|---|
| Validation mean IoU (3 seeds) | 0.9590 | **0.9506** | 0.9455 |
| Test mean IoU (deployed file) | 0.9597 | **0.9539** | 0.9517 |
| Parameters | 596,918 | **44,326** (13.5× fewer) | 44,326 |
| File | 2,339.5 KiB | **179.9 KiB** | 61.5 KiB |
| Latency (1 thread) | 0.616 ms | **0.148 ms** (4.2× faster) | 0.209 ms |

**Why the FP32 student.**
- It gives up 0.008 validation IoU (0.006 between the deployed files) for a 13× smaller file and a 4× speed-up.
- Every test image still reaches IoU ≥ 0.75 and is classified correctly.
- It is the only model that satisfies the pre-registered rule.

**Why not INT8.** It saves 118 KiB but is slower and less accurate.

---

## 6. Negative results (reported, not hidden)

| Result | Evidence |
|---|---|
| BatchNorm hurt | `p2_bn` mean IoU 0.65, accuracy 0.966 → reject; `p3_cos_bn` −0.021 |
| CoordConv did not help | `p2_coordconv` −0.036; `p4_s25_regress_cc` breaks classification |
| Flips: no clear benefit | `p2_hflip`, `p3_hflip`, `p3_comb_hflip` within noise; vertical flips cost accuracy |
| AdamW, cosine at 6 epochs, lower box weights | rejected (Phase 2) |
| Distillation (pre-registered) | 4 of 5 students worse (IoU −0.022 to −0.064); `p4_n7_kd` inconclusive |
| Class weight 5 (amendment) | fixes accuracy, costs IoU; rejected or inconclusive |
| INT8 deployment | fails its rule by 0.0001; slower on this CPU; INT8 < 50 KB target missed |
| 25k and smaller students | do not reach accuracy ≥ 0.99 reliably |
| Early stopping | +0.012 on validation, but mostly selection bias: the same validation set picks and scores the epoch. Used only as a diagnostic; the final models use cosine decay and their last epoch. |

---

## 7. What could not be verified, and why

| Item | Status |
|---|---|
| The lecturer's reference numbers (0.8305 / 0.874 / 35 s) | Their PyTorch version and CPU are unknown. The reproduction (0.8385 / 0.868) lies within one seed SD. |
| Bit-identical retraining | Determinism flags are set, but GPU (T4) and CPU arithmetic differ. Reproducibility holds at the level of metrics ± seed SD. Weights are reproducible from the saved files, not from retraining on other hardware. |
| Modal billing | Taken from billing reports recorded in the ledger at the time (`billing_check` entries). Not re-queried now, to keep this phase free of cloud use. |
| Latency on other machines | Measured on one PC (Ryzen 5 7600X); other CPUs will differ. |
| Uploaded real-world images in the dashboard | No ground truth exists, so no IoU can be verified (Phase 7 shows predictions only). |

**Status: the research record is consistent and complete. Phases 6–8 may build on it without changes to the frozen results.**
