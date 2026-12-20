# Phase 4 — Compression and CPU deployment (Task 5)

**Status (15 Dec 2026).** Complete on validation. The recommended model is **`p4_s50_long`**:
- 44,326 parameters (**−91.9 %**);
- validation mean IoU **0.9506**, accuracy 0.999;
- **0.15 ms** per image on one CPU thread;
- deployed as a 180 kB ONNX FP32 file in `models/recommended.onnx`.

All Phase 4 models trained on Modal T4 GPUs. The test set is still locked.

```
modal run modal_train.py --configs p4_s50_long --seeds 0,1,2 --gpu T4 --cpu 2 --workspace <workspace>   # training (add --split full)
python phase4_report.py --int8          # tables, selection, INT8 vs FP32 on validation
python phase4_report.py --bench         # latency / throughput / memory on the idle PC
python phase4_report.py --deploy        # models/: PyTorch, ONNX FP32, ONNX INT8 + manifest
python infer.py --save outputs/inference_demo.png        # offline inference with models/recommended.onnx
```

---

## 1. Where the parameters are, and the design idea

**Most of the baseline's parameters sit in one layer.**
- Of the baseline's 548,615 parameters, **524,416 (95.6 %)** are in the dense layer that reads the flattened 8 × 8 × 64 feature map.
- The three convolutions hold only 23,296.
- The compute is the other way round: about 10 M multiply-accumulates per image, almost all in the convolutions (Phase 1, `outputs/model/parameter_breakdown.csv`).

**So the parameter count can only fall far if the dense layer shrinks.** The dense layer shrinks if its input is pooled to a coarse grid (4 × 4, 2 × 2) or to a single vector (global average pooling, GAP).

**Pooling removes *where* each feature is, and the baseline needs that to regress the centre.** The soft-argmax centre head of Phase 2 solves this:
- the centre comes from a 16 × 16 heat map computed by a 1 × 1 convolution, before any pooling;
- the dense layer only has to predict the class and the size, and neither needs position.

**Every student therefore keeps soft-argmax.** Two ablations test this design choice directly:
- remove soft-argmax from the 25k student;
- then add CoordConv to that ablation.

## 2. Students (all trained with C's 30-epoch recipe)

| ID | Architecture | Parameters | MACs / image | Reduction vs baseline |
|---|---|---|---|---|
| `p4_s150` | 16-32-64 trunk, 4 × 4 pooled grid, dense 128 | 155,206 | 10.18 M | 71.7 % |
| `p4_s75` | 16-32-64, 4 × 4 grid, dense 48 | 72,806 | 10.09 M | 86.7 % |
| `p4_s50` | 16-32-64, 2 × 2 grid, dense 80 | 44,326 | 10.06 M | 91.9 % |
| `p4_s25` | 16-32-64, GAP, dense 32 | 25,606 | 10.05 M | 95.3 % |
| `p4_d25` | deep narrow 8-16-40 (two 3 × 3 convs per block), GAP, dense 32 | 25,910 | 11.37 M | 95.3 % |
| `p4_n7` | narrow 8-16-32, GAP, dense 32 | 7,142 | 2.66 M | 98.7 % |
| `p4_sep` | 16-32-64 with depthwise-separable blocks 2–3, GAP, dense 32 | 5,606 | 1.88 M | 99.0 % |
| `p4_s25_regress` | ablation: `p4_s25` without soft-argmax | 25,607 | 10.03 M | 95.3 % |
| `p4_s25_regress_cc` | ablation: the above + CoordConv | 25,895 | 11.21 M | 95.3 % |

**Training.**
- **Recipe.** All students use C's recipe: 30 epochs, Adam 0.001, cosine decay, batch 64, smooth-L1 (5) + GIoU (2) + cross-entropy. Seeds 0–2.
- **Distillation.** `<student>_kd` adds knowledge distillation from the Phase 3 teacher to the ground-truth losses:
  - KL divergence between temperature-softened class distributions (T = 4, × T², weight 1; Hinton et al., 2015);
  - smooth-L1 between the student's and the teacher's boxes (weight 5).
- **Teacher per split.** A development student learns from the teacher trained on the dev split, so validation images stay unseen. A full-data student learns from the teacher trained on all 6000 images.
- **Teacher outputs are cached.** No augmentation is used, so the teacher's outputs are computed once per run instead of at every step.

## 3. Measurement method (`shapevision/deploy.py`)

| Quantity | Method |
|---|---|
| Parameters | All parameters (`count_parameters`). |
| MACs | Counted analytically with forward hooks: convolutions, dense layers and the soft-argmax sums. FLOPs ≈ 2 × MACs. |
| Theoretical storage | Parameters × 4 bytes (FP32) and × 1 byte (INT8). |
| File sizes | Bytes on disk: the PyTorch `state_dict`, ONNX FP32, and ONNX INT8 (which adds scales and zero points). |
| Latency | Batch 1, 1 thread (`torch.set_num_threads(1)`; ONNX Runtime `intra_op_num_threads = 1`). 50 untimed warm-up runs, then 500 timed runs with `perf_counter_ns`. Median and 95th percentile. Measured on the idle local PC: AMD Ryzen 5 7600X, Windows 11, torch 2.15.0, onnxruntime 1.32.0. |
| Throughput | Images per second at batch 256, median of 20 timed batches. |
| Memory | Peak working set of a fresh process that loads the model and runs 200 single-image inferences, minus its peak after importing the runtime. |
| ONNX | `torch.onnx.export` (torch.export-based, opset 18) with a dynamic batch dimension. Outputs are checked against PyTorch. |
| INT8 | ONNX Runtime static quantisation in QDQ format: per-channel INT8 weights, UINT8 activations, MinMax calibration on 500 **training** images. Only Conv and Gemm are quantised; the soft-argmax tail stays FP32. |

## 4. Selection rules (fixed before any student was trained)

**Recommended model.**
- The smallest model whose mean validation IoU is ≥ 0.90 and within 0.010 of the best model, with validation accuracy ≥ 0.99.
- If none qualifies, the Pareto-front model with the best trade-off is chosen, and the reason is given.

**INT8 deployment.** The INT8 file is deployed if its validation mean IoU is at most 0.005 below FP32 and its accuracy stays ≥ 0.99.

---

## 5. Results: training students directly (validation, seeds 0–2)

All Phase 4 runs trained on Modal T4 GPUs (one T4 + 2 CPU cores per run).

| ID | Parameters | Accuracy | Mean IoU | IoU ≥ 0.75 | Train s (T4) |
|---|---|---|---|---|---|
| teacher `p3_d` (Phase 3) | 596,918 | 0.9997 | **0.9590** ± 0.0004 | 1.000 | 93 |
| C `p3_comb` (Phase 3) | 548,422 | 0.9974 | 0.9309 ± 0.0032 | 0.9998 | — |
| `p4_s150` | 155,206 | 0.9997 | 0.9360 ± 0.0036 | 1.000 | 18 |
| `p4_s75` | 72,806 | 0.9963 | 0.9302 ± 0.0034 | 0.999 | 17 |
| `p4_s50` | 44,326 | 0.9950 | 0.9314 ± 0.0032 | 0.999 | 17 |
| `p4_s25` | 25,606 | **0.7260** ± 0.2730 | 0.9085 ± 0.0154 | 0.988 | 17 |
| `p4_d25` | 25,910 | **0.7223** ± 0.3034 | 0.9201 ± 0.0027 | 0.998 | 22 |
| `p4_n7` | 7,142 | **0.5573** ± 0.1614 | 0.8489 ± 0.0439 | 0.825 | 15 |
| `p4_sep` | 5,606 | **0.4930** ± 0.0538 | 0.8803 ± 0.0243 | 0.943 | 16 |

C's training time is not comparable here: it was trained on a CPU container.

**Localisation survives compression remarkably well.**
- Pooling the 8 × 8 map to a 4 × 4 or 2 × 2 grid costs nothing. With 72–92 % fewer parameters, `p4_s150`, `p4_s75` and `p4_s50` all **match or beat C** (0.930–0.936 against 0.931), because they keep the soft-argmax centre.
- Even 5,606 parameters (`p4_sep`, 99 % fewer than the baseline) give a mean IoU of 0.88, well above the 6-epoch baseline (0.81).

**Classification is what breaks.** Every global-average-pooled student (s25, d25, n7, sep) has at least one seed whose accuracy is far below 0.99 (Section 7). Confusion matrices, precision, recall and F1 of all students: [CLASSIFICATION_METRICS.md](CLASSIFICATION_METRICS.md) (added on 19 December 2026).

### 5.1 Why every student keeps soft-argmax (ablations on `p4_s25`)

| Ablation | Accuracy | Mean IoU | IoU ≥ 0.75 | Δ mean IoU |
|---|---|---|---|---|
| `p4_s25` (soft-argmax centre) | 0.726 | 0.9085 | 0.988 | — |
| `p4_s25_regress`: centre regressed from the pooled vector | 0.995 | **0.3055** | 0.042 | **−0.603 ± 0.085** |
| `p4_s25_regress_cc`: + CoordConv input channels | 0.478 | 0.6926 | 0.401 | +0.387 vs regress, but accuracy collapses |

Global average pooling discards *where* the features are. A centre regressed from the pooled vector is then almost unusable (mean IoU 0.31). Coordinate channels recover part of the position (0.69), but the model then fails at classification. The soft-argmax head reads the centre before pooling, and it is what makes small dense layers possible.

---

## 6. Distillation and the classification plateau

### 6.1 The plateau

In the GAP students, the class cross-entropy stays near ln 3 ≈ 1.10 (chance level) for many epochs while the box losses keep falling ([per-run histories](../outputs/experiments/runs/)). Examples:
- `p4_s25` seed 2 leaves the plateau around epoch 12, reaches 0.95 at epoch 21 and ends at 0.98;
- `p4_s25` seed 0 never escapes (0.44);
- `p4_d25` seed 2 never escapes (0.40).

The box terms (smooth-L1 × 5 + GIoU × 2) dominate the gradient of the small shared trunk. Students that keep a spatial grid (s50 and larger) reach 95 % accuracy by epoch 7–14 on every seed.

### 6.2 Distillation (pre-registered) and a class-loss weight of 5 (amendment, defined before any distilled result)

| Student | Direct | Distilled (`_kd`) | Class weight 5 (`_cls5`) |
|---|---|---|---|
| `p4_s50` | acc 0.995, IoU **0.9314** | acc 0.999, IoU 0.9090 (Δ −0.022, reject) | — |
| `p4_s25` | acc 0.726, IoU 0.9085 | acc 0.990, IoU 0.8702 (Δ −0.038, reject) | acc 0.993, IoU 0.8717 (Δ −0.037, reject) |
| `p4_d25` | acc 0.722, IoU 0.9201 | acc 0.999, IoU 0.8911 (Δ −0.029, reject) | acc 0.999, IoU 0.9018 (Δ −0.018, reject) |
| `p4_n7` | acc 0.557, IoU 0.8489 | acc 0.777, IoU 0.8526 (inconclusive) | acc 0.906, IoU 0.8724 (inconclusive) |
| `p4_sep` | acc 0.493, IoU 0.8803 | acc 0.960, IoU 0.8164 (Δ −0.064, reject) | acc 0.840, IoU 0.8354 (Δ −0.045, reject) |

![Distillation](../outputs/phase4/fig_p4_distillation.png)

**Distillation fixes classification but costs localisation, and so does a larger class weight.** The two interventions act through the same mechanism:
- The soft-label term (KL × T² = 16 × KL) is about 12 at the start of training and still 0.35–1.2 at the end. It is the largest term in the loss.
- Adam normalises each parameter's step, so a larger classification share means a smaller share for the box terms in every shared weight.
- As a result, the distilled `p4_s50` fits boxes worse **even on its training images**: final smooth-L1 0.0008 against 0.0006 direct, and GIoU 0.086 against 0.070.
- The teacher's boxes are no better a target than the labels here: the student's box loss to the teacher (0.0007) equals its loss to the labels (0.0008).

**So, for this task, the class signal is not what limits the small students; their capacity to localise is.** The teacher's soft labels add class information that a 3-class problem with 99.9 % teacher accuracy hardly needs. Better weightings may exist (e.g. a lower temperature or class weight), but none was tried: each variant would be one more comparison on the same validation set.

---

## 7. The recommended model

### 7.1 The training package on the selected student

Following the plan (Section 4 amendment), the training changes kept in Phase 3 (60 epochs, batch size 32) were tested once, as a single change on the selected student `p4_s50`:

| Configuration | Parameters | Accuracy | Mean IoU | IoU ≥ 0.75 | Δ vs `p4_s50` (± 2 SE) | Decision |
|---|---|---|---|---|---|---|
| `p4_s50` | 44,326 | 0.9950 | 0.9314 ± 0.0032 | 0.999 | — | — |
| **`p4_s50_long`** (60 epochs, batch 32) | 44,326 | **0.9990** | **0.9506** ± 0.0027 | **0.9997** | **+0.0191 ± 0.0048** (z = 8.0) | **keep** |

The student gains as much from more optimisation steps as the teacher did. `p4_s50_long` is now within 0.009 of the teacher with **13.5× fewer parameters**.

### 7.2 Selection

**Correction, recorded openly.** `p4_s50` was chosen for the test above with "the best model" read as the best *student*.
- The selection code in [phase4_report.py](../phase4_report.py), written before Phase 4, compares with the best model overall, which is the teacher (0.959).
- Under that reading, before the training-package test, **no** student met the rule, because all were ≥ 0.023 below the teacher. The plan's fallback then applies: a Pareto choice with reasons.
- `p4_s50` is that choice under either reading. It is the smallest model on the accuracy-qualified front with accuracy ≥ 0.99 and mean IoU ≥ 0.90.
  - `p4_s25` and `p4_d25` fail the accuracy guard.
  - Their distilled and class-weighted versions fall below `p4_s50` by 0.03–0.06.

**After the test, the pre-registered rule selects `p4_s50_long` directly.** It is the only eligible model ([selection.json](../outputs/phase4/selection.json)):
- 44,326 parameters, **91.9 % fewer than the baseline**;
- validation mean IoU 0.9506, which is ≥ 0.90 and within 0.010 of 0.9590;
- accuracy 0.999.

![Pareto](../outputs/phase4/fig_p4_pareto.png)

### 7.3 INT8

| Model (dev seeds 0–2) | ONNX FP32 mean IoU | ONNX INT8 mean IoU | Drop | INT8 accuracy | ONNX FP32 file | ONNX INT8 file |
|---|---|---|---|---|---|---|
| **`p4_s50_long`** | 0.9506 | 0.9455 | **0.0051** | 0.999 | 180 kB | 62 kB |
| `p4_s50` | 0.9314 | 0.9292 | 0.0022 | 0.993 | 180 kB | 62 kB |
| `p4_s150` | 0.9360 | 0.9338 | 0.0022 | 1.000 | 613 kB | 171 kB |
| teacher `p3_d` | 0.9590 | 0.9513 | 0.0077 | 0.999 | 2,340 kB | 608 kB |
| `p4_d25` (two convs per block) | 0.9201 | 0.8927 | 0.0274 | 0.721 | 109 kB | 48 kB |

**The INT8 rule fails by 0.0001** (a drop of 0.0051 against a limit of 0.005), so **the deployed model is the ONNX FP32 file**. The INT8 file is shipped as an optional, clearly labelled variant: it is 2.9× smaller, at the cost of about 0.005 IoU. Further quantisation settings were not tried, for the same reason as in Section 6.

**Quantisation hurts more the better and deeper the model.**
- The more precise models lose more: s50_long loses 0.005 against 0.002 for s50.
- Models with two convolutions per block (teacher, d25) lose the most. Their activations pass through twice as many requantisation steps, and the sub-pixel box head has no slack.

**ONNX files carried local paths.** The first exports were larger than their tensors (`p4_s50`: FP32 file +17 %, INT8 file +79 %) because the exporter embeds per-node debug metadata: Python stack traces with the **local file paths of this PC**, FX node text and module names. `deploy.strip_onnx` removes that metadata, the doc strings and the shape annotations. Outputs are unchanged (max difference 5 × 10⁻⁷), and a test checks that no stack trace or path remains.

---

## 8. CPU measurements (local PC, offline)

Measured with `python phase4_report.py --bench` on the idle PC: AMD Ryzen 5 7600X, Windows 11, torch 2.15.0, onnxruntime 1.32.0. Every file is the dev seed-0 model; weights do not change speed or size. The distilled and class-weight-5 variants have exactly their student's architecture, so their speed and size are the same as their student's ([full table](../outputs/phase4/phase4_benchmark.csv)). kB = 1024 bytes.

| Model | Params | MACs | state_dict | ONNX FP32 | ONNX INT8 | PyTorch FP32 median / p95 (ms) | ORT FP32 median / p95 (ms) | ORT INT8 median / p95 (ms) | ORT FP32 throughput (img/s, batch 256) | ORT FP32 memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline `p2_baseline` | 548,615 | 10.55 M | 2,148 kB | 2,146 kB | 550 kB | 0.80 / 1.05 | 0.202 / 0.213 | 0.216 / 0.311 | 5,401 | 10.6 |
| C `p3_comb` | 548,422 | 10.57 M | 2,148 kB | 2,149 kB | 554 kB | 0.86 / 0.96 | 0.217 / 0.236 | 0.213 / 0.222 | 5,027 | 10.4 |
| teacher `p3_d` | 596,918 | 38.88 M | 2,339 kB | 2,340 kB | 608 kB | 1.37 / 1.46 | 0.616 / 0.649 | 0.359 / 0.375 | 1,659 | 11.3 |
| `p4_s150` | 155,206 | 10.18 M | 612 kB | 613 kB | 171 kB | 0.80 / 0.85 | 0.154 / 0.157 | 0.212 / 0.218 | 6,618 | 8.6 |
| `p4_s75` | 72,806 | 10.09 M | 290 kB | 291 kB | 89 kB | 0.82 / 0.86 | 0.150 / 0.180 | 0.212 / 0.226 | 6,487 | 7.5 |
| **`p4_s50_long`** (recommended) | **44,326** | 10.06 M | **179 kB** | **180 kB** | **62 kB** | 0.80 / 0.86 | **0.148 / 0.180** | 0.209 / 0.223 | **6,609** | **7.1** |
| `p4_s25` | 25,606 | 10.05 M | 106 kB | 107 kB | 42 kB | 0.79 / 0.94 | 0.148 / 0.164 | 0.206 / 0.221 | 6,335 | 7.1 |
| `p4_d25` | 25,910 | 11.37 M | 108 kB | 109 kB | 48 kB | 0.72 / 0.77 | 0.238 / 0.251 | 0.354 / 0.366 | 3,646 | 7.7 |
| `p4_n7` | 7,142 | 2.66 M | 33 kB | 35 kB | 24 kB | 0.44 / 0.67 | 0.076 / 0.134 | 0.193 / 0.252 | 11,589 | 6.6 |
| `p4_sep` | 5,606 | 1.88 M | 29 kB | 29 kB | 27 kB | 0.74 / 0.78 | 0.059 / 0.060 | 0.214 / 0.230 | 13,258 | 7.1 |

Latency is per image at batch 1 with 1 thread. Memory is the extra peak working set of a fresh process after it has loaded the runtime. The whole ONNX Runtime process peaks at about 62 MB, against about 207 MB for PyTorch.

![Latency and size](../outputs/phase4/fig_p4_latency_size.png)

**What the measurements show.**
- **Every model is far below the 10 ms target.** The recommended model takes 0.15 ms (p95 0.18 ms) with ONNX Runtime, or 0.8 ms in PyTorch, on one CPU thread.
- **Fewer parameters barely change speed, because speed follows MACs.**
  - The students keep the baseline's convolutional trunk, which does almost all of the ~10 M multiply-accumulates. Removing 92 % of the parameters (the dense layer) makes inference only 1.4× faster (0.148 against 0.202 ms).
  - Only the narrower trunks (n7, sep: 1.9–2.7 M MACs) are clearly faster: 2.7–3.4× faster than the baseline.
  - The two-convolution trunks (teacher, d25) are the slowest.
- **ONNX Runtime is 4–5× faster than PyTorch at batch 1** for the 10 M-MAC models (2.2× for the teacher). At this size, PyTorch's per-call framework overhead dominates.
- **INT8 makes the students slower, not faster** (0.21 against 0.15 ms). The QDQ graph adds quantise and dequantise steps around every layer, and at 10 M MACs that overhead outweighs the cheaper arithmetic. Only the teacher, with 4× the MACs, gains (0.36 against 0.62 ms).
- So INT8's only benefit here is file size: 62 kB instead of 180 kB.

---

## 9. Phase 4 targets — the recommended model (`p4_s50_long`)

| Target | Result | Met? |
|---|---|---|
| < 50k parameters | 44,326 | **yes** |
| ≥ 90 % fewer parameters than the baseline | 91.9 % fewer (548,615 → 44,326) | **yes** |
| FP32 model < 200 KB | 179 kB `state_dict` (183,141 B) and 180 kB ONNX (184,215 B) | **yes** |
| INT8 model < 50 KB | weights 43.3 kB in theory (1 byte per parameter); **ONNX INT8 file 61.5 kB** (62,979 B), of which 48.5 kB are tensors (weights, scales, zero points, the soft-argmax grids) and the rest is the QDQ graph | **file: no** (weights: yes) |
| Mean IoU ≥ 0.90 | validation 0.9506 ± 0.0027 (test: final evaluation) | **yes** (validation) |
| Accuracy ≥ 99 % | validation 0.999 | **yes** (validation) |
| CPU latency < 10 ms | 0.148 ms median, 0.180 ms p95 (ONNX Runtime FP32, 1 thread) | **yes** |

**INT8 file size.** Getting the INT8 *file* under 50 kB would need a model of about 30k parameters or fewer. In this study, no model that small met the accuracy guard together with a mean IoU near 0.95. The deployed file is FP32 anyway (Section 7.3).

---

## 10. Limitations

- **Three seeds per configuration.** `p4_n7_kd` and `p4_n7_cls5` remain inconclusive; their seed-to-seed spread is large.
- **One distillation setting** (T = 4, soft-label weight 1, box weight 5), as pre-registered. A smaller soft-label weight or temperature might avoid the localisation cost (Section 6). This was not tried, to keep the number of validation comparisons fixed.
- **The longer recipe was tested only on the selected student**, as the plan prescribed. The 25k students might also improve with 60 epochs and batch 32, perhaps enough to pass the accuracy guard. That would be the obvious next experiment, but it was not run here.
- **Quantisation was static QDQ** with MinMax calibration only. Other calibrations (percentile, entropy), QOperator format or quantisation-aware training were not explored. On this CPU, INT8 brings no speed benefit for models this small.
- **Speed and memory come from one PC.** Absolute numbers will differ on other CPUs, but the ordering (MACs, not parameters, set speed; ONNX Runtime ≫ PyTorch at batch 1) should hold.
- **Selection-rule wording.** "The best model" in the rule was ambiguous. Section 7.2 records how it was first read, and why the outcome is the same under the reading fixed in code before Phase 4.
- **Test results** for every Phase 2–4 model come from the single final evaluation ([final_evaluation.py](../final_evaluation.py)), after these decisions were frozen.

---

## 11. Test results (single final evaluation, after the freeze)

Each row gives the full-data retrains (6000 images, seeds 0–2) evaluated once on the 1000 test images after the freeze ([test_summary.csv](../outputs/final/test_summary.csv)). The deployed files are the seed-0 models ([test_deployed_models.csv](../outputs/final/test_deployed_models.csv)).

| Model | Params | Validation mean IoU | Test accuracy | Test mean IoU ± SD | Test IoU ≥ 0.75 |
|---|---|---|---|---|---|
| teacher `p3_d` | 596,918 | 0.9590 | 1.0000 | 0.9598 ± 0.0004 | 1.000 |
| `p4_s150` | 155,206 | 0.9360 | 0.9977 | 0.9368 ± 0.0055 | 0.9997 |
| `p4_s75` | 72,806 | 0.9302 | 0.9987 | 0.9346 ± 0.0028 | 0.9997 |
| `p4_s50` | 44,326 | 0.9314 | 0.9977 | 0.9348 ± 0.0022 | 1.000 |
| `p4_s25` | 25,606 | 0.9085 | 0.9547 ± 0.067 | 0.9202 ± 0.0107 | 0.991 |
| `p4_d25` | 25,910 | 0.9201 | 0.7943 ± 0.345 | 0.9334 ± 0.0104 | 1.000 |
| `p4_s50_kd` | 44,326 | 0.9090 | 0.9997 | 0.9079 ± 0.0026 | 0.992 |
| `p4_s25_cls5` | 25,606 | 0.8717 | 0.9983 | 0.9161 ± 0.0071 | 0.997 |
| `p4_d25_cls5` | 25,910 | 0.9018 | 0.9997 | 0.9203 ± 0.0180 | 0.994 |
| **`p4_s50_long`** (recommended) | 44,326 | 0.9506 | **0.9997** | **0.9523 ± 0.0024** | **1.000** |

| Deployed file (seed 0) | Size | Test accuracy | Test mean IoU | Test IoU ≥ 0.5 | Test IoU ≥ 0.75 |
|---|---|---|---|---|---|
| **`models/recommended.onnx`** (deployed, FP32) | 184,215 B | **1.000** | **0.9539** | 1.000 | 1.000 |
| `models/recommended_int8.onnx` (optional) | 62,979 B | 1.000 | 0.9517 | 1.000 | 1.000 |
| `models/teacher.onnx` | 2,395,674 B | 1.000 | 0.9597 | 1.000 | 1.000 |
| `models/teacher_int8.onnx` | 623,031 B | 1.000 | 0.9559 | 1.000 | 1.000 |

**What the test results confirm.**
- **The recommended model meets the accuracy and IoU targets on the test set.** At 44k parameters it gives mean IoU 0.952 (deployed file: 0.954) and accuracy 0.9997–1.000. That is 0.007 below the 597k-parameter teacher and **+0.116 above the baseline** (0.836), with 92 % fewer parameters.
- **The plateau is real on the full data too.** The GAP students still fail on classification for some seeds: `p4_d25` reaches 0.999 and 0.988 on two seeds but 0.396 on the third.
- **Distillation's cost on localisation is confirmed:** `p4_s50_kd` scores 0.908 against 0.935 for `p4_s50`.
- **INT8 costs 0.0022 on the test set,** less than on validation (0.0051). The INT8 decision was made on validation, before the freeze, and is not revisited.
