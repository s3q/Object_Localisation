# Task 3 — Reproducing the baseline

**Result in one line.** The unchanged `baseline.py` reproduces the reference class accuracy, IoU ≥ 0.5 and parameter count exactly.
- Mean IoU differs by +0.008.
- IoU ≥ 0.75 differs by −0.006, which is 6 of 1000 test images.
- Both differences are smaller than the spread caused by the random seed alone (Section 6).
- Training took 17.6 s instead of about 35 s, because this PC is faster.

**Reproduce** (from the project folder, with the virtual environment active):

```
python baseline.py                                                   # the official baseline, unchanged (about 22 s here)
python reproduce_baseline.py --runs 2 --seeds 0 1 2 3 4 5 6 7 8 9    # two repeat runs + 10-seed study (about 5 min)
python verify_metrics.py                                             # recompute the reported metrics independently (about 25 s)
```

- **`reproduce_baseline.py`**
  - Runs `python baseline.py` as a separate process and saves its console output. It never edits the file.
  - First compares the SHA-256 checksums of `baseline.py` and `shapes.py` with those recorded at the start of Phase 1. It prints a warning if they differ.
  - For the seed study it starts a separate process in which `torch.manual_seed` is replaced by a function that calls the real one with another seed. It then runs the unchanged `baseline.py` in its own folder (`outputs/baseline/seed_runs/seed_k/`), so the official `outputs/` files are not overwritten.
- **`verify_metrics.py`** runs the unchanged baseline once more (in `outputs/baseline/verify_run/`) and recomputes its metrics with separately written code (Section 4).

---

## 1. The original code is unchanged

| File | SHA-256 (identical before and after all runs) |
|---|---|
| `baseline.py` | `1f4f7f199a2fc99086ceef7b99cff6a84dc482ff92ba68b535abd3c5b351e1f0` |
| `shapes.py` | `f2cf329289252bdc0512267ca0c82098835bbef3f4669d55b8b4d7fb6cb0ecad` |

**One thing to check.** `baseline.py` has the file date 15 Dec 13:23 (local time, UTC+4).
- That is about 17 hours later than the other course files (14 Dec 20:41) and about an hour before this work started.
- Its content matches every detail given in the brief, and it reproduces the reference parameter count.
- Even so, please compare it with the copy that was originally distributed.

## 2. Environment

| Item | Value |
|---|---|
| Date of the runs | 15 Dec 2026 |
| Operating system | Windows 11 Pro 10.0.26300 |
| CPU | AMD Ryzen 5 7600X (6 cores, 12 threads); PyTorch uses its AVX-512 kernels |
| Memory | 15.2 GiB |
| GPU | not used (CPU-only PyTorch build, no CUDA device) |
| Python | 3.13.12, in a virtual environment (`.venv`) |
| PyTorch | 2.15.0+cpu, 6 intra-op threads, oneDNN available |
| NumPy, pandas, matplotlib, scikit-learn, SciPy | 2.5.5, 3.1.2, 3.11.2, 1.10.0, 1.18.1 |
| Exact package versions | [`requirements-lock.txt`](../requirements-lock.txt) (`pip freeze`) |
| Random seeds (set inside `baseline.py`) | training images `make_shapes(6000, seed=0)`; test images `make_shapes(1000, seed=1)`; `torch.manual_seed(0)` for the initial weights and the mini-batch order |

The same information is stored in [`outputs/baseline/environment.json`](../outputs/baseline/environment.json). Set-up:

```
python -m venv .venv
.venv\Scripts\activate                 # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt        # or requirements-lock.txt for the exact versions above
```

## 3. Measured results

Console output of `python baseline.py`, identical in both runs ([`run_1.log`](../outputs/baseline/run_1.log)):

| Epoch | Test accuracy | Test mean IoU |
|---|---|---|
| 1 | 0.652 | 0.565 |
| 2 | 0.986 | 0.727 |
| 3 | 0.995 | 0.776 |
| 4 | 0.999 | 0.798 |
| 5 | 0.999 | 0.823 |
| 6 | 1.000 | 0.838 |

Final metrics on the 1000 test images, after epoch 6:

| Metric | Run 1 | Run 2 |
|---|---|---|
| Class accuracy | 1.0 | 1.0 |
| Mean IoU | 0.8385 | 0.8385 |
| IoU ≥ 0.5 | 0.99 | 0.99 |
| IoU ≥ 0.75 | 0.868 | 0.868 |
| Training time (s) | 17.6 | 17.5 |
| Parameters | 548,615 | 548,615 |
| Whole process, including imports and data generation (s) | 22.5 | 22.2 |

**Repeatability.**
- The two runs printed identical epoch lines and identical final metrics. Only the time differs.
- A third run, inside `verify_metrics.py`, gave the same metrics again.
- On this computer and software, the baseline is deterministic.

![Test mean IoU per epoch, drawn by baseline.py](../outputs/baseline_iou.png)

*This figure is drawn by the unchanged `baseline.py` ([`outputs/baseline_iou.png`](../outputs/baseline_iou.png)), so it keeps the baseline's own plotting style.*

- **Classification is learned quickly:** accuracy is 0.652 after one epoch and 0.986 after two.
- **Localisation improves more slowly:** mean IoU gains +0.162, +0.049, +0.022, +0.025 and +0.015 in epochs 2 to 6.

## 4. Independent check of the reported metrics

`verify_metrics.py` recomputes the metrics from the baseline's own final-epoch test predictions with separately written code. It uses an IoU function in double precision and counts the parameters from the layer sizes. Results are in [`metric_verification.json`](../outputs/baseline/metric_verification.json).

| Metric | Reported by `baseline.py` | Recomputed | Count |
|---|---|---|---|
| Class accuracy | 1.0 | 1.0 | 1000 of 1000 correct |
| Mean IoU | 0.8385 | 0.8385 | — |
| IoU ≥ 0.5 | 0.99 | 0.99 | 990 of 1000 |
| IoU ≥ 0.75 | 0.868 | 0.868 | 868 of 1000 |
| Parameters | 548,615 | 548,615 (all trainable) | — |

- The double-precision IoU and `shapes.iou` (single precision) differ by at most 8 × 10⁻⁷ per image. No image changes side of the 0.5 or 0.75 threshold.
- The parameter count also agrees with the per-layer formulas in [`MODEL_UNDERSTANDING.md`](MODEL_UNDERSTANDING.md#5-parameter-count).
- **Training time** can only be re-measured, not recomputed.
  - The baseline's clock starts after data generation and includes the six test evaluations.
  - Across all 13 runs of `baseline.py` on this PC (2 official, 10 seeds, 1 verification), it ranged from 17.5 to 18.7 s.

## 5. Comparison with the lecturer's reference

| Metric | Reference | Measured (run 1) | Difference |
|---|---|---|---|
| Class accuracy | 1.000 | 1.000 | 0 |
| Mean IoU | 0.8305 (brief: 0.831) | 0.8385 | +0.008 |
| IoU ≥ 0.5 | 0.990 | 0.990 | 0 |
| IoU ≥ 0.75 | 0.874 | 0.868 | −0.006 (6 of 1000 test images) |
| Training time | about 35 s, laptop CPU | 17.6 s, desktop CPU | −17.4 s |
| Parameters | 548,615 | 548,615 | 0 |

**Where the reference is kept.**
- The reference values come from `Project_Brief.md` Section 3 and row 0 of the original `results_template.csv`.
- Both are preserved unchanged in [`reference_results.json`](../outputs/baseline/reference_results.json) and [`results_template_original.csv`](../outputs/baseline/results_template_original.csv).
- Row 0 of [`results_template.csv`](../results_template.csv) now holds the measured values.

**Verdict: reproduced.**
- Three metrics agree exactly.
- The other two differ by less than one standard deviation of the seed-to-seed spread (Section 6).
- The time differs because of the hardware.

**Why mean IoU and IoU ≥ 0.75 differ slightly.**
1. **The data are almost certainly the same.** The images come from NumPy with fixed seeds. The SHA-256 fingerprints of the arrays are in [`dataset_stats.json`](../outputs/dataset/dataset_stats.json), so anyone can check this.
2. **The floating-point arithmetic differs.**
   - `torch.manual_seed(0)` fixes the initial weights and the batch order.
   - The exact result of every convolution and matrix product still depends on the PyTorch version, the maths library (oneDNN/MKL), the CPU instruction set (AVX-512 here) and the number of threads. These change the order in which numbers are added.
   - The differences start in the last digits and grow through 564 non-linear updates into a slightly different final network.
   - PyTorch's documentation states that completely reproducible results are not guaranteed across releases or platforms ([PyTorch: Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)).
   - The brief does not state the lecturer's PyTorch version or CPU, so the exact cause cannot be isolated.
3. **The difference is within the noise.**
   - Changing only the PyTorch seed moves mean IoU by SD 0.013, and IoU ≥ 0.75 by SD 0.040 (40 test images).
   - Every reference value lies inside the range of the 10 seeds.
   - The brief itself warns that differences of one or two test samples may be noise (Section 4, rule 6).

**Why the time differs.**
- The reference was measured on an unspecified laptop CPU; the docstring of `baseline.py` even says "about 1 minute". This PC has a 6-core desktop CPU with AVX-512.
- Training time describes the computer as much as the model, so Phase 2 must compare times measured on the same computer.

## 6. Seed sensitivity (descriptive only)

**Why.** One training run is one sample from a random process, because the initial weights and the batch order are random. To judge whether a difference such as +0.008 matters, we need to know how much results vary from run to run.

**How.**
- The data and code are unchanged; only the PyTorch seed changes (0–9).
- Seed 0 reproduces the official run exactly, which validates the method.
- Each run is evaluated on the test set exactly as `baseline.py` does.
- These numbers only describe variability. They were **not** used to choose anything, and no "best seed" is selected, because that would be tuning on the test set.

| PyTorch seed | Class accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Training time (s) |
|---|---|---|---|---|---|
| 0 (= official run) | 1.0 | 0.8385 | 0.99 | 0.868 | 17.7 |
| 1 | 0.999 | 0.8363 | 0.99 | 0.881 | 18.0 |
| 2 | 1.0 | 0.8121 | 0.989 | 0.801 | 18.1 |
| 3 | 0.995 | 0.8085 | 0.983 | 0.781 | 17.8 |
| 4 | 1.0 | 0.8285 | 0.995 | 0.878 | 18.5 |
| 5 | 1.0 | 0.8056 | 0.989 | 0.783 | 18.5 |
| 6 | 0.997 | 0.8203 | 0.993 | 0.839 | 17.9 |
| 7 | 1.0 | 0.8451 | 0.992 | 0.887 | 17.9 |
| 8 | 1.0 | 0.8287 | 0.992 | 0.849 | 17.8 |
| 9 | 0.999 | 0.8176 | 0.985 | 0.836 | 18.2 |
| **Mean ± SD** | **0.999 ± 0.0017** | **0.8241 ± 0.0134** | **0.9898 ± 0.0036** | **0.8403 ± 0.0401** | |
| Range | 0.995–1.0 | 0.8056–0.8451 | 0.983–0.995 | 0.781–0.887 | 17.7–18.5 |
| Reference inside the range? | yes (1.0) | yes (0.8305) | yes (0.99) | yes (0.874) | — |

Test mean IoU after each epoch, as printed by `baseline.py` (3 decimals):

| Seed | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Change 5→6 |
|---|---|---|---|---|---|---|---|
| 0 | 0.565 | 0.727 | 0.776 | 0.798 | 0.823 | 0.838 | +0.015 |
| 1 | 0.630 | 0.716 | 0.782 | 0.797 | 0.820 | 0.836 | +0.016 |
| 2 | 0.648 | 0.741 | 0.783 | 0.801 | 0.829 | 0.812 | −0.017 |
| 3 | 0.632 | 0.708 | 0.747 | 0.767 | 0.811 | 0.808 | −0.003 |
| 4 | 0.678 | 0.741 | 0.797 | 0.800 | 0.826 | 0.829 | +0.003 |
| 5 | 0.659 | 0.692 | 0.762 | 0.774 | 0.810 | 0.806 | −0.004 |
| 6 | 0.670 | 0.735 | 0.790 | 0.768 | 0.836 | 0.820 | −0.016 |
| 7 | 0.631 | 0.761 | 0.818 | 0.827 | 0.835 | 0.845 | +0.010 |
| 8 | 0.633 | 0.754 | 0.783 | 0.784 | 0.826 | 0.829 | +0.003 |
| 9 | 0.633 | 0.693 | 0.786 | 0.794 | 0.778 | 0.818 | +0.040 |
| **Mean** | **0.638** | **0.727** | **0.782** | **0.791** | **0.819** | **0.824** | **+0.005** |

**Observations.**
- **IoU ≥ 0.75 is the most seed-sensitive metric.**
  - Its SD (0.040) is 11 times that of IoU ≥ 0.5 (0.0036).
  - A single-seed difference of a few hundredths in IoU ≥ 0.75 can come from the seed alone.
- **The last epoch does not always help.**
  - With seed 0, mean IoU rose by 0.015 in epoch 6, but it fell in 4 of the 10 seeds (by up to 0.017).
  - On average it rose by only 0.005, less than the seed-to-seed SD.
  - One possible explanation, still to be tested, is the constant learning rate, which keeps the weights moving until the end.
- **Accuracy converges quickly in every seed.** After epoch 1 it ranges from 0.494 to 0.656 across seeds. From epoch 3 onwards every seed is at 0.984 or above.
- **The SD itself is uncertain**, because there are only 10 runs. Under a normal assumption, the 95 % interval for the true SD runs from about 0.7 to 1.8 times the estimate.

**Consequences for Phase 2.**
- Compare enhancements over several seeds, or with cross-validation on the training data, and report mean ± SD.
- Base any decision about longer training on a **validation** curve, not on this test curve.

## 7. Methodological concerns (behaviour preserved, not changed)

1. **The test set is evaluated after every epoch.**
   - `baseline.py` predicts the 1000 test images after each epoch, prints accuracy and mean IoU, and plots the curve.
   - This was kept unchanged, because Task 3 is to reproduce the baseline as given.
   - It does not leak information into the weights: evaluation runs without gradients and never feeds back into training. The reported numbers are those of the last epoch, not the best one.
   - The risk lies in how the curve is used. Choosing the number of epochs, the learning rate or any other setting from it would be tuning on the test set.
   - In this project nothing was chosen from it. In Phase 2 the same curve must be computed on a validation split taken from the 6000 training images.
2. **Only one seed per configuration.** See Section 6.
3. **No validation split.** The baseline trains on all 6000 training images. Phase 2 needs a held-out validation part or cross-validation (brief, Section 4, rules 1–2).
4. **Training time depends on the hardware and includes evaluation.**
   - It cannot be compared across computers.
   - In Phase 2, time all models on the same PC and repeat the runs.
   - Where possible, report training time and evaluation time separately.
5. **The box metrics ignore the class.** IoU is counted even when the class is wrong. With accuracy 1.000 this makes no difference here, but it could matter for a model that lowers the accuracy.
6. **Rounding.** Epoch lines are printed with 3 decimals and final metrics with 4, so smaller differences are invisible.
7. **Results depend on the software and the CPU** (Section 5). This is why `requirements-lock.txt` and `environment.json` record them.

## 8. Output files

| File | Content |
|---|---|
| `outputs/baseline_results.json`, `outputs/baseline_iou.png` | written by `baseline.py` itself (last official run) |
| `outputs/baseline/run_1.log`, `run_2.log` | full console output, with the command, working folder and process time |
| `outputs/baseline/run_1_results.json`, `run_2_results.json` | parsed final metrics and epoch lines |
| `outputs/baseline/comparison.csv` | reference vs measured |
| `outputs/baseline/reference_results.json` | the lecturer's values, preserved |
| `outputs/baseline/results_template_original.csv` | byte-identical copy of the original results template |
| `outputs/baseline/reproduction_summary.json` | command, repeatability check, times |
| `outputs/baseline/environment.json` | software, hardware, seeds, checksums |
| `outputs/baseline/seed_sensitivity.csv`, `seed_sensitivity.json` | per-seed results, epoch lines and statistics |
| `outputs/baseline/seed_runs/seed_k/` | console log and the baseline's own outputs for each seed |
| `outputs/baseline/metric_verification.json`, `outputs/baseline/verify_run/` | independent recomputation of the metrics |

---

*Prepared with AI assistance (Claude, Anthropic). Every number is copied from the files listed above; see [`HANDOFF.md`](../HANDOFF.md) for the contribution statement.*
