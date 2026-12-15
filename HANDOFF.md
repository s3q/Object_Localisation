# Phase 1 handoff — ECCE4216 Case Study 6: Object Localisation

**Status (15 Dec 2026).** Tasks 1–3 are complete and verified. Phase 2 (Task 4 enhancements, Task 5 report) has **not** been started and is waiting for approval.

---

## 1. Completed work

| Step | Outcome | Details |
|---|---|---|
| Environment | Python 3.13.12 virtual environment; `requirements.txt` installed; exact versions locked | [`requirements-lock.txt`](requirements-lock.txt) |
| Task 1: data set | `analysis.py`: 7 figures, all statistics as JSON/CSV; all 13 integrity checks pass | [`docs/DATASET_ANALYSIS.md`](docs/DATASET_ANALYSIS.md) |
| Task 2: code and model | Line-by-line explanation. Shapes, parameters, losses, IoU and NMS checked by `inspect_model.py` | [`docs/MODEL_UNDERSTANDING.md`](docs/MODEL_UNDERSTANDING.md) |
| Task 3: baseline | Unchanged `baseline.py` run twice with identical results, re-checked independently, compared with the reference, plus a 10-seed study | [`docs/BASELINE_RESULTS.md`](docs/BASELINE_RESULTS.md) |
| Report questions 1–5 | Answered with figures, numbers and simple maths | [`docs/REPORT_QUESTIONS.md`](docs/REPORT_QUESTIONS.md) |
| `results_template.csv` | Row 0 now holds the measured baseline | Original row kept in `outputs/baseline/` |

## 2. Key results

| Metric | Lecturer's reference | Measured here (unchanged `baseline.py`) | 10 PyTorch seeds, mean ± SD (range) |
|---|---|---|---|
| Class accuracy | 1.000 | 1.000 | 0.999 ± 0.0017 (0.995–1.0) |
| Mean IoU | 0.8305 | 0.8385 | 0.8241 ± 0.0134 (0.8056–0.8451) |
| IoU ≥ 0.5 | 0.990 | 0.990 | 0.9898 ± 0.0036 (0.983–0.995) |
| IoU ≥ 0.75 | 0.874 | 0.868 | 0.8403 ± 0.0401 (0.781–0.887) |
| Training time | about 35 s (laptop CPU) | 17.6 s (AMD Ryzen 5 7600X) | 17.7–18.5 s |
| Parameters | 548,615 | 548,615 | 548,615 |

**Reproduction.**
- The baseline is reproduced.
- The two small differences (+0.008 mean IoU; −6 of 1000 images at IoU ≥ 0.75) are smaller than one seed SD.
- They are consistent with floating-point differences between PyTorch versions and CPUs.

**Data set.**
- 6000 training and 1000 test images of 64 × 64 px, one channel, float32 intensities in [0, 1.2].
- No missing or invalid values, and every box lies inside its image.
- The classes are balanced (2003 / 2015 / 1982; χ² p = 0.87).
- Width = height for every box, so the label has only 3 independent numbers.
- Objects are clearly visible (contrast-to-noise ratio 4.8–11.8), and clutter is faint.
- The difficulty is *precise* localisation of small objects, not finding them.

**Model.**
- 95.6 % of the 548,615 parameters sit in the 4096 → 128 dense layer, which does only 5 % of the computation.
- At the first step the weighted box loss gives the shared layers a 6.7 times larger gradient than the class loss.

**Metrics.** IoU ≥ 0.75 is the most seed-sensitive metric. Its SD is 11 times that of IoU ≥ 0.5.

## 3. How to reproduce everything

```
python -m venv .venv
.venv\Scripts\activate                 # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt        # exact versions: pip install -r requirements-lock.txt

python analysis.py                     # Task 1, ~11 s            -> outputs/dataset/
python inspect_model.py                # Task 2, ~6 s, no training -> outputs/model/
python baseline.py                     # Task 3, official baseline, unchanged, ~22 s -> outputs/
python reproduce_baseline.py --runs 2 --seeds 0 1 2 3 4 5 6 7 8 9   # Task 3 checks, ~5 min -> outputs/baseline/
python verify_metrics.py               # Task 3, independent metric check, ~25 s -> outputs/baseline/
```

Times were measured on the project PC (AMD Ryzen 5 7600X, Windows 11, CPU only).

## 4. Files

**Created**

| File | Purpose |
|---|---|
| `analysis.py` | Task 1: data-set statistics and the 7 figures |
| `inspect_model.py` | Task 2: shape trace, parameter count, loss/IoU/NMS examples, 2 figures (no training) |
| `reproduce_baseline.py` | Task 3: runs `baseline.py` unchanged, saves logs, compares with the reference, runs the seed study |
| `verify_metrics.py` | Task 3: recomputes the reported metrics with separately written code |
| `plot_style.py` | Shared figure style: colours, fonts, 300 dpi |
| `requirements-lock.txt` | Exact package versions (`pip freeze`) |
| `docs/DATASET_ANALYSIS.md`, `docs/MODEL_UNDERSTANDING.md`, `docs/BASELINE_RESULTS.md`, `docs/REPORT_QUESTIONS.md` | Documentation for Tasks 1–3 and the report questions |
| `HANDOFF.md` | This file |
| `outputs/dataset/` | 7 figures (PNG, 300 dpi), `dataset_stats.json`, 6 CSV files |
| `outputs/model/` | 2 figures, `model_inspection.json`, `shape_trace.csv`, `parameter_breakdown.csv` |
| `outputs/baseline/` | Logs, results, comparison, preserved reference, environment, seed study, metric verification |
| `outputs/baseline_results.json`, `outputs/baseline_iou.png` | Written by `baseline.py` itself |
| `.venv/` | Virtual environment (about 1.1 GB; not for submission) |

**Modified.** `results_template.csv`, row 0 only, now holds the measured values. The original file is kept byte-identical in `outputs/baseline/results_template_original.csv`.

**Unchanged.**
- `baseline.py` and `shapes.py` were checked by SHA-256 at the start and at the end of Phase 1.
- `requirements.txt` was also checked by SHA-256.
- `Project_Brief.md` and `Project_Brief.pdf` were not modified (their file dates are unchanged).

## 5. Methodological limitations

1. **The baseline evaluates the test set after every epoch** and plots it. This was kept unchanged, and nothing was chosen from it. In Phase 2 every choice must come from validation data.
2. **The baseline uses one seed.** IoU ≥ 0.75 varies with SD 0.040 between seeds, so single-run comparisons of a few hundredths are unreliable.
3. **There is no validation split yet.** All 6000 training images are used for training.
4. **The seed study is evaluated on the test set**, exactly like the baseline itself. It is descriptive only: no seed or setting was selected from it.
5. **Training time depends on the hardware** and includes the per-epoch test evaluations.
6. **The cause of the small reference discrepancy cannot be isolated**, because the lecturer's PyTorch version and CPU are not stated.
7. **The Task 1 difficulty indicators are heuristics** computed from the ground truth. They are hypotheses about difficulty, not measured model failures.
8. **The data are synthetic.** Conclusions describe this generator, not real photographs.

## 6. Issues requiring attention

1. **`baseline.py` file date.**
   - The file is dated 15 Dec 13:23 (local time), 17 hours after the other course files and about an hour before Phase 1 started.
   - Its content matches the brief and reproduces the parameter count exactly.
   - Please confirm it is the copy that was originally distributed.
2. **The virtual environment is inside OneDrive.** `.venv/` is about 1.1 GB and will be synchronised. Consider recreating it outside OneDrive, or excluding it from sync. Never submit it.
3. **The project folder is not a Git repository.** Version control would make Phase 2 attempts traceable. Suggested `.gitignore` entries: `.venv/`, `__pycache__/`.
4. **Which numbers to cite.** Cite the measured values in the report, mention the reference, and explain the difference ([`BASELINE_RESULTS.md`](docs/BASELINE_RESULTS.md) §5).

## 7. Outstanding tasks (Phase 2, not started)

- **Checkpoint progress note** (brief, days 6–7): the baseline results and the three planned enhancements.
- **Task 4**:
  - at least three enhancements from at least two categories, each evaluated under the fair-comparison rules and kept or rejected;
  - every attempt recorded in `results_template.csv`, including failures;
  - a final combined model in `enhanced.py`.
- **Task 5**: a report of at most 6 pages, an 8-minute presentation, and the contribution of each member.

## 8. Recommended next steps (proposals for approval; nothing implemented)

1. **Fix the evaluation protocol first.**
   - Hold out a stratified validation split from the 6000 training images (for example 1000), or use k-fold cross-validation.
   - Run every configuration, including the baseline, with several PyTorch seeds (for example 3–5) and report mean ± SD.
   - Use the test set only once per final configuration.
2. **Measure the weaknesses on the validation split.** Plot IoU against size, contrast, clutter, class and border margin to test the Task 1 hypotheses.
3. **Choose enhancements that target the measured weaknesses.** None of these has been tested. Candidates consistent with Phase 1:
   - a learning-rate schedule with more epochs (the last-epoch change varies with the seed);
   - an IoU-based box loss such as GIoU or DIoU (smooth-L1 ignores object size, while IoU ≥ 0.75 is hardest for small objects);
   - a tuned box-loss weight (5 is hand-chosen);
   - CoordConv or global average pooling, or a smaller dense layer (95.6 % of the parameters);
   - box-consistent augmentation.
4. **Time all models on the same PC**, repeating runs where possible.

**Pitfalls found in Phase 1 that apply to Phase 2.**
- **Never generate training or validation data with `seed=1`.** `make_shapes(n, seed=1)` reproduces the test images, for any `n`. Extra training images need a new seed.
- **Horizontal flips** must map the label as **x-centre′ = 63/64 − x-centre**, not 1 − x-centre.
  - The generator puts pixel centres at whole-number coordinates 0–63 and divides by 64, and `np.flip` sends column *i* to 63 − *i*.
  - Using 1 − x-centre shifts every flipped box by exactly 1 px. That alone limits the IoU to 0.818 for a 10-px box and 0.895 for an 18-px box. This was checked numerically.
- **Vertical flips** turn the upward-pointing triangles upside down. That is a shape that never occurs in the data.
- **Do not read epochs or settings from the baseline's test curve** ([`BASELINE_RESULTS.md`](docs/BASELINE_RESULTS.md) §7).

## 9. AI assistance and reused code

- **Tool.** Claude Code (Anthropic), model Claude Opus 5.5, used on 15 Dec 2026 inside VS Code.
- **What the AI did.**
  - Created the virtual environment and installed the requirements.
  - Wrote `analysis.py`, `inspect_model.py`, `reproduce_baseline.py`, `verify_metrics.py` and `plot_style.py`, and ran them.
  - Drafted the four documents in `docs/` and this handoff.
  - Wrote the measured values into row 0 of `results_template.csv`.
- **What it did not do.** It did not modify `baseline.py` or `shapes.py`, did not use the test set to choose anything, and did not implement any enhancement.
- **Reused code.** No code was copied from external sources. The scripts use only public library APIs (NumPy, pandas, matplotlib, PyTorch).
  - Standard methods were written from their textbook definitions: greedy NMS, IoU, the Kolmogorov–Smirnov statistic, the correlation ratio η² and the χ² goodness-of-fit test.
  - Two techniques were written for this project. The generator "replay" in `analysis.py` re-draws the generator's random numbers to recover the masks, contrast and clutter. `inspect_model.py` loads only the `Localiser` class from `baseline.py` (AST loading).
  - The figure colours follow a colour-blind-safe palette suggested by the assistant's charting guidelines and checked with its palette validator. No code from that tooling is included in the repository.
- **Concepts cited** in [`REPORT_QUESTIONS.md`](docs/REPORT_QUESTIONS.md): PASCAL VOC, COCO, Fast R-CNN, Adam, GIoU and DIoU.
- **Responsibility.** The brief (Section 10) requires that every team member can explain every line submitted. Before submission the team should:
  - read and run every script, and check the numbers against `outputs/`;
  - rewrite the explanations in their own words;
  - acknowledge the AI assistance in the report.
