# Handoff — ECCE4216 Case Study 6: Object Localisation

## Phases 5–8: plan and progress (started 15 Dec 2026)

Rules for this stage:
- No retraining, no new searches and no Modal jobs.
- The frozen models (`outputs/final/decisions_frozen.json`) and the test results stay untouched.
- New ONNX files are only exports of existing frozen checkpoints, and are checked against PyTorch.
- No commit, push or publication without approval.

| Phase | Deliverables | Status |
|---|---|---|
| 5 Verification | `tools/audit_project.py` (recomputes every table number from saved predictions and run records; checks hashes, splits, parameters, sizes, rules, documents, cost, privacy) → `outputs/audit/`; `docs/PHASE_5_VERIFICATION.md` | **done**: 23 pass (two checks added in Phase 9), 1 warning (raw logs hold the home path and Modal account names; packaged copies get redacted), 0 failures |
| 6 Deployment | `shapevision_ai/` engine (numpy + onnxruntime + pillow; no PyTorch), exact `shapes.py` replica with controls, CLI, `models/model_config.json`, `models/MODEL_CARD.md`, comparison and "explain" ONNX exports in `models/extra/`, `requirements-inference.txt`, `requirements-app.txt`, `launch_dashboard.bat`, `predict.bat`, `docs/DEPLOYMENT.md`, 21 engine tests | **done**; package `dist/ShapeVisionAI.zip` (18 MB), tested with the launcher, installed from a wheel folder without a package index, internet blocked |
| 7 Dashboard | Streamlit 1.68 + Plotly 7.2, 9 pages in `dashboard/`; app data compiled by `tools/build_app_data.py` into `dashboard/data/`; 31 app tests (`tests/test_app.py`); browser run and screenshots (`tools/take_screenshots.py` → `docs/screenshots/`); exploratory robustness check (`tools/robustness_check.py`, `docs/ROBUSTNESS.md`) | **done**. Launched and inspected in light and dark mode at 430, 900 and 1440 px; no external requests; 170–470 MB of memory. After any change in `docs/`: rebuild the app data |
| 8 Submission | `submission/ShapeVision_Report.docx` + `.pdf` (6 pages), `ShapeVision_Slides.pptx` + `.pdf` (11 slides + 4 backup, speaker notes), `Presentation_Script.md` (timed script, demo plan, fallback), `figures/`, `source/facts.md` (every number with its source); `docs/VIVA_PREPARATION.md` (53 questions); `dist/ShapeVision_Submission.zip` (49 MB) with manifest | **done**; the team must fill in names and contributions |
| 9 Classification metrics (19 Dec 2026) | `shapevision/classification.py`, `tools/classification_metrics.py` → `outputs/classification/`; `docs/CLASSIFICATION_METRICS.md`; dashboard page "Classification metrics" (`dashboard/views/classification.py`); Table 6 in the report; viva questions 49–53; `tests/test_classification.py` and 5 new app tests; audit checks K1 and K2 | **done**. Calculated from the saved predictions: no training, no new evaluation, no changed decision |

**Status (19 Dec 2026): Phases 1–9 are complete.**
- The decisions are frozen, and the single test evaluation has run: one logged access, `outputs/final/test_access_log.jsonl`.
- Last checks: 91 tests pass (1 skipped by design); audit 23 pass, 1 known warning, 0 failures; frozen files unchanged.
- Phases 1–8 are on GitHub (`main`, merged from `complete-project`). **Phase 9 is not committed yet** (see "Open points for the user").

### What the team still has to do

1. **Report** (`submission/ShapeVision_Report.docx`). The team edits this file by hand, so **it is the master copy: never rebuild it**. `finish_submission.bat` lists what is still open. On 19 Dec a paragraph and Table 6 (classification) were inserted before Section 7; nothing else was touched. The version before that is `dist/backup/ShapeVision_Report_before_classification_2026-12-19.docx`. A contributions section with the AI statement still fits on page 6.
2. **Slides**: replace `[Member 1]` and `[Member 2]` on slide 1 and `[names]` in its notes. The notes are written for two speakers: slides 1 to 6 (4:20) and 7 to 11 (3:40).
3. **After every edit** of the report or the slides: close Word and PowerPoint and double-click `finish_submission.bat`. It makes the PDFs, updates `dist/ShapeVision_Submission.zip` and lists what is still missing.
4. **Read and check.** The brief requires that every member can explain every line. Start with `docs/VIVA_PREPARATION.md`; question 48 (your own work and the use of AI) needs your own answer.
5. **Confirm `baseline.py`** is the file that was distributed (see "Issues requiring attention" below).
6. **Git:** commit Phase 9, and decide whether the report goes into the public repository. See "Open points for the user".

### How the submission files are built

| Step | Command | Result |
|---|---|---|
| 1 | `python tools/build_figures.py` | `submission/figures/` (needs playwright + Edge for the diagrams) |
| 1b | `python tools/classification_metrics.py` | `outputs/classification/` (from the saved predictions; about 15 s) |
| 2 | `python tools/collect_facts.py` | `submission/source/facts.json`, `facts.md` |
| 3 | `node tools/build_report.js`, `node tools/build_slides.js` | `.docx`, `.pptx`, `Presentation_Script.md`. They refuse to overwrite a file that was edited by hand (`tools/keep_edits.js`): `--out <file>` builds a fresh copy elsewhere, `--force` replaces the edited file. They need the npm packages `docx`, `pptxgenjs`, `jszip`; the slides also need `PPTX_THEME_SCRIPT` (a script that writes the theme colours) |
| 4 | `powershell -ExecutionPolicy Bypass -File tools\to_pdf.ps1` | both PDFs (Microsoft Office) |
| 5 | `python tools/build_app_data.py` | `dashboard/data/` (run it after any change in `docs/`, `outputs/` or the PDFs) |
| 6 | `python tools/build_packages.py` | `dist/` (set `AUDIT_PRIVATE_PATTERNS` to the cloud account names first) |

After edits by hand, `finish_submission.bat` replaces steps 4 to 6 (it runs step 4 and `tools/build_packages.py --refresh`).

### Findings of Phases 7 to 9 worth knowing

- **Classification.** The four main models make 0 to 3 mistakes in 3,000 test predictions, all between circle and square, so these metrics cannot rank them. The four smallest compact models are unstable: their macro F1 depends on the seed (25k student on validation: 0.41, 0.75, 0.98). Circles suffer most. An F1 limit of 0.99 instead of the accuracy limit would not have changed a decision. `docs/CLASSIFICATION_METRICS.md`.
- **Not available:** validation predictions of the INT8 files were never saved, only their accuracy and IoU. Nothing depends on them, so nothing was run again.

- **Robustness (exploratory, after the freeze).** With 1.5 times the training noise the recommended model's class accuracy falls to 0.80 ± 0.18 (3 retrains), C's to 0.86 ± 0.12; the teacher stays at 1.00. Compression is not the main cause; the shallow trunk is the likely one. The model selection is unchanged. `docs/ROBUSTNESS.md`.
- **Correction in the registry.** `models/model_config.json` listed the FP32 validation result for the INT8 file. It now shows the INT8 file's own result (0.9455). No frozen file changed (`tools/export_app_models.py --metrics`).
- **Memory.** ONNX Runtime kept 1 GB of work memory with batches of 512; the engine now predicts in chunks of 64, which is also faster.
- **Word limits bitmaps in PDFs to 200 dpi.** The report figures are therefore embedded as SVG drawings.

## Final results (test set, 1000 images)

| Model | Params | Accuracy | Mean IoU | IoU ≥ 0.75 | Size | CPU latency |
|---|---|---|---|---|---|---|
| Controlled baseline (3 seeds) | 548,615 | 0.999 | 0.836 | 0.869 | 2.1 MB | 0.20 ms |
| C: 30 epochs + cosine + soft-argmax + smooth-L1 + GIoU | 548,422 | 0.999 | 0.935 | 1.000 | 2.1 MB | 0.22 ms |
| **Teacher D** (`p3_d`, most accurate) | 596,918 | 1.000 | **0.960** | 1.000 | 2.3 MB | 0.62 ms |
| **Recommended** (`p4_s50_long`; deployed `models/recommended.onnx`, seed 0) | **44,326** | 1.000 | **0.954** (3 seeds: 0.952) | 1.000 | **180 kB** | **0.15 ms** |

Latency: ONNX Runtime FP32, batch 1, 1 thread, Ryzen 5 7600X. Full table: `outputs/final/final_comparison.md`; every attempt: `results_template.csv` (61 rows). Phase documents: `docs/PHASE_2_RESULTS.md`, `docs/PHASE_3_RESULTS.md`, `docs/PHASE_4_RESULTS.md`.

**Phase 4 targets for the recommended model.**
- Met:
  - < 50k parameters;
  - −91.9 % parameters;
  - FP32 file < 200 KB;
  - mean IoU ≥ 0.90 and accuracy ≥ 99 % on validation and on test;
  - latency < 10 ms.
- **Missed: INT8 < 50 KB as a file.** The ONNX INT8 file is 61.5 kB; its weights are 43 kB.
- INT8 also failed its pre-registered deployment rule by 0.0001 (validation drop 0.0051 against a limit of 0.005), so the FP32 file is the deployed model.

## Decisions and corrections a reader should know about

- **Teacher selection** (`outputs/phase3/teacher.json`) follows the plan's rule.
- **Phase 4 selection.** `p4_s50` was first chosen for the training-package test with "best model" read as the best student. The code fixed before Phase 4 compares with the teacher, and under that reading no student qualified, so `p4_s50` became the Pareto choice. After the test, `p4_s50_long` meets the coded rule directly. Recorded in `docs/PHASE_4_RESULTS.md` §7.2 and in `shapevision/experiments.py`.
- **Amendment:** the class-weight-5 students were added after the direct-training results and before any distilled result, to test the classification plateau. They were rejected.
- **ONNX exports** contained local file paths (exporter debug metadata). `deploy.strip_onnx` removes them, and a test guards this.

## Compute and cost

**Where the runs trained:**
- Phase 2 and early Phase 3: Modal CPU containers in the first workspace, which Modal disabled after its $1.00 credit.
- 48 runs of Phase 3 stages A–C: local CPU, kept and labelled `platform: local`.
- Everything from stage D on: **Modal T4 + 2 CPU cores** in the new workspace. This was the cheapest option in a measured benchmark.
- After the user's instruction, nothing trained locally. Local work was limited to inference benchmarks, ONNX export and tests.

**Cost** (Modal billing reports): old workspace $1.21 + new workspace $1.01 = **$2.23 of the $5 budget**. The conservative ledger estimate is $3.31 (`outputs/modal/usage_ledger.jsonl`, with `billing_check` entries).

**Root cause of the "spend limit" refusals at 20:00:** the CLI still used the old profile. After the user's login, the new profile is active. `modal_train.py --workspace <name>` now refuses any other profile, and the profile and container identity are logged in the ledger.

## Resume instructions (for a new session)

1. **Check the code.**
   ```
   .venv\Scripts\python.exe -m unittest discover -s tests       # 91 tests, about 90 s; the test-lock test skips after the freeze (by design)
   .venv\Scripts\python.exe -m shapevision.experiments --check   # configs/ in sync with the registry (60 configurations)
   ```
2. **Do not re-run `final_evaluation.py --evaluate`.** The test set has been used once. `--tables` rebuilds every table from the saved predictions (`outputs/final/test_predictions.npz`) without touching it.
3. **Training (if ever needed):**
   ```
   modal run modal_train.py --configs <a,b> --seeds 0,1,2 [--split full] [--timing] --gpu T4 --cpu 2 --workspace <workspace name>
   ```
   Set `PYTHONIOENCODING=utf-8` first. `enhanced.py --only recommended` reproduces the recommended model end to end on any machine.
4. **Inference:**
   ```
   python infer.py [--model models/recommended.onnx] [--npy images.npy] [--save out.png]
   ```
5. **Dashboard:** `launch_dashboard.bat`, or `streamlit run dashboard/app.py`. Guide: `docs/DEPLOYMENT.md`.

## Open points for the user

- **Git.** The repository on GitHub is **public**. Phases 1–8 were committed on `complete-project` and merged into `main` on GitHub (pull request 1). The local branch `main` is older: update it with `git switch main` and `git pull`.
  - **Phase 9 is not committed.** New: `outputs/classification/`, `dashboard/data/classification/`, `dashboard/views/classification.py`, `shapevision/classification.py`, `tools/classification_metrics.py`, `tests/test_classification.py`, `docs/CLASSIFICATION_METRICS.md`, two screenshots. Changed: the documents, tests, tools and app files named above, and all screenshots (the menu has a new entry).
  - Never use a plain `git add -A`: it would add the report.
  - **Left out on purpose:** the report (`submission/ShapeVision_Report.docx` and `.pdf`), because it carries names and student IDs. To publish it anyway: `git add submission/ShapeVision_Report.docx submission/ShapeVision_Report.pdf`, then commit and push.
  - Left out through `.gitignore`: environments, `dist/`, the 341 experiment checkpoints (0.5 GB; keep them in an archive), development ONNX files, the raw cloud logs and the cost ledger (they name the cloud accounts), and the dashboard's copies of the two PDFs.
  - The compiled `__pycache__` files of the first commit are no longer tracked; they stay on the disk.
- **The INT8 target.** A model small enough for a < 50 KB INT8 file (about 30k parameters) did not reach the accuracy guard with a competitive IoU. The obvious next experiment is the 60-epoch / batch-32 recipe on the 25k students (`docs/PHASE_4_RESULTS.md` §10).
- **The Modal workspace** has no running apps or deployments. Every run was ephemeral (`modal run`); only the run volume `cs6-shapevision-runs` remains, and it can be deleted.

---
# Phase 1 record (unchanged)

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
