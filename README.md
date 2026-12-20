# ShapeVision — CNN object localisation (ECCE4216 Case Study 6)

This project classifies and localises one object (circle, square or triangle) in 64 × 64 greyscale images. It starts from the course baseline (`baseline.py`, 548,615 parameters) and builds:
- a more accurate model;
- an ultra-lightweight model that runs offline on a CPU.

The method is documented phase by phase in `docs/`. Every number in those documents was measured; none is estimated.

| You want to | Open |
|---|---|
| read the report (6 pages) | `submission/ShapeVision_Report.pdf` (editable: `.docx`); not in the public repository, because it carries names and student IDs |
| see the talk (8 minutes) | [submission/ShapeVision_Slides.pptx](submission/ShapeVision_Slides.pptx), [script and demo plan](submission/Presentation_Script.md) |
| try the models | double-click `launch_dashboard.bat` (details: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)) |
| prepare for questions | [docs/VIVA_PREPARATION.md](docs/VIVA_PREPARATION.md) |
| see every attempt | [results_template.csv](results_template.csv) |

## Results at a glance

All rows below are **test-set** results (1000 images, `make_shapes(1000, seed=1)`), from one logged evaluation after every decision was frozen on validation data.
- **Training time:** training-loop seconds on all 6000 training images, measured on a Modal T4 GPU with 2 CPU cores, except the two reference rows.
- **Latency:** ONNX Runtime FP32 at batch 1 on one thread of an AMD Ryzen 5 7600X (median).
- **Size:** the ONNX file (FP32, or INT8 where stated); parameters × 4 bytes for rows without an exported file.
- **Full table:** [outputs/final/final_comparison.md](outputs/final/final_comparison.md) has every configuration.

| Model | Params | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Training time | Size | CPU latency |
|---|---|---|---|---|---|---|---|---|
| Lecturer reference | 548,615 | 1.000 | 0.8305 | 0.990 | 0.874 | 35 s (laptop CPU) | 2,143 kB | — |
| Reproduced baseline (`baseline.py`, seed 0) | 548,615 | 1.000 | 0.8385 | 0.990 | 0.868 | 17.6 s (local CPU) | 2,143 kB | — |
| Controlled baseline (3 seeds) | 548,615 | 0.999 | 0.8364 | 0.989 | 0.869 | 3.5 s | 2,147 kB | 0.20 ms |
| Best single change: 30 epochs (3 seeds) | 548,615 | 1.000 | 0.8863 | 0.998 | 0.967 | 13.7 s | 2,143 kB | — |
| Combined C: 30 epochs + cosine + soft-argmax + smooth-L1 + GIoU (3 seeds) | 548,422 | 0.999 | 0.9347 | 1.000 | 1.000 | 22.0 s | 2,149 kB | 0.22 ms |
| **Most accurate: teacher D** = C + 2 convs/block + 60 epochs + batch 32 (3 seeds) | 596,918 | **1.000** | **0.9598** | 1.000 | 1.000 | 100 s | 2,340 kB | 0.62 ms |
| Compact, trained directly: `p4_s50` (3 seeds) | 44,326 | 0.998 | 0.9348 | 1.000 | 1.000 | 22.8 s | 180 kB | 0.15 ms |
| Compact, distilled from D: `p4_s50_kd` (3 seeds) | 44,326 | 1.000 | 0.9079 | 1.000 | 0.992 | 21.7 s | 180 kB | 0.15 ms |
| Quantised: recommended model, ONNX INT8 (seed 0) | 44,326 | 1.000 | 0.9517 | 1.000 | 1.000 | 66.6 s | 62 kB | 0.21 ms |
| **Recommended: `p4_s50_long`, deployed ONNX FP32** (seed 0) | **44,326** | **1.000** | **0.9539** | 1.000 | **1.000** | 66.6 s | **180 kB** | **0.15 ms** |

The recommended model's mean over 3 seeds is 0.9523 ± 0.0024 (accuracy 0.9997).

**In short.**
- **Accuracy:** the teacher raises test mean IoU from 0.836 to **0.960**, and IoU ≥ 0.75 from 0.87 to **1.00**.
- **Size:** the recommended model reaches **0.954** (teacher: 0.960) with **92 % fewer parameters** (44k). It runs in **0.15 ms** per image on one CPU thread, fully offline, from a 180 kB file.
- **What made the difference:**
  - a soft-argmax centre head, which reads the centre from a heat map and lets the dense layer shrink;
  - cosine learning-rate decay;
  - a GIoU term;
  - more optimisation (60 epochs, batch 32).
- **What did not help:**
  - knowledge distillation, which fixes the small models' classification but costs localisation;
  - BatchNorm;
  - flips;
  - INT8 (no speed gain at this size; the 62 kB file loses 0.005 validation IoU, so it is optional).
- **Classification:** the four main models name the shape almost perfectly. Their macro F1 on the test set is 0.9990 to 1.0000, and all six mistakes in 12,000 predictions confuse a circle and a square. The compact models with 26k parameters or fewer fail in some training runs ([docs/CLASSIFICATION_METRICS.md](docs/CLASSIFICATION_METRICS.md), calculated after the freeze from the saved predictions).
- **Known limit:** the models are specialists. With 1.5 times the training noise, the recommended model's class accuracy falls to 0.80 ± 0.18; the teacher stays at 1.00 ([docs/ROBUSTNESS.md](docs/ROBUSTNESS.md), exploratory, after the freeze).

Details: [docs/PHASE_2_RESULTS.md](docs/PHASE_2_RESULTS.md), [docs/PHASE_3_RESULTS.md](docs/PHASE_3_RESULTS.md), [docs/PHASE_4_RESULTS.md](docs/PHASE_4_RESULTS.md).

**Dashboard and offline inference** (no PyTorch, no internet):
```
launch_dashboard.bat                             # Windows: 9-page dashboard at http://localhost:8501
streamlit run dashboard/app.py                   # any system, after pip install -r requirements-app.txt
python -m shapevision_ai predict --image x.png   # command line
python infer.py                                  # models/recommended.onnx on 8 new demo images
```

## Set-up (Windows, Python 3.13)

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt     # exact versions: requirements-lock.txt
.venv\Scripts\python.exe -m pip install -r requirements-app.txt # dashboard
.venv\Scripts\python.exe -m unittest discover -s tests          # 91 tests, about 90 s
```

- `baseline.py` and `shapes.py` are the unchanged course files.
- The training data are generated on the fly with `make_shapes(6000, seed=0)`, and the test data with `make_shapes(1000, seed=1)`.

## Running things

| Task | Command |
|---|---|
| Course baseline (Phase 1) | `python baseline.py` |
| Data analysis / model inspection (Phase 1) | `python analysis.py`, `python inspect_model.py`, `python reproduce_baseline.py` |
| Train on Modal (how this project's models were trained) | `modal run modal_train.py --configs p3_comb --seeds 0,1,2 --gpu T4 --cpu 2 [--split full] [--dry-run]` |
| One experiment, local CPU or GPU | `python run_experiments.py p3_comb --seeds 0 1 2` |
| Several experiments in parallel, local CPU | `python run_experiments.py p4_s25@0,1,2 p4_n7@0 --workers 6 --threads 2` |
| Retrain on all 6000 training images | `python run_experiments.py p3_comb --seeds 0 1 2 --split full` |
| Phase reports (tables, figures) | `python phase2_report.py`, `python phase3_report.py`, `python phase4_report.py [--int8] [--bench] [--deploy]` |
| Freeze decisions, then the single test evaluation | `python final_evaluation.py --freeze` then `python final_evaluation.py --evaluate` |
| Rebuild final tables (no new test access) | `python final_evaluation.py --tables` |
| Enhanced pipeline end to end (train, export, evaluate) | `python enhanced.py --only recommended` (or all: `python enhanced.py`) |
| Offline inference on new images | `python infer.py --save outputs/inference_demo.png` (default model: `models/recommended.onnx`) |
| Configuration files in sync with the registry | `python -m shapevision.experiments --check` |
| Confusion matrices, precision, recall and F1 from the saved predictions (no new test access) | `python tools/classification_metrics.py` |
| Verify every reported number (read-only) | `python tools/audit_project.py` |
| Rebuild the dashboard data after a change in `docs/` or `outputs/` | `python tools/build_app_data.py` |
| Exploratory robustness check | `python tools/robustness_check.py` |
| Rebuild figures, report, slides | `python tools/build_figures.py`, `python tools/collect_facts.py`, `node tools/build_report.js`, `node tools/build_slides.js`, `tools/to_pdf.ps1` |
| Build the application and submission packages | `python tools/build_packages.py` |
| **After editing the report or the slides** | close Word and PowerPoint, then double-click `finish_submission.bat`: it makes the PDFs, updates the submission package and lists what is still missing |

**How runs and the test set are handled.**
- **Configurations** are defined once in `shapevision/experiments.py` and written to `configs/phase*/<name>.json`.
- **Runs** are saved in `outputs/experiments/runs/<config>/<split>_s<seed>/` as `metrics.json`, `model.pt`, `val_predictions.npz` and `config.json`. A finished run is skipped, and an interrupted run resumes from its last epoch.
- **The test set is locked.** `shapevision.data.load_test` refuses to load it until `final_evaluation.py --freeze` has recorded every decision and model hash, and it logs every access.

## Project layout

| Path | Content |
|---|---|
| `shapevision/` | Reusable modules: `data` (split, augmentation, test lock), `models` (one configurable CNN family), `losses` (IoU/GIoU/DIoU, distillation), `train`, `metrics`, `classification` (confusion matrix, precision, recall, F1), `experiments` (registry), `runs`, `report` (decision rule), `deploy` (ONNX, INT8, benchmarks), `plots` |
| `configs/` | One JSON file per experiment configuration |
| `run_experiments.py`, `modal_train.py` | Local and Modal runners |
| `phase2_report.py`, `phase3_report.py`, `phase4_report.py` | Phase reports: tables, figures and selection |
| `final_evaluation.py` | Freeze, the single test evaluation, `results_template.csv`, the final comparison table |
| `enhanced.py`, `infer.py` | End-to-end enhanced pipeline; offline inference |
| `models/` | Deployed models: teacher and recommended model as PyTorch, ONNX FP32 and ONNX INT8; comparison and heat-map models in `extra/`; `model_config.json` (registry), `MODEL_CARD.md` |
| `shapevision_ai/` | Offline inference engine shared by the dashboard and the command line (numpy + ONNX Runtime) |
| `dashboard/` | The 9-page application and its compiled data |
| `submission/` | Report, slides, presentation script, figures, and the list of every number with its source |
| `tools/` | Audit, data and figure builders, report and slide builders, packages |
| `outputs/` | Every result: `experiments/` (runs and logs), `phase2/`–`phase4/` (tables and figures), `final/` (test results), `audit/` (verification), `classification/` (confusion matrices, precision, recall, F1), `robustness/`, `modal/` (cost ledger) |
| `docs/` | Phase 1 documents, phase results 2–5, classification metrics, robustness check, deployment guide, viva preparation, screenshots |
| `DEVELOPMENT_PLAN.md`, `HANDOFF.md` | Protocol and decision rule, written before the experiments; current status and resume instructions |
| `tests/` | `test_core.py`, `test_training.py` (bit-identical to `baseline.py`, exact resume), `test_export.py` (ONNX, INT8, inference), `test_engine.py` (application engine), `test_app.py` (dashboard), `test_enhanced.py` (end-to-end script without training), `test_classification.py` (metrics against scikit-learn, tables in the document) |

**Left out of the public Git repository:**
- the report, which carries the names and student IDs of the team;
- the raw cloud logs and the cost ledger (`outputs/modal/`), which name the cloud accounts;
- the 341 experiment checkpoints (0.5 GB); their SHA-256 values are in `outputs/final/decisions_frozen.json`;
- the two packages in `dist/`; `python tools/build_packages.py` builds them.

## Reproducibility notes

- **Seeds.** Each run uses PyTorch seeds 0–4; augmentation has its own generator. Deterministic algorithms are on.
- **Device sensitivity.** Results depend slightly on the device and the number of CPU threads. Runs record their platform, device, threads and concurrency.
- **Where the runs trained.**
  - **Modal CPU containers:** Phase 2, and Phase 3 stages A–B up to the 20th job. Modal then disabled that workspace when its $1.00 free credit was used up.
  - **The local PC** (AMD Ryzen 5 7600X): 48 runs of Phase 3 stages A–C and the C / stage-A full-data retrains. They are labelled `platform: local`.
  - **Modal T4 GPUs**, in a new workspace: everything from Phase 3 stage D on, including all of Phase 4.
  - Results do not depend on where a run trained: the code, data fingerprint and seeds are identical.
- **Training times** in the final table were all measured on a Modal T4. Five configurations whose models trained elsewhere were re-timed on a T4 (`modal_train.py --timing`, `outputs/experiments/timing/`).
- **Modal cost:** $2.23 in total across both workspaces (budget $5), from Modal's billing reports. The ledger with every cloud job is `outputs/modal/usage_ledger.jsonl` (kept on the project computer).

*AI assistance: the code, experiments, dashboard and documents were produced with Claude Code (Anthropic), working from the course brief and the user's specification. No external code was copied. Methods taken from papers are cited in the phase documents.*
