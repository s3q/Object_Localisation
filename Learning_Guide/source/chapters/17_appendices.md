::landscape

#A All attempts {#app-attempts}

Every attempt of `results_template.csv`, with its validation result (mean ± SD over seeds), the difference to its reference (± 2 SE), the decision and, where the configuration was retrained on all 6,000 images, its test result (mean ± SD of three trainings). Validation numbers decided; test numbers were measured once afterwards. The workbook `Complete_Experiment_History.xlsx` contains the same data with all settings and filters.

::data tab-all-12 | Attempts of Phases 1 and 2 | all 1 2

::data tab-all-3 | Attempts of Phase 3 | all 3

::data tab-all-4 | Attempts of Phase 4 | all 4

#A Training recipes of all configurations {#app-history}

Shared by all runs: `make_shapes(6000, seed=0)`; split seed 4216; Adam, learning rate 0.001 unless stated; from random weights after `torch.manual_seed(seed)`; last epoch kept; no augmentation unless stated. Updates: development (5,000 images) / full data (6,000 images). Time: mean training time per run in seconds on the named hardware (cloud CPU: 4-core container; PC: Ryzen 5 7600X shared by up to six runs; T4: cloud GPU).

::data tab-hist-2 | Recipes of Phase 2 (SL1 = smooth-L1 with β 0.05, SA = soft-argmax) | history 2

::data tab-hist-3 | Recipes of Phase 3 | history 3

::data tab-hist-4 | Recipes of Phase 4 | history 4

::portrait

#A Verification notes and open points {#app-notes}

This appendix lists every place where the project's documents disagree with each other or with the raw records, and what cannot be verified. In all cases the guide follows the raw records.

## Differences found

::table tab-diffs | Differences between documents and records | widths=4.2,6.0,6.8 align=lll size=8.6
| Topic | What the documents say | What the records show |
| number of runs | 322, 327, 339, 341 in different places | all correct for what they count; @tab-count-words |
| cloud jobs | 488 container jobs (audit) | 300 jobs in the 18 batches, 288 completed; 488 adds the 188 jobs of the reservations |
| first workspace cost | about 1.35 USD (Phase 3 document, development plan) | per-app bill 1.2148 USD; 1.35 was the summary line of all short-lived apps that month |
| ledger estimate | 3.31 USD | batches 2.96 USD + a correction of 0.35 USD that raised the first workspace to its bill |
| epoch-to-epoch noise of R | about ±0.02 | mean absolute change 0.014 between epochs 20 and 30 (maximum 0.037) |
| distilled 44k student, final training losses | smooth-L1 0.0008 vs 0.0006, GIoU 0.086 vs 0.070 | epoch 30, development, mean of seeds 0–2: 0.00091 vs 0.00048 and 0.090 vs 0.067; same direction |
| soft-label term at the end | 0.35 to 1.2 | 0.30 to 5.0 depending on the student |
| test of identical training | docstrings of `train.py` and `models.py` name `tests/test_models.py` | the test is `tests/test_training.py` |
| version control | Phase 1 handoff and plan: “not a Git repository” | true then; the repository was created on 15 December 2026 at 16:53 |
| training time of the baseline | 26.3 s, 17.6 s and 3.5 s in different tables | cloud CPU (mean of full runs), project PC (`baseline.py`), cloud T4 (timing run): all correct for their hardware |
| “best model” in the Phase 4 rule | first read as the best student | the code means the best model overall; the outcome is the same (@sec-final-student) |
| finished times in `metrics.json` | | cloud runs are in UTC, local runs in local time (UTC + 4) |
| example figures of Phases 2 and 3 | | boxes were drawn half a pixel off; fixed and redrawn in Phase 5; no number was affected |
::end

## What cannot be verified

- **The lecturer's reference** (0.8305, 0.874, 35 s): the computer and the PyTorch version are not stated.
- **Bit-identical retraining on other hardware.** Determinism flags are set, but cloud GPUs, cloud CPUs and the PC add numbers in different orders. Results repeat at the level of the seed spread, and the saved weights are the reference.
- **Cloud bills** were read from Modal's reports at the time and recorded in the ledger; they were not queried again for this guide.
- **Latency on other processors.** All timings come from one PC (Ryzen 5 7600X).
- **Explanations marked {P}** are consistent with the measurements but were not tested by their own experiment.

## What was done for this guide

- No model was trained, no cloud job was started, and the test images were not loaded. Test numbers, confusion matrices and IoU distributions were computed from `outputs/final/test_predictions.npz`.
- Figures that show models at work use the frozen checkpoints on newly generated pictures (seeds 2026 and 10000). They are demonstrations.
- `Learning_Guide/source/build_history.py` compiled the 354 run records into `source/data/`; every number of the tables comes from there.
- `Learning_Guide/source/reproduce/check_reproduce.py` checked the reference code of @ch-reproduce against the project without training.

#A Where to find what {#app-files}

::table tab-files | The most important files of the project | widths=6.4,10.6 align=ll size=8.6
| File | Content |
| `shapes.py`, `baseline.py` | course files: generator and baseline (unchanged) |
| `shapevision/data.py` | split, fingerprint, locked test loader, flips |
| `shapevision/models.py` | the configurable network: baseline, soft-argmax, students |
| `shapevision/losses.py` | detection loss, GIoU and DIoU, distillation loss |
| `shapevision/train.py` | training loop, schedule, checkpoints, records |
| `shapevision/experiments.py` | the registry of all 60 configurations |
| `shapevision/report.py` | the decision rule |
| `shapevision/deploy.py` | ONNX export, INT8 quantisation, latency and memory |
| `run_experiments.py`, `modal_train.py` | local and cloud training |
| `phase2_report.py` … `phase4_report.py` | tables, figures, teacher and model selection |
| `final_evaluation.py` | freeze and the single test evaluation |
| `outputs/experiments/runs/<config>/<split>_s<seed>/` | `metrics.json`, `config.json`, `model.pt`, validation predictions |
| `outputs/final/` | frozen decisions, test access log, test predictions and tables |
| `outputs/modal/usage_ledger.jsonl` | every cloud batch and the bills |
| `models/` | deployed files and the registry |
| `shapevision_ai/`, `dashboard/` | offline engine and the dashboard |
| `docs/` | phase reports, model card, deployment guide |
| `Learning_Guide/source/` | this guide: chapters, builder, figure scripts, run database, reference code |
::end

#A Glossary {#app-glossary}

::data tab-glossary | Terms used in this guide | glossary

#A References {#app-refs}

::references
