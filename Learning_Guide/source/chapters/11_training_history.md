# The complete training history {#ch-history}

::goals
- Know exactly which images every model saw, how often, in which order and with which settings.
- Tell data seeds from training seeds, and development runs from full-data runs.
- Answer the questions “was the test set ever used for a decision?” and “how many runs were there?” from the raw records.
::end

This chapter is built from the 354 `metrics.json` records in `outputs/experiments/` and the Phase 1 logs in `outputs/baseline/`. The workbook `Complete_Experiment_History.xlsx` contains every record with all its settings, so any number of this chapter can be filtered and checked.

## Where the images come from, and where they go {#sec-dataflow}

::fig fig-flow | ch11_flow.png | 16.4 | The flow of data through the project. Training images go two ways: split for development, or all together for the final models. The test images go only to the single evaluation at the end. | Data-flow diagram from the generator to the final evaluation

**Why 6,000, 5,000, 1,000 and 1,000?** The course fixes 6,000 training and 1,000 test images. The project took 1,000 of the training images as a validation set, so 5,000 remained for development training. 1,000 validation images give a mean IoU whose sampling error is small compared with the differences that mattered; the decision rule also uses several seeds. More validation images would have left fewer images for training.

**Why retrain on all 6,000?** After a configuration was chosen, its validation set had done its job. Retraining with exactly the same recipe on all 6,000 images uses 20 % more data, and the model is then evaluated on the test set. The recipe was fixed (for example: 60 epochs, last epoch), so nothing had to be chosen again without validation data. {M} This is why test scores are slightly higher than validation scores, most for the 6-epoch baseline (+0.030) and least for the teacher (+0.001) (@tab-p3-test).

## How many runs were there? {#sec-counts}

Different documents of the project give different numbers: 322, 327, 339 or 341 “runs”, 61 “attempts”, 44 “tested configurations”. They count different things, and all are correct for what they count:

::data tab-records | Every training record of the project | records

::table tab-count-words | What the numbers in the project documents mean | widths=1.6,15.4 align=rl
| Number | What it counts |
| 61 | attempts in `results_template.csv`: the unchanged baseline plus 60 registered configurations |
| 60 | configurations in the registry; 58 of them were trained on the development split; `p2_earlystop` and `p2_square` reuse other runs |
| 322 | counted training runs: 193 development + 129 full-data |
| 327 | 322 + 5 timing-only runs: the “training runs” of the audit |
| 341 | all `metrics.json` files in `outputs/experiments/`: 327 + 11 smoke + 3 superseded |
| 44 / 132 | configurations / models evaluated on the test set: 43 retrained recipes × 3 seeds, plus `p2_square`, which post-processes the baseline's predictions |
| 339 | classification metrics: 132 test models + 4 deployed files + 203 validation runs |
::end

::data tab-runcounts | Counted runs by phase. Training hours depend strongly on the hardware (cloud CPU, cloud GPU, or six runs sharing the local PC). | runcounts

::landscape

## The recipes of the milestone models {#sec-recipes}

::data tab-milestones | The training history of the milestone models (development / full-data runs). Train time depends on the hardware and is comparable only within one row. All runs start from random weights. The complete list for all 60 configurations is in @app-history. | milestones

::portrait

Every run shares these settings unless a column says otherwise: generator `shapes.make_shapes(6000, seed=0)`; split seed 4216; images of the 64 × 64 × 1 format with values 0 to 1.2; Adam with β₁ = 0.9 and β₂ = 0.999; initialisation by PyTorch's default after `torch.manual_seed(seed)`; the last epoch is kept; the data fingerprint is checked before training (@sec-modal-code).

## Questions about the data, answered from the records {#sec-data-questions}

**Did each model get new training images?** No. {M} All 207 development records have the same data fingerprint, `6fa3016844d9…`, and all 134 full-data records `b9cd619e7c70…`. Every model of the project trained on the same 6,000 images (or the same 5,000 of them). The only things that change between two runs of the same configuration are the training seed and, for the flip experiments, the random flips.

**Were weights reused from one model in another?** No. {M} Every run builds a new model with random weights after `torch.manual_seed(seed)` (`shapevision/train.py`, lines 135–136). There is no fine-tuning and no transfer between configurations. Three things look like reuse but are not:

- **Distillation** uses the *outputs* of a frozen teacher (`p3_d`, seed 0, same split), not its weights. The student itself starts from random weights.
- **Resumption**: a run that is interrupted continues from its own last epoch (`last.pt`). {M} The cloud and local logs contain no message “resumed from the checkpoint”, so no recorded run was actually resumed.
- **Deployed files**: `models/recommended.pt` and `teacher.pt` are byte copies of the full-data runs of seed 0; the ONNX files are exports of them.

**Does 60 epochs mean 360,000 unique images?** No. It means 360,000 *presentations* of the same 6,000 images, each image 60 times, in a different order each epoch. Only the flip experiments showed some images mirrored.

::fig fig-exposure | ch11_exposure.png | 15.0 | Images shown during one full-data training. Dark: the first pass over the 6,000 images; light: repeated passes. | Bars of image presentations for 6, 30 and 60 epochs

**What is the difference between the seeds?**

::table tab-seeds | The seeds of the project | widths=3.4,3.0,10.6 align=lll
| Seed | Value | What it controls |
| data seed, training | 0 | the 6,000 training images (`make_shapes(6000, seed=0)`) |
| data seed, test | 1 | the 1,000 test images; never used for anything else |
| split seed | 4216 | which 1,000 training images form the validation set |
| training seed | 0 to 4 | the first weights and the order of the batches (`torch.manual_seed`) |
| augmentation seed | 10,000 + training seed | the random flips, in a separate generator, so that the batch order is the same with and without flips |
| demonstration seeds | 2026, 10000 … | new pictures for figures, the dashboard and the robustness check; 0 and 1 are refused |
::end

## When was the test set used? {#sec-test-access}

::fig fig-timeline | ch11_timeline.png | 16.6 | The day of the experiments, from the file times and the run records. The test set was opened by the project code once, at 20:48. | Timeline of 15 December 2026 with the work on each kind of hardware

1. **Phase 1, before any development.** `baseline.py` itself evaluates the test images after every epoch. It was run 13 times (two reproductions, ten seeds, one metric check), and `analysis.py` summarised the test images to check that they come from the same distribution. Nothing was selected from these numbers; they describe the course baseline.
2. **From Phase 2 on, the test set was locked.** The only function that reads it refuses to work until the decisions are frozen, and it writes every access into a log:

::code shapevision/data.py:84-92

3. **The freeze**, 15 December 2026 at 20:48:16: `final_evaluation.py --freeze` recorded the SHA-256 checksum of all 132 model files and 7 deployed files, the teacher choice and the model selection in `outputs/final/decisions_frozen.json`. It refuses to run again once the test set has been opened.
4. **The single evaluation**, two seconds later: `final_evaluation.py --evaluate` checked every checksum, loaded the test set once and saved all predictions. {M} `outputs/final/test_access_log.jsonl` contains exactly one entry.
5. **Afterwards** every table, every confusion matrix and every test number of this guide was computed from the saved predictions (`outputs/final/test_predictions.npz`), without loading the test images again.

::code final_evaluation.py:124-136 | The evaluation: verify the frozen files, then the one logged access

## How leakage was prevented {#sec-leakage}

*Leakage* means that information from the test set influences a decision, which makes the test score too optimistic. The project used six safeguards:

::table tab-leakage | Safeguards against leakage | widths=4.4,12.6 align=ll
| Safeguard | How it works |
| separate validation split | every decision used 1,000 training images; the split never changed |
| locked loader | `load_test` refuses before the freeze file exists and logs every call |
| freeze with checksums | 139 files are fixed before the test; changed files stop the evaluation |
| rules written in advance | decision rule, teacher rule, selection rule and INT8 rule were coded before their results existed |
| calibration on training images | INT8 ranges come from 500 training images |
| teacher from the same split | development students learned from the development teacher, which never saw the validation images |
::end

::summary
- All models saw the same 6,000 (or 5,000) images. Seeds changed the start and the order, not the data.
- Every run started from scratch. Distillation used outputs, not weights.
- 193 development and 129 full-data runs; 5 timing runs, 13 Phase 1 runs, 11 smoke tests and 3 superseded runs complete the 354 records.
- The test set was evaluated once, after a freeze with checksums. Everything later comes from saved predictions.
::end
