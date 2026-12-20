# Final results {#ch-results}

::goals
- Read the final test results correctly, including their uncertainty.
- Explain why the final model has three different “scores” (0.952, 0.954, 0.960).
- Know every accepted, rejected and inconclusive change, the trade-offs and the limits of the result.
::end

## The final comparison on the test set {#sec-final-table}

All numbers in this section come from the single test evaluation of 15 December 2026, 20:48 (@sec-test-access). Each model was trained three times on all 6,000 training images (seeds 0, 1 and 2) and evaluated on the 1,000 test images.

::table tab-final | Test results (mean ± SD of three trainings; the last two rows are single files). Training: seed 0 on a cloud T4 GPU; latency: ONNX Runtime, one CPU thread. | widths=2.9,1.6,2.4,1.5,1.5,1.4,1.7,1.9,1.6,1.5 align=lccccrrrrr size=8.2
| Model | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Macro F1 | Parameters | ONNX file | Latency | Training |
| baseline | 0.9993 | {{t:p2_baseline}} | 0.989 | 0.869 | 0.9993 | 548,615 | 2,146.5 KiB | 0.202 ms | 3.5 s |
| R | 1.0000 | {{t:p2_epochs30}} | 0.998 | 0.967 | 1.0000 | 548,615 | (2,143 KiB) | – | 13.7 s |
| C | 0.9990 | {{t:p3_comb}} | 1.000 | 1.000 | 0.9990 | 548,422 | 2,148.9 KiB | 0.217 ms | 22.0 s |
| teacher D | 1.0000 | {{t:p3_d}} | 1.000 | 1.000 | 1.0000 | 596,918 | 2,339.5 KiB | 0.616 ms | 100 s |
| **final model** | **0.9997** | **{{t:p4_s50_long}}** | **1.000** | **1.000** | **0.9997** | **44,326** | **179.9 KiB** | **0.148 ms** | **67 s** |
| deployed FP32 file (seed 0) | 1.000 | 0.9539 | 1.000 | 1.000 | | 44,326 | 179.9 KiB | 0.148 ms | |
| optional INT8 file (seed 0) | 1.000 | 0.9517 | 1.000 | 1.000 | | 44,326 | 61.5 KiB | 0.209 ms | |
::end

R was not exported to ONNX; the value in brackets is the parameter count × 4 bytes.

::fig fig-final | ch13_final.png | 15.6 | Left: test mean IoU with the spread of three trainings. Right: the share of test boxes above a threshold. At 0.75 all new models are at 100 %; only strict thresholds above 0.9 separate them. | Bar chart of test mean IoU and curves of the share of boxes above each threshold

{M} From the baseline to the final model, mean IoU rose from 0.836 to 0.952 (+0.116) and the share of strict hits (IoU ≥ 0.75) from 86.9 % to 100 %, while the number of parameters fell by 91.9 % and the file by 91.6 %. {M} The worst test box of the final model (all three trainings) still has an IoU of 0.817; the baseline's worst has 0.146.

## Three numbers for one model {#sec-three-numbers}

- **0.9523 ± 0.0024** is the mean of the three trainings of the final recipe (seeds 0, 1, 2: 0.9539, 0.9496, 0.9535). It answers “how good is this *method*?” and should be used to compare methods.
- **0.9539** is the one file that was deployed: the training with seed 0, chosen *before* the test as the deployment seed. It answers “how good is the file in `models/`?”.
- **0.9598 ± 0.0004** is the teacher D, the most precise model. The final model is 0.0075 behind it with 13.5 times fewer parameters.

The difference between 0.9523 and 0.9539 is luck of the seed, not a property of the method. Reporting the best of three seeds as the result of a method would be optimistic in the same way as early stopping (@sec-p2-training).

## The targets of the brief {#sec-targets}

::table tab-targets | Targets for the compact model and the measured result | widths=5.2,7.2,2.6 align=llc
| Target | Result | Met |
| fewer than 50,000 parameters | 44,326 | yes |
| at least 90 % fewer than the baseline | 91.9 % fewer | yes |
| FP32 file smaller than 200 KB | 179.9 KiB (184,215 bytes) | yes |
| INT8 file smaller than 50 KB | 61.5 KiB (62,979 bytes) | no |
| mean IoU ≥ 0.90 | test 0.9523 ± 0.0024 (validation 0.9506) | yes |
| accuracy ≥ 99 % | test 0.9997 | yes |
| CPU latency below 10 ms | 0.148 ms (median), 0.180 ms (95th percentile) | yes |
::end

## What worked, what did not {#sec-verdicts}

::table tab-verdicts | All ideas of Phases 2 to 4, by verdict (details in @app-attempts) | widths=3.4,13.6 align=ll status=0
| accepted | 30 epochs; GIoU loss; soft-argmax; cosine decay (at 30 epochs); smooth-L1 + GIoU (at 30 epochs); two convolutions per block; 60 epochs; batch size 32; the combinations C and D; the 44k student with 60 epochs and batch 32. Early stopping and square boxes passed the rule but were not used further |
| rejected | cosine decay at 6 epochs; AdamW; box weights 1 and 2; DIoU (accuracy); smooth-L1 + GIoU at 6 epochs (accuracy); BatchNorm (twice); CoordConv; both flips; distillation of four students; class weight 5 for three students; INT8 deployment |
| inconclusive | box weights 10 and 20; horizontal flips (three times); GIoU only and flips inside C; distillation and class weight 5 of the 7k student |
| screening only | width 32-64-128; learning rates 0.002 and 0.0005; batch size 128; three loss weights inside C |
| ablation | C without cosine, soft-argmax or GIoU; the 25k student without soft-argmax, with and without CoordConv |
::end

## Trade-offs {#sec-tradeoffs}

::table tab-tradeoffs | Which model for which purpose? | widths=3.2,6.6,7.2 align=lll
| Model | Strength | Cost |
| teacher D | most precise (0.960), robust to noise | 13.5 times more parameters, 4 times slower, 2.3 MB |
| **final model** | 0.952 with 44k parameters, 180 KiB, 0.15 ms | 0.008 less precise than D; sensitive to more noise than in training |
| INT8 file | 61.5 KiB | slower on this CPU; 0.005 less IoU on validation |
| 26k students | smallest file with good localisation | classification fails for some seeds |
::end

## Beyond the training conditions: a robustness check {#sec-robust}

After the freeze, an exploratory check asked what happens when one property of the pictures leaves the training range (`docs/ROBUSTNESS.md`). Nothing was trained or chosen with it, and the test images were not used: 1,000 new scenes per level (generator seed 10000) were drawn with one property changed at a time.

::fig fig-robust | ch13_robust.png | 17.0 | Exploratory robustness check (mean of three trainings). Green band: the range used in training. The third panel shows class accuracy, the others mean IoU. | Mean IoU or accuracy against clutter, contrast, noise and object size for four models

{M} All models are specialists. At 1.5 times the training noise (SD 0.12), the final model's accuracy falls to 0.80 on average, with a large spread between trainings (0.67, 0.73 and 0.999). The teacher stays at 1.000. C, with the same trunk as the final model, degrades in the same way, so compression is not the main cause. {P} Two convolutions per block average more pixels before deciding, which may make the teacher less sensitive to noise; this was not tested. {M} With objects larger than in training (36 px), the final model is better than the teacher (0.896 against 0.631).

## Limitations

- **Synthetic data.** All results hold for this generator. Nothing was tested on photographs.
- **Few seeds.** Three to five trainings per configuration; small effects (below about 0.01) cannot be separated from noise.
- **One validation split** chose all 60 configurations. Some optimism remains, which the test measures: {M} for the milestone models the test scores are equal to or slightly higher than the validation scores (+0.001 to +0.030), and the order of the models is the same.
- **Mixed hardware.** Times are comparable only within one machine type.
- **One setting each** for distillation and quantisation. Their rejection is about these settings.
- **Label precision.** The label box is continuous, the drawing is not; part of the remaining error lies in the data.

::summary
- Test: baseline 0.836 → final model 0.952 ± 0.002 with 91.9 % fewer parameters; every test box of the new models has IoU ≥ 0.75.
- Use the mean of three trainings for methods (0.952), the deployed file's score for that file (0.954), and remember the teacher (0.960).
- All targets were met except the INT8 file size.
- The models work in the training conditions; outside them they degrade, the compact model more than the teacher.
::end
