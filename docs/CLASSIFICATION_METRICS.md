# Classification metrics — confusion matrices, precision, recall and F1

**Question.** Does each model name the right shape, and which shapes does it confuse?

**Status.** Added on 19 December 2026, after the freeze. Every number is calculated from predictions that were saved earlier. No model was run, trained or chosen, the test images were not loaded, and no decision changed.

```
python tools/classification_metrics.py            # about 15 seconds; writes outputs/classification/
python tools/classification_metrics.py --draw     # only redraws the figures
```

**In short.**
- **The four main models name the shape almost perfectly.** They make 0 to 3 mistakes in 3,000 test predictions, and every one of these mistakes mixes up a circle and a square. So few mistakes cannot rank the models; the boxes do (mean IoU).
- **The four smallest models are unreliable.** On validation, the three runs of the 25k student reach a macro F1 of 0.98, 0.75 and 0.41. No run of the 7k and 6k students reaches 0.80. Circles suffer most, triangles least.
- **F1 agrees with the accuracy used in the selection rule.** A limit of 0.99 on macro F1 instead of accuracy would not have changed any decision (Section 5).

The dashboard shows all of this interactively: page **Classification metrics**.

---

## 1. Which predictions were available

| Predictions | Saved? | Use here |
|---|---|---|
| Test set, 44 configurations × 3 retrains | yes, in `outputs/final/test_predictions.npz` | all metrics, mean ± SD |
| Test set, packaged ONNX files (normal and INT8) | yes, one file each | all metrics of one run, so no spread |
| Validation split, 60 configurations, 2 to 5 seeds | yes, in the folder of each run | all metrics, mean ± SD |
| Validation split, INT8 files | **no**, only accuracy and IoU | no matrix. Accuracy of the recommended INT8 file: 0.9990 |
| Test set, 16 ablations and screening runs | **no**, they were never tested, on purpose | validation only |
| The course script `baseline.py` (Phase 1) | **no**, only its four metrics | its test accuracy was 1.000, so it made no mistake. The tables use our controlled baseline |

The saved predictions answer the question, and no conclusion needs the missing ones. **No additional evaluation was made.**

**Validation and test results come from different trained models.** The validation models were trained on 5000 images. The test models were trained again on all 6000 images. For the stable models this hardly matters. The unstable small models can be lucky on one split and unlucky on the other. A better test score therefore does not mean that the test images are easier.

## 2. Definitions

| Metric | Meaning, with "circle" as the example |
|---|---|
| Confusion matrix | Rows: true class. Columns: predicted class. Correct predictions are on the diagonal |
| Precision | Of all images called circle, the share that are circles |
| Recall | Of all circles, the share that was found |
| F1 | 2 × precision × recall / (precision + recall): high only if both are high |
| Support | Number of images of the class |
| Macro average | Plain mean over the three classes |
| Weighted average | Mean over the classes, weighted by support. The weighted recall is always the accuracy |

**Worked example** (student 25k, seed 1, test set):

| | called circle | called square | called triangle | recall |
|---|---|---|---|---|
| **circle** | 280 | 55 | 4 | 280 / 339 = 0.826 |
| **square** | 64 | 279 | 0 | 279 / 343 = 0.813 |
| **triangle** | 0 | 0 | 318 | 318 / 318 = 1.000 |
| **precision** | 280 / 344 = 0.814 | 279 / 334 = 0.835 | 318 / 322 = 0.988 | |

F1 of the circles = 2 × 280 / (344 + 339) = 0.820. Accuracy = (280 + 279 + 318) / 1000 = 0.877.

**Several runs.** Precision, recall and F1 are calculated for each run and then averaged, like every other metric of the project. Counts are added up over the runs. A normalised matrix is the mean of the normalised matrices of the runs, so its diagonal shows the mean recall.

## 3. Results on the test set

Mean of three retrains on all 6000 training images. Official evaluation, made once after the freeze.

Names: Baseline = `p2_baseline`, C = `p3_comb`, Teacher D = `p3_d`, Recommended = `p4_s50_long`. The students are the compact models of Phase 4 that were trained directly: 25k = `p4_s25`, 26k deep = `p4_d25`, 7k = `p4_n7`, 6k = `p4_sep`.

| Model | Parameters | Accuracy | Macro precision / recall / F1 | SD of macro F1 | Weighted precision / recall / F1 | Wrong |
|---|---|---|---|---|---|---|
| Baseline | 548,615 | 0.9993 | 0.9994 / 0.9993 / 0.9993 | 0.0006 | 0.9993 / 0.9993 / 0.9993 | 2 of 3,000 |
| C | 548,422 | 0.9990 | 0.9990 / 0.9990 / 0.9990 | 0.0010 | 0.9990 / 0.9990 / 0.9990 | 3 of 3,000 |
| Teacher D | 596,918 | 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 / 1.0000 | 0 of 3,000 |
| Recommended | 44,326 | 0.9997 | 0.9997 / 0.9997 / 0.9997 | 0.0006 | 0.9997 / 0.9997 / 0.9997 | 1 of 3,000 |
| Student 25k | 25,606 | 0.9547 | 0.9554 / 0.9557 / 0.9555 | 0.0661 | 0.9545 / 0.9547 / 0.9546 | 136 of 3,000 |
| Student 26k deep | 25,910 | 0.7943 | 0.7855 / 0.7972 / 0.7739 | 0.3806 | 0.7854 / 0.7943 / 0.7726 | 617 of 3,000 |
| Student 7k | 7,142 | 0.6137 | 0.6041 / 0.6204 / 0.6013 | 0.1024 | 0.6021 / 0.6137 / 0.5970 | 1,159 of 3,000 |
| Student 6k | 5,606 | 0.6127 | 0.5983 / 0.6177 / 0.5991 | 0.1754 | 0.5963 / 0.6127 / 0.5957 | 1,162 of 3,000 |

| Model | Circle: precision / recall / F1 | Square: precision / recall / F1 | Triangle: precision / recall / F1 |
|---|---|---|---|
| Baseline | 1.0000 / 0.9980 / 0.9990 | 0.9981 / 1.0000 / 0.9990 | 1.0000 / 1.0000 / 1.0000 |
| C | 0.9990 / 0.9980 / 0.9985 | 0.9981 / 0.9990 / 0.9985 | 1.0000 / 1.0000 / 1.0000 |
| Teacher D | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| Recommended | 1.0000 / 0.9990 / 0.9995 | 0.9990 / 1.0000 / 0.9995 | 1.0000 / 1.0000 / 1.0000 |
| Student 25k | 0.9292 / 0.9381 / 0.9336 | 0.9441 / 0.9291 / 0.9365 | 0.9927 / 1.0000 / 0.9964 |
| Student 26k deep | 0.7527 / 0.6755 / 0.6871 | 0.8088 / 0.7833 / 0.7948 | 0.7949 / 0.9329 / 0.8398 |
| Student 7k | 0.4836 / 0.4474 / 0.4607 | 0.6256 / 0.4947 / 0.5484 | 0.7031 / 0.9193 / 0.7947 |
| Student 6k | 0.4933 / 0.3736 / 0.4188 | 0.6068 / 0.6210 / 0.6135 | 0.6947 / 0.8585 / 0.7651 |
| Support (images per run) | 339 | 343 | 318 |

![Confusion matrices on the test set](../outputs/classification/fig_confusion_test.png)

**Figure 1.** Test set: share of each true class (rows) that was given each name (columns). Top: the main models. Bottom: the compact models that failed on validation.

The packaged files `recommended.onnx`, `recommended_int8.onnx`, `teacher.onnx` and `teacher_int8.onnx` make no mistake on the 1000 test images. All their metrics are 1.0000.

## 4. Results on the validation split

Mean of three to five seeds. Models trained on 5000 images, tested on the 1000 held-out training images. All decisions were made on these images.

| Model | Parameters | Accuracy | Macro precision / recall / F1 | SD of macro F1 | Weighted precision / recall / F1 | Wrong |
|---|---|---|---|---|---|---|
| Baseline | 548,615 | 0.9984 | 0.9984 / 0.9984 / 0.9984 | 0.0013 | 0.9984 / 0.9984 / 0.9984 | 8 of 5,000 |
| C | 548,422 | 0.9974 | 0.9974 / 0.9974 / 0.9974 | 0.0019 | 0.9974 / 0.9974 / 0.9974 | 13 of 5,000 |
| Teacher D | 596,918 | 0.9997 | 0.9997 / 0.9997 / 0.9997 | 0.0006 | 0.9997 / 0.9997 / 0.9997 | 1 of 3,000 |
| Recommended | 44,326 | 0.9990 | 0.9990 / 0.9990 / 0.9990 | 0.0000 | 0.9990 / 0.9990 / 0.9990 | 3 of 3,000 |
| Student 25k | 25,606 | 0.7260 | 0.7127 / 0.7265 / 0.7131 | 0.2899 | 0.7126 / 0.7260 / 0.7128 | 822 of 3,000 |
| Student 26k deep | 25,910 | 0.7223 | 0.7209 / 0.7232 / 0.7079 | 0.3272 | 0.7206 / 0.7223 / 0.7073 | 833 of 3,000 |
| Student 7k | 7,142 | 0.5573 | 0.5376 / 0.5582 / 0.5368 | 0.1769 | 0.5372 / 0.5573 / 0.5362 | 1,328 of 3,000 |
| Student 6k | 5,606 | 0.4930 | 0.4668 / 0.4938 / 0.4607 | 0.0462 | 0.4667 / 0.4930 / 0.4602 | 1,521 of 3,000 |

| Model | Circle: precision / recall / F1 | Square: precision / recall / F1 | Triangle: precision / recall / F1 |
|---|---|---|---|
| Baseline | 1.0000 / 0.9952 / 0.9976 | 0.9971 / 1.0000 / 0.9985 | 0.9982 / 1.0000 / 0.9991 |
| C | 0.9970 / 0.9952 / 0.9961 | 0.9965 / 0.9976 / 0.9970 | 0.9988 / 0.9994 / 0.9991 |
| Teacher D | 0.9990 / 1.0000 / 0.9995 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 0.9990 / 0.9995 |
| Recommended | 1.0000 / 0.9970 / 0.9985 | 1.0000 / 1.0000 / 1.0000 | 0.9970 / 1.0000 / 0.9985 |
| Student 25k | 0.6394 / 0.5629 / 0.5901 | 0.7460 / 0.7510 / 0.7476 | 0.7526 / 0.8657 / 0.8015 |
| Student 26k deep | 0.6695 / 0.5848 / 0.6113 | 0.7031 / 0.6647 / 0.6783 | 0.7901 / 0.9202 / 0.8341 |
| Student 7k | 0.4239 / 0.3253 / 0.3550 | 0.5596 / 0.5665 / 0.5609 | 0.6292 / 0.7828 / 0.6945 |
| Student 6k | 0.3675 / 0.1687 / 0.2305 | 0.5139 / 0.5724 / 0.5415 | 0.5191 / 0.7404 / 0.6101 |
| Support (images per run) | 334 | 336 | 330 |

![Confusion matrices on the validation split](../outputs/classification/fig_confusion_validation.png)

**Figure 2.** Validation split, same layout as Figure 1.

## 5. What the metrics show

![Macro F1 of every training run](../outputs/classification/fig_macro_f1.png)

**Figure 3.** Macro F1 of every training run. Filled: main models. Hollow: compact models rejected for their class accuracy.

![F1 of each class](../outputs/classification/fig_f1_by_class.png)

**Figure 4.** F1 of each class, mean of the runs.

1. **Naming the shape is solved for the four main models.** On the test set they make six mistakes in 12,000 predictions: five circles were called squares, and one square was called a circle. All six were close calls, with a probability of 0.51 to 0.57 for the wrong class. Image 157, a circle of 12 px, was misread by one baseline and by one recommended model.
2. **The smallest models are unstable, not just weaker.** The runs of one configuration differ only in their random seed:

   | Model | Validation, macro F1 of each seed | Test, macro F1 of each retrain |
   |---|---|---|
   | Student 25k | 0.405, 0.753, 0.981 | 0.989, 0.879, 0.998 |
   | Student 26k deep | 0.996, 0.776, 0.352 | 0.999, 0.988, 0.334 |
   | Student 7k | 0.740, 0.454, 0.416 | 0.488, 0.630, 0.686 |
   | Student 6k | 0.509, 0.416, 0.457 | 0.748, 0.406, 0.644 |

   Guessing gives about 0.33. Some runs hardly leave that level ([Phase 4](PHASE_4_RESULTS.md), Section 6.1). One good run proves little, which is why every decision used several seeds.
3. **Circles are the first class to be lost.** In all four failed models, on both splits, the F1 of circles is the lowest and that of triangles the highest (Figure 4). The 6k student finds only 17 % of the circles on validation. A likely reason is that a small circle and a small square differ only in a few corner pixels. We did not test this explanation.
4. **Accuracy was a sufficient guard.** The classes are nearly balanced, so macro and weighted F1 differ by less than 0.006 in every run. On validation, accuracy and macro F1 put the same compact models above and below 0.99, with one exception: the distilled 25k student lies exactly on the limit (accuracy 0.9900, macro F1 0.98998). It was rejected for its boxes in any case. On unbalanced data, accuracy alone would not be enough.

## 6. Did the repair attempts help?

Phase 4 tried to rescue the small models by distillation from the teacher and by a five times heavier class loss.

| Model | Validation, macro F1: untreated | distilled | class weight 5 | Test: untreated | distilled | class weight 5 |
|---|---|---|---|---|---|---|
| Student 25k | 0.7131 (0.405) | 0.9900 (0.981) | 0.9930 (0.991) | 0.9555 (0.879) | 0.9937 (0.991) | 0.9984 (0.998) |
| Student 26k deep | 0.7079 (0.352) | 0.9987 (0.998) | 0.9990 (0.998) | 0.7739 (0.334) | 0.9997 (0.999) | 0.9997 (0.999) |
| Student 7k | 0.5368 (0.416) | 0.7713 (0.536) | 0.9060 (0.821) | 0.6013 (0.488) | 0.9427 (0.906) | 0.9761 (0.952) |
| Student 6k | 0.4607 (0.416) | 0.9600 (0.939) | 0.8333 (0.539) | 0.5991 (0.406) | 0.9608 (0.911) | 0.9507 (0.864) |

Mean of three runs; the lowest run in brackets.

- **Both repairs work for the two models with about 25,000 parameters.** Macro F1 rises from about 0.71 to 0.99 and more.
- **They do not make the 7k and 6k models reliable.** Single runs still fall to 0.54 on validation.
- **Every repaired model was rejected,** because its boxes are less precise than the rule demands (mean IoU, [Phase 4](PHASE_4_RESULTS.md), Section 6.2). Distillation also improved the classification of the 44k student (0.9950 → 0.9987) and was rejected for the same reason.

## 7. Limits

- **1000 test images.** One mistake changes the accuracy by 0.1 %. Even a model without any mistake could have a true error rate of up to 0.3 % (95 % confidence).
- **Three retrains.** They share the same test images, so 3,000 predictions are not 3,000 independent cases.
- **Images from one generator.** With stronger noise, all models except the teacher start to confuse the shapes ([robustness check](ROBUSTNESS.md)).
- **Descriptive only.** These numbers must not be used to choose between the frozen models.

## 8. Verification

- **Scikit-learn.** The metrics are calculated from their definitions in `shapevision/classification.py`. For all 339 runs, 15,594 values were compared with scikit-learn 1.10.0. The largest difference is 2 × 10⁻¹⁶, which is rounding.
- **Official results.** The accuracy of all 339 runs equals the accuracy in the official tables and run records.
- **Tests.** `tests/test_classification.py` repeats both comparisons, checks the definitions on 500 random cases, and compares the tables of this document with the data. `tools/audit_project.py` does it once more (checks K1 and K2).

## 9. Files

| File in `outputs/classification/` | Content |
|---|---|
| `summary.md`, `summary.csv` | every model: accuracy, macro and weighted averages, mean and SD |
| `runs.csv` | one row per run, with the nine counts of the confusion matrix |
| `per_class.csv` | precision, recall, F1 and support of each class in each run |
| `reports_test.txt`, `reports_validation.txt` | classification reports as scikit-learn prints them |
| `predicted_classes.npz` | true and predicted class of every image in every run. The tool rebuilds all other files from it where the original prediction files are missing, for example in the submission package |
| `verification.json` | what was compared, and the largest difference |
