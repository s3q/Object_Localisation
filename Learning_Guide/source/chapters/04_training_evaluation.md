# Training and evaluating the baseline {#ch-training}

::goals
- Read the training loop and the evaluation code line by line.
- Calculate accuracy, precision, recall, F1 and IoU, and explain non-maximum suppression.
- Understand why five different “baseline results” exist and when to use which.
::end

## The training loop, line by line {#sec-loop}

::code baseline.py:37-49

::table tab-loop | Lines 37 to 49 explained | widths=1.2,9.4,6.4 align=lll
| Line | What it does and why | Remove or change it |
| 37 | creates the network and the optimiser; `model.parameters()` hands all weights to Adam | 0.01 instead of 0.001 would risk divergence (not tested); 0.0005 and 0.002 were tested inside C (@sec-screen) |
| 38 | two assignments at once: `EPOCHS = 6`, `hist = []` | 30 epochs gave the largest single gain of Phase 2 |
| 39 | starts the clock. The time includes the six evaluations | |
| 41 | `model.train()` switches on the training behaviour of special layers (BatchNorm, dropout). The baseline has none, so nothing changes; it is good habit | with BatchNorm it is essential |
| 42 | `randperm(6000)` makes a random order of the numbers 0 to 5999; `split(64)` cuts it into 94 pieces | without shuffling, every epoch repeats the same batches |
| 43 | `Xtr[j]` picks the 64 images of this batch; `model(…)` runs `forward` | |
| 44, 45 | loss, gradients, update (@sec-loss, @sec-adam) | without `zero_grad()` old gradients accumulate |
| 46 | `model.eval()` switches to evaluation behaviour | |
| 47 | `torch.no_grad()` tells PyTorch not to store anything for backpropagation: less memory, faster | the result is the same, but slower |
| 48 | `iou` compares 1,000 predicted boxes with 1,000 labels and returns 1,000 values | |
| 49 | `c.argmax(1)` picks the class with the largest score for each image | |
::end

::fig fig-loop | ch4_loop.png | 15.8 | The loop of `baseline.py`. One iteration uses 64 images and changes all parameters once. | Flow diagram of one training iteration and the epoch loop

::check A detail of the course file
`baseline.py` evaluates the *test* images after every epoch and plots the curve. This is convenient for a demonstration, but if anybody chose the number of epochs from this curve, the test set would become a validation set. The project therefore left the file unchanged, chose nothing from its curve and did all development on a separate validation split (@sec-protocol).
::end

::code baseline.py:51-57

Lines 51 to 53 collect the results of the last epoch. `(io >= 0.5).mean()` first makes a list of True and False; its mean is the share of True. `sum(p.numel() for p in model.parameters())` counts the parameters. Lines 54 to 57 draw the curve and write the JSON file.

::fig fig-phase1 | ch4_phase1.png | 14.4 | Ten trainings of `baseline.py` (logs in `outputs/baseline/seed_runs/`). Classification is solved after two or three epochs. The boxes are still improving when training stops. | Accuracy and mean IoU per epoch for ten seeds

## Measuring the class: accuracy, confusion matrix, precision, recall, F1 {#sec-class-metrics}

**Accuracy** is the share of images with the correct class. It is fair here because the classes are balanced.

The **confusion matrix** shows *which* errors occur. Row = true class, column = predicted class. Correct answers are on the diagonal. Three measures can be read from it for every class:

::eq eq-prf
\text{precision} = \frac{TP}{TP + FP} , \qquad \text{recall} = \frac{TP}{TP + FN} , \qquad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
::end
::where
$TP$ : the number of images of this class that were found (true positives)
$FP$ : the number of images of other classes that were called this class (false positives)
$FN$ : the number of images of this class that were called something else (false negatives)
::end

Precision asks “when the model says circle, is it right?” Recall asks “how many of the circles does it find?” F1 is their harmonic mean: it is high only if both are high. The *macro* average treats all classes alike, the *weighted* average counts larger classes more. With balanced classes they are almost equal.

::example Precision and recall for “circle” in a weak model
Student with 26k parameters, seed 1, validation images (@fig-ch8-confusion): 199 circles were called circle, 81 square, 54 triangle. 91 squares and 6 triangles were also called circle.

- Precision = 199 / (199 + 91 + 6) = 199 / 296 = **0.672**
- Recall = 199 / (199 + 81 + 54) = 199 / 334 = **0.596**
- F1 = 2 · 0.672 · 0.596 / (0.672 + 0.596) = **0.632**

The accuracy of the same model is 0.759. The F1 of “circle” shows that one class is in trouble.
::end

::fig fig-confusion | ch4_confusion.png | 17.0 | Confusion matrices on the test set, calculated from the predictions that were saved in the single official evaluation. Three trainings × 1,000 images = 3,000 decisions per matrix. Nothing was evaluated again. | Four confusion matrices: baseline, teacher, final model and the 25k student

{M} The baseline makes 2 errors in 3,000 test decisions, the final model 1, the teacher none. Class accuracy is therefore not the problem to solve. {M} Macro F1 on the test set: baseline 0.9993, C 0.9990, final model 0.9997, teacher 1.0000 (`docs/CLASSIFICATION_METRICS.md`). These metrics were added after all decisions and changed none of them.

## Measuring the box: intersection over union {#sec-iou}

::code shapes.py:29-35 | The IoU function that every result of the project uses

::eq eq-iou
\mathrm{IoU} = \frac{\text{area of the intersection}}{\text{area of the union}} = \frac{I}{A_P + A_T - I}
::end
::where
$I$ : the shared area
$A_P, A_T$ : the areas of the predicted and the true box
::end

Lines 31 and 32 convert centre and size into the four edges. `a[..., 0]` means “the first number of every box”, for any number of boxes at once. Line 33 finds the width and height of the overlap: the smaller right edge minus the larger left edge. `np.clip(…, 0, None)` replaces negative values by 0, which happens when the boxes do not touch. Line 35 subtracts the shared area once, because it is contained in both areas.

::example IoU by hand
Truth (0.50, 0.50, 0.25, 0.25), prediction (0.52, 0.49, 0.27, 0.23). In pixels:

- Truth: left 24.00, right 40.00, top 24.00, bottom 40.00, area 16 · 16 = 256.00
- Prediction: left 24.64, right 41.92, top 24.00, bottom 38.72, area 17.28 · 14.72 = 254.36
- Overlap: width 40.00 − 24.64 = 15.36, height 38.72 − 24.00 = 14.72, area 226.10
- IoU = 226.10 / (254.36 + 256.00 − 226.10) = 226.10 / 284.26 = **0.795**
::end

::fig fig-iou | ch4_iou.png | 15.4 | Four predictions for an 18 px object. Green dashed: true box, blue: prediction, light blue: shared area. | Four pairs of boxes with increasing IoU

**Mean IoU** is the average over all images. It is the main measure of the project, because it reacts to every small improvement. **IoU ≥ 0.5** counts a box as a hit if more than half of the common area is shared; this convention comes from the PASCAL VOC benchmark [@everingham2010]. **IoU ≥ 0.75** is a strict test: for an 18-px object it allows a shift of only 2.6 pixels instead of 6. Benchmarks such as COCO use several thresholds for the same reason [@lin2014].

::fig fig-iou-dist | ch4_distribution.png | 15.4 | Validation IoU of every image. At the threshold 0.5 the baseline looks almost perfect (98.6 %). At 0.75 it fails for almost a quarter of the images (77.0 %). The final model is far to the right. | Histogram and threshold curve of IoU for baseline and final model

The choice of the threshold decides whether a problem is visible at all. With IoU ≥ 0.5 alone, nobody would have seen that the baseline places its boxes imprecisely.

## Non-maximum suppression, and why this project does not need it {#sec-nms}

Detectors predict many boxes per image, and several of them usually cover the same object. *Non-maximum suppression* (NMS) removes the duplicates:

1. Sort the boxes by score.
2. Keep the best box. Delete every other box whose IoU with it is at least a threshold, for example 0.5.
3. Repeat with the best box that is left.

::fig fig-nms | ch4_nms.png | 11.6 | A worked example (`inspect_model.py`). B and C overlap A with IoU 0.76 and 0.63, E overlaps D with 0.63. A and D remain. | Five candidate boxes before and two boxes after non-maximum suppression

In the example, A (score 0.92) is kept first. IoU(A, B) = 0.763 and IoU(A, C) = 0.635 are above 0.5, so B and C disappear. D (0.88) is next; IoU(D, E) = 0.634 deletes E. The result is one box per object.

Our network returns exactly one box per image, because every image contains exactly one object. There are no duplicates, so NMS would have nothing to do. It would become necessary if the network predicted one box per grid cell.

## Five baseline results and what they mean {#sec-baselines}

::fig fig-baselines | ch4_baselines.png | 15.0 | Five numbers for “the baseline”. They agree within the noise of the seeds; they differ in computer, seeds, number of training images and evaluation images. | Dot plot of five baseline results

::table tab-baselines | Which baseline is which? | widths=3.5,4.0,2.0,2.1,5.4 align=llccl
| Baseline | Training | Mean IoU | IoU ≥ 0.75 | Use it for |
| 1 lecturer | `baseline.py`, unknown PC and PyTorch version | 0.8305 | 0.874 | checking that the file works as intended |
| 2 reproduction | `baseline.py`, seed 0, Ryzen 5 7600X, 17.6 s | 0.8385 | 0.868 | row 0 of the official results table |
| 3 ten seeds | `baseline.py`, seeds 0–9 | 0.8241 ± 0.0134 | 0.840 ± 0.040 | the noise of a single training |
| 4 controlled, validation | `p2_baseline`, 5,000 images, seeds 0–4 | {{v:p2_baseline}} | {{v75:p2_baseline}} | **all decisions** of Phases 2 to 4 |
| 5 controlled, test | `p2_baseline`, 6,000 images, seeds 0–2 | {{t:p2_baseline}} | {{t75:p2_baseline}} | **the final comparison** with the new models |
::end

**Why do they differ?**

- *1 and 2:* same code and seed, but another processor and probably another PyTorch version. {M} The difference (+0.008) is smaller than one standard deviation between seeds. The exact cause cannot be isolated, because the lecturer's versions are not stated.
- *2 and 3:* seed 0 is a slightly lucky seed. A single run is one draw from a distribution.
- *3 and 4:* number 4 learns from 5,000 instead of 6,000 images, with 474 instead of 564 updates, and is measured on other images.
- *4 and 5:* number 5 uses all 6,000 images again. {M} Its mean is close to number 2 and within one SD of number 3.

::warn Comparing the wrong numbers
“The final model improves the baseline from 0.807 to 0.952” mixes validation and test. The correct statements are 0.807 → 0.951 (validation) or 0.836 → 0.952 (test).
::end

The running time depends on the hardware even more than the accuracy depends on the seed: {M} 35 s on the lecturer's laptop, 17.6 s on the project PC, 26 s in a cloud CPU container and 3.5 s on a T4 GPU for the same six epochs. Compare times only on the same machine.

::summary
- One epoch is 94 updates; six epochs are 564 updates.
- Accuracy, precision, recall and F1 describe the class. IoU describes the box. The threshold 0.75 reveals a weakness that 0.5 hides.
- NMS removes duplicate boxes. One object and one box per image make it unnecessary.
- Number 4 (validation, 0.807) is the reference for decisions, number 5 (test, 0.836) the reference for the final result.
::end
