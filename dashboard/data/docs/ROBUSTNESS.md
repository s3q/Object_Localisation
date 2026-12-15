# Robustness check — exploratory, after the freeze

**Question.** The test set comes from the same generator as the training set. How do the models behave when one property of the images leaves the training range?

**Status.** Exploratory. The check was made after every decision was frozen. Nothing was trained, no model was chosen or changed, and the test images were not used.

```
python tools/robustness_check.py            # about 2 minutes; writes outputs/robustness/
python tools/robustness_check.py --draw     # only redraws the figure
```

---

## 1. Method

| Item | Setting |
|---|---|
| Models | The frozen full-data models: baseline, C, recommended and teacher; **3 retrains each** (seeds 0–2) |
| Scenes | 1000 newly generated scenes per level (generator seed 10000; the training seed is 0, the test seed is 1) |
| Change | One property at a time. The random draws are the same at every level, so only that property changes. |
| Levels | Noise SD 0–0.20 (training: 0.08); object contrast 0.15–1.0 (0.5–0.8); object size 6–36 px (10–26 px); clutter brightness 0–5 × (1 ×) |
| Reported | Mean over the 3 retrains; error bars show ± 1 SD |

![Robustness of four models](figures/outputs__robustness__fig_robustness.png)

**Figure 1.** Mean IoU (top) and class accuracy (bottom) when one image property changes. Green: the range or value used in training.

## 2. Results

| Condition | Metric | Baseline (549k) | C (548k) | **Recommended (44k)** | Teacher D (597k) |
|---|---|---|---|---|---|
| Training conditions (noise 0.08) | accuracy / mean IoU | 0.997 / 0.840 | 0.999 / 0.937 | 0.999 / 0.955 | 1.000 / 0.961 |
| Noise 0.12 (1.5 ×) | accuracy | 0.887 | 0.858 | **0.799** (0.667, 0.732, 0.999) | 1.000 |
| | mean IoU | 0.772 | 0.897 | **0.905** | 0.957 |
| No noise at all | mean IoU | 0.686 | 0.769 | **0.751** | 0.961 |
| Contrast 0.30 (training minimum 0.5) | mean IoU | 0.486 | 0.692 | **0.562** | 0.701 |
| Clutter 3 × brighter | mean IoU | 0.446 | 0.793 | **0.703** | 0.839 |
| Objects of 36 px (training maximum 26) | mean IoU | 0.732 | 0.758 | **0.896** | 0.631 |

## 3. What this suggests

1. **All models are specialists.** They perform as tested only under the conditions they were trained on.
   - At 1.5 × the training noise, the recommended model confuses shapes in about one image in five on average.
   - The result depends strongly on the retrain: 67 %, 73 % and 99.9 % accuracy for seeds 0, 1 and 2. The deployed file is seed 0.
2. **Compression is not the main cause of the noise problem.** C has 12 times more parameters but the same trunk with one convolution per block, and it degrades in the same way (0.858 ± 0.12 against 0.799 ± 0.18). The teacher, with two convolutions per block, does not. A deeper trunk averages more pixels before it decides; that is a plausible reason, not a tested one.
3. **The compact model is weaker against bright clutter and low contrast** than C and the teacher.
4. **It is better with objects larger than in training** (0.896 against 0.631 for the teacher at 36 px).

**Consequence for use.** The recommended model is the best choice for images from this generator. For noisier images, the teacher is the safer packaged model. The proper fix would be training data that cover the expected noise, contrast and clutter; this was not done, because every decision was already frozen.

## 4. Limits of this check

- It uses three retrains and one scene seed, and changes one property at a time. Combinations were not tested.
- The levels were chosen by hand for illustration.
- It says nothing about photographs.
- It must not be used to choose between the frozen models for the course result: that selection was made by the rule fixed in advance.
