# Phase 3: combining and tuning {#ch-phase3}

::goals
- Follow the path from R to C to D, with the number behind every step.
- Apply the decision rule yourself: mean, SD, standard error, verdict.
- Understand why gains do not add up and how a small, honest search works.
::end

## The path from 0.807 to 0.959

::fig fig-tree | ch6_tree.png | 16.4 | The development in one picture (validation mean IoU). Each column starts from the model above it. | Family tree of the models with validation scores

**R, the reference**, is the baseline with 30 epochs. Why 30? It was the largest gain of Phase 2, its curve was almost flat at the end, and it cost only five times more time (about 90 s per run in a cloud CPU container). And why did the course baseline use only 6? {P} The file says “about 1 minute on a laptop CPU”: it was designed to run quickly in a lesson, not to be optimal. Every Phase 3 idea is compared with R, so a gain cannot come from longer training alone.

The work had four stages:

::table tab-stages | The four stages of Phase 3 | widths=1.6,6.6,4.2,4.6 align=llll
| Stage | Question | Runs | Result |
| A | Which changes still help at 30 epochs? | 6 changes on R, 3 seeds | cosine, soft-argmax and both GIoU variants kept |
| B | Do they work together, and is each part needed? | C and 5 variants, 5 seeds | C = 0.931 |
| C | Can a setting of C be improved? | 10 variants, 2 seeds; 3 finalists, 3 seeds | deep, 60 epochs, batch 32 |
| D | Do the finalists work together? | 1 configuration, 3 seeds | D = 0.959, the teacher |
::end

## The decision rule with real numbers {#sec-rule}

Several seeds give several scores. Their average is the estimate, their spread tells how reliable it is.

::eq eq-sd
\bar x = \frac{1}{n} \sum_{i=1}^{n} x_i , \qquad s = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar x)^2}
::end

*s* is the standard deviation (SD): how much single trainings differ. The average of *n* trainings is more reliable than one of them; its uncertainty is s / √n. For the difference of two averages, the two uncertainties add up like the sides of a right-angled triangle:

::eq eq-se
\Delta = \bar x_{\text{new}} - \bar x_{\text{ref}} , \qquad SE = \sqrt{\frac{s_{\text{new}}^2}{n} + \frac{s_{\text{ref}}^2}{n}}
::end
::where
$\Delta$ : the measured gain
$SE$ : its standard error
$n$ : the number of seeds of each configuration
::end

**Keep** if Δ > 2 SE and accuracy falls by at most 0.5 points. **Inconclusive** if Δ is positive but not larger than 2 SE; then both configurations get seeds 3 and 4 and the rule is applied again. **Reject** if Δ ≤ 0 or the accuracy guard fails.

::example Is cosine decay a real improvement?
Validation mean IoU for seeds 0, 1, 2. R: {{run:p2_epochs30/dev/0/val_mean_IoU}}, {{run:p2_epochs30/dev/1/val_mean_IoU}}, {{run:p2_epochs30/dev/2/val_mean_IoU}}. With cosine: {{run:p3_cos/dev/0/val_mean_IoU}}, {{run:p3_cos/dev/1/val_mean_IoU}}, {{run:p3_cos/dev/2/val_mean_IoU}}.

1. Averages: 0.8748 and 0.8941. Δ = **+0.0192** (from the unrounded values).
2. Standard deviations: 0.0114 and 0.0061.
3. SE = √(0.0114² / 3 + 0.0061² / 3) = √(0.0000433 + 0.0000124) = 0.0075. Two SE = **0.0149**.
4. 0.0192 > 0.0149, and accuracy did not fall. Verdict: **keep**. The ratio z = Δ / SE is 2.6.
::end

::fig fig-rule | ch6_rule.png | 15.8 | The rule in pictures. Dots: single trainings; thick lines: averages; right: the difference with ± 2 SE. If the bar contains zero, the result is not clear. | Three examples of the decision rule: keep, no clear benefit, reject

::code shapevision/report.py:65-82 | The rule as code. Nobody decides by eye

**What the rule can and cannot do.** Two standard errors correspond roughly to a 95 % interval for many seeds. {P} With only three seeds the true confidence is lower, roughly 90 %. With dozens of comparisons, one false “keep” is possible. This is why the final test evaluation exists.

## Stage A: one change on R {#sec-stage-a}

::data tab-stage-a | Stage A, validation. The reference is R; for BatchNorm it is R with cosine decay. | effects p2_epochs30 p3_cos p3_sa p3_giou p3_sl1giou p3_hflip p3_cos_bn

::card p3_cos
::card p3_sa
::card p3_giou
::card p3_sl1giou
::card p3_hflip
::card p3_cos_bn

## Stage B: the combination C {#sec-stage-b}

::code shapevision/experiments.py:147-150 | C in the registry: three changes on R

::card p3_comb

**Why do gains not simply add up?** Suppose two people each can carry half of the boxes in a room. Together they do not carry 100 % if they take the same boxes. Cosine decay removes noise of late training, nobody else does that. But soft-argmax and GIoU both repair the same weakness, the imprecise centre.

::fig fig-additivity | ch6_additivity.png | 15.6 | Left: the gain of each part alone and inside C. Right: the sum of the single gains against the measured gain of C. Bars: ± 2 SE. | Bar charts of single and combined gains

The *interaction* is the difference between the two bars of a part. {M} For soft-argmax it is −0.036 ± 0.017: almost its whole single gain disappears when GIoU is present. For cosine (−0.006 ± 0.018) and GIoU (−0.008 ± 0.014) the interaction is within the noise.

::card stageb

## Stage C: a small, honest search {#sec-screen}

A network has many settings, the *hyper-parameters*. Testing all combinations of ten settings with three values each would need 59,049 trainings. Stage C instead changed one setting of C at a time, with two seeds, and used the result only for a ranking. The three best were then completed to three seeds and judged by the rule.

::fig fig-screen | ch6_screen.png | 13.8 | Screening. Each line joins the two paired differences (same seed, variant minus C). | Dot plot of ten variants of C

::data tab-screen | The ten variants. Only the first three were judged; the others are screening results with two seeds. | effects p3_comb p3_hp_deep p3_hp_ep60 p3_hp_bs32 p3_hp_wide p3_hp_lr2e3 p3_hp_l1w10 p3_hp_giou4 p3_hp_giou1 p3_hp_lr5e4 p3_hp_bs128

Why these ten? They cover the three resources of a training: *capacity* (wider, deeper), *optimisation* (epochs, batch size, learning rate up and down) and the *balance of the losses* (three weights). Each has a clear reading:

- **Larger capacity helps**, and depth is the better investment: +48,496 parameters gave twice the gain of +593,728.
- **More optimisation helps**: more epochs, smaller batches and a higher rate all gain; a lower rate and larger batches lose.
- **The loss weights do not matter much** near the chosen values.

**Why smaller batches?** With 5,000 images, batch size 64 gives 79 updates per epoch, batch size 32 gives 157. The network sees the same images, but corrects itself twice as often.

::card screen
::card p3_hp_deep
::card p3_hp_ep60
::card p3_hp_bs32

## Stage D: the teacher {#sec-stage-d}

::code shapevision/experiments.py:191-194 | D in the registry. It inherits everything else from C

::card p3_d

::fig fig-p3-curves | ch6_curves.png | 15.8 | Learning curves of R, C and D. The decaying rate removes the jumping of R. D is above C from the start and still improves slowly until epoch 50. | Validation IoU and box error of R, C and D

**What exactly produced D?** Starting from the baseline: 30 epochs (+0.066), then cosine decay, soft-argmax and GIoU together (+0.058), then two convolutions per block, 60 epochs and batch size 32 together (+0.027). The sum is 0.152, from 0.807 to 0.959.

**Was D chosen fairly?** The choice was made by code with a rule written before the results: highest validation IoU among C, the kept finalists and D, with accuracy at least 0.99. The result is stored in `outputs/phase3/teacher.json` and the program refuses to change it later.

::data tab-stage-d | From C to D (validation) | effects p3_comb p3_hp_deep p3_hp_ep60 p3_hp_bs32 p3_d

## Which errors remain? {#sec-errors-d}

::table tab-errors | Error analysis on validation images. “Centre only” combines the predicted centre with the true size, “size only” the reverse. | widths=2.6,2.2,3.0,2.8,3.2,3.2 align=lccccc
| Model | Mean IoU | IoU, centre error only | IoU, size error only | Mean centre error x / y (px) | Mean size error w / h (px) |
| C | 0.931 | 0.953 | 0.949 | 0.2 / 0.2 | 0.45 / 0.45 |
| **D** | **0.959** | **0.973** | **0.970** | **0.11 / 0.13** | **0.25 / 0.25** |
::end

{M} D is wrong by about a tenth of a pixel in the centre and a quarter of a pixel in the size. The errors are spread evenly over centre and size, and small objects are still the hardest. {P} Part of the rest is not an error of the model: the label box is a real number, but the drawing follows whole pixels (@sec-example). D is probably close to the best possible value for this data set.

## How Phase 3 looks on the test set

::table tab-p3-test | Test results (three trainings on all 6,000 images, evaluated once after the freeze) | widths=4.6,3.4,3.0,3.0,3.0 align=lcccc
| Model | Validation mean IoU | Test mean IoU | Test accuracy | Test IoU ≥ 0.75 |
| baseline | {{vm:p2_baseline}} | {{t:p2_baseline}} | {{ta:p2_baseline}} | {{t75:p2_baseline}} |
| R | {{vm:p2_epochs30}} | {{t:p2_epochs30}} | {{ta:p2_epochs30}} | {{t75:p2_epochs30}} |
| R + soft-argmax | {{vm:p3_sa}} | {{t:p3_sa}} | {{ta:p3_sa}} | {{t75:p3_sa}} |
| R + GIoU instead | {{vm:p3_giou}} | {{t:p3_giou}} | {{ta:p3_giou}} | {{t75:p3_giou}} |
| C | {{vm:p3_comb}} | {{t:p3_comb}} | {{ta:p3_comb}} | {{t75:p3_comb}} |
| C, deep | {{vm:p3_hp_deep}} | {{t:p3_hp_deep}} | {{ta:p3_hp_deep}} | {{t75:p3_hp_deep}} |
| **D** | **{{vm:p3_d}}** | **{{t:p3_d}}** | **{{ta:p3_d}}** | **{{t75:p3_d}}** |
::end

{M} The large steps (baseline → R → C → D) are confirmed. The small differences inside stage A are not: on the test set GIoU alone (0.920) is ahead of soft-argmax (0.913), on validation it was the reverse. This is what the error bars predicted.

::summary
- R = baseline with 30 epochs. C = R + cosine + soft-argmax + GIoU. D = C + deeper blocks + 60 epochs + batch 32.
- Keep a change only if Δ > 2 SE. With three seeds the SE of mean IoU was typically 0.002 to 0.015.
- Gains overlap when two changes repair the same weakness. Test the combination, then remove parts one by one.
- Screening with two seeds ranks ideas; it proves nothing.
::end
