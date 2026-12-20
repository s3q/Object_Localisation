# Phase 2: testing one change at a time {#ch-phase2}

::goals
- Set up experiments so that a result can be trusted.
- Understand the theory, the code and the measured effect of 17 individual changes.
- Learn why well-known techniques did not help here, and what that teaches.
::end

## The protocol: how to compare fairly {#sec-protocol}

Phase 2 started on 15 December 2026 at 16:59 with a question: what limits the baseline, and what improves it? Before the first run, the rules were written into `DEVELOPMENT_PLAN.md`:

- **Split.** The 6,000 training images are divided once into 5,000 for training and 1,000 for validation, with equal class shares (seed 4216). The indices never change.
- **One change per experiment**, compared with a named reference on the same seeds.
- **Three seeds** for every configuration. Unclear results get two more.
- **A decision rule** fixed in advance: keep a change if its gain in validation mean IoU is larger than two standard errors and accuracy does not fall by more than 0.5 percentage points (@sec-rule explains the numbers).
- **The test set is locked.** `load_test` refuses to work until all decisions are frozen.

::code shapevision/data.py:55-69 | The stratified split: every class is divided in the same proportion

The code follows the idea “one program, many configurations”. Instead of copying `baseline.py` for every idea, the package `shapevision/` contains one model family, one loss function and one training loop with options. An experiment is a small dictionary of changes:

::code shapevision/experiments.py:66-70

`add` copies the baseline configuration and changes only what is named. Before and after are therefore easy to compare: *before* is the default, *after* is the one key in the entry. `run_experiments.py p2_giou --seeds 0 1 2` trains it, and `phase2_report.py` makes the tables.

::card p2_baseline

## Look at the errors first {#sec-failure}

Before trying ideas, the project asked *where* the baseline fails. This costs no training and decides which ideas are worth testing.

::fig fig-failure | ch5_failure.png | 17.0 | Failure analysis on the validation images. Left: small objects have lower IoU. Right: the four worst images are small triangles at the bottom edge; the predicted boxes (blue) are shifted. | Scatter plot of IoU against size and four failed predictions

{M} Object size explains most of the variation (rank correlation +0.67). Contrast and clutter do not (@sec-stats). {M} The simple brightness rule of @ch-fundamentals reaches 0.933 on the same images. So the information is in the picture; the network does not use it precisely enough. Two conclusions followed: noise or contrast augmentation was *not* tested, because there was no such weakness, and 0.90 was set as a realistic target for Phase 3.

## All results at a glance

::fig fig-p2-effects | ch5_effects.png | 14.6 | The 17 changes of Phase 2. Points right of the dashed line improved validation mean IoU. A change is accepted only if its whole bar is on the right and accuracy did not suffer. | Effect sizes with error bars for all Phase 2 changes

::data tab-p2 | Phase 2 on the validation images (mean ± SD over seeds). References: `p2_baseline`, for early stopping and AdamW `p2_epochs30`. | effects p2_baseline p2_epochs30 p2_earlystop p2_cosine p2_adamw p2_boxw1 p2_boxw2 p2_boxw10 p2_boxw20 p2_giou p2_diou p2_sl1_giou p2_bn p2_coordconv p2_softargmax p2_hflip p2_hvflip p2_square | keep=no

::fig fig-p2-curves | ch5_curves.png | 17.0 | Learning curves of the 6-epoch configurations (validation mean IoU, mean of seeds 0–2). | Four panels of learning curves grouped by family

The next four sections explain the theory of each family and then document every experiment on a card. All runs use the same data, and the cards repeat only what differs.

## Training: how long and with which steps? {#sec-p2-training}

**More epochs.** Each update moves the weights a little. Whether the model has seen enough updates is visible in the curve: if validation error still falls at the end, training stopped too early.

**Learning-rate schedule.** With a constant rate the weights keep jumping around the minimum, like a ball that never comes to rest. *Cosine decay* reduces the rate smoothly to zero [@loshchilov2017]:

::eq eq-cosine
\eta_k = \frac{\eta_0}{2} \left( 1 + \cos \frac{\pi k}{K} \right)
::end
::where
$\eta_0$ : the starting rate, 0.001
$k$ : the number of the current update
$K$ : the number of all updates
::end

::code shapevision/train.py:63-72 | The schedule. `t` runs from 0 to 1 during training

::fig fig-schedule | ch5_schedule.png | 14.2 | The same cosine in a short and in a long training. In the short one, the rate is already halved when the classifier has not converged. | Learning rate against epoch for 6 and 30 epochs

**Weight decay.** AdamW multiplies every weight by (1 − η·λ) before each step, so unused weights shrink slowly towards zero. With η = 0.001 and λ = 0.05 the factor is 0.99995 per step, or 0.89 over 2,370 steps for a weight that receives no gradient.

**Early stopping** keeps the weights of the best validation epoch instead of the last one.

::card p2_epochs30
::card p2_earlystop
::card p2_cosine
::card p2_adamw

## Loss: what exactly should become small? {#sec-p2-loss}

**The weakness of smooth-L1.** It adds up four coordinate errors in fractions of the image. An error of one pixel costs the same on a 10-px and on a 26-px object, although the IoU falls to 0.82 in the first case and only to 0.93 in the second. The loss and the score do not agree about what is bad.

::fig fig-smoothl1 | ch5_smoothl1.png | 14.6 | Smooth-L1 and squared error. The gradient, not the loss value, moves the weights: for a 1-px error the gradient of smooth-L1 is ten times that of the squared error. | Loss and gradient curves against the coordinate error

**IoU as a loss.** 1 − IoU measures exactly what is evaluated. But if the boxes do not touch, IoU is 0 everywhere and the gradient is zero: the network does not learn in which direction to move. *Generalised IoU* (GIoU) adds a penalty for the empty part of the smallest box C that encloses both [@rezatofighi2019]. *Distance IoU* (DIoU) adds the distance of the centres [@zheng2020]:

::eq eq-giou
L_{GIoU} = 1 - \mathrm{IoU} + \frac{|C| - |P \cup T|}{|C|} , \qquad L_{DIoU} = 1 - \mathrm{IoU} + \frac{d^2}{c^2}
::end
::where
$P, T$ : the predicted and the true box
$C$ : the smallest box around both
$d$ : the distance of the two centres
$c$ : the diagonal of *C*
::end

::fig fig-giou | ch5_giou.png | 14.8 | Both losses for two pairs of boxes, calculated with the project's code. For separated boxes, 1 − IoU is always 1, but GIoU and DIoU still grow with the distance. | Two pairs of boxes with enclosing box, centre distance and loss values

::example GIoU and DIoU by hand (left pair of the figure)
True box: centre (28, 30), side 18. Predicted box: centre (34, 35), side 16 (pixels).

1. Overlap: from x = 26 to 37 and y = 27 to 39, so 11 · 12 = 132. Union: 324 + 256 − 132 = 448. IoU = 132 / 448 = **0.295**.
2. Enclosing box: x from 19 to 42, y from 21 to 43, so 23 · 22 = 506. Empty part: (506 − 448) / 506 = 0.115. GIoU loss = 0.705 + 0.115 = **0.820**.
3. Centre distance: √(6² + 5²) = 7.81. Diagonal: √(23² + 22²) = 31.83. Ratio squared: 61 / 1013 = 0.060. DIoU loss = 0.705 + 0.060 = **0.766**.
::end

::code shapevision/losses.py:34-60 | The complete implementation. `clamp(min=0)` handles boxes that do not touch, `eps` avoids a division by zero

**Loss weights.** With two tasks on one body, the weights decide the mixture of gradients in the shared layers (@sec-adam). The factor 5 of the baseline was a guess, so it was tested.

::card boxweight
::card p2_giou
::card p2_diou
::card p2_sl1_giou

::fig fig-broken | ch5_broken.png | 17.0 | Three mechanisms behind rejected changes. Left: BatchNorm gives unstable validation losses. Middle: CoordConv learns more slowly. Right: the stronger the box loss, the later the classifier converges. | Validation class loss with BatchNorm, accuracy with CoordConv, accuracy with IoU losses

## Architecture: a better structure {#sec-p2-arch}

**BatchNorm** rescales every channel over the images of a batch and then learns its own scale γ and shift β [@ioffe2015]:

::eq eq-bn
\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} , \qquad y = \gamma \hat x + \beta
::end
::where
$\mu_B, \sigma_B^2$ : mean and variance of this channel in the current batch
$\epsilon$ : a tiny number against division by zero
::end

During evaluation there is no batch to rely on. The layer then uses running averages collected during training. If these averages do not fit the current weights, training and evaluation differ. This is the key to its failure here.

**CoordConv** gives the first convolution two extra images: one contains the x position of every pixel, the other the y position [@liu2018].

**Soft-argmax** replaces the two centre outputs of the dense layer by the centre of mass of a learned heat map. It is the most important idea of the project and has its own chapter (@ch-softargmax).

::code shapevision/models.py:39-51 | One convolution block with its options

::card p2_bn
::card p2_coordconv
::card p2_softargmax

## Data and post-processing {#sec-data-changes}

**Flips.** A mirrored image is a new training example for free, if the label is mirrored too. Column *i* of a 64-column image goes to column 63 − *i*. The label counts positions in units of 64 pixels, so the new centre is

::eq eq-flip
x' = \frac{63}{64} - x
::end

not 1 − x. {M} The wrong formula would shift every box by exactly one pixel. That alone limits the IoU of a 10-px object to 0.82 (`tests/test_core.py` checks the mapping).

::fig fig-flips | ch5_flips.png | 11.6 | A horizontal flip gives a picture that the generator could have produced. A vertical flip turns the triangle upside down, which never happens in the data. | Original, horizontally flipped and vertically flipped image

::card p2_hflip
::card p2_hvflip
::card p2_square

## What Phase 2 teaches {#sec-p2-lessons}

**Accepted:** 30 epochs, GIoU, soft-argmax. Early stopping and square boxes passed the rule but were not used further. **No clear benefit:** box weights 10 and 20, horizontal flips. **Rejected:** nine changes.

Why did famous techniques fail? Not because they are bad, but because each one solves a particular problem:

::table tab-why | A technique helps only if its problem exists | widths=3.4,6.0,7.6 align=lll
| Technique | The problem it solves | Situation in this project |
| weight decay, flips | over-fitting | {M} the gap between training and validation was small |
| BatchNorm | difficult optimisation of deep networks | {P} three convolutions train well without it; its noise hurts precise regression |
| CoordConv | a network that cannot know positions | {P} the flattened map already encodes positions |
| cosine decay | noise of late steps | {M} 6 epochs ended before that noise mattered |
| DIoU instead of GIoU | slow centre correction | {M} similar boxes, but accuracy failed the guard |
::end

Three general lessons:

1. **Complexity is not progress.** BatchNorm, CoordConv and AdamW add machinery and improved nothing. The best changes were “train longer”, “measure what you score” and “use geometry”.
2. **The budget is part of the result.** Cosine decay and smooth-L1 + GIoU failed with 6 epochs. Both were accepted with 30 epochs. A failure must be recorded with its conditions.
3. **Few seeds can deceive.** After three seeds, flips on R looked like +0.008. After five, the estimate was +0.003. On the test set, the order of similar configurations also changed: {M} GIoU alone (0.851) beat smooth-L1 + GIoU (0.848), although validation said the opposite (0.842 and 0.854). Differences of this size are noise.

::summary
- Fix the split, the seeds and the decision rule before the first experiment. Change one thing at a time.
- Analyse the errors first. Here: precision on small objects, not detection.
- Largest single gains: 30 epochs (+0.066), soft-argmax (+0.046), GIoU (+0.035).
- A technique helps only if the problem that it solves is present.
::end
