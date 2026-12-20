"""The explained part of every experiment card. Numbers of runs, times and results are added by guide_data.py from the records.

Keys of each entry (they follow the 20 points of the guide):
  problem (1) matters (2) solution (3) concept (4) expect (5) alternatives (6) code (7) files (8) why (17) lesson (18) next (19)
Points 9-16 and 20 (data, settings, hardware, time, result, comparison, decision, commands) are generated from the records.
{M} marks a measured finding, {P} a plausible explanation that was not tested.
"""
REG = '`shapevision/experiments.py`'

CARDS = {
    # ------------------------------------------------------------------------------------------ Phase 2: training
    'p2_baseline': dict(
        title='Controlled baseline',
        problem='`baseline.py` trains on all 6,000 images and prints test results after every epoch.',
        matters='No data are left for choosing between ideas, and every look at the test set makes it less honest.',
        solution='Re-implement the same recipe in a configurable package, hold out 1,000 training images for validation and repeat the training with several seeds.',
        concept='A controlled experiment has one reference, one change at a time, and identical data and seeds.',
        expect='With default options the new code must behave exactly like `baseline.py`; only then are later differences caused by the changes.',
        alternatives='k-fold cross-validation (k times the cost); extra generated images with a new seed (the course fixes the training set).',
        code='`train_run` repeats the loop of `baseline.py`; the default options of model, loss and optimiser are the baseline.',
        files='`shapevision/train.py` 104–278, `models.py` 54–115, `losses.py` 63–78, `data.py` 55–81; registry entry: ' + REG + ' 66–67.',
        why='{M} After two epochs every weight is bit-identical to a copy of the `baseline.py` loop with the same seed (`tests/test_training.py`). {M} Its validation score (0.807) is lower than the ten-seed test score of Phase 1 (0.824). '
            '{P} It sees 5,000 instead of 6,000 images and therefore makes 474 instead of 564 updates.',
        lesson='The spread over seeds is large (SD 0.016 in mean IoU, 0.071 in IoU ≥ 0.75), so a single run proves nothing.',
        next='It is the reference of every Phase 2 comparison.', decision='Reference.'),
    'p2_epochs30': dict(
        title='30 epochs instead of 6',
        problem='In Phase 1 the best of the six epochs was the fifth or the sixth for all ten seeds: the curve was still rising when training stopped.',
        matters='A network that stops early has not yet used its capacity, so every later comparison would mostly measure who learns fastest.',
        solution='Train five times longer and change nothing else.', concept='Optimisation: more gradient steps bring the weights closer to a minimum of the loss.',
        expect='Lower box error as long as validation error still falls; the risk is over-fitting.',
        alternatives='A larger learning rate (tested later), a better optimiser, or a smaller batch (tested later).',
        code="One line: `optim={'epochs': 30}`; the loop runs `epochs × 79` steps.", files=REG + ' 68–70; loop in `shapevision/train.py` 168–225.',
        why='{M} The largest single gain of Phase 2. Validation IoU still creeps up until epoch 30, while the validation box loss levels off after about 20 epochs and the training loss keeps falling: a small over-fitting gap. '
            '{M} At the constant learning rate, IoU still changes by 0.014 on average (0.037 at most) from one epoch to the next between epochs 20 and 30.',
        lesson='First check whether the reference is trained enough. Many “improvements” of an under-trained model only speed up learning.',
        next='It became R, the reference of Phase 3, and it motivated cosine decay against the jumping.'),
    'p2_earlystop': dict(
        title='Early stopping: keep the best validation epoch',
        problem='With a constant learning rate the last epoch is sometimes a bad one.', matters='The saved model then depends on luck in the last few steps.',
        solution='Save the weights of the epoch with the highest validation mean IoU.', concept='Early stopping is a form of regularisation and of model selection.',
        expect='A higher score than the last epoch.', alternatives='Decay the learning rate so that the last epoch is stable (adopted later); average the weights of several epochs.',
        code="`select='best'` evaluates after every epoch and keeps the best weights in `best.pt`.", files='`shapevision/train.py` 203–210 and 239–256; ' + REG + ' 71–74 (`full_epochs=28`).',
        why='{M} Best epochs 26, 27, 28, 29 and 30; gain +0.012 on validation. {P} Most of it is selection bias: the maximum of several noisy epochs, scored on the same images that chose it, is always optimistic. '
            '{M} On the test set the fixed 28-epoch version reaches 0.8886 against 0.8863 for 30 epochs, a gain of only 0.002.',
        lesson='Never report the validation score of an epoch that this same validation set has chosen.',
        next='Used only as a diagnostic. The final models use a fixed schedule and their last epoch.', decision='Accepted by the rule, but not used for the final models.'),
    'p2_cosine': dict(
        title='Cosine learning-rate decay within 6 epochs',
        problem='Constant steps keep the weights moving around the minimum at the end of training.', matters='The final weights are noisy, which hurts a task that needs sub-pixel precision.',
        solution='Reduce the learning rate from 0.001 to 0 along a half cosine [@loshchilov2017].', concept='Learning-rate schedule: large steps first, small steps at the end.',
        expect='Less noise in the last epochs.', alternatives='Step decay, linear decay, weight averaging.',
        code='`lr_at` computes the rate before every step and writes it into the optimiser.', files='`shapevision/train.py` 63–72 and 173–175; ' + REG + ' 75–77.',
        why='{M} No gain, and accuracy falls to 0.994: at epoch 3 it is 0.967 against 0.991 for the baseline. {P} In a 6-epoch budget the rate shrinks before the classifier has converged; the noise that decay removes matters only in long training.',
        lesson='A technique must be judged in the situation it was made for.', next='Re-tested on 30 epochs in Phase 3, where it was accepted.'),
    'p2_adamw': dict(
        title='AdamW with weight decay 0.05 (30 epochs)',
        problem='95.6 % of the weights sit in one dense layer, which could memorise training images.', matters='Memorised details do not help on new images.',
        solution='Use AdamW: every step also shrinks all weights by the factor 1 − 0.001 × 0.05 [@loshchilov2019].', concept='Regularisation by weight decay: small weights give smoother functions.',
        expect='A smaller gap between training and validation.', alternatives='Dropout, L2 penalty in the loss, a smaller dense layer (Phase 4), more data.',
        code='`make_optimizer` returns `torch.optim.AdamW`.', files='`shapevision/train.py` 75–80; ' + REG + ' 78–80.',
        why='{M} No difference (−0.002 ± 0.034). {M} The final norm of the dense weights is only 1–6 % smaller than with Adam. {P} The gap between training and validation is small after 30 epochs, so there is little for the decay to repair.',
        lesson='Regularisation helps against over-fitting. Measure the over-fitting first.', next='Dropped; Adam stays the optimiser of every model.'),
    'p2_square': dict(
        title='Square boxes by post-processing',
        problem='Every true box is exactly square, but the network predicts width and height separately.', matters='A difference between the two outputs is certainly an error.',
        solution='Replace both by their mean.', concept='Use known structure of the data; averaging two estimates also reduces noise.', expect='A small, free gain.',
        alternatives='Predict one size only (the option `square` of the model; not trained).', code='`square_boxes` averages the two columns after inference.',
        files='`shapevision/metrics.py` 35–38; ' + REG + ' 109–112.',
        why='{M} +0.002, far inside the noise. {M} The two outputs are already almost equal, because both heads learn the same target.',
        lesson='Structure that the data show perfectly is learned quickly; hard-coding it adds little.', next='Kept as free post-processing by the rule, but not built into the deployed model.',
        decision='Accepted by the rule for free post-processing; the effect is within the noise.'),
    # ------------------------------------------------------------------------------------------ Phase 2: loss
    'boxweight': dict(
        title='Box-loss weight 1, 2, 10 and 20', ids='`p2_boxw1`, `p2_boxw2`, `p2_boxw10`, `p2_boxw20`', chip='REJECTED / NO CLEAR BENEFIT', loss='1·CE + *w*·smooth-L1 (β 0.05) with *w* = 1, 2, 10, 20',
        problem='The factor 5 in the loss of `baseline.py` was chosen by hand.', matters='It decides how strongly the shared layers serve the box head instead of the class head.',
        solution='Try 1, 2, 10 and 20.', concept='Multi-task learning: two losses share one body, and their weights set the mixture of gradients.',
        expect='A higher weight improves boxes and may slow down classification.', alternatives='Learned weights (uncertainty weighting), separate bodies, gradient normalisation.',
        code='`l1_weight` in `detection_loss`.', files='`shapevision/losses.py` 70–73; ' + REG + ' 81–84.',
        result='Validation mean IoU: weight 1 **{{v:p2_boxw1}}**, 2 **{{v:p2_boxw2}}**, 5 (reference) **{{v:p2_baseline}}**, 10 **{{v:p2_boxw10}}**, 20 **{{v:p2_boxw20}}**. '
               'Δ ± 2 SE: {{d:p2_boxw1}}, {{d:p2_boxw2}}, {{d:p2_boxw10}}, {{d:p2_boxw20}}. Test means: {{tm:p2_boxw1}}, {{tm:p2_boxw2}}, {{tm:p2_boxw10}}, {{tm:p2_boxw20}}.',
        decision='Weights 1 and 2 rejected. Weights 10 and 20: no clear benefit after five seeds.',
        why='{M} The trend is monotonic, but the gain above 5 stays inside the noise (z = 1.3 and 1.6). {M} Classification learns more slowly: at epoch 3, accuracy is 0.99 with weight 1 or 5 but 0.78 with weight 20.',
        lesson='Below 5 the box head is clearly starved; above 5 there is a flat region.', next='The weight stayed 5. Phase 3 tested 10 again inside the combination, again without effect.'),
    'p2_giou': dict(
        title='GIoU loss instead of smooth-L1',
        problem='Smooth-L1 judges each coordinate separately, in fractions of the image. The score is IoU, which is relative to the object.',
        matters='One pixel of error costs far more IoU on a 10-pixel object than on a 26-pixel object, but smooth-L1 treats both alike.',
        solution='Train on 1 − GIoU, weight 2 [@rezatofighi2019].', concept='Optimise the quantity that is evaluated, in a scale-invariant form that also has a gradient when the boxes do not overlap.',
        expect='Better boxes, above all for small objects.', alternatives='Plain IoU loss, DIoU (tested), CIoU, L1 scaled by the object size.',
        code='`iou_terms` and `iou_loss` compute GIoU with differentiable min and max operations.', files='`shapevision/losses.py` 34–60 and 74–77; ' + REG + ' 85–87.',
        why='{M} IoU ≥ 0.75 rises from 0.77 to 0.89. The gain appears at every size and is largest for 10–14 px objects (0.733 → 0.790). {M} Classification converges later: accuracy 0.51 after epoch 2 against 0.85 for the baseline.',
        lesson='Aligning the loss with the metric is one of the safest improvements.', next='The GIoU term became part of C and of every later model.'),
    'p2_diou': dict(
        title='DIoU loss instead of smooth-L1',
        problem='GIoU reacts weakly when one box lies inside the other.', matters='In that case it contains no information about the direction in which the centre must move.',
        solution='Train on 1 − IoU + (centre distance)² / (diagonal of the enclosing box)², weight 2 [@zheng2020].', concept='A distance term that pulls the centres together.',
        expect='Faster correction of centre errors.', alternatives='GIoU (tested), CIoU (adds an aspect-ratio term, useless for square boxes).',
        code="`iou_loss(..., 'diou')`.", files='`shapevision/losses.py` 55–57; ' + REG + ' 88–90.',
        why='{M} The boxes improve like with GIoU, but accuracy falls by 0.7 points on average and fails the guard of 0.5 points. {M} One of the three seeds causes this (0.975; the others 0.997 and 1.000). Accuracy is still climbing at epoch 6. '
            '{P} With a longer schedule the guard would probably have been passed.',
        lesson='A guard protects the second task. It also makes the result depend on the training budget.', next='Not re-tested: GIoU gave the same boxes without failing the guard.'),
    'p2_sl1_giou': dict(
        title='Smooth-L1 and GIoU together',
        problem='Smooth-L1 gives precise gradients for small errors; GIoU follows the metric. Each lacks what the other has.', matters='The baseline needs both coarse placement and sub-pixel precision.',
        solution='Add both terms with the weights 5 and 2, as DETR does [@carion2020].', concept='Combine complementary losses.', expect='The best boxes of the loss family.',
        alternatives='Other weights; switching from one loss to the other during training.', code='Both `if` branches of `detection_loss` are active.', files='`shapevision/losses.py` 63–78; ' + REG + ' 91–93.',
        why='{M} The largest box gain of all losses (+0.045), but accuracy 0.990 fails the guard. {M} At epoch 3 accuracy is 0.585 against 0.991 for the baseline. {P} Two box terms take an even larger share of the shared gradient, so classification converges later than epoch 6.',
        lesson='A rejection can be a verdict on the training budget, not on the idea.', next='Re-tested on 30 epochs in Phase 3, where accuracy had time to converge, and accepted.'),
    # ------------------------------------------------------------------------------------------ Phase 2: architecture
    'p2_bn': dict(
        title='BatchNorm after every convolution',
        problem='Activations change their scale while the weights learn.', matters='Badly scaled activations can make training slow.',
        solution='Normalise every channel to mean 0 and variance 1 over the batch, then learn a scale and a shift [@ioffe2015].', concept='Better conditioned optimisation, usually faster training.',
        expect='More progress within the same 6 epochs.', alternatives='GroupNorm or LayerNorm (no batch statistics), a smaller learning rate, better initialisation.',
        code='`conv_layers` inserts `nn.BatchNorm2d` and drops the bias of the convolution.', files='`shapevision/models.py` 39–51; ' + REG + ' 94–96.',
        why='{M} Training losses fall normally, but validation is unstable: the class loss of seed 1 is 7.2 after epoch 1 and 1.1 after epoch 4, and the final IoU varies from 0.54 to 0.75. '
            '{P} Training uses batch statistics, evaluation uses running averages; with fast-changing weights the averages lag behind. Batch statistics also add noise to features that must give sub-pixel coordinates.',
        lesson='A standard tool for deep classifiers can hurt a shallow network with a precise regression head.', next='One more test together with a decaying learning rate (Phase 3), again rejected.'),
    'p2_coordconv': dict(
        title='CoordConv: coordinates as extra input channels',
        problem='A convolution gives the same answer at every position, so it does not know where it is.', matters='The box head must output a position.',
        solution='Append two channels with the x and y coordinate of every pixel, from −1 to 1 [@liu2018].', concept='Give the network position information explicitly.', expect='Easier regression of the centre.',
        alternatives='Soft-argmax (tested), position encodings added later in the network.', code='`torch.cat([x, coords])` before the first block; the first convolution gets 3 input channels.',
        files='`shapevision/models.py` 88–95; ' + REG + ' 97–99.',
        why='{M} Worse, caused by slower early learning: accuracy 0.46, 0.54, 0.77 in epochs 1–3 against 0.53, 0.85, 0.99. {P} The strong coordinate channels dominate the faint image at the start. '
            '{P} The flattened 8 × 8 map already tells the dense layer where each feature is, so the coordinates add nothing new here.',
        lesson='Extra information helps only if the architecture lacks it.', next='Tested again in Phase 4 for a model that pools position away, where it did restore part of the localisation.'),
    'p2_softargmax': dict(
        title='Soft-argmax centre head',
        problem='The dense layer has to learn a separate pattern for every possible position.', matters='It needs 524,416 parameters and still places the centre imprecisely.',
        solution='Turn the last feature map into a 16 × 16 heat map and output its centre of mass [@levine2016].', concept='Translation equivariance plus a differentiable weighted average.',
        expect='A sub-pixel centre that works equally well everywhere, with fewer parameters.', alternatives='Plain argmax (not differentiable), heat-map targets, offset regression per cell.',
        code='A 1 × 1 convolution, a softmax over 256 cells and two weighted sums.', files='`shapevision/models.py` 82–87 and 107–110; ' + REG + ' 100–102.',
        why='{M} Better than the baseline from epoch 3 on; IoU ≥ 0.75 rises from 0.77 to 0.93 with 193 fewer parameters. {P} Finding an object is what convolutions do well at every position; the coordinate arithmetic is exact and needs no learning.',
        lesson='Put known geometry into the architecture instead of letting the network learn it.', next='Part of C and of every later model. It made the compression of Phase 4 possible (@ch-softargmax).'),
    # ------------------------------------------------------------------------------------------ Phase 2: data
    'p2_hflip': dict(
        title='Horizontal flips',
        problem='The training set is finite.', matters='More variety can reduce over-fitting.', solution='Mirror every training image with probability 0.5 and move the box: x → 63/64 − x.',
        concept='Data augmentation with a transformation that keeps the label valid.', expect='A small gain through twice as many different images.',
        alternatives='Shifts, brightness changes, noise; images from new generator seeds.', code='`augment` flips the batch and the box with its own random generator.',
        files='`shapevision/data.py` 95–110; ' + REG + ' 103–105.',
        why='{M} +0.004, inside the noise after five seeds. {M} After 6 epochs the smooth-L1 error is 0.0027 in training and 0.0031 in validation, so there is hardly any over-fitting to cure.',
        lesson='Augmentation treats over-fitting; without over-fitting it only makes training harder.', next='Tested again at 30 epochs and inside C, both times without a clear benefit.'),
    'p2_hvflip': dict(
        title='Horizontal and vertical flips',
        problem='Phase 1 warned that vertical flips might damage the labels.', matters='A common recipe can be wrong for a given data set.', solution='Flip in both directions with probability 0.5 each, to test the warning.',
        concept='Augmentation must not leave the distribution of the data.', expect='Worse classification of triangles, whose tip always points up.', alternatives='Leave the vertical flip out (done).',
        code="`augment={'hflip': True, 'vflip': True}`.", files='`shapevision/data.py` 111–114; ' + REG + ' 106–108.',
        why='{M} Accuracy falls to 0.969 ± 0.042 and IoU by 0.017; one seed (0.921) causes most of the accuracy loss. {P} Upside-down triangles never occur in the data, so half of the training effort for this class goes into a shape that is never asked for.',
        lesson='Always ask whether an augmented image could have come from the real data source.', next='Dropped. The warning of Phase 1 was confirmed.'),
    # ------------------------------------------------------------------------------------------ Phase 3 stage A
    'p3_cos': dict(
        title='R + cosine decay',
        problem='With a constant rate, the validation IoU of R changes by 0.014 on average from one epoch to the next.', matters='The last epoch is a lottery ticket.', solution='Cosine decay over all 30 epochs.',
        concept='Small steps at the end settle the weights.', expect='A smoother and higher end of the curve.', alternatives='Early stopping (optimistic), step decay, weight averaging.',
        code="`optim={'schedule': 'cosine'}`.", files='`shapevision/train.py` 63–72; ' + REG + ' 120–122.',
        why='{M} The changes from epoch to epoch shrink from 0.014 to 0.001 (epochs 20–30). {M} The validation box loss ends at 0.0008 instead of 0.0012. {P} The classifier has converged long before the rate becomes small, which was not true in the 6-epoch test.',
        lesson='The same change was useless at 6 epochs and useful at 30: interactions between settings are real.', next='Part of C.'),
    'p3_sa': dict(
        title='R + soft-argmax centre',
        problem='Does the Phase 2 gain survive when the dense centre has 30 epochs to learn?', matters='A gain that only reflects faster learning would disappear.', solution='Soft-argmax head on R.',
        concept='Same idea as in Phase 2.', expect='A smaller but real gain.', alternatives='–', code="`model={'centre': 'softargmax'}`.", files='`shapevision/models.py` 82–87, 107–110; ' + REG + ' 123–125.',
        why='{M} +0.037, the largest single gain of stage A, with every seed above 0.90. {P} The dense centre keeps a small residual error for every position, which more training reduces but does not remove.',
        lesson='An architectural advantage can survive longer training; a speed advantage does not.', next='Part of C.'),
    'p3_giou': dict(
        title='R with GIoU instead of smooth-L1',
        problem='Does the GIoU gain survive longer training?', matters='As above.', solution='GIoU (weight 2) replaces smooth-L1.', concept='Loss aligned with the metric.', expect='A clear gain, above all for small objects.',
        alternatives='Both losses together (`p3_sl1giou`).', code="`loss={'l1_weight': 0.0, 'iou_type': 'giou', 'iou_weight': 2.0}`.", files='`shapevision/losses.py` 47–60; ' + REG + ' 126–128.',
        why='{M} +0.027 and full accuracy: with 30 epochs the classifier has time. {M} Its seeds differ more (SD 0.012) than those of the combined loss (0.004).',
        lesson='The loss gain is not only faster learning.', next='Kept by the rule; the combination used smooth-L1 + GIoU instead, because its mean was higher and its spread smaller.'),
    'p3_sl1giou': dict(
        title='R + GIoU added to smooth-L1',
        problem='This loss gave the best boxes in Phase 2 but failed the accuracy guard.', matters='A good idea would be lost to a short budget.', solution='The same loss with 30 epochs.', concept='Separate the idea from the training budget.',
        expect='Accuracy converges, the box gain stays.', alternatives='GIoU alone (`p3_giou`).', code="`loss={'iou_type': 'giou', 'iou_weight': 2.0}`.", files='`shapevision/losses.py` 63–78; ' + REG + ' 129–131.',
        why='{M} Accuracy 0.999: it first reaches 0.98 at epoch 6, later than with the baseline loss, but long before the end. {M} +0.032 with the smallest spread of stage A.',
        lesson='Write down why something failed. Then you know when a second test is justified.', next='The loss of C and of all later models.'),
    'p3_hflip': dict(
        title='R + horizontal flips',
        problem='After 20 epochs, the training loss of R falls while its validation loss stays.', matters='This is the over-fitting that augmentation is made for.', solution='Horizontal flips on R.', concept='Data augmentation.',
        expect='A smaller gap and a small gain.', alternatives='More generated images (not allowed by the course rules).', code="`augment={'hflip': True}`.", files='`shapevision/data.py` 95–110; ' + REG + ' 132–134.',
        why='{M} Three seeds gave +0.008, five seeds +0.003 ± 0.013: no clear benefit. {M} Over the last five epochs the training error rises (0.00075 → 0.00087) while the validation error stays (0.00119 → 0.00115). {P} 5,000 images with only six random factors already cover the generator well.',
        lesson='The re-run with two more seeds prevented a false positive.', next='Tried once more inside C, then dropped.'),
    'p3_cos_bn': dict(
        title='R + cosine + BatchNorm',
        problem='BatchNorm failed in Phase 2 while the weights changed quickly.', matters='With a decaying rate the running averages could catch up.', solution='BatchNorm on `p3_cos` (its reference).', concept='Remove the suspected cause and test again.',
        expect='Stable validation and perhaps a gain.', alternatives='GroupNorm (not tested).', code="`model={'batchnorm': True}`.", files='`shapevision/models.py` 39–51; ' + REG + ' 135–137.',
        why='{M} The validation curve becomes stable at the end and accuracy is perfect, but the boxes stay worse (−0.021). {P} The remaining reason is the noise of the batch statistics during training, which limits sub-pixel regression.',
        lesson='A good re-test names the mechanism in advance and can still fail.', next='BatchNorm was dropped for good.'),
    # ------------------------------------------------------------------------------------------ Phase 3 stage B
    'p3_comb': dict(
        title='C: the combination',
        problem='Three kept changes exist, each tested alone.', matters='Gains may overlap, so their sum is not guaranteed.', solution='C = R + cosine decay + soft-argmax + GIoU added to smooth-L1.', concept='Interaction between factors.',
        expect='If the gains were additive: +0.088 over R.', alternatives='C with GIoU only (`p3_comb_giou`); C with flips (`p3_comb_hflip`).', code='Three entries in the registry change together.',
        files=REG + ' 147–150; configuration `configs/phase3/p3_comb.json`.',
        why='{M} +0.058, about two thirds of the sum of the single gains. {M} Accuracy falls slightly (0.9974), because the box terms dominate early training: accuracy first reaches 0.99 at epoch 10. '
            '{P} Soft-argmax and GIoU both repair the imprecise centre, so together they cannot gain twice.',
        lesson='Test the combination itself. Never add up single gains.', next='C was the centre of the search in stage C and the recipe for all students of Phase 4.'),
    'stageb': dict(
        title='Alternatives and leave-one-out tests around C', ids='`p3_comb_giou`, `p3_comb_hflip`, `p3_loo_cos`, `p3_loo_sa`, `p3_loo_giou`', chip='ABLATION', loss='of C, without smooth-L1 or without GIoU in two variants',
        problem='C contains three changes.', matters='One of them could be useless or harmful inside the combination.', solution='Remove one component at a time, and try two variants.', concept='Ablation study: the contribution of a part is the loss of performance without it.',
        expect='Removing a useful part lowers the score by more than 2 SE.', alternatives='A full factorial design with 2³ = 8 combinations.', code='Each variant inherits C and changes one key.', files=REG + ' 151–165.',
        result='Δ against C ± 2 SE, five seeds: without cosine {{d:p3_loo_cos}}; without soft-argmax {{d:p3_loo_sa}}; without GIoU {{d:p3_loo_giou}}; GIoU only {{d:p3_comb_giou}}; with flips {{d:p3_comb_hflip}}. No test results: these models were not retrained.',
        decision='C stays as it is. Cosine and GIoU are needed; soft-argmax is kept because it costs nothing and saves 193 parameters; the two variants show no clear benefit.',
        why='{M} Inside C, GIoU contributes 0.024 and cosine 0.013, but soft-argmax only 0.001. {P} With the stronger loss and the calmer schedule, the large dense layer learns the centre as well as the heat map does.',
        lesson='The value of a part depends on its surroundings: the same soft-argmax is worth 0.603 in the 25k student of Phase 4.', next='No change to C.'),
    # ------------------------------------------------------------------------------------------ Phase 3 stage C and D
    'screen': dict(
        title='Screening of ten one-change variants of C', ids='`p3_hp_*` (ten configurations)', chip='SCREENING ONLY', loss='of C, with the changed weight in three variants',
        problem='C was built from settings of the baseline: width, depth, batch size, learning rate and loss weights were never tuned.', matters='One of them may hold C back.',
        solution='Change one setting at a time and run two seeds each.', concept='Screening: a cheap first test that only ranks; the best three are then tested properly.', expect='Most settings matter little, a few matter more.',
        alternatives='A full grid (thousands of runs), random search, Bayesian optimisation.', code='One loop creates all ten registry entries.', files=REG + ' 171–184.',
        result='Paired differences to C: see @tab-screen.', decision='The three largest gains go on: deep, 60 epochs, batch size 32. Width and learning rate 0.002 were fourth and fifth and were never judged.',
        why='{M} Every helpful change adds either capacity (depth, width) or optimisation (epochs, small batches, larger rate); the opposite changes hurt. {M} The loss weights are at a flat optimum.',
        lesson='C was still slightly under-optimised, and one convolution per block limited its precision.', next='Two-seed results were used only to pick finalists, never as evidence.'),
    'p3_hp_deep': dict(
        title='Finalist: two 3 × 3 convolutions per block',
        problem='Each block of C looks at its input only once.', matters='Edges must be located to a fraction of a pixel, which needs richer features.', solution='Two convolutions per block before pooling.', concept='Depth: more non-linear steps and a larger receptive field.',
        expect='Better boxes for 3.7 times the computation.', alternatives='Wider layers (same cost, 594k more parameters, half the gain).', code="`model={'convs_per_block': 2}`.", files='`shapevision/models.py` 61–66; ' + REG + ' 181.',
        why='{M} +0.019 with only 48,496 more parameters (+8.8 %). {M} Twice the gain of the wide variant at the same cost per image. {P} The receptive field before the last pooling grows from 18 to 32 pixels, larger than every object.',
        lesson='For this task depth is better value than width.', next='Part of D.'),
    'p3_hp_ep60': dict(
        title='Finalist: 60 epochs', problem='With cosine decay the curve flattens because the steps shrink, not because learning is finished.', matters='The model may still be able to improve.', solution='Stretch the same cosine over 60 epochs.',
        concept='More optimisation steps at every learning rate.', expect='A moderate gain for twice the training time.', alternatives='Warm restarts, higher learning rate.', code="`optim={'epochs': 60}`.", files='`shapevision/train.py` 168–225; ' + REG + ' 172.',
        why='{M} +0.012 with a very small spread (SD 0.001). {M} Training and validation box losses fall together, so 60 epochs do not over-fit.', lesson='A flat curve under a decaying rate is not a sign of convergence.', next='Part of D and later of the final model.'),
    'p3_hp_bs32': dict(
        title='Finalist: batch size 32', problem='With 64 images per batch there are only 79 updates per epoch.', matters='Every update uses many images but moves the weights only once.', solution='Halve the batch: 157 updates per epoch.',
        concept='More, slightly noisier steps for the same number of images [@masters2018].', expect='A gain similar to longer training, without showing more images.', alternatives='Larger learning rate (tested: +0.008), more epochs.', code="`optim={'batch_size': 32}`.",
        files='`shapevision/train.py` 139–141 and 172; ' + REG + ' 175.', why='{M} +0.010; batch 128 loses 0.016. {P} The number of updates is the main reason; the extra gradient noise may also help. The two effects were not separated.',
        lesson='Compare updates, not only epochs.', next='Part of D and later of the final model.'),
    'p3_d': dict(
        title='D: the teacher',
        problem='The three finalists were tested alone.', matters='Epochs and batch size both add updates and may overlap.', solution='D = C + two convolutions per block + 60 epochs + batch size 32.', concept='Combine capacity with optimisation.',
        expect='Part of the sum +0.041.', alternatives='The best single finalist (`p3_hp_deep`).', code="`model={'convs_per_block': 2}, optim={'epochs': 60, 'batch_size': 32}`.", files=REG + ' 191–194; teacher choice in `phase3_report.py` 55–85.',
        why='{M} +0.027 over C (two thirds of the sum) and +0.008 over the best finalist. {M} It is the most stable model: SD 0.0004, no validation image below IoU 0.75. {M} Training IoU exceeds validation IoU by only 0.008.',
        lesson='Capacity and optimisation are different resources, so most of their gains add up.', next='Chosen as teacher by a coded rule, and the upper reference for all compact models.', decision='Accepted and selected as teacher.'),
    # ------------------------------------------------------------------------------------------ Phase 4
    'ladder': dict(
        title='The ladder of compact students', ids='`p4_s150`, `p4_s75`, `p4_s50`, `p4_s25`, `p4_d25`, `p4_n7`, `p4_sep`', chip='SIZE LADDER',
        problem='C has 548,422 parameters, of which 524,416 sit in one dense layer.', matters='The file is 2.1 MB although the convolutions need only 23,296 parameters.', solution='Pool the 8 × 8 map to 4 × 4, 2 × 2 or 1 × 1 before the dense layer, and shrink the trunk for the smallest models.',
        concept='Adaptive average pooling keeps the information which features exist and gives up exactly where they are [@lin2013].', expect='With soft-argmax the centre does not need the dense layer, so localisation should survive.',
        alternatives='Pruning, low-rank factorisation, convolutional heads, weight sharing.', code='`pool_grid`, `hidden`, `channels`, `separable`.', files='`shapevision/models.py` 39–51 and 70–77; ' + REG + ' 204–221.',
        result='See @tab-ladder. Localisation holds for all seven (0.849–0.936). Classification holds only for the 4 × 4 and 2 × 2 grids.', decision='`p4_s50` is the smallest model with accuracy ≥ 0.99 and mean IoU ≥ 0.90; it goes on.',
        why='{M} All models with a 1 × 1 grid have seeds whose class loss stays near ln 3 = 1.10 for most of the training. {P} Global averaging mixes object, clutter and background into one number per channel, so the early class signal is weak while the box losses dominate the shared gradient.',
        lesson='Parameters of a dense layer are cheap to remove if its job can be done elsewhere.', next='Three remedies for the classification problem were tested: distillation, a larger class weight, and more optimisation.'),
    'p4_s50': dict(
        title='Student 44k: 2 × 2 grid, 80 units', problem='', matters='', solution='', concept='', expect='', alternatives='', code='', files='', why='', lesson='', next=''),
    'regress': dict(
        title='Is soft-argmax really necessary?', ids='`p4_s25_regress`, `p4_s25_regress_cc`', chip='ABLATION',
        problem='The whole compression idea rests on the claim that soft-argmax frees the dense layer from position.', matters='The claim needs a direct test.', solution='Remove soft-argmax from the 25k student; then add CoordConv to that model.', concept='Ablation of the design principle.',
        expect='Without soft-argmax the pooled features do not contain the position, so localisation fails; coordinates restore part of it.', alternatives='The same test on `p4_s50` (not run).', code="`model={'centre': 'regress'}` and `{'coordconv': True}`.", files=REG + ' 222–227.',
        result='Mean IoU: with soft-argmax {{v:p4_s25}}; without **{{v:p4_s25_regress}}** (Δ {{d:p4_s25_regress}}); without, plus CoordConv {{v:p4_s25_regress_cc}}. Accuracy: {{va:p4_s25}}, {{va:p4_s25_regress}} and {{va:p4_s25_regress_cc}}. Not retrained, so no test results.',
        decision='The design principle is confirmed.',
        why='{M} IoU falls from 0.908 to 0.306. For comparison: always answering with the average box of the data set gives 0.117. {M} Accuracy rises to 0.995: without a useful box signal the small trunk serves the classifier. {M} CoordConv restores IoU to 0.693 but classification fails again (0.478).',
        lesson='Test the assumption that carries the design, not only the final model.', next='Every student keeps soft-argmax.'),
    'distill': dict(
        title='Knowledge distillation from the teacher', ids='`p4_s50_kd`, `p4_s25_kd`, `p4_d25_kd`, `p4_n7_kd`, `p4_sep_kd`', chip='REJECTED / INCONCLUSIVE', loss='1·CE + 5·smooth-L1 (β 0.05) + 2·GIoU + 1·KL × T² + 5·smooth-L1 to the teacher box',
        problem='Small students classify unreliably and localise less precisely than D.', matters='A large trained model exists; its knowledge could guide a small one.', solution='Add two loss terms: soft class labels from D (temperature 4, weight 1) and the boxes of D (weight 5) [@hinton2015].',
        concept='Teacher–student learning: soft labels show which wrong classes are similar.', expect='Students closer to the teacher than with the labels alone.', alternatives='Lower temperature or weight, feature distillation, distilling boxes only. None was tested.',
        code='The teacher runs once over the training images; `distillation_loss` adds both terms.', files='`shapevision/losses.py` 81–89, `train.py` 143–147 and 182–190; ' + REG + ' 233–240.',
        result='See @tab-kd. Four of five students localise worse (Δ −0.022 to −0.064); `p4_n7_kd` is inconclusive. Accuracy improves for all five.', decision='Rejected (four) and inconclusive (one).',
        why='{M} The soft-label term starts at 12.4–12.6 and is the largest term until the end. {M} The distilled `p4_s50` fits boxes worse even on its own training images (smooth-L1 0.00091 against 0.00048). '
            '{P} Adam rescales every step, so a larger share for the class means a smaller share for the box in the shared weights.',
        lesson='Distillation helps where the labels are poor. Here they are exact, and the bottleneck was localisation.', next='The direct student was kept. The result holds for this one setting, not for distillation in general.'),
    'classweight': dict(
        title='Class weight 5 for the pooled students', ids='`p4_s25_cls5`, `p4_d25_cls5`, `p4_n7_cls5`, `p4_sep_cls5`', chip='REJECTED / INCONCLUSIVE', loss='5·CE + 5·smooth-L1 (β 0.05) + 2·GIoU',
        problem='Students with a 1 × 1 grid stall near chance level in classification.', matters='A detector that cannot name the object is useless.', solution='Multiply the cross-entropy by 5.', concept='Give the starving task a larger share of the gradient.',
        expect='Accuracy leaves the plateau; the boxes may suffer.', alternatives='A separate class branch, warm-up with the class loss only, a 2 × 2 grid (`p4_s50`).', code='`cls_weight` in `detection_loss`.', files='`shapevision/losses.py` 68; ' + REG + ' 246–249.',
        result='See @tab-kd. Accuracy rises for all four, above 0.99 for two. Mean IoU falls for three and rises within the noise for `p4_n7`.', decision='Rejected (three) and inconclusive (one).',
        why='{M} The same trade as with distillation: accuracy up, boxes down. {P} The small trunk cannot serve both tasks at full strength; a weight only moves the compromise.',
        lesson='Two different remedies with the same side effect point to the same bottleneck: capacity.', next='The 2 × 2 grid of `p4_s50` was the better cure.'),
    'p4_s50_long': dict(
        title='The final model: s50 with D’s training package',
        problem='`p4_s50` is 0.028 below the teacher.', matters='It might be under-trained, as C was.', solution='60 epochs and batch size 32: 9,420 updates instead of 2,370.', concept='Transfer a training recipe from the large to the small model.',
        expect='A gain similar to the sum for C (+0.022).', alternatives='Distillation and class weight (tested, worse); the same package for other students (not tested).', code="`optim={'epochs': 60, 'batch_size': 32}`; the architecture is unchanged.", files=REG + ' 259–263; selection rule in `phase4_report.py` 73–99.',
        why='{M} Four times as many updates; IoU is already 0.938 at epoch 30 and reaches 0.951 at epoch 60. {M} Training and validation losses fall together: no over-fitting. {P} The small model was limited by optimisation, not by capacity.',
        lesson='Train a small model at least as long as a large one before you decide that it is too small.', next='Selected by the rule: within 0.010 of the best model, IoU ≥ 0.90, accuracy ≥ 0.99, smallest. It is the deployed model.', decision='Accepted and selected as the final model.'),
    'int8': dict(
        title='INT8 quantisation', ids='`recommended_int8.onnx`', chip='REJECTED',
        problem='The ONNX file stores every weight in 4 bytes.', matters='One byte could be enough and integer arithmetic could be faster.', solution='Static quantisation of convolutions and dense layers with ONNX Runtime [@ortquant].', concept='Replace real numbers by 256 levels with a scale and a zero point [@jacob2018].',
        expect='A file three to four times smaller and a small loss of precision.', alternatives='Other calibration methods, 16-bit floats, quantisation-aware training. Not tested.', code='`quantize_static` in QDQ format, per-channel weights, MinMax calibration.', files='`shapevision/deploy.py` 102–116; validation in `phase4_report.py` 122–147.',
        setup='No training. Calibration with 500 training images (never validation images); validation on 1,000 images for three seeds; latency on one thread of a Ryzen 5 7600X.',
        result='Validation mean IoU 0.9506 → 0.9455, a drop of **0.0051** (limit 0.005); accuracy 0.9990. File 184,215 → 62,979 bytes. Median latency 0.148 → **0.209 ms**. Test file: 0.9539 → 0.9517.',
        decision='Rejected by the rule fixed in advance, by 0.0001. The FP32 file is deployed; the INT8 file is an optional variant.',
        why='{M} It is slower: the graph gets quantise and dequantise steps around every layer. {P} At 10 million multiplications these steps cost more than the cheaper integer arithmetic saves. {M} Only the teacher, with four times the arithmetic, becomes faster (0.616 → 0.359 ms).',
        lesson='Quantisation is a tool for large models or special hardware. Measure it on the target machine.', next='The FP32 file met the size target anyway (180 KiB, limit 200 KB).', repeat='`python phase4_report.py --int8`, then `python phase4_report.py --bench`'),
}

GROUPS = {'boxweight': dict(members=['p2_boxw1', 'p2_boxw2', 'p2_boxw10', 'p2_boxw20']),
          'stageb': dict(members=['p3_comb_giou', 'p3_comb_hflip', 'p3_loo_cos', 'p3_loo_sa', 'p3_loo_giou']),
          'screen': dict(members=['p3_hp_ep60', 'p3_hp_lr2e3', 'p3_hp_lr5e4', 'p3_hp_bs32', 'p3_hp_bs128', 'p3_hp_giou1', 'p3_hp_giou4', 'p3_hp_l1w10', 'p3_hp_wide', 'p3_hp_deep']),
          'ladder': dict(members=['p4_s150', 'p4_s75', 'p4_s50', 'p4_s25', 'p4_d25', 'p4_n7', 'p4_sep']),
          'regress': dict(members=['p4_s25_regress', 'p4_s25_regress_cc']),
          'distill': dict(members=['p4_s50_kd', 'p4_s25_kd', 'p4_d25_kd', 'p4_n7_kd', 'p4_sep_kd']),
          'classweight': dict(members=['p4_s25_cls5', 'p4_d25_cls5', 'p4_n7_cls5', 'p4_sep_cls5']),
          'int8': dict(members=['p4_s50_long'])}
del CARDS['p4_s50']
