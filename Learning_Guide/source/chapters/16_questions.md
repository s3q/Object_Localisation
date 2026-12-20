# Questions and exercises {#ch-questions}

::goals
- Test your understanding with 56 questions, from basic to advanced, as a strict examiner would ask them.
- Practise the calculations of the project with 14 exercises and their complete solutions.
::end

Try to answer each question aloud before you read the answer. A good answer names the mechanism and gives a number from the project.

## Data and metrics

::q
Why does the project generate its images instead of using photographs?
::a
The course provides a generator, `shapes.py`, so that every student has identical data without downloads, the true box is known exactly, and difficulty can be controlled. The price is realism: conclusions hold for this generator only (@sec-why-generator).
::end

::q
What do X, y and B contain, and with which types and shapes?
::a
X: the images, float32, shape (N, 1, 64, 64), values 0 to 1.2. y: the class, int64, 0 = circle, 1 = square, 2 = triangle. B: the box, float32, (N, 4): centre x, centre y, width, height, each divided by 64 (@tab-xyb).
::end

::q
Convert the label (0.7221, 0.4110, 0.3570, 0.3570) into pixel corners.
::a
Multiply by 64: centre (46.21, 26.30), side 22.85. Corners: x from 46.21 − 11.42 = 34.79 to 57.64, y from 14.88 to 37.73 (@sec-example).
::end

::q
Why are width and height perfectly correlated?
::a
Because they are the same number: line 26 of `shapes.py` writes `s / size` into both. Every shape is drawn inside an s × s square, so the label has only three independent values.
::end

::q
Why is a small object harder to localise than a large one, if the network makes the same pixel error?
::a
IoU is relative. For a shift d of a box with side s, IoU = (s − d)/(s + d). A 2-px shift gives 0.67 for a 10-px box and 0.86 for a 26-px box. {M} Size was the property most correlated with the baseline's IoU (rank correlation +0.67).
::end

::q
Define IoU and explain why 0.5 counts as a hit.
::a
IoU = shared area / covered area. At 0.5 the shared part equals the part covered by only one of the boxes, so the box clearly lies on the right object. It is the PASCAL VOC convention, tolerant to imprecise labels; a box with IoU above 0.5 can match at most one of several non-overlapping objects.
::end

::q
Why did the project use mean IoU and IoU ≥ 0.75 as main measures, and not IoU ≥ 0.5?
::a
{M} At 0.5 the baseline already scores 98.6 % on validation, so the measure hardly changes. Mean IoU reacts to every improvement, and 0.75 exposes imprecise boxes: the baseline reaches only 77.0 % there.
::end

::q
What are precision, recall and F1 for one class?
::a
Precision = TP / (TP + FP): when the model says this class, how often is it right. Recall = TP / (TP + FN): how many of the true members it finds. F1 is their harmonic mean. Example: the 26k student, seed 1, has precision 0.672 and recall 0.596 for circles (@sec-class-metrics).
::end

::q
Why is accuracy a fair measure here, although it can be misleading in general?
::a
The classes are balanced (2,003 / 2,015 / 1,982 in training; 334 / 336 / 330 in validation). With strongly unbalanced classes a model that always predicts the largest class would have a high accuracy; here guessing gives 33 %.
::end

::q
Why is NMS not needed in this project?
::a
NMS removes duplicate boxes of the same object. The network returns exactly one box per image, and every image contains exactly one object, so there are no duplicates (@sec-nms).
::end

::q
What is the difference between the five baseline results 0.8305, 0.8385, 0.8241, 0.8066 and 0.8364?
::a
Lecturer's run on an unknown computer; the project's run with seed 0; the mean of ten seeds on the test set; the controlled baseline on 5,000 images measured on validation (used for decisions); the controlled baseline retrained on 6,000 images and measured on test (used for the final comparison). They agree within the seed noise (@sec-baselines).
::end

::q
Why does the label not match the drawn pixels exactly?
::a
The label is a real number, but a pixel is either inside or outside the shape. {M} The tightest pixel box agrees with the label only at a mean IoU of 0.934 (0.908 for 10–14 px objects). Part of the remaining error of the best models lies in the data.
::end

::q
Why must you never generate extra training images with `seed=1`?
::a
`make_shapes(n, seed=1)` reproduces the test images for any n, because the random stream is the same. Training on them would leak the test set into training.
::end

::q
What does the clutter in the images look like, and did it make the task hard?
::a
Three faint Gaussian spots of height 0.15 and width σ = 3.16 px. They blur outlines but are only 0.3 times the smallest object step. {M} Clutter correlated weakly with errors (+0.16 / −0.20); size mattered much more.
::end

## The network and its training

::q
Count the parameters of `nn.Conv2d(16, 32, 3, padding=1)`.
::a
32 filters × (16 channels × 3 × 3) weights + 32 biases = 4,608 + 32 = 4,640.
::end

::q
What does `padding=1` do, and what would happen without it in `baseline.py`?
::a
It adds a ring of zeros so that a 3 × 3 kernel keeps the size: (64 + 2 − 3) + 1 = 64. Without it the maps would shrink to 62, 29 and 12 pixels after the three blocks, and the dense layer `Linear(64*8*8, 128)` would no longer fit: a shape error.
::end

::q
Why does the dense layer have 95.6 % of the parameters but only 5 % of the arithmetic?
::a
It connects every one of 4,096 inputs with every one of 128 neurons (524,416 weights), but uses each weight once per image. A convolution reuses its few weights at every position: conv 3 has 18,496 parameters but 4.7 million multiply–accumulates.
::end

::q
Why does the box head end with a sigmoid, and the class head not with a softmax?
::a
The sigmoid keeps box values between 0 and 1, the range of the labels, and prevents negative sizes. The class head returns logits because `F.cross_entropy` applies a numerically safe softmax itself; a second softmax would flatten the gradients.
::end

::q
What is cross-entropy for a correct prediction with probability 0.9, and for guessing?
::a
−ln 0.9 = 0.105; guessing among three classes gives −ln(1/3) = 1.099. {M} At the first step of training the baseline's value was 1.090.
::end

::q
Why smooth-L1 and not the squared error for the box?
::a
For errors below β (3.2 px here) it behaves like a scaled squared error with a gradient that grows with the error; above β the gradient is constant (±1), so a few very wrong boxes cannot dominate. With β = 0.05 its gradient for a 1-px error is ten times that of the plain squared error, so fine errors still get pushed (@fig-smoothl1).
::end

::q
What does the factor 5 in `loss = CE + 5 · smooth-L1` do?
::a
It sets the mixture of the two tasks' gradients in the shared layers. {M} At the first step the weighted box loss gave the shared layers a gradient 6.7 times larger than the class loss. {M} Weights 1 and 2 were clearly worse; 10 and 20 showed no clear benefit.
::end

::q
What do `opt.zero_grad()`, `loss.backward()` and `opt.step()` do?
::a
Delete the old gradients (PyTorch adds gradients up), compute ∂L/∂w for all parameters by backpropagation, and move every parameter according to the optimiser's rule.
::end

::q
Why is the first step of Adam always as large as the learning rate?
::a
After one step the bias-corrected averages are m̂ = g and v̂ = g², so the step is η · g / |g| = η · sign(g), whatever the size of g.
::end

::q
How many updates does one run of the final model make on all 6,000 images?
::a
⌈6,000 / 32⌉ = 188 batches per epoch × 60 epochs = 11,280 updates. On the development split: 157 × 60 = 9,420.
::end

::q
What changes between two runs of the same configuration with different seeds?
::a
Only the first weights and the order of the batches (and the random flips, if used). The data are identical: all development runs have the same data fingerprint.
::end

::q
Why does `model.eval()` matter for BatchNorm but not for the baseline?
::a
`eval()` switches layers that behave differently in training, such as BatchNorm (batch statistics → running averages) and dropout. The baseline contains neither, so its outputs are the same in both modes.
::end

::q
What is the receptive field of one value of the last feature map of the baseline, and why does it matter?
::a
22 × 22 pixels after the third pooling (18 after the third convolution). The largest objects are 26 px, so no single value sees them completely; the dense layer combines them. Two convolutions per block raise it to 36 px.
::end

## Experiments and statistics

::q
Why was a validation split needed, when `baseline.py` already reports test results?
::a
Every choice made with the test results would make them optimistic. The 1,000 validation images taken from the training set were used for all choices; the test set was opened once at the end.
::end

::q
State the decision rule and apply it: Δ = +0.0192, SE = 0.0075, accuracy unchanged.
::a
Keep if Δ > 2 SE and accuracy falls by at most 0.5 points; inconclusive if 0 < Δ ≤ 2 SE (then two more seeds); reject otherwise. Here 0.0192 > 0.0150: keep. This is cosine decay on R (@sec-rule).
::end

::q
Why is a single run not enough to judge a change?
::a
{M} Ten seeds of the unchanged baseline gave mean IoU from 0.806 to 0.845 (SD 0.013) and IoU ≥ 0.75 from 0.781 to 0.887. Many proposed improvements are smaller than this spread.
::end

::q
Why did early stopping look good on validation but help little on test?
::a
The same validation set chose the best epoch and scored it, so the maximum of noisy epochs is optimistic (+0.012). {M} On the test set the 28-epoch retraining scored 0.8886 against 0.8863: +0.002.
::end

::q
Cosine decay was rejected in Phase 2 and accepted in Phase 3. Is that a contradiction?
::a
No. With 6 epochs, the rate fell before the classifier had converged (accuracy 0.967 at epoch 3). With 30 epochs the classifier converges early and the decay removes the late epoch-to-epoch noise (mean change from 0.014 to 0.001). A result belongs to its conditions.
::end

::q
Why did BatchNorm fail even with cosine decay?
::a
{M} With a constant rate, validation was unstable (class loss of one seed 7.2 → 0.05 → 1.1). With cosine decay validation became stable and accuracy perfect, but mean IoU stayed 0.021 lower. {P} The noise of batch statistics hurts the sub-pixel regression of the box.
::end

::q
Why were vertical flips rejected?
::a
They turn the upward-pointing triangles upside down, a shape that never occurs. {M} Accuracy fell to 0.969 and IoU by 0.017.
::end

::q
What is the correct label after a horizontal flip, and why not 1 − x?
::a
x′ = 63/64 − x. Pixel i goes to 63 − i, and labels are pixel positions divided by 64. Using 1 − x shifts every flipped box by one pixel, which alone limits IoU of a 10-px box to 0.82.
::end

::q
Why are the gains of soft-argmax and GIoU not additive?
::a
Both repair the imprecise centre of the dense regression. {M} Alone on R they gain 0.037 and 0.032; inside C, removing soft-argmax costs only 0.001. Cosine decay, which acts on another weakness, stays nearly additive.
::end

::q
What is the difference between screening and judging in stage C?
::a
Screening ran ten variants with two seeds and only ranked them. The three best were completed to three seeds and judged by the rule. Width and a learning rate of 0.002 looked positive but were never judged.
::end

::q
Why was D chosen as teacher, and was the choice fair?
::a
A coded rule written before the results: the highest validation mean IoU among C, the kept finalists and D, with accuracy at least 0.99. D had 0.9590. The choice is stored in `teacher.json` and cannot be overwritten.
::end

::q
Why are test scores slightly higher than validation scores?
::a
The test models were retrained on 6,000 instead of 5,000 images. {M} The gain is largest for the short baseline (+0.030) and smallest for the teacher (+0.001); the order of the models is the same.
::end

::q
How was test-set leakage prevented technically?
::a
A loader that refuses before the freeze and logs every access, a freeze file with the checksums of 139 files, rules written before results, INT8 calibration on training images, and distillation teachers trained on the same split. {M} The access log has one entry (@sec-leakage).
::end

## Soft-argmax, compression and deployment

::q
Why is argmax unsuitable for training a position, and how does soft-argmax fix it?
::a
Argmax returns whole cells (4 px here) and its gradient is zero almost everywhere. Soft-argmax returns the weighted average of the cell centres, which lies between cells and changes smoothly with every score.
::end

::q
Derive the gradient of the soft-argmax x-position with respect to one score.
::a
x̂ = Σ pᵢ xᵢ with pᵢ = softmax(z)ᵢ. Since ∂pᵢ/∂zₖ = pᵢ(δᵢₖ − pₖ), ∂x̂/∂zₖ = Σ xᵢ pᵢ(δᵢₖ − pₖ) = pₖ xₖ − pₖ x̂ = pₖ (xₖ − x̂).
::end

::q
Why are the cell centres 1.5, 5.5, …, 61.5 and not 2, 6, …, 62?
::a
Cell k covers pixels 4k to 4k + 3, and `shapes.py` puts pixel centres on whole numbers, so the middle is 4k + 1.5. Using 2, 6, … would shift every prediction by half a pixel.
::end

::q
Soft-argmax added almost nothing inside C. Why was it still essential?
::a
It made the dense layer unnecessary for the position. {M} In the 26k student with global pooling, removing it dropped mean IoU from 0.908 to 0.306. Without it the 92 % compression would have been impossible.
::end

::q
Count the parameters of the final model.
::a
Convolutions 160 + 4,640 + 18,496; heat map 65; dense 256 · 80 + 80 = 20,560; class head 243; size head 162. Total 44,326 (−91.9 %).
::end

::q
Why do students with global average pooling localise well but classify badly?
::a
The centre comes from the heat map, so localisation does not need the pooled features. Classification does: after global averaging, each channel says only how much of a feature exists in the image. {M} Some seeds stay on the guessing plateau (cross-entropy near ln 3) for most of training; a 2 × 2 grid avoids it.
::end

::q
Parameters fell by 91.9 %. Why did latency fall only 27 %?
::a
Speed depends mostly on arithmetic, and 95 % of it is in the convolution trunk, which was kept. {M} MACs fell by 4.6 % (10.55 M → 10.06 M); the remaining gain probably comes from reading fewer weights from memory.
::end

::q
What does a depthwise-separable convolution save?
::a
It filters each channel alone (3 × 3 × C) and then mixes channels with 1 × 1 kernels. For 32 → 64 channels: 2,432 instead of 18,496 parameters, 7.6 times fewer.
::end

::q
Explain temperature in distillation and why the loss is multiplied by T².
::a
Dividing logits by T softens the teacher's probabilities so that the order of wrong classes becomes visible (square 0.15 % at T = 1, 15.8 % at T = 4). The gradients of the soft term shrink by about T², so multiplying by T² keeps its weight independent of T.
::end

::q
Distillation improved accuracy of every student. Why was it rejected?
::a
{M} Mean IoU fell in four of five students (the 44k student lost 0.022), and the rule judges mean IoU. {P} The large soft-label term took gradient share from the box terms in a small trunk; the exact labels left little for the teacher's boxes to add. This is one setting, not a general verdict.
::end

::q
What are the scale and zero point in quantisation? Give an example from the project.
::a
x̂ = s (q − z): s is the size of one integer step, z the integer that means 0. {M} The input of the INT8 model has s = 1.2 / 255 = 0.0047059 and z = 0, so the background value 0.15 is stored as 32.
::end

::q
Why was INT8 not deployed, and why is it slower here?
::a
{M} The validation drop was 0.0051, above the limit 0.005 fixed in advance, and the latency rose from 0.148 to 0.209 ms. {M} The graph grew from 27 to 67 operations; {P} for a small model, converting to and from integers costs more than the cheaper arithmetic saves.
::end

::q
What exactly is in the 180 KiB ONNX file, and what is needed to run it?
::a
The computation graph (27 operations) and all 44,326 weights in 32-bit floats. Running it needs only ONNX Runtime and NumPy; no PyTorch, no training code, no internet.
::end

::q
Why were local paths removed from the ONNX files?
::a
The exporter stored Python stack traces with the folder names of the PC that made the file. For a public project they are personal information; they also made the file 17 % larger. Removing them changed the outputs by at most 5 · 10⁻⁷.
::end

::q
Why can the dashboard not show IoU for an uploaded photograph?
::a
IoU needs a true box, and a photograph has none. The app shows “n/a” rather than inventing one; IoU appears only for generated scenes and for `.npz` files that contain boxes.
::end

::q
Name three limits of the final result.
::a
Synthetic data only; few seeds (small effects cannot be resolved); and specialisation: {M} at 1.5 times the training noise the final model's accuracy fell to 0.80 on average, while the teacher stayed at 1.00.
::end

## Exercises with solutions {#sec-exercises}

::q E1
A network receives 1 × 48 × 48 images. Layer 1: `Conv2d(1, 8, 3, padding=1)`, ReLU, `MaxPool2d(2)`. Layer 2: `Conv2d(8, 16, 3)` (no padding), ReLU, `MaxPool2d(2)`. Give every output shape, the number of values after layer 2 and the parameters.
::a
Conv 1: (48 + 2 − 3) + 1 = 48 → 8 × 48 × 48; pool → 8 × 24 × 24. Conv 2: (24 + 0 − 3) + 1 = 22 → 16 × 22 × 22; pool → 16 × 11 × 11 = **1,936 values**. Parameters: 8 · 1 · 9 + 8 = **80** and 16 · 8 · 9 + 16 = **1,168**.
::end

::q E2
Count the parameters of the student `p4_s75` (16-32-64 trunk, 4 × 4 grid, 48 dense units, soft-argmax) and its reduction against the baseline.
::a
Trunk 23,296. Grid: 64 · 4 · 4 = 1,024 inputs; dense 1,024 · 48 + 48 = 49,200. Class head 48 · 3 + 3 = 147. Size head 48 · 2 + 2 = 98. Heat map 65. Total **72,806**; reduction 1 − 72,806 / 548,615 = **86.7 %**.
::end

::q E3
True box: centre (20, 30) px, side 12. Prediction: centre (22, 31), side 14. Compute the IoU.
::a
Truth: x 14–26, y 24–36, area 144. Prediction: x 15–29, y 24–38, area 196. Overlap: x 15–26 = 11, y 24–36 = 12, area 132. Union 144 + 196 − 132 = 208. IoU = 132 / 208 = **0.635**.
::end

::q E4
How far may a 14-px box be shifted along one axis before its IoU falls below 0.9?
::a
d = s (1 − t)/(1 + t) = 14 · 0.1 / 1.9 = **0.74 px**. Sub-pixel precision is needed.
::end

::q E5
A prediction has the coordinate errors (1, −4, 0.5, 2) pixels. Compute the smooth-L1 loss (β = 0.05, mean over the four) and the weighted box loss of the baseline.
::a
Fractions: 0.015625, −0.0625, 0.0078125, 0.03125. Three are below β: e² / 0.1 = 0.00244, 0.00061, 0.00977. The second is above: 0.0625 − 0.025 = 0.0375. Mean (0.00244 + 0.0375 + 0.00061 + 0.00977) / 4 = **0.01258**; times 5 = **0.0629**.
::end

::q E6
Logits (1.0, 2.0, 0.5), true class 1. Compute the probabilities, the cross-entropy and its gradient on the logits.
::a
Exponentials 2.718, 7.389, 1.649; sum 11.756. p = (0.231, 0.629, 0.140). CE = −ln 0.629 = **0.464**. Gradient p − one-hot = **(0.231, −0.371, 0.140)**: raise the score of class 1, lower the others.
::end

::q E7
A one-dimensional soft-argmax has four cells with centres 1.5, 5.5, 9.5 and 13.5 px and scores (0, 2, 3, 0). Compute the position and the gradient for every score.
::a
Exponentials 1, 7.389, 20.086, 1; sum 29.475. p = (0.034, 0.251, 0.681, 0.034). x̂ = 0.034 · 1.5 + 0.251 · 5.5 + 0.681 · 9.5 + 0.034 · 13.5 = **8.36 px**. Gradient pₖ (xₖ − x̂) = (−0.23, −0.72, +0.78, +0.17).
::end

::q E8
A weight starts at 0. Adam (η = 0.001, β₁ = 0.9, β₂ = 0.999) receives the gradients 0.5 and then −0.2. Compute the weight after each step.
::a
Step 1: m = 0.05, v = 0.00025; m̂ = 0.5, v̂ = 0.25; step −0.001 · 0.5 / 0.5: w = **−0.0010**. Step 2: m = 0.045 − 0.02 = 0.025, m̂ = 0.025 / 0.19 = 0.1316; v = 0.00024975 + 0.00004 = 0.00028975, v̂ = 0.1449, √v̂ = 0.3807; step −0.001 · 0.1316 / 0.3807 = −0.000346: w = **−0.00135**. Although the second gradient points the other way, the momentum keeps the weight moving.
::end

::q E9
With cosine decay from 0.001 over 9,420 updates, what is the learning rate at update 4,710 and at update 8,478?
::a
η = 0.0005 (1 + cos(π k / K)). At half way: 0.0005 (1 + cos 90°) = **0.0005**. At 90 %: 0.0005 (1 + cos 162°) = 0.0005 · 0.0489 = **0.0000245**.
::end

::q E10
A change gives validation mean IoU 0.931, 0.925, 0.937, its reference 0.920, 0.918, 0.931 on the same seeds; accuracy is unchanged. Apply the decision rule.
::a
Δ = 0.9310 − 0.9230 = 0.0080. SDs 0.0060 and 0.0070. SE = √(0.006²/3 + 0.007²/3) = 0.0053; 2 SE = 0.0106. 0 < 0.0080 ≤ 0.0106: **inconclusive**; train both with seeds 3 and 4 and decide again.
::end

::q E11
Quantise the weights 0.12, −0.30, 0.07 symmetrically to INT8 and give the errors.
::a
s = 0.30 / 127 = 0.002362. q = round(w / s) = 51, −127, 30. Restored: 0.12047, −0.30000, 0.07087. Errors 0.00047, 0, 0.00087, all below s/2 = 0.00118.
::end

::q E12
How large are the weights of the final model in FP32 and INT8, and how many times smaller is it than the baseline and the teacher?
::a
44,326 · 4 bytes = 177,304 bytes = **173.1 KiB** (the ONNX file adds the graph: 179.9 KiB). INT8: 44,326 bytes = **43.3 KiB** (the file: 61.5 KiB with scales and graph). Parameter ratios: 548,615 / 44,326 = **12.4**; 596,918 / 44,326 = **13.5**.
::end

::q E13
Compute the multiply–accumulates of conv 2 of the baseline and of the dense layer of the final model.
::a
Conv 2: output 32 × 32 × 32, each output uses 16 · 3 · 3 inputs: 32 · 32 · 32 · 144 = **4,718,592**. Dense: 256 inputs × 80 outputs = **20,480**.
::end

::q E14
6,000 images, batch size 48, 25 epochs: how many updates, and how many image presentations?
::a
⌈6,000 / 48⌉ = 125 batches per epoch; 125 · 25 = **3,125 updates**; 6,000 · 25 = **150,000 presentations** of 6,000 different images.
::end

::summary
- If you can answer the questions without looking, you understand the project.
- The exercises cover every calculation of the guide: shapes, parameters, IoU, losses, soft-argmax, Adam, schedules, the decision rule, quantisation and sizes.
::end
