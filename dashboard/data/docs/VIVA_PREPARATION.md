# Viva preparation — 53 questions with answers

**How to use this file.** Read an answer, close the file and say it in your own words. Each answer is short on purpose; "→" names the place in the code or documents that proves it. The brief says that every member must be able to explain any line of the code, so divide the practice, not the knowledge.

**Good habits in the viva**
- Give the short answer first, then one reason or number.
- Say "we did not test that" when it is true. It is a strong answer, because it shows you know what your evidence covers.
- Do not guess a number. Open the results table instead.

## Numbers to know by heart

| Quantity | Value |
|---|---|
| Baseline, our run of `baseline.py` (reference) | mean IoU 0.8385 (0.8305); IoU ≥ 0.75: 0.868 (0.874) |
| Baseline, three retrains on the test set | 0.836 ± 0.012 |
| **Final model, three retrains on the test set** | **0.952 ± 0.002**; IoU ≥ 0.75: 100 % |
| Final model, the one deployed file (seed 0) | 0.954 |
| Teacher D, three retrains | 0.960 |
| Parameters | 548,615 → 44,326 (−91.9 %) |
| File; CPU time per image | 2,147 → 180 KiB; 0.20 → 0.15 ms |
| Classification of the final model on the test set | macro F1 0.9997; 1 mistake in 3,000 predictions |
| Soft-argmax in a small model | 0.908 with, 0.306 without (validation) |
| Keep rule | gain > 2 standard errors, accuracy falls by at most 0.005 |
| Attempts; training runs; test evaluations | 61; 327; 1 |

---

## A. The project in general

**1. What did you build, in three sentences?**
A small CNN that names the one shape in a 64 × 64 image and draws its box. We reproduced the course baseline, tested changes one at a time on validation data, and combined the useful ones. The final model raises the test mean IoU from 0.836 to 0.952 with 12 times fewer parameters.

**2. Which single idea matters most?**
Two ideas matter for different reasons. Longer training gave the largest single gain (+0.066). Soft-argmax made the small size possible, because it finds the centre without a large dense layer.

**3. What was the most surprising result?**
Soft-argmax hardly matters in the large model (removing it costs 0.001) and is essential in the small one (removing it costs 0.60). Without the ablation we would have drawn the wrong conclusion from the large model alone. → `docs/PHASE_3_RESULTS.md` §3, `docs/PHASE_4_RESULTS.md` §5.1

## B. Data

**4. How are the images made?**
`shapes.py` draws a random class, a size from 10 to 26 px and a position that keeps the whole box inside the image. It adds Gaussian noise (mean 0.15, SD 0.08) and three faint blobs, then makes the shape 0.5 to 0.8 brighter. Finally it clips the values to 0–1.2. The seed fixes every random number. → `shapes.make_shapes`

**5. Why are width and height perfectly correlated?**
The generator writes the same number `s/64` into both. They are one variable stored twice, so a label has only three independent numbers.

**6. Why is it wrong to compute a correlation with the class number?**
The numbers 0, 1, 2 are only names. If you rename the classes, the correlation changes completely, although the data are the same. We used η² instead, which does not depend on the numbering. → `docs/DATASET_ANALYSIS.md` §8

**7. Which images are hardest, and how do you know?**
Small objects. On validation images the baseline's IoU rises clearly with size (Spearman ρ = 0.67) and hardly depends on contrast, clutter or edge distance (at most 0.20). A one-pixel error costs a 10-px box much more IoU than a 26-px box.

**8. Why can no model reach an IoU of exactly 1?**
Labels are continuous, but shapes are drawn on whole pixels. Each edge is uncertain by about half a pixel. Even the tightest box around the drawn pixels agrees with the labels only to a mean IoU of 0.934. Our model gets above that (0.952 on the test set), because it uses the whole outline and has learned how labels relate to pixels.

## C. The baseline and the training code

**9. Walk us through `baseline.py`.**
It makes the data, defines the network, and then repeats for 6 epochs: shuffle, take batches of 64, predict, compute the loss, go back, update. After each epoch it evaluates the test images. At the end it saves four metrics, the time and the number of parameters. → `docs/MODEL_UNDERSTANDING.md` §2 explains every line.

**10. What do `zero_grad`, `backward` and `step` do?**
`zero_grad` clears the old gradients, because PyTorch adds new ones to them. `backward` applies the chain rule and stores one gradient per weight. `step` lets Adam change each weight.

**11. How does Adam differ from plain gradient descent?**
Adam keeps a running mean of each weight's gradient and of its square. It divides the first by the root of the second, so every weight gets its own step size of about the learning rate. One consequence: multiplying the whole loss by a constant hardly changes the steps. Only the *mix* of losses matters.

**12. Compute the parameters of the third convolution and of the dense layer.**
Convolution: 64 filters × 32 input maps × 3 × 3 weights + 64 biases = 18,496. Dense layer: 4,096 × 128 + 128 = 524,416. In our final model the dense layer has 256 × 80 + 80 = 20,560 and the heat-map layer 64 + 1 = 65.

**13. Why is padding 1 used with 3 × 3 filters?**
Output size = input + 2 × padding − 3 + 1. With padding 1 the size stays the same, so only the max-pooling changes the resolution (64 → 32 → 16 → 8).

**14. What is a receptive field, and why does it matter here?**
It is the part of the image that one value can see. After the third block a cell sees 18 × 18 px (22 × 22 after pooling), less than our largest object (26 px). Information from several cells must therefore be combined: the heat map does it for the centre, the pooled grid for class and size.

**15. How do you know that your own training code behaves like `baseline.py`?**
A test trains both with the same seed for two epochs and compares all weights: they are identical, bit by bit. → `tests/test_training.py`

**16. Your baseline result differs from the lecturer's. Is it really reproduced?**
Yes. Accuracy, IoU ≥ 0.5 and the parameter count are identical. Mean IoU differs by 0.008, and the standard deviation between random seeds is 0.013. The seed fixes the images and the starting weights, so the most likely cause is floating-point arithmetic: different processors and PyTorch versions round differently, and training amplifies that. We could not check it, because we do not know the lecturer's computer.

## D. IoU and losses

**17. Compute the IoU of two 10 × 10 boxes shifted by 2 px.**
Overlap 8 × 10 = 80. Union 100 + 100 − 80 = 120. IoU = 0.67. The general formula for a shift d is (s − d)/(s + d).

**18. Why is 0.5 the usual limit, and why look at 0.75?**
At 0.5 the boxes share as much area as they do not share, so the right object was found. This is the PASCAL VOC convention. The limit 0.75 tests precision: the allowed shift falls from a third to a seventh of the object size. Almost every model passes 0.5 here; only 0.75 and higher limits separate them.

**19. Why not train directly with 1 − IoU?**
If the boxes do not overlap, IoU is 0 and its gradient is 0, so the network gets no direction. GIoU adds a term with the smallest box that encloses both. It still gives a gradient without overlap. → `shapevision/losses.py`, `iou_loss`

**20. Why do you keep smooth-L1 together with GIoU?**
With 30 epochs the two together had a slightly higher mean than GIoU alone, and the results varied less between seeds. We made that choice before we saw any combined model. The later ablation showed that GIoU alone works equally well (difference 0.000 ± 0.004). So smooth-L1 is not necessary; it does no harm.

**21. Why the weights 5 and 2?**
5 is the baseline's value, and 5 with 2 is the combination used in DETR. In our tuning, GIoU weights of 1 and 4 changed the result by 0.002 or less, so the exact value is not critical.

**22. Why a sigmoid for the box but not for the class scores?**
Box values are four separate fractions between 0 and 1; the sigmoid gives exactly that range. Class scores compete with each other; cross-entropy applies softmax to them internally. In our final model the centre needs no sigmoid, because an average of cell positions always lies inside the image.

**23. What is the role of β in smooth-L1?**
It is the error at which the loss changes from quadratic to linear: 0.05, or 3.2 px. PyTorch's default of 1 would be quadratic for every possible error here, because all errors are below 1.

## E. Fair evaluation

**24. How did you avoid tuning on the test set?**
All choices used 1,000 validation images taken from the training set. The function that loads the test images raises an error until the decisions are frozen, and it logs every access. The log has one entry. → `shapevision/data.py`, `load_test`; `outputs/final/test_access_log.jsonl`

**25. But `baseline.py` prints test results after every epoch.**
True. We ran it unchanged, because the task was to reproduce it. We chose nothing from that curve: the number of epochs was decided on validation data.

**26. Why a validation split and not cross-validation?**
The brief allows both. Our largest source of noise is the random seed, so we spent the computing time on 3 to 5 seeds per experiment rather than on folds. The price is that all choices depend on one split. For model C, teacher D and the final model, test and validation agree to within 0.004, so the split was not misleading.

**27. What does "2 standard errors" mean, and is it enough with three seeds?**
The standard error is the uncertainty of the difference between two means: √(s₁²/n₁ + s₂²/n₂). A gain above twice that value is unlikely to be luck. With three seeds it is a rough limit, closer to 90 % than to 95 % confidence. In Phases 2 and 3 we therefore repeated unclear cases with five seeds.

**28. You compared about 45 changes on the same 1,000 images. Is that not a problem?**
It is a risk: with many comparisons, some look good by chance. Three things limit it: a rule fixed beforehand, several seeds, and one test at the end on untouched images. The test shows the same order of the main models and no drop.

**29. Are the 61 rows of the results table 61 tested models?**
No. They are attempts. Row 0 is the baseline run, 44 rows have test results (mean of three retrains), and 16 were judged on validation data only: ablations and short screening runs.

**30. Why are test results slightly higher than validation results?**
For the test we retrained on all 6,000 images instead of 5,000. The effect is largest for short training (baseline +0.030) and almost gone for the final model (+0.002).

**31. Why is your deployed model better than your average?**
By chance. The deployed file is seed 0, fixed before the test. The three retrains score 0.9539 (seed 0), 0.9496 and 0.9535. We quote their mean, 0.952, for the method and 0.954 for the file.

**32. You mention a correction in the selection rule. What happened?**
The rule says "within 0.010 of the best model". We first read this as the best *small* model. The code, written before, compares with the best model overall. We noticed the difference and recorded it. Both readings select the same final model. → `docs/PHASE_4_RESULTS.md` §7.2

## F. Soft-argmax and architecture

**33. Explain soft-argmax without formulas.**
Imagine a 16 × 16 chessboard over the image. The network puts a weight on each field, high where it sees the object. Then we take the balance point of all weights. That point is the centre, and it can lie between the fields.

**34. Why not simply take the field with the largest weight?**
Two reasons. A field is 4 px wide, so the answer could be wrong by 2 px in each direction. And "take the maximum" has no useful gradient, so the box loss could not train the heat map. The average is precise and differentiable.

**35. Why does the softmax matter? Could noise far away move the average?**
Softmax is exponential, so small differences in the heat map become large differences in weight, and the background gets almost none. In our example the five strongest cells hold about 80 % of the weight. If the heat map were flat, the estimate would move towards the image centre.

**36. What happens with two objects in the image?**
The average would land between them. Our model assumes exactly one object, like the task. For several objects one would need several outputs and non-maximum suppression.

**37. Why does the baseline not need non-maximum suppression?**
NMS removes duplicate boxes for the same object. Our networks give exactly one box per image, so there is nothing to remove.

**38. Why did CoordConv fail, although it also gives the network positions?**
The flattened 8 × 8 map already tells the dense layer where each feature is, so the extra channels add nothing new. They also disturbed early learning in our runs. In the small model without soft-argmax, CoordConv recovered part of the position (0.31 → 0.69) but the class accuracy collapsed.

**39. Why did BatchNorm hurt? It usually helps.**
It normalises with the statistics of the current batch. This adds noise to features that must encode fractions of a pixel. In evaluation it uses running averages, which lag behind while the weights still change quickly. With a decaying learning rate it was still worse (−0.021). This explanation fits our curves, but we did not test it separately.

## G. Compression, distillation, INT8

**40. Why is the model 12 times smaller but only 1.4 times faster?**
Parameters and arithmetic sit in different places. The dense layer held 95.6 % of the parameters but did 5 % of the multiplications. We removed the storage and kept the convolutions, which do the work (10.06 against 10.55 million multiply-accumulates).

**41. Why not go even smaller?**
We tried 25,000, 7,000 and 5,600 parameters. They still found the objects, but in some training runs they never learned to tell the classes apart, so they failed our accuracy condition. A five times heavier class loss repaired this for the two 25,000-parameter models (0.993 and 0.999), but their mean IoU was then only 0.87 and 0.90, too far below the best model. These models use global average pooling, which removes the layout of the features; our 2 × 2 grid keeps some of it. → `docs/PHASE_4_RESULTS.md` §6

**42. Why did distillation not help?**
The soft-label term was the largest part of the loss and took influence away from the box terms in the shared layers. The labels of synthetic data are exact, so the teacher's boxes had nothing to add. We tested one setting (temperature 4), fixed beforehand. We can say that it failed here, not that distillation is useless.

**43. INT8 missed your limit by 0.0001. Is it not petty to reject it?**
A limit that moves after the result is not a limit. There was also no reason to want it: INT8 was slower on our CPU (0.21 against 0.15 ms), and the normal file is already small (180 KiB).

**44. Why can 8-bit arithmetic be slower?**
The file contains extra steps that convert numbers to 8 bits and back around each layer. In a small model these cost more than the cheaper multiplications save. For teacher D, which does four times the arithmetic, INT8 was faster (0.36 against 0.62 ms).

**45. Why use ONNX?**
It stores the network in a standard format that runs without PyTorch. ONNX Runtime was about five times faster than PyTorch for single images (0.15 against 0.80 ms), and the application stays small. We checked that both give the same boxes (difference below 0.0001 px).

## H. Limits and difficult questions

**46. Where does your model fail?**
Outside the training conditions. With 1.5 times the training noise its class accuracy falls to 0.80 ± 0.18 over three retrains. Model C, 12 times larger with the same shallow convolutions, falls to 0.86 ± 0.12, so compression is not the main cause. Teacher D stays at 1.00. We think its deeper convolutions average over more pixels, but we did not test that. → `docs/ROBUSTNESS.md`

**47. What would you do next?**
1. Train with varied noise and contrast, because that is the known weakness.
2. Try the longer recipe on the 25,000-parameter models.
3. Try a deeper but narrower network, which might combine robustness with small size.

**48. How did you use AI, and what is your own work?**
Answer this one honestly and specifically; nobody can prepare it for you.
- The tool was Claude Code (Anthropic). It wrote code, ran the experiments and drafted the documents; `README.md` says so.
- Prepare concrete examples: what you decided, what you checked, what you changed, and one thing you found wrong or did not accept.
- Be ready to open any file and explain it. Start with the list below.

## I. Classification metrics

**49. What do precision, recall and F1 mean? Give an example.**
Take the 25,000-parameter model, seed 1, on the test set. It calls 344 images a circle, and 280 of them are circles: precision 280 / 344 = 0.81. The test set has 339 circles, so recall is 280 / 339 = 0.83. F1 is the harmonic mean of both, 0.82. It is high only if precision and recall are both high. → `shapevision/classification.py`

**50. What is the difference between macro and weighted averages, and why are yours equal?**
Macro counts every class the same. Weighted counts a class by its number of images. Our classes are nearly balanced (339, 343 and 318 test images), so both agree. On unbalanced data a model could ignore a rare class and still have a good weighted average; the macro average would show it.

**51. Your accuracy is 99.97 %. Why do you need a confusion matrix?**
It shows which shapes are confused. The four main models make six mistakes in 12,000 test predictions, and all six confuse a circle and a square. In the failed small models, circles are lost first and triangles last. So few mistakes cannot rank the four main models; their boxes do.

**52. The 25,000-parameter model has a macro F1 of 0.71 on validation and 0.96 on the test set. Is the test set easier?**
No. The numbers come from different trained models: validation models saw 5,000 images, test models 6,000. This model is unstable. Its validation runs score 0.41, 0.75 and 0.98, its test runs 0.99, 0.88 and 1.00. Three runs are too few to say more than "unreliable".

**53. Did you choose a model with these metrics? How did you check them?**
No. We calculated them after the freeze from the saved predictions, without loading the test images again. A limit of 0.99 on macro F1 instead of accuracy would have led to the same decisions. Every value of all 339 runs was compared with scikit-learn; the largest difference is rounding. → `docs/CLASSIFICATION_METRICS.md`

---

## J. Open the file and explain: eleven places to practise

| Place | Be able to explain |
|---|---|
| `shapes.py`, `make_shapes` | the order of the random draws; why the same seed gives the same image |
| `shapes.py`, `iou` | why the overlap is clipped at 0; the union formula |
| `baseline.py`, class `Localiser` | layer by layer, with shapes for a batch of 64 |
| `baseline.py`, the `loss = …` line | both losses, the factor 5, β = 0.05 |
| `shapevision/models.py`, `Localiser.forward` | where the path for soft-argmax leaves the trunk (`pre_pool`) and how `grid_x`, `grid_y` are used |
| `shapevision/losses.py`, `iou_loss` | the three variants; the enclosing box in GIoU |
| `shapevision/train.py`, `lr_at` | cosine decay: lr = ½ · lr₀ · (1 + cos(π t)) with t from 0 to 1 |
| `shapevision/data.py`, `stratified_split`, `load_test` | how the split keeps the class shares; how the lock works |
| `shapevision/report.py`, `compare` | how the keep rule is computed |
| `shapevision/classification.py`, `scores` | precision, recall and F1 from the confusion matrix; why a class that is never predicted gets 0 |
| `enhanced.py` | the steps from training to the test evaluation |

## K. Six sentences that are easy to get wrong

| Do not say | Say |
|---|---|
| "Our accuracy is 95.4 %." | "The mean IoU of the deployed file is 0.954. The class accuracy is 100 %." |
| "We tested 61 models." | "We made 61 attempts; 44 configurations were tested once, after the freeze." |
| "The model is 12 times faster." | "It is 12 times smaller and 1.4 times faster." |
| "Distillation does not work." | "It did not help in the one setting we tested." |
| "The teacher is the best classifier." | "The four main models make 0 to 3 mistakes in 3,000 predictions. That is too few to rank them." |
| "The model is robust." | "It is accurate on images like the training data; stronger noise breaks it." |
