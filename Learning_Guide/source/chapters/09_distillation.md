# Knowledge distillation: learning from the teacher {#ch-distillation}

::goals
- Understand hard and soft labels, temperature and the Kullback–Leibler divergence.
- Calculate a distillation loss and its gradient by hand.
- Read the implementation and the measured results, and judge them fairly.
::end

## The idea

A small network trained on its own reached only 0.73 accuracy in some configurations, while the teacher D is right on 99.97 % of the validation images. *Knowledge distillation* lets the small *student* learn from the outputs of the large *teacher* as well as from the labels [@hinton2015]. The hope is that the teacher's answers contain more information than the labels.

**Hard and soft labels.** The label of a circle is “circle”, as a probability vector (1, 0, 0). This is a *hard label*. The teacher's answer is a *soft label*, for example (0.80, 0.16, 0.04): it also says that this circle looks a little like a square and hardly like a triangle. Hinton called this the *dark knowledge* of a network: the relations between the wrong classes.

## Temperature {#sec-temperature}

A well-trained teacher is very sure, and its soft labels are almost hard. {M} Without temperature, the median probability of the teacher's top class on the training images is 0.99997. A *temperature* *T* divides all scores before the softmax and makes the distribution softer:

::eq eq-temp
p_i(T) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
::end

::fig fig-temperature | ch9_temperature.png | 16.2 | The teacher's scores for one of its least certain training images (a circle), at four temperatures. The project used T = 4. | A training image and the teacher's probabilities at temperatures 1, 2, 4 and 8

At T = 1 the second choice (square) gets 0.15 %. At T = 4 it gets 15.8 %, and the order of the wrong classes becomes visible.

## The loss {#sec-kd-loss}

The *Kullback–Leibler divergence* measures how much a distribution *q* (the student) differs from a distribution *p* (the teacher). It is zero only if they are equal:

::eq eq-kl
\mathrm{KL}(p \,\|\, q) = \sum_i p_i \ln \frac{p_i}{q_i}
::end

The project adds two terms to the normal loss of C:

::eq eq-kd
L = \underbrace{\mathrm{CE} + 5\,\mathrm{SL1}(b, B) + 2\,\mathrm{GIoU}(b, B)}_{\text{true labels}} + \underbrace{1 \cdot T^2\, \mathrm{KL}\big(p^{t}(T) \,\|\, p^{s}(T)\big)}_{\text{soft labels}} + \underbrace{5\,\mathrm{SL1}(b, b^{t})}_{\text{teacher box}}
::end
::where
$b$ : the student's box
$B$ : the true box
$b^{t}$ : the teacher's box
$p^{t}, p^{s}$ : teacher and student probabilities at the temperature T = 4
::end

**Why T²?** Dividing the scores by T makes the gradients of the soft term about T² times smaller. Multiplying by T² restores their size, so that the weight of the term does not change when T is changed [@hinton2015].

::fig fig-kd-scheme | ch9_scheme.png | 15.4 | Distillation in this project. The teacher is frozen; only the student learns. | Data flow from a training image through teacher and student to three loss terms

::example A distillation loss by hand
Teacher scores (5.116, −1.375, −6.628) at T = 4 give p = (0.800, 0.158, 0.042) (@fig-temperature). The student scores are (2.0, 0.5, −1.0), the same as in the cross-entropy example of @sec-loss.

1. Student at T = 4: scores / 4 = (0.5, 0.125, −0.25); exponentials 1.649, 1.133, 0.779; sum 3.561; q = (0.463, 0.318, 0.219).
2. KL = 0.800 · ln(0.800 / 0.463) + 0.158 · ln(0.158 / 0.318) + 0.042 · ln(0.042 / 0.219) = 0.437 − 0.111 − 0.070 = **0.257**.
3. Times T² = 16: **4.11**. The cross-entropy with the hard label is only 0.241 for the same scores.
4. Gradient on the student scores: T · (q − p) = 4 · (−0.337, 0.160, 0.176) = (−1.35, 0.64, 0.70). The cross-entropy gradient is (−0.21, 0.18, 0.04). The soft term pushes six times harder. It also asks the student to lower its triangle score much more than the hard label does, because the teacher gives triangles only 4 %.
::end

## The implementation {#sec-kd-code}

::code shapevision/losses.py:81-89

`F.kl_div` expects the student's *log* probabilities and the teacher's probabilities. `reduction='batchmean'` divides by the number of images. The box term uses the same smooth-L1 as the ground-truth loss.

::code shapevision/train.py:143-147 | The teacher runs once before training. Without augmentation, its outputs never change, so they are stored

::code shapevision/train.py:182-190 | In every step the stored teacher outputs of the batch are looked up and the two terms are added

::code shapevision/experiments.py:233-240 | The distilled configurations: same student, same recipe, plus the teacher

**Which teacher?** A development student (5,000 images) learns from the development teacher `p3_d` seed 0, which was trained on the same 5,000 images. A full-data student learns from the full-data teacher. In this way the validation images never reach a student through the teacher. The teacher's weights are sent to the cloud container as bytes (`modal_train.py`, lines 242–247 and 91–94).

## Results {#sec-kd-results}

::card distill
::card classweight

::table tab-kd | Direct training, distillation and class weight 5 (validation, three seeds each) | widths=3.0,2.2,2.2,2.3,2.3,2.4,2.6 align=lcccccc size=8.6
| Student | Direct: accuracy | Direct: mean IoU | Distilled: accuracy | Distilled: mean IoU | Class weight 5: accuracy | Class weight 5: mean IoU |
| 44k (2 × 2 grid) | {{va:p4_s50}} | {{vm:p4_s50}} | {{va:p4_s50_kd}} | {{vm:p4_s50_kd}} | – | – |
| 26k (1 × 1) | {{va:p4_s25}} | {{vm:p4_s25}} | {{va:p4_s25_kd}} | {{vm:p4_s25_kd}} | {{va:p4_s25_cls5}} | {{vm:p4_s25_cls5}} |
| 26k deep (1 × 1) | {{va:p4_d25}} | {{vm:p4_d25}} | {{va:p4_d25_kd}} | {{vm:p4_d25_kd}} | {{va:p4_d25_cls5}} | {{vm:p4_d25_cls5}} |
| 7k (1 × 1) | {{va:p4_n7}} | {{vm:p4_n7}} | {{va:p4_n7_kd}} | {{vm:p4_n7_kd}} | {{va:p4_n7_cls5}} | {{vm:p4_n7_cls5}} |
| 6k separable (1 × 1) | {{va:p4_sep}} | {{vm:p4_sep}} | {{va:p4_sep_kd}} | {{vm:p4_sep_kd}} | {{va:p4_sep_cls5}} | {{vm:p4_sep_cls5}} |
::end

::fig fig-kd-results | ch9_results.png | 15.8 | Each arrow starts at the directly trained student and ends at the same student with distillation (orange) or class weight 5 (violet). Both remedies move accuracy to the right and mean IoU to the left. | Arrows from direct to distilled and class-weighted results for accuracy and mean IoU

{M} Distillation did what it promised for classification: accuracy rose for all five students, from 0.72 to 0.999 for the deep 26k student. {M} It cost localisation in four of five students. For the selected 44k student the loss was 0.022 in mean IoU, which the rule rejects. {M} On the test set the picture is the same: 0.935 direct and 0.908 distilled for the 44k student.

::fig fig-kd-terms | ch9_terms.png | 15.6 | The size of every loss term during training (44k student, mean of three seeds). In the distilled student the soft-label term is the largest term from the first to the last epoch. | Loss terms per epoch for the distilled and the direct 44k student

{M} The soft-label term starts at 12.4 to 12.6 and ends between 0.30 and 5.0 depending on the student. It is always the largest term. {M} The distilled 44k student fits boxes worse even on its own training images (epoch 30, mean of three seeds: smooth-L1 0.00091 against 0.00048, GIoU loss 0.090 against 0.067). {M} Its box error towards the teacher's boxes (0.00081) is about the same as towards the labels (0.00091).

## Why did it not help here? {#sec-kd-why}

{P} The mechanism that fits all measurements: Adam gives each weight a step of similar size (@sec-adam). When a large new term enters the loss, the *share* of the box terms in the direction of each shared weight falls. The class improves, the box gets less attention, and the small trunk cannot serve both at full strength. A class weight of 5 does the same in a simpler way, and it has the same side effect.

Why did the teacher's boxes not help? The labels of this data set are exact: they come from the generator, not from a human. A teacher's boxes help when labels are noisy or incomplete. Here they are a slightly less accurate copy of the truth.

What is the real limit of the small students? Two different remedies for classification had the same cost for localisation. {P} This points to capacity. The successful cure, a 2 × 2 grid and more updates, gave the classifier better information instead of a stronger push.

::warn Do not over-generalise
These experiments do not show that distillation fails in general. Only one setting was tried (T = 4, soft-label weight 1, box weight 5), with one teacher, on a data set with perfect labels and three classes. Lower weights or temperatures, distilling only the boxes or only the features, or longer training might give a different result. None of these variants was tested, to keep the number of comparisons on the validation set small.
::end

::summary
- Distillation adds the teacher's softened probabilities (KL × T², T = 4) and the teacher's boxes to the loss.
- Temperature makes soft labels informative: 0.15 % at T = 1 becomes 15.8 % at T = 4.
- Measured: accuracy of all students rose; mean IoU fell in four of five. Rejected by the rule.
- Likely reason: the dominant soft-label term takes gradient share from the box in a small trunk. The labels here are already exact.
::end
