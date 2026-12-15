# Presentation script and demo plan

Eight minutes, 11 slides, two speakers; then questions. The same text is in the speaker notes of `ShapeVision_Slides.pptx`.
Speaker 1 takes slides 1 to 6 (4:20), speaker 2 takes slides 7 to 11 (3:40). **Every member must be able to explain every part.**

## 1. Timing

| Slide | Topic | Speaker | Time | Length | Words |
|---|---|---|---|---|---|
| 1 | Title | Speaker 1 | 0:00–0:10 | 10 s | 25 |
| 2 | Task and data | Speaker 1 | 0:10–0:50 | 40 s | 97 |
| 3 | Baseline | Speaker 1 | 0:50–1:35 | 45 s | 96 |
| 4 | Rules | Speaker 1 | 1:35–2:15 | 40 s | 89 |
| 5 | Single changes | Speaker 1 | 2:15–3:15 | 60 s | 126 |
| 6 | Soft-argmax | Speaker 1 | 3:15–4:20 | 65 s | 145 |
| 7 | Compression | Speaker 2 | 4:20–5:10 | 50 s | 87 |
| 8 | Test results | Speaker 2 | 5:10–6:00 | 50 s | 87 |
| 9 | Limits | Speaker 2 | 6:00–6:45 | 45 s | 98 |
| 10 | Live demo | Speaker 2 | 6:45–7:45 | 60 s | 91 |
| 11 | Conclusion | Speaker 2 | 7:45–8:00 | 15 s | 30 |
| | **Total** | | | **8 min** | **971** |

The word counts match a calm speed of about 130 to 140 words per minute. If you run late, drop the second demo step and the last sentence of slide 9.

## 2. Script

### 1. Title (Speaker 1, 0:00–0:10)

Good morning. We are [names]. Our project is Case Study 6, object localisation. One small network names a shape and draws a box around it.

*Background: Replace the names on the slide and here.*

### 2. Task and data (Speaker 1, 0:10–0:50)

Each image is 64 by 64 pixels and holds one circle, square or triangle on noise. We have 6,000 training and 1,000 test images. The classes are balanced, the data are clean, and every shape is clearly visible. So finding the shape is easy. The difficulty is precision. We measure a box with IoU: the overlap divided by the area that both boxes cover. For a ten-pixel object, a shift of only 1.4 pixels already reaches the limit of the strict test, IoU above 0.75. Small objects are the hardest ones, and our error analysis confirmed it.

*Background: Spearman correlation between size and IoU of the baseline: 0.67; contrast, clutter and edge distance: at most 0.20.*

### 3. Baseline (Speaker 1, 0:50–1:35)

The baseline has three convolution blocks, one dense layer and two heads: one for the class, one for the box. We ran it unchanged and got a mean IoU of 0.8385. The reference is 0.8305. The difference is smaller than the spread between random seeds, so the baseline is reproduced. The same test told us that single runs are unreliable: the strict score moves by plus or minus 0.04 from seed to seed. One more observation becomes important later. The dense layer holds 96 percent of all parameters, but does only five percent of the arithmetic.

*Background: Two runs were identical; a separate script recomputed the metrics.*

### 4. Rules (Speaker 1, 1:35–2:15)

Before the first experiment we wrote down the rules. We split the training images once: 5,000 to train, 1,000 to validate. We change one thing at a time and repeat it with three to five seeds. We keep a change only if the gain is larger than two standard errors and the accuracy holds. The test set stayed locked in the code until all decisions were frozen. Then we used it once. We made 327 training runs, and all 61 attempts are in our results table, including the failures.

*Background: The reproduction of the baseline tests by design and came before; nothing was chosen from it.*

### 5. Single changes (Speaker 1, 2:15–3:15)

These are our main single changes. The bar shows the change in validation mean IoU, the thin line the uncertainty. Blue means kept. Thirty epochs instead of six gave the largest gain: the baseline was not trained long enough. Soft-argmax and the GIoU loss come next. GIoU trains the overlap itself, and it helps small objects most. Cosine decay did nothing in six epochs, but it helped in thirty, because the late training noise only appears in long runs. The grey bars did not pass. BatchNorm hurt: it adds noise to features that must encode fractions of a pixel. CoordConv and flips solve problems this task does not have. Together, the kept changes raise the validation score from 0.807 to 0.931. We call this model C.

*Background: Cosine decay is compared with the 30-epoch model, all other bars with the baseline (AdamW: with 30 epochs).*

### 6. Soft-argmax (Speaker 1, 3:15–4:20)

This is the key idea. The baseline computes the centre in its dense layer, which has to learn a separate pattern of weights for every place an object can be. Soft-argmax works differently. First, a one-by-one convolution turns the feature maps into one heat map of 16 by 16 cells. Second, softmax turns the heat map into weights that add up to one. Third, we take the weighted average of the cell positions. That average is the centre. The blue bars are the weights of the columns, the orange bars those of the rows. The result lies between the cells, so it is precise to a fraction of a pixel, and we can train it directly. It needs only 65 parameters. In a large model it is a convenience. In a small model it is essential: without it, mean IoU drops from 0.908 to 0.306.

*Background: Removing it from the large model C changes mean IoU by only −0.001 ± 0.005: a big dense layer can learn the positions too. Method: Levine et al., 2016.*

### 7. Compression (Speaker 2, 4:20–5:10)

Because the heat map finds the position, the dense layer only has to name the shape and estimate its size. So we could shrink it from 524,000 parameters to about 20,000. The whole model goes from 549,000 to 44,000 parameters, and the file from 2.1 megabytes to 180 kilobytes. One honest remark about speed: the convolutions do almost all the arithmetic, and we kept them. So the model is 12 times smaller, but only 1.4 times faster. It needs 0.15 milliseconds per image on one CPU thread.

*Background: Chosen by a rule fixed beforehand: the smallest model within 0.010 of the best validation mean IoU, with accuracy of at least 0.99.*

### 8. Test results (Speaker 2, 5:10–6:00)

Now the test set, used once. The final model reaches a mean IoU of 0.952, against 0.836 for the baseline. Both are averages of three retrained models. Every box passes the strict threshold of 0.75; for the baseline it was 87 percent. The chart raises the threshold step by step. Our small model stays close to teacher D, our most accurate model, which is thirteen times larger. One remark on numbers: 0.952 describes the method. The single file that you will see in the demo scores 0.954.

*Background: Teacher D = C with two convolutions per block, 60 epochs and batch size 32. At a threshold of 0.90: final model 94 %, teacher 97 %, baseline 23 %.*

### 9. Limits (Speaker 2, 6:00–6:45)

Some ideas failed, and we report them too. Learning from the teacher, called distillation, improved the class accuracy but made the boxes worse. Eight-bit weights made the file smaller, but the model became slower and lost slightly more than the limit we had set. The most important limitation is on the right. When the noise is stronger than in training, the small model starts to confuse the shapes. The large model C does nearly the same, so size is not the main cause. Only the deeper teacher stays stable. Training with varied noise would be our next step.

*Background: Check made after the freeze, with new images and three retrains per model. At 1.5 times the noise: final model 0.80 ± 0.18, C 0.86 ± 0.12, teacher 1.00 ± 0.00.*

### 10. Live demo (Speaker 2, 6:45–7:45)

This is our dashboard. It runs on this laptop, without internet. Here is a hard example that we chose: a triangle of eleven pixels. Green is the true box, blue the prediction. Our model reaches an IoU of 0.97; the baseline misses with 0.47. [Press Random scene twice.] These are new images, computed now. Over 3,000 such images our model averages 0.955. [Seed 2036, compare with Teacher D, noise 0.16.] And here is the weak spot: with double noise our model calls this circle a triangle, while the teacher is right.

*Background: Steps, checks before the talk and the fallback are in Presentation_Script.md. If the app does not start, continue with the backup slides after the conclusion.*

### 11. Conclusion (Speaker 2, 7:45–8:00)

Three things to remember. A small network, trained well, beats a large one that is trained briefly. Soft-argmax makes it small. And fixed rules make the numbers trustworthy. Thank you.

*Background: Every member answers questions: see docs/VIVA_PREPARATION.md.*

## 3. Live demo plan (slide 10, 60 seconds)

**Ten minutes before the talk**

1. Double-click `launch_dashboard.bat`. The browser opens <http://localhost:8501>. No internet is needed.
2. Check the sidebar: “5 of 5 models ready”.
3. Open **Inference lab**. Set the seed to **532** and “Compare with” to **Baseline (549k)**. Leave the page like this.
4. Set the browser zoom so that both images and both IoU values are visible (about 90 % on a full-HD projector).
5. Close other programs and switch off notifications.

| Step | What to do | What the audience sees | Time |
|---|---|---|---|
| 1 | Show the prepared page (seed 532) | Triangle, 11 px. Our model: IoU **0.97**. Baseline: **0.47**, below the 0.5 limit | 20 s |
| 2 | Press **Random scene** twice | New images with new results at once | 15 s |
| 3 | Seed **2036**; “Compare with” **Teacher D**; noise slider to **0.16** | Our model calls the circle a triangle; teacher D is right | 25 s |

Say openly that seed 532 was chosen because it is hard for the baseline. Over 3,000 generated images the averages are 0.955 for our model and 0.821 for the baseline.

**If something goes wrong**

| Problem | What to do |
|---|---|
| The app does not start, or the projector fails | Use backup slides 12 to 14 (screenshots of the same three steps) |
| The browser shows an old page | Press F5; the app keeps running in its window |
| Port 8501 is taken | Close the other Streamlit window, or add `--server.port 8502` to the command in the launcher |
| No time left | Skip steps 2 and 3 and go to the conclusion |

More screenshots: `docs/screenshots/`.
