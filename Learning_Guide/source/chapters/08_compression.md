# Phase 4: making the network small {#ch-compression}

::goals
- Know where the 548,615 parameters are and why they can be removed.
- Understand adaptive average pooling, global average pooling and depthwise-separable convolutions.
- Count the 44,326 parameters of the final model yourself.
- Explain why 92 % fewer parameters make inference only 27 % faster.
::end

## The goal and the idea {#sec-compression-goal}

The brief asked for a model of fewer than 50,000 parameters, 90 % fewer than the baseline, that still reaches a mean IoU of 0.90 and an accuracy of 99 %, runs on a CPU in less than 10 ms and fits into 200 KB. A small model loads faster, uses less memory, fits into small devices and costs less energy.

Where can parameters be removed? @fig-shares gave the answer: the dense layer holds 524,416 of the 548,615. The convolutions hold only 23,296. So the trunk can stay, and only the part after it must shrink.

Why does the dense layer need its size? It reads 64 × 8 × 8 = 4,096 values, a separate input for every feature at every position, and it needs to: in the baseline, *this layer* computes the position of the object. But after Phase 3, the centre comes from the soft-argmax head (@ch-softargmax). The dense part only has to say *what* the object is and *how large*. Neither depends on the exact position. So its input can be made much smaller.

::fig fig-archs | ch8_archs.png | 16.8 | The baseline and the final model side by side. The trunk is identical. Average pooling to 2 × 2 shrinks the input of the dense layer from 4,096 to 256 values, and the centre comes from the heat map branch. | Block diagrams of the baseline and the final model with parameter counts

## Adaptive average pooling {#sec-avgpool}

*Average pooling* replaces each block of a map by the mean of its values. *Adaptive* means that you give the size of the output, and PyTorch chooses the block size: a pooling to 2 × 2 on an 8 × 8 map averages blocks of 4 × 4. The special case 1 × 1 is called *global average pooling*: every channel becomes one number [@lin2013].

::fig fig-pool | ch8_pool.png | 16.6 | One of the 64 feature channels of the final model for a generated triangle, pooled to four grid sizes. A coarser grid needs a much smaller dense layer, but it keeps less of the layout. | One feature map pooled to 8 × 8, 4 × 4, 2 × 2 and 1 × 1

What remains after pooling? Each value still says *how much* of a feature exists in its region. The 2 × 2 grid also keeps a coarse layout: “much of this feature in the top left, little in the bottom right”. The 1 × 1 grid keeps only “how much in the whole image”. This difference turned out to decide classification.

::code shapevision/models.py:70-77 | The pooling and the dense layer of the configurable model

`nn.Identity()` is used when the grid equals the map (8 × 8, the baseline): nothing is computed. `n_in = cin * g * g` is the number of inputs of the dense layer: 64 · 2 · 2 = 256 for the final model.

## Narrower and separable trunks {#sec-separable}

To go below 25,000 parameters, the trunk itself must shrink. Two ways were tried:

- **Fewer channels** (8-16-32 instead of 16-32-64): the number of parameters of a convolution falls with the product of its input and output channels, so halving both divides it by about four.
- **Depthwise-separable convolutions** [@howard2017]: first each channel is filtered alone with its own 3 × 3 kernel, then a 1 × 1 convolution mixes the channels.

::fig fig-separable | ch8_separable.png | 15.6 | A standard and a depthwise-separable convolution from 32 to 64 channels. | Parameter counts of a standard and a separable convolution

::code shapevision/models.py:39-46 | `groups=cin` makes the convolution depthwise: every input channel gets its own filter

## The ladder of students {#sec-ladder}

Seven students were defined before any of them was trained. All keep the soft-argmax head and use the training recipe of C (30 epochs, cosine decay, smooth-L1 + GIoU).

::table tab-students | The students and their parameters. Every count was checked with `count_parameters`. | widths=2.4,4.4,1.7,1.6,1.5,1.5,1.5,2.0 align=llrrrrrr size=8.4
| Name | Trunk, grid, dense units | Convolutions | Dense | Class head | Box head | Heat map | Total |
| `p4_s150` | 16-32-64, 4 × 4, 128 | 23,296 | 131,200 | 387 | 258 | 65 | 155,206 |
| `p4_s75` | 16-32-64, 4 × 4, 48 | 23,296 | 49,200 | 147 | 98 | 65 | 72,806 |
| `p4_s50` | 16-32-64, 2 × 2, 80 | 23,296 | 20,560 | 243 | 162 | 65 | **44,326** |
| `p4_s25` | 16-32-64, 1 × 1, 32 | 23,296 | 2,080 | 99 | 66 | 65 | 25,606 |
| `p4_d25` | 8-16-40, two convolutions per block, 1 × 1, 32 | 24,392 | 1,312 | 99 | 66 | 41 | 25,910 |
| `p4_n7` | 8-16-32, 1 × 1, 32 | 5,888 | 1,056 | 99 | 66 | 33 | 7,142 |
| `p4_sep` | 16-32-64 separable, 1 × 1, 32 | 3,296 | 2,080 | 99 | 66 | 65 | 5,606 |
::end

::example Counting the 44,326 parameters of the final model
- conv 1: 16 · (1 · 3 · 3) + 16 = 160
- conv 2: 32 · (16 · 3 · 3) + 32 = 4,640
- conv 3: 64 · (32 · 3 · 3) + 64 = 18,496
- heat map (1 × 1 convolution): 1 · 64 + 1 = 65
- average pooling to 2 × 2: no parameters; 64 · 2 · 2 = 256 values
- dense layer: 256 · 80 + 80 = 20,560
- class head: 80 · 3 + 3 = 243
- size head (two outputs, width and height): 80 · 2 + 2 = 162
- **Sum: 160 + 4,640 + 18,496 + 65 + 20,560 + 243 + 162 = 44,326.** Reduction: 1 − 44,326 / 548,615 = 91.9 %.
::end

Why 2 × 2 and 80 units? The two numbers were not tuned one by one. The ladder was planned to cover parameter budgets of roughly 150k, 75k, 50k and 25k. For about 45k, a 2 × 2 grid with 80 units fits: 256 · 80 = 20,480 weights. A 4 × 4 grid would allow only 20 units for the same budget, and a 1 × 1 grid would have to use 300 units on only 64 inputs. {M} Which grid works was then measured, and @fig-ladder shows the result.

::card ladder

::fig fig-ladder | ch8_ladder.png | 16.0 | Validation results of the ladder (small dots: seeds, large: mean). Localisation degrades gently with size. Classification breaks for every model with a 1 × 1 grid. | Mean IoU and accuracy against the number of parameters

::data tab-ladder | The ladder on the validation images (3 seeds each). No single reference: the decision was made by the selection rule. | effects p4_s150 p4_s75 p4_s50 p4_s25 p4_d25 p4_n7 p4_sep

## Why do the tiny models localise but not classify? {#sec-plateau}

This is the most surprising result of Phase 4. The 26k student finds the box almost as well as the 44k student (0.909 against 0.931), but its accuracy is 0.726.

::fig fig-plateau | ch8_plateau.png | 16.0 | Training cross-entropy of three students. With a 2 × 2 grid all seeds leave the guessing level ln 3 after about 5 epochs. With a 1 × 1 grid, some seeds stay there for most or all of the training. | Training cross-entropy per epoch for three students and three seeds

::fig fig-ch8-confusion | ch8_confusion.png | 17.0 | Confusion matrices on the validation images. The same 26k architecture: one seed guesses, one mixes circles and squares, one works. Triangles are recognised first. | Four validation confusion matrices for three seeds of the 26k student and one of the 44k student

{M} Three observations:

1. Whether a 1 × 1 student learns to classify depends on the seed. Seed 0 of `p4_s25` never leaves the plateau (0.438), seed 2 escapes at about epoch 12 (0.981).
2. The box losses keep falling during the plateau. The network is not stuck; it learns only one of its two tasks.
3. Triangles are separated first, circles and squares last.

{P} An explanation consistent with these observations: after global averaging, each channel says “how much of this feature is in the image”. Circles and squares of the same size have similar amounts of edge and brightness; their difference lies in the corners, a local detail that the average dilutes. Triangles have half the area and are easier. Meanwhile, the box losses (5 · smooth-L1 + 2 · GIoU) dominate the shared gradient, and Adam gives every weight a step of similar size, so the weak class signal has little influence on the shared trunk. With a 2 × 2 grid, the dense layer sees *where* in the image the features are relative to each other, which makes the shape much easier to read.

{M} Three remedies were tested: soft labels from the teacher (@ch-distillation), a five times larger class weight, and more optimisation on the 44k model. The first two fixed classification and cost localisation. The third worked.

::card regress

## The final model: more optimisation, same size {#sec-final-student}

`p4_s50` reached 0.931 on validation, 0.028 below the teacher. In Phase 3 the teacher had gained most from more updates, so the same package was tried on the student: 60 epochs and batch size 32.

::card p4_s50_long

**The selection rule**, fixed before Phase 4 in `phase4_report.py`: choose the smallest model with validation mean IoU ≥ 0.90 and within 0.010 of the best model, and accuracy ≥ 0.99. The best model is the teacher (0.9590). `p4_s50_long` reaches 0.9506 (difference 0.0084) with accuracy 0.999 and is the only model that meets all three conditions.

::code phase4_report.py:73-99 | The rule in code: eligible, then the smallest

::check A correction recorded during the project
`p4_s50` was first chosen for the long-training test with “the best model” read as the best *student* (0.936). The code, written before Phase 4, compares with the best model overall, the teacher. Under that reading no student was eligible before the test, and `p4_s50` was the Pareto choice: the smallest model with accuracy ≥ 0.99 and IoU ≥ 0.90. Both readings lead to the same test and the same final model. The correction is written into `shapevision/experiments.py` (lines 251–258) and `docs/PHASE_4_RESULTS.md`.
::end

## Parameters, arithmetic, memory and time {#sec-cost}

A model has several kinds of size, and they behave differently:

- **Parameters** decide the file size and the memory for the weights.
- **Multiply–accumulate operations (MACs)** decide most of the arithmetic. One MAC is one multiplication and one addition, so FLOPs ≈ 2 × MACs. For a convolution: output height × output width × output channels × input channels × kernel height × kernel width.
- **Latency** is the time for one image, measured on a real computer.

::eq eq-macs
\text{MACs}_{conv} = H_{out} W_{out} C_{out} \, C_{in} k^2 , \qquad \text{MACs}_{dense} = n_{in} n_{out}
::end

::example MACs of the baseline and the final model
- conv 1: 64 · 64 · 16 · 1 · 9 = 589,824
- conv 2: 32 · 32 · 32 · 16 · 9 = 4,718,592
- conv 3: 16 · 16 · 64 · 32 · 9 = 4,718,592 (together 10,027,008, the same in both models)
- baseline dense layer and heads: 4,096 · 128 + 128 · 3 + 128 · 4 = 525,184. Total **10,552,192**.
- final model: dense 256 · 80 = 20,480, heads 80 · 5 = 400, heat map 16 · 16 · 64 = 16,384, soft-argmax sums 2 · 256 = 512. Total **10,064,784**.
- Reduction: 4.6 %. The arithmetic hardly changed, because 95 % of it is in the trunk, which was kept.
::end

::fig fig-shares8 | ch8_shares.png | 15.6 | Compression removed weights, not arithmetic. | Stacked bars of parameters and MACs of baseline and final model

::fig fig-speed | ch8_speed.png | 15.6 | Measured latency (ONNX Runtime, one thread, Ryzen 5 7600X) against parameters and against MACs. | Scatter plots of latency against parameters and MACs

::table tab-cost | The cost of the main models (`outputs/phase4/phase4_benchmark.csv`; 1 KiB = 1,024 bytes) | widths=3.4,2.2,1.8,2.4,2.4,2.6,2.2 align=lrrrrrr
| Model | Parameters | MACs | ONNX file | Latency median | Throughput (batch 256) | Extra memory |
| baseline | 548,615 | 10.55 M | 2,146.5 KiB | 0.202 ms | 5,401 images/s | 10.6 MB |
| C | 548,422 | 10.57 M | 2,148.9 KiB | 0.217 ms | 5,027 images/s | 10.4 MB |
| teacher D | 596,918 | 38.88 M | 2,339.5 KiB | 0.616 ms | 1,659 images/s | 11.3 MB |
| **final model** | **44,326** | **10.06 M** | **179.9 KiB** | **0.148 ms** | **6,609 images/s** | **7.1 MB** |
| 7k student | 7,142 | 2.66 M | 34.6 KiB | 0.076 ms | 11,589 images/s | 6.6 MB |
::end

**Why do 92 % fewer parameters give only 27 % less time?** {M} The arithmetic fell by 4.6 % only. {P} The rest of the gain most likely comes from memory traffic: the baseline must read 2.1 MB of weights for each image, more than the 1 MB second-level cache of one core of this processor; the final model reads 0.18 MB. Only the narrow 7k and 6k trunks, with a quarter of the MACs, are clearly faster. For speed you must reduce arithmetic; for size and memory you must reduce parameters.

**How latency was measured** (`shapevision/deploy.py`, lines 148–168): one thread, batch of one image, 50 untimed warm-up calls, then 500 timed calls with a nanosecond clock; the median is reported because single calls can be delayed by the operating system.

::summary
- 95.6 % of the parameters were in the dense layer. Soft-argmax made it possible to pool its input from 8 × 8 to 2 × 2.
- 160 + 4,640 + 18,496 + 65 + 20,560 + 243 + 162 = 44,326 (−91.9 %).
- Students with global average pooling localise well but often fail to classify; a 2 × 2 grid keeps enough layout.
- The 44k student with 60 epochs and batch 32 reached 0.951 on validation and was selected by the rule.
- Parameters set size and memory; MACs set most of the time. The file shrank by 92 %, the time by 27 %.
::end
