# Soft-argmax: reading a position from a heat map {#ch-softargmax}

::goals
- Explain three ways to predict a position and their weaknesses.
- Calculate a soft-argmax and its gradient by hand.
- Read the implementation and explain the numbers 1.5, 5.5, …, 61.5.
- Say why this small change made a model with 92 % fewer parameters possible.
::end

## Three ways to say “here it is”

**Way 1: coordinate regression with a dense layer.** The baseline flattens the last feature map and lets a dense layer calculate x and y. It works, but the layer must learn each position separately, and it needs 524,416 parameters (@sec-dense).

**Way 2: a heat map and *argmax*.** The network marks each cell of a map with a score: “how much does this place look like the object?” The position is the cell with the highest score. This is natural for a convolutional network, because convolutions produce such maps at no extra cost and find the object equally well everywhere. But argmax has two faults. It returns only whole cells: with 16 cells on 64 pixels, the steps are 4 pixels wide, and an error of 2 pixels is normal. And it has no useful gradient: a tiny change of a score does not move the maximum, so the slope is zero almost everywhere and the network cannot learn from it.

**Way 3: *soft-argmax*.** Keep the heat map, but replace “the best cell” by “the average position, weighted by the scores” [@levine2016, @nibali2018]. The result is a real number between the cells, and it changes smoothly with every score.

## The calculation, step by step {#sec-sa-maths}

Let $z_i$ be the score of cell *i* and $x_i$, $y_i$ the position of its centre.

**Step 1: scores to weights.** Softmax makes all weights positive with the sum 1:

::eq eq-sa-softmax
p_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}
::end

Now the map is a *spatial probability distribution*: $p_i$ says how likely the object is at cell *i*.

**Step 2: expected position.** Multiply each position by its weight and add:

::eq eq-sa
\hat x = \sum_i p_i \, x_i , \qquad \hat y = \sum_i p_i \, y_i
::end

This is the centre of mass of the weights, as in mechanics.

::fig fig-sa3 | ch7_softmax3.png | 15.2 | A complete soft-argmax on a 3 × 3 map. | Scores, softmax weights, weighted positions and the result for a three by three heat map

::example Every step for the 3 × 3 map
The columns have the positions x = 0, 1, 2, the rows y = 0, 1, 2.

1. Exponentials: e⁰ = 1.000, e¹ = 2.718, e² = 7.389, e³ = 20.086.
2. Sum: 4 · 1.000 + 3 · 2.718 + 7.389 + 20.086 = **39.629**.
3. Weights: 1.000 / 39.629 = 0.025 (four corners), 2.718 / 39.629 = 0.069 (three cells), 7.389 / 39.629 = 0.186, 20.086 / 39.629 = 0.507. Sum: 1.
4. Weight of each column: left 0.025 + 0.069 + 0.025 = 0.119; middle 0.069 + 0.507 + 0.069 = 0.644; right 0.025 + 0.186 + 0.025 = 0.237.
5. x̂ = 0 · 0.119 + 1 · 0.644 + 2 · 0.237 = **1.118**.
6. The rows are symmetrical, so ŷ = **1.000**.

Argmax would return (1, 1). Soft-argmax notices that the right neighbour has more weight than the left one and moves 0.118 cells to the right. With cells of 4 pixels, that is 0.47 pixels.
::end

**What do large scores do?** If all scores are multiplied by 10, the softmax becomes almost 1 for the best cell and soft-argmax becomes argmax. If all scores are equal, every cell has the same weight and the answer is the middle of the map. The network learns by itself how sharp its maps should be.

## Why it can be trained: the gradient {#sec-sa-gradient}

The derivative of the predicted position with respect to one score is short and easy to read:

::eq eq-sa-grad
\frac{\partial \hat x}{\partial z_i} = p_i \, (x_i - \hat x)
::end

In words: raising the score of a cell pulls the result towards that cell. The pull is strong if the cell is far from the present result and already has weight. For cells on the right it is positive, on the left negative.

::fig fig-sa-grad | ch7_gradient.png | 15.0 | The gradient for the 3 × 3 example and the effect of one step in the direction “more to the right”. | Gradient of the x position for each score, scores after one step, new weights

If the true position is further right, backpropagation gives the cells on the right a higher score in the next step. The error signal then flows through the 1 × 1 convolution into the feature maps. So the network learns *where to look* from nothing but box labels. Nobody ever tells it what the heat map should look like.

## From 3 × 3 to the real 16 × 16 map {#sec-sa-real}

::fig fig-sa-head | ch7_head.png | 16.4 | The two branches of the final model. The upper one finds the place, the lower one the class and the size. | Data flow of the soft-argmax head and the dense branch

The heat map is computed from the last block *before* its pooling, where the map still has 16 × 16 cells. Each cell covers 4 × 4 pixels.

**The 1 × 1 convolution** has a kernel of one cell. It looks at the 64 channel values of a cell and forms one weighted sum: 64 weights + 1 bias = 65 parameters. It is the same small neuron applied to all 256 cells.

**Cell centres.** Cell 0 covers the pixels 0, 1, 2 and 3. Their middle is 1.5. The next cells have the centres 5.5, 9.5, …, 61.5:

::eq eq-centres
x_k = \frac{(k + 0.5) \cdot 4 - 0.5}{64} , \qquad k = 0, 1, \dots, 15
::end

The −0.5 is needed because `shapes.py` puts the centre of pixel *i* at the position *i*, not at *i* + 0.5. Without it every prediction would start with a shift of half a pixel, which the network would have to compensate.

::code shapevision/models.py:82-87 | Creating the head. `register_buffer` stores numbers that belong to the model but are not trained

::code shapevision/models.py:107-110 | Using the head: scores, softmax over all 256 cells, two weighted sums

Line by line: `self.heat(pre_pool)` gives the score map (N, 1, 16, 16). `torch.flatten(…, 1)` makes a list of 256 scores per image, `torch.softmax(…, 1)` the weights *p*. `(p * self.grid_x).sum(1)` is @eq-sa. `size = out` takes width and height from the dense branch with its sigmoid.

::fig fig-sa-grid | ch7_grid.png | 16.6 | The head on a generated picture (final model). Left: cells and their centres. Middle: learned scores, up to about +10 on the object and about −11 elsewhere. Right: the weights. Seven cells carry more than 2 % each; the largest has 32 %. | Grid of cells, score map and weight map for one image

The true centre is x = 28.46; the model answers 28.49. No single cell centre is that close (25.5 and 29.5 are the neighbours).

## What the heat maps look like

::fig fig-sa-examples | ch7_examples.png | 17.0 | Six generated pictures, the final model's boxes and its weight maps. | Scenes with predicted boxes and their heat maps

Two observations. {M} Small objects give sharp maps, large squares give broad ones: the weight covers the whole object, so that the centre of mass is the centre of the square. {M} For triangles the largest weights lie in the upper half. {P} This is a learned correction: the visible area of a triangle has its centre of mass below the box centre (by s/6). To hit the box centre, the network must put more weight on the upper part.

::fig fig-subpixel | ch7_subpixel.png | 14.8 | A demonstration made for this guide: one circle is moved in steps of a quarter pixel. Argmax jumps by whole cells. Soft-argmax follows the motion. | Predicted against true position for argmax and soft-argmax, and errors of two models

{M} In this demonstration the mean error of the final model is 0.04 px, of the baseline 0.38 px, and of plain argmax on the same heat map 1.8 px. It is one scene, not a benchmark.

## The proof: remove it {#sec-ablation}

How much depends on this head? Phase 4 tested it in the model where it matters most, the student with 26k parameters. There the feature map is averaged to a single value per channel, so the dense layer receives no position at all.

::fig fig-ablation | ch7_ablation.png | 16.6 | The same small network with and without soft-argmax. Without it, the boxes (red) stay near the middle of the image. | Bar chart of IoU for three variants and three example images

::table tab-ablation | Soft-argmax in three situations (validation mean IoU) | widths=5.6,2.8,2.8,2.6,3.2 align=lcccc
| Network | With | Without | Difference | Evidence |
| baseline, 6 epochs | {{vm:p2_softargmax}} | {{vm:p2_baseline}} | +0.046 | Phase 2 |
| R, 30 epochs | {{vm:p3_sa}} | {{vm:p2_epochs30}} | +0.037 | stage A (same seeds) |
| C (large dense layer, GIoU) | {{vm:p3_comb}} | {{vm:p3_loo_sa}} | +0.001 | stage B, not significant |
| **student 26k (pooled features)** | **{{vm:p4_s25}}** | **{{vm:p4_s25_regress}}** | **+0.603** | Phase 4 ablation |
::end

This table contains the main insight of the project. In the large network C, soft-argmax adds almost nothing, because the huge dense layer can learn the positions too. Its value is that it makes the dense layer *unnecessary* for the position. With it, 92 % of the parameters can go. Without it, the same cut destroys the model.

::key Why soft-argmax made the compression possible
The centre needs only 65 parameters instead of hundreds of thousands. The dense part must answer only “what?” and “how large?”, and for that it does not need to know where the object is.
::end

::summary
- Argmax on a heat map gives whole cells and no gradient. Soft-argmax gives a weighted average: sub-pixel and trainable.
- Recipe: 1 × 1 convolution → softmax over all cells → sum of weight × cell centre.
- Gradient: p · (x − x̂). Cells pull the result towards themselves.
- The cell centres in pixels are 1.5, 5.5, …, 61.5, because pixel centres lie on whole numbers.
- In C it is worth 0.001, in the 26k student 0.603.
::end
