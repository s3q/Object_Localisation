# The baseline network, line by line {#ch-baseline}

::goals
- Understand every line of the model in `baseline.py`: syntax, purpose, mathematics and tensor shapes.
- Calculate a convolution, a pooling step, both losses and one Adam update by hand.
- Count the 548,615 parameters yourself and see why one layer holds 95.6 % of them.
::end

The complete file has 57 lines. This chapter covers the imports, the data, the network and the mathematics of one learning step (lines 15 to 37 and 44 to 45). The training loop and the metrics (lines 38 to 57) follow in @ch-training.

## Lines 15 to 22: imports and data {#sec-imports}

::code baseline.py:15-22

::table tab-imports | Lines 15 to 22 explained | widths=1.5,8.2,7.3 align=lll
| Line | What it does and why | If you change it |
| 15 | `json` writes the results file, `os` creates folders, `time` measures the training time | without them lines 19, 39, 53 and 56 fail |
| 16 | `numpy` for tables, `torch` for tensors and gradients, `torch.nn` (as `nn`) for layers, `torch.nn.functional` (as `F`) for losses, `matplotlib.pyplot` for the curve | `F.cross_entropy` and `nn.Conv2d` need exactly these short names |
| 17 | loads the generator and the IoU function from `shapes.py` in the same folder | start the script from the project folder, otherwise Python does not find the file |
| 19 | creates the folder `outputs`; `exist_ok=True` means “no error if it exists” | without the folder, saving the plot fails at the end |
| 20 | sets the training seed: first weights and image order become repeatable | another number gives another, equally valid training (IoU 0.806 to 0.845, @sec-seeds) |
| 21 | makes 6,000 training images; `map(torch.tensor, …)` converts each of the three NumPy arrays into a tensor | fewer images: more over-fitting |
| 22 | makes the 1,000 test images; they stay NumPy arrays because the metrics use NumPy | never train on them |
::end

After line 22: `Xtr` has the shape (6000, 1, 64, 64), `ytr` (6000,), `Btr` (6000, 4).

## Lines 24 to 35: the class `Localiser` {#sec-class}

::code baseline.py:24-35

::fig fig-arch | ch3_arch.png | 16.6 | The baseline. The picture gets smaller, the number of feature channels grows, then one large dense layer connects everything with everything. | Architecture of the baseline with tensor shapes and parameter counts

**`class Localiser(nn.Module)`.** A class is a construction plan. `nn.Module` is PyTorch's basic plan for networks. Because `Localiser` inherits from it, PyTorch finds all weights automatically, can move them to a GPU, save them and switch between training and evaluation.

**`__init__`** runs once, when `Localiser()` is called. It creates the layers with their first random weights. `super().__init__()` starts the part inherited from `nn.Module`. Without it, the first `self.… = nn.…` stops with an error, because PyTorch has no list in which to register the layer.

**`nn.Sequential`** is a chain: the output of each layer is the input of the next. The order in the code is the order of calculation.

**`forward`** describes the calculation for one batch. It is called when you write `model(x)`. It returns two results, separated by a comma: the class scores and the box.

**The first weights** are random numbers of a suitable size. PyTorch draws them uniformly from a small interval that depends on the number of inputs of the layer, a variant of the method of He et al. [@he2015]. If all weights started at zero, all filters would receive the same gradient and stay identical forever.

## Convolution: `nn.Conv2d(1, 16, 3, padding=1)` {#sec-conv}

A *convolution* slides a small window of weights, the *kernel*, over the image. At every position it multiplies the nine numbers under the window by the nine weights, adds the products and the bias, and writes one result. The same weights are used everywhere. So a kernel that detects a vertical edge finds it at the top left as well as at the bottom right. This property is called *translation equivariance*: if the object moves, the response moves with it [@lecun1998].

::eq eq-conv
z_{k}(r, c) = b_k + \sum_{i=1}^{C_{in}} \sum_{u=-1}^{1} \sum_{v=-1}^{1} W_{k,i}(u, v) \; x_i(r+u, \, c+v)
::end
::where
$x_i$ : input channel *i*
$W_{k,i}$ : the 3 × 3 kernel of filter *k* for this channel
$b_k$ : the bias of filter *k*
$C_{in}$ : the number of input channels
$r, c$ : row and column
::end

The arguments are: 1 input channel (grey), 16 filters, kernel size 3 × 3, and `padding=1`, which surrounds the image with one ring of zeros. The *stride*, the step width of the window, is 1 by default. The output size follows from

::eq eq-size
n_{out} = \left\lfloor \frac{n_{in} + 2p - k}{s} \right\rfloor + 1
::end
::where
$n_{in}$ : the input height or width
$p$ : the padding
$k$ : the kernel size
$s$ : the stride
::end

With n = 64, p = 1, k = 3, s = 1: (64 + 2 − 3) / 1 + 1 = 64. The size is kept. Without padding it would shrink to 62 and the border pixels would be used less often.

::fig fig-conv | ch3_conv.png | 17.0 | A 3 × 3 kernel for vertical edges on a 6 × 6 patch (no padding), followed by ReLU and max-pooling. All numbers were computed, not invented. The red window gives the red result. | Numerical example of convolution, ReLU and max-pooling

::example One result by hand (red window in the figure)
The kernel subtracts the left column from the right column of the window:

(0.8 + 0.9 + 0.8) − (0.2 + 0.1 + 0.1) = 2.5 − 0.4 = **2.1**

The middle column is multiplied by 0. Where the window lies completely on a dark or a bright area, left and right cancel and the result is about 0. Only the edge gives a large value. During training the network finds its own kernels; nobody types them in.
::end

**Parameters of this layer.** 16 filters × 1 channel × 9 weights + 16 biases = **160**. A dense layer from 4,096 pixels to 16 × 4,096 outputs would need 268 million weights. Sharing the weights over all positions is the reason why convolutions are so economical.

## ReLU and max-pooling {#sec-relu}

**`nn.ReLU()`** replaces negative numbers by 0 and keeps positive ones: max(0, z). The shape does not change and there are no parameters. It is the bend that makes deep networks useful (@sec-neuron). For positive inputs its slope is 1, so gradients pass without shrinking. For negative inputs the slope is 0: that value has no influence on this step.

**`nn.MaxPool2d(2)`** takes the largest value of every 2 × 2 block. Height and width are halved, the number of channels stays. In @fig-conv the orange block [0.0, 2.1; 0.0, 2.2] becomes 2.2. Pooling reduces the arithmetic of the following layers by a factor of four and makes the result a little less sensitive to small shifts. It also throws information away: after pooling we know that an edge was in this block, but not in which of the four pixels. For a task that needs sub-pixel precision this matters.

The block *convolution, ReLU, pooling* is repeated three times with 16, 32 and 64 filters. While the map shrinks from 64 × 64 to 8 × 8, each number sees a larger part of the image. This part is the *receptive field*:

::fig fig-receptive | ch3_receptive.png | 14.8 | Receptive fields. Left: 3, 8, 18 and 22 pixels, drawn on the largest object. Right: growth from layer to layer. A pooling step doubles the effect of all later layers. | Receptive field sizes on an image and as a curve per layer

A number in the last map sees 22 × 22 pixels. The largest objects have 26 pixels, so no single number sees such an object completely. The next layer has to combine them.

## Flatten and the dense layer {#sec-dense}

`nn.Flatten()` writes the 64 maps of 8 × 8 numbers into one long list of 64 · 8 · 8 = 4,096 numbers. Nothing is computed.

`nn.Linear(64*8*8, 128)` is a *dense* layer: each of its 128 neurons is connected with all 4,096 inputs.

::eq eq-dense
h = \mathrm{ReLU}(W f + b)
::end
::where
$f$ : the list of 4,096 features
$W$ : a table of 128 × 4,096 weights
$b$ : 128 biases
$h$ : the 128 shared features
::end

Its parameters: 4,096 · 128 + 128 = **524,416**. That is 95.6 % of the whole network.

::fig fig-shares | ch3_shares.png | 15.6 | Parameters and arithmetic are in different places: the dense layer stores almost all weights, the convolutions do almost all multiplications. | Bar charts of parameters and multiply–accumulates per layer

**Why is it so large, and why does that matter?** The position of a feature is encoded by its place in the list. A feature “bright corner” at map position (2, 5) and the same feature at (6, 1) arrive on different inputs with different weights. To output *where* the object is, the layer must learn a separate pattern for every position. This is inefficient: the knowledge “this is a corner” is shared by the convolutions, the knowledge “here is x = 40” is not. The observation that 95.6 % of the parameters do this job is the starting point of the compression in @ch-compression. Removing or shrinking this layer without a substitute destroys localisation (@sec-ablation).

## Two heads, softmax and sigmoid {#sec-heads}

Lines 32 and 33 create two small dense layers on the same 128 features: `self.cls` with 3 outputs and `self.box` with 4 outputs. Two tasks share one body. This is *multi-task learning*: edges and corners are useful for both tasks, and the shared part is computed once.

**Class scores.** `self.cls(h)` returns three real numbers, the *logits*. They may be negative or larger than 1. *Softmax* turns them into probabilities that add up to 1:

::eq eq-softmax
p_i = \frac{e^{z_i}}{e^{z_0} + e^{z_1} + e^{z_2}}
::end

The model returns the logits, not the probabilities, because `F.cross_entropy` applies the softmax itself in a numerically safe way. Adding a softmax in `forward` is a classic mistake: the loss would apply it twice and learning would slow down.

**Box values.** `torch.sigmoid` presses every number into the range 0 to 1:

::eq eq-sigmoid
\sigma(z) = \frac{1}{1 + e^{-z}}
::end

This is exactly the range of the labels. {M} At the start all raw outputs are close to 0 (mean 0.017, SD 0.086), so the first guess is a box of about half the image in the middle. Width and height can never become negative, for which the IoU formula would fail.

## All tensor shapes and the parameter count {#sec-shapes-table}

::table tab-shapes | One batch of 64 images on its way through the network. Verified by `inspect_model.py`. | widths=4.6,3.9,4.7,2.3,2.1 align=llllr size=8.6
| Layer | Output shape | Calculation of the parameters | Values per image | Parameters |
| input | 64 × 1 × 64 × 64 | | 4,096 | 0 |
| conv 1 (1 → 16) + ReLU | 64 × 16 × 64 × 64 | 16 · (1 · 3 · 3) + 16 | 65,536 | 160 |
| max-pool | 64 × 16 × 32 × 32 | | 16,384 | 0 |
| conv 2 (16 → 32) + ReLU | 64 × 32 × 32 × 32 | 32 · (16 · 3 · 3) + 32 | 32,768 | 4,640 |
| max-pool | 64 × 32 × 16 × 16 | | 8,192 | 0 |
| conv 3 (32 → 64) + ReLU | 64 × 64 × 16 × 16 | 64 · (32 · 3 · 3) + 64 | 16,384 | 18,496 |
| max-pool | 64 × 64 × 8 × 8 | | 4,096 | 0 |
| flatten | 64 × 4096 | | 4,096 | 0 |
| dense + ReLU | 64 × 128 | 4,096 · 128 + 128 | 128 | 524,416 |
| class head | 64 × 3 | 128 · 3 + 3 | 3 | 387 |
| box head + sigmoid | 64 × 4 | 128 · 4 + 4 | 4 | 516 |
| **total** | | | | **548,615** |
::end

::key The rule for counting
Convolution: filters × (input channels × kernel height × kernel width) + one bias per filter. Dense layer: inputs × outputs + one bias per output. ReLU, pooling, flatten, sigmoid and softmax have no parameters.
::end

## The loss: what does “wrong” mean? {#sec-loss}

::code baseline.py:44-45

Line 44 adds two losses, because the network makes two kinds of predictions.

**Cross-entropy for the class.** It looks only at the probability of the correct class *t*:

::eq eq-ce
\mathrm{CE} = -\ln p_t
::end

If the network is sure and right (p = 1), the loss is 0. If it gives the correct class only 10 %, the loss is 2.3. Guessing gives ln 3 = 1.099. {M} At the first step of the baseline the measured value is 1.090: the network starts by guessing.

**Smooth-L1 for the box** [@girshick2015]. For one coordinate with the error *e*:

::eq eq-smoothl1
\ell(e) = \begin{cases} \frac{e^2}{2\beta} & \text{if } |e| < \beta \\ |e| - \frac{\beta}{2} & \text{otherwise} \end{cases}
::end
::where
$e$ : prediction − label, as a fraction of the image
$\beta$ : the change-over point, here 0.05 = 3.2 pixels
::end

Near zero it is a parabola, so the steps become small when the box is almost right. Far away it is a straight line, so one very bad box cannot dominate the batch. PyTorch averages over the four coordinates and all images. The factor 5 was chosen by hand by the author of the baseline; Phase 2 tests other values.

::example Both losses for one image
**Class.** Logits (2.0, 0.5, −1.0), correct class 0. Exponentials: 7.389, 1.649, 0.368; sum 9.406. Probabilities: 0.786, 0.175, 0.039. CE = −ln 0.786 = **0.241**.

**Box.** Label (0.50, 0.50, 0.25, 0.25), prediction (0.52, 0.49, 0.27, 0.23). Errors: 0.02, −0.01, 0.02, −0.02, all smaller than β. Losses e² / 0.1: 0.0040, 0.0010, 0.0040, 0.0040. Mean **0.00325**, times 5 = 0.01625.

**Total** = 0.2413 + 0.0163 = **0.2576**. The box is only 0.6 to 1.3 pixels wrong per coordinate, yet its IoU is just 0.795 (@sec-iou).
::end

## Backward pass and Adam: one weight update {#sec-adam}

Line 45 contains three steps, separated by semicolons:

1. `opt.zero_grad()` deletes the gradients of the previous batch. PyTorch *adds* new gradients to old ones. Without this call, every step would use a growing sum of old directions.
2. `loss.backward()` computes ∂L/∂w for all 548,615 parameters (backpropagation).
3. `opt.step()` changes all parameters.

::fig fig-graph | ch3_graph.png | 16.4 | Forward and backward pass with the measured values of the first training step (`outputs/model/model_inspection.json`). The shared body receives gradients from both losses; the weighted box loss is 6.7 times stronger. | Computation graph with two heads, losses and gradient norms

For cross-entropy the first gradient is especially simple: ∂CE/∂z equals *probability minus truth*. In the example above: (0.786 − 1, 0.175, 0.039) = (−0.214, 0.175, 0.039). So the score of the correct class must rise and the others must fall.

Line 37 chooses **Adam** [@kingma2015] with the learning rate 0.001. Adam keeps two running averages for every parameter: of the gradient (*m*) and of its square (*v*).

::eq eq-adam
m \leftarrow 0.9\,m + 0.1\,g , \qquad v \leftarrow 0.999\,v + 0.001\,g^2 , \qquad w \leftarrow w - \eta \, \frac{\hat m}{\sqrt{\hat v} + 10^{-8}}
::end
::where
$g$ : the gradient of this step
$\hat m = m / (1 - 0.9^{k})$ : the corrected average after *k* steps
$\hat v = v / (1 - 0.999^{k})$ : the corrected square
$\eta$ : the learning rate
::end

::example Two Adam steps for the bias of the class “circle”
**Step 1.** g = −0.2144. Then m = −0.02144 and v = 0.00004597. The corrections divide by 0.1 and 0.001: m̂ = −0.2144, v̂ = 0.04597, √v̂ = 0.2144. The step is −0.001 · (−0.2144 / 0.2144) = **+0.001**. The first step of Adam always has the size of the learning rate, whatever the gradient is.

**Step 2.** Suppose the next gradient is −0.1. Then m = 0.9 · (−0.02144) + 0.1 · (−0.1) = −0.02930, m̂ = −0.02930 / 0.19 = −0.1542; v = 0.999 · 0.00004597 + 0.001 · 0.01 = 0.00005592, v̂ = 0.00005592 / 0.001999 = 0.02797, √v̂ = 0.1673. Step: 0.001 · 0.1542 / 0.1673 = **+0.00092**.

Plain gradient descent with the same rate would have moved the bias by only 0.0002144 and 0.0001.
::end

Because every parameter is divided by the size of its own gradients, all parameters move at a similar speed. This has a consequence that returns in @ch-distillation: multiplying one loss by a factor does not simply make its steps larger. In shared weights it changes the *mixture* of the two tasks.

## What happens if you remove or change a part?

::table tab-ifs | Consequences of changes. “Tested” refers to an experiment of this project. | widths=5.0,9.2,2.8 align=lll
| Change | Consequence | Evidence |
| remove the ReLU layers | the whole network becomes one linear function | theory |
| remove `padding=1` | maps become 62, 29 and 12 pixels wide; `64*8*8` no longer fits and line 35 stops with a shape error | arithmetic |
| remove the pooling layers | the dense layer would need 64 · 64 · 64 · 128 = 33.6 million weights | arithmetic |
| remove the sigmoid | boxes outside the image and negative sizes become possible | `inspect_model.py` |
| softmax in `forward` | it is applied twice; gradients become small | theory |
| two convolutions per block | + 0.019 mean IoU inside C for 3.7 times the arithmetic | tested, @ch-phase3 |
| BatchNorm after each convolution | unstable validation, IoU 0.65 instead of 0.81 | tested, @ch-phase2 |
| box weight 1 instead of 5 | IoU 0.75 instead of 0.81 | tested, @ch-phase2 |
| average-pool the 8 × 8 map to one value per channel | localisation collapses to 0.31, unless the centre comes from a heat map | tested, @sec-ablation |
::end

## What the trained network sees

::fig fig-maps | ch3_maps.png | 16.8 | Learned kernels and feature maps of the trained baseline (full-data run, seed 0) for a generated picture. Some maps react to edges, some to the bright area, some to the background, and some hardly at all. | Kernels of the first convolution and feature maps of three blocks

The first layer contains edge and brightness detectors. In the third block, most maps show one bright spot at the place of the triangle. The network has learned to ignore noise and the faint clutter. The spot already contains the position. But it is a coarse 16 × 16 map, and after the last pooling only 8 × 8. The dense layer must reconstruct a position with sub-pixel precision from it. @ch-softargmax shows a better way to read it.

::summary
- Three blocks of convolution, ReLU and max-pooling turn 1 × 64 × 64 into 64 × 8 × 8. A dense layer makes 128 shared features, and two heads produce 3 scores and 4 box values.
- The count 160 + 4,640 + 18,496 + 524,416 + 387 + 516 = 548,615 follows from two simple rules.
- The dense layer holds 95.6 % of the parameters but does 5 % of the arithmetic. It is large because it learns every position separately.
- Cross-entropy punishes a low probability of the true class; smooth-L1 is quadratic for small and linear for large errors.
- Adam gives every parameter a step of similar size.
::end
