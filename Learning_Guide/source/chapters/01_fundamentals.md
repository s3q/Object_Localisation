# Machine-learning fundamentals, explained with this project {#ch-fundamentals}

::goals
- What “learning from examples” means, and which kind of learning this project uses.
- Neurons, weights, biases, features and tensors, with numbers.
- How a loss, a gradient and a learning rate turn mistakes into better weights.
- Why the images are divided into training, validation and test sets, and why every training is repeated with several seeds.
::end

## The task: name one object and say where it is {#sec-task}

A computer sees an image as a table of numbers. In this project the table has 64 rows and 64 columns. A bright pixel is a large number, a dark pixel a small one. The network receives 4,096 numbers and must return seven: three scores (circle, square, triangle) and four box values (centre x, centre y, width, height).

::fig fig-tasks | ch1_tasks.png | 15.2 | Three related tasks. This project solves the second one: exactly one object per image, one class, one box. The right image was composed for this figure. | Three panels: classification gives a name, localisation a name and one box, detection several boxes

*Classification* answers “what is it?” with a name. *Localisation* adds “where is it?” for one object. *Detection* finds any number of objects, so it must also decide how many there are. Classification produces a category. The box is a *regression*: the answers are real numbers, and 0.50 is closer to 0.51 than to 0.80. This difference decides which loss function fits which output (@sec-loss).

## Artificial intelligence, machine learning, deep learning

*Artificial intelligence* is any program that performs a task which seems to need intelligence. *Machine learning* is the part of it in which the program is not written by hand but fitted to examples. *Deep learning* is the part of machine learning that uses neural networks with several layers [@goodfellow2016].

The project contains a good example of the difference. A hand-written rule can also find the object: mark every pixel brighter than 0.50, keep the largest bright region and draw its box. {M} On the validation images this rule reaches a mean IoU of 0.933 (`outputs/phase2/phase2_summary.json`). It is artificial intelligence without learning, apart from the threshold, which was chosen on 1,000 training images. The network starts with no rule at all, sees 6,000 examples with their correct answers, and has to discover what matters. The baseline reaches only 0.807 on the same images, the final model 0.951. So learning is not automatically better than a rule; it has to be done well.

Learning from examples with known answers is called *supervised learning*. One example consists of three parts:

::table tab-xyb | One training example (image 5 of the training set) | widths=1.6,3.6,11.8 align=lll
| Symbol | Shape and type | Content |
| $X$ | 1 × 64 × 64, 32-bit floats | the image: one grey channel, values from 0 to 1.2 |
| $y$ | one integer | the class: 1 = square (0 = circle, 2 = triangle) |
| $B$ | four 32-bit floats | the box as fractions of the image: (0.7221, 0.4110, 0.3570, 0.3570) |
::end

## Neurons, weights, biases and features {#sec-neuron}

A *neuron* multiplies every input by a *weight*, adds the products and a *bias*, and passes the sum through a simple bend, the *activation function*.

::eq eq-neuron
z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b , \qquad a = \max(0, z)
::end
::where
$x_i$ : an input
$w_i$ : its weight
$b$ : the bias
$z$ : the weighted sum
$a$ : the output after the activation ReLU
::end

::fig fig-neuron | ch1_neuron.png | 14.5 | One neuron with three inputs. A large positive weight says “this input supports my feature”, a negative weight says “it speaks against it”. The bias shifts the threshold. | Diagram of a neuron: weighted sum of three inputs plus bias, then ReLU

Weights and biases together are the *parameters*. They are the only thing that changes during learning. The baseline has 548,615 of them, the final model 44,326. The output of a neuron is called a *feature*: a number that says how strongly some pattern is present. Neurons of the first layer react to simple patterns such as edges, later ones to corners and whole shapes. A *neural network* is many neurons arranged in layers, where the features of one layer are the inputs of the next. Computing the output from the input, layer after layer, is the *forward pass*.

Why the bend? Without it, two layers would be no better than one: a weighted sum of weighted sums is again a weighted sum. The activation makes the network able to represent curved relationships.

A *tensor* is a table of numbers with any number of dimensions. All data in PyTorch are tensors [@paszke2019]:

::table tab-tensors | Tensors of this project | widths=4.2,4.6,8.2 align=lll
| Tensor | Shape | How to read it |
| one image | 1 × 64 × 64 | channels × rows × columns |
| one batch of images | 64 × 1 × 64 × 64 | 64 images processed together |
| weights of the first convolution | 16 × 1 × 3 × 3 | 16 filters, 1 input channel, 3 × 3 weights each |
| weights of the dense layer | 128 × 4096 | 128 neurons with 4,096 weights each |
| class scores of a batch | 64 × 3 | one row per image, one column per class |
::end

## Loss, gradient and learning {#sec-learning}

The *loss* is one number that says how wrong the network is on a batch of examples. Learning means changing the parameters so that this number falls. The *gradient* tells how. For every parameter it contains the slope of the loss: positive if the loss grows when the parameter grows. So we move each parameter a small step *against* its slope. This is *gradient descent*:

::eq eq-gd
w_{\text{new}} = w_{\text{old}} - \eta \, \frac{\partial L}{\partial w}
::end
::where
$L$ : the loss
$\eta$ (eta) : the learning rate, the size of the step
::end

::example One weight learns
The model is $\hat y = w x$. We have one example: input $x = 2$, correct answer 1. The weight starts at $w = 0.3$ and the learning rate is 0.1.

1. Forward: $\hat y = 0.3 \cdot 2 = 0.6$. Loss: $L = (0.6 - 1)^2 = 0.16$.
2. Gradient by the chain rule: $\partial L / \partial w = 2 (\hat y - 1) \cdot x = 2 \cdot (-0.4) \cdot 2 = -1.6$. The slope is negative, so a larger weight lowers the loss.
3. Step: $w = 0.3 - 0.1 \cdot (-1.6) = 0.46$.
4. Check: $\hat y = 0.92$, $L = 0.0064$. The loss fell from 0.16 to 0.0064 in one step.
::end

The learning rate is the most important setting of all. @fig-descent shows why. The project uses 0.001 with the optimiser Adam (@sec-adam).

::fig fig-descent | ch1_descent.png | 15.6 | Gradient descent on a simple loss with its minimum at w = 3. Small steps are safe but slow, large steps jump over the minimum and can climb out of the valley. | Three curves with steps of gradient descent for small, suitable and large learning rates

With more than 500,000 parameters nobody derives the gradient by hand. *Backpropagation* computes all slopes in one backward sweep through the network: it starts at the loss and applies the chain rule layer by layer, reusing the results of the layer above [@rumelhart1986]. In PyTorch this is the single call `loss.backward()`. An *optimiser* then decides how the gradients become steps. The simplest one uses @eq-gd directly; Adam adds a memory of past gradients.

## Epochs, iterations and batches

Computing the gradient on all 6,000 images for every step would be slow. Instead, the images are shuffled and cut into *batches* of 64. One step on one batch is an *iteration* or *update*. One pass through all images is an *epoch*.

::eq eq-updates
\text{updates} = \text{epochs} \times \left\lceil \frac{\text{images}}{\text{batch size}} \right\rceil
::end

::table tab-updates | Updates in this project. The last batch of an epoch is smaller when the division leaves a remainder. | widths=5.4,2.3,1.9,2.6,2.2,2.6 align=lccccc
| Training | Images | Batch | Batches per epoch | Epochs | Updates |
| `baseline.py` | 6,000 | 64 | 94 (last: 48 images) | 6 | 564 |
| controlled baseline, development | 5,000 | 64 | 79 (last: 8 images) | 6 | 474 |
| R and C, development | 5,000 | 64 | 79 | 30 | 2,370 |
| D and the final model, development | 5,000 | 32 | 157 | 60 | 9,420 |
| D and the final model, all data | 6,000 | 32 | 188 | 60 | 11,280 |
::end

Every epoch shows the *same* images again, in a new order. Sixty epochs are not 360,000 different images (@ch-history).

## Training, validation and test sets {#sec-sets}

A network can memorise its training images. Then it looks perfect there and fails on new ones. This is *over-fitting*. The opposite, *under-fitting*, means that the network is wrong even on its training images, because it is too weak or was not trained long enough. To see the difference, we need images that were not used for training:

- The **training set** changes the weights.
- The **validation set** compares ideas: more epochs or not, this loss or that one. It never changes the weights, but we choose with it, so its scores become slightly optimistic.
- The **test set** is opened once at the very end. It answers the only question that matters: how well does the chosen model work on images that influenced nothing?

::fig fig-fitting | ch1_fitting.png | 15.2 | Measured training and validation error of the 30-epoch baseline. Left: both fall, and after about 10 epochs validation stays higher. Right: the gap is small and stable, so over-fitting is mild here. The peak at epoch 10 comes from one seed. | Training and validation box error over 30 epochs and the gap between them

{M} In Phase 1 the baseline was clearly under-trained: for all ten seeds the best of the six epochs was the fifth or the sixth. {M} With 30 epochs a small gap appears (validation error 0.0012, training error 0.0007 at the end).

Two more words for the same idea. *Bias* is the error that remains because the model is too simple or too little trained. *Variance* is the part that changes when the training is repeated with other random numbers or other data. A large network usually has low bias and higher variance.

## Random numbers, seeds and honest comparisons {#sec-seeds}

Training starts from random weights and visits the images in random order. A computer produces “random” numbers from a start value, the *seed*. The same seed gives the same numbers. Two kinds of seeds must be kept apart:

- The **data seed** creates the pictures. It is 0 for the training set and 1 for the test set, and it never changes.
- The **training seed** (0, 1, 2 …) sets the first weights and the order of the images.

::fig fig-seeds | ch1_seeds.png | 15.2 | Ten trainings of the unchanged baseline that differ only in the training seed. Band: mean ± SD. One lucky or unlucky seed changes the share of strict hits by up to 10 percentage points. | Dot plots of mean IoU and of the share of boxes above 0.75 for ten seeds

{M} Mean IoU varies from 0.806 to 0.845 although code and data are identical. An “improvement” of 0.01 in a single run therefore means nothing. This is the reason for the most important working rule of the project: **every configuration is trained with several seeds, and a change is accepted only if it is clearly larger than the noise** (@sec-rule).

With the same seed, the same program versions and the same computer, the result repeats exactly: {M} two runs of `baseline.py` gave identical metrics. On another processor or PyTorch version the last digits differ, because floating-point sums are added in another order [@torchrandom].

::summary
- The network maps 4,096 pixel values to three class scores and four box values. Learning from labelled examples is supervised learning.
- Parameters are weights and biases. The forward pass computes outputs, the loss measures the error, backpropagation computes the slopes, and the optimiser moves the parameters.
- Training images change weights, validation images choose between ideas, test images judge once at the end.
- One training is one sample of a random process. Compare averages over seeds, with their spread.
::end
