# The data set: 7,000 pictures from 35 lines of code {#ch-data}

::goals
- Read `shapes.py` line by line and predict what every line does to a picture.
- Follow one real training image from random numbers to its label, and back to pixels.
- Know the statistics that later decisions rely on, above all why small objects are hard.
::end

## Why a generator? {#sec-why-generator}

The course gives no image files. It gives a small program, `shapes.py`, that draws them. This has four advantages: every student gets identical data, nothing must be downloaded, the true box is known exactly, and the difficulty can be controlled. The price is that the pictures are simple. Conclusions hold for this generator, not for photographs.

The training set is `make_shapes(6000, seed=0)`, the test set is `make_shapes(1000, seed=1)`. Both calls appear in `baseline.py` (lines 21 and 22) and are fixed by the course rules.

## `shapes.py` line by line {#sec-shapes}

::code shapes.py:5-27 | The generator

**Lines 5 and 7.** `import numpy as np` loads NumPy, the library for number tables [@harris2020]. `CLASSES` fixes the meaning of the labels 0, 1 and 2.

**Line 9** defines a function with two default values. `make_shapes(6000)` would use `size=64` and `seed=0`.

**Line 10** creates the random generator. All random numbers of the data set come from this one object, in a fixed order. Change one draw, and every later image changes. The same seed always gives the same 6,000 images, on every computer.

**Line 11** makes two 64 × 64 tables: `yy` contains the row number of every pixel, `xx` the column number. With them, a whole shape can be drawn by one comparison, without loops over pixels.

**Line 12** reserves the output arrays. `X` has shape (*n*, 1, 64, 64); the 1 is the colour channel that convolutions expect. `float32` uses 4 bytes per number, half of NumPy's normal `float64`, and it is the type the network computes with. `y` is `int64`, the type PyTorch requires for class labels.

**Line 14** draws the class with equal probability and the size *s* uniformly between 10 and 26 pixels.

**Line 15** draws the centre. The limits s/2 + 1 and 63 − s/2 guarantee that the whole object is inside, at least one pixel away from the border.

**Line 16** fills the picture with noise around 0.15 with a standard deviation of 0.08, like the noise of a camera sensor.

**Lines 17 and 18** add three faint round spots, the *clutter*. Each is a Gaussian bell with the height 0.15. The division by 20 equals 2σ² with σ = √10 = 3.16 pixels.

**Lines 19 to 24** build a *mask*: a table of True and False that marks the pixels of the object. A pixel belongs to

- the circle if its distance from the centre is at most s/2 (squared on both sides, so no root is needed);
- the square if both its horizontal and its vertical distance are at most s/2;
- the triangle if its row lies inside the box and its horizontal distance is at most half of the depth below the tip. So the tip is at the top and the base at the bottom.

**Line 25** makes the object brighter by one random amount between 0.5 and 0.8. All object pixels get the same amount; the noise stays visible on top.

**Line 26** cuts values below 0 and above 1.2, stores the picture, the class and the box. The box is divided by 64, so all four numbers are fractions of the image. `s / size` is written twice: width and height are the same number.

::fig fig-construct | ch2_construct.png | 17.0 | Training image 5, built step by step with the random numbers of the generator. The replay for this figure is bit-identical to the stored image. | Five panels: noise, noise with clutter, object mask, brightened object, final image with box

::warn What happens if you change a line?
Remove line 16, and all pictures are noise-free: too easy, and a network trained on them fails on noisy ones. Remove the limits in line 15, and some objects are cut off at the border, so their box no longer matches the visible part. Change the *order* of two random draws, and all images change although the distributions stay the same. Use `seed=1` for extra training images, and you train on the test set.
::end

## One complete example: from pixels to label and back {#sec-example}

Image 5 of the training set was made from these random numbers: class 1 (square), size s = 22.8476 px, centre (46.2135, 26.3048) px, brightness step 0.7028.

::example Pixels → normalised → pixels
**Normalise.** Divide by 64: centre x = 46.2135 / 64 = 0.7221, centre y = 26.3048 / 64 = 0.4110, width = height = 22.8476 / 64 = 0.3570. So `B[5] = [0.7221, 0.4110, 0.3570, 0.3570]` and `y[5] = 1`.

**Back to pixels.** Multiply by 64 and go half a width to each side:

- left = 46.21 − 11.42 = 34.79, right = 46.21 + 11.42 = 57.64
- top = 26.30 − 11.42 = 14.88, bottom = 26.30 + 11.42 = 37.73

**Check with the picture.** Pixel centres between 34.79 and 57.64 are the columns 35 to 57: 23 columns. Between 14.88 and 37.73 lie the rows 15 to 37: 23 rows. The mask has 23 × 23 = 529 pixels, exactly what the generator drew.
::end

::fig fig-coords | ch2_coords.png | 14.5 | The box of image 5 in both coordinate systems. The box edges are real numbers; the drawn object follows whole pixels. | Left: image with box. Right: zoom with corner and centre coordinates

Why normalise at all? The network's last step is a sigmoid that returns values between 0 and 1 (@sec-heads), so fractions fit directly. The label also stays valid if the image is resized.

The comparison of the box edge (34.79) and the first bright column (35) shows a limit of this data set. The label is continuous, the drawing is not. {M} The tightest box around the visible pixels agrees with the label at a mean IoU of 0.934, and only 0.908 for objects of 10–14 px. A model that only counted bright pixels would stop near that value.

## The statistics that matter {#sec-stats}

::table tab-stats | The training set in numbers (`outputs/dataset/`, written by `analysis.py`) | widths=4.4,5.2,7.4 align=lll
| Property | Measured on 6,000 images | Meaning for the project |
| classes | 2,003 circles, 2,015 squares, 1,982 triangles | balanced: accuracy is a fair measure, chance level is 33 % |
| size s | 10.0 to 26.0 px, mean 18.1 | uniform, so small and large objects are equally frequent |
| centre | from 0.102 to 0.899 of the image | never near the edge |
| width and height | identical in every box | the label has only three independent numbers |
| object against background | contrast 0.48 to 0.86 | at least 4.8 noise SDs: no object is really hidden |
| visible share of the box | square 100 %, circle 78.5 %, triangle 50 % | a triangle has the fewest pixels, and its centre of mass lies s/6 below the box centre |
::end

::fig fig-stats | ch2_stats.png | 17.0 | Left: object sizes are uniform. Middle: for the same box the three classes cover different numbers of pixels. Right: correlations of the box values. Width and height have r = 1.00 because the generator writes the same number twice. | Histogram of sizes, scatter plot of visible pixels by class, correlation matrix

**Why is the correlation of width and height perfect?** Because they are not two measurements. Line 26 writes `s / size` into both places. A square box is a property of this generator. Real objects have all aspect ratios. Two experiments used this knowledge (@sec-data-changes).

**The centre is almost independent of the size**, but large objects must stay further away from the border. Therefore the distance from the image centre falls with the size (r = −0.26).

## Easy and difficult pictures

::fig fig-samples | ch2_samples.png | 17.0 | Rows 1 and 2: twelve training images, drawn at random with a fixed seed. Row 3: extremes of the training set, selected by image properties and not by model errors. | Eighteen training images with their true boxes

Which of these properties really makes the network fail? That question must be answered with a trained model. {M} On the validation images, object size is the dominant factor (rank correlation with IoU +0.67); contrast, clutter and distance to the border have little influence (between −0.20 and +0.16) (@sec-failure).

## Why small objects are harder {#sec-small}

IoU is the shared area of two boxes divided by the area they cover together (@sec-iou). Shift a box of side *s* by *d* pixels. The shared part is s·(s − d), the covered area s·(s + d), so

::eq eq-shift
\mathrm{IoU} = \frac{s-d}{s+d} \qquad \text{and} \qquad d_{\max} = s \, \frac{1-t}{1+t}
::end
::where
$s$ : the side of the box
$d$ : the shift
$t$ : the required IoU
::end

For a threshold of 0.75 the largest allowed shift is s/7: 1.4 px for a 10-px object, but 3.7 px for a 26-px object.

::fig fig-small | ch2_hard.png | 15.6 | Left: IoU against the shift for three object sizes. Right: measured validation IoU by size, five seeds each. | Geometry of IoU and measured IoU by object size

## How this differs from real photographs

Real data have many objects per image, occlusion, perspective, texture, colour, changing light, boxes of every shape and human labelling errors. None of this occurs here. The generator also never shows an object larger than 26 px or a noise level other than 0.08. {M} When these limits were broken on purpose, all models lost accuracy (@sec-robust). What can be transferred to real projects is the *method*: controlled comparisons, the decision rule, the analysis of errors and the compression idea. The numbers cannot be transferred.

::summary
- 35 lines of code create every picture: noise, three faint spots, one bright shape, a class and a box in fractions of the image.
- To convert: pixels = fraction × 64; the corners are the centre ± half of the size.
- Width always equals height, the classes are balanced, and no object is hidden.
- The same pixel error costs much more IoU on a small object. Precision is the difficulty of this data set, not visibility.
::end
