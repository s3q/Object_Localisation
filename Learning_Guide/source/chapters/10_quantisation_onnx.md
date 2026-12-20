# ONNX, quantisation and offline CPU inference {#ch-onnx}

::goals
- Understand how a trained PyTorch model becomes a file that runs without PyTorch.
- Calculate 8-bit quantisation with scale and zero point by hand.
- Read the measured FP32 and INT8 results and the reason why INT8 was not deployed.
::end

## From a training program to a model file

During training, the model is Python code plus weights. To use it elsewhere, both must be saved in a form that another program can run. **ONNX** (Open Neural Network Exchange) is such a form: a file that contains the *graph* of operations (Conv, Relu, MaxPool, Gemm …) and all weights. **ONNX Runtime** is a fast engine that executes these files on CPUs and other hardware. It needs neither PyTorch nor Python code of the project. This is why the dashboard can run on a computer with no internet and no PyTorch installation.

::code shapevision/deploy.py:35-52 | Export with a dynamic batch dimension (any number of images per call)

`torch.onnx.export` runs the model once on an example input, records every operation and writes them as ONNX nodes (*opset* 18 is the version of the operation set). `dynamic_shapes` marks the first dimension as variable, so the same file accepts one image or a thousand. The export is checked: {M} for 64 generated pictures the ONNX outputs differ from PyTorch by at most 2.4 · 10⁻⁷ (`models/manifest.json`).

::code shapevision/deploy.py:55-74 | Removing debug information before a file is shipped

::check Why the files had to be cleaned
The first exports were 17 % larger than their weights: the exporter stores, for every node, a Python stack trace with the *local file paths of the computer* that made the file. For a public project these paths are personal information. `strip_onnx` deletes them, the documentation strings and the shape annotations. The results do not change (difference at most 5 · 10⁻⁷), and a test checks that no path remains (`tests/test_export.py`).
::end

{M} The final FP32 file has 27 operations: three Conv–Relu–MaxPool blocks, AveragePool, Reshape, three Gemm (dense) operations, Sigmoid, the 1 × 1 Conv of the heat map, Softmax and the multiplications and sums of soft-argmax. It is 184,215 bytes = 179.9 KiB.

## Thirty-two bits and eight bits {#sec-quant}

**FP32** stores each number in 32 bits (4 bytes) with a sign, an exponent and a mantissa: about 7 significant decimal digits over an enormous range. **INT8** stores an integer from −128 to 127 in 8 bits (1 byte). *Quantisation* maps real numbers to integers with a **scale** *s* and a **zero point** *z* [@jacob2018]:

::eq eq-quant
q = \mathrm{clip}\!\left( \mathrm{round}\!\left(\frac{x}{s}\right) + z, \; q_{min}, \, q_{max} \right) , \qquad \hat x = s \, (q - z)
::end
::where
$x$ : the real number
$q$ : the stored integer
$\hat x$ : the restored (dequantised) value
$s$ : the step between two neighbouring levels
$z$ : the integer that represents the real 0
::end

The rounding error is at most half a step: |x̂ − x| ≤ s / 2. A small scale means fine steps but a small range; values outside the range are clipped.

::fig fig-quant-line | ch10_line.png | 15.6 | Four weights quantised with the symmetric scheme used for weights (zero point 0). | Real numbers mapped to 8-bit integers and back

::example Quantising four weights
Weights −0.42, −0.13, 0.05, 0.31. The largest magnitude is 0.42, so s = 0.42 / 127 = 0.003307 and z = 0.

- −0.42 / 0.003307 = −127.0 → q = −127 → x̂ = −0.4200 (error 0)
- −0.13 / 0.003307 = −39.31 → q = −39 → x̂ = −0.1290 (error 0.0010)
- 0.05 / 0.003307 = 15.12 → q = 15 → x̂ = 0.0496 (error 0.0004)
- 0.31 / 0.003307 = 93.74 → q = 94 → x̂ = 0.3109 (error 0.0009)

All errors are below s / 2 = 0.00165.
::end

**Activations** (the values between layers) are usually all positive after ReLU, so they use unsigned integers 0 to 255 with a zero point. {M} In the INT8 file of the final model the input image has s = 0.0047059 = 1.2 / 255 and z = 0: the range 0 to 1.2 of the generator, cut into 255 steps. A background pixel 0.15 becomes q = round(31.9) = 32 and is restored as 0.1506.

**Weights against activations.** Weight scales are computed once from the weights. Activation scales depend on the data, so they are measured during *calibration*: the model runs on example inputs and the smallest and largest value of every tensor are recorded (MinMax).

::code shapevision/deploy.py:102-116 | Static INT8 quantisation with ONNX Runtime

The settings mean: *static* (activation ranges fixed in advance from 500 **training** images, never validation or test images), *QDQ format* (QuantizeLinear and DequantizeLinear nodes are inserted around the quantised operations), *per channel* (each of the 64 filters of a convolution gets its own scale), and only Conv, Gemm and MatMul are quantised. The soft-argmax part stays in FP32, because it computes sub-pixel coordinates [@ortquant].

::fig fig-quant-w | ch10_weights.png | 16.0 | The 18,432 weights of the third convolution in the shipped files: real values, INT8 codes and the rounding error, which is spread evenly between −½ and +½ step. | Histograms of FP32 weights, INT8 codes and rounding errors

{M} The per-channel scales of this layer range from 0.00053 to 0.00787. The first weight of filter 0 is 0.05785; with s = 0.004713 it becomes q = 12 and is restored as 0.05655.

## Results {#sec-int8-results}

::card int8

::fig fig-int8 | ch10_result.png | 16.6 | Left: loss of validation mean IoU through INT8 (three seeds each). Middle: file sizes. Right: latency on one CPU thread. | Validation loss of IoU, file size and latency for FP32 and INT8

**Why does INT8 make the small model slower?** {M} The INT8 graph has 67 operations instead of 27: 13 QuantizeLinear and 27 DequantizeLinear nodes were added. {P} For a model with only 10 million multiplications, the time is dominated by moving data and starting operations, not by the multiplications themselves. Converting every tensor to integers and back costs more than the cheaper integer arithmetic saves. Only the teacher, with 39 million MACs, gains (0.616 → 0.359 ms).

**Why did deeper models lose more IoU?** {P} Every quantised layer adds rounding noise, and a box with sub-pixel precision has no slack. Two convolutions per block mean twice as many rounding steps: {M} the teacher lost 0.0077 and the deep 26k student 0.027.

**Why is the INT8 file not 4 times smaller?** 44,326 weights × 1 byte would be 43.3 KiB. {M} The file is 61.5 KiB: it also stores the scales and zero points (one per filter and per tensor), the FP32 tensors of the soft-argmax part, and the larger graph. The brief's target of 50 KB for INT8 was therefore missed, but the FP32 file meets the 200 KB target.

## How the 180 KiB file works without the cloud {#sec-offline}

Training happened partly in the cloud. Using the model needs nothing of it:

1. `models/recommended.onnx` contains the complete graph and all weights. The training code, the data and PyTorch are not needed.
2. `models/model_config.json` lists the registered models with their SHA-256 checksums, input and output names and the class names.
3. `shapevision_ai/engine.py` opens the file with ONNX Runtime on the CPU (one thread), checks the checksum and the input format, and returns probabilities and boxes.

::code shapevision_ai/engine.py:198-226 | The prediction call of the engine: validate the input, run the graph in chunks of 64 images, apply softmax

The same file runs in the dashboard (@ch-dashboard), the command line (`python -m shapevision_ai predict`) and `infer.py`. {M} Its median latency is 0.148 ms per image on one thread of the project PC, far below the 10 ms target.

::summary
- ONNX stores the graph and the weights; ONNX Runtime runs them without PyTorch. Export, compare, strip local paths.
- Quantisation: q = round(x / s) + z, x̂ = s (q − z), error ≤ s / 2.
- INT8 made the final model's file 2.9 times smaller, cost 0.0051 IoU (limit 0.005) and made it slower (0.209 against 0.148 ms). The FP32 file was deployed.
::end
