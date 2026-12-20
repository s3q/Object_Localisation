# Model card — ShapeVision AI recommended model

**File:** `models/recommended.onnx` (ONNX FP32, opset 18, 184,215 bytes).
**Configuration:** `p4_s50_long`, seed 0, trained on all 6000 training images.

The registry of every packaged model, with SHA-256 hashes and provenance, is `models/model_config.json`.

## 1. What the model does

One 64 × 64 greyscale image contains exactly one synthetic object. The model returns:
- **class scores** for circle, square and triangle (softmax gives probabilities);
- **a bounding box** (x-centre, y-centre, width, height) as fractions of the image. Multiply by 64 for pixels.

It is a course model (ECCE4216, Case Study 6) for teaching and demonstrating object localisation. It is not a general object detector.

## 2. Architecture (44,326 parameters, 10.06 M multiply-accumulates per image)

**Trunk.** Three blocks of 3 × 3 convolution + ReLU with 16, 32 and 64 filters, each followed by 2 × 2 max pooling.

**Two heads.**
- **Centre: spatial soft-argmax.** A 1 × 1 convolution turns the 16 × 16 output of block 3 (before its pooling) into a heat map. Softmax weights over its 256 cells give the centre as their weighted mean position. No parameters are spent on remembering positions.
- **Class and size.** The 8 × 8 map is average-pooled to 2 × 2. A dense layer (256 → 80, ReLU) feeds the class head (80 → 3) and the size head (80 → 2, sigmoid).

**Compared with the course baseline.** The baseline has 548,615 parameters, 95.6 % of them in its 4096 → 128 dense layer.
- The model has 91.9 % fewer parameters.
- It needs almost the same arithmetic (−4.6 % MACs).

## 3. Training

**Data:** `shapes.make_shapes(6000, seed=0)`, the course generator, unchanged.

**Recipe:**
- 60 epochs, batch size 32, Adam (learning rate 0.001) with cosine decay to 0;
- loss: cross-entropy + 5 × smooth-L1 (β 0.05) + 2 × GIoU.

**Where and how long:** 66.6 s on an NVIDIA T4 (Modal cloud).

**How the recipe was chosen.** On a fixed 5000 / 1000 train / validation split, with a decision rule fixed before the experiments. The test set was locked until every choice was frozen (`docs/PHASE_4_RESULTS.md`, `docs/PHASE_5_VERIFICATION.md`).

## 4. Evaluation

The project's four metrics are class accuracy, mean IoU, the share of images with IoU ≥ 0.5, and the share with IoU ≥ 0.75. They are computed exactly as in `baseline.py`.

| Evaluation | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 |
|---|---|---|---|---|
| Validation, dev split, 3 seeds (used for selection) | 0.999 | 0.9506 ± 0.0027 | 1.000 | 0.9997 |
| Test, mean of 3 full-data seeds (the recipe) | 0.9997 | 0.9523 ± 0.0024 | 1.000 | 1.000 |
| **Test, this file (seed 0)** | **1.000** | **0.9539** | **1.000** | **1.000** |
| Course baseline (`baseline.py`, reproduced) | 1.000 | 0.8385 | 0.990 | 0.868 |

**Test set:** `make_shapes(1000, seed=1)`, evaluated once in a logged run after the freeze.

**Classification per class**, test set, mean of the 3 retrains (all models and averages: `docs/CLASSIFICATION_METRICS.md`):

| Class | Precision | Recall | F1 | Images per run |
|---|---|---|---|---|
| circle | 1.0000 | 0.9990 | 0.9995 | 339 |
| square | 0.9990 | 1.0000 | 0.9995 | 343 |
| triangle | 1.0000 | 1.0000 | 1.0000 | 318 |
| macro average | 0.9997 | 0.9997 | 0.9997 | 1000 |

- One mistake in 3,000 predictions: a circle of 12 px was called a square. This file (seed 0) makes none.
- On the validation images (3 seeds), macro F1 is 0.9990. Every seed misreads the same circle of 11 px as a triangle.

**Speed and memory.** Measured on an AMD Ryzen 5 7600X CPU with ONNX Runtime, batch 1, 1 thread:
- 0.148 ms median and 0.180 ms 95th percentile;
- about 6,600 images/s in batches;
- about 7 MB of extra memory.

## 5. Packaged models (`models/model_config.json`)

| Name | File | Parameters | Test mean IoU (this file) | Role |
|---|---|---|---|---|
| `recommended` | `models/recommended.onnx` | 44,326 | 0.9539 | **default** |
| `recommended_int8` | `models/recommended_int8.onnx` (61.5 KiB) | 44,326 | 0.9517 | optional |
| `teacher` | `models/teacher.onnx` | 596,918 | 0.9597 | most accurate; 13.5× larger and 4× slower |
| `combined_c` | `models/extra/combined_c.onnx` | 548,422 | 0.9364 | comparison |
| `baseline` | `models/extra/baseline.onnx` | 548,615 | 0.8223 | comparison: course recipe, seed 0 of the controlled baseline (3-seed mean 0.8364) |

**How the files were made.**
- `combined_c`, `baseline` and `recommended_explain` were exported for the dashboard from frozen checkpoints, without retraining (`tools/export_app_models.py`).
- Each ONNX file reproduces its PyTorch checkpoint within 2.3 × 10⁻⁵ px on demo images.

**INT8.** The variant failed its pre-registered rule: the validation IoU drop was 0.0051 against a limit of 0.005. On this CPU it is also slower than FP32.

## 6. Input contract and preprocessing

| | |
|---|---|
| Input | `image`, float32 `(N, 1, 64, 64)`, on the generator's scale. The background is about 0.15 with noise SD 0.08, objects are 0.5–0.8 brighter, and values are clipped to [0, 1.2]. No normalisation layer is needed. |
| Outputs | `logits` `(N, 3)`; `box` `(N, 4)` = (x-centre, y-centre, width, height) ∈ (0, 1). Pixel (row r, column c) is centred at (c, r). |
| Uploaded pictures | Converted to greyscale and made square (padding or central crop), then resized to 64 × 64 and given bright-object polarity. Finally the intensities are mapped: background (median) → 0.15, bright pixels (99.5th percentile) → 0.80. Every step is shown to the user. |
| `.npz` uploads | `X` plus optional true labels `y` and boxes `B`. Only then are accuracy and IoU computed. |

## 7. Limitations

- **Synthetic domain only.** The training images are one bright circle, square or triangle (10–26 px, fully inside the image) on Gaussian noise with faint blobs. Real photographs, several objects, rotated or other shapes, dark objects, or objects cut by the border are outside this domain. The model still returns *a* class and *a* box, with no "no object" option.
- **Confidence is not calibrated** for out-of-domain inputs. A probability near 1 does not mean the answer is right for a photograph.
- **Small objects** (10–14 px) are the hardest: one pixel of error costs much more IoU there.
- **Results come from one generator.** The test set comes from the same generator as the training data, so the numbers measure in-distribution performance only.
- **Latency was measured on one PC.**

## 8. Risks and ethics

**Data.** No personal data was used. All images are generated.

**Risk.** The model has no realistic use beyond teaching. The main risk is over-trust: high confidence on images unlike the training data. The dashboard labels such inputs as demonstrations.

## 9. Files and integrity

**Integrity checks.** SHA-256 hashes are in `models/model_config.json`, and the frozen originals are recorded in `outputs/final/decisions_frozen.json`.

**What the inference engine refuses:**
- a file whose hash differs;
- a file that is not valid ONNX;
- a file that breaks the input/output contract.

**Reproducing the model.** `python enhanced.py --only recommended` retrains it end to end (research environment, PyTorch). Results match within seed variation, not bit for bit across hardware.
