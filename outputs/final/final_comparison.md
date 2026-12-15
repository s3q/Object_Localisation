| Group | Model | Data | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Val. mean IoU | Training time (s) | Parameters | Size (kB) | CPU latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | Lecturer reference (Project_Brief.md) | test (reported) | 1.0000 | 0.8305 | 0.9900 | 0.8740 | — | 35.0 (laptop CPU (model not stated)) | 548,615 | 2143.0 (params x 4 B) | — |
| reference | Reproduced baseline (unchanged baseline.py, Phase 1) | test, 1 run (seed 0) | 1.0000 | 0.8385 | 0.9900 | 0.8680 | — | 17.6 (local Ryzen 5 7600X, PyTorch default threads) | 548,615 | 2143.0 (params x 4 B) | — |
| reference | Controlled baseline (this pipeline, 6 epochs) | test, mean of 3 seeds | 0.9993 | 0.8364 | 0.9893 | 0.8687 | 0.8066 | 3.5 (Modal T4 + 2 CPU cores) | 548,615 | 2146.5 (ONNX FP32 file) | 0.202 |
| individual enhancement | Best single change: 30 epochs | test, mean of 3 seeds | 1.0000 | 0.8863 | 0.9977 | 0.9667 | 0.8727 | 13.7 (Modal T4 + 2 CPU cores) | 548,615 | 2143.0 (params x 4 B) | — |
| individual enhancement | Single change: soft-argmax centre | test, mean of 3 seeds | 0.9997 | 0.8747 | 0.9990 | 0.9713 | 0.8554 | 4.0 (Modal T4 + 2 CPU cores) | 548,422 | 2142.3 (params x 4 B) | — |
| individual enhancement | Single change: GIoU loss | test, mean of 3 seeds | 0.9970 | 0.8514 | 0.9970 | 0.9180 | 0.8417 | 5.7 (Modal T4 + 2 CPU cores) | 548,615 | 2143.0 (params x 4 B) | — |
| combined | C: 30 epochs + cosine + soft-argmax + smooth-L1 + GIoU | test, mean of 3 seeds | 0.9990 | 0.9347 | 1.0000 | 1.0000 | 0.9309 | 22.0 (Modal T4 + 2 CPU cores) | 548,422 | 2148.9 (ONNX FP32 file) | 0.217 |
| combined | Highest-accuracy model (teacher): p3_d | test, mean of 3 seeds | 1.0000 | 0.9598 | 1.0000 | 1.0000 | 0.9590 | 100.1 (Modal T4 + 2 CPU cores) | 596,918 | 2339.5 (ONNX FP32 file) | 0.616 |
| compact (direct) | Student ~150k | test, mean of 3 seeds | 0.9977 | 0.9368 | 1.0000 | 0.9997 | 0.9360 | 21.0 (Modal T4 + 2 CPU cores) | 155,206 | 613.1 (ONNX FP32 file) | 0.154 |
| compact (direct) | Student ~75k | test, mean of 3 seeds | 0.9987 | 0.9346 | 1.0000 | 0.9997 | 0.9302 | 24.2 (Modal T4 + 2 CPU cores) | 72,806 | 291.2 (ONNX FP32 file) | 0.150 |
| compact (direct) | Student ~45k | test, mean of 3 seeds | 0.9977 | 0.9348 | 1.0000 | 1.0000 | 0.9314 | 22.8 (Modal T4 + 2 CPU cores) | 44,326 | 179.9 (ONNX FP32 file) | 0.148 |
| compact (direct) | Student ~25k | test, mean of 3 seeds | 0.9547 | 0.9202 | 1.0000 | 0.9913 | 0.9085 | 19.7 (Modal T4 + 2 CPU cores) | 25,606 | 106.7 (ONNX FP32 file) | 0.148 |
| compact (direct) | Student ~26k | test, mean of 3 seeds | 0.7943 | 0.9334 | 1.0000 | 1.0000 | 0.9201 | 26.9 (Modal T4 + 2 CPU cores) | 25,910 | 109.1 (ONNX FP32 file) | 0.238 |
| compact (direct) | Student ~7k | test, mean of 3 seeds | 0.6137 | 0.8615 | 0.9997 | 0.8933 | 0.8489 | 21.7 (Modal T4 + 2 CPU cores) | 7,142 | 34.6 (ONNX FP32 file) | 0.076 |
| compact (direct) | Student ~6k | test, mean of 3 seeds | 0.6127 | 0.8902 | 1.0000 | 0.9640 | 0.8803 | 19.5 (Modal T4 + 2 CPU cores) | 5,606 | 29.4 (ONNX FP32 file) | 0.059 |
| compact (direct) | p4_s25 with classification-loss weight 5 instead of 1 | test, mean of 3 seeds | 0.9983 | 0.9161 | 1.0000 | 0.9967 | 0.8717 | 22.2 (Modal T4 + 2 CPU cores) | 25,606 | 106.7 (ONNX FP32 file) | 0.148 |
| compact (direct) | p4_d25 with classification-loss weight 5 instead of 1 | test, mean of 3 seeds | 0.9997 | 0.9203 | 1.0000 | 0.9940 | 0.9018 | 26.4 (Modal T4 + 2 CPU cores) | 25,910 | 109.1 (ONNX FP32 file) | 0.239 |
| compact (direct) | p4_n7 with classification-loss weight 5 instead of 1 | test, mean of 3 seeds | 0.9757 | 0.8904 | 1.0000 | 0.9697 | 0.8725 | 17.5 (Modal T4 + 2 CPU cores) | 7,142 | 34.6 (ONNX FP32 file) | 0.072 |
| compact (direct) | p4_sep with classification-loss weight 5 instead of 1 | test, mean of 3 seeds | 0.9503 | 0.8619 | 1.0000 | 0.9017 | 0.8354 | 18.5 (Modal T4 + 2 CPU cores) | 5,606 | 29.4 (ONNX FP32 file) | 0.060 |
| compact (direct) | p4_s50 with 60 epochs and batch size 32 **(recommended)** | test, mean of 3 seeds | 0.9997 | 0.9523 | 1.0000 | 1.0000 | 0.9506 | 66.6 (Modal T4 + 2 CPU cores) | 44,326 | 179.9 (ONNX FP32 file) | 0.148 |
| distilled | p4_s50 distilled from the teacher (p3_d) | test, mean of 3 seeds | 0.9997 | 0.9079 | 1.0000 | 0.9917 | 0.9090 | 21.7 (Modal T4 + 2 CPU cores) | 44,326 | 179.9 (ONNX FP32 file) | 0.148 |
| distilled | p4_s25 distilled from the teacher (p3_d) | test, mean of 3 seeds | 0.9937 | 0.8838 | 1.0000 | 0.9490 | 0.8702 | 24.3 (Modal T4 + 2 CPU cores) | 25,606 | 106.7 (ONNX FP32 file) | 0.181 |
| distilled | p4_d25 distilled from the teacher (p3_d) | test, mean of 3 seeds | 0.9997 | 0.9073 | 1.0000 | 0.9760 | 0.8911 | 31.6 (Modal T4 + 2 CPU cores) | 25,910 | 109.1 (ONNX FP32 file) | 0.239 |
| distilled | p4_n7 distilled from the teacher (p3_d) | test, mean of 3 seeds | 0.9417 | 0.8798 | 1.0000 | 0.9543 | 0.8526 | 19.0 (Modal T4 + 2 CPU cores) | 7,142 | 34.6 (ONNX FP32 file) | 0.071 |
| distilled | p4_sep distilled from the teacher (p3_d) | test, mean of 3 seeds | 0.9603 | 0.8398 | 0.9990 | 0.8467 | 0.8164 | 20.2 (Modal T4 + 2 CPU cores) | 5,606 | 29.4 (ONNX FP32 file) | 0.059 |
| quantised | Recommended model, ONNX INT8 (seed 0; optional, not deployed: validation drop > 0.005) | test, 1 deployed file | 1.0000 | 0.9517 | 1.0000 | 1.0000 | — | 66.6 (Modal T4 + 2 CPU cores) | 44,326 | 61.5 (ONNX INT8 file) | 0.209 |
| recommended (deployed) | Recommended model, deployed ONNX FP32 (seed 0) | test, 1 deployed file | 1.0000 | 0.9539 | 1.0000 | 1.0000 | — | 66.6 (Modal T4 + 2 CPU cores) | 44,326 | 179.9 (ONNX FP32 file) | 0.148 |

CPU latency: ONNX Runtime, batch 1, 1 thread, median of 500 timed runs after 50 warm-up runs (outputs/phase4/phase4_benchmark.csv, local Ryzen 5 7600X). Validation numbers: 5000/1000 dev split.
