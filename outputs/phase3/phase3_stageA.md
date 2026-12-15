| ID | Change | Reference | Seeds | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Δ mean IoU (± 2 SE) | Decision | Params | Train s | Trained on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `p2_epochs30` | 30 epochs instead of 6 | — | 5 | 0.9994 ± 0.0005 | 0.8727 ± 0.0091 | 0.9976 ± 0.0009 | 0.9508 ± 0.0140 | — | reference | 548,615 | 91.4 | Modal CPU (8 thr) |
| `p3_cos` | R + cosine learning-rate decay over the 30 epochs | `p2_epochs30` | 3 | 0.9993 ± 0.0006 | 0.8941 ± 0.0061 | 0.9980 ± 0.0000 | 0.9683 ± 0.0076 | +0.0192 ± 0.0149 | keep | 548,615 | 101.9 | Modal CPU (8 thr) |
| `p3_sa` | R + soft-argmax centre head | `p2_epochs30` | 3 | 0.9993 ± 0.0006 | 0.9119 ± 0.0081 | 1.0000 ± 0.0000 | 0.9940 ± 0.0030 | +0.0370 ± 0.0161 | keep | 548,422 | 111.8 | Modal CPU (8 thr) |
| `p3_giou` | R + GIoU loss (weight 2) instead of smooth-L1 | `p2_epochs30` | 3 | 0.9997 ± 0.0006 | 0.9018 ± 0.0123 | 0.9997 ± 0.0006 | 0.9910 ± 0.0044 | +0.0270 ± 0.0194 | keep | 548,615 | 81.0 | Modal CPU (8 thr) |
| `p3_sl1giou` | R + smooth-L1 (5) + GIoU (2) | `p2_epochs30` | 3 | 0.9990 ± 0.0010 | 0.9066 ± 0.0039 | 0.9997 ± 0.0006 | 0.9930 ± 0.0040 | +0.0318 ± 0.0139 | keep | 548,615 | 106.8 | Modal CPU (8 thr) |
| `p3_hflip` | R + horizontal flips | `p2_epochs30` | 5 | 0.9990 ± 0.0007 | 0.8760 ± 0.0119 | 0.9976 ± 0.0011 | 0.9540 ± 0.0216 | +0.0033 ± 0.0135 | no clear benefit | 548,615 | 222.9 | Modal CPU (8 thr) + local CPU (2 thr, 6 parallel) |
| `p3_cos_bn` | R + cosine + BatchNorm (BatchNorm is the change; reference p3_cos) | `p3_cos` | 3 | 1.0000 ± 0.0000 | 0.8730 ± 0.0079 | 0.9973 ± 0.0012 | 0.9347 ± 0.0185 | -0.0211 ± 0.0115 | reject | 548,727 | 111.8 | Modal CPU (8 thr) |
