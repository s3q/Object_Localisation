| ID | Change | Reference | Seeds | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Δ mean IoU (± 2 SE) | Decision | Params | Train s | Trained on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `p2_epochs30` | 30 epochs instead of 6 | — | 5 | 0.9994 ± 0.0005 | 0.8727 ± 0.0091 | 0.9976 ± 0.0009 | 0.9508 ± 0.0140 | — | reference | 548,615 | 91.4 | Modal CPU (8 thr) |
| `p3_comb` | C = R + cosine + soft-argmax + smooth-L1 + GIoU | `p2_epochs30` | 5 | 0.9974 ± 0.0019 | 0.9309 ± 0.0032 | 1.0000 ± 0.0000 | 0.9998 ± 0.0004 | +0.0582 ± 0.0087 | keep | 548,422 | 113.9 | Modal CPU (8 thr) |
| `p3_comb_giou` | C with GIoU only (smooth-L1 removed) | `p3_comb` | 5 | 0.9976 ± 0.0015 | 0.9313 ± 0.0036 | 1.0000 ± 0.0000 | 0.9992 ± 0.0011 | +0.0004 ± 0.0043 | no clear benefit | 548,422 | 97.1 | Modal CPU (8 thr) |
| `p3_comb_hflip` | C + horizontal flips | `p3_comb` | 5 | 0.9994 ± 0.0009 | 0.9330 ± 0.0018 | 1.0000 ± 0.0000 | 0.9996 ± 0.0005 | +0.0022 ± 0.0033 | no clear benefit | 548,422 | 85.9 | Modal CPU (8 thr) |
| `p3_loo_cos` | C without cosine decay (constant learning rate) | `p3_comb` | 5 | 0.9988 ± 0.0004 | 0.9175 ± 0.0105 | 1.0000 ± 0.0000 | 0.9946 ± 0.0039 | -0.0133 ± 0.0098 | reject | 548,422 | 65.0 | Modal CPU (8 thr) |
| `p3_loo_sa` | C without soft-argmax (dense-layer centre) | `p3_comb` | 5 | 0.9992 ± 0.0004 | 0.9298 ± 0.0046 | 0.9998 ± 0.0004 | 0.9978 ± 0.0013 | -0.0011 ± 0.0050 | reject | 548,615 | 349.8 | local CPU (2 thr, 6 parallel) |
| `p3_loo_giou` | C without GIoU (smooth-L1 only) | `p3_comb` | 5 | 0.9994 ± 0.0005 | 0.9073 ± 0.0017 | 1.0000 ± 0.0000 | 0.9910 ± 0.0025 | -0.0235 ± 0.0032 | reject | 548,422 | 381.9 | local CPU (2 thr, 6 parallel) |
