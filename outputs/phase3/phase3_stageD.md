| ID | Change | Reference | Seeds | Accuracy | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Δ mean IoU (± 2 SE) | Decision | Params | Train s | Trained on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `p3_comb` | C = R + cosine + soft-argmax + smooth-L1 + GIoU | — | 5 | 0.9974 ± 0.0019 | 0.9309 ± 0.0032 | 1.0000 ± 0.0000 | 0.9998 ± 0.0004 | — | reference | 548,422 | 113.9 | Modal CPU (8 thr) |
| `p3_d` | C + two convolutions per block + 60 epochs + batch size 32 | `p3_comb` | 3 | 0.9997 ± 0.0006 | 0.9590 ± 0.0004 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.0267 ± 0.0013 | keep | 596,918 | 92.9 | Modal T4 |
