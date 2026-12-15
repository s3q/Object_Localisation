| ID | Model | Params | MACs | FP32 kB (theory) | Seeds | Accuracy | Mean IoU | IoU ≥ 0.75 | Δ vs reference (± 2 SE) | Decision | Rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `p2_baseline` | Controlled baseline (baseline.py recipe, dev split) | 548,615 | 10.55 M | 2143.0 | 5 | 0.9984 ± 0.0013 | 0.8066 ± 0.0160 | 0.7700 ± 0.0710 | — |  |  |
| `p3_comb` | C = R + cosine + soft-argmax + smooth-L1 + GIoU | 548,422 | 10.57 M | 2142.3 | 5 | 0.9974 ± 0.0019 | 0.9309 ± 0.0032 | 0.9998 ± 0.0004 | — |  |  |
| `p3_d` | C + two convolutions per block + 60 epochs + batch size 32 | 596,918 | 38.88 M | 2331.7 | 3 | 0.9997 ± 0.0006 | 0.9590 ± 0.0004 | 1.0000 ± 0.0000 | — |  |  |
| `p4_s150` | Student ~150k: 16-32-64 trunk, 4x4 average-pooled grid, dense 128 | 155,206 | 10.18 M | 606.3 | 3 | 0.9997 ± 0.0006 | 0.9360 ± 0.0036 | 1.0000 ± 0.0000 | — |  |  |
| `p4_s75` | Student ~75k: 16-32-64 trunk, 4x4 pooled grid, dense 48 | 72,806 | 10.09 M | 284.4 | 3 | 0.9963 ± 0.0025 | 0.9302 ± 0.0034 | 0.9990 ± 0.0017 | — |  |  |
| `p4_s50` | Student ~45k: 16-32-64 trunk, 2x2 pooled grid, dense 80 | 44,326 | 10.06 M | 173.1 | 3 | 0.9950 ± 0.0017 | 0.9314 ± 0.0032 | 0.9987 ± 0.0015 | — |  |  |
| `p4_s25` | Student ~25k: 16-32-64 trunk, global average pooling, dense 32 | 25,606 | 10.05 M | 100.0 | 3 | 0.7260 ± 0.2730 | 0.9085 ± 0.0154 | 0.9877 ± 0.0112 | — |  |  |
| `p4_d25` | Student ~26k: deep narrow trunk 8-16-40 (two 3x3 convs per block), GAP, dense 32 | 25,910 | 11.37 M | 101.2 | 3 | 0.7223 ± 0.3034 | 0.9201 ± 0.0027 | 0.9980 ± 0.0026 | — |  |  |
| `p4_n7` | Student ~7k: narrow trunk 8-16-32, GAP, dense 32 | 7,142 | 2.66 M | 27.9 | 3 | 0.5573 ± 0.1614 | 0.8489 ± 0.0439 | 0.8247 ± 0.1321 | — |  |  |
| `p4_sep` | Student ~6k: depthwise-separable blocks 2-3 (16-32-64), GAP, dense 32 | 5,606 | 1.88 M | 21.9 | 3 | 0.4930 ± 0.0538 | 0.8803 ± 0.0243 | 0.9433 ± 0.0515 | — |  |  |
| `p4_s25_regress` | p4_s25 without soft-argmax (centre from the pooled dense features) | 25,607 | 10.03 M | 100.0 | 3 | 0.9950 ± 0.0036 | 0.3055 ± 0.0719 | 0.0417 ± 0.0257 | -0.6029 ± 0.0849 (vs `p4_s25`) | reject |  |
| `p4_s25_regress_cc` | p4_s25_regress + CoordConv input channels | 25,895 | 11.21 M | 101.2 | 3 | 0.4780 ± 0.0062 | 0.6926 ± 0.0159 | 0.4007 ± 0.0159 | +0.3871 ± 0.0850 (vs `p4_s25_regress`) | reject (accuracy) |  |
| `p4_s50_kd` | p4_s50 distilled from the teacher (p3_d) | 44,326 | 10.06 M | 173.1 | 3 | 0.9987 ± 0.0006 | 0.9090 ± 0.0126 | 0.9900 ± 0.0087 | -0.0224 ± 0.0150 (vs `p4_s50`) | reject |  |
| `p4_s25_kd` | p4_s25 distilled from the teacher (p3_d) | 25,606 | 10.05 M | 100.0 | 3 | 0.9900 ± 0.0078 | 0.8702 ± 0.0126 | 0.9180 ± 0.0302 | -0.0383 ± 0.0230 (vs `p4_s25`) | reject |  |
| `p4_d25_kd` | p4_d25 distilled from the teacher (p3_d) | 25,910 | 11.37 M | 101.2 | 3 | 0.9987 ± 0.0006 | 0.8911 ± 0.0361 | 0.9347 ± 0.0866 | -0.0290 ± 0.0418 (vs `p4_d25`) | reject |  |
| `p4_n7_kd` | p4_n7 distilled from the teacher (p3_d) | 7,142 | 2.66 M | 27.9 | 3 | 0.7767 ± 0.2179 | 0.8526 ± 0.0443 | 0.8587 ± 0.1562 | +0.0037 ± 0.0720 (vs `p4_n7`) | inconclusive |  |
| `p4_sep_kd` | p4_sep distilled from the teacher (p3_d) | 5,606 | 1.88 M | 21.9 | 3 | 0.9600 ± 0.0239 | 0.8164 ± 0.0508 | 0.7607 ± 0.1813 | -0.0639 ± 0.0650 (vs `p4_sep`) | reject |  |
| `p4_s25_cls5` | p4_s25 with classification-loss weight 5 instead of 1 | 25,606 | 10.05 M | 100.0 | 3 | 0.9930 ± 0.0026 | 0.8717 ± 0.0217 | 0.9263 ± 0.0532 | -0.0367 ± 0.0308 (vs `p4_s25`) | reject |  |
| `p4_d25_cls5` | p4_d25 with classification-loss weight 5 instead of 1 | 25,910 | 11.37 M | 101.2 | 3 | 0.9990 ± 0.0010 | 0.9018 ± 0.0251 | 0.9660 ± 0.0397 | -0.0183 ± 0.0291 (vs `p4_d25`) | reject |  |
| `p4_n7_cls5` | p4_n7 with classification-loss weight 5 instead of 1 | 7,142 | 2.66 M | 27.9 | 3 | 0.9063 ± 0.0777 | 0.8725 ± 0.0177 | 0.9367 ± 0.0359 | +0.0235 ± 0.0546 (vs `p4_n7`) | inconclusive |  |
| `p4_sep_cls5` | p4_sep with classification-loss weight 5 instead of 1 | 5,606 | 1.88 M | 21.9 | 3 | 0.8400 ± 0.2436 | 0.8354 ± 0.0913 | 0.8283 ± 0.2566 | -0.0449 ± 0.1091 (vs `p4_sep`) | reject |  |
| `p4_s50_long` | p4_s50 with 60 epochs and batch size 32 | 44,326 | 10.06 M | 173.1 | 3 | 0.9990 ± 0.0000 | 0.9506 ± 0.0027 | 0.9997 ± 0.0006 | +0.0191 ± 0.0048 (vs `p4_s50`) | keep | eligible → **recommended** |
