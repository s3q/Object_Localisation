"""ShapeVision: reusable modules for the ECCE4216 Case Study 6 enhancements (Phases 2-4).

    data.py         original generator, fixed stratified validation split, augmentation, guarded test loader
    models.py       one configurable CNN family (baseline layout, BatchNorm, CoordConv, soft-argmax, compact)
    losses.py       box conversions, smooth-L1, IoU / GIoU / DIoU losses, distillation loss
    metrics.py      predictions, the four project metrics, breakdowns, parameter and MAC counts
    classification.py  confusion matrix, precision, recall, F1 and averages (NumPy only; checked against scikit-learn)
    train.py        config-driven training loop with checkpoints, exact resume and timing
    experiments.py  registry of every experiment configuration (writes configs/*.json)

baseline.py and shapes.py are never modified; shapes.make_shapes is imported unchanged.
"""
