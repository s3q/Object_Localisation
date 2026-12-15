"""Task 3 - independent check of the metrics that baseline.py reports.

Runs the unchanged baseline.py once, in its own folder (outputs/baseline/verify_run/), so the official
outputs/ files are not touched. It then recomputes class accuracy, mean IoU, IoU >= 0.5, IoU >= 0.75 and
the parameter count with separately written code: float64 IoU with explicit box corners, and parameter
counts from the layer sizes. It compares the results with the numbers baseline.py itself reported.

Only the baseline's own final-epoch test predictions are used, and nothing is tuned or selected.

Run:  python verify_metrics.py      (about 25 s; writes outputs/baseline/metric_verification.json)
"""
import json
import os
import runpy
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'outputs', 'baseline')
WORK = os.path.join(OUT, 'verify_run')


def box_iou(pred, true):
    """IoU of matching rows of (xc, yc, w, h) boxes, in float64. Written separately from shapes.iou."""
    p, t = pred.double(), true.double()
    p_left, p_right, p_top, p_bottom = p[:, 0] - p[:, 2] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 1] + p[:, 3] / 2
    t_left, t_right, t_top, t_bottom = t[:, 0] - t[:, 2] / 2, t[:, 0] + t[:, 2] / 2, t[:, 1] - t[:, 3] / 2, t[:, 1] + t[:, 3] / 2
    overlap_w = (torch.minimum(p_right, t_right) - torch.maximum(p_left, t_left)).clamp(min=0)
    overlap_h = (torch.minimum(p_bottom, t_bottom) - torch.maximum(p_top, t_top)).clamp(min=0)
    inter = overlap_w * overlap_h
    union = (p_right - p_left) * (p_bottom - p_top) + (t_right - t_left) * (t_bottom - t_top) - inter
    return inter / union


def parameters_from_layer_sizes(model):
    """Count parameters from each layer's sizes (weights + biases), without calling numel()."""
    total = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            total += m.out_channels * m.in_channels * kh * kw + m.out_channels
        elif isinstance(m, nn.Linear):
            total += m.out_features * m.in_features + m.out_features
    return total


def main():
    # The IoU code must reproduce a hand-checked case first (worked example in docs/REPORT_QUESTIONS.md).
    check = box_iou(torch.tensor([[0.52, 0.49, 0.27, 0.23]]), torch.tensor([[0.5, 0.5, 0.25, 0.25]])).item()
    assert abs(check - 226.0992 / 284.2624) < 1e-6, check

    os.makedirs(WORK, exist_ok=True)
    os.environ.setdefault('MPLBACKEND', 'Agg')       # no plot window
    sys.path.insert(0, ROOT)                          # baseline.py imports shapes.py from the project folder
    previous = os.getcwd()
    os.chdir(WORK)                                    # baseline.py writes outputs/ relative to the working folder
    try:
        t0 = time.perf_counter()
        g = runpy.run_path(os.path.join(ROOT, 'baseline.py'), run_name='__main__')
        process_time = time.perf_counter() - t0
    finally:
        os.chdir(previous)

    reported = g['results']                           # the dictionary baseline.py printed and saved
    model, logits, boxes = g['model'], g['c'], g['b']  # trained model and its final-epoch test predictions
    y_true, b_true = torch.from_numpy(g['yte']), torch.from_numpy(g['Bte'])
    n = len(y_true)

    correct = (logits.argmax(1) == y_true)
    iou64 = box_iou(boxes, b_true)
    recomputed = {
        'class accuracy': correct.double().mean().item(),
        'mean IoU': iou64.mean().item(),
        'IoU >= 0.5': (iou64 >= 0.5).double().mean().item(),
        'IoU >= 0.75': (iou64 >= 0.75).double().mean().item(),
        'parameters': parameters_from_layer_sizes(model),
    }
    iou_baseline = np.asarray(g['io'], dtype=np.float64)  # shapes.iou in float32, as used by baseline.py
    agreement = {k: (round(recomputed[k], 4) == reported[k]) if k != 'parameters' else recomputed[k] == reported[k]
                 for k in recomputed}
    summary = {
        'command': 'python verify_metrics.py',
        'note': 'Unchanged baseline.py run once in outputs/baseline/verify_run/. Metrics recomputed in float64 from '
                'its own final-epoch test predictions; nothing is tuned or selected.',
        'reported_by_baseline': reported,
        'recomputed': {k: (round(v, 6) if isinstance(v, float) else v) for k, v in recomputed.items()},
        'recomputed_rounded_like_baseline': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in recomputed.items()},
        'agreement_per_metric': agreement,
        'all_metrics_agree': all(agreement.values()),
        'counts': {'test images': n, 'correct class': int(correct.sum()),
                   'IoU >= 0.5': int((iou64 >= 0.5).sum()), 'IoU >= 0.75': int((iou64 >= 0.75).sum())},
        'parameters_numel': sum(p.numel() for p in model.parameters()),
        'parameters_trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'max_abs_difference_float64_vs_shapes_iou': float(np.abs(iou64.numpy() - iou_baseline).max()),
        'threshold_counts_equal_with_shapes_iou': bool(((iou64.numpy() >= 0.5) == (iou_baseline >= 0.5)).all()
                                                       and ((iou64.numpy() >= 0.75) == (iou_baseline >= 0.75)).all()),
        'timing_s': {'reported training time (from t0, includes the 6 test evaluations)': reported['training time (s)'],
                     'whole baseline.py run in this process (adds data generation, plot and saving)': round(process_time, 1)},
    }
    with open(os.path.join(OUT, 'metric_verification.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ('reported_by_baseline', 'recomputed_rounded_like_baseline', 'counts',
                                               'all_metrics_agree', 'max_abs_difference_float64_vs_shapes_iou',
                                               'threshold_counts_equal_with_shapes_iou', 'timing_s')}, indent=2))
    if not summary['all_metrics_agree']:
        sys.exit('Recomputed metrics differ from the reported ones - see metric_verification.json')


if __name__ == '__main__':
    main()
