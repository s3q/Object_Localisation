"""ECCE4216 Case Study 6 - Task 2: inspect the baseline CNN, its losses and its metrics WITHOUT training it.

Run from the project folder (inside the virtual environment):
    python inspect_model.py
Writes to outputs/model/:
    shape_trace.csv           tensor shape after every layer for one batch of 64 images
    parameter_breakdown.csv   weights and biases per layer
    model_inspection.json     every number quoted in docs/MODEL_UNDERSTANDING.md and docs/REPORT_QUESTIONS.md
    iou_tolerance.png         how quickly IoU falls when a box is shifted or resized (report question 2)
    smooth_l1_vs_mse.png      smooth-L1 (beta = 0.05) versus squared error: loss and gradient (question 4)

The Localiser class is read from the UNCHANGED baseline.py: only the `class Localiser` statement is
executed, so no training starts and the inspected network is exactly the baseline's. The model is
initialised exactly as in baseline.py (torch.manual_seed(0)) and only the FIRST TRAINING mini-batch
is used. The test images are not used here.
"""
import ast
import json
import math
import os

import plot_style as ps          # imported before pyplot: selects the file-only backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shapes import CLASSES, iou, make_shapes

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'outputs', 'model')
SIZE = 64
SIZE_COLOURS = {10: '#84b9f3', 18: '#257de0', 26: '#0f4a96'}   # ordinal blue ramp: small -> large object


# ------------------------------------------------------------------------------------------------
# 1. Read the baseline: hyper-parameters (checked against the source text) and the model class
# ------------------------------------------------------------------------------------------------
def read_baseline():
    """Return the source of baseline.py, its hyper-parameters and the Localiser class (not trained)."""
    path = os.path.join(ROOT, 'baseline.py')
    with open(path, encoding='utf-8') as f:
        src = f.read()
    # The values below are quoted in the documentation; stop if baseline.py no longer contains them.
    expected = {
        'loss line': "loss = F.cross_entropy(c, ytr[j]) + 5*F.smooth_l1_loss(b, Btr[j], beta=0.05)",
        'optimiser': "opt = torch.optim.Adam(model.parameters(), 1e-3)",
        'epochs': "EPOCHS, hist = 6, []",
        'batches': "torch.randperm(len(Xtr)).split(64)",
        'seed': "torch.manual_seed(0)",
        'data': "make_shapes(6000, seed=0)",
    }
    missing = [k for k, text in expected.items() if text not in src]
    if missing:
        raise RuntimeError(f'baseline.py differs from the version documented here: {missing}')
    hyper = {'box_loss_weight': 5, 'smooth_l1_beta': 0.05, 'learning_rate': 1e-3, 'epochs': 6, 'batch_size': 64,
             'torch_seed': 0, 'train_images': 6000}
    tree = ast.parse(src, filename=path)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Localiser')
    namespace = {'torch': torch, 'nn': nn, 'F': F}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)   # class statement only
    return src, hyper, namespace['Localiser']


# ------------------------------------------------------------------------------------------------
# 2. Shapes, parameters, multiply-accumulate operations (MACs) and receptive field
# ------------------------------------------------------------------------------------------------
def describe_layer(layer):
    if isinstance(layer, nn.Conv2d):
        return (f'Conv2d {layer.in_channels}->{layer.out_channels}, {layer.kernel_size[0]}x{layer.kernel_size[1]}, '
                f'stride {layer.stride[0]}, padding {layer.padding[0]}')
    if isinstance(layer, nn.MaxPool2d):
        return f'MaxPool2d {layer.kernel_size}x{layer.kernel_size}, stride {layer.stride}'
    if isinstance(layer, nn.Linear):
        return f'Linear {layer.in_features}->{layer.out_features}'
    return layer.__class__.__name__


def trace_shapes(model, x):
    """Pass one batch through the network layer by layer, checking every shape against the formula
    out = floor((in + 2*padding - kernel) / stride) + 1 and recording parameters, MACs and receptive field."""
    rows = [{'step': 'input', 'layer': 'image batch', 'output_shape': list(x.shape),
             'values_per_image': int(np.prod(x.shape[1:])), 'parameters': 0, 'macs_per_image': 0,
             'receptive_field_px': 1, 'jump_px': 1}]
    h, rf, jump, dense_seen = x, 1, 1, False
    for k, layer in enumerate(model.body):
        n_in = h.shape
        h = layer(h)
        macs = 0
        if isinstance(layer, nn.Conv2d):
            kk, s, p = layer.kernel_size[0], layer.stride[0], layer.padding[0]
            expected = [n_in[0], layer.out_channels, (n_in[2] + 2 * p - kk) // s + 1, (n_in[3] + 2 * p - kk) // s + 1]
            macs = expected[1] * expected[2] * expected[3] * layer.in_channels * kk * kk
            rf, jump = rf + (kk - 1) * jump, jump * s
        elif isinstance(layer, nn.MaxPool2d):
            kk, s = layer.kernel_size, layer.stride
            expected = [n_in[0], n_in[1], (n_in[2] - kk) // s + 1, (n_in[3] - kk) // s + 1]
            rf, jump = rf + (kk - 1) * jump, jump * s
        elif isinstance(layer, nn.Flatten):
            expected = [n_in[0], int(np.prod(n_in[1:]))]
        elif isinstance(layer, nn.Linear):      # every output now depends on every pixel
            expected = [n_in[0], layer.out_features]
            macs = layer.in_features * layer.out_features
            dense_seen = True
        else:                                   # ReLU keeps the shape
            expected = list(n_in)
        assert list(h.shape) == expected, f'shape mismatch at body[{k}]: {list(h.shape)} vs {expected}'
        rows.append({'step': f'body[{k}]', 'layer': describe_layer(layer), 'output_shape': list(h.shape),
                     'values_per_image': int(np.prod(h.shape[1:])),
                     'parameters': sum(p.numel() for p in layer.parameters()), 'macs_per_image': macs,
                     'receptive_field_px': 'whole image' if dense_seen else rf, 'jump_px': '' if dense_seen else jump})
    logits, raw_box = model.cls(h), model.box(h)
    box = torch.sigmoid(raw_box)
    for step, layer, out, mod in [('cls', 'Linear 128->3 (class scores = logits)', logits, model.cls),
                                  ('box', 'Linear 128->4 (raw box values)', raw_box, model.box),
                                  ('sigmoid', 'sigmoid(raw box) -> (xc, yc, w, h) in 0..1', box, None)]:
        rows.append({'step': step, 'layer': layer, 'output_shape': list(out.shape),
                     'values_per_image': int(np.prod(out.shape[1:])),
                     'parameters': sum(p.numel() for p in mod.parameters()) if mod is not None else 0,
                     'macs_per_image': mod.in_features * mod.out_features if mod is not None else 0,
                     'receptive_field_px': 'whole image', 'jump_px': ''})
    c_ref, b_ref = model(x)                     # the model's own forward() must give the same tensors
    assert torch.equal(c_ref, logits) and torch.equal(b_ref, box)
    return rows


def parameter_breakdown(model):
    rows = []
    for name, layer in [('conv1', model.body[0]), ('conv2', model.body[3]), ('conv3', model.body[6]),
                        ('dense (fc)', model.body[10]), ('class head', model.cls), ('box head', model.box)]:
        w, b = layer.weight.numel(), layer.bias.numel()
        if isinstance(layer, nn.Conv2d):
            k = layer.kernel_size[0]
            formula = f'{layer.out_channels} x {layer.in_channels} x {k} x {k} + {layer.out_channels}'
        else:
            formula = f'{layer.out_features} x {layer.in_features} + {layer.out_features}'
        rows.append({'layer': name, 'weight_shape': list(layer.weight.shape), 'weights': w, 'biases': b,
                     'total': w + b, 'formula': formula})
    total = sum(r['total'] for r in rows)
    assert total == sum(p.numel() for p in model.parameters())
    for r in rows:
        r['percent_of_total'] = round(100 * r['total'] / total, 2)
    return rows, total


# ------------------------------------------------------------------------------------------------
# 3. Losses, metrics and NMS: small worked examples (computed with the same functions as baseline.py)
# ------------------------------------------------------------------------------------------------
def loss_examples(beta, weight):
    """Per-coordinate loss and gradient for errors given in pixels (normalised error = pixels / 64)."""
    rows = []
    for px in [0.25, 0.5, 1, 2, 3.2, 5, 10, 20, 32]:
        e = px / SIZE
        out = {'error_px': px, 'error_normalised': e}
        for name, fn in [('smooth_l1_beta_0.05', lambda p, t: F.smooth_l1_loss(p, t, beta=beta)),
                         ('smooth_l1_beta_1_pytorch_default', lambda p, t: F.smooth_l1_loss(p, t, beta=1.0)),
                         ('mse', F.mse_loss), ('l1', F.l1_loss)]:
            pred = torch.tensor([0.5 + e], dtype=torch.float64, requires_grad=True)
            loss = fn(pred, torch.tensor([0.5], dtype=torch.float64))
            loss.backward()
            out[f'{name}_loss'] = loss.item()
            out[f'{name}_gradient'] = pred.grad.item()
        out['weighted_smooth_l1_loss_x5'] = weight * out['smooth_l1_beta_0.05_loss']
        rows.append(out)
    return rows


def iou_examples():
    """IoU of shifted / resized boxes, computed with shapes.iou and checked against the formulas."""
    out = {'shift_along_x': {}, 'diagonal_shift': {}, 'max_shift_px_for_threshold': {}, 'scale_ratio': {}}
    for s in (10, 18, 26):
        true = np.array([0.5, 0.5, s / SIZE, s / SIZE])
        shifts = {}
        for d in (0.5, 1, 2, 3, 4, 6, 8):
            got = float(iou(true + np.array([d / SIZE, 0, 0, 0]), true))
            assert abs(got - (s - d) / (s + d)) < 1e-9          # 1-D shift formula
            shifts[d] = got
        out['shift_along_x'][f'{s}px'] = shifts
        out['diagonal_shift'][f'{s}px'] = {d: float(iou(true + np.array([d / SIZE, d / SIZE, 0, 0]), true)) for d in (1, 2, 3)}
        out['max_shift_px_for_threshold'][f'{s}px'] = {str(t): s * (1 - t) / (1 + t) for t in (0.5, 0.75, 0.9)}
    true = np.array([0.5, 0.5, 18 / SIZE, 18 / SIZE])
    for r in (0.6, 0.707, 0.8, 0.866, 0.9, 1.1, 1.155, 1.25, 1.414):
        got = float(iou(np.array([0.5, 0.5, r * 18 / SIZE, r * 18 / SIZE]), true))
        assert abs(got - min(r, 1 / r) ** 2) < 1e-9            # concentric boxes: IoU = (smaller / larger)^2
        out['scale_ratio'][str(r)] = got
    out['size_ratio_limits'] = {'0.5': [math.sqrt(0.5), 1 / math.sqrt(0.5)], '0.75': [math.sqrt(0.75), 1 / math.sqrt(0.75)]}
    out['disjoint_boxes'] = float(iou(np.array([0.2, 0.2, 0.2, 0.2]), np.array([0.7, 0.7, 0.2, 0.2])))
    pred, truth = np.array([0.52, 0.49, 0.27, 0.23]), np.array([0.5, 0.5, 0.25, 0.25])
    out['worked_example'] = {'prediction': pred.tolist(), 'truth': truth.tolist(), 'iou': float(iou(pred, truth))}
    with np.errstate(divide='ignore', invalid='ignore'):        # why widths must stay positive (sigmoid)
        bad = iou(np.array([0.5, 0.5, -0.25, 0.25]), np.array([0.5, 0.5, 0.25, 0.25]))
    out['negative_width_example'] = {'prediction': [0.5, 0.5, -0.25, 0.25], 'truth': [0.5, 0.5, 0.25, 0.25],
                                     'iou': None if np.isnan(bad) else float(bad), 'result': str(bad)}
    return out


def nms(boxes, scores, threshold=0.5):
    """Greedy non-maximum suppression: keep the best-scoring box, delete every remaining box that
    overlaps it with IoU >= threshold, repeat with the next best box that is left."""
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        overlap = iou(boxes[rest], boxes[best][None, :])
        order = rest[overlap < threshold]
    return keep


def nms_example():
    names = ['A', 'B', 'C', 'D', 'E']               # candidate boxes in pixels: (x-centre, y-centre, size)
    px = np.array([[20, 20, 14], [21, 19, 15], [19, 22, 12], [45, 44, 18], [47, 46, 16]], float)
    boxes = np.column_stack([px[:, 0], px[:, 1], px[:, 2], px[:, 2]]) / SIZE
    scores = np.array([0.92, 0.85, 0.60, 0.88, 0.40])
    pair = {f'{names[a]}-{names[b]}': float(iou(boxes[a], boxes[b])) for a in range(5) for b in range(a + 1, 5)
            if iou(boxes[a], boxes[b]) > 0}
    keep = nms(boxes, scores, 0.5)
    return {'candidates_px': {n: {'centre': p[:2].tolist(), 'size': p[2], 'score': s}
                              for n, p, s in zip(names, px, scores)},
            'pairwise_iou_nonzero': pair, 'threshold': 0.5, 'kept': [names[k] for k in keep]}


# ------------------------------------------------------------------------------------------------
# 4. Figures for report questions 2 and 4
# ------------------------------------------------------------------------------------------------
def fig_iou(path):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), layout='constrained')
    ax = axes[0]
    d = np.linspace(0, 12, 241)
    for s, colour in SIZE_COLOURS.items():
        true = np.array([0.5, 0.5, s / SIZE, s / SIZE])
        shifted = np.stack([0.5 + d / SIZE, np.full_like(d, 0.5), np.full_like(d, s / SIZE), np.full_like(d, s / SIZE)], 1)
        ax.plot(d, iou(shifted, true[None, :]), color=colour,
                label=f's = {s} px: IoU 0.75 at {s / 7:.1f} px, 0.5 at {s / 3:.1f} px')
        for t in (0.5, 0.75):
            dt = s * (1 - t) / (1 + t)
            ax.plot(dt, t, 'o', color=colour, markersize=5, markeredgecolor='white', markeredgewidth=1.2, zorder=3)
    ps.ref_line(ax, 0.75, 'strict test IoU ≥ 0.75', label_pos=0.99)
    ps.ref_line(ax, 0.5, 'hit IoU ≥ 0.5', label_pos=0.99)
    ax.set(xlabel='shift of the predicted box along x (pixels)', ylabel='IoU with the true box', ylim=(0, 1.02),
           xlim=(0, 12), title='(a) Same size, shifted box')
    ax.legend(loc='lower left', fontsize=7.5)
    ax = axes[1]
    r = np.linspace(0.4, 1.8, 281)
    true = np.array([0.5, 0.5, 18 / SIZE, 18 / SIZE])
    scaled = np.stack([np.full_like(r, 0.5), np.full_like(r, 0.5), r * 18 / SIZE, r * 18 / SIZE], 1)
    ax.plot(r, iou(scaled, true[None, :]), color=ps.POOLED, label='concentric box, any object size')
    for t in (0.5, 0.75):
        for rt in (math.sqrt(t), 1 / math.sqrt(t)):
            ax.plot(rt, t, 'o', color=ps.POOLED, markersize=5, markeredgecolor='white', markeredgewidth=1.2, zorder=3)
    ps.ref_line(ax, 0.75)
    ps.ref_line(ax, 0.5)
    ax.text(0.985, 0.04, 'dashed: IoU = 0.75 and 0.5\nIoU ≥ 0.75 needs size ratio 0.87-1.15\n'
            'IoU ≥ 0.5 needs size ratio 0.71-1.41', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=7.5, color=ps.INK_2)
    ax.set(xlabel='predicted size / true size', ylabel='IoU with the true box', ylim=(0, 1.02), xlim=(0.4, 1.8),
           title='(b) Same centre, wrong size')
    ax.legend(loc='upper left', fontsize=7.5)
    fig.savefig(path); plt.close(fig)


def fig_losses(path, beta):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), layout='constrained')
    px = np.linspace(0, 16, 321)
    e = px / SIZE
    smooth = np.where(e < beta, 0.5 * e ** 2 / beta, e - 0.5 * beta)
    grads = [('smooth-L1, β = 0.05', np.minimum(e / beta, 1.0), ps.POOLED), ('squared error (MSE)', 2 * e, ps.SECOND)]
    ax = axes[0]
    ax.plot(px, smooth, color=ps.POOLED, label='smooth-L1, β = 0.05 (baseline)')
    ax.plot(px, e ** 2, color=ps.SECOND, label='squared error (MSE)')
    ps.ref_line(ax, beta * SIZE, 'β = 0.05 = 3.2 px', axis='x', label_pos=0.97, va='top', ha='left')
    ax.set(xlabel='error of one box coordinate (pixels)', ylabel='loss per coordinate', xlim=(0, 16), ylim=(0, 0.25),
           title='(a) Loss: quadratic below β, linear above')
    ax.legend(loc='upper left', bbox_to_anchor=(0.27, 1.0))
    ax = axes[1]
    for label, g, colour in grads:
        ax.plot(px, g, color=colour, label=label)
    ps.ref_line(ax, beta * SIZE, 'β = 3.2 px', axis='x', label_pos=0.62, va='top', ha='left')
    ax.set(xlabel='error of one box coordinate (pixels)', ylabel='gradient = d loss / d prediction', xlim=(0, 16),
           ylim=(0, 1.1), title='(b) Gradient: capped at 1 for large errors')
    ax.legend(loc='center right')
    fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# 5. Main
# ------------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    ps.apply_style()
    src, hyper, Localiser = read_baseline()

    # Same order of random-number use as baseline.py: seed -> (NumPy data) -> model weights -> batch order
    torch.manual_seed(hyper['torch_seed'])
    Xtr, ytr, Btr = map(torch.tensor, make_shapes(hyper['train_images'], seed=0))
    model = Localiser()
    batches = torch.randperm(len(Xtr)).split(hyper['batch_size'])
    j = batches[0]
    x, y, b_true = Xtr[j], ytr[j], Btr[j]

    trace = trace_shapes(model, x)
    params, total = parameter_breakdown(model)

    # --- the first training step of baseline.py, without the optimiser update ---
    logits, box = model(x)
    ce = F.cross_entropy(logits, y)
    sl1 = F.smooth_l1_loss(box, b_true, beta=hyper['smooth_l1_beta'])
    total_loss = ce + hyper['box_loss_weight'] * sl1
    shared = list(model.body.parameters())
    norm = lambda grads: float(torch.sqrt(sum((g ** 2).sum() for g in grads)))
    g_ce = norm(torch.autograd.grad(ce, shared, retain_graph=True))
    g_box = norm(torch.autograd.grad(hyper['box_loss_weight'] * sl1, shared, retain_graph=True))
    err = (box - b_true).detach()
    first_step = {
        'batch_shape': list(x.shape), 'class_counts_in_batch': dict(zip(CLASSES, torch.bincount(y, minlength=3).tolist())),
        'cross_entropy': ce.item(), 'ln_3_reference': math.log(3), 'smooth_l1': sl1.item(),
        'weighted_box_loss_x5': hyper['box_loss_weight'] * sl1.item(), 'total_loss': total_loss.item(),
        'mse_box_loss_for_comparison': F.mse_loss(box, b_true).item(),
        'mean_softmax_probability_per_class': torch.softmax(logits, 1).mean(0).tolist(),
        'mean_predicted_box (xc, yc, w, h)': box.mean(0).tolist(), 'mean_true_box (xc, yc, w, h)': b_true.mean(0).tolist(),
        'mean_abs_error_px (xc, yc, w, h)': (err.abs().mean(0) * SIZE).tolist(),
        'share_of_box_errors_above_beta': float((err.abs() > hyper['smooth_l1_beta']).float().mean()),
        'gradient_norm_on_shared_layers': {'cross_entropy': g_ce, 'box_loss_x5': g_box, 'ratio_box_to_class': g_box / g_ce},
    }

    # --- sigmoid facts ---
    t_min, t_max = Btr.min(0).values, Btr.max(0).values
    logit = lambda p: math.log(p / (1 - p))
    sigmoid_facts = {
        'sigmoid(0)': 0.5, 'max_slope': 0.25,
        'training_targets_min (xc, yc, w, h)': t_min.tolist(), 'training_targets_max (xc, yc, w, h)': t_max.tolist(),
        'raw_value_needed_for_target': {f'{p:.4f}': logit(p) for p in (6 / 64, 10 / 64, 0.5, 26 / 64, 58 / 64)},
        'initial_raw_box_outputs_mean_sd': [model.box(model.body(x)).mean().item(), model.box(model.body(x)).std().item()],
    }

    # --- cross-entropy worked example ---
    z = torch.tensor([[2.0, 0.5, -1.0]])
    ce_example = {'logits': z[0].tolist(), 'softmax': torch.softmax(z, 1)[0].tolist(),
                  'ce_if_true_class_0': F.cross_entropy(z, torch.tensor([0])).item(),
                  'ce_if_true_class_2': F.cross_entropy(z, torch.tensor([2])).item()}

    opt = torch.optim.Adam(model.parameters(), hyper['learning_rate'])
    sizes = [len(bb) for bb in batches]
    training = {'optimiser': 'Adam', 'defaults': {k: (list(v) if isinstance(v, tuple) else v) for k, v in opt.defaults.items()
                                                  if k in ('lr', 'betas', 'eps', 'weight_decay', 'amsgrad')},
                'batches_per_epoch': len(sizes), 'last_batch_size': sizes[-1],
                'optimiser_steps_total': len(sizes) * hyper['epochs'],
                'training_tensor_MB': round(Xtr.numel() * Xtr.element_size() / 1e6, 1)}

    results = {'source': 'inspect_model.py (no training; first training mini-batch only)', 'torch': torch.__version__,
               'hyper_parameters': hyper, 'shape_trace': trace, 'parameters': params, 'total_parameters': total,
               'total_macs_per_image': sum(r['macs_per_image'] for r in trace),
               'first_training_step': first_step, 'sigmoid': sigmoid_facts, 'cross_entropy_example': ce_example,
               'loss_examples': loss_examples(hyper['smooth_l1_beta'], hyper['box_loss_weight']),
               'iou_examples': iou_examples(), 'nms_example': nms_example(), 'training_loop': training}

    with open(os.path.join(OUT, 'model_inspection.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT, 'shape_trace.csv'), 'w', encoding='utf-8') as f:
        f.write('step,layer,output_shape,values_per_image,parameters,macs_per_image,receptive_field_px\n')
        for r in trace:
            f.write(f'{r["step"]},"{r["layer"]}","{" x ".join(map(str, r["output_shape"]))}",{r["values_per_image"]},'
                    f'{r["parameters"]},{r["macs_per_image"]},{r["receptive_field_px"]}\n')
    with open(os.path.join(OUT, 'parameter_breakdown.csv'), 'w', encoding='utf-8') as f:
        f.write('layer,weight_shape,weights,biases,total,percent_of_total,formula\n')
        for r in params:
            f.write(f'{r["layer"]},"{" x ".join(map(str, r["weight_shape"]))}",{r["weights"]},{r["biases"]},{r["total"]},'
                    f'{r["percent_of_total"]},"{r["formula"]}"\n')
    fig_iou(os.path.join(OUT, 'iou_tolerance.png'))
    fig_losses(os.path.join(OUT, 'smooth_l1_vs_mse.png'), hyper['smooth_l1_beta'])

    # --- console summary ---
    print('Tensor shapes for one batch:')
    for r in trace:
        print(f'  {r["step"]:<9} {r["layer"]:<46} -> {" x ".join(map(str, r["output_shape"]))}')
    print(f'Parameters: {total:,} (dense layer {params[3]["total"]:,} = {params[3]["percent_of_total"]}%)')
    print(f'MACs per image: {results["total_macs_per_image"]:,}')
    print(f'First step: CE {first_step["cross_entropy"]:.4f}, smooth-L1 {first_step["smooth_l1"]:.4f}, '
          f'5 x smooth-L1 {first_step["weighted_box_loss_x5"]:.4f}, total {first_step["total_loss"]:.4f}')
    print(f'NMS example keeps {results["nms_example"]["kept"]}; outputs in {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()
