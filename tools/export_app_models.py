"""Phase 6: the model files and the model configuration of the application. No training.

    python tools/export_app_models.py              # export the comparison models and write the registry
    python tools/export_app_models.py --metrics    # only rewrite the recorded metrics in the registry

1. Exports two comparison models to ONNX from their frozen full-data seed-0 checkpoints:
   - the controlled baseline (p2_baseline);
   - C (p3_comb).
   Each checkpoint's SHA-256 is checked against outputs/final/decisions_frozen.json first.
2. Exports models/extra/recommended_explain.onnx: the deployed recommended checkpoint (models/recommended.pt)
   with extra outputs for the architecture page: the soft-argmax heat map, the block activations, the pooled
   features and the hidden layer. Its class scores and boxes are checked against models/recommended.onnx.
3. Writes models/model_config.json, the registry the inference engine reads. For every model it records:
   - file, SHA-256 and source checkpoint;
   - I/O contract and architecture (layers, shapes, parameters, multiply-accumulates);
   - recorded metrics with their provenance: validation on the dev split, test of the individual file or
     checkpoint, and the three-seed test mean, all from outputs/ (nothing is re-evaluated on the test set).
The frozen files in models/ (manifest.json, *.pt, *.onnx) are read, never modified.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import final_evaluation as fe                                           # noqa: E402
from shapes import make_shapes                                          # noqa: E402
from shapevision import deploy, experiments, report                     # noqa: E402
from shapevision.metrics import count_macs, predict                     # noqa: E402
from shapevision.models import count_parameters, load_model             # noqa: E402

MODELS = os.path.join(ROOT, 'models')
EXTRA = os.path.join(MODELS, 'extra')
CONFIG = os.path.join(MODELS, 'model_config.json')
DEMO_SEED = 2026

APP_MODELS = [  # name, config, file (relative to the project), source, label, role
    ('recommended', 'p4_s50_long', 'models/recommended.onnx', 'models/recommended.pt',
     'Recommended compact CNN (p4_s50_long), ONNX FP32', 'deployed default'),
    ('recommended_int8', 'p4_s50_long', 'models/recommended_int8.onnx', 'models/recommended.pt',
     'Recommended model, ONNX INT8 (optional; failed its deployment rule)', 'optional variant, not deployed'),
    ('teacher', 'p3_d', 'models/teacher.onnx', 'models/teacher.pt',
     'Teacher D (p3_d): the most accurate model', 'accuracy reference'),
    ('combined_c', 'p3_comb', 'models/extra/combined_c.onnx', 'full_s0',
     'C: 30 epochs + cosine + soft-argmax + smooth-L1 + GIoU (p3_comb)', 'comparison'),
    ('baseline', 'p2_baseline', 'models/extra/baseline.onnx', 'full_s0',
     'Controlled baseline: the baseline.py recipe, 6 epochs (p2_baseline)', 'comparison'),
]


class Explain(nn.Module):
    """The recommended model with every intermediate result as an extra output (same weights)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        m = self.m
        acts, last = [], len(m.blocks) - 1
        for i, block in enumerate(m.blocks):
            x = block(x)
            acts.append(x)
            if i == last:
                pre_pool = x
            x = m.pool(x)
        pooled = m.reduce(x)
        h = m.dense(torch.flatten(pooled, 1))
        logits = m.cls(h)
        size = torch.sigmoid(m.box(h))
        p = torch.softmax(torch.flatten(m.heat(pre_pool), 1), 1)
        xy = torch.stack([(p * m.grid_x).sum(1), (p * m.grid_y).sum(1)], 1)
        r = int(round(p.shape[1] ** 0.5))
        return logits, torch.cat([xy, size], 1), p.reshape(-1, r, r), acts[0], acts[1], acts[2], pooled, h


EXPLAIN_OUTPUTS = ['logits', 'box', 'heatmap', 'block1', 'block2', 'block3', 'pooled', 'hidden']


def export_explain(model, path):
    deploy._utf8_stdout()
    ex = Explain(model.eval()).eval()
    x = torch.zeros(1, 1, 64, 64)
    torch.onnx.export(ex, (x,), path, input_names=['image'], output_names=EXPLAIN_OUTPUTS,
                      dynamic_shapes={'x': {0: torch.export.Dim('batch', min=1, max=64)}},
                      dynamo=True, opset_version=18, verbose=False, external_data=False)
    deploy.strip_onnx(path)


def architecture(model):
    """Leaf layers in execution order: name, type, output shape (batch 1), parameters, MACs."""
    rows, hooks = [], []

    def hook(name):
        def f(mod, inp, out):
            o = out if isinstance(out, torch.Tensor) else out[0]
            n_par = sum(p.numel() for p in mod.parameters(recurse=False))
            macs = 0
            if isinstance(mod, nn.Conv2d):
                macs = (o.numel() // o.shape[0]) * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            elif isinstance(mod, nn.Linear):
                macs = mod.in_features * mod.out_features
            desc = type(mod).__name__
            if isinstance(mod, nn.Conv2d):
                desc = f'Conv2d {mod.in_channels}->{mod.out_channels}, {mod.kernel_size[0]}x{mod.kernel_size[1]}' + \
                       (f', groups {mod.groups}' if mod.groups > 1 else '')
            elif isinstance(mod, nn.Linear):
                desc = f'Linear {mod.in_features}->{mod.out_features}'
            elif isinstance(mod, nn.MaxPool2d):
                desc = 'MaxPool 2x2'
            elif isinstance(mod, nn.AdaptiveAvgPool2d):
                desc = f'AdaptiveAvgPool -> {mod.output_size}x{mod.output_size}'
            rows.append({'layer': name, 'type': desc, 'output_shape': list(o.shape[1:]), 'parameters': n_par, 'MACs': macs})
        return f

    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0 and not isinstance(mod, nn.Identity):
            hooks.append(mod.register_forward_hook(hook(name)))
    with torch.no_grad():
        model.eval()(torch.zeros(1, 1, 64, 64))
    for h in hooks:
        h.remove()
    if getattr(model, 'softargmax', False):
        n = model.grid_x.numel()
        rows.append({'layer': 'softargmax', 'type': f'softmax over {n} heat-map cells, expected (x, y)',
                     'output_shape': [2], 'parameters': 0, 'MACs': 2 * n})
    return rows


def metrics_for(name, cfg, frozen):
    per_run = pd.read_csv(os.path.join(fe.OUT, 'test_results_per_run.csv'))
    summ = pd.read_csv(os.path.join(fe.OUT, 'test_summary.csv')).set_index('config')
    dep = pd.read_csv(os.path.join(fe.OUT, 'test_deployed_models.csv')).set_index('file')
    bench = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_benchmark.csv')).set_index('config')
    keys = ['class_accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75']
    if name.endswith('int8'):          # the quantised files' own validation; only the seed-0 file was tested
        q = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_int8_validation.csv'))
        q = q[q.config == cfg]
        out = {'validation': {**{k: round(float(q[f'onnx_int8_{k}'].mean()), 4) for k in keys},
                              'mean_IoU_sd': round(float(q['onnx_int8_mean_IoU'].std()), 4), 'seeds': int(len(q)),
                              'source': 'outputs/phase4/phase4_int8_validation.csv: dev-split ONNX INT8 files, mean over '
                                        'seeds; used for the INT8 decision'}}
    else:
        v = report.summary_row(cfg)
        out = {'validation': {**{k: round(v[f'{k}_mean'], 4) for k in keys}, 'mean_IoU_sd': round(v['mean_IoU_sd'], 4),
                              'seeds': v['n_seeds'],
                              'source': 'dev split (5000 train / 1000 validation), mean over seeds; used for selection'},
               'test_three_seed_mean': {**{k: round(summ.loc[cfg, f'{k}_mean'], 4) for k in keys},
                                        'mean_IoU_sd': round(summ.loc[cfg, 'mean_IoU_sd'], 4),
                                        'seeds': int(summ.loc[cfg, 'n_seeds']),
                                        'source': 'outputs/final/test_summary.csv (single logged test evaluation)'}}
    file = dict((n, f) for n, _, f, *_ in APP_MODELS)[name]
    if file in dep.index:
        r = dep.loc[file]
        out['test_this_file'] = {**{k: round(float(r[k]), 4) for k in keys},
                                 'source': 'outputs/final/test_deployed_models.csv (this exact file)'}
    else:
        r = per_run[(per_run.config == cfg) & (per_run.seed == 0)].iloc[0]
        out['test_this_file'] = {**{k: round(float(r[k]), 4) for k in keys},
                                 'source': 'outputs/final/test_results_per_run.csv, seed 0 (the checkpoint this file '
                                           'was exported from; ONNX output checked equal to it)'}
    if cfg in bench.index:
        kind = 'int8' if name.endswith('int8') else 'fp32'
        out['latency_ms'] = {'median': round(float(bench.loc[cfg, f'onnx_{kind}_median_ms']), 3),
                             'p95': round(float(bench.loc[cfg, f'onnx_{kind}_p95_ms']), 3),
                             'source': 'outputs/phase4/phase4_benchmark.csv: ONNX Runtime, batch 1, 1 thread, '
                                       'Ryzen 5 7600X (same architecture, dev seed-0 weights)'}
    return out


def main():
    frozen = fe.load_frozen()
    os.makedirs(EXTRA, exist_ok=True)
    X = make_shapes(64, seed=DEMO_SEED)[0]
    entries = {}
    for name, cfg, file, src, label, role in APP_MODELS:
        path = os.path.join(ROOT, *file.split('/'))
        if src == 'full_s0':
            ck = fe.model_file(cfg, 0)
            want = frozen['configurations'][cfg]['sha256']['0']
            if fe.sha256(ck) != want:
                sys.exit(f'{cfg}: frozen checkpoint changed; refusing to export')
            model, _ = load_model(ck)
            deploy.export_onnx(model, path)
            src_rel, src_sha = os.path.relpath(ck, ROOT).replace('\\', '/'), want
        else:
            src_path = os.path.join(ROOT, *src.split('/'))
            src_sha = fe.sha256(src_path)
            if frozen['deployed_files'][src] != src_sha or frozen['deployed_files'][file] != fe.sha256(path):
                sys.exit(f'{src} or {file} differs from the frozen deployed file; refusing')
            model, _ = load_model(src_path)
            src_rel = src
        lt, bt = predict(model, X, 'cpu')
        lo, bo = deploy.onnx_predict(path, X)
        check = {'images': f'make_shapes(64, seed={DEMO_SEED})', 'max_abs_box_diff_px': float(np.abs(bo - bt).max() * 64),
                 'class_agreement': float((lo.argmax(1) == lt.argmax(1)).mean())}
        if not name.endswith('int8') and (check['max_abs_box_diff_px'] > 1e-3 or check['class_agreement'] < 1):
            sys.exit(f'{name}: ONNX output differs from PyTorch: {check}')
        c = experiments.get(cfg)
        entries[name] = {'file': file, 'label': label, 'role': role, 'config': cfg, 'title': c['title'], 'seed': 0,
                         'trained_on': 'all 6000 training images (make_shapes(6000, seed=0))',
                         'quantised': name.endswith('int8'), 'parameters': count_parameters(model),
                         'MACs': count_macs(model), 'bytes': os.path.getsize(path), 'sha256': fe.sha256(path),
                         'source_checkpoint': src_rel, 'source_sha256': src_sha, 'check_vs_pytorch': check,
                         'model_config': c['model'], 'training': {'loss': c['loss'], 'optim': c['optim'],
                                                                  'distill': c['distill']},
                         'architecture': architecture(model), 'metrics': metrics_for(name, cfg, frozen)}
        print(f"{name:<17} {entries[name]['bytes']:>9,} B  check {check}")
    # explain model
    rec_pt = os.path.join(MODELS, 'recommended.pt')
    model, _ = load_model(rec_pt)
    epath = os.path.join(EXTRA, 'recommended_explain.onnx')
    export_explain(model, epath)
    import onnxruntime as ort
    s = ort.InferenceSession(epath, providers=['CPUExecutionProvider'])
    outs = s.run(None, {'image': X[:8]})
    lo, bo = deploy.onnx_predict(os.path.join(MODELS, 'recommended.onnx'), X[:8])
    diff = float(np.abs(outs[1] - bo).max() * 64)
    if diff > 1e-3 or not np.array_equal(outs[0].argmax(1), lo.argmax(1)):
        sys.exit(f'explain model differs from recommended.onnx (max box difference {diff} px)')
    explain = {'file': 'models/extra/recommended_explain.onnx', 'sha256': fe.sha256(epath), 'bytes': os.path.getsize(epath),
               'source_checkpoint': 'models/recommended.pt', 'outputs': {o.name: o.shape[1:] for o in s.get_outputs()},
               'meaning': {'heatmap': 'softmax weights of the 16 x 16 soft-argmax heat map (sum 1); the predicted centre '
                                      'is their weighted mean position',
                           'block1': 'block 1 output (16 channels, 64 x 64, after ReLU, before pooling)',
                           'block2': 'block 2 output (32 channels, 32 x 32)',
                           'block3': 'block 3 output (64 channels, 16 x 16; the heat map is a 1 x 1 convolution of it)',
                           'pooled': 'block 3 after 2 x 2 max pooling and 2 x 2 average pooling (64 x 2 x 2)',
                           'hidden': 'dense layer (80 values) shared by the class head and the size head'},
               'check_vs_recommended_onnx_px': diff}
    print(f'explain           {explain["bytes"]:>9,} B  max box difference vs recommended.onnx {diff:.2e} px')
    rec = json.load(open(os.path.join(ROOT, 'outputs', 'phase4', 'selection.json'), encoding='utf-8'))
    cfg_out = {
        'schema': 1,
        'name': 'ShapeVision AI model registry',
        'default': 'recommended',
        'selection': {'recommended': rec['recommended'], 'rule': rec['reason'], 'int8_deployed': rec['int8_deployed']},
        'classes': ['circle', 'square', 'triangle'],
        'input': {'name': 'image', 'dtype': 'float32', 'shape': ['N', 1, 64, 64],
                  'scale': 'shapes.make_shapes: background about 0.15 (noise SD 0.08), objects 0.5-0.8 brighter, '
                           'clipped to [0, 1.2]; no normalisation layer',
                  'uploads': 'photos are converted by shapevision_ai/preprocess.py: greyscale, square (pad or crop), '
                             '64 x 64, bright-object polarity, background -> 0.15, bright pixels -> 0.80'},
        'outputs': {'logits': '(N, 3) class scores; softmax gives probabilities',
                    'box': '(N, 4) xc, yc, w, h as fractions of the image; multiply by 64 for pixels; pixel (row r, '
                           'column c) is centred at (c, r)'},
        'runtime': {'engine': 'onnxruntime (CPUExecutionProvider)', 'opset': 18, 'threads': 1},
        'models': entries,
        'explain': explain,
        'provenance': 'All metrics are copied from recorded results (outputs/final, outputs/phase4, run records). '
                      'The test set was evaluated once, after the freeze; nothing here re-evaluates it.',
    }
    with open(CONFIG, 'w', encoding='utf-8') as f:
        json.dump(cfg_out, f, indent=1)
    print('wrote', os.path.relpath(CONFIG, ROOT))


def refresh_metrics():
    """Rewrite only the recorded metrics in model_config.json; no export, every model file untouched."""
    frozen = fe.load_frozen()
    with open(CONFIG, encoding='utf-8') as f:
        cfg = json.load(f)
    for name, config, *_ in APP_MODELS:
        cfg['models'][name]['metrics'] = metrics_for(name, config, frozen)
    with open(CONFIG, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=1)
    print('metrics refreshed in', os.path.relpath(CONFIG, ROOT))


if __name__ == '__main__':
    refresh_metrics() if '--metrics' in sys.argv[1:] else main()
