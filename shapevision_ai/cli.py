"""Command line for offline inference (numpy + ONNX Runtime + Pillow; no PyTorch, no network).

    python -m shapevision_ai models                          # registered models and their status
    python -m shapevision_ai predict                         # 8 new synthetic images (seed 2026), default model
    python -m shapevision_ai predict --n 16 --seed 7 --save demo.png
    python -m shapevision_ai predict --image photo.png drawing.jpg [--json]
    python -m shapevision_ai predict --npz annotated.npz     # 'X' plus optional 'y' / 'B' -> accuracy and IoU
    python -m shapevision_ai predict --model teacher --npy images.npy
    python -m shapevision_ai benchmark [--model recommended] [--repeats 500]

--model takes a registered name (see `models`) or a path to an .onnx file. Synthetic images come from
an exact replica of shapes.make_shapes; seeds 0 and 1 (training and test images) are refused.
"""
import argparse
import json
import os
import sys

import numpy as np

from . import synthetic
from .engine import CLASSES, Engine, InputError, ModelError, Registry, corners_px
from .preprocess import UploadError, load_upload

DEMO_SEED = 2026


def get_engine(model, threads, config=None):
    if model and model.lower().endswith('.onnx'):
        return Engine(model, os.path.basename(model), threads)
    reg = Registry(config)
    return reg.engine(model or reg.default, threads)


def print_table(pred, out=None):
    out = out or sys.stdout
    head = f"{'#':>3}  {'class':<9}{'p':>6}   box (x0, y0, x1, y1) in pixels"
    if pred.true_labels is not None:
        head += '   true class'
    if pred.true_boxes is not None:
        head += '     IoU'
    print(head, file=out)
    for i in range(pred.n):
        r = pred.row(i)
        b = r['box_px']
        line = f"{i:>3}  {r['class']:<9}{r['confidence']:6.3f}   ({b['x0']:5.1f}, {b['y0']:5.1f}, {b['x1']:5.1f}, {b['y1']:5.1f})"
        if 'true_class' in r:
            line += f"   {r['true_class']:<10}"
        if 'iou' in r:
            line += f"  {r['iou']:6.3f}"
        print(line, file=out)


def cmd_models(args):
    reg = Registry(args.config)
    print(f"{'name':<18}{'status':<12}{'file':<40}description")
    for name, m in reg.models.items():
        mark = ' (default)' if name == reg.default else ''
        print(f"{name:<18}{reg.status(name):<12}{m['file']:<40}{m['label']}{mark}")
    return 0


def cmd_predict(args):
    eng = get_engine(args.model, args.threads, args.config)
    sources = []
    if args.image:
        for f in args.image:
            with open(f, 'rb') as fh:
                sources.append((os.path.basename(f), load_upload(fh.read(), f, invert=args.invert, fit=args.fit)))
    for f in [args.npy, args.npz]:
        if f:
            with open(f, 'rb') as fh:
                sources.append((os.path.basename(f), load_upload(fh.read(), f)))
    if not sources:
        X, y, B, _ = synthetic.make_batch(args.n, args.seed)
        sources.append((f'synthetic seed {args.seed}', {'X': X, 'y': y, 'B': B, 'kind': 'synthetic',
                                                        'steps': [], 'warnings': [], 'info': f'{args.n} images'}))
    results = []
    for name, src in sources:
        pred = eng.predict(src['X'], src['y'], src['B'])
        results.append((name, src, pred))
    if args.json:
        print(json.dumps([{'source': n, 'kind': s['kind'], 'preprocessing': s['steps'], 'warnings': s['warnings'] + p.warnings,
                           'summary': p.summary(), 'predictions': [p.row(i) for i in range(p.n)]}
                          for n, s, p in results], indent=1))
    else:
        for name, src, pred in results:
            s = pred.summary()
            print(f"\n{name} ({src['info']}) - model {eng.name}: {pred.n} image(s), {s['latency_ms_batch']:.2f} ms "
                  f"({s['latency_ms_per_image']:.3f} ms per image, {eng.threads} thread)")
            for st in src['steps']:
                print(f'  preprocessing: {st}')
            for w in src['warnings'] + pred.warnings:
                print(f'  note: {w}')
            print_table(pred)
            if 'mean_IoU' in s:
                print(f"accuracy {s.get('accuracy', float('nan')):.3f}, mean IoU {s['mean_IoU']:.3f}, IoU >= 0.5 "
                      f"{s['IoU_ge_0.5']:.3f}, IoU >= 0.75 {s['IoU_ge_0.75']:.3f}"
                      + ('  (synthetic images, not the test set)' if src['kind'] == 'synthetic' else ''))
    if args.save:
        from .render import grid
        if len(results) > 1:
            print('note: --save writes the first source only')
        grid(results[0][1]['X'], results[0][2], args.save)
        print('saved', args.save)
    return 0


def cmd_benchmark(args):
    eng = get_engine(args.model, args.threads, args.config)
    X, *_ = synthetic.make_batch(1, DEMO_SEED)
    r = eng.latency(X, repeats=args.repeats)
    print(f"{eng.name}: median {r['median_ms']:.3f} ms, p95 {r['p95_ms']:.3f} ms, mean {r['mean_ms']:.3f} ms "
          f"(batch 1, {r['threads']} thread, {r['repeats']} runs)")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog='python -m shapevision_ai', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', help='model_config.json (default: models/model_config.json)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('models', help='list the registered models')
    p = sub.add_parser('predict', help='classify and localise images')
    p.add_argument('--model', help='registered name or .onnx path (default: the recommended model)')
    p.add_argument('--image', nargs='+', help='image files (PNG, JPEG, BMP, GIF, TIFF, WebP)')
    p.add_argument('--npy', help='.npy array of 64 x 64 images on the generator scale')
    p.add_argument('--npz', help=".npz with 'X' and optional true labels 'y' and boxes 'B'")
    p.add_argument('--n', type=int, default=8, help='number of synthetic images when no file is given')
    p.add_argument('--seed', type=int, default=DEMO_SEED, help='synthetic-image seed (0 and 1 are refused)')
    p.add_argument('--invert', default='auto', choices=['auto', 'yes', 'no'], help='photo polarity (default auto)')
    p.add_argument('--fit', default='pad', choices=['pad', 'crop'], help='non-square photos: pad or crop')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--json', action='store_true', help='print JSON instead of a table')
    p.add_argument('--save', help='write a PNG with the boxes (predicted: blue; true: green, dashed)')
    b = sub.add_parser('benchmark', help='batch-1 CPU latency')
    b.add_argument('--model')
    b.add_argument('--repeats', type=int, default=500)
    b.add_argument('--threads', type=int, default=1)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, 'invert', None) in ('yes', 'no'):
        args.invert = args.invert == 'yes'
    try:
        return {'models': cmd_models, 'predict': cmd_predict, 'benchmark': cmd_benchmark}[args.cmd](args)
    except (ModelError, InputError, UploadError, ValueError, OSError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2


__all__ = ['main', 'CLASSES', 'corners_px']
