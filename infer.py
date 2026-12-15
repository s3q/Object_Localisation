"""Offline inference with a trained model: CPU only, no internet, no training data needed.

    python infer.py                                          # 8 new demo images, recommended model (ONNX FP32)
    python infer.py --model models/teacher.onnx --n 16       # another ONNX file
    python infer.py --model models/teacher.pt                # PyTorch checkpoint (needs the research environment)
    python infer.py --npy my_images.npy                      # your own images: (N, 64, 64) or (N, 1, 64, 64)
    python infer.py --image photo.png                        # a picture (converted as described in the dashboard)
    python infer.py --save outputs/inference_demo.png        # PNG with the boxes (predicted: blue, true: green)

ONNX files run through the deployment engine (shapevision_ai: numpy + ONNX Runtime + Pillow). The same engine
also powers `python -m shapevision_ai` and the dashboard. .pt checkpoints written by shapevision/train.py
run with PyTorch.

Demo images come from an exact replica of shapes.make_shapes with seed 2026. That seed is neither the
training seed (0) nor the test seed (1), so the demo never touches the test set.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from shapevision_ai import synthetic                                    # noqa: E402
from shapevision_ai.cli import print_table                              # noqa: E402
from shapevision_ai.engine import Engine, ModelError, Prediction, softmax   # noqa: E402
from shapevision_ai.preprocess import UploadError, load_upload          # noqa: E402

DEFAULT_MODEL = os.path.join(ROOT, 'models', 'recommended.onnx')   # FP32: INT8 failed its rule (docs/PHASE_4_RESULTS.md)
DEMO_SEED = 2026


def load_predictor(path, threads=1):
    """predict(X) -> (class scores (N, 3), boxes (N, 4) as xc, yc, w, h in [0, 1]) for an .onnx or .pt file."""
    if not path.endswith('.pt'):
        eng = Engine(path, threads=threads)
        return lambda X: tuple(eng.run(X)[k] for k in ('logits', 'box'))
    import torch
    from shapevision.models import load_model
    torch.set_num_threads(threads)
    model, _ = load_model(path, 'cpu')

    def predict(X):
        with torch.inference_mode():
            logits, boxes = model(torch.as_tensor(np.asarray(X, np.float32)))
        return logits.numpy(), boxes.numpy()
    return predict


def torch_prediction(path, X, y, B, threads):
    """A .pt research checkpoint, run with PyTorch, wrapped in the engine's result type."""
    import torch
    from shapevision.models import load_model
    torch.set_num_threads(threads)
    model, _ = load_model(path, 'cpu')
    with torch.inference_mode():
        model(torch.as_tensor(X[:1]))                                   # warm-up
        t0 = time.perf_counter()
        logits, boxes = model(torch.as_tensor(X))
        ms = (time.perf_counter() - t0) * 1000
    return Prediction(os.path.basename(path), softmax(logits.numpy()).astype(np.float32), boxes.numpy(), ms,
                      y if y is None else np.asarray(y), B)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=DEFAULT_MODEL, help='.onnx or .pt model file')
    ap.add_argument('--npy', help='images to classify (.npy array on the generator scale)')
    ap.add_argument('--image', help='a picture file (PNG, JPEG, ...)')
    ap.add_argument('--n', type=int, default=8, help='number of demo images')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--save', help='write a PNG with the predicted boxes')
    args = ap.parse_args()
    if not os.path.exists(args.model):
        sys.exit(f'model file not found: {args.model}')
    try:
        if args.npy or args.image:
            f = args.npy or args.image
            with open(f, 'rb') as fh:
                src = load_upload(fh.read(), f)
            X, y, B = src['X'], src['y'], src['B']
            for s in src['steps']:
                print('preprocessing:', s)
            for w in src['warnings']:
                print('note:', w)
        else:
            X, y, B, _ = synthetic.make_batch(args.n, DEMO_SEED)
        if args.model.endswith('.pt'):
            pred = torch_prediction(args.model, X, y, B, args.threads)
        else:
            eng = Engine(args.model, threads=args.threads)
            eng.predict(X[:1])                                          # warm-up
            pred = eng.predict(X, y, B)
    except (ModelError, UploadError, ValueError) as e:
        sys.exit(f'error: {e}')
    s = pred.summary()
    print(f'model: {os.path.relpath(args.model, ROOT)}   {pred.n} image(s) in {s["latency_ms_batch"]:.1f} ms '
          f'({s["latency_ms_per_image"]:.2f} ms per image, batch of {pred.n}, {args.threads} thread(s))')
    print_table(pred)
    if 'mean_IoU' in s:
        where = f'seed {DEMO_SEED}, not the test set' if not (args.npy or args.image) else 'annotations from the file'
        print(f"accuracy {s['accuracy']:.3f}, mean IoU {s['mean_IoU']:.3f} ({where})")
    if args.save:
        from shapevision_ai.render import grid
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        grid(X, pred, args.save)
        print('saved', args.save)


if __name__ == '__main__':
    main()
