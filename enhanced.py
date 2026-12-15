"""ShapeVision enhanced pipeline, end to end: the counterpart of baseline.py.

    python enhanced.py                       # teacher + recommended lightweight model, ONNX FP32 + INT8
    python enhanced.py --only recommended    # skip the teacher if the recommended model needs none
    python enhanced.py --threads 6 --seed 0 --out outputs/enhanced

Steps (all with the settings frozen after Phases 2-4; nothing is chosen here):
  1. data: the same 6000 training images as baseline.py (make_shapes(6000, seed=0));
  2. train the high-accuracy teacher (TEACHER_CONFIG) on all 6000 images;
  3. train the recommended lightweight model (RECOMMENDED_CONFIG), distilled from that teacher when
     its configuration says so;
  4. export the lightweight model to ONNX and quantise it to INT8 (calibration: 500 training images);
  5. evaluate on the 1000 test images (make_shapes(1000, seed=1)) with the four metrics of
     baseline.py. The test set opens only after the decisions are frozen
     (python final_evaluation.py --freeze); each access is logged in outputs/final/.

The project's own models were trained on Modal T4 GPUs with modal_train.py (same code, data and
seeds); this script reproduces them on any machine (GPU if available, else CPU). The recommended
model needs no teacher, so `--only recommended` trains just the 44k-parameter model.

The configurations are defined in shapevision/experiments.py (configs/phase*/<name>.json);
their selection on validation data is documented in docs/PHASE_3_RESULTS.md and docs/PHASE_4_RESULTS.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from shapevision import data, deploy, experiments               # noqa: E402
from shapevision.metrics import count_macs, predict, summarise  # noqa: E402
from shapevision.models import count_parameters, load_model     # noqa: E402
from shapevision.train import train_run                         # noqa: E402

TEACHER_CONFIG = 'p3_d'               # Phase 3 teacher (outputs/phase3/teacher.json)
RECOMMENDED_CONFIG = 'p4_s50_long'    # Phase 4 recommended model (outputs/phase4/selection.json)


def show(name, m, extra=''):
    print(f"{name:<28} accuracy {m['class_accuracy']:.4f}  mean IoU {m['mean_IoU']:.4f}  "
          f"IoU>=0.5 {m['IoU_ge_0.5']:.4f}  IoU>=0.75 {m['IoU_ge_0.75']:.4f}  {extra}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', choices=['teacher', 'recommended'], help='train only one of the two models')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=0, help='CPU threads (default: PyTorch default)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'enhanced'))
    args = ap.parse_args()
    if not (TEACHER_CONFIG and RECOMMENDED_CONFIG):
        sys.exit('TEACHER_CONFIG / RECOMMENDED_CONFIG are not set yet (they are fixed after Phase 4).')
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    rec_cfg = experiments.get(RECOMMENDED_CONFIG)
    needs_teacher = bool(rec_cfg['distill'])
    print(f'torch {torch.__version__}, {torch.get_num_threads()} threads, seed {args.seed}')

    results, teacher = {}, None
    log = lambda msg: print(msg, flush=True)                                   # noqa: E731
    if args.only != 'recommended' or needs_teacher:
        t_cfg = experiments.get(TEACHER_CONFIG)
        print(f'\n[1] teacher {TEACHER_CONFIG}: {t_cfg["title"]}')
        t0 = time.time()
        r = train_run(t_cfg, args.seed, 'full', run_dir=os.path.join(args.out, 'teacher'), resume=False, log=log)
        teacher, _ = load_model(os.path.join(args.out, 'teacher', 'model.pt'))
        results['teacher'] = {'train_time_s': r['train_time_s'], 'wall_s': time.time() - t0,
                              'parameters': count_parameters(teacher)}
    if args.only != 'teacher':
        print(f'\n[2] recommended {RECOMMENDED_CONFIG}: {rec_cfg["title"]}')
        t0 = time.time()
        r = train_run(rec_cfg, args.seed, 'full', run_dir=os.path.join(args.out, 'recommended'), resume=False,
                      teacher=teacher if needs_teacher else None, log=log)
        student, _ = load_model(os.path.join(args.out, 'recommended', 'model.pt'))
        results['recommended'] = {'train_time_s': r['train_time_s'], 'wall_s': time.time() - t0,
                                  'parameters': count_parameters(student), 'MACs': count_macs(student)}
        print('\n[3] ONNX export and INT8 quantisation')
        Xtr = data.load_split('full')['train'][0]
        fp32 = os.path.join(args.out, 'recommended.onnx')
        int8 = os.path.join(args.out, 'recommended_int8.onnx')
        print('  exporter:', deploy.export_onnx(student, fp32))
        deploy.quantize_int8(fp32, int8, Xtr[:500])
        for p in (fp32, int8):
            print(f'  {os.path.basename(p)}: {os.path.getsize(p) / 1024:.1f} KB')

    print('\n[4] test evaluation')
    try:
        X, y, B = data.load_test('enhanced.py end-to-end run')
    except PermissionError as e:
        print(' ', e)
        X = None
    if X is not None:
        if teacher is not None:
            m, _ = summarise(*predict(teacher, X, 'cpu'), y, B)
            results['teacher']['test'] = m
            show('teacher (PyTorch FP32)', m, f"{results['teacher']['parameters']:,} params")
        if args.only != 'teacher':
            m, _ = summarise(*predict(student, X, 'cpu'), y, B)
            results['recommended']['test'] = m
            show('recommended (PyTorch FP32)', m, f"{results['recommended']['parameters']:,} params")
            for tag, p in [('ONNX FP32', fp32), ('ONNX INT8', int8)]:
                m, _ = summarise(*deploy.onnx_predict(p, X), y, B)
                results['recommended'][f'test_{tag}'] = m
                show(f'recommended ({tag})', m, f'{os.path.getsize(p) / 1024:.1f} KB')
    for k, v in results.items():
        print(f"{k}: training {v['train_time_s']:.1f} s ({torch.get_num_threads()} threads)")
    with open(os.path.join(args.out, 'enhanced_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1, default=float)


if __name__ == '__main__':
    main()
