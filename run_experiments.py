"""Run experiment configurations locally (CPU, or a local GPU if PyTorch sees one).

    python run_experiments.py p2_baseline --seeds 0 1 2              # dev split: 5000 train / 1000 validation
    python run_experiments.py p2_bn --seeds 0 --split full           # retrain on all 6000 training images
    python run_experiments.py p2_baseline --seeds 0 --epochs 1 --smoke   # quick check in outputs/experiments/smoke/
    python run_experiments.py p3_loo_sa p3_loo_giou --seeds 0 1 2 3 4 --workers 4 --threads 3
                                                     # 4 runs at a time, 3 CPU threads each (logs in local_logs/)

Configurations are looked up by name in shapevision/experiments.py (also written to configs/).
Results go to outputs/experiments/runs/<config>/<split>_s<seed>/. A finished run is skipped
(--force retrains it); an interrupted run continues from its last epoch. The test set is never used.
The same runs can be executed in parallel cloud containers with modal_train.py.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from shapevision import experiments, runs                 # noqa: E402
from shapevision.models import load_model                  # noqa: E402
from shapevision.train import clean_result, pick_device, train_run   # noqa: E402


def teacher_path(cfg, split):
    """model.pt of the distillation teacher named in cfg['distill']['teacher']. split 'same' = the
    student's split, so a development student never learns from a teacher that saw the validation images."""
    t = cfg['distill']['teacher']
    t_split = split if t['split'] == 'same' else t['split']
    if split == 'dev' and t_split != 'dev':
        raise ValueError('a dev-split student needs a dev-split teacher (validation images must stay unseen)')
    return os.path.join(runs.run_dir(t['config'], t_split, t['seed']), 'model.pt')


def teacher_model(cfg, device, split):
    model, _ = load_model(teacher_path(cfg, split), device)
    return model


def specs(args):
    """'name' uses --seeds; 'name@3,4' gives the seeds of that configuration explicitly."""
    out = []
    for spec in args.configs:
        name, _, seeds = spec.partition('@')
        experiments.get(name)
        out.append((name, [int(s) for s in seeds.split(',')] if seeds else args.seeds))
    return out


def run_parallel(args):
    """Start one process per unfinished (configuration, seed), at most args.workers at a time.
    Configurations are started in the order given (put the longest first)."""
    kind = 'smoke' if args.smoke else 'runs'
    log_dir = os.path.join(runs.EXP_DIR, 'local_logs')
    os.makedirs(log_dir, exist_ok=True)
    jobs = []
    for name, seeds in specs(args):
        for seed in seeds:
            if runs.is_done(runs.run_dir(name, args.split, seed, kind)) and not args.force:
                continue
            cmd = [sys.executable, os.path.abspath(__file__), name, '--seeds', str(seed), '--split', args.split,
                   '--device', args.device]
            cmd += ['--threads', str(args.threads)] if args.threads else []
            cmd += ['--epochs', str(args.epochs)] if args.epochs else []
            cmd += ['--smoke'] if args.smoke else []
            cmd += ['--force'] if args.force else []
            jobs.append((f'{name}_{args.split}_s{seed}', cmd))
    print(f'{len(jobs)} run(s), {args.workers} at a time, {args.threads or "default"} threads each', flush=True)
    env = dict(os.environ, SV_CONCURRENT_RUNS=str(min(args.workers, len(jobs))), PYTHONUNBUFFERED='1')
    running, failed, t0 = [], [], time.time()
    while jobs or running:
        while jobs and len(running) < args.workers:
            tag, cmd = jobs.pop(0)
            log = open(os.path.join(log_dir, f'{tag}.log'), 'w', encoding='utf-8')
            running.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                                       env=env), log))
        time.sleep(1.0)
        for item in list(running):
            tag, proc, log = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            with open(log.name, encoding='utf-8') as f:
                last = [line.strip() for line in f if line.strip()][-1:]
            print(f"[{time.time() - t0:6.0f} s] {tag}: {'ok' if proc.returncode == 0 else 'FAILED'}  "
                  f"{last[0] if last else ''}", flush=True)
            if proc.returncode != 0:
                failed.append(tag)
    print(f'finished in {time.time() - t0:.0f} s; failed: {failed or "none"}')
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('configs', nargs='+', help="configuration names; 'name@3,4' overrides --seeds for one name")
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--split', choices=['dev', 'full'], default='dev')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--epochs', type=int, default=0, help='override the number of epochs (smoke tests)')
    ap.add_argument('--smoke', action='store_true', help='write to outputs/experiments/smoke/ instead of runs/')
    ap.add_argument('--force', action='store_true', help='retrain finished runs')
    ap.add_argument('--threads', type=int, default=0, help='CPU threads per run (default: PyTorch default)')
    ap.add_argument('--workers', type=int, default=1, help='runs in parallel, each in its own process')
    args = ap.parse_args()
    if args.workers > 1:
        return run_parallel(args)
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    kind = 'smoke' if args.smoke else 'runs'

    for name, seeds in specs(args):
        cfg = experiments.get(name)
        if not cfg['trainable'] and not (args.split == 'full' and cfg['select'] == 'best'):
            print(f'{name}: derived from {cfg["derived_from"]} (no training needed)')
            continue
        if args.split == 'full' and cfg['select'] == 'best' and not cfg['full_epochs']:
            sys.exit(f'{name}: set full_epochs (median best validation epoch) before retraining on the full split')
        if args.epochs:
            cfg['optim']['epochs'] = args.epochs
            cfg['full_epochs'] = args.epochs if cfg['full_epochs'] else None
        teacher = teacher_model(cfg, device, args.split) if cfg['distill'] else None
        for seed in seeds:
            out = runs.run_dir(name, args.split, seed, kind)
            if runs.is_done(out) and not args.force:
                print(f'{name} {args.split} seed {seed}: already finished ({os.path.relpath(out, ROOT)})')
                continue
            if args.force and runs.is_done(out):
                os.remove(os.path.join(out, 'metrics.json'))
            print(f'{name} {args.split} seed {seed} on {device}')
            t0 = time.time()
            res = clean_result(train_run(cfg, seed, args.split, run_dir=out, device=device, teacher=teacher))
            val = res.get('val') or {}
            print(f'  done in {time.time() - t0:.1f} s (training {res["train_time_s"]:.1f} s)'
                  + (f"  val mIoU {val['mean_IoU']:.4f}  IoU>=.75 {val['IoU_ge_0.75']:.3f}  acc {val['class_accuracy']:.3f}" if val else ''))


if __name__ == '__main__':
    sys.exit(main())
