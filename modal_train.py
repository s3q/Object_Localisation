"""Modal.com entry point: run experiment configurations in parallel in cloud containers
(CPU containers by default; an economical T4 or L4 GPU on request).

    modal run modal_train.py --configs p2_baseline --seeds 0 --epochs 1 --smoke     # smoke test (1 job)
    modal run modal_train.py --configs p2_bn --gpu T4                               # on a T4 GPU (needs a payment
                                                                                    # method in the Modal workspace)
    modal run modal_train.py --configs p2_baseline,p2_bn --seeds 0,1,2              # development runs
    modal run modal_train.py --configs phase2 --split full                           # all phase-2 configs, full data
    modal run modal_train.py --configs p2_bn --dry-run                               # plan and cost only
    modal run modal_train.py --download                                              # fetch finished runs

(From the project's virtual environment: .venv\\Scripts\\modal.exe run modal_train.py ...)

How it works
  * Hardware: --gpu none (default) runs on --cpu physical cores per container with a fixed thread
    count; --gpu T4 or L4 adds a GPU (the Modal workspace needs a payment method for GPUs).
  * Image: Python 3.13 with the same torch and numpy versions as the local PC. The project code
    (shapevision/ and the unchanged shapes.py) is added from this folder when a container starts.
  * Every job regenerates the training images with shapes.make_shapes and checks their SHA-256
    fingerprint against the one computed locally, so cloud runs use bit-identical data.
  * Checkpoints go to the Modal volume 'cs6-shapevision-runs' after every epoch. A retried or
    relaunched job resumes from its last epoch; a job that already finished returns the stored
    result without training again.
  * The local client writes metrics.json, model.pt, val_predictions.npz and config.json of every
    job to outputs/experiments/<runs|smoke>/<config>/<split>_s<seed>/ and logs the estimated cost
    of each batch to outputs/modal/usage_ledger.jsonl.
  * Budget guard: a launch is refused when the ledger's estimated spend plus the batch's worst
    case (every job running until its timeout, plus start-up and idle allowances) exceeds --budget.
    The ledger is an estimate: compare it with `modal billing report --for "this month"`. A workspace
    without a payment method is disabled by Modal when its free credit is used up (this happened on
    15 Dec 2026 after about 1.35 USD, with 1.00 USD of credit); everything also runs locally with
    run_experiments.py.
  * Runs are ephemeral (modal run): nothing stays deployed. The test set is never used here.
  * Credentials stay in the user's Modal configuration; this script never reads or prints them.
"""
import json
import math
import os
import subprocess
import sys
import time

import modal

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

APP_NAME = 'cs6-shapevision'
VOLUME_NAME = 'cs6-shapevision-runs'
MOUNT = '/vol'
LEDGER = os.path.join(ROOT, 'outputs', 'modal', 'usage_ledger.jsonl')
CPU_CORES, MEMORY_MIB, IDLE_S = 4.0, 4096, 10    # defaults: 4 physical cores (8 vCPU), 4 GiB, 10 s idle
STARTUP_ALLOWANCE_S = 60           # per container: image start (+ CUDA initialisation); upper estimate
FALLBACK_RATES = {'T4': 0.54, 'L4': 0.74, 'cpu_core': 0.0473, 'mem_gib': 0.00000222 * 3600}  # USD/h, 15 Dec 2026
RESULT_FILES = ('config.json', 'val_predictions.npz', 'model.pt', 'metrics.json')   # metrics.json last
BILLING_FACTOR = 1.4   # Modal's billing report was ~1.3-1.4x the container-second estimate (CPU use above the
                       # 4-core request is billed); all cost estimates and the budget guard include this factor

image = (modal.Image.debian_slim(python_version='3.13')
         .pip_install('torch==2.15.0', 'numpy==2.5.5')
         .env({'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PYTHONUNBUFFERED': '1'})
         .add_local_file(os.path.join(ROOT, 'shapes.py'), '/root/shapes.py')
         .add_local_python_source('shapevision'))
app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={MOUNT: volume}, timeout=600, cpu=CPU_CORES, memory=MEMORY_MIB,
              scaledown_window=IDLE_S, retries=modal.Retries(max_retries=1, initial_delay=5.0))
def run_job(job):
    """Train one (configuration, seed, split) in a container (GPU if one was requested, else CPU
    with a fixed number of threads); return the result files."""
    import io
    import torch
    from shapevision import data
    from shapevision.models import build_model
    from shapevision.train import train_run

    t0 = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        torch.set_num_threads(job['threads'])
    run_dir = f"{MOUNT}/{job['rel']}"
    reused = os.path.exists(os.path.join(run_dir, 'metrics.json'))
    if not reused:
        fp = data.fingerprint(*data.training_pool())
        if fp != job['data_fingerprint']:
            raise RuntimeError(f'generated data differ from the local data (fingerprint {fp[:12]})')
        teacher = None
        if job.get('teacher_bytes'):
            ck = torch.load(io.BytesIO(job['teacher_bytes']), map_location=device, weights_only=True)
            teacher = build_model(ck['model_cfg']).to(device).eval()
            teacher.load_state_dict(ck['state_dict'])
        train_run(job['config'], job['seed'], job['split'], run_dir=run_dir, device=device, resume=True,
                  teacher=teacher, log=lambda m: print(f"[{job['rel']}] {m}", flush=True))
        volume.commit()
    files = {}
    for name in RESULT_FILES:
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                files[name] = f.read()
    hw = (f"{torch.cuda.get_device_name()} (sm {'.'.join(map(str, torch.cuda.get_device_capability()))})"
          if device == 'cuda' else f'CPU, {torch.get_num_threads()} threads')
    secret = ('TOKEN', 'SECRET', 'KEY', 'PASSWORD')       # identity of the container, never credentials
    identity = {k: v for k, v in os.environ.items() if k.startswith('MODAL_') and not any(x in k for x in secret)}
    return {'rel': job['rel'], 'files': files, 'reused': reused, 'container_s': round(time.time() - t0, 2),
            'hardware': hw, 'container_identity': identity}


# ------------------------------------------------------------------------------------------------
# Local side: planning, budget guard, result download, ledger
# ------------------------------------------------------------------------------------------------
def live_rates():
    """USD per hour from `modal billing rates --json`; falls back to the rates recorded above."""
    rates = dict(FALLBACK_RATES)
    try:
        out = subprocess.run([sys.executable, '-m', 'modal', 'billing', 'rates', '--json'],
                             capture_output=True, text=True, timeout=60, check=True).stdout
        d = json.loads(out)
        rates.update({'T4': float(d['gpu_hour_cost_t4']), 'L4': float(d['gpu_hour_cost_l4']),
                      'cpu_core': float(d['cpu_hour_cost'])})
        rates['source'] = 'modal billing rates'
    except Exception as e:                                     # noqa: BLE001
        rates['source'] = f'fallback ({type(e).__name__})'
    return rates


def ledger_total():
    """Estimated spend: finished batches at their measured estimate, plus every batch that is still
    running (or crashed) at its reserved worst case, so concurrent launches cannot overspend."""
    if not os.path.exists(LEDGER):
        return 0.0
    with open(LEDGER, encoding='utf-8') as f:
        entries = [json.loads(line) for line in f if line.strip()]
    closed = {e.get('reservation') for e in entries if e.get('type', 'batch') == 'batch'}
    return (sum(e['estimated_cost_usd'] for e in entries if e.get('type', 'batch') == 'batch')
            + sum(e['worst_case_usd'] for e in entries if e.get('type') == 'reservation' and e['id'] not in closed))


def seconds_per_epoch_estimate(cfg, device):
    """Measured Modal seconds per epoch for this configuration and device type from earlier runs,
    else a cautious default (4 s per epoch on CPU, 1.5 s on GPU, scaled by the network width)."""
    from shapevision import runs
    import glob
    best = None
    for p in glob.glob(os.path.join(runs.EXP_DIR, '*', cfg['name'], '*', 'metrics.json')):
        with open(p, encoding='utf-8') as f:
            m = json.load(f)
        if m.get('platform') == 'modal' and m.get('device') == device and m.get('epochs_run'):
            spe = m['train_time_s'] / m['epochs_run'] * 1.3 + 0.2      # + validation pass
            best = spe if best is None else max(best, spe)
    width = max(cfg['model']['channels']) * cfg['model']['convs_per_block']
    return best if best is not None else (1.5 if device == 'cuda' else 4.0) * max(1.0, width / 64)


def expand_configs(spec):
    from shapevision import experiments
    names = []
    for part in [p.strip() for p in spec.split(',') if p.strip()]:
        if part.startswith('phase') and part[5:].isdigit():
            names += [n for n, c in experiments.REGISTRY.items() if c['phase'] == int(part[5:])]
        else:
            experiments.get(part)
            names.append(part)
    return list(dict.fromkeys(names))


def save_result(res, local_root):
    out = os.path.join(local_root, *res['rel'].split('/'))
    os.makedirs(out, exist_ok=True)
    for name in RESULT_FILES:                     # metrics.json is written last = finished marker
        if name in res['files']:
            with open(os.path.join(out, name), 'wb') as f:
                f.write(res['files'][name])
    return out


def download_finished(local_root):
    """Copy finished runs that exist in the volume but not locally (e.g. after a lost connection)."""
    copied = 0
    for kind in ('runs', 'smoke', 'timing'):
        try:
            entries = volume.listdir(kind, recursive=True)
        except Exception:                                      # noqa: BLE001
            continue
        for e in entries:
            if not e.path.endswith('metrics.json'):
                continue
            rel = os.path.dirname(e.path).replace('\\', '/')
            local = os.path.join(local_root, *rel.split('/'))
            if os.path.exists(os.path.join(local, 'metrics.json')):
                continue
            files = {}
            for name in RESULT_FILES:
                try:
                    files[name] = b''.join(volume.read_file(f'{rel}/{name}'))
                except Exception:                              # noqa: BLE001
                    pass
            save_result({'rel': rel, 'files': files}, local_root)
            copied += 1
            print('downloaded', rel)
    print(f'{copied} finished run(s) downloaded')


@app.local_entrypoint()
def main(configs: str = '', seeds: str = '0,1,2', split: str = 'dev', gpu: str = 'none', cpu: float = CPU_CORES,
         max_containers: int = 12, timeout: int = 0, max_jobs: int = 64, budget: float = 5.0,
         epochs: int = 0, smoke: bool = False, dry_run: bool = False, force: bool = False,
         download: bool = False, workspace: str = '', timing: bool = False):
    from shapevision import data, experiments, runs

    profile = modal.config._profile                # the profile Modal uses (names only; no credentials read)
    print(f'Modal profile in use: {profile}')
    if workspace and profile != workspace:
        sys.exit(f'REFUSED: the active Modal profile is {profile!r}, not {workspace!r} '
                 f'(modal profile activate {workspace})')

    local_root = runs.EXP_DIR
    if download:
        download_finished(local_root)
        return
    if gpu not in ('none', 'T4', 'L4'):
        sys.exit("--gpu must be 'none' (CPU containers) or one of the economical GPUs T4, L4")
    device = 'cpu' if gpu == 'none' else 'cuda'
    # timing: retrain into outputs/experiments/timing/ (same config and seed) only to measure the
    # training time on this hardware; these runs are never evaluated and never replace a model
    kind = 'smoke' if smoke else ('timing' if timing else 'runs')
    fp = data.fingerprint(*data.training_pool())
    jobs, plan = [], []
    for name in expand_configs(configs):
        cfg = experiments.get(name)
        if not cfg['trainable'] and not (split == 'full' and cfg['select'] == 'best'):
            continue                                            # derived from another configuration's runs
        if split == 'full' and cfg['select'] == 'best' and not cfg['full_epochs']:
            sys.exit(f'{name}: set full_epochs before retraining on the full split')
        if epochs:
            cfg['optim']['epochs'] = epochs
            cfg['full_epochs'] = epochs if cfg['full_epochs'] else None
        n_epochs = cfg['full_epochs'] if (split == 'full' and cfg['full_epochs']) else cfg['optim']['epochs']
        teacher_bytes = None
        if cfg['distill']:
            t = cfg['distill']['teacher']
            t_split = split if t['split'] == 'same' else t['split']
            with open(os.path.join(runs.run_dir(t['config'], t_split, t['seed']), 'model.pt'), 'rb') as f:
                teacher_bytes = f.read()
        steps_scale = (6000 if split == 'full' else 5000) / 5000
        expected = 45 + n_epochs * seconds_per_epoch_estimate(cfg, device) * steps_scale
        for seed in [int(s) for s in seeds.split(',')]:
            rel = runs.run_rel(name, split, seed, kind)
            if runs.is_done(os.path.join(local_root, *rel.split('/'))) and not force:
                continue
            jobs.append({'rel': rel, 'config': cfg, 'seed': seed, 'split': split, 'data_fingerprint': fp,
                         'teacher_bytes': teacher_bytes, 'threads': int(round(2 * cpu))})
            plan.append(expected)
    if not jobs:
        print('nothing to run: every requested run is already finished locally')
        return
    if len(jobs) > max_jobs:
        sys.exit(f'{len(jobs)} jobs exceed --max-jobs {max_jobs}; split the batch or raise the limit')

    rates = live_rates()
    per_s = BILLING_FACTOR * ((rates[gpu] if gpu != 'none' else 0.0) + cpu * rates['cpu_core']
                              + MEMORY_MIB / 1024 * rates['mem_gib']) / 3600
    job_timeout = timeout or int(max(300, math.ceil(2.5 * max(plan))))
    containers = min(len(jobs), max_containers)
    expected_cost = (sum(plan) + containers * (STARTUP_ALLOWANCE_S + IDLE_S)) * per_s
    worst_cost = (len(jobs) * job_timeout + containers * (STARTUP_ALLOWANCE_S + IDLE_S)) * per_s
    spent = ledger_total()
    hw = f'GPU {gpu} + {cpu:g} CPU cores' if gpu != 'none' else f'{cpu:g} CPU cores (no GPU)'
    print(f'{len(jobs)} job(s), {hw} per container, up to {containers} containers, timeout {job_timeout} s per job')
    print(f'rates ({rates["source"]}): ${per_s * 3600:.4f} per container-hour')
    print(f'estimated cost ${expected_cost:.3f}, worst case ${worst_cost:.3f}; '
          f'ledger so far ${spent:.3f} of the ${budget:.2f} budget')
    if spent + worst_cost > budget:
        sys.exit('REFUSED: the worst case would exceed the budget (use smaller batches, a tighter '
                 '--timeout, or ask for a larger --budget)')
    if dry_run:
        for j, e in zip(jobs, plan):
            print(f"  {j['rel']}  ~{e:.0f} s")
        return

    reservation = f'{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}'
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, 'a', encoding='utf-8') as f:
        f.write(json.dumps({'type': 'reservation', 'id': reservation, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                            'profile': profile, 'configs': configs, 'split': split, 'jobs': len(jobs),
                            'worst_case_usd': round(worst_cost, 4)}) + '\n')
    opts = {'cpu': cpu, 'memory': MEMORY_MIB, 'max_containers': max_containers, 'timeout': job_timeout}
    if gpu != 'none':
        opts['gpu'] = gpu
    fn = run_job.with_options(**opts)
    t0 = time.time()
    ok, failed, container_s, gpus, identity = 0, [], 0.0, set(), None
    for i, res in enumerate(fn.map(jobs, return_exceptions=True, order_outputs=True)):   # consumed to the end
        job = jobs[i]
        if isinstance(res, BaseException) or 'metrics.json' not in res.get('files', {}):
            failed.append({'rel': job['rel'], 'error': repr(res)[:500]})
            print(f"FAILED {job['rel']}: {repr(res)[:300]}")
            continue
        save_result(res, local_root)
        m = json.loads(res['files']['metrics.json'])
        container_s += res['container_s']
        gpus.add(res['hardware'])
        identity = identity or res.get('container_identity')
        ok += 1
        val = m.get('val') or {}
        print(f"done {job['rel']}: {res['container_s']:.0f} s in container, training {m['train_time_s']:.1f} s"
              + (f", val mIoU {val['mean_IoU']:.4f}, IoU>=.75 {val['IoU_ge_0.75']:.3f}" if val else '')
              + (' (stored result)' if res['reused'] else ''))
    wall = time.time() - t0
    est = (container_s + containers * (STARTUP_ALLOWANCE_S + IDLE_S)) * per_s
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    entry = {'type': 'batch', 'reservation': reservation, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
             'app': APP_NAME, 'profile': profile, 'container_identity': identity, 'configs': configs, 'split': split,
             'seeds': seeds, 'kind': kind, 'gpu': gpu, 'cpu_cores': cpu, 'hardware_seen': sorted(gpus),
             'jobs': len(jobs), 'ok': ok,
             'failed': failed, 'max_containers': max_containers, 'timeout_s': job_timeout,
             'sum_container_s': round(container_s, 1), 'wall_s': round(wall, 1),
             'rate_usd_per_h': round(per_s * 3600, 4), 'rates_source': rates['source'],
             'estimated_cost_usd': round(est, 4), 'cumulative_estimated_usd': round(spent + est, 4),
             'note': 'cumulative excludes batches still running at launch time'}
    with open(LEDGER, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')
    print(f'{ok}/{len(jobs)} finished in {wall:.0f} s wall time; estimated cost ${est:.3f} '
          f'(cumulative ${spent + est:.3f})')
