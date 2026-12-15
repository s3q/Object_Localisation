"""ECCE4216 Case Study 6 - Task 3: reproduce the baseline with the ORIGINAL, unchanged baseline.py.

Run from the project folder (inside the virtual environment):
    python reproduce_baseline.py                                  # runs `python baseline.py` twice
    python reproduce_baseline.py --runs 3                         # more repeat runs
    python reproduce_baseline.py --runs 0 --seeds 0 1 2 3 4       # only the seed-sensitivity study

What it does (baseline.py itself is never edited):
  1. records the environment (Python, packages, CPU, threads) and SHA-256 checksums of
     baseline.py and shapes.py;
  2. runs `python baseline.py` in a separate process, saves its console output and a copy of
     outputs/baseline_results.json for every run, and checks whether repeated runs agree;
  3. compares the measured metrics with the lecturer's reference values (Section 3 of the brief);
  4. optional (--seeds): runs the same unchanged file with another PyTorch seed. Only the model's
     initial weights and the mini-batch order change; the images are identical. This measures the
     normal run-to-run variation of the baseline. Nothing is tuned or selected with these runs.
Outputs: outputs/baseline/  (run logs, per-run JSON, environment.json, reference_results.json,
         comparison.csv, seed_sensitivity.csv / .json)
"""
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'outputs', 'baseline')
METRICS = ['class accuracy', 'mean IoU', 'IoU >= 0.5', 'IoU >= 0.75']   # keys used by baseline.py
EPOCH_LINE = re.compile(r'epoch (\d+): accuracy ([\d.]+)\s+mean IoU ([\d.]+)')

# Lecturer's reference values, copied from Project_Brief.md (Section 3) and from row 0 of the
# results_template.csv provided with the project (a copy is kept in outputs/baseline/).
REFERENCE = {
    'source': 'Project_Brief.md Section 3; row 0 of the original results_template.csv',
    'hardware': 'laptop CPU (model not stated)',
    'class accuracy': 1.0,
    'mean IoU': 0.8305,            # the brief rounds this to 0.831
    'IoU >= 0.5': 0.99,
    'IoU >= 0.75': 0.874,
    'training time (s)': 35,       # "about 35 s training on a laptop CPU"
    'parameters': 548615,
}

# SHA-256 of the files exactly as provided, recorded at the start of Phase 1 (2026-12-15).
ORIGINAL_SHA256 = {
    'baseline.py': '1f4f7f199a2fc99086ceef7b99cff6a84dc482ff92ba68b535abd3c5b351e1f0',
    'shapes.py': 'f2cf329289252bdc0512267ca0c82098835bbef3f4669d55b8b4d7fb6cb0ecad',
}


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def cpu_name():
    """Human-readable CPU model (falls back to platform.processor())."""
    try:
        if sys.platform == 'win32':
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        if sys.platform == 'darwin':
            return subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'unknown'


def ram_gb():
    """Installed memory in GiB, or None if it cannot be read."""
    try:
        if sys.platform == 'win32':
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ('total', 'avail', 'page_total', 'page_avail', 'virt_total', 'virt_avail', 'ext_avail')]
            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return round(status.total / 2 ** 30, 1)
        return round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30, 1)
    except Exception:
        return None


def environment():
    import torch
    return {
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'python': sys.version.split()[0], 'python_executable': sys.executable,
        'os': platform.platform(), 'cpu': cpu_name(), 'logical_cpus': os.cpu_count(), 'ram_gib': ram_gb(),
        'torch': torch.__version__, 'torch_intra_op_threads': torch.get_num_threads(),
        'torch_inter_op_threads': torch.get_num_interop_threads(),
        'torch_cpu_capability': torch.backends.cpu.get_cpu_capability(),
        'onednn_mkldnn_available': torch.backends.mkldnn.is_available(),
        'cuda_available': torch.cuda.is_available(),
        'packages': {p: version(p) for p in ('numpy', 'torch', 'matplotlib', 'pandas', 'scikit-learn')},
        'random_seeds': {'training images': 'make_shapes(6000, seed=0)', 'test images': 'make_shapes(1000, seed=1)',
                         'PyTorch (weights + batch order)': 'torch.manual_seed(0)'},
        'sha256': {name: sha256(os.path.join(ROOT, name)) for name in ORIGINAL_SHA256},
    }


def run_baseline(tag, seed=None):
    """Run baseline.py in a fresh Python process; return its results, epoch lines and console text."""
    if seed is None:                       # the official reproduction: literally `python baseline.py`
        cmd, cwd = [sys.executable, 'baseline.py'], ROOT
    else:                                  # seed study: same file, torch.manual_seed(0) -> manual_seed(seed)
        cwd = os.path.join(OUT, 'seed_runs', f'seed_{seed}')
        os.makedirs(cwd, exist_ok=True)    # baseline.py writes its outputs/ folder here, not over the official one
        code = ('import runpy, sys, torch\n'
                'original_manual_seed = torch.manual_seed\n'
                f'torch.manual_seed = lambda ignored: original_manual_seed({int(seed)})\n'
                f'sys.path.insert(0, {ROOT!r})\n'
                f'runpy.run_path({os.path.join(ROOT, "baseline.py")!r}, run_name="__main__")\n')
        cmd = [sys.executable, '-c', code]
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    wall = time.perf_counter() - start
    log_path = os.path.join(OUT, f'{tag}.log') if seed is None else os.path.join(cwd, 'console.log')
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f'# command: {" ".join(cmd) if seed is None else "python -c <seed patch> (see reproduce_baseline.py)"}\n')
        f.write(f'# working directory: {cwd}\n# wall-clock time of the whole process: {wall:.1f} s\n')
        f.write(proc.stdout)
        if proc.stderr.strip():
            f.write('\n# --- stderr ---\n' + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f'{tag} failed (exit code {proc.returncode}); see {log_path}')
    with open(os.path.join(cwd, 'outputs', 'baseline_results.json')) as f:
        results = json.load(f)
    epochs = [{'epoch': int(e), 'accuracy': float(a), 'mean IoU': float(m)} for e, a, m in EPOCH_LINE.findall(proc.stdout)]
    record = {'tag': tag, 'torch_seed': 0 if seed is None else int(seed), 'results': results,
              'epochs': epochs, 'process_wall_time_s': round(wall, 1), 'log': os.path.relpath(log_path, ROOT)}
    print(f'{tag}: ' + ', '.join(f'{k} {results[k]}' for k in METRICS + ['training time (s)']))
    return record


def write_csv(path, header, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(','.join(header) + '\n')
        for row in rows:
            f.write(','.join(str(v) for v in row) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--runs', type=int, default=2, help='number of identical runs of `python baseline.py`')
    parser.add_argument('--seeds', type=int, nargs='*', default=[], help='optional PyTorch seeds for the sensitivity study')
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    env = environment()
    for name, expected in ORIGINAL_SHA256.items():
        if env['sha256'][name] != expected:
            print(f'WARNING: {name} differs from the file provided at the start of Phase 1 (checksum mismatch).')
    env['baseline_command'] = 'python baseline.py'
    with open(os.path.join(OUT, 'environment.json'), 'w') as f:
        json.dump(env, f, indent=2)
    invocation = 'python ' + ' '.join([os.path.basename(sys.argv[0])] + sys.argv[1:])
    with open(os.path.join(OUT, 'reference_results.json'), 'w') as f:
        json.dump(REFERENCE, f, indent=2)

    # ---- 1. official reproduction: `python baseline.py`, repeated ----
    runs = [run_baseline(f'run_{k}') for k in range(1, args.runs + 1)]
    for r in runs:
        with open(os.path.join(OUT, f'{r["tag"]}_results.json'), 'w') as f:
            json.dump(r, f, indent=2)
    if runs:
        first = runs[0]
        identical = all(r['results'][m] == first['results'][m] for r in runs for m in METRICS + ['parameters']) and \
            all(r['epochs'] == first['epochs'] for r in runs)
        times = [r['results']['training time (s)'] for r in runs]
        rows = []
        for m in METRICS:
            ref, got = REFERENCE[m], first['results'][m]
            rows.append([m, ref, got, round(got - ref, 4), round((got - ref) * 1000) if m != 'mean IoU' else ''])
        rows.append(['training time (s)', REFERENCE['training time (s)'], first['results']['training time (s)'],
                     round(first['results']['training time (s)'] - REFERENCE['training time (s)'], 1), ''])
        rows.append(['parameters', REFERENCE['parameters'], first['results']['parameters'],
                     first['results']['parameters'] - REFERENCE['parameters'], ''])
        write_csv(os.path.join(OUT, 'comparison.csv'),
                  ['metric', 'reference', 'measured_run_1', 'difference', 'difference_in_test_images'], rows)
        summary = {'command': invocation, 'runs': len(runs), 'metrics_identical_across_runs': identical,
                   'training_time_s_per_run': times, 'measured_run_1': first['results'], 'reference': REFERENCE}
        with open(os.path.join(OUT, 'reproduction_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        print(f'\nRepeated runs identical (all metrics and epoch lines): {identical}; training times (s): {times}')
        print('metric,reference,measured,difference,difference in test images')
        for row in rows:
            print(','.join(str(v) for v in row))

    # ---- 2. optional seed-sensitivity study (descriptive only; nothing is selected with it) ----
    if args.seeds:
        seed_runs = [run_baseline(f'seed_{s}', seed=s) for s in args.seeds]
        rows = [[r['torch_seed']] + [r['results'][m] for m in METRICS + ['training time (s)']] for r in seed_runs]
        write_csv(os.path.join(OUT, 'seed_sensitivity.csv'),
                  ['torch_seed', 'class_accuracy', 'mean_IoU', 'IoU_ge_0.5', 'IoU_ge_0.75', 'training_time_s'], rows)
        stats = {}
        for m in METRICS:
            values = [r['results'][m] for r in seed_runs]
            mean = sum(values) / len(values)
            sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
            stats[m] = {'mean': round(mean, 4), 'sd': round(sd, 4), 'min': min(values), 'max': max(values),
                        'reference': REFERENCE[m],
                        'reference_within_min_max': min(values) <= REFERENCE[m] <= max(values)}
        with open(os.path.join(OUT, 'seed_sensitivity.json'), 'w') as f:
            json.dump({'command': invocation, 'seeds': args.seeds,
                       'note': 'Same data and code; only torch.manual_seed differs. '
                       'Evaluated on the fixed test set exactly as baseline.py does; descriptive only.',
                       'statistics': stats, 'runs': seed_runs}, f, indent=2)
        print('\nSeed sensitivity (mean, sd, min, max):')
        for m, s in stats.items():
            print(f'  {m}: {s["mean"]} +/- {s["sd"]} (min {s["min"]}, max {s["max"]}); reference {s["reference"]}')


if __name__ == '__main__':
    main()
