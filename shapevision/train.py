"""Config-driven training loop shared by run_experiments.py (local), modal_train.py (cloud) and
enhanced.py (final model).

One run = one configuration + one torch seed + one split ('dev' = 5000 train / 1000 validation,
'full' = all 6000 training images, no validation). The loop follows baseline.py step by step:
torch.manual_seed(seed) -> build the model -> every epoch torch.randperm(n).split(batch) -> Adam
step on cross-entropy + 5 x smooth-L1. With the default configuration the weights after every step
are identical to baseline.py (tests/test_models.py). Options are switched on only by the config:
learning-rate schedule, AdamW, augmentation, IoU losses, distillation, early stopping and the
choice of the checkpoint (last or best validation epoch).

Checkpoints: last.pt (model + optimizer + random-number states) is written after every epoch, so an
interrupted run continues exactly where it stopped; it is deleted when the run has finished.
The finished run leaves model.pt (selected weights), metrics.json and, for dev runs,
val_predictions.npz.
"""
import copy
import hashlib
import json
import math
import os
import platform
import time

import numpy as np
import torch

from .data import augment, fingerprint, load_split
from .losses import detection_loss, distillation_loss, loss_config
from .metrics import predict, square_boxes, summarise
from .models import build_model, count_parameters

DEFAULT_OPTIM = {'name': 'adam', 'lr': 1e-3, 'weight_decay': 0.0, 'batch_size': 64, 'epochs': 6,
                 'schedule': 'constant', 'warmup_epochs': 0, 'min_lr': 0.0}


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def set_determinism():
    """Deterministic kernels where PyTorch has them (warn instead of failing where it has not),
    and full float32 precision (no TF32) so that GPU types do not silently change the arithmetic."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    for flag in ('matmul', 'cudnn'):
        try:
            if flag == 'matmul':
                torch.backends.cuda.matmul.allow_tf32 = False
            else:
                torch.backends.cudnn.allow_tf32 = False
        except Exception:      # newer PyTorch versions may manage precision differently
            pass


def pick_device(device=None):
    if device in (None, 'auto'):
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def lr_at(step, total_steps, steps_per_epoch, o):
    """Learning rate for optimisation step `step` (0-based): optional linear warm-up, then
    constant or cosine decay from lr to min_lr over the remaining steps (Loshchilov & Hutter, 2017)."""
    warm = int(round(o.get('warmup_epochs', 0) * steps_per_epoch))
    if step < warm:
        return o['lr'] * (step + 1) / warm
    if o.get('schedule', 'constant') == 'cosine':
        t = (step - warm) / max(1, total_steps - warm)
        return o.get('min_lr', 0.0) + 0.5 * (o['lr'] - o.get('min_lr', 0.0)) * (1 + math.cos(math.pi * t))
    return o['lr']


def make_optimizer(model, o):
    if o['name'] == 'adam':
        return torch.optim.Adam(model.parameters(), o['lr'], weight_decay=o.get('weight_decay', 0.0))
    if o['name'] == 'adamw':
        return torch.optim.AdamW(model.parameters(), o['lr'], weight_decay=o['weight_decay'])
    raise ValueError(f"unknown optimiser {o['name']!r}")


def _save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)          # atomic: a crash never leaves a half-written checkpoint


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def evaluate(model, X, y, B, loss_cfg, device):
    """Metrics, losses, class scores and boxes on one image set (eval mode, no gradients)."""
    logits, boxes = predict(model, X, device)
    m, _ = summarise(logits, boxes, y, B)
    with torch.no_grad():
        _, parts = detection_loss(torch.from_numpy(logits), torch.from_numpy(boxes),
                                  torch.tensor(np.asarray(y)), torch.tensor(np.asarray(B)), loss_cfg)
    m.update({f'loss_{k}': float(v) for k, v in parts.items()})
    return m, logits, boxes


def train_run(cfg, seed, split='dev', run_dir=None, device='auto', resume=True, teacher=None,
              subset=None, log=print):
    """Train one configuration with one seed; return a metrics dictionary (also saved to run_dir).
    teacher: model used for distillation when cfg['distill'] is set. subset: (n_train, n_val) to
    shorten a run (tests only)."""
    t_start = time.time()
    device = pick_device(device)
    set_determinism()
    opt_cfg = {**DEFAULT_OPTIM, **(cfg.get('optim') or {})}
    loss_cfg = loss_config(cfg.get('loss'))
    aug = cfg.get('augment') or {}
    use_aug = bool(aug.get('hflip') or aug.get('vflip') or aug.get('noise_sd', 0) > 0 or aug.get('contrast'))
    distill = cfg.get('distill')
    if distill and teacher is None:
        raise ValueError('this configuration needs a teacher model for distillation')

    data = load_split(split)
    (Xtr, ytr, Btr), val = data['train'], data['val']
    val_idx = data['val_idx']
    if subset:
        Xtr, ytr, Btr = Xtr[:subset[0]], ytr[:subset[0]], Btr[:subset[0]]
        if val is not None:
            val, val_idx = tuple(a[:subset[1]] for a in val), val_idx[:subset[1]]
    epochs = cfg['full_epochs'] if (split == 'full' and cfg.get('full_epochs')) else opt_cfg['epochs']
    select = cfg.get('select', 'last') if val is not None else 'last'
    patience = cfg.get('patience') if val is not None else None
    data_fp = fingerprint(Xtr, ytr, Btr)

    Xt = torch.tensor(np.asarray(Xtr), device=device)
    yt = torch.tensor(np.asarray(ytr), device=device)
    Bt = torch.tensor(np.asarray(Btr), device=device)
    torch.manual_seed(seed)                                  # as baseline.py: seed, then build the model
    model = build_model(cfg.get('model')).to(device)
    opt = make_optimizer(model, opt_cfg)
    aug_gen = torch.Generator().manual_seed(10_000 + seed)   # separate stream: augmentation never shifts the data order
    n, bs = len(Xt), opt_cfg['batch_size']
    steps_per_epoch = math.ceil(n / bs)
    total_steps = epochs * steps_per_epoch

    t_cache = None
    if distill and not use_aug:            # fixed inputs: compute the teacher's outputs once, not every epoch
        with torch.no_grad():
            outs = [teacher(Xt[i:i + 1000]) for i in range(0, n, 1000)]
        t_cache = (torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs]))

    history, best, start_epoch, train_time = [], {'epoch': 0, 'mean_IoU': -1.0}, 0, 0.0
    best_state, chash = None, config_hash(cfg)
    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, 'last.pt') if run_dir else None
    best_path = os.path.join(run_dir, 'best.pt') if run_dir else None
    if last_path and resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=True)
        if (ck['config_hash'], ck['seed'], ck['split'], ck['epochs']) == (chash, seed, split, epochs):
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            history, best, start_epoch, train_time = ck['history'], ck['best'], ck['epoch'], ck['train_time']
            torch.set_rng_state(ck['rng_cpu'])
            aug_gen.set_state(ck['rng_aug'])
            if device.startswith('cuda') and ck.get('rng_cuda') is not None:
                torch.cuda.set_rng_state_all(ck['rng_cuda'])
            log(f'  resumed from the checkpoint after epoch {start_epoch}')

    stop_reason, lr = 'completed', opt_cfg['lr']
    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.perf_counter()
        sums, nb = {}, 0
        for k, j in enumerate(torch.randperm(n).split(bs)):  # data order from torch's global generator, as baseline.py
            lr = lr_at(epoch * steps_per_epoch + k, total_steps, steps_per_epoch, opt_cfg)
            for g in opt.param_groups:
                g['lr'] = lr
            j = j.to(device)
            xb, yb, bb = Xt[j], yt[j], Bt[j]
            if use_aug:
                xb, bb = augment(xb, bb, aug, aug_gen)
            logits, box = model(xb)
            loss, parts = detection_loss(logits, box, yb, bb, loss_cfg)
            if distill:
                if t_cache is not None:
                    t_logits, t_box = t_cache[0][j], t_cache[1][j]
                else:
                    with torch.no_grad():
                        t_logits, t_box = teacher(xb)
                kd, kd_parts = distillation_loss(logits, box, t_logits, t_box, distill)
                loss = loss + kd
                parts.update(kd_parts)
            opt.zero_grad()
            loss.backward()
            opt.step()
            parts['total'] = loss.detach()
            for key, v in parts.items():
                sums[key] = sums.get(key, 0) + v
            nb += 1
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        train_time += time.perf_counter() - t0
        row = {'epoch': epoch + 1, 'lr_last': lr, 'train_time_s': round(train_time, 3)}
        row.update({f'train_{k}': float(v) / nb for k, v in sums.items()})
        if val is not None:
            m, _, _ = evaluate(model, *val, loss_cfg, device)
            row.update({f'val_{k}': v for k, v in m.items()})
            if m['mean_IoU'] > best['mean_IoU']:
                best = {'epoch': epoch + 1, **m}
                best_state = _cpu_state(model)
                if best_path:
                    _save({'model': best_state}, best_path)
        history.append(row)
        if last_path:
            _save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch + 1,
                   'history': history, 'best': best, 'train_time': train_time, 'config_hash': chash,
                   'seed': seed, 'split': split, 'epochs': epochs, 'rng_cpu': torch.get_rng_state(),
                   'rng_aug': aug_gen.get_state(),
                   'rng_cuda': torch.cuda.get_rng_state_all() if device.startswith('cuda') else None},
                  last_path)
        msg = f"  epoch {epoch + 1:3d}/{epochs}  loss {row['train_total']:.4f}"
        if val is not None:
            msg += f"  val acc {row['val_class_accuracy']:.3f}  mIoU {row['val_mean_IoU']:.4f}  IoU>=.75 {row['val_IoU_ge_0.75']:.3f}"
        log(msg)
        if patience and epoch + 1 - best['epoch'] >= patience:
            stop_reason = f'early stop: no validation improvement for {patience} epochs'
            break

    out = {'config': cfg.get('name'), 'config_hash': chash, 'seed': seed, 'split': split,
           'device': device, 'gpu': torch.cuda.get_device_name() if device.startswith('cuda') else None,
           'cpu': platform.processor() or platform.machine(), 'threads': torch.get_num_threads(),
           'platform': 'modal' if os.environ.get('MODAL_TASK_ID') else 'local',
           'concurrent_runs': int(os.environ.get('SV_CONCURRENT_RUNS', '1')),   # runs sharing this machine
           'torch': torch.__version__, 'numpy': np.__version__,
           'data_fingerprint': data_fp, 'n_train': n, 'n_val': 0 if val is None else len(val[0]),
           'parameters': count_parameters(model), 'epochs_planned': epochs, 'epochs_run': len(history),
           'stop_reason': stop_reason, 'select': select, 'best_epoch': best['epoch'],
           'train_time_s': round(train_time, 3), 'history': history}
    last_state = _cpu_state(model)
    arrays = {}
    if val is not None:
        m_last, lg_last, bx_last = evaluate(model, *val, loss_cfg, device)
        if best['epoch'] == len(history) or best_state is None and not (best_path and os.path.exists(best_path)):
            m_best, lg_best, bx_best = m_last, lg_last, bx_last
            best_state = best_state or last_state
        else:
            if best_state is None:                           # resumed run: the best weights are on disk
                best_state = torch.load(best_path, map_location='cpu', weights_only=True)['model']
            model.load_state_dict(best_state)
            m_best, lg_best, bx_best = evaluate(model, *val, loss_cfg, device)
        use_best = select == 'best'
        lg, bx = (lg_best, bx_best) if use_best else (lg_last, bx_last)
        out.update({'selected_epoch': best['epoch'] if use_best else len(history),
                    'val': m_best if use_best else m_last, 'val_last': m_last, 'val_best': m_best,
                    'val_square': summarise(lg, square_boxes(bx), *val[1:])[0]})
        arrays = {'val_idx': val_idx, 'logits_last': lg_last, 'boxes_last': bx_last,
                  'logits_best': lg_best, 'boxes_best': bx_best}
        selected_state = best_state if use_best else last_state
    else:
        out['selected_epoch'] = len(history)
        selected_state = last_state
    out['wall_time_s'] = round(time.time() - t_start, 3)
    out['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')

    model_file = {'model_cfg': model.cfg, 'state_dict': selected_state, 'config': cfg.get('name'),
                  'seed': seed, 'split': split, 'epoch': out['selected_epoch']}
    if run_dir:
        _save(model_file, os.path.join(run_dir, 'model.pt'))
        if arrays:
            np.savez_compressed(os.path.join(run_dir, 'val_predictions.npz'), **arrays)
        with open(os.path.join(run_dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2)
        with open(os.path.join(run_dir, 'metrics.json'), 'w', encoding='utf-8') as f:   # written last = "done" marker
            json.dump(out, f, indent=2)
        for p in (last_path, best_path):
            if p and os.path.exists(p):
                os.remove(p)
    out['_model_file'] = model_file
    out['_arrays'] = arrays
    return out


def clean_result(result):
    """The JSON-serialisable part of a train_run result."""
    return {k: v for k, v in result.items() if not k.startswith('_')}


def copy_config(cfg, **changes):
    c = copy.deepcopy(cfg)
    c.update(changes)
    return c
