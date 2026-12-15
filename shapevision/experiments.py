"""Registry of every experiment configuration (the single source of truth).

    python -m shapevision.experiments          write configs/phase*/<name>.json for every entry
    python -m shapevision.experiments --check  fail if a JSON file differs from the registry

Every configuration is the controlled baseline plus explicit changes. 'reference' names the
configuration it must be compared with (one change at a time). Configurations with
trainable=False reuse the runs of 'derived_from' (e.g. early stopping = the best validation epoch
of an existing run; square boxes = post-processing of existing predictions).
Phase 3 and 4 entries are appended after the Phase 2 / 3 decisions, with the evidence they rely on.
"""
import copy
import json
import os
import sys

from .losses import DEFAULT_LOSS
from .models import DEFAULT_MODEL
from .train import DEFAULT_OPTIM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, 'configs')

BASE = {'name': None, 'phase': None, 'category': None, 'title': '', 'hypothesis': '', 'reference': None,
        'trainable': True, 'derived_from': None,
        'model': dict(DEFAULT_MODEL), 'loss': dict(DEFAULT_LOSS), 'optim': dict(DEFAULT_OPTIM),
        'augment': {'hflip': False, 'vflip': False, 'noise_sd': 0.0, 'contrast': None},
        'select': 'last', 'patience': None, 'distill': None, 'full_epochs': None,
        'postprocess': {'square': False}}

REGISTRY = {}


def _merge(base, changes):
    for k, v in changes.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def add(name, phase, category, title, hypothesis, reference=None, base=None, **changes):
    if name in REGISTRY:
        raise KeyError(f'duplicate configuration {name}')
    cfg = copy.deepcopy(REGISTRY[base] if base else BASE)
    for key in ('trainable', 'derived_from', 'select', 'patience', 'full_epochs'):
        if base and key not in changes:          # inherit the training set-up, not the bookkeeping flags
            cfg[key] = BASE[key] if key in ('trainable', 'derived_from') else cfg[key]
    _merge(cfg, changes)
    cfg.update({'name': name, 'phase': phase, 'category': category, 'title': title,
                'hypothesis': hypothesis, 'reference': reference})
    REGISTRY[name] = cfg
    return cfg


def get(name):
    if name not in REGISTRY:
        raise KeyError(f'unknown configuration {name!r}')
    return copy.deepcopy(REGISTRY[name])


# ------------------------------------------------------------------------------------------------
# Phase 2: individual enhancements, each ONE change from its reference (3 seeds each)
# ------------------------------------------------------------------------------------------------
add('p2_baseline', 2, 'reference', 'Controlled baseline (baseline.py recipe, dev split)',
    'Reference for every Phase 2 comparison: same model, loss, optimiser and 6 epochs as baseline.py.')
add('p2_epochs30', 2, 'training', '30 epochs instead of 6',
    'The baseline is undertrained: the per-seed best test epoch in Phase 1 was 5 or 6 of 6.',
    reference='p2_baseline', optim={'epochs': 30})
add('p2_earlystop', 2, 'training', 'Early stopping: keep the best validation epoch of p2_epochs30',
    'Selecting the epoch with the highest validation mean IoU guards against late overfitting.',
    reference='p2_epochs30', base='p2_epochs30', select='best', trainable=False, derived_from='p2_epochs30',
    full_epochs=28)   # median best validation epoch of the 5 p2_epochs30 dev runs (30, 27, 26, 28, 29)
add('p2_cosine', 2, 'training', 'Cosine learning-rate decay to 0 over the 6 epochs',
    'Large constant steps leave the weights noisy at the end; decaying the step size averages the noise out.',
    reference='p2_baseline', optim={'schedule': 'cosine'})
add('p2_adamw', 2, 'training', 'AdamW with decoupled weight decay 0.05 (30 epochs)',
    'Weight decay regularises the 524k-weight dense layer when training is long enough to overfit.',
    reference='p2_epochs30', base='p2_epochs30', optim={'name': 'adamw', 'weight_decay': 0.05})
for w in (1, 2, 10, 20):
    add(f'p2_boxw{w}', 2, 'loss', f'Box-loss weight {w} instead of 5',
        'The weight 5 was chosen by hand; it sets how strongly the shared layers serve the box head.',
        reference='p2_baseline', loss={'l1_weight': float(w)})
add('p2_giou', 2, 'loss', 'GIoU loss (weight 2) instead of smooth-L1',
    'An IoU loss optimises the evaluation measure directly and is scale-invariant, so small objects count as much as large ones.',
    reference='p2_baseline', loss={'l1_weight': 0.0, 'iou_type': 'giou', 'iou_weight': 2.0})
add('p2_diou', 2, 'loss', 'DIoU loss (weight 2) instead of smooth-L1',
    'DIoU adds a normalised centre-distance penalty; centre errors dominate the baseline IoU loss.',
    reference='p2_baseline', loss={'l1_weight': 0.0, 'iou_type': 'diou', 'iou_weight': 2.0})
add('p2_sl1_giou', 2, 'loss', 'Smooth-L1 (5) + GIoU (2), as in DETR',
    'Smooth-L1 gives strong gradients for small coordinate errors and GIoU aligns training with IoU.',
    reference='p2_baseline', loss={'iou_type': 'giou', 'iou_weight': 2.0})
add('p2_bn', 2, 'architecture', 'BatchNorm after every convolution',
    'Normalised activations give a better-conditioned, faster optimisation in the same 6 epochs.',
    reference='p2_baseline', model={'batchnorm': True})
add('p2_coordconv', 2, 'architecture', 'CoordConv: x and y coordinate channels added to the input',
    'Explicit coordinates make absolute position directly available to the convolutions (Liu et al., 2018).',
    reference='p2_baseline', model={'coordconv': True})
add('p2_softargmax', 2, 'architecture', 'Spatial soft-argmax centre head (16x16 heat map)',
    'The centre becomes a weighted average of heat-map positions: translation-equivariant and sub-pixel.',
    reference='p2_baseline', model={'centre': 'softargmax'})
add('p2_hflip', 2, 'data', 'Horizontal flips (p = 0.5, x-centre -> 63/64 - x-centre)',
    'Every mirrored image is a valid sample of the generator, which doubles the effective training data.',
    reference='p2_baseline', augment={'hflip': True})
add('p2_hvflip', 2, 'data', 'Horizontal and vertical flips (p = 0.5 each)',
    'Tests the Phase 1 warning: vertical flips create upside-down triangles that never occur in the data.',
    reference='p2_baseline', augment={'hflip': True, 'vflip': True})
add('p2_square', 2, 'post-processing', 'Square boxes: w = h = mean(predicted w, h)',
    'Every true box is square (Task 1), so averaging the two size estimates removes aspect-ratio errors.',
    reference='p2_baseline', base='p2_baseline', postprocess={'square': True}, trainable=False,
    derived_from='p2_baseline')


# ------------------------------------------------------------------------------------------------
# Phase 3, stage A: forward selection on the 30-epoch reference R = p2_epochs30 (one change each,
# 3 seeds). Chosen on 15 Dec 2026 from the Phase 2 validation results (docs/PHASE_2_RESULTS.md, Sec. 7):
# the kept changes, plus re-tests whose Phase 2 failure was tied to the 6-epoch budget.
# ------------------------------------------------------------------------------------------------
add('p3_cos', 3, 'training', 'R + cosine learning-rate decay over the 30 epochs',
    'At a constant learning rate, validation IoU fluctuates by about 0.02 from epoch to epoch (Phase 2); decaying the step removes this end-of-training noise.',
    reference='p2_epochs30', base='p2_epochs30', optim={'schedule': 'cosine'})
add('p3_sa', 3, 'architecture', 'R + soft-argmax centre head',
    'Kept in Phase 2 (+0.046 at 6 epochs); tests whether the gain survives longer training.',
    reference='p2_epochs30', base='p2_epochs30', model={'centre': 'softargmax'})
add('p3_giou', 3, 'loss', 'R + GIoU loss (weight 2) instead of smooth-L1',
    'Kept in Phase 2 (+0.035 at 6 epochs); tests whether the gain survives longer training.',
    reference='p2_epochs30', base='p2_epochs30', loss={'l1_weight': 0.0, 'iou_type': 'giou', 'iou_weight': 2.0})
add('p3_sl1giou', 3, 'loss', 'R + smooth-L1 (5) + GIoU (2)',
    'Best IoU loss in Phase 2 but failed the accuracy guard before classification had converged; at 30 epochs accuracy converges.',
    reference='p2_epochs30', base='p2_epochs30', loss={'iou_type': 'giou', 'iou_weight': 2.0})
add('p3_hflip', 3, 'data', 'R + horizontal flips',
    'At 30 epochs the validation box loss levels off while the training loss keeps falling; extra (mirrored) data targets this gap.',
    reference='p2_epochs30', base='p2_epochs30', augment={'hflip': True})
add('p3_cos_bn', 3, 'architecture', 'R + cosine + BatchNorm (BatchNorm is the change; reference p3_cos)',
    'BatchNorm failed through a train/eval mismatch while the weights changed fast at a constant learning rate; a decaying learning rate lets the running statistics settle.',
    reference='p3_cos', base='p3_cos', model={'batchnorm': True})


# ------------------------------------------------------------------------------------------------
# Phase 3, stage B: combination of the stage-A keeps and leave-one-out ablation (5 seeds).
# Stage A (vs R, 3 seeds): cosine +0.019, soft-argmax +0.037, GIoU +0.027, smooth-L1 + GIoU +0.032
# (all keep); horizontal flips +0.008 (inconclusive); BatchNorm with cosine -0.021 (reject).
# Main combination uses smooth-L1 + GIoU (higher stage-A mean, a third of GIoU's seed SD); the
# GIoU-only combination is run as the alternative. Chosen before any combination result was seen.
# ------------------------------------------------------------------------------------------------
add('p3_comb', 3, 'combination', 'C = R + cosine + soft-argmax + smooth-L1 + GIoU',
    'If the stage-A gains are roughly additive, C should exceed every single change.',
    reference='p2_epochs30', base='p2_epochs30', optim={'schedule': 'cosine'}, model={'centre': 'softargmax'},
    loss={'iou_type': 'giou', 'iou_weight': 2.0})
add('p3_comb_giou', 3, 'combination', 'C with GIoU only (smooth-L1 removed)',
    'Alternative loss for the combination; GIoU alone was also kept in stage A.',
    reference='p3_comb', base='p3_comb', loss={'l1_weight': 0.0})
add('p3_comb_hflip', 3, 'combination', 'C + horizontal flips',
    'Flips were inconclusive alone; tests whether extra mirrored data helps the stronger combined model.',
    reference='p3_comb', base='p3_comb', augment={'hflip': True})
add('p3_loo_cos', 3, 'ablation', 'C without cosine decay (constant learning rate)',
    'Leave-one-out: measures the contribution of cosine decay inside the combination.',
    reference='p3_comb', base='p3_comb', optim={'schedule': 'constant'})
add('p3_loo_sa', 3, 'ablation', 'C without soft-argmax (dense-layer centre)',
    'Leave-one-out: measures the contribution of the soft-argmax head inside the combination.',
    reference='p3_comb', base='p3_comb', model={'centre': 'regress'})
add('p3_loo_giou', 3, 'ablation', 'C without GIoU (smooth-L1 only)',
    'Leave-one-out: measures the contribution of the GIoU term inside the combination.',
    reference='p3_comb', base='p3_comb', loss={'iou_type': None, 'iou_weight': 0.0})

# ------------------------------------------------------------------------------------------------
# Phase 3, stage C: targeted hyper-parameter search around C, one change at a time (2 seeds;
# the best three are then completed to 5 seeds and judged with the decision rule).
# ------------------------------------------------------------------------------------------------
for _name, _title, _changes in [
        ('p3_hp_ep60', '60 epochs instead of 30', {'optim': {'epochs': 60}}),
        ('p3_hp_lr2e3', 'learning rate 0.002 instead of 0.001', {'optim': {'lr': 2e-3}}),
        ('p3_hp_lr5e4', 'learning rate 0.0005 instead of 0.001', {'optim': {'lr': 5e-4}}),
        ('p3_hp_bs32', 'batch size 32 instead of 64', {'optim': {'batch_size': 32}}),
        ('p3_hp_bs128', 'batch size 128 instead of 64', {'optim': {'batch_size': 128}}),
        ('p3_hp_giou1', 'GIoU weight 1 instead of 2', {'loss': {'iou_weight': 1.0}}),
        ('p3_hp_giou4', 'GIoU weight 4 instead of 2', {'loss': {'iou_weight': 4.0}}),
        ('p3_hp_l1w10', 'smooth-L1 weight 10 instead of 5', {'loss': {'l1_weight': 10.0}}),
        ('p3_hp_wide', 'channels 32-64-128 instead of 16-32-64', {'model': {'channels': [32, 64, 128]}}),
        ('p3_hp_deep', 'two 3x3 convolutions per block', {'model': {'convs_per_block': 2}})]:
    add(_name, 3, 'tuning', f'C with {_title}',
        'Targeted search: one hyper-parameter of C changed; chosen on validation only.',
        reference='p3_comb', base='p3_comb', **_changes)

# ------------------------------------------------------------------------------------------------
# Phase 3, stage D: combination of the stage-C finalists. Screening (2 seeds, paired with C):
# deep +0.019, 60 epochs +0.012, batch 32 +0.010 (top 3); wide +0.009, lr 0.002 +0.008, others <= 0.
# Defined 15 Dec 2026 19:22, before the finalists' seed-2 runs (launched together, see the plan).
# ------------------------------------------------------------------------------------------------
add('p3_d', 3, 'teacher', 'C + two convolutions per block + 60 epochs + batch size 32',
    'The three finalists act on different things (depth = capacity; epochs and batch size = more optimisation '
    'steps), so part of their gains should add up.',
    reference='p3_comb', base='p3_comb', model={'convs_per_block': 2}, optim={'epochs': 60, 'batch_size': 32})


# ------------------------------------------------------------------------------------------------
# Phase 4: compact students, trained with C's 30-epoch recipe (DEVELOPMENT_PLAN.md, Section 4
# amendments). Every student keeps the soft-argmax centre head: the centre then comes from a heat
# map, so the dense part can pool position away (adaptive average pooling) and shrink. The two
# ablations remove soft-argmax from the 25k student to test exactly that (with and without CoordConv,
# which re-injects position when the features are pooled). Defined on 15 Dec 2026, before any run.
# ------------------------------------------------------------------------------------------------
STUDENT_BASE = dict(DEFAULT_MODEL, centre='softargmax')
STUDENTS = [
    ('p4_s150', 'Student ~150k: 16-32-64 trunk, 4x4 average-pooled grid, dense 128',
     {'pool_grid': 4, 'hidden': 128}),
    ('p4_s75', 'Student ~75k: 16-32-64 trunk, 4x4 pooled grid, dense 48', {'pool_grid': 4, 'hidden': 48}),
    ('p4_s50', 'Student ~45k: 16-32-64 trunk, 2x2 pooled grid, dense 80', {'pool_grid': 2, 'hidden': 80}),
    ('p4_s25', 'Student ~25k: 16-32-64 trunk, global average pooling, dense 32', {'pool_grid': 1, 'hidden': 32}),
    ('p4_d25', 'Student ~26k: deep narrow trunk 8-16-40 (two 3x3 convs per block), GAP, dense 32',
     {'channels': [8, 16, 40], 'convs_per_block': 2, 'pool_grid': 1, 'hidden': 32}),
    ('p4_n7', 'Student ~7k: narrow trunk 8-16-32, GAP, dense 32',
     {'channels': [8, 16, 32], 'pool_grid': 1, 'hidden': 32}),
    ('p4_sep', 'Student ~6k: depthwise-separable blocks 2-3 (16-32-64), GAP, dense 32',
     {'separable': True, 'pool_grid': 1, 'hidden': 32}),
]
for _name, _title, _arch in STUDENTS:
    add(_name, 4, 'student', _title,
        'Size ladder: how much of the teacher-level accuracy survives at this parameter budget when trained directly.',
        base='p3_comb', model=dict(STUDENT_BASE, **_arch))
add('p4_s25_regress', 4, 'ablation', 'p4_s25 without soft-argmax (centre from the pooled dense features)',
    'With global average pooling the dense head no longer knows where features are, so a regressed centre should fail.',
    reference='p4_s25', base='p4_s25', model={'centre': 'regress'})
add('p4_s25_regress_cc', 4, 'ablation', 'p4_s25_regress + CoordConv input channels',
    'Coordinate channels let the pooled features encode position again, partly restoring the regressed centre.',
    reference='p4_s25_regress', base='p4_s25_regress', model={'coordconv': True})

# Knowledge distillation (plan, Section 5): the same student and recipe plus soft teacher logits
# (KL x T^2, T = 4) and the teacher's boxes (smooth-L1, weight 5). Teacher: outputs/phase3/teacher.json
# (p3_d, chosen on validation on 15 Dec 2026); a dev student learns from the dev teacher (seed 0),
# a full-data student from the full-data teacher, so validation images are never seen through it.
TEACHER = 'p3_d'
KD = {'teacher': {'config': TEACHER, 'split': 'same', 'seed': 0}, 'T': 4.0, 'alpha_cls': 1.0, 'alpha_box': 5.0,
      'beta': 0.05}
for _student in ['p4_s50', 'p4_s25', 'p4_d25', 'p4_n7', 'p4_sep']:
    add(f'{_student}_kd', 4, 'distilled', f'{_student} distilled from the teacher ({TEACHER})',
        'Soft labels carry class similarity and the teacher boxes are a smoother target than the labels, so a '
        'small student should get closer to the teacher than when trained on the ground truth alone.',
        reference=_student, base=_student, distill=KD)

# Amendment (15 Dec 2026, after the direct-training results and before any distilled run): the
# global-average-pooled students often stall on a cross-entropy plateau near ln 3 (chance) for most
# or all of training (e.g. p4_s25 seeds: accuracy 0.44 / 0.76 / 0.98), while the box losses keep
# improving. Box terms (smooth-L1 x5 + GIoU x2) dominate the gradient; one change: class weight 5.
for _student in ['p4_s25', 'p4_d25', 'p4_n7', 'p4_sep']:
    add(f'{_student}_cls5', 4, 'student', f'{_student} with classification-loss weight 5 instead of 1',
        'A larger cross-entropy weight should move the pooled students off the chance-level plateau.',
        reference=_student, base=_student, loss={'cls_weight': 5.0})

# Plan amendment (Section 4, 19:12): the training changes kept in stage C (60 epochs, batch size 32)
# are tested once, as a single change on the selected student. Chosen on 15 Dec 2026 from the dev
# results above: p4_s50. Correction, recorded the same evening: the choice was made with "the best
# model" read as the best *student* (0.936). phase4_report.py, written before Phase 4, compares with
# the best model overall, the teacher (0.959); under that reading no student met the rule, and p4_s50
# is the Pareto choice instead: the smallest model on the front with accuracy >= 0.99 and mean IoU
# >= 0.90 (p4_s25 and p4_d25 fail the accuracy guard; no distilled or class-weighted student
# qualifies under either reading).
SELECTED_STUDENT = 'p4_s50'
add(f'{SELECTED_STUDENT}_long', 4, 'student', f'{SELECTED_STUDENT} with 60 epochs and batch size 32',
    'The stage C training changes (more optimisation steps) helped the teacher; the student may be '
    'under-trained in the same way.',
    reference=SELECTED_STUDENT, base=SELECTED_STUDENT, optim={'epochs': 60, 'batch_size': 32})


def config_path(cfg):
    return os.path.join(CONFIG_DIR, f"phase{cfg['phase']}", f"{cfg['name']}.json")


def write_configs(check=False):
    stale = []
    for cfg in REGISTRY.values():
        path = config_path(cfg)
        text = json.dumps(cfg, indent=2) + '\n'
        if check:
            if not os.path.exists(path) or open(path, encoding='utf-8').read() != text:
                stale.append(path)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
    return stale


if __name__ == '__main__':
    if '--check' in sys.argv:
        bad = write_configs(check=True)
        print('configs up to date' if not bad else 'stale: ' + ', '.join(bad))
        sys.exit(1 if bad else 0)
    write_configs()
    print(f'wrote {len(REGISTRY)} configurations to {CONFIG_DIR}')
