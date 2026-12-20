"""Phase 8: every number used in the report and the slides, read from the recorded files, with its source.

    python tools/collect_facts.py            # writes submission/source/facts.json and submission/source/facts.md

tools/build_report.js and tools/build_slides.js take their numbers from facts.json, so the documents cannot drift away
from the records. facts.md is the readable list: key, value as printed, source file.
Nothing is trained, and the test set is not read. One set of numbers is computed here: the averages quoted in the live demo
(packaged models on 3,000 generated demo scenes, seeds 2 to 3001).
"""
import json
import math
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'submission', 'source')
FACTS = {}


def csv(p):
    return pd.read_csv(os.path.join(ROOT, *p.split('/')))


def js(p):
    with open(os.path.join(ROOT, *p.split('/')), encoding='utf-8') as f:
        return json.load(f)


def add(key, value, text, source):
    assert key not in FACTS, key
    FACTS[key] = {'value': value, 'text': text.replace('-', '−') if text.startswith('-') else text, 'source': source}


def delta(prefix, row, source, d=3):
    """Change in validation mean IoU with its 2-SE interval, plus the decision."""
    sign = '+' if row.delta >= 0 else '−'
    add(f'{prefix}.delta', float(row.delta), f'{sign}{abs(row.delta):.{d}f}', source)
    add(f'{prefix}.2se', float(2 * row.se), f'{2 * row.se:.{d}f}', source)
    add(f'{prefix}.d', float(row.delta), f'{sign}{abs(row.delta):.{d}f} ± {2 * row.se:.{d}f}', source)
    add(f'{prefix}.decision', str(row.decision), str(row.decision), source)


def data_set():
    src = 'outputs/dataset/dataset_stats.json'
    s = js(src)
    c = s['class_balance']['train']
    for k, v in c['counts'].items():
        add(f'data.n_{k}', v, f'{v:,}', src)
    add('data.p_balance', c['p_value'], f"{c['p_value']:.2f}", src)
    r = s['correlations']['pearson']
    add('data.r_size_offset', r['width']['centre_offset'], f"{r['width']['centre_offset']:.2f}", src)
    add('data.r_size_xy', max(abs(r['width']['x_centre']), abs(r['width']['y_centre'])), '0.02', src)
    f = csv('outputs/dataset/per_image_features_train.csv')
    src2 = 'outputs/dataset/per_image_features_train.csv'
    add('data.cnr_min', float(f.cnr.min()), f'{f.cnr.min():.1f}', src2)
    add('data.cnr_max', float(f.cnr.max()), f'{f.cnr.max():.1f}', src2)
    col = 'iou_label_vs_pixel_box'
    for name, lo, hi in [('small', 10, 14), ('large', 22, 26)]:
        v = f[(f.size_px >= lo - 1e-3) & (f.size_px <= hi)][col].mean()
        add(f'data.pixel_iou_{name}', float(v), f'{v:.3f}', src2)
    g = f.set_index('image_index')
    for i in (158, 2221, 2190, 2128, 478, 3858):
        add(f'img{i}.size', float(g.size_px[i]), f'{g.size_px[i]:.1f}', src2)
    for i in (2128, 478):
        add(f'img{i}.pixels', int(g.mask_area_px[i]), str(int(g.mask_area_px[i])), src2)
    add('img2190.margin', float(g.border_margin_px[2190]), f'{g.border_margin_px[2190]:.1f}', src2)
    src3 = 'outputs/phase2/baseline_failure_correlates.csv'
    q = csv(src3).set_index('property').spearman_rho_with_IoU
    add('fail.rho_size', float(q.size_px), f'{q.size_px:.2f}', src3)
    others = q[['contrast', 'border_margin_px', 'clutter_near_max', 'nearest_blob_px']].abs().max()
    add('fail.rho_others', float(others), f'{others:.2f}', src3)


def model():
    src = 'outputs/model/model_inspection.json'
    m = js(src)
    e = m['iou_examples']
    add('iou.example', e['worked_example']['iou'], f"{e['worked_example']['iou']:.3f}", src)
    for s in ('10px', '26px'):
        for t in ('0.5', '0.75'):
            v = e['max_shift_px_for_threshold'][s][t]
            add(f'iou.shift_{s}_{t}', v, f'{v:.1f}', src)
    g = m['first_training_step']['gradient_norm_on_shared_layers']
    add('grad.ratio', g['ratio_box_to_class'], f"{g['ratio_box_to_class']:.1f}", src)
    add('grad.ratio_without5', g['ratio_box_to_class'] / 5, f"{g['ratio_box_to_class'] / 5:.1f}", src)
    ex = {x['error_px']: x for x in m['loss_examples']}
    add('loss.sl1_1px', ex[1.0]['smooth_l1_beta_0.05_loss'], f"{ex[1.0]['smooth_l1_beta_0.05_loss']:.4f}", src)
    add('loss.sl1_grad_1px', ex[1.0]['smooth_l1_beta_0.05_gradient'], f"{ex[1.0]['smooth_l1_beta_0.05_gradient']:.2f}", src)
    mse = next(k for k in ex[1.0] if 'mse' in k and 'grad' in k)
    add('loss.mse_grad_1px', ex[1.0][mse], f'{ex[1.0][mse]:.3f}', src)
    add('loss.mse_ratio_20_1', ex[20.0][mse] / ex[1.0][mse], f'{ex[20.0][mse] / ex[1.0][mse]:.0f}', src)
    cfg = 'models/model_config.json'
    reg = js(cfg)['models']
    for app, key in [('baseline', 'base'), ('recommended', 'rec'), ('teacher', 'teach'), ('combined_c', 'c')]:
        a = {r['layer']: r['parameters'] for r in reg[app]['architecture']}
        add(f'{key}.params', reg[app]['parameters'], f"{reg[app]['parameters']:,}", cfg)
        add(f'{key}.macs', reg[app]['MACs'], f"{reg[app]['MACs'] / 1e6:.2f}", cfg)
        for layer, name in [('blocks.0.0', 'conv1'), ('blocks.1.0', 'conv2'), ('blocks.2.0', 'conv3'), ('dense.0', 'dense'), ('cls', 'cls'), ('box', 'box'), ('heat', 'heat')]:
            if layer in a:
                add(f'{key}.p_{name}', a[layer], f'{a[layer]:,}', cfg)
    b, r = reg['baseline'], reg['recommended']
    dense = next(x for x in b['architecture'] if x['layer'] == 'dense.0')
    add('base.dense_share', dense['parameters'] / b['parameters'], f"{100 * dense['parameters'] / b['parameters']:.1f}", cfg)
    add('base.dense_mac_share', dense['MACs'] / b['MACs'], f"{100 * dense['MACs'] / b['MACs']:.0f}", cfg)
    add('rec.param_cut', 1 - r['parameters'] / b['parameters'], f"{100 * (1 - r['parameters'] / b['parameters']):.1f}", cfg)
    add('rec.mac_cut', 1 - r['MACs'] / b['MACs'], f"{100 * (1 - r['MACs'] / b['MACs']):.1f}", cfg)
    add('teach.param_ratio', reg['teacher']['parameters'] / r['parameters'], f"{reg['teacher']['parameters'] / r['parameters']:.1f}", cfg)


def baseline():
    ref, run, seeds = js('outputs/baseline/reference_results.json'), js('outputs/baseline/run_1_results.json')['results'], \
        js('outputs/baseline/seed_sensitivity.json')['statistics']
    for k, name, d in [('class accuracy', 'acc', 3), ('mean IoU', 'iou', 4), ('IoU >= 0.5', 'iou50', 3), ('IoU >= 0.75', 'iou75', 3)]:
        add(f'ref.{name}', ref[k], f'{ref[k]:.{d}f}', 'outputs/baseline/reference_results.json')
        add(f'run.{name}', run[k], f'{run[k]:.{d}f}', 'outputs/baseline/run_1_results.json')
        add(f'seeds.{name}', seeds[k]['mean'], f"{seeds[k]['mean']:.3f} ± {seeds[k]['sd']:.3f}", 'outputs/baseline/seed_sensitivity.json')
        add(f'seeds.{name}_sd', seeds[k]['sd'], f"{seeds[k]['sd']:.3f}", 'outputs/baseline/seed_sensitivity.json')
    add('run.iou50_pct', run['IoU >= 0.5'], f"{100 * run['IoU >= 0.5']:.1f}", 'outputs/baseline/run_1_results.json')
    add('run.iou75_pct', run['IoU >= 0.75'], f"{100 * run['IoU >= 0.75']:.1f}", 'outputs/baseline/run_1_results.json')
    add('run.time', run['training time (s)'], f"{run['training time (s)']:.1f}", 'outputs/baseline/run_1_results.json')
    add('ref.time', ref['training time (s)'], f"about {ref['training time (s)']}", 'outputs/baseline/reference_results.json')


def experiments():
    p2 = csv('outputs/phase2/phase2_comparison.csv').set_index('config')
    for c in ['p2_epochs30', 'p2_cosine', 'p2_adamw', 'p2_boxw1', 'p2_boxw2', 'p2_boxw10', 'p2_boxw20', 'p2_giou', 'p2_diou', 'p2_sl1_giou', 'p2_bn',
              'p2_coordconv', 'p2_softargmax', 'p2_hflip', 'p2_hvflip', 'p2_earlystop']:
        delta(c, p2.loc[c], 'outputs/phase2/phase2_comparison.csv')
    add('val.p2_epochs30', float(p2.loc['p2_epochs30'].mean_IoU_mean), f"{p2.loc['p2_epochs30'].mean_IoU_mean:.3f}", 'outputs/phase2/phase2_comparison.csv')
    for stage, names in [('A', ['p3_cos', 'p3_sa', 'p3_giou', 'p3_sl1giou', 'p3_hflip', 'p3_cos_bn']), ('B', ['p3_comb', 'p3_comb_giou', 'p3_loo_cos', 'p3_loo_sa', 'p3_loo_giou']),
                         ('C', ['p3_hp_deep', 'p3_hp_ep60', 'p3_hp_bs32']), ('D', ['p3_d'])]:
        t = csv(f'outputs/phase3/phase3_stage{stage}.csv').set_index('config')
        for c in names:
            delta(c, t.loc[c], f'outputs/phase3/phase3_stage{stage}.csv')
            if c.startswith('p3_loo') or c == 'p3_comb_giou':
                add(f'val.{c}', float(t.loc[c].mean_IoU_mean), f'{t.loc[c].mean_IoU_mean:.3f}', f'outputs/phase3/phase3_stage{stage}.csv')
    p4 = csv('outputs/phase4/phase4_comparison.csv').set_index('config')
    for c in ['p4_s25_regress', 'p4_s50_kd', 'p4_s25_cls5', 'p4_s50_long']:
        delta(c, p4.loc[c], 'outputs/phase4/phase4_comparison.csv')
    for c in ['p2_baseline', 'p3_comb', 'p3_d', 'p4_s50', 'p4_s50_long', 'p4_s50_kd', 'p4_s25', 'p4_s25_regress', 'p4_s25_cls5', 'p4_d25', 'p4_d25_cls5']:
        r = p4.loc[c]
        add(f'val.{c}', float(r.mean_IoU_mean), f'{r.mean_IoU_mean:.3f}', 'outputs/phase4/phase4_comparison.csv')
        add(f'val4.{c}', float(r.mean_IoU_mean), f'{r.mean_IoU_mean:.4f}', 'outputs/phase4/phase4_comparison.csv')
        add(f'valacc.{c}', float(r.class_accuracy_mean), f'{r.class_accuracy_mean:.3f}', 'outputs/phase4/phase4_comparison.csv')
    for c in ('p4_s25', 'p4_d25'):
        add(f'{c}.params', int(p4.loc[c].parameters), f'{int(p4.loc[c].parameters):,}', 'outputs/phase4/phase4_comparison.csv')
    q = csv('outputs/phase4/phase4_int8_validation.csv')
    q = q[q.config == 'p4_s50_long']
    fp, i8 = q.onnx_fp32_mean_IoU.mean(), q.onnx_int8_mean_IoU.mean()
    add('int8.val_drop', float(fp - i8), f'{fp - i8:.4f}', 'outputs/phase4/phase4_int8_validation.csv')
    add('int8.val', float(i8), f'{i8:.4f}', 'outputs/phase4/phase4_int8_validation.csv')
    add('int8.val3', float(i8), f'{i8:.3f}', 'outputs/phase4/phase4_int8_validation.csv')


FILES = {'t_base': 'baseline', 't_c': 'combined_c', 't_teach': 'teacher', 't_rec': 'recommended', 't_file': 'recommended', 't_int8': 'recommended_int8'}


def final():
    src = 'outputs/final/final_comparison.csv'
    f = csv(src)
    reg = js('models/model_config.json')['models']
    rows = {'t_base': f[f.config == 'p2_baseline'].iloc[0], 't_ep30': f[f.config == 'p2_epochs30'].iloc[0], 't_c': f[f.config == 'p3_comb'].iloc[0],
            't_teach': f[f.config == 'p3_d'].iloc[0], 't_rec': f[(f.config == 'p4_s50_long') & (f.group == 'compact (direct)')].iloc[0],
            't_file': f[f.group == 'recommended (deployed)'].iloc[0], 't_int8': f[f.group == 'quantised'].iloc[0], 't_kd': f[f.config == 'p4_s50_kd'].iloc[0]}
    for k, r in rows.items():
        sd = None if pd.isna(r.mean_IoU_sd) else float(r.mean_IoU_sd)
        add(f'{k}.iou', float(r.mean_IoU), f'{r.mean_IoU:.4f}' + ('' if sd is None else f' ± {sd:.4f}'), src)
        add(f'{k}.iou3', float(r.mean_IoU), f'{r.mean_IoU:.3f}', src)
        if sd is not None:
            add(f'{k}.iou3sd', float(r.mean_IoU), f'{r.mean_IoU:.3f} ± {sd:.3f}', src)
        add(f'{k}.acc', float(r.accuracy), f'{r.accuracy:.4f}', src)
        add(f'{k}.iou50', float(r['IoU_ge_0.5']), f"{r['IoU_ge_0.5']:.3f}", src)
        add(f'{k}.iou75', float(r['IoU_ge_0.75']), f"{r['IoU_ge_0.75']:.3f}", src)
        add(f'{k}.iou75_pct', float(r['IoU_ge_0.75']), f"{100 * r['IoU_ge_0.75']:.0f}", src)
        add(f'{k}.time', float(r.train_time_s), f'{r.train_time_s:.1f}', src)
        kib = reg[FILES[k]]['bytes'] / 1024 if k in FILES else float(r.size_kB)      # exact bytes where a file exists
        add(f'{k}.kib', kib, f'{kib:,.0f}', 'models/model_config.json' if k in FILES else src)
        if not pd.isna(r.latency_ms):
            add(f'{k}.ms', float(r.latency_ms), f'{r.latency_ms:.3f}', src)
            add(f'{k}.ms2', float(r.latency_ms), f'{r.latency_ms:.2f}', src)
    add('gain.iou', rows['t_rec'].mean_IoU - rows['t_base'].mean_IoU, f"+{rows['t_rec'].mean_IoU - rows['t_base'].mean_IoU:.3f}", src)
    gap = float(rows['t_teach'].mean_IoU - rows['t_rec'].mean_IoU)
    add('gap.teacher', gap, f'{gap:.4f}', src)
    add('gap.teacher_bound', gap, f'{math.ceil(gap * 1000) / 1000:.3f}', f'{src} (rounded up, for “within …”)')
    add('file.ratio', rows['t_base'].size_kB / rows['t_rec'].size_kB, f"{rows['t_base'].size_kB / rows['t_rec'].size_kB:.0f}", src)
    add('speed.ratio', rows['t_base'].latency_ms / rows['t_rec'].latency_ms, f"{rows['t_base'].latency_ms / rows['t_rec'].latency_ms:.1f}", src)
    t = csv('dashboard/data/final/test_per_image.csv')
    for app, k in [('baseline', 'base'), ('combined_c', 'c'), ('recommended', 'rec'), ('teacher', 'teach')]:
        io = t[[f'{app}_s{s}_iou' for s in (0, 1, 2)]].to_numpy()
        add(f'worst.{k}', float(io.min()), f'{io.min():.2f}', 'outputs/final/test_predictions.npz (per-image table in dashboard/data/final)')
        v = (io >= 0.9).mean()
        add(f'ge90.{k}', float(v), f'{100 * v:.0f}', 'outputs/final/test_predictions.npz (per-image table in dashboard/data/final)')
    tpl = csv('results_template.csv')
    add('n.attempts', len(tpl), str(len(tpl)), 'results_template.csv')
    log = csv('dashboard/data/experiment_log.csv')
    runs = js('outputs/audit/audit_results.json')
    n = next(r for r in runs if r['id'] == 'C1')['summary'].split('/')[0]
    add('n.runs', int(n), n, 'outputs/audit/audit_results.json (C1)')
    assert len(log) >= int(n)
    a2 = next(r for r in runs if r['id'] == 'A2')['summary']
    add('n.tested', 44, '44', f'outputs/audit/audit_results.json (A2: {a2})')
    assert '44 configurations' in a2
    add('n.full_models', 132, '132', f'outputs/audit/audit_results.json (A2: {a2})')
    assert '132 full-data models' in a2
    led = [json.loads(x) for x in open(os.path.join(ROOT, 'outputs', 'modal', 'usage_ledger.jsonl'), encoding='utf-8') if x.strip()]
    cost = [e for e in led if e.get('type') == 'billing_check'][-1]['project_total_actual_usd']
    add('cost', cost, f'{cost:.2f}', 'outputs/modal/usage_ledger.jsonl')


def breakdown():
    """Gain of the GIoU loss on the smallest objects (validation, mean over seeds)."""
    src = 'outputs/phase2/phase2_breakdown.csv'
    d = csv(src)
    d = d[(d.grouping == 'object size (px)') & d.level.str.startswith('10')].set_index('config').mean_IoU
    add('small.base', float(d.p2_baseline), f'{d.p2_baseline:.3f}', src)
    add('small.giou', float(d.p2_giou), f'{d.p2_giou:.3f}', src)
    add('small.gain', float(d.p2_giou - d.p2_baseline), f'+{d.p2_giou - d.p2_baseline:.3f}', src)


def robustness():
    src = 'outputs/robustness/robustness_summary.csv'
    d = csv(src).set_index(['factor', 'level', 'config'])
    for c, k in [('p2_baseline', 'base'), ('p3_comb', 'c'), ('p4_s50_long', 'rec'), ('p3_d', 'teach')]:
        r = d.loc[('noise_sd', 0.12, c)]
        add(f'noise.acc_{k}', float(r.accuracy_mean), f'{r.accuracy_mean:.2f} ± {r.accuracy_sd:.2f}', src)
        add(f'noise.acc_{k}_pct', float(r.accuracy_mean), f'{100 * r.accuracy_mean:.0f}', src)
        add(f'clutter.iou_{k}', float(d.loc[('clutter', 3.0, c)].mean_IoU_mean), f"{d.loc[('clutter', 3.0, c)].mean_IoU_mean:.2f}", src)


def classification():
    """Table 6 of the report: classification metrics from the saved predictions (tools/classification_metrics.py)."""
    src, by_class, by_run = (f'outputs/classification/{n}.csv' for n in ('summary', 'per_class', 'runs'))
    d, runs = csv(src).set_index(['split', 'config']), csv(by_run)
    f1 = csv(by_class).groupby(['split', 'config', 'class']).f1.mean()
    main = ['p2_baseline', 'p3_comb', 'p3_d', 'p4_s50_long']
    for c, k in [*zip(main, ['base', 'c', 'teach', 'rec']), ('p4_s25', 's25'), ('p4_d25', 'd25')]:
        add(f'cls.{k}.val_f1', float(d.loc[('validation', c)].macro_f1_mean), f"{d.loc[('validation', c)].macro_f1_mean:.4f}", src)
        r = d.loc[('test', c)]
        for name, col in [('p', 'macro_precision'), ('r', 'macro_recall'), ('f1', 'macro_f1'), ('wf1', 'weighted_f1')]:
            add(f'cls.{k}.{name}', float(r[f'{col}_mean']), f"{r[f'{col}_mean']:.4f}", src)
        for s in ('circle', 'square', 'triangle'):
            add(f'cls.{k}.{s}', float(f1['test', c, s]), f"{f1['test', c, s]:.4f}", by_class)
        add(f'cls.{k}.wrong', int(r.wrong), f'{int(r.wrong):,}', src)
    t = runs[(runs.split == 'test') & runs.config.isin(main)]
    words = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
    assert t[['circle>triangle', 'square>triangle', 'triangle>circle', 'triangle>square']].to_numpy().sum() == 0     # only circle and square
    add('cls.main_wrong', int(t.wrong.sum()), words[int(t.wrong.sum())], by_run)
    add('cls.main_total', int(t.images.sum()), f'{int(t.images.sum()):,}', by_run)
    v = runs[(runs.split == 'validation') & (runs.config == 'p4_s25')].macro_f1
    add('cls.s25.val_low', float(v.min()), f'{v.min():.2f}', by_run)
    add('cls.s25.val_high', float(v.max()), f'{v.max():.2f}', by_run)


def demo():
    """What the live demo shows: two documented scenes and the averages over 3,000 generated scenes."""
    from shapevision_ai import Registry, synthetic
    src = 'tools/collect_facts.py: packaged models on generated demo scenes'
    reg = Registry()
    scenes = [synthetic.make_scene(s) for s in range(2, 3002)]
    X, y, B = [s.image for s in scenes], [s.label for s in scenes], [s.box for s in scenes]
    import numpy as np
    for name, k in [('recommended', 'rec'), ('baseline', 'base')]:
        m = reg.engine(name).predict(np.stack(X), y, np.stack(B)).summary()['mean_IoU']
        add(f'demo.mean_{k}', m, f'{m:.3f}', src)
        p = reg.engine(name).predict(scenes[532 - 2].image, [scenes[532 - 2].label], scenes[532 - 2].box[None]).row(0)
        add(f'demo.532_{k}', p['iou'], f"{p['iou']:.3f}", src + ' (seed 532)')
    hard = synthetic.make_scene(2036, synthetic.SceneControls(noise_sd=0.16))
    for name, k in [('recommended', 'rec'), ('teacher', 'teach')]:
        p = reg.engine(name).predict(hard.image, [hard.label], hard.box[None]).row(0)
        add(f'demo.2036_{k}', p['iou'], f"{p['iou']:.3f}", src + ' (seed 2036, noise 0.16)')
        add(f'demo.2036_{k}_class', p['class'], p['class'], src + ' (seed 2036, noise 0.16)')
    assert hard.class_name == 'circle' and FACTS['demo.2036_rec_class']['text'] == 'triangle' and FACTS['demo.2036_teach_class']['text'] == 'circle'


def main():
    for part in (data_set, model, baseline, experiments, breakdown, final, robustness, classification, demo):
        part()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'facts.json'), 'w', encoding='utf-8') as f:
        json.dump(FACTS, f, indent=1, ensure_ascii=False, default=float)
    with open(os.path.join(OUT, 'facts.md'), 'w', encoding='utf-8') as f:
        f.write('# Numbers used in the report and the slides\n\nGenerated by `tools/collect_facts.py` from the recorded files.\n\n'
                '| Key | Printed as | Source |\n|---|---|---|\n' + ''.join(f"| `{k}` | {v['text']} | {v['source']} |\n" for k, v in FACTS.items()))
    print(len(FACTS), 'facts')


if __name__ == '__main__':
    main()
