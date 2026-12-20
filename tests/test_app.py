"""Dashboard: every page and control, uploads, model switching, broken models, offline use, and displayed numbers.

    python -m unittest tests.test_app          (about one minute; needs streamlit and plotly, no PyTorch)

The pages run in Streamlit's own test harness (streamlit.testing.v1.AppTest): the real app script, the real ONNX models
and the compiled data, without a browser.
"""
import contextlib
import filecmp
import io
import itertools
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    import streamlit as st
    from streamlit.testing.v1 import AppTest
except ImportError:                                                     # the research environment may lack the app packages
    raise unittest.SkipTest('streamlit is not installed (pip install -r requirements-app.txt)') from None

from shapevision_ai import synthetic                                    # noqa: E402

APP = os.path.join(ROOT, 'dashboard', 'app.py')
DATA = os.path.join(ROOT, 'dashboard', 'data')
PAGES = ['overview', 'inference_lab', 'dataset_explorer', 'experiment_explorer', 'model_comparison', 'classification', 'architecture',
         'robustness_lab', 'research']


def load(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return json.load(f)


def png(image, size=None):
    from PIL import Image
    im = Image.fromarray((np.clip(image / 1.2, 0, 1) * 255).round().astype(np.uint8))
    if size:
        im = im.resize(size)
    b = io.BytesIO()
    im.save(b, format='PNG')
    return b.getvalue()


def npz(**arrays):
    b = io.BytesIO()
    np.savez(b, **arrays)
    return b.getvalue()


class Base(unittest.TestCase):
    def open(self, page):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        self.clean(at)
        if page != 'overview':
            at.switch_page(f'views/{page}.py').run()
            self.clean(at)
        return at

    def clean(self, at):
        self.assertEqual([e.value[:300] for e in at.exception], [])

    def metric(self, at, label):
        found = [m for m in at.metric if m.label == label]
        self.assertTrue(found, f'no metric {label!r} in {[m.label for m in at.metric]}')
        return found[0]

    def text(self, at):
        return '\n'.join(str(e.value) for kind in (at.markdown, at.caption, at.info, at.warning, at.error, at.success) for e in kind)


class TestPages(Base):
    def test_every_page_opens_without_errors(self):
        for p in PAGES:
            at = self.open(p)
            self.assertTrue(at.title, p)
            self.assertEqual([e.value for e in at.error], [], p)

    def test_overview_shows_the_recorded_numbers(self):
        at = self.open('overview')
        fc = pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'final_comparison.csv'))
        seeds = fc[(fc.config == 'p4_s50_long') & (fc.group == 'compact (direct)')].iloc[0]
        base = fc[fc.config == 'p2_baseline'].iloc[0]
        m = self.metric(at, 'Test mean IoU')
        self.assertEqual(m.value, f'{seeds.mean_IoU:.3f}')
        self.assertEqual(m.delta, f'{round(seeds.mean_IoU, 4) - round(base.mean_IoU, 4):+.3f} vs baseline')
        self.assertEqual(self.metric(at, 'Parameters').value, '44,326')
        self.assertEqual(self.metric(at, 'CPU time per image').value, '0.15 ms')
        self.assertIn('**0.954**', self.text(at))                        # the deployed file, kept apart from the recipe's 0.952
        before = at.session_state['home_seed']
        at.button(key='home_new').click().run()
        self.clean(at)
        self.assertNotEqual(at.session_state['home_seed'], before)

    def test_default_model_is_the_recommended_one(self):
        at = self.open('inference_lab')
        self.assertEqual(at.selectbox(key='lab_model_a').value, 'recommended')
        cfg = load('models', 'model_config.json')
        self.assertEqual((cfg['default'], cfg['models']['recommended']['file']), ('recommended', 'models/recommended.onnx'))


class TestInferenceLab(Base):
    def test_scene_controls_and_models(self):
        at = self.open('inference_lab')
        for shape in ['circle', 'square', 'triangle']:
            at.selectbox(key='lab_shape').select(shape).run()
            self.clean(at)
            self.assertIn(f'**{shape.capitalize()}**', self.text(at))    # correct class on an ordinary scene
        at.toggle(key='lab_fix_size').set_value(True).run()
        at.slider(key='lab_size').set_value(34.0).run()
        self.assertIn('Outside the training distribution: size px', self.text(at))
        at.toggle(key='lab_fix_pos').set_value(True).run()
        at.slider(key='lab_cx').set_value(0.0).run()
        at.toggle(key='lab_fix_con').set_value(True).run()
        at.slider(key='lab_con').set_value(0.1).run()
        at.slider(key='lab_noise').set_value(0.2).run()
        at.slider(key='lab_clutter').set_value(3.0).run()
        at.slider(key='lab_blobs').set_value(9).run()
        self.clean(at)
        for a, b in [('baseline', 'teacher'), ('combined_c', 'recommended_int8'), ('recommended', '(none)'), ('teacher', 'teacher')]:
            at.selectbox(key='lab_model_a').select(a)
            at.selectbox(key='lab_model_b').select(b).run()
            self.clean(at)
            self.assertEqual(len([m for m in at.metric if m.label == 'IoU']), 1 if b in ('(none)', a) else 2)

    def test_displayed_iou_is_the_engine_result(self):
        at = self.open('inference_lab')
        at.number_input(key='lab_seed').set_value(4321).run()
        from shapevision_ai import Registry
        sc = synthetic.make_scene(4321)
        p = Registry().engine('recommended').predict(sc.image, [sc.label], sc.box[None])
        self.assertEqual(self.metric(at, 'IoU').value, f'{float(p.iou[0]):.3f}')

    def test_random_scene_and_latency(self):
        at = self.open('inference_lab')
        before = at.session_state['lab_seed']
        at.button(key='lab_new').click().run()
        self.clean(at)
        self.assertNotEqual(at.session_state['lab_seed'], before)
        self.assertGreaterEqual(at.session_state['lab_seed'], 2)           # never the training (0) or test (1) stream
        at.button(key='lab_lat').click().run()
        self.clean(at)
        self.assertTrue(any('median ms' in d.value.columns for d in at.dataframe))

    def test_uploads(self):
        X, y, B, _ = synthetic.make_batch(4, 77)
        at = self.open('inference_lab')
        at.radio(key='lab_source').set_value('Upload a file').run()
        self.assertIn('Upload a picture', self.text(at))
        # a picture has no true box: no IoU may appear
        at.file_uploader(key='lab_upload').set_value(('scene.png', png(X[0, 0], (200, 120)), 'image/png')).run()
        self.clean(at)
        self.assertEqual(self.metric(at, 'IoU').value, 'n/a')
        self.assertIn('IoU and accuracy are not computed', self.text(at))
        for pol in ['invert', 'keep', 'auto']:
            at.radio(key='lab_pol').set_value(pol).run()
            self.clean(at)
        at.radio(key='lab_fit').set_value('crop').run()
        self.clean(at)
        # an annotated array file: IoU is shown, and every image can be chosen
        at.file_uploader(key='lab_upload').set_value(('set.npz', npz(X=X, y=y, B=B), 'application/octet-stream')).run()
        self.clean(at)
        self.assertNotEqual(self.metric(at, 'IoU').value, 'n/a')
        at.number_input(key='lab_idx').set_value(3).run()
        self.clean(at)
        # broken files give a message, not a crash
        for name, data in [('bad.png', b'not a picture'), ('bad.npz', b'PK\x03\x04broken'), ('wrong.npz', npz(X=X, B=B[:2])),
                           ('shape.npy', npz(X=np.zeros((2, 5, 5)))), ('empty.png', b'')]:
            at.file_uploader(key='lab_upload').set_value((name, data, 'application/octet-stream')).run()
            self.clean(at)
            self.assertTrue(at.error, name)

    def test_batch(self):
        at = self.open('inference_lab')
        at.slider(key='batch_n').set_value(64)
        at.multiselect(key='batch_models').set_value(['recommended', 'teacher', 'baseline', 'combined_c', 'recommended_int8'])
        at.button(key='batch_run').click().run()
        self.clean(at)
        rows, ious, *_ = at.session_state['batch_result']
        self.assertEqual(len(rows), 5)
        self.assertGreater(rows[0]['mean IoU'], 0.9)


class TestExplorers(Base):
    def test_dataset_explorer(self):
        at = self.open('dataset_explorer')
        at.multiselect(key='gal_cls').set_value(['triangle']).run()
        at.slider(key='gal_size').set_range(10.0, 12.0).run()
        for order in at.selectbox(key='gal_sort').options:
            at.selectbox(key='gal_sort').select(order).run()
            self.clean(at)
        at.number_input(key='gal_page').set_value(2).run()
        self.clean(at)
        at.slider(key='gal_margin').set_range(26.5, 27.0).run()             # no image matches: an empty gallery, no crash
        self.clean(at)
        for crit in at.selectbox(key='hard_crit').options:
            at.selectbox(key='hard_crit').select(crit).run()
            self.clean(at)
        for m in ['recommended', 'teacher', 'combined_c', 'baseline']:
            at.selectbox(key='hard_model').select(m).run()
            self.clean(at)

    def test_recorded_validation_scores_match_the_run_records(self):
        """The IoU shown with the recorded validation predictions equals the run's own metrics.json."""
        from shapevision_ai.engine import iou
        z = np.load(os.path.join(DATA, 'val_predictions.npz'))
        _, y, B = synthetic.training_pool(6000)
        for app, cfg in [('recommended', 'p4_s50_long'), ('teacher', 'p3_d'), ('baseline', 'p2_baseline')]:
            rec = load('outputs', 'experiments', 'runs', cfg, 'dev_s0', 'metrics.json')
            io_ = iou(z[f'{app}_boxes'], B[z['val_idx']])
            self.assertAlmostEqual(float(io_.mean()), rec['val']['mean_IoU'], places=5, msg=cfg)

    def test_experiment_explorer(self):
        at = self.open('experiment_explorer')
        tpl = pd.read_csv(os.path.join(ROOT, 'results_template.csv'))
        self.assertEqual(len(tpl), 61)
        self.assertEqual(len(at.dataframe[0].value), 61)
        self.assertIn('attempts, not 61 tested models', self.text(at))
        at.multiselect(key='tpl_ev').set_value(['validation only']).run()
        self.assertEqual(len(at.dataframe[0].value), int(tpl.mean_IoU.isna().sum()))
        self.assertTrue(at.dataframe[0].value.mean_IoU.isna().all())
        at.selectbox(key='tpl_kept').select('yes').run()
        self.clean(at)
        at.radio(key='log_split').set_value('full (6000 images, no validation)').run()
        at.text_input(key='log_q').set_value('s50').run()
        self.clean(at)
        for metric in ['val_class_accuracy', 'val_IoU_ge_0.75', 'train_total', 'lr', 'val_mean_IoU']:
            at.selectbox(key='cur_metric').select(metric).run()
            self.clean(at)
        at.multiselect(key='cur_cfg').set_value(['p2_giou', 'p3_cos', 'p4_s25', 'p4_d25', 'p4_s50_long']).run()
        at.toggle(key='cur_seeds').set_value(False).run()
        self.clean(at)
        at.multiselect(key='cur_cfg').set_value([]).run()
        self.clean(at)
        for d in at.selectbox(key='dec_table').options:
            at.selectbox(key='dec_table').select(d).run()
            self.clean(at)


class TestModelComparison(Base):
    def test_every_axis_combination(self):
        at = self.open('model_comparison')
        for ev, metric, x in itertools.product(['Validation', 'Test'], ['mean_IoU', 'IoU_ge_0.75', 'class_accuracy'],
                                               ['parameters', 'file_KiB', 'MACs', 'onnx_fp32_median_ms']):
            at.segmented_control(key='par_ev').set_value(ev)
            at.selectbox(key='par_metric').select(metric)
            at.selectbox(key='par_x').select(x).run()
            self.clean(at)
        at.toggle(key='par_abl').set_value(True).run()
        self.clean(at)
        for m in ['class_accuracy', 'IoU_ge_0.75', 'mean_IoU']:
            at.segmented_control(key='test_metric').set_value(m).run()
            self.clean(at)

    def test_pareto_front_and_rule_match_the_recorded_selection(self):
        at = self.open('model_comparison')
        sel = load('outputs', 'phase4', 'selection.json')
        points = next(d.value for d in at.dataframe if 'front' in d.value.columns)
        self.assertEqual(set(points[points.front].config), set(sel['pareto_front_params']))
        rule = next(d.value for d in at.dataframe if 'eligible' in d.value.columns)
        self.assertEqual(list(rule[rule.eligible == 'YES'].configuration), sel['eligible'])
        self.assertIn('0.9523 ± 0.0024', self.text(at))
        self.assertIn('0.9539', self.text(at))
        self.assertIn('0.0051', self.text(at))                           # the INT8 drop


class TestClassification(Base):
    """The page of confusion matrices and F1: what it shows is the saved data, and validation and test stay apart."""

    @classmethod
    def setUpClass(cls):
        src = os.path.join(ROOT, 'outputs', 'classification')
        cls.runs, cls.summary = pd.read_csv(os.path.join(src, 'runs.csv')), pd.read_csv(os.path.join(src, 'summary.csv'))
        cls.per = pd.read_csv(os.path.join(src, 'per_class.csv'))

    def cards(self, at):
        """(accuracy, macro F1, wrong) of each model card, and its report table."""
        m = [x.value for x in at.metric]
        return [tuple(m[i:i + 3]) for i in range(0, len(m), 3)], [t.value for t in at.table if 'Support' in t.value.columns]

    def expect(self, config, split, run=None):
        r = self.runs[(self.runs.config == config) & (self.runs.split == split)]
        p = self.per[(self.per.config == config) & (self.per.split == split)]
        if run:
            r, p = r[r.run == run], p[p.run == run]
        q = p.groupby('class')[['precision', 'recall', 'f1', 'support']].mean().loc[['circle', 'square', 'triangle']]
        return (f'{r.accuracy.mean():.4f}', f'{r.macro_f1.mean():.4f}', f'{r.wrong.sum():,}'), q

    def check(self, at, side, config, split, run=None):
        card, table = (x[side] for x in self.cards(at))
        numbers, q = self.expect(config, split, run)
        self.assertEqual(card, numbers, (config, split, run))
        np.testing.assert_allclose(table.iloc[:3].to_numpy(float), q.to_numpy(float), atol=1e-7)
        np.testing.assert_allclose(table.loc['macro average', ['Precision', 'Recall', 'F1']].to_numpy(float), q[['precision', 'recall', 'f1']].mean(), atol=1e-7)

    def test_first_view(self):
        at = self.open('classification')
        self.check(at, 0, 'p4_s50_long', 'test')
        self.check(at, 1, 'p4_s25', 'test')
        text = self.text(at)
        self.assertIn('Test set, mean of 3 retrains', text)
        self.assertNotIn('used for decisions', text)
        self.assertIn('no decision used it', text)
        self.assertIn('**Mistakes:** circle called square (1).', text)
        self.assertIn('rejected for class accuracy and box precision', text)
        compared = next(d.value for d in at.dataframe if 'Weighted F1' in d.value.columns)
        self.assertEqual(compared.Model.tolist()[:4], ['Recommended (44k)', 'Teacher D (597k)', 'C (548k)', 'Baseline (549k)'])
        self.assertEqual(compared.Wrong.tolist()[:4], ['1 of 3,000', '0 of 3,000', '3 of 3,000', '2 of 3,000'])
        self.assertEqual(len(compared), 8)

    def test_every_model_on_both_kinds_of_evidence(self):
        at = self.open('classification')
        seen = {}
        for split in ('test', 'validation'):
            at.segmented_control(key='cls_split').set_value(split).run()
            self.clean(at)
            self.assertIn('Test set, mean of 3 retrains' if split == 'test' else 'used for decisions', self.text(at))
            configs = self.summary[(self.summary.split == split) & ~self.summary.group.isin(['experiment'])].config
            seen[split] = [c for c in configs if c not in ('models/recommended.onnx', 'models/teacher.onnx', 'models/teacher_int8.onnx')]
            self.assertEqual(len(at.selectbox(key='cls_a').options), len(seen[split]))
            for i in range(0, len(seen[split]), 2):                       # two models per run of the page
                a, b = seen[split][i], seen[split][min(i + 1, len(seen[split]) - 1)]
                at.selectbox(key='cls_a').select(a)
                at.selectbox(key='cls_b').select(b).run()
                self.clean(at)
                self.check(at, 0, a, split)
                self.check(at, 1, b, split)
        self.assertEqual(set(seen['test']) - set(seen['validation']), {'models/recommended_int8.onnx'})
        self.assertEqual(set(seen['validation']) - set(seen['test']), {'p4_s25_regress', 'p4_s25_regress_cc'})

    def test_single_runs_and_cell_contents(self):
        at = self.open('classification')
        for run in ('seed 1', 'seed 2', 'seed 0'):
            at.selectbox(key='cls_run_b').select(run).run()
            self.clean(at)
            self.check(at, 1, 'p4_s25', 'test', run)
        for by in ('predicted', 'counts', 'true'):
            at.segmented_control(key='cls_by').set_value(by).run()
            self.clean(at)
        at.selectbox(key='cls_b').select('(none)').run()
        self.assertEqual(len(self.cards(at)[0]), 1)
        self.assertTrue(any('weighted avg' in c.value for c in at.code))       # scikit-learn's own text

    def test_a_model_without_validation_predictions(self):
        """The INT8 file has no saved validation predictions: the page must not show test numbers under "validation"."""
        at = self.open('classification')
        at.selectbox(key='cls_a').select('models/recommended_int8.onnx').run()
        self.check(at, 0, 'models/recommended_int8.onnx', 'test')
        at.segmented_control(key='cls_split').set_value('validation').run()
        self.clean(at)
        self.assertFalse(any('INT8' in o for o in at.selectbox(key='cls_a').options))
        self.check(at, 0, at.selectbox(key='cls_a').value, 'validation')
        self.assertIn('validation matrices of the INT8 file', self.text(at))

    def test_comparison_controls(self):
        at = self.open('classification')
        for metric, average in itertools.product(['precision', 'recall', 'f1'], ['weighted', 'macro']):
            at.segmented_control(key='cls_metric').set_value(metric)
            at.segmented_control(key='cls_avg').set_value(average).run()
            self.clean(at)
        at.toggle(key='cls_more').set_value(True).run()
        self.assertEqual(len(at.multiselect(key='cls_models').options), 45)     # 44 tested configurations and the INT8 file
        at.multiselect(key='cls_models').set_value(['p2_bn', 'p2_giou', 'p3_hp_deep']).run()
        self.clean(at)
        at.multiselect(key='cls_models').set_value([]).run()
        self.clean(at)
        self.assertIn('Choose at least one model', self.text(at))


class TestArchitecture(Base):
    def test_models_blocks_and_scenes(self):
        at = self.open('architecture')
        cfg = load('models', 'model_config.json')['models']
        for m in ['teacher', 'combined_c', 'baseline', 'recommended']:
            at.segmented_control(key='arch_model').set_value(m).run()
            self.clean(at)
            self.assertEqual(self.metric(at, 'Parameters').value, f"{cfg[m]['parameters']:,}")
            table = next(d.value for d in at.dataframe if 'layer' in d.value.columns)
            self.assertEqual(int(table.parameters.sum()), cfg[m]['parameters'])     # the layer table adds up
        for b in ['Block 1', 'Block 2', 'Block 3']:
            at.segmented_control(key='act_block').set_value(b).run()
            self.clean(at)
        at.number_input(key='sam_seed').set_value(99)
        at.selectbox(key='sam_shape').select('circle')
        at.slider(key='sam_size').set_value(26.0).run()
        self.clean(at)
        t = next(d.value for d in at.dataframe if 'estimate' in d.value.columns).set_index('estimate')
        d = t['distance to the true centre (px)']
        self.assertLess(d['soft-argmax: weighted mean'], 1.0)

    def test_soft_argmax_arithmetic_equals_the_model(self):
        """The weighted mean computed on the page is the centre that the deployed ONNX file returns."""
        from shapevision_ai import Registry
        reg = Registry()
        X = synthetic.make_batch(16, 555)[0]
        p = reg.explain_engine().run(X)['heatmap']
        c = (np.arange(16) + 0.5) * 4 - 0.5
        box = reg.engine('recommended').predict(X).boxes * 64
        self.assertLess(np.abs((p.sum(1) * c).sum(1) - box[:, 0]).max(), 1e-3)
        self.assertLess(np.abs((p.sum(2) * c).sum(1) - box[:, 1]).max(), 1e-3)

    def test_diagram_is_drawn_for_every_model(self):
        sys.path.insert(0, os.path.join(ROOT, 'dashboard'))
        import diagram
        for entry in load('models', 'model_config.json')['models'].values():
            svg = diagram.architecture_svg(entry)
            self.assertTrue(svg.startswith('<svg') and svg.endswith('</svg>'))
            dense = next(r['parameters'] for r in entry['architecture'] if r['layer'] == 'dense.0')
            self.assertIn(f'{dense:,} parameters', svg)


class TestRobustnessAndResearch(Base):
    def test_every_factor(self):
        at = self.open('robustness_lab')
        self.assertIn('Exploratory', ' '.join(b.proto.body for b in at.markdown) + self.text(at))
        for f in ['contrast', 'size', 'clutter', 'n_blobs', 'margin', 'noise_sd']:
            at.selectbox(key='rob_factor').select(f)
            at.select_slider(key='rob_n').set_value(50)
            at.button[0].click().run()
            self.clean(at)
        at.multiselect(key='rob_models').set_value([])
        at.button[0].click().run()
        self.clean(at)
        self.assertIn('Choose at least one model', self.text(at))

    def test_research_page(self):
        at = self.open('research')
        for show in ['Kept', 'Not kept', 'All']:
            at.segmented_control(key='find_show').set_value(show).run()
            self.clean(at)
        for doc in at.selectbox(key='doc_name').options:
            at.selectbox(key='doc_name').select(doc).run()
            self.clean(at)
        refs = load('docs', 'references.json')
        self.assertTrue(all(r['title'] in self.text(at) for r in refs))


class TestBrokenModels(Base):
    """The app must stay usable when model files are missing, altered or unreadable."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.models = os.path.join(self.tmp, 'models')
        shutil.copytree(os.path.join(ROOT, 'models'), self.models, ignore=shutil.ignore_patterns('*.pt'))
        os.environ['SHAPEVISION_MODEL_CONFIG'] = os.path.join(self.models, 'model_config.json')
        self.clear()

    def tearDown(self):
        os.environ.pop('SHAPEVISION_MODEL_CONFIG', None)
        self.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def clear(self):
        st.cache_data.clear()
        st.cache_resource.clear()

    def test_recommended_altered_and_teacher_missing(self):
        with open(os.path.join(self.models, 'recommended.onnx'), 'ab') as f:
            f.write(b'\0')
        os.remove(os.path.join(self.models, 'teacher.onnx'))
        for p in PAGES:
            at = self.open(p)
            side = ' '.join(w.value for w in at.sidebar.warning)
            self.assertIn('altered', side)
            self.assertIn('missing', side)
        at = self.open('inference_lab')
        self.assertEqual(at.selectbox(key='lab_model_a').options, ['C (548k)', 'Baseline (549k)', 'Recommended INT8'])

    def test_explain_model_missing(self):
        os.remove(os.path.join(self.models, 'extra', 'recommended_explain.onnx'))
        at = self.open('architecture')
        self.assertIn('not available', self.text(at))

    def test_no_model_at_all(self):
        for f in ['recommended.onnx', 'teacher.onnx', 'recommended_int8.onnx', 'extra/baseline.onnx', 'extra/combined_c.onnx']:
            os.remove(os.path.join(self.models, *f.split('/')))
        for p in PAGES:
            at = self.open(p)
        at = self.open('inference_lab')
        self.assertIn('No model can be loaded', self.text(at))

    def test_unreadable_registry(self):
        with open(os.path.join(self.models, 'model_config.json'), 'w') as f:
            f.write('{ not json')
        for p in PAGES:
            at = AppTest.from_file(APP, default_timeout=120).run()
            if p != 'overview':
                at.switch_page(f'views/{p}.py').run()
            self.clean(at)
            self.assertTrue(any('registry' in e.value for e in at.sidebar.error), p)


class TestDeployment(Base):
    def test_pages_run_without_network(self):
        real = socket.socket.connect

        def local_only(sock, address, *a, **k):
            if isinstance(address, tuple) and address[0] not in ('127.0.0.1', 'localhost', '::1'):
                raise OSError(f'network disabled for this test: {address}')
            return real(sock, address, *a, **k)
        st.cache_data.clear()
        st.cache_resource.clear()
        socket.socket.connect = local_only
        try:
            for p in PAGES:
                self.open(p)
        finally:
            socket.socket.connect = real

    def test_app_never_imports_torch_and_stays_small(self):
        """A fresh process opens every page: no PyTorch, no research package, moderate memory, quick pages."""
        code = ('import sys, time, json\n'
                'from streamlit.testing.v1 import AppTest\n'
                f'at = AppTest.from_file({APP!r}, default_timeout=120)\n'
                't0 = time.perf_counter(); at.run(); first = time.perf_counter() - t0; times = {}\n'
                f'for p in {PAGES[1:]!r}:\n'
                '    t0 = time.perf_counter(); at.switch_page(f"views/{p}.py").run(); times[p] = round(time.perf_counter() - t0, 2)\n'
                '    assert not at.exception, p\n'
                'mods = [m for m in ("torch", "shapevision", "shapes", "matplotlib", "scipy", "sklearn", "modal") if m in sys.modules]\n'
                'import ctypes, ctypes.wintypes as w\n'
                'class P(ctypes.Structure):\n'
                '    _fields_ = [("cb", w.DWORD), ("pf", w.DWORD)] + [(n, ctypes.c_size_t) for n in ("peak", "ws", "a", "b", "c", "d", "e", "f")]\n'
                'c = P(); c.cb = ctypes.sizeof(c)\n'
                'ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(P), w.DWORD]\n'
                'ctypes.windll.kernel32.GetCurrentProcess.restype = w.HANDLE\n'
                'ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)\n'
                'print("RESULT" + json.dumps({"mods": mods, "first": round(first, 2), "times": times, "peak_mb": round(c.peak / 1e6)}))\n')
        if sys.platform != 'win32':
            self.skipTest('memory probe written for Windows')
        run = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=400)
        line = next((x for x in run.stdout.splitlines() if x.startswith('RESULT')), None)
        self.assertIsNotNone(line, run.stderr[-1500:])
        r = json.loads(line[6:])
        with contextlib.suppress(Exception):
            print(f"\n  [app] first page {r['first']} s; pages {r['times']}; peak memory {r['peak_mb']} MB")
        self.assertEqual(r['mods'], [])
        self.assertLess(r['peak_mb'], 900)
        self.assertLess(max(r['times'].values()), 30)

    def test_compiled_data_is_clean_and_current(self):
        """No local paths in the app data; the copied tables equal the research tables."""
        home = os.path.expanduser('~')
        for dp, _, fs in os.walk(DATA):
            for f in fs:
                if f.endswith(('.csv', '.json', '.md')):
                    with open(os.path.join(dp, f), encoding='utf-8') as fh:
                        raw = fh.read()
                    self.assertNotIn(home.lower(), raw.lower(), f)
                    self.assertNotIn(home.replace('\\', '/').lower(), raw.lower(), f)
        for src, dst in [('results_template.csv', 'results_template.csv'), ('outputs/final/final_comparison.csv', 'final/final_comparison.csv'),
                         ('outputs/final/test_summary.csv', 'final/test_summary.csv'), ('docs/references.json', 'references.json'),
                         *((f'outputs/classification/{n}', f'classification/{n}') for n in ('runs.csv', 'per_class.csv', 'summary.csv', 'reports.json'))]:
            same = filecmp.cmp(os.path.join(ROOT, *src.split('/')), os.path.join(DATA, *dst.split('/')), shallow=False)
            self.assertTrue(same, f'{dst} is out of date: run tools/build_app_data.py')

    def test_start_up_of_the_real_server(self):
        """The real server answers on localhost within a reasonable time."""
        import urllib.request
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', APP, '--server.headless', 'true', '--server.port', str(port),
                              '--server.address', 'localhost', '--browser.gatherUsageStats', 'false'], cwd=ROOT,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            t0, ok = time.perf_counter(), False
            while time.perf_counter() - t0 < 60 and not ok:
                with contextlib.suppress(OSError):
                    ok = urllib.request.urlopen(f'http://localhost:{port}/_stcore/health', timeout=2).read() == b'ok'
                time.sleep(0.25)
            self.assertTrue(ok, 'server did not start')
        finally:
            p.kill()
            p.wait(timeout=20)


if __name__ == '__main__':
    unittest.main()
