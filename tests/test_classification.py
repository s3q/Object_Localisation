"""Classification metrics: the definitions, every saved value against scikit-learn, and the documents that quote the values.

    python -m unittest tests.test_classification        (about 15 seconds)

The tests read saved predictions only. The test images are never loaded: the last test replaces the loader by an error.
"""
import contextlib
import io
import json
import os
import re
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tools')]

import classification_metrics as tool                                   # noqa: E402
from sklearn import metrics as sk                                       # noqa: E402

from shapevision import classification as cl                            # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'classification')
NAMES = ['circle', 'square', 'triangle']


def table(name):
    return pd.read_csv(os.path.join(OUT, f'{name}.csv'))


class TestDefinitions(unittest.TestCase):
    def test_small_example_by_hand(self):
        M = cl.confusion([0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 1, 2])
        self.assertEqual(M.tolist(), [[2, 1, 0], [0, 2, 0], [0, 0, 1]])
        s = cl.scores(M)
        np.testing.assert_allclose(s['precision'], [1, 2 / 3, 1])
        np.testing.assert_allclose(s['recall'], [2 / 3, 1, 1])
        np.testing.assert_allclose(s['f1'], [0.8, 0.8, 1])
        self.assertEqual((s['support'].tolist(), s['wrong'], s['accuracy']), ([3, 2, 1], 1, 5 / 6))
        self.assertAlmostEqual(s['macro']['f1'], 2.6 / 3)
        self.assertAlmostEqual(s['weighted']['f1'], (3 * 0.8 + 2 * 0.8 + 1) / 6)

    def test_random_predictions_equal_scikit_learn(self):
        """500 cases, also with classes that never occur or are never predicted (a ratio without a denominator counts as 0)."""
        rng = np.random.default_rng(1)
        for _ in range(500):
            n = int(rng.integers(1, 40))
            y, p = rng.integers(0, rng.integers(1, 4), n), rng.integers(0, rng.integers(1, 4), n)
            M = cl.confusion(y, p)
            np.testing.assert_allclose(tool.ours(M, cl.scores(M)), tool.sklearn_scores(y, p), atol=1e-12)

    def test_normalised_matrices(self):
        M = np.array([[8, 2, 0], [1, 9, 0], [0, 0, 0]])
        np.testing.assert_allclose(cl.normalise(M, 'true').sum(1), [1, 1, 0])           # a class without images: zeros, no error
        np.testing.assert_allclose(cl.normalise(M, 'predicted').sum(0), [1, 1, 0])
        np.testing.assert_allclose(np.diag(cl.normalise(M, 'true')), cl.scores(M)['recall'])
        np.testing.assert_allclose(np.diag(cl.normalise(M, 'predicted')), cl.scores(M)['precision'])

    def test_wrong_input_is_refused(self):
        for y, p in [([0, 1], [0]), ([0, 3], [0, 0]), ([0, -1], [0, 0]), ([[0]], [[0]])]:
            with self.assertRaises(ValueError):
                cl.confusion(y, p)


class TestSavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        z = np.load(os.path.join(OUT, 'predicted_classes.npz'))
        cls.pred = {(split, *key.split('|')): (z[f'{split}_true'], p) for split in ('test', 'validation')
                    for key, p in zip(z[f'{split}_runs'], z[f'{split}_predicted'])}
        cls.runs, cls.per, cls.summary = table('runs'), table('per_class'), table('summary')

    def test_every_run_is_there(self):
        self.assertEqual(len(self.pred), 339)
        self.assertEqual(len(self.runs), 339)
        self.assertEqual(len(self.per), 3 * 339)
        self.assertEqual(self.summary.groupby('split').size().to_dict(), {'test': 48, 'validation': 60})
        self.assertEqual(set(self.runs.images), {1000})

    def test_every_value_equals_scikit_learn(self):
        """Matrix, accuracy, macro and weighted averages, and the values of each class, for every run."""
        per = self.per.set_index(['split', 'config', 'run'])
        for r in self.runs.itertuples(index=False):
            y, p = self.pred[r.split, r.config, r.run]
            row = self.runs[(self.runs.split == r.split) & (self.runs.config == r.config) & (self.runs.run == r.run)].iloc[0]
            self.assertEqual(row[tool.COUNTS].tolist(), sk.confusion_matrix(y, p, labels=[0, 1, 2]).ravel().tolist())
            self.assertAlmostEqual(r.accuracy, sk.accuracy_score(y, p), places=7)
            for a in ('macro', 'weighted'):
                for name, v in zip(('precision', 'recall', 'f1'), sk.precision_recall_fscore_support(y, p, average=a, zero_division=0)):
                    self.assertAlmostEqual(row[f'{a}_{name}'], v, places=7)
            d = per.loc[(r.split, r.config, r.run)].set_index('class').loc[NAMES]
            for name, v in zip(('precision', 'recall', 'f1', 'support'), sk.precision_recall_fscore_support(y, p, average=None, labels=[0, 1, 2], zero_division=0)):
                np.testing.assert_allclose(d[name], v, atol=1e-7)

    def test_summary_is_mean_and_sd_of_the_runs(self):
        g = self.runs.groupby(['split', 'config'])
        s = self.summary.set_index(['split', 'config'])
        for k in tool.AVERAGED:
            np.testing.assert_allclose(s[f'{k}_mean'], g[k].mean().loc[s.index], atol=1e-7)
            np.testing.assert_allclose(s[f'{k}_sd'], g[k].std(ddof=1).loc[s.index], atol=1e-7)
        self.assertEqual(s.wrong.tolist(), g.wrong.sum().loc[s.index].tolist())
        np.testing.assert_allclose(self.runs.weighted_recall, self.runs.accuracy, atol=1e-7)     # always the same number

    def test_accuracies_equal_the_official_results(self):
        official = pd.read_csv(os.path.join(ROOT, 'outputs', 'final', 'test_summary.csv')).set_index('config').class_accuracy_mean
        s = self.summary[self.summary.split == 'test'].set_index('config').accuracy_mean
        self.assertEqual(len(official), 44)
        np.testing.assert_allclose(s.loc[official.index], official, atol=1e-6)
        val = pd.read_csv(os.path.join(ROOT, 'outputs', 'phase4', 'phase4_comparison.csv')).set_index('config').class_accuracy_mean
        s = self.summary[self.summary.split == 'validation'].set_index('config').accuracy_mean
        np.testing.assert_allclose(s.loc[val.index], val, atol=1e-6)

    def test_text_reports_are_those_of_scikit_learn(self):
        with open(os.path.join(OUT, 'reports.json'), encoding='utf-8') as f:
            reports = json.load(f)
        for (split, config, run), (y, p) in self.pred.items():
            self.assertEqual(reports[split][config][run], sk.classification_report(y, p, target_names=NAMES, digits=4, zero_division=0))

    def test_recorded_decisions_are_untouched(self):
        with open(os.path.join(ROOT, 'outputs', 'phase4', 'selection.json'), encoding='utf-8') as f:
            sel = json.load(f)
        missed = tool.missed_conditions()
        self.assertEqual([c for c, why in missed.items() if not why], sel['eligible'])
        s = self.summary[(self.summary.split == 'validation') & self.summary.config.isin(missed)]
        self.assertEqual(s[s.rejected_for.isna()].config.tolist(), [sel['recommended']])
        self.assertEqual(set(tool.FAILED), set(s[(s.group == 'failed')].config))
        self.assertTrue((s[s.group == 'failed'].accuracy_mean < 0.99).all())


class TestDocument(unittest.TestCase):
    """docs/CLASSIFICATION_METRICS.md says what the data say."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, 'docs', 'CLASSIFICATION_METRICS.md'), encoding='utf-8') as f:
            cls.text = f.read()
        cls.runs, cls.per, cls.summary = table('runs'), table('per_class'), table('summary')

    def test_tables(self):
        show = [*tool.MAIN, *tool.FAILED]
        for split in ('test', 'validation'):
            for part in (tool.averages(self.summary, split, show), tool.classes(self.summary, self.per, split, show)):
                self.assertIn('\n'.join(part), self.text)
        q = self.summary.set_index(['split', 'config'])
        for c, name in tool.FAILED.items():
            cells = [f'{q.loc[(s, c + e)].macro_f1_mean:.4f} ({q.loc[(s, c + e)].macro_f1_min:.3f})' for s in ('validation', 'test') for e in ('', '_kd', '_cls5')]
            self.assertIn(f'| {name} | ' + ' | '.join(cells) + ' |', self.text)
            seeds = [', '.join(f'{v:.3f}' for v in self.runs[(self.runs.split == s) & (self.runs.config == c)].macro_f1) for s in ('validation', 'test')]
            self.assertIn(f'| {name} | {seeds[0]} | {seeds[1]} |', self.text)

    def test_statements(self):
        main = self.runs[(self.runs.split == 'test') & self.runs.config.isin(tool.MAIN)]
        off = main[[c for c in tool.COUNTS if c.split('>')[0] != c.split('>')[1]]].sum()
        self.assertEqual(off[off > 0].to_dict(), {'circle>square': 5, 'square>circle': 1})         # six mistakes in 12,000
        f1 = self.per.groupby(['split', 'config', 'class']).f1.mean().unstack()
        for s in ('test', 'validation'):
            for c in tool.FAILED:
                self.assertTrue(f1.loc[(s, c)].circle < f1.loc[(s, c)].square < f1.loc[(s, c)].triangle, (s, c))
        self.assertLess((self.runs.macro_f1 - self.runs.weighted_f1).abs().max(), 0.006)
        worst = self.runs[self.runs.config.isin(['p4_n7', 'p4_sep'])].macro_f1.max()
        self.assertLess(worst, 0.80)
        d = self.summary[(self.summary.split == 'validation') & self.summary.config.isin(tool.missed_conditions())]
        differ = d[(d.accuracy_mean >= 0.99 - 1e-9) != (d.macro_f1_mean >= 0.99)]
        self.assertEqual(differ.config.tolist(), ['p4_s25_kd'])                                      # exactly on the limit
        self.assertIn('box precision', differ.rejected_for.iloc[0])
        with open(os.path.join(OUT, 'verification.json'), encoding='utf-8') as f:
            v = json.load(f)
        self.assertIn(f"For all {v['runs']} runs, {v['values_compared_with_sklearn']:,} values were compared with scikit-learn {v['sklearn']}", self.text)
        self.assertLess(v['largest_difference'], 1e-15)

    def test_figures_exist(self):
        for path in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', self.text):
            self.assertTrue(os.path.isfile(os.path.normpath(os.path.join(ROOT, 'docs', path))), path)


class TestSources(unittest.TestCase):
    """The stored classes are those of the original prediction files, and the test images stay untouched."""

    def test_rebuilt_from_the_stored_classes(self):
        """The route for copies of the project without all original prediction files gives the same tables."""
        rows, per, _, checked = tool.evaluate(tool.collect(stored=True))
        pd.testing.assert_frame_equal(rows, table('runs'), check_exact=False, atol=1e-7, check_dtype=False)
        pd.testing.assert_frame_equal(per, table('per_class'), check_exact=False, atol=1e-7, check_dtype=False)
        self.assertLess(checked['largest_accuracy_difference'], 1e-6)

    def test_recalculated_from_the_original_files_without_the_test_images(self):
        runs_dir = os.path.join(ROOT, 'outputs', 'experiments', 'runs')
        if not os.path.isfile(os.path.join(runs_dir, 'p4_s25', 'dev_s0', 'val_predictions.npz')):
            self.skipTest('the validation predictions of all runs are only in the research folder')
        from shapevision import data
        log = os.path.join(ROOT, 'outputs', 'final', 'test_access_log.jsonl')
        with open(log, encoding='utf-8') as f:
            before = f.read()
        real = data.make_shapes

        def no_test_images(n, size=64, seed=0):
            self.assertNotEqual(seed, data.TEST_SEED, 'the test images must not be generated')
            return real(n, size, seed)
        with mock.patch.object(data, 'load_test', side_effect=AssertionError('the test set must not be loaded')), \
                mock.patch.object(data, 'make_shapes', no_test_images), contextlib.redirect_stdout(io.StringIO()):
            predictions = tool.collect()
            rows, per, _, checked = tool.evaluate(predictions)
        with open(log, encoding='utf-8') as f:
            self.assertEqual(f.read(), before)
        self.assertEqual(before.count('\n'), 1)
        pd.testing.assert_frame_equal(rows, table('runs'), check_exact=False, atol=1e-7, check_dtype=False)
        pd.testing.assert_frame_equal(per, table('per_class'), check_exact=False, atol=1e-7, check_dtype=False)
        z = np.load(os.path.join(OUT, 'predicted_classes.npz'))
        for split, (y, items) in predictions.items():
            np.testing.assert_array_equal(z[f'{split}_true'], y)
            np.testing.assert_array_equal(z[f'{split}_predicted'], np.stack([p for _, _, p, _ in items]))
        self.assertLess(checked['largest_accuracy_difference'], 1e-6)


if __name__ == '__main__':
    unittest.main()
