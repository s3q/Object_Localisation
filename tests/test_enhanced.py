"""enhanced.py, the end-to-end deliverable: every step after training runs and gives the expected results.

    python -m unittest tests.test_enhanced

Nothing is trained and the test set stays untouched: the training function is replaced by one that returns the frozen
full-data checkpoint of the same configuration, and the test loader by one that returns 200 demo images (seed 2026).
The training loop itself is covered by tests/test_training.py.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import enhanced                                                         # noqa: E402
from shapes import make_shapes                                          # noqa: E402
from shapevision import data                                            # noqa: E402


class TestEnhanced(unittest.TestCase):
    def test_every_step_after_training(self):
        frozen = os.path.join(ROOT, 'outputs', 'experiments', 'runs', enhanced.RECOMMENDED_CONFIG, 'full_s0')
        if not os.path.isfile(os.path.join(frozen, 'model.pt')):
            self.skipTest('the experiment checkpoints are not part of this copy')
        log_before = os.path.getsize(data.TEST_LOG)
        calls = []

        def no_training(cfg, seed, split, run_dir=None, **kw):
            calls.append((cfg['name'] if 'name' in cfg else enhanced.RECOMMENDED_CONFIG, seed, split))
            os.makedirs(run_dir, exist_ok=True)
            shutil.copy(os.path.join(frozen, 'model.pt'), run_dir)
            with open(os.path.join(frozen, 'metrics.json'), encoding='utf-8') as f:
                return json.load(f)

        out = tempfile.mkdtemp()
        try:
            with mock.patch.object(enhanced, 'train_run', no_training), \
                    mock.patch.object(enhanced.data, 'load_test', lambda purpose: make_shapes(200, seed=2026)), \
                    mock.patch.object(sys, 'argv', ['enhanced.py', '--only', 'recommended', '--out', out]), \
                    contextlib.redirect_stdout(io.StringIO()) as text:
                enhanced.main()
            with open(os.path.join(out, 'enhanced_results.json'), encoding='utf-8') as f:
                r = json.load(f)['recommended']
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1:], (0, 'full'))                  # seed 0, all 6000 training images
            self.assertEqual(r['parameters'], 44326)
            for key in ('test', 'test_ONNX FP32', 'test_ONNX INT8'):
                self.assertGreater(r[key]['mean_IoU'], 0.94, key)
                self.assertEqual(r[key]['class_accuracy'], 1.0, key)
            self.assertLess(abs(r['test']['mean_IoU'] - r['test_ONNX FP32']['mean_IoU']), 1e-5)
            self.assertTrue(170 <= os.path.getsize(os.path.join(out, 'recommended.onnx')) / 1024 < 200)
            self.assertIn('recommended (ONNX INT8)', text.getvalue())
        finally:
            shutil.rmtree(out, ignore_errors=True)
        self.assertEqual(os.path.getsize(data.TEST_LOG), log_before)     # no test access was logged


if __name__ == '__main__':
    unittest.main()
