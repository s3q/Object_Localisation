"""Deployment checks: ONNX export reproduces PyTorch, INT8 quantisation stays close, the offline
inference script works, and the shipped model files (models/, if present) agree with each other.

    python -m unittest tests.test_export
"""
import json
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shapes import make_shapes                        # noqa: E402
from shapevision.models import build_model, load_model   # noqa: E402

try:
    import onnxruntime  # noqa: F401
    from shapevision import deploy
    HAVE_ORT = True
except ImportError:                                   # pragma: no cover
    HAVE_ORT = False

MODELS = os.path.join(ROOT, 'models')
STUDENT = {'channels': [8, 16, 32], 'pool_grid': 1, 'hidden': 32, 'centre': 'softargmax'}


@unittest.skipUnless(HAVE_ORT, 'onnxruntime not installed')
class TestExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('ignore')
        torch.manual_seed(0)
        cls.tmp = tempfile.mkdtemp()
        cls.X = make_shapes(64, seed=2026)[0]                       # demo seed: neither training (0) nor test (1)

    def export(self, cfg, name):
        model = build_model(cfg).eval()
        path = os.path.join(self.tmp, f'{name}.onnx')
        deploy.export_onnx(model, path)
        return model, path

    def test_onnx_matches_pytorch(self):
        for name, cfg in [('baseline', None), ('softargmax', {'centre': 'softargmax'}), ('student', STUDENT),
                          ('separable', {**STUDENT, 'channels': [16, 32, 64], 'separable': True})]:
            model, path = self.export(cfg, name)
            with torch.no_grad():
                lt, bt = model(torch.from_numpy(self.X))
            lo, bo = deploy.onnx_predict(path, self.X)
            np.testing.assert_allclose(lo, lt.numpy(), atol=1e-4, err_msg=name)
            np.testing.assert_allclose(bo, bt.numpy(), atol=1e-5, err_msg=name)
            lo1, _ = deploy.onnx_predict(path, self.X[:1])            # dynamic batch dimension
            self.assertEqual(lo1.shape, (1, 3))

    def test_int8_close_to_fp32(self):
        model, path = self.export(STUDENT, 'student_q')
        q = deploy.quantize_int8(path, os.path.join(self.tmp, 'student_q_int8.onnx'), self.X[:32])
        _, b32 = deploy.onnx_predict(path, self.X)
        _, b8 = deploy.onnx_predict(q, self.X)
        self.assertLess(os.path.getsize(q), os.path.getsize(path))
        self.assertLess(float(np.abs(b8 - b32).max()), 0.05)         # untrained weights: loose bound

    def test_no_debug_metadata(self):
        """Exported files carry no stack traces or local paths (deploy.strip_onnx)."""
        import onnx
        _, path = self.export(STUDENT, 'student_meta')
        q = deploy.quantize_int8(path, os.path.join(self.tmp, 'student_meta_int8.onnx'), self.X[:32])
        for p in (path, q):
            m = onnx.load(p)
            self.assertFalse(any(len(n.metadata_props) for n in m.graph.node), p)
            raw = open(p, 'rb').read()
            for needle in (b'stack_trace', os.path.dirname(os.path.abspath(__file__)).encode()):
                self.assertNotIn(needle, raw, p)

    def test_infer_script(self):
        import infer
        model, path = self.export(STUDENT, 'student_infer')
        for p in (path, ):
            logits, boxes = infer.load_predictor(p)(self.X[:4])
            self.assertEqual(logits.shape, (4, 3))
            self.assertEqual(boxes.shape, (4, 4))
        ck = os.path.join(self.tmp, 'student.pt')
        torch.save({'model_cfg': STUDENT, 'state_dict': model.state_dict()}, ck)
        lp, bp = infer.load_predictor(ck)(self.X[:4])
        lo, bo = infer.load_predictor(path)(self.X[:4])
        np.testing.assert_allclose(bp, bo, atol=1e-5)

    @unittest.skipUnless(os.path.exists(os.path.join(MODELS, 'manifest.json')), 'no shipped models yet')
    def test_shipped_models_agree(self):
        """The ONNX FP32 file reproduces its PyTorch checkpoint; INT8 stays within 2 px of FP32."""
        with open(os.path.join(MODELS, 'manifest.json'), encoding='utf-8') as f:
            manifest = json.load(f)
        for entry in manifest['models']:
            pt = os.path.join(MODELS, entry['pytorch'])
            model, _ = load_model(pt)
            with torch.no_grad():
                lt, bt = model(torch.from_numpy(self.X))
            if entry.get('onnx_fp32'):
                lo, bo = deploy.onnx_predict(os.path.join(MODELS, entry['onnx_fp32']), self.X)
                np.testing.assert_allclose(bo, bt.numpy(), atol=1e-5)
                self.assertTrue((lo.argmax(1) == lt.numpy().argmax(1)).all())
            if entry.get('onnx_int8'):
                lq, bq = deploy.onnx_predict(os.path.join(MODELS, entry['onnx_int8']), self.X)
                self.assertLess(float(np.abs(bq - bt.numpy()).max()) * 64, 2.0)
                self.assertGreaterEqual(float((lq.argmax(1) == lt.numpy().argmax(1)).mean()), 0.98)


if __name__ == '__main__':
    unittest.main()
