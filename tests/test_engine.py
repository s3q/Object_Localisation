"""Deployment engine (shapevision_ai): generator replica, model registry, inference, uploads, CLI, offline use.

    python -m unittest tests.test_engine
"""
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shapes import iou as shapes_iou, make_shapes                     # noqa: E402
from shapevision_ai import synthetic                                  # noqa: E402
from shapevision_ai.cli import main as cli_main                       # noqa: E402
from shapevision_ai.engine import (Engine, InputError, ModelError, Registry, as_batch, corners_px,  # noqa: E402
                                   iou)
from shapevision_ai.preprocess import UploadError, load_upload        # noqa: E402

PY = sys.executable


def png_bytes(image, invert=False, pad_to=None):
    from PIL import Image
    g = np.clip(image / 1.2, 0, 1)
    if invert:
        g = 1 - g
    im = Image.fromarray((g * 255).round().astype(np.uint8))
    if pad_to:
        canvas = Image.new('L', pad_to, int(round((1 - 0.15 / 1.2 if invert else 0.15 / 1.2) * 255)))
        canvas.paste(im, ((pad_to[0] - 64) // 2, (pad_to[1] - 64) // 2))
        im = canvas
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    return buf.getvalue()


class TestSynthetic(unittest.TestCase):
    def test_bit_identical_to_course_generator(self):
        for n, seed in [(40, 2026), (7, 12345), (3, 99)]:
            X, y, B, _ = synthetic.make_batch(n, seed)
            X0, y0, B0 = make_shapes(n, seed=seed)
            self.assertTrue(np.array_equal(X, X0) and np.array_equal(y, y0) and np.array_equal(B, B0), (n, seed))

    def test_training_pool_prefix(self):
        X, y, B = synthetic.training_pool(30)
        X0, y0, B0 = make_shapes(30, seed=0)
        self.assertTrue(np.array_equal(X, X0) and np.array_equal(B, B0))

    def test_reserved_seeds_refused(self):
        for s in (0, 1):
            with self.assertRaises(ValueError):
                synthetic.make_scene(s)
        with self.assertRaises(ValueError):
            synthetic.make_batch(4, 1)

    def test_one_control_changes_only_its_quantity(self):
        base = synthetic.make_scene(2026)
        other = (base.label + 1) % 3
        changed = synthetic.make_scene(2026, synthetic.SceneControls(shape=other))
        self.assertEqual(changed.label, other)
        self.assertTrue(np.array_equal(changed.box, base.box))        # same size and position
        diff = np.abs(changed.image - base.image) > 0
        x0, y0, x1, y1 = corners_px(base.box)
        rows, cols = np.nonzero(diff)
        self.assertTrue((cols >= np.floor(x0)).all() and (cols <= np.ceil(x1)).all())   # differences only at the object
        self.assertTrue((rows >= np.floor(y0)).all() and (rows <= np.ceil(y1)).all())

    def test_controls_and_flags(self):
        s = synthetic.make_scene(77, synthetic.SceneControls(shape=1, size=34, cx=0, cy=200, noise_sd=0.2, clutter=3,
                                                             n_blobs=6, contrast=0.3))
        p = s.params
        self.assertEqual(s.class_name, 'square')
        self.assertAlmostEqual(p['cx_px'], 34 / 2 + 1)                 # clipped inside the image
        self.assertAlmostEqual(p['cy_px'], 63 - 34 / 2)
        self.assertEqual(set(p['outside_training_range']), {'size_px', 'noise_sd', 'clutter', 'n_blobs', 'contrast'})
        self.assertTrue(0 <= s.image.min() and s.image.max() <= 1.2)
        d = synthetic.make_scene(77)
        self.assertEqual(d.params['outside_training_range'], [])


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry()
        cls.X, cls.y, cls.B = make_shapes(32, seed=2026)

    def test_all_registered_models_load_and_match_records(self):
        self.assertEqual(self.reg.default, 'recommended')
        for name in self.reg.models:
            self.assertEqual(self.reg.status(name), 'ok', name)
            p = self.reg.engine(name).predict(self.X, self.y, self.B)
            self.assertEqual(p.probabilities.shape, (32, 3))
            self.assertTrue(np.allclose(p.probabilities.sum(1), 1, atol=1e-5))
            s = p.summary()
            self.assertGreater(s['accuracy'], 0.9, name)
            self.assertGreater(s['mean_IoU'], 0.75, name)

    def test_recommended_equals_pytorch_checkpoint(self):
        from shapevision.metrics import predict
        from shapevision.models import load_model
        lt, bt = predict(load_model(os.path.join(ROOT, 'models', 'recommended.pt'))[0], self.X, 'cpu')
        p = self.reg.engine('recommended').predict(self.X)
        self.assertLess(np.abs(p.boxes - bt).max() * 64, 1e-3)
        self.assertTrue(np.array_equal(p.class_ids, lt.argmax(1)))

    def test_single_equals_batch(self):
        e = self.reg.engine('recommended')
        batch = e.predict(self.X[:5])
        for i in range(5):
            one = e.predict(self.X[i])
            self.assertLess(np.abs(one.boxes[0] - batch.boxes[i]).max(), 1e-6)

    def test_no_iou_without_ground_truth(self):
        p = self.reg.engine('recommended').predict(self.X[:2])
        self.assertIsNone(p.iou)
        self.assertNotIn('iou', p.row(0))
        self.assertNotIn('mean_IoU', p.summary())

    def test_iou_and_corners(self):
        rng = np.random.default_rng(5)
        a = rng.uniform(0.1, 0.9, (50, 4)).astype(np.float32)
        b = rng.uniform(0.1, 0.9, (50, 4)).astype(np.float32)
        self.assertTrue(np.allclose(iou(a, b), shapes_iou(a, b)))
        self.assertTrue(np.allclose(corners_px([0.5, 0.5, 0.25, 0.25]), [24, 24, 40, 40]))

    def test_input_validation(self):
        for good in [self.X[0, 0], self.X[:3, 0], self.X[:2]]:
            self.assertEqual(as_batch(good)[0].shape[1:], (1, 64, 64))
        for bad in [np.zeros((64, 64, 3)), np.zeros((2, 32, 32)), np.array(['a']), np.zeros((0, 1, 64, 64)),
                    np.full((64, 64), np.nan)]:
            with self.assertRaises(InputError):
                as_batch(bad)
        a, w = as_batch(np.full((64, 64), 3.0))
        self.assertAlmostEqual(float(a.max()), 1.2, places=6)
        self.assertTrue(w)
        with self.assertRaises(InputError):
            self.reg.engine('recommended').predict(self.X[:3], true_labels=[0, 1])

    def test_missing_corrupt_altered_and_wrong_contract(self):
        tmp = tempfile.mkdtemp()
        try:
            with self.assertRaises(ModelError):
                Engine(os.path.join(tmp, 'none.onnx'))
            bad = os.path.join(tmp, 'corrupt.onnx')
            with open(bad, 'wb') as f:
                f.write(os.urandom(4096))
            with self.assertRaises(ModelError):
                Engine(bad)
            import onnx
            from onnx import TensorProto, helper
            g = helper.make_graph([helper.make_node('Identity', ['x'], ['y'])], 'g',
                                  [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3])],
                                  [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3])])
            other = os.path.join(tmp, 'other.onnx')
            onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid('', 18)]), other)
            with self.assertRaises(ModelError):
                Engine(other)
            # a registry whose recommended file was altered: the registry refuses it, the others still work
            os.makedirs(os.path.join(tmp, 'models', 'extra'))
            for n in ['recommended.onnx', 'teacher.onnx']:
                shutil.copy(os.path.join(ROOT, 'models', n), os.path.join(tmp, 'models', n))
            with open(os.path.join(tmp, 'models', 'recommended.onnx'), 'ab') as f:
                f.write(b'\0')
            shutil.copy(os.path.join(ROOT, 'models', 'model_config.json'), os.path.join(tmp, 'models'))
            reg = Registry(os.path.join(tmp, 'models', 'model_config.json'))
            self.assertTrue(reg.status('recommended').startswith('altered'))
            self.assertEqual(reg.status('baseline'), 'missing')
            self.assertEqual(reg.available(), ['teacher'])
            with self.assertRaises(ModelError):
                reg.engine('recommended')
            with self.assertRaises(ModelError):
                reg.engine('no_such_model')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_explain_outputs(self):
        e = self.reg.explain_engine()
        out = e.run(self.X[:4])
        self.assertEqual(out['heatmap'].shape, (4, 16, 16))
        self.assertTrue(np.allclose(out['heatmap'].sum((1, 2)), 1, atol=1e-5))
        rec = self.reg.engine('recommended').predict(self.X[:4])
        self.assertLess(np.abs(out['box'] - rec.boxes).max() * 64, 1e-3)
        self.assertEqual(out['block1'].shape, (4, 16, 64, 64))

    def test_works_offline(self):
        real = socket.socket.connect

        def refuse(*a, **k):
            raise OSError('network disabled for this test')
        socket.socket.connect = refuse
        try:
            reg = Registry()
            p = reg.engine('recommended', threads=2).predict(self.X[:4], self.y[:4], self.B[:4])
            self.assertEqual(p.n, 4)
        finally:
            socket.socket.connect = real

    def test_runtime_does_not_import_torch(self):
        code = ('import sys; import shapevision_ai, shapevision_ai.cli, shapevision_ai.render, shapevision_ai.preprocess; '
                'from shapevision_ai import Registry; r = Registry(); r.engine().predict(shapevision_ai.make_scene(5).image); '
                "print('torch' in sys.modules, 'shapevision' in sys.modules)")
        out = subprocess.run([PY, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(out, ['False', 'False'])


class TestUploads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = Registry().engine('recommended')
        cls.X, cls.y, cls.B = make_shapes(6, seed=31)

    def test_png_round_trip_is_localised(self):
        for k in range(6):
            up = load_upload(png_bytes(self.X[k, 0]), 'scene.png')
            self.assertEqual(up['kind'], 'image')
            self.assertIsNone(up['B'])                                  # no ground truth for images
            p = self.eng.predict(up['X'])
            self.assertEqual(int(p.class_ids[0]), int(self.y[k]))
            self.assertGreater(float(iou(p.boxes[0], self.B[k])), 0.7)

    def test_inverted_and_non_square_images(self):
        up = load_upload(png_bytes(self.X[0, 0], invert=True), 'inv.png')
        self.assertTrue(any('inverted' in s for s in up['steps']))
        self.assertEqual(int(self.eng.predict(up['X']).class_ids[0]), int(self.y[0]))
        up = load_upload(png_bytes(self.X[1, 0], pad_to=(128, 64)), 'wide.png')
        self.assertTrue(any('padded' in s for s in up['steps']))
        self.assertEqual(up['X'].shape, (1, 1, 64, 64))

    def test_array_uploads(self):
        buf = io.BytesIO()
        np.savez(buf, X=self.X, y=self.y, B=self.B)
        up = load_upload(buf.getvalue(), 'set.npz')
        p = self.eng.predict(up['X'], up['y'], up['B'])
        self.assertGreater(p.summary()['mean_IoU'], 0.8)
        buf = io.BytesIO()
        np.save(buf, self.X[:, 0])
        up = load_upload(buf.getvalue(), 'set.npy')
        self.assertEqual(up['X'].shape, (6, 1, 64, 64))
        self.assertIsNone(up['B'])

    def test_bad_uploads(self):
        buf = io.BytesIO()
        np.savez(buf, X=self.X, B=self.B[:2])
        cases = [(b'', 'empty.png'), (b'not an image at all', 'x.png'), (b'GIF89a broken', 'x.gif'),
                 (b'abc', 'x.exe'), (buf.getvalue(), 'wrong_boxes.npz'), (png_bytes(np.zeros((4, 4))), 'tiny.png')]
        for data, name in cases:
            with self.assertRaises(UploadError, msg=name):
                load_upload(data, name)
        buf = io.BytesIO()
        np.save(buf, np.array([{'a': 1}], dtype=object))
        with self.assertRaises(UploadError):
            load_upload(buf.getvalue(), 'pickle.npy')


class TestCommandLine(unittest.TestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_predict_json_and_refusals(self):
        code, out, _ = self.run_cli('predict', '--n', '3', '--json')
        self.assertEqual(code, 0)
        res = json.loads(out)
        self.assertEqual(len(res[0]['predictions']), 3)
        self.assertIn('mean_IoU', res[0]['summary'])
        self.assertEqual(self.run_cli('predict', '--seed', '1')[0], 2)
        self.assertEqual(self.run_cli('predict', '--model', 'nope')[0], 2)
        code, out, _ = self.run_cli('models')
        self.assertEqual(code, 0)
        self.assertIn('recommended', out)

    def test_save_png(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, 'demo.png')
            code, _, _ = self.run_cli('predict', '--n', '4', '--save', path)
            self.assertEqual(code, 0)
            self.assertGreater(os.path.getsize(path), 1000)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
