"""Correctness tests for data, losses, metrics and models (run: python -m unittest discover -s tests -v)."""
import os
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shapes import iou as shapes_iou                                         # noqa: E402
from shapevision import data                                                  # noqa: E402
from shapevision.losses import detection_loss, iou_loss, iou_terms            # noqa: E402
from shapevision.metrics import count_macs, square_boxes, summarise           # noqa: E402
from shapevision.models import build_model, count_parameters                  # noqa: E402

SIZE = 64
yy, xx = np.mgrid[0:SIZE, 0:SIZE]


def render_mask(c, s, cx, cy):
    """Object mask with the formulas of shapes.make_shapes (lines 19-24)."""
    if c == 0:
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= (s / 2) ** 2
    if c == 1:
        return (np.abs(xx - cx) <= s / 2) & (np.abs(yy - cy) <= s / 2)
    return (yy >= cy - s / 2) & (yy <= cy + s / 2) & (np.abs(xx - cx) <= (yy - (cy - s / 2)) / 2)


class TestData(unittest.TestCase):
    def test_split_is_fixed_stratified_and_disjoint(self):
        _, y, _ = data.training_pool()
        tr, va = data.stratified_split(y)
        self.assertEqual((len(tr), len(va)), (5000, 1000))
        self.assertEqual(len(np.intersect1d(tr, va)), 0)
        self.assertTrue(np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(6000)))
        for c in range(3):                        # every class within one image of its exact share
            self.assertLessEqual(abs((y[va] == c).sum() - 1000 * (y == c).mean()), 1)
        tr2, va2 = data.stratified_split(y)
        self.assertTrue(np.array_equal(va, va2))
        self.assertFalse(np.array_equal(va, data.stratified_split(y, seed=1)[1]))

    def test_fingerprint(self):
        X, y, B = data.training_pool()
        self.assertEqual(data.fingerprint(X[:10], y[:10]), data.fingerprint(X[:10].copy(), y[:10].copy()))
        self.assertNotEqual(data.fingerprint(X[:10]), data.fingerprint(X[1:11]))

    def test_test_set_is_locked_before_freeze(self):
        if os.path.exists(data.FREEZE_FILE):
            self.skipTest('decisions are frozen: the test set is unlocked')
        with self.assertRaises(PermissionError):
            data.load_test('unit test')

    def test_horizontal_flip_label_mapping(self):
        """Mirroring the image equals drawing the shape at x-centre 63 - cx (label 63/64 - xc)."""
        rng = np.random.default_rng(7)
        for _ in range(300):
            c, s = rng.integers(3), rng.uniform(10, 26)
            cx, cy = rng.uniform(s / 2 + 1, SIZE - s / 2 - 1, 2)
            self.assertTrue(np.array_equal(render_mask(c, s, cx, cy)[:, ::-1], render_mask(c, s, 63 - cx, cy)))
            self.assertAlmostEqual(data.FLIP_OFFSET - cx / 64, (63 - cx) / 64, places=12)

    def test_vertical_flip_label_mapping(self):
        """Up-down mirroring keeps circles and squares valid; triangles become inverted, but the
        mirrored box (y-centre 63 - cy) still encloses the mirrored mask exactly."""
        rng = np.random.default_rng(8)
        for _ in range(300):
            c, s = rng.integers(3), rng.uniform(10, 26)
            cx, cy = rng.uniform(s / 2 + 1, SIZE - s / 2 - 1, 2)
            flipped = render_mask(c, s, cx, cy)[::-1, :]
            if c < 2:
                self.assertTrue(np.array_equal(flipped, render_mask(c, s, cx, 63 - cy)))
            else:
                self.assertFalse(np.array_equal(flipped, render_mask(c, s, cx, 63 - cy)))
                rows = np.flatnonzero(flipped.any(1))
                self.assertGreaterEqual(rows[0], (63 - cy) - s / 2 - 1e-9)
                self.assertLessEqual(rows[-1], (63 - cy) + s / 2 + 1e-9)

    def test_augment_moves_boxes_with_images(self):
        g = torch.Generator().manual_seed(0)
        x, b = torch.rand(64, 1, 64, 64), torch.rand(64, 4)
        xo, bo = data.augment(x, b, {'hflip': True}, g)
        flipped = 0
        for i in range(64):
            if torch.equal(xo[i], x[i]):
                self.assertTrue(torch.equal(bo[i], b[i]))
            else:
                flipped += 1
                self.assertTrue(torch.equal(xo[i], x[i].flip(-1)))
                self.assertAlmostEqual(bo[i, 0].item(), (63 / 64 - b[i, 0]).item(), places=6)
                self.assertTrue(torch.equal(bo[i, 1:], b[i, 1:]))
        self.assertTrue(0 < flipped < 64)
        self.assertTrue(torch.equal(b, b.clone()))     # input boxes untouched


class TestLosses(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.p = rng.uniform([0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.4, 0.4], (500, 4))
        self.t = rng.uniform([0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.4, 0.4], (500, 4))

    def test_iou_matches_shapes_iou(self):
        got = iou_terms(torch.tensor(self.p), torch.tensor(self.t), eps=0)[0].numpy()
        np.testing.assert_allclose(got, shapes_iou(self.p, self.t), rtol=0, atol=1e-12)

    def test_perfect_and_disjoint_boxes(self):
        t = torch.tensor(self.t, dtype=torch.float32)
        for kind in ('iou', 'giou', 'diou'):
            self.assertLess(iou_loss(t, t, kind).item(), 1e-5)
        a = torch.tensor([[0.2, 0.2, 0.1, 0.1]])
        b = torch.tensor([[0.8, 0.8, 0.1, 0.1]])
        self.assertAlmostEqual(iou_loss(a, b, 'iou').item(), 1.0, places=6)
        self.assertGreater(iou_loss(a, b, 'giou').item(), 1.0)     # GIoU still has a gradient when IoU = 0
        self.assertGreater(iou_loss(a, b, 'diou').item(), 1.0)

    def test_giou_and_diou_are_at_least_iou_loss(self):
        p, t = torch.tensor(self.p), torch.tensor(self.t)
        base = iou_loss(p, t, 'iou').item()
        self.assertGreaterEqual(iou_loss(p, t, 'giou').item(), base - 1e-12)
        self.assertGreaterEqual(iou_loss(p, t, 'diou').item(), base - 1e-12)

    def test_gradients_are_finite_for_degenerate_boxes(self):
        p = torch.tensor([[0.5, 0.5, 0.0, 0.0], [0.1, 0.9, 1e-8, 0.3]], requires_grad=True)
        t = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]])
        for kind in ('iou', 'giou', 'diou'):
            p.grad = None
            iou_loss(p, t, kind).backward()
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_default_loss_is_the_baseline_loss(self):
        torch.manual_seed(0)
        logits, box = torch.randn(64, 3), torch.rand(64, 4)
        y, b = torch.randint(0, 3, (64,)), torch.rand(64, 4)
        expected = F.cross_entropy(logits, y) + 5 * F.smooth_l1_loss(box, b, beta=0.05)
        self.assertTrue(torch.equal(detection_loss(logits, box, y, b, None)[0], expected))


class TestModelsAndMetrics(unittest.TestCase):
    def test_baseline_size(self):
        model = build_model()
        self.assertEqual(count_parameters(model), 548_615)
        # conv 64*64*16*9 + 32*32*32*16*9 + 16*16*64*32*9 + dense 4096*128 + heads 128*7
        self.assertEqual(count_macs(model), 589_824 + 4_718_592 + 4_718_592 + 524_288 + 896)

    def test_every_variant_runs_and_boxes_are_valid(self):
        variants = [{}, {'batchnorm': True}, {'coordconv': True}, {'centre': 'softargmax'}, {'square': True},
                    {'pool_grid': 4, 'hidden': 64}, {'pool_grid': 1, 'hidden': 0, 'coordconv': True},
                    {'separable': True, 'batchnorm': True, 'channels': [8, 16, 32]},
                    {'convs_per_block': 2, 'batchnorm': True}, {'centre': 'softargmax', 'square': True, 'pool_grid': 2}]
        x = torch.rand(5, 1, 64, 64)
        for v in variants:
            with self.subTest(v=v):
                model = build_model(v).eval()
                logits, box = model(x)
                self.assertEqual(tuple(logits.shape), (5, 3))
                self.assertEqual(tuple(box.shape), (5, 4))
                self.assertTrue(((box > 0) & (box < 1)).all())
                if v.get('square'):
                    self.assertTrue(torch.equal(box[:, 2], box[:, 3]))
                count_macs(model)

    def test_unknown_option_is_rejected(self):
        with self.assertRaises(KeyError):
            build_model({'batch_norm': True})

    def test_softargmax_grid_is_in_label_units(self):
        model = build_model({'centre': 'softargmax'})
        self.assertAlmostEqual(model.grid_x[0].item(), 1.5 / 64)       # first 4x4 cell: pixels 0..3, centre 1.5
        self.assertAlmostEqual(model.grid_x[15].item(), 61.5 / 64)
        self.assertAlmostEqual(model.grid_y[16].item(), 5.5 / 64)

    def test_metrics_follow_baseline_definitions(self):
        rng = np.random.default_rng(1)
        B = rng.uniform(0.2, 0.4, (100, 4)).astype(np.float32)
        boxes = (B + rng.normal(0, 0.02, B.shape)).astype(np.float32)
        y = rng.integers(0, 3, 100)
        logits = np.eye(3)[y] + rng.normal(0, 0.4, (100, 3))
        m, io = summarise(logits, boxes, y, B)
        self.assertAlmostEqual(m['class_accuracy'], float((logits.argmax(1) == y).mean()))
        self.assertAlmostEqual(m['mean_IoU'], float(shapes_iou(boxes, B).mean()))
        self.assertAlmostEqual(m['IoU_ge_0.75'], float((io >= 0.75).mean()))
        sq = square_boxes(boxes)
        self.assertTrue(np.array_equal(sq[:, 2], sq[:, 3]))
        self.assertTrue(np.allclose(sq[:, 2], boxes[:, 2:].mean(1)))


if __name__ == '__main__':
    unittest.main()
