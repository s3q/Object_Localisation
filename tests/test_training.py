"""Training-loop tests: exact equivalence with baseline.py and exact resume after an interruption."""
import ast
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shapevision import data                     # noqa: E402
from shapevision.experiments import get          # noqa: E402
from shapevision.train import train_run          # noqa: E402


def baseline_localiser_class():
    """The Localiser class of baseline.py, loaded from its source without running the script."""
    with open(os.path.join(ROOT, 'baseline.py'), encoding='utf-8') as f:
        tree = ast.parse(f.read())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Localiser')
    ns = {'torch': torch, 'nn': torch.nn, 'F': F}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'baseline.py', 'exec'), ns)
    return ns['Localiser']


def quiet(_msg):
    pass


class Interrupt(Exception):
    pass


class TestTraining(unittest.TestCase):
    def test_identical_to_baseline_training_loop(self):
        """Same seed and images: the default configuration ends with exactly the weights that the
        loop of baseline.py (lines 37-45, copied below) produces."""
        n = 640
        X, y, B = (torch.tensor(np.asarray(a[:n])) for a in data.training_pool())
        torch.manual_seed(0)                                         # --- baseline.py, verbatim logic ---
        model = baseline_localiser_class()()
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        for _ in range(2):
            model.train()
            for j in torch.randperm(len(X)).split(64):
                c, b = model(X[j])
                loss = F.cross_entropy(c, y[j]) + 5 * F.smooth_l1_loss(b, B[j], beta=0.05)
                opt.zero_grad(); loss.backward(); opt.step()
        expected = list(model.state_dict().values())

        cfg = get('p2_baseline')
        cfg['optim']['epochs'] = 2
        result = train_run(cfg, seed=0, split='full', subset=(n, 0), device='cpu', log=quiet)
        got = list(result['_model_file']['state_dict'].values())
        self.assertEqual(len(got), len(expected))
        for a, b in zip(got, expected):
            self.assertTrue(torch.equal(a, b))

    def test_resume_after_interruption_is_exact(self):
        cfg = get('p2_hflip')                    # augmentation: also checks the second random stream
        cfg['optim'].update(epochs=3, schedule='cosine')
        cfg['select'] = 'best'
        ref = train_run(cfg, seed=5, split='dev', subset=(320, 100), device='cpu', log=quiet)

        tmp = tempfile.mkdtemp()
        try:
            def stop_after_two(msg):
                if 'epoch   2/3' in msg:
                    raise Interrupt
            with self.assertRaises(Interrupt):
                train_run(cfg, seed=5, split='dev', run_dir=tmp, subset=(320, 100), device='cpu', log=stop_after_two)
            self.assertTrue(os.path.exists(os.path.join(tmp, 'last.pt')))
            res = train_run(cfg, seed=5, split='dev', run_dir=tmp, subset=(320, 100), device='cpu', log=quiet)
            for a, b in zip(res['_model_file']['state_dict'].values(), ref['_model_file']['state_dict'].values()):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(res['val'], ref['val'])
            self.assertEqual(res['selected_epoch'], ref['best_epoch'])
            for name in ('metrics.json', 'model.pt', 'val_predictions.npz', 'config.json'):
                self.assertTrue(os.path.exists(os.path.join(tmp, name)), name)
            self.assertFalse(os.path.exists(os.path.join(tmp, 'last.pt')))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
