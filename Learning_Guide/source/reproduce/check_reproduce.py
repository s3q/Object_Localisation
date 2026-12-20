"""Checks, without any training, that my_shapevision.py is identical to the project code.

    .venv/Scripts/python.exe Learning_Guide/source/reproduce/check_reproduce.py [temporary folder]

1. the validation split equals outputs/experiments/split_indices.json
2. the Student has 44,326 parameters and, with the same seed, the same first weights as the project model
3. with the deployed weights (models/recommended.pt) it gives the same outputs as the project model and the ONNX file
4. its loss equals the project's detection loss
5. an ONNX export of it runs in ONNX Runtime with the same results
Only generated scenes with seed 2026 are used, never the test set.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, ROOT]

import my_shapevision as my                                               # noqa: E402
from shapes import make_shapes                                            # noqa: E402
from shapevision import experiments                                       # noqa: E402
from shapevision.losses import detection_loss                             # noqa: E402
from shapevision.models import build_model, count_parameters, load_model  # noqa: E402

results = {}
X, y, B = make_shapes(6000, seed=0)
saved = json.load(open(os.path.join(ROOT, 'outputs', 'experiments', 'split_indices.json'), encoding='utf-8'))
tr, va = my.stratified_split(y)
results['1 split equals the saved split'] = bool(np.array_equal(va, saved['val_idx']) and np.array_equal(tr, saved['train_idx']))

cfg = experiments.get('p4_s50_long')
torch.manual_seed(0)
ref = build_model(cfg['model'])
torch.manual_seed(0)
mine = my.Student()
results['2a parameters'] = count_parameters(mine)
results['2b same first weights as the project model (seed 0)'] = all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), mine.state_dict().values()))

deployed, _ = load_model(os.path.join(ROOT, 'models', 'recommended.pt'))
mine.load_state_dict(deployed.state_dict())
mine.eval()
Xd, yd, Bd = make_shapes(64, seed=2026)
with torch.no_grad():
    l1, b1 = deployed(torch.tensor(Xd))
    l2, b2 = mine(torch.tensor(Xd))
results['3a max difference to the project model'] = float(max((l1 - l2).abs().max(), (b1 - b2).abs().max()))
import onnxruntime as ort                                                 # noqa: E402
s = ort.InferenceSession(os.path.join(ROOT, 'models', 'recommended.onnx'), providers=['CPUExecutionProvider'])
lo, bo = s.run(None, {'image': Xd})
results['3b max difference to models/recommended.onnx'] = float(max(np.abs(lo - l2.numpy()).max(), np.abs(bo - b2.numpy()).max()))
yt, Bt = torch.tensor(yd), torch.tensor(Bd)
ref_loss, _ = detection_loss(l1, b1, yt, Bt, cfg['loss'])
results['4 loss difference'] = float(abs(ref_loss - my.loss_fn(l2, b2, yt, Bt)))

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
path = os.path.join(out, 'my_student.onnx')
torch.onnx.export(mine, (torch.tensor(Xd[:4]),), path, input_names=['image'], output_names=['logits', 'box'],
                  dynamic_shapes={'x': {0: torch.export.Dim('batch', min=1, max=4096)}}, dynamo=True, opset_version=18)
lo2, bo2 = ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'image': Xd})
results['5 max difference of my ONNX export'] = float(max(np.abs(lo2 - l2.numpy()).max(), np.abs(bo2 - b2.numpy()).max()))
mean_iou = float(my.iou(bo2, Bd).mean())
results['5b mean IoU on 64 generated scenes (seed 2026)'] = round(mean_iou, 4)
print(json.dumps(results, indent=1))
ok = results['1 split equals the saved split'] and results['2a parameters'] == 44326 and results['2b same first weights as the project model (seed 0)'] \
    and results['3a max difference to the project model'] < 1e-5 and results['3b max difference to models/recommended.onnx'] < 1e-4 \
    and results['4 loss difference'] < 1e-5 and results['5 max difference of my ONNX export'] < 1e-4
print('ALL CHECKS PASSED' if ok else 'CHECK FAILED')
sys.exit(0 if ok else 1)
