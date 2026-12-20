# Rebuilding the project from an empty folder {#ch-reproduce}

::goals
- Rebuild every stage on a new Windows computer, with commands, code and the output to expect.
- Know which steps need a GPU (none), how long each takes, and the usual mistakes.
::end

There are two routes. **Route A** uses the project files: copy the repository and run its scripts. **Route B** writes the method yourself. For Route B this guide provides one compact file, `Learning_Guide/source/reproduce/my_shapevision.py` (135 lines), which contains the split, the final model, the loss, the schedule and the training loop. {M} `check_reproduce.py` in the same folder proves without any training that this file gives the same split, the same 44,326 parameters, the same first weights for the same seed, the same outputs for the deployed weights and the same loss as the project code:

::output check_reproduce.py on the project PC (19 December 2026)
"1 split equals the saved split": true,
"2a parameters": 44326,
"2b same first weights as the project model (seed 0)": true,
"3a max difference to the project model": 0.0,
"3b max difference to models/recommended.onnx": 1.14e-05,
"4 loss difference": 0.0,
"5 max difference of my ONNX export": 1.14e-05,
ALL CHECKS PASSED
::end

## Do I need a GPU?

No. Every model of the project can be trained on a normal CPU. The GPU only saved time and money in the cloud.

::table tab-times | Training times per run (measured on the hardware named; the CPU time of the final model is an estimate) | widths=5.4,3.0,3.4,5.2 align=lccl
| Training | Updates | Measured time | Where |
| `baseline.py`, 6 epochs | 564 | 17.6 s | project PC, Ryzen 5 7600X |
| C, 30 epochs | 2,370 | 114 s (mean) | cloud CPU container, 4 cores |
| teacher D, 60 epochs | 9,420 | 9.3 s per epoch | cloud CPU container (benchmark) |
| teacher D, 60 epochs | 9,420 | 93 s | cloud T4 GPU |
| final model, 60 epochs | 9,420 | 60 s; about 8 min on a 4-core CPU (estimate: 4 × the updates of C, same trunk) | cloud T4 GPU |
::end

## The nineteen steps {#sec-steps}

### Step 1: Python {#sec-step-python}

Install Python 3.13 from python.org (tick “Add python.exe to PATH”). Check in PowerShell:

::snippet powershell | PowerShell
py -3.13 --version          # expected: Python 3.13.x
::end

### Step 2: an empty folder and a virtual environment

A *virtual environment* is a private Python installation for one project, so that its packages do not clash with others.

::snippet powershell | PowerShell
mkdir C:\work\shapevision; cd C:\work\shapevision
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1     # the prompt now starts with (.venv)
::end

If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.venv\Scripts\python.exe` directly in every command.

### Step 3: the packages

::snippet powershell | PowerShell; the versions are those of the project (`requirements-lock.txt`)
python -m pip install --upgrade pip
python -m pip install numpy==2.5.5 torch==2.15.0 matplotlib==3.11.2 pandas==3.1.2 scikit-learn==1.10.0
python -m pip install onnx==1.23.2 onnxscript==0.7.2 onnxruntime==1.32.0 pillow==13.0.0
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.15.0 False on a CPU-only PC
::end

Other versions work too, but the last digits of the results will differ (@sec-seeds).

### Step 4: the data set

Copy `shapes.py` of the course into the folder, unchanged. Check it:

::snippet powershell | PowerShell
python -c "from shapes import make_shapes; X,y,B = make_shapes(6000, seed=0); print(X.shape, X.dtype, y[:8], B[5])"
::end

::output Expected
(6000, 1, 64, 64) float32 [2 1 0 1 1 1 0 0] [0.7220863  0.41101208 0.35699347 0.35699347]
::end

Image 5 is the square of @sec-example. If your numbers differ, the file or the NumPy version differs.

### Step 5: the network

Copy `baseline.py` of the course, unchanged. Its class `Localiser` is the network of @ch-baseline. Count its parameters without training:

::snippet python | count.py
import ast, torch, torch.nn as nn, torch.nn.functional as F
src = open('baseline.py', encoding='utf-8').read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == 'Localiser')
ns = {'torch': torch, 'nn': nn, 'F': F}
exec(compile(ast.Module(body=[cls], type_ignores=[]), 'baseline.py', 'exec'), ns)   # only the class, no training
model = ns['Localiser']()
print(sum(p.numel() for p in model.parameters()))                                 # expected: 548615
print([tuple(o.shape) for o in model(torch.zeros(2, 1, 64, 64))])                 # [(2, 3), (2, 4)]
::end

### Step 6: train the baseline

::snippet powershell | PowerShell (about 20 s on a modern CPU)
python baseline.py
::end

::output Expected on the project versions (Ryzen 5 7600X)
epoch 1: accuracy 0.652  mean IoU 0.565
epoch 2: accuracy 0.986  mean IoU 0.727
epoch 3: accuracy 0.995  mean IoU 0.776
epoch 4: accuracy 0.999  mean IoU 0.798
epoch 5: accuracy 0.999  mean IoU 0.823
epoch 6: accuracy 1.000  mean IoU 0.838
{"class accuracy": 1.0, "mean IoU": 0.8385, "IoU >= 0.5": 0.99, "IoU >= 0.75": 0.868, "training time (s)": 17.6, "parameters": 548615}
::end

On another computer, mean IoU between about 0.81 and 0.85 is normal (ten-seed range 0.806–0.845).

### Step 7: the metrics

The four metrics of the project need five lines (@sec-iou, @sec-class-metrics). The function is in the reference file:

::code Learning_Guide/source/reproduce/my_shapevision.py:118-124

For confusion matrices and F1, `sklearn.metrics.confusion_matrix(y_true, y_pred)` and `classification_report(..., digits=4)` give the same numbers as the formulas of @eq-prf.

### Step 8: the validation split

::code Learning_Guide/source/reproduce/my_shapevision.py:23-33

Check: 5,000 and 1,000 indices, class counts (334, 336, 330), first validation indices 0, 1, 9, 10, 14, 18. Never take validation images from the test set, and never make new images with `seed=1`.

### Step 9: one enhancement at a time

Make the training configurable instead of copying the file for every idea. In the reference file every important choice is one argument or one line: `epochs`, `batch`, the loss in `loss_fn`, the model in `Student`. With the project code, one change is one registry entry (@sec-protocol):

::snippet powershell | PowerShell, Route A (project files)
python run_experiments.py p2_baseline p2_epochs30 p2_giou p2_softargmax --seeds 0 1 2
python phase2_report.py                     # tables and figures in outputs/phase2/
::end

### Step 10: controlled comparisons

Train every variant and its reference with the same seeds on the same split, save the validation mean IoU of each run, then apply the rule of @sec-rule:

::snippet python | decide.py
import numpy as np
def decide(new, ref, acc_new, acc_ref):
    new, ref = np.asarray(new), np.asarray(ref)
    delta = new.mean() - ref.mean()
    se = np.sqrt(new.var(ddof=1) / len(new) + ref.var(ddof=1) / len(ref))
    if np.mean(acc_ref) - np.mean(acc_new) > 0.005:
        return delta, se, 'reject (accuracy)'
    return delta, se, 'keep' if delta > 2 * se else 'inconclusive: run seeds 3 and 4' if delta > 0 else 'reject'
print(decide([0.8879, 0.8943, 0.9001], [0.8880, 0.8682, 0.8683], [0.999, 1.0, 0.999], [0.999, 1.0, 0.999]))   # cosine on R: keep
::end

### Step 11: combine the kept changes

C = 30 epochs + cosine decay + soft-argmax + smooth-L1 and GIoU. In the reference file: `train(epochs=30, batch=64)` with a model whose dense part reads the full 8 × 8 map (`Student(grid=8, hidden=128)`, 548,422 parameters). Expect about 0.93 validation mean IoU. Then remove one part at a time (leave-one-out).

### Step 12: the teacher

D = C + two convolutions per block + 60 epochs + batch size 32. Change the trunk to two 3 × 3 convolutions per block (`p3_hp_deep` in `shapevision/experiments.py`, line 181). Expect about 0.959. On a CPU this takes about 10 minutes per run (@tab-times).

### Step 13: the compact students

::code Learning_Guide/source/reproduce/my_shapevision.py:37-66 | The final model in 30 lines

For the other students change `grid` (4, 2, 1) and `hidden` (128, 48, 80, 32), and for the smallest models the channel list. Check every count with `sum(p.numel() for p in model.parameters())` against @tab-students.

### Step 14: soft-argmax and the training loop

Lines 52–55 and 61–64 of the file above are the soft-argmax head of @ch-softargmax. The loss and the loop:

::code Learning_Guide/source/reproduce/my_shapevision.py:70-115

::snippet powershell | PowerShell (copy shapes.py and my_shapevision.py into the folder)
python my_shapevision.py --epochs 60 --batch 32 --seed 0          # development run: prints validation every 10 epochs
python my_shapevision.py --epochs 60 --batch 32 --seed 0 --full   # final retraining on all 6,000 images
::end

Expect a validation mean IoU near 0.95 at epoch 60 (project: 0.9524, 0.9475 and 0.9519 for seeds 0–2) and accuracy near 0.999.

### Step 15: distillation (optional)

Train the teacher on the same 5,000 images, compute its outputs once, and add the two terms of @eq-kd to `loss_fn`:

::code shapevision/losses.py:81-89

Expect better accuracy and worse boxes for this data (@ch-distillation).

### Step 16: export to ONNX

::snippet python | export.py
import torch
from my_shapevision import Student
model = Student()
model.load_state_dict(torch.load('my_student_full_s0.pt', weights_only=True))
model.eval()
x = torch.zeros(4, 1, 64, 64)
torch.onnx.export(model, (x,), 'my_student.onnx', input_names=['image'], output_names=['logits', 'box'],
                  dynamic_shapes={'x': {0: torch.export.Dim('batch', min=1, max=4096)}}, dynamo=True, opset_version=18)
::end

The file should be about 180 KiB. Compare its outputs with PyTorch on a few generated images (difference below 10⁻⁴), as `check_reproduce.py` does.

### Step 17: offline inference on the CPU

::snippet python | predict.py (needs only numpy, onnxruntime and shapes.py)
import time, numpy as np, onnxruntime as ort
from shapes import make_shapes, iou
so = ort.SessionOptions(); so.intra_op_num_threads = 1
s = ort.InferenceSession('my_student.onnx', sess_options=so, providers=['CPUExecutionProvider'])
X, y, B = make_shapes(200, seed=2026)                      # new pictures, never seed 0 or 1
logits, box = s.run(None, {'image': X})
print('accuracy', (logits.argmax(1) == y).mean(), 'mean IoU', iou(box, B).mean())
t = []
for _ in range(500):
    t0 = time.perf_counter_ns(); s.run(None, {'image': X[:1]}); t.append(time.perf_counter_ns() - t0)
print('median latency', np.median(t) / 1e6, 'ms')          # project PC: 0.148 ms
::end

### Step 18: the dashboard

Copy `dashboard/`, `shapevision_ai/`, `models/` and `launch_dashboard.bat` from the project, then:

::snippet powershell | PowerShell
python -m pip install pandas plotly streamlit==1.68.0
python -m streamlit run dashboard/app.py          # opens http://localhost:8501
::end

To show your own model, put its ONNX file into `models/` and add an entry with its SHA-256 checksum to `models/model_config.json` (`tools/export_app_models.py` writes these entries).

### Step 19: verify

::table tab-verify | What to check at the end | widths=6.2,10.8 align=ll
| Check | How |
| the reference file equals the project | `python check_reproduce.py` → ALL CHECKS PASSED |
| the project code is intact | `python -m unittest discover -s tests` (91 tests) |
| your split | 334 / 336 / 330, first indices 0, 1, 9, 10, 14 |
| your final model | 44,326 parameters; validation mean IoU about 0.95; file about 180 KiB |
| the test set was used once | open it only after all choices are written down; keep a log |
::end

## Troubleshooting and common mistakes {#sec-mistakes}

::table tab-trouble | Problems and their causes | widths=6.0,11.0 align=ll
| Symptom | Likely cause and fix |
| `ModuleNotFoundError: shapes` | start Python in the folder that contains `shapes.py` |
| results differ in the last digits | another PyTorch, NumPy or processor; compare averages over seeds, not single runs |
| every box is shifted by one pixel after flipping | use x′ = 63/64 − x, not 1 − x (@eq-flip) |
| accuracy stays near 0.33 for many epochs | a student with a 1 × 1 grid on the guessing plateau; try another seed, a 2 × 2 grid or more updates (@sec-plateau) |
| loss is `nan` | a width or height became negative: keep the sigmoid on the size outputs |
| the validation score is suspiciously high | the validation images leaked into training, or the epoch was chosen on the same images (@sec-p2-training) |
| export error about dynamic shapes | the name in `dynamic_shapes` must be the argument name of `forward` (`x`) |
| ONNX file contains your folder names | remove the node metadata before sharing (`shapevision/deploy.py`, `strip_onnx`) |
| test score much higher than all validation scores | check that `seed=1` images were never generated for training |
::end

::warn The five most common mistakes
1. Training or tuning on `make_shapes(..., seed=1)`, the test set.
2. Choosing the epoch, the threshold or the model on the test set.
3. Comparing single runs instead of averages over seeds.
4. Forgetting `opt.zero_grad()`, so that gradients add up from step to step.
5. Putting a softmax into `forward` while using `F.cross_entropy`.
::end

::summary
- Python 3.13, a virtual environment, eight packages, the two course files: then `python baseline.py` gives about 0.84.
- `my_shapevision.py` contains the split, the final model, the loss and the loop in 135 lines, verified against the project.
- A CPU is enough for everything; the final model needs about 9,420 updates.
- Check every step against the expected numbers of this chapter.
::end
