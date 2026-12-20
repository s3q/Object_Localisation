# Deployment — install, launch and run offline

ShapeVision AI runs the trained models on a normal CPU, with no GPU and no internet connection. Two front ends share one inference engine (`shapevision_ai/`):

- the **dashboard** (Streamlit + Plotly), 9 pages;
- the **command line** (`python -m shapevision_ai`, `infer.py`, `predict.bat`).

**Runtime.** numpy, ONNX Runtime and Pillow, plus Streamlit, Plotly and pandas for the dashboard.
- PyTorch is not needed: the models are ONNX files.
- The research results are read from `dashboard/data/`.

## 1. Requirements

| | |
|---|---|
| Operating system | Windows 10/11 (launcher scripts provided), macOS or Linux (commands below) |
| Python | 3.10 or newer (tested: 3.13.12) |
| Disk | about 500 MB for the dashboard environment; the package itself is 22 MB |
| Memory | about 170–270 MB while the dashboard runs; up to about 470 MB after a stress test with three models (measured on the project PC) |
| Network | only once, to install the packages (or not at all with a wheel folder, Section 4) |

## 2. Install and launch

**Windows: double-click `launch_dashboard.bat`.**
- On the first run it creates `.venv-app` and installs `requirements-app.txt`.
- It then opens the dashboard at <http://localhost:8501>.
- If the research environment `.venv` already has Streamlit, it uses that instead.

**Any system, by hand:**
```
python -m venv .venv-app
.venv-app\Scripts\activate                # macOS/Linux: source .venv-app/bin/activate
pip install -r requirements-app.txt        # inference only: pip install -r requirements-inference.txt
streamlit run dashboard/app.py --server.address localhost
```

**Command line (no dashboard):**
```
python -m shapevision_ai models                            # registered models, status (ok / missing / altered)
python -m shapevision_ai predict                           # 8 synthetic images (seed 2026), default model
python -m shapevision_ai predict --image photo.png --json  # a picture; every preprocessing step is listed
python -m shapevision_ai predict --npz annotated.npz       # X + true y / B -> accuracy and IoU
python -m shapevision_ai predict --model teacher --n 16 --save demo.png
python -m shapevision_ai benchmark                         # batch-1 latency on this CPU
```
On Windows, `predict.bat ...` does the same with the local environment (in PowerShell: `.\predict.bat ...`).

## 3. What "offline" means here

- **No network access at run time.** The engine and the dashboard make no network requests. Streamlit's usage statistics are switched off (`.streamlit/config.toml`, and again in the launcher). The server listens only on `localhost`. A unit test runs inference with network connections blocked.
- **Fonts and chart code are bundled.** Streamlit ships its interface and the Plotly library itself, so no CDN is used.
- **Models are verified before use.** Each file's SHA-256 is checked against `models/model_config.json` before it is loaded:
  - a missing, altered or corrupt file is reported and disabled;
  - the other models keep working.

## 4. Installing on a computer without internet

On a connected computer with the same operating system and Python version:
```
pip download -r requirements-app.txt -d wheels        # about 110 MB
```
Copy the whole folder, including `wheels/`, to the offline computer. `launch_dashboard.bat` installs from `wheels/` when that folder exists. By hand:
```
pip install --no-index --find-links wheels -r requirements-app.txt
```

## 5. Contents of the deployment package (`dist/ShapeVisionAI/`)

| Path | Content |
|---|---|
| `launch_dashboard.bat`, `predict.bat` | Windows launchers |
| `requirements-inference.txt`, `requirements-app.txt` | runtime packages (no PyTorch); `requirements-app-lock.txt` lists the exact tested versions |
| `.streamlit/config.toml` | offline, private settings |
| `shapevision_ai/` | engine, generator replica, preprocessing, rendering, command line |
| `dashboard/` | the 9-page app and its data: recorded results, classification metrics, figures, documents |
| `models/recommended.onnx` | **default model** (180 KiB) |
| `models/recommended_int8.onnx`, `models/teacher.onnx` | optional INT8 variant; most accurate model |
| `models/extra/baseline.onnx`, `combined_c.onnx`, `recommended_explain.onnx` | comparison models and the heat-map/activation model |
| `models/model_config.json`, `models/MODEL_CARD.md` | registry (hashes, contract, recorded metrics) and model card |

**Not included:**
- the report and the slides: they carry names and student IDs, and belong to the submission package;
- the 341 experimental checkpoints;
- PyTorch;
- the training code and the test images.

The research repository keeps the experimental checkpoints, the training code and the logs.

## 6. Checks

```
python -m unittest tests.test_engine tests.test_app     # engine + dashboard (research environment, about 1 minute)
python -m shapevision_ai models                         # every model "ok"
```

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A model shows "missing" or "altered" | The file was moved or changed. Restore it from the package; the hash must match `model_config.json`. |
| `onnxruntime` fails to install | It needs 64-bit Python 3.10+. Check with `python -c "import struct; print(struct.calcsize('P') * 8)"`. |
| The browser does not open | Open <http://localhost:8501> by hand. Port taken: add `--server.port 8502`. |
| Uploaded photo gives odd results | Expected: the models only know synthetic shapes on noise (see the model card). |
