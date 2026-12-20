# The dashboard: ShapeVision AI {#ch-dashboard}

::goals
- Know how the interactive application is organised and why it needs neither PyTorch nor the internet.
- Follow one uploaded picture through every function until the box appears on the screen.
- Understand how the pages show research results without recomputing them.
::end

## What it is and how to start it

ShapeVision AI is a web application with nine pages, written with Streamlit. Streamlit turns a Python script into a web page: every widget (a slider, a file upload) is one line of Python, and when the user changes it, the script runs again from the top. The app runs on the user's own computer in the browser at `http://localhost:8501`.

::snippet bash | Starting the dashboard (Windows, project folder)
.venv\Scripts\python.exe -m pip install -r requirements-app.txt   # numpy, onnxruntime, pillow, pandas, plotly, streamlit
.venv\Scripts\python.exe -m streamlit run dashboard/app.py         # or double-click launch_dashboard.bat
::end

::fig fig-shot-overview | docs/screenshots/01_overview.png | 15.0 | The overview page. Every number comes from the recorded results; the picture on the right is a live prediction. | Screenshot of the overview page with key numbers and a live prediction

Two kinds of content are on every page, and the app marks which is which with small labels:

- **Recorded results** (test and validation numbers, learning curves, decisions) are read from `dashboard/data/`. The script `tools/build_app_data.py` compiles them once from the research outputs. The app never trains and never opens the test set.
- **Live predictions** come from the ONNX models in `models/`, executed by ONNX Runtime on the CPU.

## The folders {#sec-folders}

::snippet text | The parts of the project that the app uses
dashboard/
  app.py                 page list and navigation (62 lines)
  common.py              data loading, model registry, colours, figures shared by all pages
  diagram.py             architecture drawings as SVG, generated from the model configuration
  views/                 one file per page: overview, inference_lab, dataset_explorer,
                         experiment_explorer, model_comparison, classification,
                         architecture, robustness_lab, research
  data/                  recorded results (CSV, JSON, NPZ), compiled by tools/build_app_data.py
shapevision_ai/          the deployment engine: numpy + ONNX Runtime + Pillow, no PyTorch
  engine.py              model registry, input checks, prediction, IoU
  preprocess.py          uploaded files -> 64 x 64 images on the generator scale
  synthetic.py           exact replica of shapes.make_shapes with optional controls
  render.py              PNG pictures with the boxes
  cli.py                 command line: python -m shapevision_ai predict | models | benchmark
models/
  model_config.json      registry: files, SHA-256 checksums, input and output contract
  recommended.onnx       the final model (184,215 bytes)
  teacher.onnx, recommended_int8.onnx, teacher_int8.onnx, extra/*.onnx
::end

::code dashboard/app.py:21-32 | The nine pages

## Loading a model safely {#sec-registry}

The engine never loads a file just because it exists. `models/model_config.json` lists every allowed model with its SHA-256 checksum. If a file is missing, altered or does not have the expected input `image` of shape (N, 1, 64, 64) and the outputs `logits` and `box`, the engine refuses it with a clear message, and the page shows which model is unavailable instead of crashing.

::code shapevision_ai/engine.py:270-290 | Registry: status of a model and its engine

::code dashboard/common.py:95-126 | Streamlit keeps one registry and one engine per model in memory (`st.cache_resource`) and runs a throw-away prediction first, so that the first measured time is not the start-up of ONNX Runtime

## From an uploaded picture to the result {#sec-upload-path}

::fig fig-path | ch14_path.png | 16.6 | The path of an uploaded picture through the code. | Flow of an upload through six functions

1. **The browser** sends the file. `st.file_uploader` returns its bytes (`dashboard/views/inference_lab.py`, lines 131–149).
2. **`load_upload`** checks the type and size (at most 25 MB) and decides: an array file (`.npy`, `.npz`) is used as it is; a picture goes to `prepare_photo`.
3. **`prepare_photo`** turns any picture into what the network knows: a grey 64 × 64 image with a dark background near 0.15 and a bright object near 0.8.

::code shapevision_ai/preprocess.py:121-156

::fig fig-preprocess | ch14_preprocess.png | 17.0 | The real preprocessing code on a drawn example: a dark square on uneven bright paper. The picture is padded, shrunk, inverted (the median is brighter than 0.5) and rescaled; then the final model predicts. | Five steps from an uploaded picture to the prediction

4. **`Engine.predict`** checks the array, runs the ONNX graph in chunks of 64 images and turns the scores into probabilities with softmax (@sec-offline).
5. **`Prediction`** holds the probabilities and boxes. Its `row` method converts a box into pixel corners. IoU and accuracy exist *only* if true labels were supplied: for a generated scene or an `.npz` file with boxes. For a photograph the page shows “n/a: no true box known”. The app never invents a ground truth.
6. **The page** draws the image with Plotly and the boxes as closed lines: the true box green and dashed, the predicted box blue and solid.

::code dashboard/common.py:148-175 | Drawing the image and the boxes. Pixel (row r, column c) is centred at (c, r), exactly as in `shapes.py`

::fig fig-shot-upload | docs/screenshots/04_upload_a_picture.png | 12.0 | An uploaded photograph in the inference lab. The expander lists every preprocessing step and warns that a real picture is outside the training data. | Screenshot of the inference lab with an uploaded picture and the preprocessing steps

::warn A photograph is not a test
A prediction on a photograph demonstrates the pipeline. It is not a measured result: the network has only seen synthetic shapes on noise. The app says so on the page.
::end

## Generated scenes with controls {#sec-scenes}

The inference lab, the architecture page and the robustness lab create new pictures with `shapevision_ai/synthetic.py`. With default settings it draws exactly the same random numbers in the same order as `shapes.make_shapes`, so `make_batch(n, seed)` is bit-identical to the course generator (checked by `tests/test_engine.py`). A control (class, size, position, noise, clutter, contrast) replaces the drawn value *after* the draw, so the random stream stays aligned and changing one control leaves the rest of the scene unchanged.

::code shapevision_ai/synthetic.py:77-101 | One scene: the draws of `make_shapes`, with optional replacements

Seeds 0 and 1 are refused: they are the training and the test stream.

::fig fig-shot-lab | docs/screenshots/02_inference_lab.png | 15.0 | The inference lab with a generated scene: class probabilities, IoU against the known true box, coordinates in pixels and the time measured on this computer. | Screenshot of the inference lab with a generated scene

## The other pages

::table tab-pages | The nine pages | widths=3.6,13.4 align=ll
| Page | What it shows and where it comes from |
| Overview | key numbers of the final model, a live prediction, the path from the baseline to the final model |
| Inference lab | one scene or upload with one or two models; a batch of up to 1,000 scenes with accuracy, IoU and throughput |
| Dataset explorer | statistics, a gallery and the hardest cases of the 6,000 training images, regenerated in the app; the test images are not shown |
| Experiment explorer | every run of the experiment log with its learning curves and the decision rule |
| Model comparison | validation and test results, accuracy against size and speed, the Pareto front and the selection rule |
| Classification metrics | confusion matrices, precision, recall and F1 from the saved predictions |
| CNN architecture | diagrams drawn from the model configuration, live feature maps and the soft-argmax step by step |
| Robustness lab | new scenes with one property changed; the packaged models are run on them |
| Research & references | findings, documents and references |
::end

::fig fig-shot-arch | docs/screenshots/15_soft_argmax.png | 13.0 | The soft-argmax step by step in the CNN architecture page: heat map of the deployed model, column and row weights, and the comparison with a plain argmax. | Screenshot of the soft-argmax explanation in the app

The live heat maps come from a second ONNX file, `models/extra/recommended_explain.onnx`: the same weights as `recommended.onnx` with the heat map and the feature maps as extra outputs. {M} Its boxes agree with the deployed file (checked when it is exported by `tools/export_app_models.py`).

## How the app was tested

{M} The test suite (`tests/test_app.py`) opens every page with Streamlit's `AppTest`, changes the controls, uploads files, removes and alters model files, and checks that the displayed numbers equal the recorded ones. It also checks that the app runs without network access and never imports PyTorch (peak memory about 475 MB).

::summary
- Streamlit runs the page script again after every user action; slow parts (data, models) are cached.
- Recorded results come from `dashboard/data/`; predictions come live from ONNX files with checked SHA-256 sums.
- Upload path: bytes → `load_upload` → `prepare_photo` (square, 64 × 64, polarity, scale) → `Engine.predict` → `Prediction` → Plotly figure.
- IoU is shown only when the true box is known.
::end
