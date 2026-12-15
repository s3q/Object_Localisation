"""Deployment tools: ONNX export, INT8 quantisation with ONNX Runtime, and CPU measurements
(file size, latency, throughput, memory). Everything runs offline on the local PC.

Measurement method (used for every model, so the numbers are comparable):
  * latency   batch 1, one input image reused, `warmup` untimed calls, then `repeats` timed calls with
              time.perf_counter_ns; median and 95th percentile reported; fixed thread count
              (torch.set_num_threads / ORT intra_op_num_threads, inter_op 1).
  * throughput  images per second for batches of 256 (median of `repeats_batch` timed batches).
  * memory    peak working set of a fresh Python process that loads the model and runs 200
              batch-1 inferences, minus the peak after importing the runtime (Windows: peak_wset;
              other systems: peak RSS via resource). Approximate; includes runtime allocations.
  * size      bytes on disk of the saved file, next to the theoretical weight storage
              (parameters x 4 bytes for FP32, x 1 byte for INT8 weights).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

INPUT_NAME, OUTPUT_NAMES = 'image', ['logits', 'box']


def _utf8_stdout():
    for stream in (sys.stdout, sys.stderr):        # the ONNX exporter prints emoji; Windows consoles use cp1252
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except (AttributeError, ValueError):
            pass


def export_onnx(model, path, opset=18):
    """Export with a dynamic batch dimension (torch.export-based exporter; legacy exporter as fallback)."""
    _utf8_stdout()
    model = model.eval().cpu()
    x = torch.zeros(4, 1, 64, 64)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        torch.onnx.export(model, (x,), path, input_names=[INPUT_NAME], output_names=OUTPUT_NAMES,
                          dynamic_shapes={'x': {0: torch.export.Dim('batch', min=1, max=4096)}},
                          dynamo=True, opset_version=opset, verbose=False, external_data=False)
        exporter = f'torch.export (opset {opset})'
    except Exception as e:                                               # noqa: BLE001
        torch.onnx.export(model, (x,), path, input_names=[INPUT_NAME], output_names=OUTPUT_NAMES,
                          dynamic_axes={INPUT_NAME: {0: 'batch'}, 'logits': {0: 'batch'}, 'box': {0: 'batch'}},
                          dynamo=False, opset_version=17)
        exporter = f'legacy TorchScript (opset 17; torch.export failed: {type(e).__name__})'
    strip_onnx(path)
    return exporter


def strip_onnx(path):
    """Remove debug information that does not affect the computation: the exporter's per-node
    metadata (Python stack traces with local file paths, FX node text, module names), doc strings
    and intermediate shape annotations (value_info; ONNX Runtime infers them again). This keeps the
    shipped files free of local paths and about 25 KB smaller. Outputs are unchanged (checked in
    tests/test_export.py)."""
    import onnx
    m = onnx.load(path)
    for n in m.graph.node:
        del n.metadata_props[:]
        n.doc_string = ''
    del m.graph.value_info[:]
    m.graph.doc_string = ''
    m.doc_string = ''
    for kv in m.metadata_props:
        if any(s in kv.value for s in ('\\', '/')):        # keep only metadata without paths
            kv.value = ''
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return os.path.getsize(path)


def ort_session(path, threads=1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=so, providers=['CPUExecutionProvider'])


def onnx_predict(path_or_session, X, batch=500, threads=1):
    s = ort_session(path_or_session, threads) if isinstance(path_or_session, str) else path_or_session
    X = np.asarray(X, np.float32)
    outs = [s.run(None, {INPUT_NAME: X[i:i + batch]}) for i in range(0, len(X), batch)]
    return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])


class _Calibration:
    """Feeds calibration images (training images only) to the ORT static quantiser."""
    def __init__(self, X, batch=50):
        self.batches = iter([{INPUT_NAME: np.asarray(X[i:i + batch], np.float32)} for i in range(0, len(X), batch)])

    def get_next(self):
        return next(self.batches, None)


def quantize_int8(fp32_path, int8_path, calib_X, per_channel=True):
    """Static INT8 quantisation (QDQ format, ORT CPU kernels): weights per channel, activations per
    tensor, ranges calibrated (MinMax) on training images. Only Conv and Gemm/MatMul are quantised;
    the soft-argmax tail (softmax over the heat map and the coordinate sums) stays in FP32 because
    it produces sub-pixel coordinates."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = int8_path.replace('.onnx', '_pre.onnx')
    quant_pre_process(fp32_path, pre, skip_symbolic_shape=True)
    quantize_static(pre, int8_path, _Calibration(calib_X), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=per_channel,
                    op_types_to_quantize=['Conv', 'Gemm', 'MatMul'], calibrate_method=CalibrationMethod.MinMax)
    os.remove(pre)
    strip_onnx(int8_path)
    return int8_path


def _percentiles(times_ns):
    t = np.asarray(times_ns) / 1e6
    return {'median_ms': float(np.median(t)), 'p95_ms': float(np.percentile(t, 95)), 'mean_ms': float(t.mean())}


def latency_torch(model, threads=1, warmup=50, repeats=500, batch_repeats=20, seed=0):
    torch.set_num_threads(threads)
    model = model.eval().cpu()
    x1 = torch.rand(1, 1, 64, 64, generator=torch.Generator().manual_seed(seed))
    xb = torch.rand(256, 1, 64, 64, generator=torch.Generator().manual_seed(seed + 1))
    with torch.inference_mode():
        for _ in range(warmup):
            model(x1)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            model(x1)
            times.append(time.perf_counter_ns() - t0)
        model(xb)
        tb = []
        for _ in range(batch_repeats):
            t0 = time.perf_counter_ns()
            model(xb)
            tb.append(time.perf_counter_ns() - t0)
    out = _percentiles(times)
    out['throughput_img_s'] = float(256 / (np.median(tb) / 1e9))
    return out


def latency_onnx(path, threads=1, warmup=50, repeats=500, batch_repeats=20, seed=0):
    s = ort_session(path, threads)
    rng = np.random.default_rng(seed)
    x1 = rng.random((1, 1, 64, 64), dtype=np.float32)
    xb = rng.random((256, 1, 64, 64), dtype=np.float32)
    for _ in range(warmup):
        s.run(None, {INPUT_NAME: x1})
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        s.run(None, {INPUT_NAME: x1})
        times.append(time.perf_counter_ns() - t0)
    s.run(None, {INPUT_NAME: xb})
    tb = []
    for _ in range(batch_repeats):
        t0 = time.perf_counter_ns()
        s.run(None, {INPUT_NAME: xb})
        tb.append(time.perf_counter_ns() - t0)
    out = _percentiles(times)
    out['throughput_img_s'] = float(256 / (np.median(tb) / 1e9))
    return out


_MEMORY_SCRIPT = r'''
import sys, json, os, numpy as np
kind, path, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
def peak():
    if sys.platform == 'win32':
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
x = np.random.default_rng(0).random((1, 1, 64, 64), dtype=np.float32)
if kind == 'torch':
    import torch
    sys.path.insert(0, os.getcwd())
    torch.set_num_threads(threads)
    from shapevision.models import load_model
    with torch.inference_mode():
        torch.relu(torch.zeros(1))
    base = peak()
    model, _ = load_model(path)
    xt = torch.from_numpy(x)
    with torch.inference_mode():
        for _ in range(200):
            model(xt)
else:
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    base = peak()
    s = ort.InferenceSession(path, sess_options=so, providers=['CPUExecutionProvider'])
    for _ in range(200):
        s.run(None, {'image': x})
print(json.dumps({'peak_bytes': peak(), 'baseline_bytes': base}))
'''


def memory_use(kind, path, threads=1, cwd=None):
    """Extra peak memory (bytes) of loading `path` and running 200 batch-1 inferences, in a fresh process."""
    out = subprocess.run([sys.executable, '-c', _MEMORY_SCRIPT, kind, path, str(threads)], capture_output=True,
                         text=True, cwd=cwd, timeout=300, check=True).stdout.strip().splitlines()[-1]
    d = json.loads(out)
    return {'peak_extra_MB': (d['peak_bytes'] - d['baseline_bytes']) / 2 ** 20, 'peak_total_MB': d['peak_bytes'] / 2 ** 20}


def save_state_dict_fp32(model, path):
    """Plain weights file (state_dict only) for the size comparison with the theoretical storage."""
    torch.save(model.state_dict(), path)
    return os.path.getsize(path)


def onnx_weight_bytes(path):
    """Bytes of the stored initialisers (weights, scales, zero points) in an ONNX file."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    return int(sum(numpy_helper.to_array(t).nbytes for t in m.graph.initializer))
