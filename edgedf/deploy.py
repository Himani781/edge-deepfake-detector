"""Edge deployment: ONNX export, INT8 quantisation, and a latency / size / agreement benchmark."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from .model import count_params


def export_onnx(model: torch.nn.Module, path: str | Path, size: int = 224, opset: int = 17) -> Path:
    model = model.eval().cpu()
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(model, dummy, str(path), input_names=["image"], output_names=["logit"],
                      dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}}, opset_version=opset,
                      dynamo=False)
    return Path(path)


def quantize_int8(onnx_path: str | Path, out_path: str | Path, calib: np.ndarray | None = None) -> Path:
    """Static INT8 quantisation (QDQ format) calibrated on a few representative images.
    Weights and activations become 8-bit, which is what edge NPUs and ARM CPUs accelerate."""
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if calib is None:
        calib = np.random.default_rng(0).normal(size=(16, 3, 224, 224)).astype(np.float32)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter({"image": calib[i:i + 1]} for i in range(len(calib)))

        def get_next(self):
            return next(self.it, None)

    pre = str(out_path) + ".pre.onnx"
    quant_pre_process(str(onnx_path), pre)
    quantize_static(pre, str(out_path), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    os.remove(pre)
    return Path(out_path)


def _time(fn, runs: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    t = time.perf_counter()
    for _ in range(runs):
        fn()
    return (time.perf_counter() - t) / runs * 1000


def benchmark(model: torch.nn.Module, onnx_fp32: str | Path, onnx_int8: str | Path | None = None,
              size: int = 224, runs: int = 20, threads: int = 1) -> dict:
    """Single-image CPU latency (ms) with `threads` threads, mimicking a small edge CPU."""
    import onnxruntime as ort

    torch.set_num_threads(threads)
    x = torch.randn(1, 3, size, size)
    model = model.eval().cpu()
    with torch.no_grad():
        ref = model(x).numpy()
        rows = {"pytorch_fp32": {"ms": _time(lambda: model(x), runs)}}

    opts = ort.SessionOptions(); opts.intra_op_num_threads = threads
    for name, path in (("onnx_fp32", onnx_fp32), ("onnx_int8", onnx_int8)):
        if path is None:
            continue
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        feed = {"image": x.numpy()}
        out = sess.run(None, feed)[0]
        rows[name] = {"ms": _time(lambda: sess.run(None, feed), runs),
                      "size_mb": os.path.getsize(path) / 2**20,
                      "max_abs_diff_vs_torch": float(np.abs(out - ref).max())}
    return {"params_m": count_params(model) / 1e6, "threads": threads, "input": size, "results": rows}
