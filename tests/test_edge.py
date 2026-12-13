"""Offline CPU tests: model shapes, SRM prior, a short training run on synthetic images,
ONNX export parity, INT8 quantisation and the benchmark."""
import numpy as np
import pytest
import torch
from PIL import Image

from edgedf.deploy import benchmark, export_onnx, quantize_int8
from edgedf.model import EdgeDeepfakeNet, NoiseStream, count_params
from edgedf.train import load_checkpoint, train


def test_forward_and_size():
    m = EdgeDeepfakeNet().eval()
    assert m(torch.randn(2, 3, 128, 128)).shape == (2,)
    assert count_params(m) < 1.2e6          # edge budget


def test_srm_is_frozen_and_kills_flat_content():
    ns = NoiseStream()
    assert not ns.srm.weight.requires_grad
    flat = torch.full((1, 3, 32, 32), 0.7)
    assert ns.srm(flat)[..., 4:-4, 4:-4].abs().max() < 1e-5


def _write_dataset(root, n=24, size=64):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for label in ("real", "fake"):
            d = root / split / label; d.mkdir(parents=True)
            for i in range(n):
                img = rng.integers(60, 200, (size, size, 3)).astype(np.uint8)
                img = np.array(Image.fromarray(img).resize((size // 4, size // 4)).resize((size, size), Image.BICUBIC))
                if label == "fake":
                    img[::2, ::2] = np.clip(img[::2, ::2].astype(int) + 50, 0, 255)  # up-sampling grid
                Image.fromarray(img).save(d / f"{i}.png")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    _write_dataset(root)
    res = train(root / "train", root / "val", out=root / "ck", epochs=3, batch_size=8, lr=3e-3,
                size=64, pretrained=False, workers=0, device="cpu")
    return root, res


def test_training_learns_synthetic_artifact(trained):
    _, res = trained
    assert res["best"] > 0.8


def test_onnx_int8_and_benchmark(trained):
    root, _ = trained
    model, size = load_checkpoint(root / "ck" / "best.pt")
    fp32 = export_onnx(model, root / "m.onnx", size)
    int8 = quantize_int8(fp32, root / "m.int8.onnx",
                         np.random.default_rng(0).normal(size=(4, 3, size, size)).astype(np.float32))
    rep = benchmark(model, fp32, int8, size=size, runs=3)
    r = rep["results"]
    assert r["onnx_fp32"]["max_abs_diff_vs_torch"] < 1e-3
    assert r["onnx_int8"]["size_mb"] < r["onnx_fp32"]["size_mb"]
