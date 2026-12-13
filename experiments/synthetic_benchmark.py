"""Controlled synthetic benchmark: does the model learn generator fingerprints, and does INT8 keep accuracy?
(offline, CPU, a few minutes)

REAL images : 1/f ("natural-image-like") colour textures with sensor noise; half are down- and re-scaled,
              as real photos and video frames often are.
FAKE images : the same kind of content passed through a simulated generator that renders at half
              resolution and up-samples by zero-insertion + blur (as transposed convolutions do),
              with a random, mostly weak, fingerprint strength.
All images are JPEG-compressed at a random quality. Trained from scratch (no ImageNet weights, no
downloads). This is a sanity check of the pipeline and of the INT8 export, not a claim about
real-world accuracy. See the README for real-dataset benchmarks.

    python experiments/synthetic_benchmark.py --out /tmp/edgedf_synth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edgedf.data import RealFakeFolder, build_transforms  # noqa: E402
from edgedf.deploy import export_onnx, quantize_int8  # noqa: E402
from edgedf.train import load_checkpoint, train  # noqa: E402

SIZE = 96
rng = np.random.default_rng(0)


def pink_texture(size):
    fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
    amp = 1.0 / np.maximum(np.hypot(fx, fy), 1.0 / size)
    ch = [np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((size, size))))) for _ in range(3)]
    img = np.stack([(c - c.mean()) / (c.std() + 1e-8) for c in ch], -1) * 40 + 128
    return np.clip(img, 0, 255).astype(np.uint8)


def make_image(fake: bool) -> np.ndarray:
    img = pink_texture(SIZE)
    if fake:
        small = cv2.resize(img, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        up = np.zeros((SIZE, SIZE, 3), np.float32); up[::2, ::2] = small * 4
        s = rng.uniform(0.03, 0.25)
        clean = cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        img = np.clip((1 - s) * clean + s * cv2.GaussianBlur(up, (5, 5), 1.0), 0, 255).astype(np.uint8)
    elif rng.random() < 0.5:
        img = cv2.resize(cv2.resize(img, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA),
                         (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def write_split(root: Path, n: int, q_range):
    for label in ("real", "fake"):
        d = root / label; d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = make_image(label == "fake")
            cv2.imwrite(str(d / f"{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(*q_range))])


def scores_torch(model, ds):
    with torch.no_grad():
        return np.array([torch.sigmoid(model(ds[i][0][None])).item() for i in range(len(ds))])


def scores_onnx(path, ds):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.array([1 / (1 + np.exp(-sess.run(None, {"image": ds[i][0][None].numpy()})[0][0]))
                     for i in range(len(ds))])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="synthetic_run")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=1200)
    args = ap.parse_args()
    root = Path(args.out)
    write_split(root / "train", args.n_train, (70, 95)); write_split(root / "val", 100, (70, 95))
    write_split(root / "test", 150, (70, 95)); write_split(root / "test_jpeg40", 150, (30, 50))
    torch.manual_seed(0)
    train(root / "train", root / "val", root / "ck", epochs=args.epochs, batch_size=32, lr=1e-3,
          size=SIZE, pretrained=False, workers=0, device="cpu")
    model, _ = load_checkpoint(root / "ck" / "best.pt")
    fp32 = export_onnx(model, root / "m.onnx", SIZE)
    calib_ds = RealFakeFolder(root / "val", build_transforms(SIZE, False))
    calib = np.stack([calib_ds[i][0].numpy() for i in range(0, len(calib_ds), 4)])
    int8 = quantize_int8(fp32, root / "m.int8.onnx", calib)

    rows = {}
    for split in ("test", "test_jpeg40"):
        ds = RealFakeFolder(root / split, build_transforms(SIZE, False))
        y = np.array([lbl for _, lbl in ds.items])
        for name, s in (("PyTorch FP32", scores_torch(model, ds)), ("ONNX INT8", scores_onnx(int8, ds))):
            rows.setdefault(name, {})[split] = {"auc": roc_auc_score(y, s), "acc": float(((s >= .5) == y).mean())}
    print("| Model | AUC / Acc, test (JPEG 70-95) | AUC / Acc, unseen JPEG 30-50 |\n|---|---|---|")
    for name, r in rows.items():
        print(f"| {name} | {r['test']['auc']:.3f} / {r['test']['acc']:.3f} | "
              f"{r['test_jpeg40']['auc']:.3f} / {r['test_jpeg40']['acc']:.3f} |")
    print(f"\n{2 * args.n_train} train / 200 val / 300 + 300 test images, {SIZE}x{SIZE}, {args.epochs} epochs from scratch, seed 0.")
    (root / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
