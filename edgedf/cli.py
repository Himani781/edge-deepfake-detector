"""Command-line interface.

    edgedf frames  --video clip.mp4 --out data/train/fake [--every 10] [--no-faces]
    edgedf train   --train data/train --val data/val --out checkpoints --epochs 10
    edgedf export  --ckpt checkpoints/best.pt --out model.onnx [--int8]
    edgedf bench   --ckpt checkpoints/best.pt --onnx model.onnx [--int8-onnx model.int8.onnx]
    edgedf predict --onnx model.onnx image1.jpg image2.jpg
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(prog="edgedf", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames"); p.add_argument("--video", required=True); p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=10); p.add_argument("--no-faces", action="store_true")
    p = sub.add_parser("train"); p.add_argument("--train", required=True); p.add_argument("--val", required=True)
    p.add_argument("--out", default="checkpoints"); p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--size", type=int, default=224); p.add_argument("--no-pretrained", action="store_true")
    p = sub.add_parser("export"); p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True)
    p.add_argument("--int8", action="store_true"); p.add_argument("--calib", help="folder with real/ and fake/ images")
    p = sub.add_parser("bench"); p.add_argument("--ckpt", required=True); p.add_argument("--onnx", required=True)
    p.add_argument("--int8-onnx"); p.add_argument("--threads", type=int, default=1); p.add_argument("--runs", type=int, default=50)
    p = sub.add_parser("predict"); p.add_argument("--onnx", required=True); p.add_argument("images", nargs="+")
    args = ap.parse_args(argv)

    if args.cmd == "frames":
        from .data import extract_frames
        print(f"wrote {extract_frames(args.video, args.out, args.every, faces=not args.no_faces)} crops")
    elif args.cmd == "train":
        from .train import train
        train(args.train, args.val, args.out, args.epochs, args.batch_size, args.lr, args.size,
              pretrained=not args.no_pretrained)
    elif args.cmd == "export":
        from .deploy import export_onnx, quantize_int8
        from .train import load_checkpoint
        model, size = load_checkpoint(args.ckpt)
        export_onnx(model, args.out, size)
        print(f"exported {args.out}")
        if args.int8:
            calib = None
            if args.calib:
                from .data import RealFakeFolder
                ds = RealFakeFolder(args.calib)
                calib = np.stack([ds[i][0].numpy() for i in range(min(64, len(ds)))])
            q = quantize_int8(args.out, args.out.replace(".onnx", ".int8.onnx"), calib)
            print(f"quantised {q}")
    elif args.cmd == "bench":
        from .deploy import benchmark
        from .train import load_checkpoint
        model, size = load_checkpoint(args.ckpt)
        print(json.dumps(benchmark(model, args.onnx, args.int8_onnx, size, args.runs, args.threads), indent=2))
    elif args.cmd == "predict":
        import onnxruntime as ort
        from PIL import Image
        from .data import to_tensor
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        size = sess.get_inputs()[0].shape[-1]
        size = size if isinstance(size, int) else 224
        for path in args.images:
            x = to_tensor(np.array(Image.open(path).convert("RGB")), size).numpy()
            prob = 1 / (1 + np.exp(-sess.run(None, {"image": x})[0][0]))
            print(f"{path}\tP(fake)={prob:.3f}\t{'FAKE' if prob >= 0.5 else 'REAL'}")


if __name__ == "__main__":
    main()
