# Edge Deepfake Detector

A deepfake and AI-generated image detector with **under 1M parameters**, designed to run on edge devices (Raspberry Pi, Jetson, smartphones, CCTV gateways) rather than in the cloud. It continues my research on lightweight, edge-deployable neural architectures for video surveillance and forensics.

## Architecture

```
            ┌─► MobileNetV3-Small trunk (RGB) ──────────► 576-d ─┐
image ──────┤                                                   ├─► concat ─► Linear ─► logit
            └─► fixed SRM high-pass filters ─► tiny DW-CNN ─► 128-d ─┘
```

- **RGB stream:** MobileNetV3-Small (ImageNet-pretrained) captures semantic and blending inconsistencies.
- **Noise stream:** three classic **SRM residual filters** ([Fridrich & Kodovsky, 2012](https://doi.org/10.1109/TIFS.2012.2190402)) per colour channel, **frozen**, then a small depthwise CNN. High-pass residuals suppress scene content and expose the up-sampling fingerprints of generators and face-swap blending. A test checks that a flat image produces a zero residual.
- **Robustness augmentations:** random JPEG re-compression (quality 40–95) and Gaussian blur, because real-world video is re-encoded by social platforms and CCTV DVRs.
- **Deployment:** the model uses only standard convolutions (no FFT ops), so it exports cleanly to ONNX. Static **INT8 quantisation** (QDQ, per-channel) is included.

## Measured footprint

On a cloud CPU, single image 224×224, **1 thread**, randomly initialised weights (latency and size don't depend on the trained values):

| | Params | MACs | Model size | Latency |
|---|---|---|---|---|
| PyTorch FP32 | 0.95 M | 0.14 G | – | 8.3 ms |
| ONNX Runtime FP32 | | | 3.6 MB | 4.3 ms |
| ONNX Runtime INT8 | | | **1.3 MB** | 5.7 ms |

INT8 cuts the size by about 3×. On x86 without VNNI, QDQ INT8 can be slightly slower than FP32. The speed-up shows up on ARM CPUs and NPUs, which is where this model is meant to run. Reproduce with `edgedf bench`.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```bash
# 1. Build an image dataset from videos (face crops via OpenCV's bundled Haar cascade)
edgedf frames --video FF++/original/000.mp4  --out data/train/real
edgedf frames --video FF++/Deepfakes/000.mp4 --out data/train/fake
# ... or point data/{train,val}/{real,fake} at images from GenImage / CIFAKE

# 2. Train
edgedf train --train data/train --val data/val --epochs 10 --batch-size 64

# 3. Export for the edge, with INT8 calibrated on real images
edgedf export --ckpt checkpoints/best.pt --out model.onnx --int8 --calib data/val

# 4. Benchmark and predict
edgedf bench   --ckpt checkpoints/best.pt --onnx model.onnx --int8-onnx model.int8.onnx --threads 1
edgedf predict --onnx model.int8.onnx suspect.jpg
```

## Suggested datasets

- **FaceForensics++** (c23 and c40 compression) and **Celeb-DF v2**, for cross-dataset generalisation
- **GenImage** or **CIFAKE**, for diffusion and GAN images
- **VLFD**, for tampered surveillance video

## Results

| Train → Test | AUC FP32 | AUC INT8 | Δ |
|---|---|---|---|
| _to be filled_ | | | |

## Tests

```bash
pytest -q
```

The tests run on CPU in seconds. They check that the model stays under the parameter budget, that the SRM prior is frozen, that a short training run learns a synthetic up-sampling artefact, that ONNX output matches PyTorch, and that INT8 is smaller than FP32.

## Roadmap

- [ ] Knowledge distillation from a CLIP-ViT teacher (see `ai-video-forensics-detector`)
- [ ] Temporal smoothing over frames for video-level decisions
- [ ] TFLite / TensorRT export and Raspberry Pi 5 / Jetson Orin Nano measurements

## License

MIT
