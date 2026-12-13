# Edge Deepfake Detector

A deepfake and AI-generated image detector with **under 1M parameters**, designed to run on edge devices (Raspberry Pi, Jetson, smartphones, CCTV gateways) rather than in the cloud. It continues my research on lightweight, edge-deployable neural architectures for video surveillance and forensics.

## Architecture

```mermaid
flowchart LR
    IN["Input image / face crop<br/>3×224×224, ImageNet-normalised"]

    subgraph RGB["① RGB stream: MobileNetV3-Small trunk (927 k params)"]
        direction TB
        R0["Conv 3×3 s2 + HS<br/>16×112×112"] --> R1["Bneck SE s2<br/>16×56×56"]
        R1 --> R2["Bneck ×2 s2<br/>24×28×28"]
        R2 --> R3["Bneck SE ×3 s2<br/>40×14×14"]
        R3 --> R4["Bneck SE ×2<br/>48×14×14"]
        R4 --> R5["Bneck SE ×3 s2<br/>96×7×7"]
        R5 --> R6["Conv 1×1<br/>576×7×7"]
        R6 --> R7["Global avg pool<br/><b>576-d</b>"]
    end

    subgraph NOISE["② Noise stream: SRM residuals (26 k trainable params)"]
        direction TB
        N0["Fixed SRM 5×5 filters<br/>3 kernels × 3 channels = 9 maps<br/>(frozen)"] --> N1["Truncate to [−3, 3]"]
        N1 --> N2["Conv 3×3 s2 + BN + HS<br/>32×112×112"]
        N2 --> N3["Depthwise-separable s2<br/>64×56×56"]
        N3 --> N4["Depthwise-separable s2<br/>96×28×28"]
        N4 --> N5["Depthwise-separable s2<br/>128×14×14"]
        N5 --> N6["Global avg pool<br/><b>128-d</b>"]
    end

    IN --> R0
    IN --> N0
    R7 --> C["Concat<br/>704-d"]
    N6 --> C
    C --> D["Dropout 0.2"] --> L["Linear 704 → 1"] --> O(["logit → σ → P(fake)"])
```

**Total: 0.95 M parameters, 0.14 GMACs at 224×224.** The RGB stream sees content and blending boundaries. The noise stream sees only high-pass residuals, where generator up-sampling fingerprints live, so the classifier gets two complementary views.

### SRM residual filters (fixed forensic prior)

```mermaid
flowchart LR
    X["RGB image"] --> K1["2nd-order 3×3<br/>square kernel ÷4"]
    X --> K2["KV 5×5 kernel ÷12"]
    X --> K3["2nd-order horizontal<br/>[1, −2, 1] ÷2"]
    K1 --> R["9 residual maps<br/>scene content suppressed,<br/>pixel-level noise and periodic<br/>up-sampling traces kept"]
    K2 --> R
    K3 --> R
```

### From video to edge device

```mermaid
flowchart LR
    V["Video<br/>FF++ / Celeb-DF / CCTV"] --> FR["edgedf frames<br/>every N-th frame<br/>+ Haar face crop"]
    FR --> DS[("data/{train,val}/{real,fake}")]
    DS --> TR["edgedf train<br/>AdamW + cosine LR<br/>JPEG / blur augmentation<br/>native-resolution crops"]
    TR --> CK[("best.pt<br/>best val AUC")]
    CK --> EX["edgedf export<br/>ONNX opset 17"]
    EX --> Q["Static INT8 (QDQ)<br/>per-channel weights<br/>calibrated on val images"]
    Q --> B["edgedf bench<br/>latency · size · parity"]
    Q --> DEP["Deploy: ONNX Runtime on<br/>Raspberry Pi · Jetson · Android"]
```

- **RGB stream:** MobileNetV3-Small (ImageNet-pretrained) captures semantic and blending inconsistencies.
- **Noise stream:** three classic **SRM residual filters** ([Fridrich & Kodovsky, 2012](https://doi.org/10.1109/TIFS.2012.2190402)) per colour channel, **frozen**, then a small depthwise CNN. High-pass residuals suppress scene content and expose the up-sampling fingerprints of generators and face-swap blending. A test checks that a flat image produces a zero residual.
- **Robustness augmentations:** random JPEG re-compression (quality 40–95) and Gaussian blur, because real-world video is re-encoded by social platforms and CCTV DVRs. Crops are taken at **native resolution**: resizing augmentations (such as RandomResizedCrop) interpolate away the pixel-level fingerprints the detector needs ([Wang et al., CVPR 2020](https://arxiv.org/abs/1912.11035)).
- **Training stability:** BatchNorm momentum is set to 0.1 instead of torchvision's 0.01, which is tuned for very long ImageNet runs. On small forensic datasets the slower setting leaves running statistics stale at evaluation time.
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

### Controlled synthetic benchmark (reproducible)

`python experiments/synthetic_benchmark.py --out /tmp/edgedf_synth` trains from scratch on CPU in about 3 minutes, with no downloads. **Real** images are 1/f natural-image textures with sensor noise, half of them down- and re-scaled. **Fake** images pass the same kind of content through a simulated generator (half-resolution rendering, zero-insertion up-sampling) with a random and mostly weak fingerprint. Everything is JPEG-compressed. The model trains on JPEG quality 70–95 and is also tested on heavier, unseen compression. The INT8 model is calibrated on 50 validation images.

| Model | AUC / Acc, test (JPEG 70–95) | AUC / Acc, unseen JPEG 30–50 |
|---|---|---|
| PyTorch FP32 | 0.858 / 0.783 | 0.839 / 0.747 |
| ONNX Runtime INT8 | 0.863 / 0.793 | 0.841 / 0.770 |

2400 train / 200 val / 300 + 300 test images, 96×96, 10 epochs from scratch, seed 0.

**What this shows:** the model learns weak up-sampling fingerprints without any pretraining and keeps most of its AUC under unseen heavier compression. **INT8 quantisation costs no accuracy** (the differences are within noise) while cutting the model size by about 3×.

> These are **synthetic sanity-check results**, not real-world accuracy.

### Real-dataset benchmarks (in progress)

| Train → Test | AUC FP32 | AUC INT8 | Latency (Raspberry Pi 5, INT8) |
|---|---|---|---|
| FF++ c23 → FF++ c23 | | | |
| FF++ c23 → FF++ c40 (heavier compression) | | | |
| FF++ → Celeb-DF v2 | | | |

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
