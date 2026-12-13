"""Data loading with forensic-robustness augmentations, plus face/frame extraction from videos."""
from __future__ import annotations

import io
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class RandomJPEG:
    """Re-compress at a random quality: social media does this, and detectors must survive it."""

    def __init__(self, p=0.5, quality=(40, 95)):
        self.p, self.quality = p, quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomBlur:
    def __init__(self, p=0.3, radius=(0.1, 1.5)):
        self.p, self.radius = p, radius

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(random.uniform(*self.radius))) if random.random() < self.p else img


class ResizeIfSmaller:
    """Only resample images smaller than the crop. Resampling (resize, RandomResizedCrop) smears the
    pixel-level up-sampling fingerprints a forensic detector must see, so larger images are cropped
    at native resolution instead (as in Wang et al., CVPR 2020, "CNN-generated images are
    surprisingly easy to spot... for now")."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        return T.functional.resize(img, self.size) if min(img.size) < self.size else img


def build_transforms(size: int = 224, train: bool = True):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([ResizeIfSmaller(size), T.CenterCrop(size), *norm])
    return T.Compose([RandomJPEG(), RandomBlur(), ResizeIfSmaller(size), T.RandomCrop(size),
                      T.RandomHorizontalFlip(), *norm])


class RealFakeFolder(Dataset):
    """root/real/**.jpg -> label 0, root/fake/**.jpg -> label 1."""

    def __init__(self, root: str | Path, transform=None):
        root = Path(root)
        self.items = [(p, y) for y, sub in ((0, "real"), (1, "fake"))
                      for p in sorted((root / sub).rglob("*")) if p.suffix.lower() in IMG_EXTS]
        if not self.items:
            raise FileNotFoundError(f"no images under {root}/real or {root}/fake")
        self.transform = transform or build_transforms(train=False)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.transform(Image.open(p).convert("RGB")), torch.tensor(y, dtype=torch.float32)


def extract_frames(video: str | Path, out_dir: str | Path, every: int = 10, faces: bool = True,
                   margin: float = 0.3, max_frames: int = 64) -> int:
    """Save every `every`-th frame (or the largest detected face, using OpenCV's bundled Haar
    cascade, so nothing is downloaded) to `out_dir`. Returns the number of crops written."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if faces else None
    cap, i, n = cv2.VideoCapture(str(video)), 0, 0
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            crop = frame
            if cascade is not None:
                det = cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(64, 64))
                if len(det) == 0:
                    i += 1
                    continue
                x, y, w, h = max(det, key=lambda b: b[2] * b[3])
                m = int(margin * max(w, h))
                crop = frame[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
            cv2.imwrite(str(out_dir / f"{Path(video).stem}_{i:05d}.jpg"), crop)
            n += 1
        i += 1
    cap.release()
    return n


def to_tensor(img_rgb: np.ndarray, size: int = 224) -> torch.Tensor:
    return build_transforms(size, train=False)(Image.fromarray(img_rgb)).unsqueeze(0)
