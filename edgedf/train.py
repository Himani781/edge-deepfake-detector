"""Training loop: AdamW + cosine schedule, mixed precision on GPU, best checkpoint by validation AUC."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import RealFakeFolder, build_transforms
from .model import EdgeDeepfakeNet


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).cpu()); ys.append(y)
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    out = {"acc": float(((p >= 0.5) == y).mean())}
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p))
    return out


def train(train_dir, val_dir, out="checkpoints", epochs=10, batch_size=64, lr=1e-3,
          size=224, pretrained=True, workers=4, device=None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tr = DataLoader(RealFakeFolder(train_dir, build_transforms(size, True)), batch_size, shuffle=True,
                    num_workers=workers, drop_last=True)
    va = DataLoader(RealFakeFolder(val_dir, build_transforms(size, False)), batch_size, num_workers=workers)

    model = EdgeDeepfakeNet(pretrained=pretrained).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    total = epochs * len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / max(1, total))))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best, history = -1.0, []
    for ep in range(epochs):
        model.train(); t0, run = time.time(), 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        metrics = {"epoch": ep + 1, "loss": run / max(1, len(tr)), **evaluate(model, va, device),
                   "sec": round(time.time() - t0, 1)}
        history.append(metrics); print(json.dumps(metrics))
        score = metrics.get("auc", metrics["acc"])
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "size": size}, out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    return {"best": best, "history": history}


def load_checkpoint(path, device="cpu") -> tuple[EdgeDeepfakeNet, int]:
    ck = torch.load(path, map_location=device)
    model = EdgeDeepfakeNet(pretrained=False)
    model.load_state_dict(ck["model"])
    return model.eval(), ck.get("size", 224)
