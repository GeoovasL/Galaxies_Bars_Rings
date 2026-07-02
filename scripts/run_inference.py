"""Run the trained ring / no-ring model over the full natural cache (8379 images).

Reproduces the notebook's inference exactly: softmax probability of class 1
(ring), with optional 6-view test-time augmentation. Appends one record per
image to outputs/prediction_registry.jsonl so the review site can show a
prediction for every cached galaxy, not just the held-out test split.

Reads:
    outputs/natural_cache_grz_320.npz   (imgs, labels, names)
    outputs/zoobot_base_natural.pt      (trained state_dict)
    outputs/zoobot_base_natural_result.json  (tuned threshold, optional)
Writes:
    outputs/prediction_registry.jsonl   (one appended run; latest run wins)

Usage:
    python scripts/run_inference.py                 # all images, TTA on (matches training)
    python scripts/run_inference.py --no-tta        # single view, faster
    python scripts/run_inference.py --batch 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prediction_registry import log_predictions, resolve_model_version

OUT_DIR = ROOT / "outputs"
CACHE_PATH = OUT_DIR / "natural_cache_grz_320.npz"
REGISTRY_PATH = OUT_DIR / "prediction_registry.jsonl"
RESULT_PATH = OUT_DIR / "zoobot_base_natural_result.json"
WEIGHTS_PATH = OUT_DIR / "zoobot_base_natural.pt"

ENCODER = "hf_hub:mwalmsley/zoobot-encoder-convnext_base"
DEFAULT_THR = 0.735
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
ISTD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_threshold() -> float:
    """Read the validation-tuned threshold from the result JSON, else fall back."""
    try:
        data = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        for key in ("threshold", "thr", "THR"):
            if key in data:
                return float(data[key])
    except Exception:
        pass
    return DEFAULT_THR


def build_model() -> torch.nn.Module:
    """Recreate the training architecture and load the saved weights."""
    model = timm.create_model(ENCODER, pretrained=True, num_classes=2)
    state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    return model.eval().to(DEVICE)


def tta_views(x: torch.Tensor) -> list[torch.Tensor]:
    """The 6 views used at training time: identity, flips, and rotations."""
    return [
        x,
        torch.flip(x, [-1]),
        torch.flip(x, [-2]),
        torch.rot90(x, 1, [-2, -1]),
        torch.rot90(x, 2, [-2, -1]),
        torch.rot90(x, 3, [-2, -1]),
    ]


@torch.no_grad()
def predict_all(model: torch.nn.Module, imgs: np.ndarray, batch: int, use_tta: bool) -> np.ndarray:
    """Probability of class 1 (ring) for every image, batched."""
    probs: list[float] = []
    total = len(imgs)
    for start in range(0, total, batch):
        chunk = imgs[start:start + batch].astype(np.float32) / 255.0
        t = torch.from_numpy(chunk).permute(0, 3, 1, 2)
        x = ((t - IMEAN) / ISTD).to(DEVICE)
        views = tta_views(x) if use_tta else [x]
        acc = 0.0
        for v in views:
            acc = acc + torch.softmax(model(v).float(), 1)[:, 1]
        probs.extend((acc / len(views)).cpu().numpy().tolist())
        print(f"  {min(start + batch, total)}/{total}", end="\r", flush=True)
    print()
    return np.nan_to_num(np.asarray(probs), nan=0.5)


def main() -> None:
    p = argparse.ArgumentParser(description="Corre el modelo sobre todo el cache natural.")
    p.add_argument("--batch", type=int, default=32, help="tamaño de batch (default 32)")
    p.add_argument("--no-tta", action="store_true", help="una sola vista, más rápido")
    args = p.parse_args()

    if not CACHE_PATH.exists():
        raise SystemExit(f"No existe {CACHE_PATH}")
    if not WEIGHTS_PATH.exists():
        raise SystemExit(f"No existe {WEIGHTS_PATH}")

    data = np.load(CACHE_PATH, allow_pickle=True)
    imgs = data["imgs"]
    names = [str(n) for n in data["names"]]
    labels = [int(v) for v in data["labels"]]
    thr = load_threshold()

    print(f"Imágenes: {len(imgs)} · device: {DEVICE} · TTA: {not args.no_tta} · umbral: {thr:.3f}")
    model = build_model()
    probs = predict_all(model, imgs, args.batch, not args.no_tta)

    n = log_predictions(
        names=names,
        probs=probs,
        threshold=thr,
        model_version=resolve_model_version(),
        encoder=ENCODER,
        registry_path=REGISTRY_PATH,
        true_labels=labels,
    )
    preds = (probs >= thr).astype(int)
    y = np.asarray(labels)
    acc = float((preds == y).mean())
    print(f"Registradas {n} predicciones -> {REGISTRY_PATH}")
    print(
        f"  con anillo: {int(preds.sum())} · sin anillo: {int((preds == 0).sum())} · "
        f"accuracy global: {acc:.3f}"
    )


if __name__ == "__main__":
    main()
