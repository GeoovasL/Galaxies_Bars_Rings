"""Export the prediction registry + cached images to a static site under docs/.

This runs once, on the machine that has the generated outputs/. It turns the
model's results into plain static assets so docs/ can be served as-is by
GitHub Pages — no backend, no Python at runtime.

Reads:
    outputs/prediction_registry.jsonl   (latest run; the predictions to review)
    outputs/natural_cache_grz_320.npz   (the Lupton RGB images)
Writes:
    docs/predictions.json                (data consumed by the browser)
    docs/img/<id>.jpg                     (one image per prediction)

Usage:
    python scripts/export_static_site.py                 # export all predictions
    python scripts/export_static_site.py --limit 400     # only the 400 most ambiguous
    python scripts/export_static_site.py --size 256 --quality 85
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app import ambiguity, load_images, load_registry

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
IMG_DIR = DOCS / "img"


def export(size: int = 320, quality: int = 88, limit: int = 0) -> None:
    records = load_registry()
    if not records:
        raise SystemExit(
            "No hay outputs/prediction_registry.jsonl. Corré la celda de "
            "evaluación de models/modelo_final.ipynb primero."
        )
    images = load_images()

    # Most ambiguous first, so an optional --limit keeps the cases worth reviewing.
    records.sort(key=ambiguity)
    if limit > 0:
        records = records[:limit]

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    exported = []
    with_image = 0
    for r in records:
        image_id = str(r["image"])
        item = {
            "image": image_id,
            "prob_ring": round(float(r["prob_ring"]), 4),
            "threshold": round(float(r.get("threshold", 0.5)), 4),
            "ambiguity": round(ambiguity(r), 4),
            "pred_label": r.get("pred_label"),
            "pred_name": r.get("pred_name"),
            "model_version": r.get("model_version"),
            "img": None,
        }
        if "true_name" in r:
            item["true_label"] = r.get("true_label")
            item["true_name"] = r.get("true_name")
            item["correct"] = r.get("correct")

        arr = images.get(image_id)
        if arr is not None:
            rel = f"img/{image_id}.jpg"
            img = Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB")
            if size and size != img.width:
                img = img.resize((size, size), Image.LANCZOS)
            img.save(DOCS / rel, format="JPEG", quality=quality)
            item["img"] = rel
            with_image += 1
        exported.append(item)

    meta = records[0]
    payload = {
        "model_version": meta.get("model_version"),
        "timestamp": meta.get("timestamp"),
        "threshold": round(float(meta.get("threshold", 0.5)), 4),
        "count": len(exported),
        "predictions": exported,
    }
    (DOCS / "predictions.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Exportado: {len(exported)} predicciones ({with_image} con imagen) -> docs/")
    print(f"  docs/predictions.json + docs/img/*.jpg ({size}px, q{quality})")


def main() -> None:
    p = argparse.ArgumentParser(description="Exporta el sitio estático de revisión a docs/")
    p.add_argument("--size", type=int, default=320, help="lado de la imagen en px (default 320)")
    p.add_argument("--quality", type=int, default=88, help="calidad JPEG 1-95 (default 88)")
    p.add_argument("--limit", type=int, default=0, help="exportar solo los N más ambiguos (0 = todos)")
    args = p.parse_args()
    export(size=args.size, quality=args.quality, limit=args.limit)


if __name__ == "__main__":
    main()
