"""Galaxy ring review interface — decision support, not source of truth.

Reads the append-only prediction registry written by the final model and lets
a researcher browse each galaxy, see the suggested prediction and probability,
and prioritise the most ambiguous cases (probability near the threshold).

This runs on CPU: it reads the registry and the cached Lupton RGB images. It
does NOT run the model, so it is light enough to host on a free CPU tier.

Run locally:
    python scripts/app.py

It needs two files produced by models/modelo_final.ipynb:
    outputs/prediction_registry.jsonl   (the predictions to review)
    outputs/natural_cache_grz_320.npz   (the Lupton RGB images)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
REGISTRY_PATH = OUT_DIR / "prediction_registry.jsonl"
CACHE_PATH = OUT_DIR / "natural_cache_grz_320.npz"

MODE_AMBIGUOUS_FIRST = "dudosos primero"
MODE_ONLY_AMBIGUOUS = "solo dudosos"
MODE_ONLY_CONFIDENT = "solo confiables"
MODES = [MODE_AMBIGUOUS_FIRST, MODE_ONLY_AMBIGUOUS, MODE_ONLY_CONFIDENT]


# --- Pure logic (no gradio import, so it stays unit-testable) ---

def load_registry(path: str | Path = REGISTRY_PATH, latest_only: bool = True) -> list[dict]:
    """Load the JSONL registry. By default keep only the most recent run."""
    path = Path(path)
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if latest_only and records:
        latest = max(r.get("timestamp", "") for r in records)
        records = [r for r in records if r.get("timestamp", "") == latest]
    return records


def ambiguity(record: dict) -> float:
    """Distance from the predicted probability to the decision threshold.

    Near 0 means the model is on the fence (review first); large means confident.
    """
    return abs(float(record["prob_ring"]) - float(record.get("threshold", 0.5)))


def filter_and_sort(records: list[dict], mode: str = MODE_AMBIGUOUS_FIRST,
                    band: float = 0.15, limit: int = 300) -> list[dict]:
    """Filter by confidence band and order so the priority cases come first."""
    recs = list(records)
    if mode == MODE_ONLY_AMBIGUOUS:
        recs = [r for r in recs if ambiguity(r) <= band]
        recs.sort(key=ambiguity)
    elif mode == MODE_ONLY_CONFIDENT:
        recs = [r for r in recs if ambiguity(r) > band]
        recs.sort(key=ambiguity, reverse=True)
    else:  # ambiguous first, no filter
        recs.sort(key=ambiguity)
    return recs[:limit]


def load_images(path: str | Path = CACHE_PATH) -> dict[str, np.ndarray]:
    """Map image id -> Lupton RGB array (uint8) from the natural cache."""
    path = Path(path)
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=True)
    names = [str(n) for n in data["names"]]
    imgs = data["imgs"]
    return {name: imgs[i] for i, name in enumerate(names)}


# --- UI (gradio imported lazily so the logic above runs without it) ---

def build_ui():
    import gradio as gr

    records_all = load_registry()
    images = load_images()
    placeholder = np.full((320, 320, 3), 60, dtype=np.uint8)

    def image_for(record: dict) -> np.ndarray:
        return images.get(str(record["image"]), placeholder)

    def refresh(mode: str, band: float):
        recs = filter_and_sort(records_all, mode, band)
        gallery = [
            (image_for(r), f"{r['image']} · p={float(r['prob_ring']):.2f} · {r.get('pred_name', '?')}")
            for r in recs
        ]
        return gallery, recs, f"**{len(recs)}** galaxias en vista (modo: _{mode}_)"

    def show_detail(recs: list[dict], evt: "gr.SelectData"):
        if not recs or evt.index is None or evt.index >= len(recs):
            return None, ""
        r = recs[evt.index]
        lines = [
            f"### Galaxia `{r['image']}`",
            f"- **Probabilidad de anillo:** {float(r['prob_ring']):.3f}",
            f"- **Umbral:** {float(r.get('threshold', 0.5)):.3f}",
            f"- **Ambigüedad** (|p − umbral|): {ambiguity(r):.3f}",
            f"- **Predicción:** {r.get('pred_name', '?')}  (`{r.get('pred_label', '?')}`)",
        ]
        if "true_name" in r:
            mark = "✅ acierto" if r.get("correct") else "❌ error"
            lines.append(f"- **Etiqueta real:** {r['true_name']}  ({mark})")
        lines.append(f"- **Modelo:** `{r.get('model_version', '?')}`")
        return image_for(r), "\n".join(lines)

    with gr.Blocks(title="Revisión de anillos") as demo:
        gr.Markdown("# Revisión de galaxias — apoyo al investigador")
        gr.Markdown(
            "Herramienta de **apoyo**, no fuente de verdad. La predicción es una "
            "sugerencia: contrastá visualmente y usá la probabilidad para priorizar "
            "los casos dudosos (probabilidad cerca del umbral) frente a los confiables."
        )

        if not records_all:
            gr.Markdown(
                "⚠️ No se encontró `outputs/prediction_registry.jsonl`. Corré la celda "
                "de evaluación de `models/modelo_final.ipynb` para generarlo."
            )
            return demo

        meta = records_all[0]
        gr.Markdown(
            f"**Modelo:** `{meta.get('model_version', '?')}`  ·  "
            f"**Corrida:** {meta.get('timestamp', '?')}  ·  "
            f"**Predicciones:** {len(records_all)}"
        )
        if not images:
            gr.Markdown(
                "ℹ️ No se encontró `outputs/natural_cache_grz_320.npz`: se muestran las "
                "predicciones sin imagen."
            )

        with gr.Row():
            mode = gr.Dropdown(MODES, value=MODE_AMBIGUOUS_FIRST, label="Orden / filtro")
            band = gr.Slider(0.0, 0.5, value=0.15, step=0.01,
                             label="Banda de ambigüedad (|p − umbral|)")
        info = gr.Markdown()
        gallery = gr.Gallery(label="Galaxias", columns=6, height=480, allow_preview=False)
        state = gr.State([])
        with gr.Row():
            detail_img = gr.Image(label="Imagen (Lupton grz)", height=320)
            detail_md = gr.Markdown()

        mode.change(refresh, [mode, band], [gallery, state, info])
        band.change(refresh, [mode, band], [gallery, state, info])
        demo.load(refresh, [mode, band], [gallery, state, info])
        gallery.select(show_detail, [state], [detail_img, detail_md])

    return demo


def main() -> None:
    build_ui().launch()


if __name__ == "__main__":
    main()
