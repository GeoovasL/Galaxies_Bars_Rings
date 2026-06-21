"""Append-only prediction registry for the ring / no-ring classifier.

Each prediction is logged as one JSON line carrying its full context: the
source image, the predicted probability, the decision threshold, the resulting
label, the model version and the execution timestamp. This keeps every
classification auditable instead of collapsing it to a bare final label.

The registry is JSONL (one JSON object per line) so runs only ever append and
nothing is overwritten.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

LABEL_NAMES = {0: "sin anillo", 1: "con anillo"}


def _git_short_sha() -> str | None:
    """Return the current commit short SHA, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def resolve_model_version(tag: str = "zoobot-base-lupton") -> str:
    """Build a model version string as ``<tag>@<git-sha>``.

    Falls back to just ``<tag>`` when the commit SHA cannot be resolved.
    """
    sha = _git_short_sha()
    return f"{tag}@{sha}" if sha else tag


def log_predictions(
    names: Sequence[str],
    probs: Sequence[float],
    threshold: float,
    model_version: str,
    encoder: str,
    registry_path: str | Path,
    true_labels: Sequence[int] | None = None,
    extra: Mapping[str, object] | None = None,
) -> int:
    """Append one JSON record per prediction to ``registry_path`` (JSONL).

    Args:
        names: image identifiers, one per prediction (e.g. the FITS object id).
        probs: predicted probability of the positive class (ring), per image.
        threshold: decision threshold applied to obtain the label.
        model_version: version of the model that produced these predictions.
        encoder: backbone / encoder identifier.
        registry_path: JSONL file to append to; parent dirs are created.
        true_labels: optional ground-truth labels to also record correctness.
        extra: optional fixed fields added to every record (e.g. run config).

    Returns:
        The number of records written.
    """
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    thr = round(float(threshold), 6)

    written = 0
    with registry_path.open("a", encoding="utf-8") as fh:
        for i, (name, prob) in enumerate(zip(names, probs)):
            prob = float(prob)
            pred = int(prob >= threshold)
            record: dict[str, object] = {
                "timestamp": run_ts,
                "image": str(name),
                "prob_ring": round(prob, 6),
                "threshold": thr,
                "pred_label": pred,
                "pred_name": LABEL_NAMES.get(pred, str(pred)),
                "model_version": model_version,
                "encoder": encoder,
            }
            if true_labels is not None:
                true = int(true_labels[i])
                record["true_label"] = true
                record["true_name"] = LABEL_NAMES.get(true, str(true))
                record["correct"] = bool(pred == true)
            if extra:
                record.update(extra)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    return written
