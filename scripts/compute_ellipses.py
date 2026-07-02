"""Measure the galaxy ellipse + inner-ring for every cached image.

Runs galaxy_ellipse.measure_ellipse over outputs/natural_cache_grz_320.npz and
writes docs/ellipses.json mapping image id -> geometry, so the review site can
draw the ellipse overlay client-side without re-running any Python.

When the catalog redshift is available, it also converts the major-axis diameter
from pixels to physical kpc (pixscale 0.262 arcsec/px, flat LCDM H0=70 Om0=0.3).

Usage:
    python scripts/compute_ellipses.py                # all cached images
    python scripts/compute_ellipses.py --limit 50     # quick smoke test on the first N
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from galaxy_ellipse import measure_ellipse

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
CACHE_PATH = OUT_DIR / "natural_cache_grz_320.npz"
DOCS = ROOT / "docs"
ELLIPSES_PATH = DOCS / "ellipses.json"
DATASET_CSV = ROOT / "data_download" / "catalogs" / "dataset.csv"

PIXSCALE = 0.262  # Legacy Survey arcsec/pixel


def load_redshifts() -> dict[str, float]:
    """Map object id -> redshift from the catalog, for the px->kpc conversion."""
    try:
        import pandas as pd

        # Read objID as string so the 19-digit ids never get coerced to float
        # (which would turn them into scientific notation and break the match).
        df = pd.read_csv(DATASET_CSV, dtype={"objID": str})
        return {
            str(oid): float(z)
            for oid, z in zip(df["objID"], df["z"])
            if pd.notna(z) and float(z) > 0
        }
    except Exception:
        return {}


def kpc_per_arcsec_fn():
    """Return a function z -> kpc/arcsec, or None if astropy is unavailable."""
    try:
        import astropy.units as u
        from astropy.cosmology import FlatLambdaCDM

        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        return lambda z: float(cosmo.kpc_proper_per_arcmin(z).to(u.kpc / u.arcsec).value)
    except Exception:
        return None


def main() -> None:
    p = argparse.ArgumentParser(description="Mide la elipse de cada galaxia del cache.")
    p.add_argument("--limit", type=int, default=0, help="solo las primeras N (0 = todas)")
    args = p.parse_args()

    if not CACHE_PATH.exists():
        raise SystemExit(f"No existe {CACHE_PATH}")

    data = np.load(CACHE_PATH, allow_pickle=True)
    imgs = data["imgs"]
    names = [str(n) for n in data["names"]]
    total = len(imgs) if args.limit <= 0 else min(args.limit, len(imgs))

    redshifts = load_redshifts()
    kpc_per_arcsec = kpc_per_arcsec_fn()
    print(f"Redshifts: {len(redshifts)} · cosmología: {'sí' if kpc_per_arcsec else 'no'}")

    DOCS.mkdir(parents=True, exist_ok=True)
    result: dict[str, dict] = {}
    ok = 0
    rings = 0
    with_kpc = 0
    for i in range(total):
        geo = measure_ellipse(imgs[i])
        if geo.get("status") == "ok":
            ok += 1
            if geo.get("ring_radius") is not None:
                rings += 1
            geo.pop("status", None)

            # Physical size: major-axis diameter in arcsec and kpc.
            z = redshifts.get(names[i])
            if z and kpc_per_arcsec is not None and geo.get("radius_major"):
                diam_px = 2.0 * geo["radius_major"]
                arcsec = diam_px * PIXSCALE
                geo["diam_arcsec"] = round(arcsec, 2)
                geo["diam_kpc"] = round(arcsec * kpc_per_arcsec(z), 2)
                geo["z"] = round(z, 4)
                with_kpc += 1

            result[names[i]] = geo
        print(f"  {i + 1}/{total}", end="\r", flush=True)
    print()

    ELLIPSES_PATH.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(
        f"Medidas {ok}/{total} galaxias ({rings} con anillo plausible, "
        f"{with_kpc} con tamaño en kpc) -> {ELLIPSES_PATH}"
    )


if __name__ == "__main__":
    main()
