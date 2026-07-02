"""Fuse the Zoobot probability with a classical radial-profile ring signal.

The ML model proposes a hypothesis ("this galaxy has a ring, p=0.74"); a
classical radial-profile analysis then validates or contradicts it with
structural evidence. This mirrors the isophote + ML fusion used by other teams,
adapted to run directly on the cached Lupton RGB images (no FITS required).

The combined output gives a confidence score and flags disagreements:
  - ML says ring + profile shows a ring   -> confirmado
  - ML says ring + profile shows nothing   -> posible_falso_positivo
  - ML says no ring + profile shows a ring  -> posible_anillo_perdido

The radial-profile logic is adapted from notebooks/geometric_baseline.py.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def _luminance(rgb):
    """Collapse an (H, W, 3) image to a normalised [0, 1] luminance map."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    peak = arr.max()
    return arr / peak if peak > 0 else arr


def _centroid(img, frac=0.4):
    """Brightest pixel inside a central box. Returns (yc, xc)."""
    h, w = img.shape
    dy, dx = int(h * frac / 2), int(w * frac / 2)
    y0, y1, x0, x1 = h // 2 - dy, h // 2 + dy, w // 2 - dx, w // 2 + dx
    sub = img[y0:y1, x0:x1]
    ly, lx = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return y0 + int(ly), x0 + int(lx)


def _radial_profile(img, yc, xc):
    """Mean intensity as a function of integer radius. Fully vectorised."""
    h, w = img.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(xx - xc, yy - yc).astype(np.int32).ravel()
    v = img.ravel()
    r_max = min(yc, h - 1 - yc, xc, w - 1 - xc)
    valid = r <= r_max
    r, v = r[valid], v[valid]
    sums = np.bincount(r, weights=v, minlength=r_max + 1)
    counts = np.bincount(r, minlength=r_max + 1)
    profile = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    return np.arange(r_max + 1), profile


def detect_ring_signal(rgb, smooth_sigma=2.0, prominence_frac=0.02, r_min_frac=0.15):
    """Structural ring evidence from the radial profile of one galaxy.

    Returns ring (bool), n_peaks, r_peak (px) and strength (0..1).
    """
    img = _luminance(rgb)
    yc, xc = _centroid(img)
    radii, profile = _radial_profile(img, yc, xc)
    empty = {"ring": False, "n_peaks": 0, "r_peak": None, "strength": 0.0}
    if len(profile) < 8:
        return empty

    smoothed = gaussian_filter1d(profile, sigma=smooth_sigma)
    i0 = float(smoothed[0])
    bg = float(np.median(smoothed[max(int(0.8 * len(smoothed)), 1):]))
    contrast = i0 - bg
    if contrast <= 0:
        return empty

    r_min = max(int(r_min_frac * len(smoothed)), 3)
    prominence = max(prominence_frac * contrast, 1e-6)
    peaks, props = find_peaks(smoothed[r_min:], distance=3, prominence=prominence)
    if len(peaks) == 0:
        return empty

    peaks = peaks + r_min
    best = int(np.argmax(props["prominences"]))
    strength = float(min(props["prominences"][best] / (contrast + 1e-9), 1.0))
    return {"ring": True, "n_peaks": int(len(peaks)),
            "r_peak": int(peaks[best]), "strength": round(strength, 4)}


def fuse(ml_prob, threshold, rgb, w_ml=0.6, w_geom=0.4):
    """Combine the ML probability with the radial ring signal for one galaxy."""
    ml_prob = float(ml_prob)
    geom = detect_ring_signal(rgb)
    ml_ring = ml_prob >= float(threshold)
    geom_ring = bool(geom["ring"])
    combined = w_ml * ml_prob + w_geom * geom["strength"]

    if ml_ring and geom_ring:
        flag = "confirmado"
    elif ml_ring and not geom_ring:
        flag = "posible_falso_positivo"
    elif geom_ring and not ml_ring:
        flag = "posible_anillo_perdido"
    else:
        flag = "sin_anillo"

    return {
        "ml_prob": round(ml_prob, 4),
        "ml_ring": ml_ring,
        "geom_ring": geom_ring,
        "geom_strength": geom["strength"],
        "geom_r_peak": geom["r_peak"],
        "agreement": ml_ring == geom_ring,
        "combined_score": round(combined, 4),
        "flag": flag,
    }
