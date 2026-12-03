"""A zone camera's picture mapped onto the floor (metres), so a position-tracking system (UWB) can say which of two
animals in a box is which when they are apart.

A zone camera looks into one box from above at an angle; a homography takes its pixels to floor metres (the UWB
frame). It is fitted from moments the naming already trusts (``mtt_identity`` anchors: one animal on camera while UWB
has exactly one animal in the box and every other animal clear of it), with RANSAC, since UWB inside a box is noisy
(on VoleCosm VC-T015, a median 0.13-0.17 m in a 0.51 m box: enough to tell apart two voles 0.2 m or more apart,
86-100% right, not two touching).

Maps are kept beside the videos, like ``exits.json``: ``box_map.json`` in each video folder, keyed by camera::

    {"VoleCosm_Camera2": {"H": [[...], [...], [...]], "fitted_on": 53340, "inliers": 14760,
                          "error_m": {"median": 0.13, "p80": 0.22}, "source": "UWB lone moments"}}
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Sequence

import numpy as np

BOX_MAP_FILE = "box_map.json"


def load_box_maps(folder: str) -> Dict[str, dict]:
    p = os.path.join(folder, BOX_MAP_FILE)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save_box_map(folder: str, camera: str, H: np.ndarray, **info) -> str:
    data = load_box_maps(folder)
    data[camera] = dict(H=np.asarray(H, float).tolist(), **info)
    p = os.path.join(folder, BOX_MAP_FILE)
    tmp = p + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, p)
    return p


def box_map_for(video_or_folder: str, camera: Optional[str] = None) -> Optional[np.ndarray]:
    """The homography for a video's camera (box_map.json in its folder), or None."""
    from .frame_activity import camera_key
    if os.path.isdir(video_or_folder):
        folder, cam = video_or_folder, camera
    else:
        folder, cam = os.path.dirname(os.path.abspath(video_or_folder)), camera or camera_key(video_or_folder)[1]
    maps = load_box_maps(folder)
    e = maps.get(cam) if cam else (next(iter(maps.values())) if len(maps) == 1 else None)
    return np.asarray(e["H"], float) if e and e.get("H") else None


def to_floor(H: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Pixels [N, 2] -> floor metres [N, 2]."""
    p = np.asarray(px, float).reshape(-1, 2)
    q = np.column_stack([p, np.ones(len(p))]) @ np.asarray(H, float).T
    return q[:, :2] / q[:, 2:3]


def fit_box_map(px: Sequence, uv: Sequence, thresh_m: float = 0.08) -> Dict:
    """A homography pixels -> metres from paired positions (RANSAC, inliers within ``thresh_m``):
    {"H", "fitted_on", "inliers", "error_m": {"median", "p80"}} (errors over all pairs)."""
    import cv2
    p = np.asarray(px, np.float32).reshape(-1, 2)
    q = np.asarray(uv, np.float32).reshape(-1, 2)
    ok = np.isfinite(p).all(1) & np.isfinite(q).all(1)
    p, q = p[ok], q[ok]
    if len(p) < 8:
        raise ValueError(f"too few paired positions to fit a box map ({len(p)})")
    # most pairs are noise and one RANSAC run can settle on a poor model (on VC-T015 RZ1, a median error of
    # 0.26 m against 0.15 m): fit on the whole set and on random fifths, keep the one with the least median error
    rng = np.random.default_rng(0)
    best = None
    for k in range(12):
        sel = np.arange(len(p)) if k == 0 else rng.choice(len(p), max(8, len(p) // 5), replace=False)
        H, _ = cv2.findHomography(p[sel], q[sel], cv2.RANSAC, thresh_m, maxIters=5000, confidence=0.999)
        if H is None:
            continue
        e = np.linalg.norm(to_floor(H, p) - q, axis=1)
        if best is None or np.median(e) < best[1]:
            best = (H, float(np.median(e)), e)
    if best is None:
        raise ValueError("no homography fits these positions")
    H, _, e = best
    return dict(H=H, fitted_on=int(len(p)), inliers=int((e <= thresh_m).sum()),
                error_m=dict(median=round(float(np.median(e)), 3), p80=round(float(np.percentile(e, 80)), 3)))
