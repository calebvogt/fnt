"""HiDRA (High-Dimensional Rodent Annotator; DooM consortium, bioRxiv 2026, BSD-3-Clause) on Mask Tracker keypoints:
a test branch (hidra-test), not part of FNT's release.

HiDRA scores 33 social and solitary behaviours (82 lab-specific classifier heads) from 2D keypoints of up to four
animals. Mask Tracker's midline keypoints (``mtt_midline``: nose, neck, mid, hip, tail base, tail tip, from the masks)
are renamed onto HiDRA's schema (nose, neck, body_center, spine_2, tail_base, tail_tip; it uses 7 parts, no ears
here) and written as its long-format parquet (video_frame, mouse_id, bodypart, x, y). HiDRA needs each recording's
pixel scale and frame rate (``metadata.csv``). It runs in its own environment (``hidra-predict``); this module only
converts, runs it, and draws the result.

    to_hidra(midline_csv, out_parquet, frame_step=3, names=lookup)   # animals: names (mtt_identity) or object ids
    run_hidra(folder, out, pix_per_cm, fps, exe=".../hidra-predict")
    calls_by_action(out)            # per frame, animal and behaviour: share of the labs' heads that call it
"""
from __future__ import annotations

import os
import subprocess
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PARTS = {"nose": "nose", "neck": "neck", "mid": "body_center", "hip": "spine_2", "tailbase": "tail_base",
         "tailtip": "tail_tip"}


def to_hidra(midline_csv: str, out_parquet: str, frame_step: int = 1, first: int = 0, last: Optional[int] = None,
             animal_of: Optional[Callable[[int, int], str]] = None, max_animals: int = 4) -> Dict[str, str]:
    """A midline CSV -> HiDRA parquet for frames [first, last]. Frames are renumbered to analysed frames
    (video_frame = (frame - first) // frame_step), so the frame rate given to HiDRA is fps / frame_step.
    ``animal_of(object_id, frame)`` names a detection (UWB names); animals become mouse1..mouse4 in order of how
    much they are seen. Returns {mouse_id: animal}."""
    m = pd.read_csv(midline_csv)
    if "ok" in m:
        m = m[m.ok.astype(bool)]
    m = m[(m.frame >= first) & ((m.frame <= last) if last is not None else True)]
    m = m[(m.frame - first) % frame_step == 0]
    if "object_id" not in m:
        m["object_id"] = 1
    m["animal"] = [animal_of(int(o), int(f)) if animal_of else f"track{int(o)}" for o, f in zip(m.object_id, m.frame)]
    m = m[m.animal != ""]
    order = m.animal.value_counts().index[:max_animals].tolist()
    mid = {a: f"mouse{i + 1}" for i, a in enumerate(order)}
    m = m[m.animal.isin(order)]
    rows = []
    for part, hp in PARTS.items():
        if f"{part}_x" not in m:
            continue
        rows.append(pd.DataFrame({"video_frame": ((m.frame - first) // frame_step).astype(int),
                                  "mouse_id": m.animal.map(mid), "bodypart": hp,
                                  "x": m[f"{part}_x"].astype(float), "y": m[f"{part}_y"].astype(float)}))
    p = pd.concat(rows).dropna(subset=["x", "y"])
    # one row per (frame, mouse, part): two detections named the same animal keep the first
    p = p.drop_duplicates(["video_frame", "mouse_id", "bodypart"]).sort_values(["video_frame", "mouse_id"])
    os.makedirs(os.path.dirname(os.path.abspath(out_parquet)), exist_ok=True)
    p.to_parquet(out_parquet, index=False)
    return {v: k for k, v in mid.items()}


def run_hidra(folder: str, out: str, pix_per_cm: float, fps: float, exe: str, extra: Sequence[str] = ()) -> int:
    """hidra-predict on a folder of parquets (every lab's heads, every action, every pair)."""
    pd.DataFrame([{"file": "*", "pix_per_cm": pix_per_cm, "fps": fps}]).to_csv(
        os.path.join(folder, "metadata.csv"), index=False)
    return subprocess.run([exe, folder, "--out", out, *extra]).returncode


def calls_by_action(out: str, stem: str) -> pd.DataFrame:
    """Per (frame, subject, target, action): share of the labs' heads calling it and their mean probability."""
    f = pd.read_parquet(os.path.join(out, f"{stem}.frames.parquet"))
    key = [c for c in ("video_frame", "frame") if c in f.columns][0]
    g = f.groupby([key, "subject", "target", "action"]).agg(share=("call", "mean"), prob=("prob", "mean"),
                                                             heads=("call", "size")).reset_index()
    return g.rename(columns={key: "frame"})
