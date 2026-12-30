"""Are there two animals in it? The mask model's look at each chase that ``motion-chases`` counted.

Motion finds a running animal without a model, but it can take one animal for two: a big animal whose body and tail move
apart, or one whose back changes from dark on bright to bright on dark where it crosses a lit board. Seen from the tracks,
such a pair looks like a close chase, so distance between the tracks does not tell (on the 2021_8x8 box cameras the pairs
that never came apart were marked by a hand scorer as often as the others). The picture tells: a mask model that was
trained on these cameras draws one outline.

Only the frames around each chase are read, about 14 a chase, so it costs little beside finding the chases.

    python -m fnt.videoTracking.mask_tracker_cli confirm-chases --chases <folder> --model <model folder>

Writes, beside ``chases.csv`` (which stays as it is):

    chases_confirmed.csv   every chase, with looked (frames looked at), two_seen (those with two animals or more),
                           most_seen, and confirmed (1 or 0)
    bouts_confirmed.csv    the confirmed ones, for the review window
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

PAD_S = 1.5         # looked at from this long before a chase to this long after it: the two are often apart then
FRAMES = 14         # frames looked at, evenly spread
CONF = 0.25         # the model's confidence from which an outline counts
LEAST = 2           # frames that must show two animals
PIECE = 0.2         # an outline smaller than this share of the frame's largest is a piece (a tail on its own), not an animal


def animals_in(det: Dict, piece: float = PIECE) -> int:
    """Animals in one frame's detections (``YOLOInference.predict``, duplicates already dropped)."""
    n = len(det["scores"])
    if n < 2:
        return n
    if det.get("masks") is not None:
        area = np.array([np.count_nonzero(m) for m in det["masks"]], float)
    else:
        b = np.asarray(det["boxes"], float)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return int((area >= piece * area.max()).sum())


def look(video: str, frame0: int, frame1: int, predict: Callable[[np.ndarray], Dict], pad_s: float = PAD_S,
         frames: int = FRAMES) -> List[int]:
    """Animals seen in each of ``frames`` frames around ``frame0``..``frame1`` of ``video``."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise OSError(f"cannot open {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        a = max(0, int(frame0 - pad_s * fps))
        b = int(frame1 + pad_s * fps)
        b = min(b, last) if last > 0 else b
        want = set(np.linspace(a, max(a, b), frames).round().astype(int).tolist())
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        out = []
        for i in range(a, b + 1):
            if i not in want:
                if not cap.grab():
                    break
                continue
            ok, img = cap.read()
            if not ok:
                break
            out.append(animals_in(predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
        return out
    finally:
        cap.release()


def confirm(folder: str, model: str, device: str = "auto", conf: float = CONF, pad_s: float = PAD_S, frames: int = FRAMES,
            least: int = LEAST, log: Callable[[str], None] = print, infer=None) -> pd.DataFrame:
    """Look at every chase of a ``motion-chases`` folder and write the two tables. ``infer``: a loaded model (tests)."""
    from . import trail_chase
    path = os.path.join(folder, "chases.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no chases.csv in {folder}: run motion-chases first")
    c = pd.read_csv(path)
    if infer is None:
        from .yolo_inference import YOLOInference
        infer = YOLOInference(model, device=device)
        infer.load_model()
        if infer.device == "cpu":           # the library takes every processor thread; share with other runs
            import torch
            infer.predict(np.zeros((64, 64, 3), np.uint8), conf)
            torch.set_num_threads(1)         # and on a busy computer one is far faster than two
    rows = []
    for i, x in enumerate(c.itertuples(index=False)):
        infer.use_source(x.video)
        seen = look(x.video, int(x.frame0), int(x.frame1), lambda im: infer.predict(im, conf), pad_s, frames)
        two = sum(k >= 2 for k in seen)
        rows.append(dict(looked=len(seen), two_seen=two, most_seen=max(seen, default=0), confirmed=int(two >= least)))
        log(f"[{i + 1}/{len(c)}] {os.path.basename(x.video)} at {x.t0_s:.0f} s: two animals in {two} of {len(seen)} frames"
            + ("" if two >= least else ", not confirmed"))
    r = pd.DataFrame(rows, columns=["looked", "two_seen", "most_seen", "confirmed"], index=c.index)
    out = pd.concat([c.drop(columns=[k for k in r if k in c]), r], axis=1)
    out.to_csv(os.path.join(folder, "chases_confirmed.csv"), index=False)
    good = out[out.confirmed == 1]
    pd.DataFrame([trail_chase._bout(i, d) for i, d in enumerate(good.to_dict("records"))],
                 columns=trail_chase.BOUT_COLS_OUT).to_csv(os.path.join(folder, "bouts_confirmed.csv"), index=False)
    log(f"{len(good)} of {len(c)} chases confirmed")
    return out
