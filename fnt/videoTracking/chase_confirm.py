"""Are there two animals in it, and do both move? The mask model's look at each chase that ``motion-chases`` counted.

Motion finds a running animal without a model, but it can take one animal for two: a big animal whose body and tail move
apart, or one whose back changes from dark on bright to bright on dark where it crosses a lit board. Seen from the tracks,
such a pair looks like a close chase, so distance between the tracks does not tell (on the 2021_8x8 box cameras the pairs
that never came apart were marked by a hand scorer as often as the others). The picture tells: a mask model that was
trained on these cameras draws one outline.

Two outlines are not enough either: often one animal runs through a box in which another sits. So both must move: an
animal's outline counts as moving when nothing was found at its place 0.3 s before and after, and the model does not keep
finding something there in the second around it (a sitting animal is missed now and then).

Only the frames around each chase are read, ten a second, so it costs little beside finding the chases.

    python -m fnt.videoTracking.mask_tracker_cli confirm-chases --chases <folder> --model <model folder>

Writes, beside ``chases.csv`` (which stays as it is):

    chases_confirmed.csv   every chase, with looked (frames looked at), two_seen (those with two animals or more),
                           most_seen, two_moving (frames in which two move), and confirmed (1 or 0)
    bouts_confirmed.csv    the confirmed ones, for the review window
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

PAD_S = 0.5         # looked at from this long before a chase to this long after it
RATE = 10.0         # frames looked at per second
FRAMES = 45         # and at most this many a chase, evenly spread
CONF = 0.25         # the model's confidence from which an outline counts
LEAST = 2           # frames that must show two moving animals
PIECE = 0.2         # an outline smaller than this share of the frame's largest is a piece (a tail on its own), not an animal
LAG_S = 0.3         # an animal that moves is this much later (and was this much earlier) ...
STILL_BL = 0.4      # ... more than this many body lengths away
SAME_BL = 0.3       # an outline this close (body lengths) is at the same place
SAME_SHARE = 0.35   # found at the same place in this share of the frames within SAME_S: it sits there
SAME_S = 1.0
APART_BL = 0.5      # two outlines closer than this (body lengths) may be one animal in two pieces

Frame = Tuple[float, np.ndarray]    # seconds, and one row (x, y, area) per animal, in the video's pixels


def animals_in(det: Dict, shape: Tuple[int, int], piece: float = PIECE) -> np.ndarray:
    """Center and area of each animal in one frame's detections (``YOLOInference.predict``, duplicates already dropped)."""
    rows = []
    if det.get("masks") is not None and len(det["scores"]):
        for m in det["masks"]:
            y, x = np.nonzero(m)
            if len(x):
                sy, sx = shape[0] / m.shape[0], shape[1] / m.shape[1]
                rows.append((x.mean() * sx, y.mean() * sy, len(x) * sx * sy))
    else:
        for x0, y0, x1, y1 in np.asarray(det["boxes"], float).reshape(-1, 4)[:len(det["scores"])]:
            rows.append(((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * (y1 - y0)))
    a = np.array(rows, float).reshape(-1, 3)
    return a[a[:, 2] >= piece * a[:, 2].max()] if len(a) else a


def look(video: str, frame0: int, frame1: int, predict: Callable[[np.ndarray], Dict], pad_s: float = PAD_S,
         frames: int = FRAMES) -> List[Frame]:
    """The animals seen around ``frame0``..``frame1`` of ``video``, ten frames a second, at most ``frames``."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise OSError(f"cannot open {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        a = max(0, int(frame0 - pad_s * fps))
        b = int(frame1 + pad_s * fps)
        b = min(b, last) if last > 0 else b
        step = max(1, round(fps / RATE), int(np.ceil((b - a + 1) / max(frames, 1))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        out = []
        for i in range(a, b + 1):
            if (i - a) % step:
                if not cap.grab():
                    break
                continue
            ok, img = cap.read()
            if not ok:
                break
            out.append((i / fps, animals_in(predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), img.shape[:2])))
        return out
    finally:
        cap.release()


def two_moving(seen: List[Frame], body_px: float) -> int:
    """Frames in which two animals move at the same time."""
    t = np.array([q for q, _ in seen])
    xy = [a[:, :2] for _, a in seen]

    def nearest(p, j):
        return np.hypot(*(xy[j] - p).T).min() if len(xy[j]) else np.inf

    lag = max(LAG_S, float(np.median(np.diff(t)))) if len(t) > 1 else LAG_S       # a long chase is looked at more coarsely
    n = 0
    for i in range(len(seen)):
        if len(xy[i]) < 2:
            continue
        then = [j for j in {int(np.argmin(abs(t - (t[i] + s)))) for s in (-lag, lag)}
                if j != i and abs(abs(t[j] - t[i]) - lag) <= 0.2]
        around = [j for j in np.flatnonzero(abs(t - t[i]) <= max(SAME_S, 1.5 * lag)) if j != i]
        go = [p for p in xy[i] if then and min(nearest(p, j) for j in then) > STILL_BL * body_px
              and np.mean([nearest(p, j) < SAME_BL * body_px for j in around]) < SAME_SHARE]
        n += any(np.hypot(*(p - q)) > APART_BL * body_px for k, p in enumerate(go) for q in go[:k])
    return n


def _body(folder: str, seen: List[Frame], window) -> float:
    """Body length in pixels: what motion-chases used, or a guess from the outlines."""
    path = os.path.join(folder, "windows.csv")
    if window is not None and os.path.exists(path):
        w = pd.read_csv(path)
        if "body_px" in w and "window" in w:
            hit = w.body_px[w.window == window]
            if len(hit) and hit.iloc[0] > 0:
                return float(hit.iloc[0])
    area = np.concatenate([a[:, 2] for _, a in seen]) if seen else np.array([])
    return 1.7 * float(np.sqrt(np.median(area))) if len(area) else 1.0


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
        count = [len(q) for _, q in seen]
        two = sum(k >= 2 for k in count)
        both = two_moving(seen, _body(folder, seen, getattr(x, "window", None))) if two >= least else 0
        rows.append(dict(looked=len(seen), two_seen=two, most_seen=max(count, default=0), two_moving=both,
                         confirmed=int(both >= least)))
        log(f"[{i + 1}/{len(c)}] {os.path.basename(x.video)} at {x.t0_s:.0f} s: two animals in {two} of {len(seen)} frames, "
            f"both moving in {both}" + ("" if both >= least else ", not confirmed"))
    r = pd.DataFrame(rows, columns=["looked", "two_seen", "most_seen", "two_moving", "confirmed"], index=c.index)
    out = pd.concat([c.drop(columns=[k for k in r if k in c]), r], axis=1)
    out.to_csv(os.path.join(folder, "chases_confirmed.csv"), index=False)
    good = out[out.confirmed == 1]
    pd.DataFrame([trail_chase._bout(i, d) for i, d in enumerate(good.to_dict("records"))],
                 columns=trail_chase.BOUT_COLS_OUT).to_csv(os.path.join(folder, "bouts_confirmed.csv"), index=False)
    log(f"{len(good)} of {len(c)} chases confirmed")
    return out
