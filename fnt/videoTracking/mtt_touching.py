"""Touching animals: training frames that show them, and a score that counts them.

A segmentation model learns to tell two animals apart where they touch only
from frames in which they touch, and those are few in most label sets. Average
precision hides it: a mask drawn over both animals costs one detection among
hundreds. This module holds

- ``huddle_frame``: a training frame with labelled animals from other frames
  placed against its own, partly over or under them, with the labels cut to
  what is visible;
- ``score_frame`` / ``TouchingScore``: how often two touching animals get a
  mask each, or one mask over both.
"""
from __future__ import annotations

import itertools
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

#: Two masks this close (pixels) touch.
TOUCH_PX = 9
#: ... when the grown one covers at least this many pixels of the other.
TOUCH_MIN_PIXELS = 20
#: A mask takes in an animal when it covers this share of it.
COVERED = 0.5


# ----------------------------------------------------------------------
# frames of touching animals
class Cutout:
    """One labelled animal cut from its frame: pixels, soft edge and mask."""

    def __init__(self, bgr: np.ndarray, mask: np.ndarray, camera: str = ""):
        ys, xs = np.nonzero(mask)
        pad = 4
        y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
        self.bgr = bgr[y0:y1, x0:x1].copy()
        self.mask = mask[y0:y1, x0:x1].astype(np.uint8)
        self.camera = camera
        self.area = int(self.mask.sum())

    @staticmethod
    def usable(mask: np.ndarray, others: Sequence[np.ndarray]) -> bool:
        """A whole animal: off the frame's edge, and touching no other one
        (its outline there is where the other begins, not its own)."""
        if mask.sum() < 200 or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
            return False
        return not any(touches(mask, o) for o in others)

    def turned(self, angle: float, flip: bool, gain: float) -> Tuple[np.ndarray, np.ndarray]:
        """(pixels, mask) turned by ``angle`` degrees, mirrored, brightness times ``gain``."""
        bgr, mask = self.bgr, self.mask
        if flip:
            bgr, mask = bgr[:, ::-1], mask[:, ::-1]
        h, w = mask.shape
        side = int(np.ceil(np.hypot(h, w))) + 2
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        m[:, 2] += (side / 2 - w / 2, side / 2 - h / 2)
        bgr = cv2.warpAffine(np.ascontiguousarray(bgr), m, (side, side), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(np.ascontiguousarray(mask), m, (side, side), flags=cv2.INTER_NEAREST)
        return np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8), mask > 0


def _brightness(bgr: np.ndarray, mask: np.ndarray) -> float:
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[mask > 0].mean())


def huddle_frame(bgr: np.ndarray, masks: List[np.ndarray], cutouts: Sequence[Cutout],
                 rng: np.random.Generator, camera: str = "", max_added: int = 2,
                 overlap: Tuple[float, float] = (0.0, 0.25), min_visible: float = 0.5,
                 allowed: Optional[np.ndarray] = None):
    """``bgr`` with one to ``max_added`` animals placed against its own.

    Each is turned at random, matched to the brightness of the animal it is
    laid against, and slid towards it until they overlap by a random share of
    its area; half the time it lies over the others, half under. Cutouts of the
    same ``camera`` are used when there are any (same light, same size).
    ``allowed`` (bool) keeps the new animals' centres on the floor. Returns
    (frame, masks), masks cut to what is visible, or None when nothing fitted.
    """
    pool = [c for c in cutouts if c.camera == camera] or list(cutouts)
    if not pool or not masks:
        return None
    img, out = bgr.copy(), [m.astype(bool).copy() for m in masks]
    h, w = out[0].shape
    added = 0
    for _ in range(int(rng.integers(1, max_added + 1))):
        for _attempt in range(12):
            host = out[int(rng.integers(len(out)))]
            c = pool[int(rng.integers(len(pool)))]
            gain = np.clip(_brightness(img, host) / max(_brightness(c.bgr, c.mask), 1.0), 0.6, 1.6)
            gain *= rng.uniform(0.92, 1.08)
            pix, m = c.turned(rng.uniform(0, 360), rng.random() < 0.5, gain)
            hy, hx = np.nonzero(host)
            angle, side = rng.uniform(0, 2 * np.pi), m.shape[0]
            target = rng.uniform(*overlap) * m.sum()
            taken = np.any(out, axis=0)
            place = None
            for r in range(int(np.hypot(np.ptp(hy), np.ptp(hx)) / 2 + side / 2), 0, -3):
                y0 = int(hy.mean() + r * np.sin(angle) - side / 2)
                x0 = int(hx.mean() + r * np.cos(angle) - side / 2)
                if y0 < 0 or x0 < 0 or y0 + side > h or x0 + side > w:
                    continue
                shared = int((m & taken[y0:y0 + side, x0:x0 + side]).sum())
                if shared > max(target, TOUCH_MIN_PIXELS):
                    place = (y0, x0)
                    break
            if place is None:
                continue
            y0, x0 = place
            if allowed is not None and not allowed[y0 + side // 2, x0 + side // 2]:
                continue
            full = np.zeros((h, w), bool)
            full[y0:y0 + side, x0:x0 + side] = m
            if rng.random() < 0.5:                           # over the others
                new, rest = full, [o & ~full for o in out]
            else:                                            # under them
                new, rest = full & ~taken, out
            if (new.sum() < min_visible * full.sum()
                    or any(a.sum() < min_visible * b.sum() for a, b in zip(rest, out))
                    or not any(touches(new, a) for a in rest)):
                continue
            # A soft edge, as the camera's own; none towards an animal lying over it.
            soft = cv2.GaussianBlur(new.astype(np.float32), (0, 0), 1.0)
            keep_off = np.any(rest, axis=0) & ~full if new is not full else np.zeros_like(full)
            soft[keep_off] = 0
            a = soft[y0:y0 + side, x0:x0 + side, None]
            img[y0:y0 + side, x0:x0 + side] = np.round(
                a * pix + (1 - a) * img[y0:y0 + side, x0:x0 + side]).astype(np.uint8)
            out = rest + [new]
            added += 1
            break
    return (img, out) if added else None


# ----------------------------------------------------------------------
# the score
def touches(a: np.ndarray, b: np.ndarray, px: int = TOUCH_PX) -> bool:
    """Two masks are within ``px`` of each other along a stretch of outline."""
    ya, xa = np.nonzero(a)
    yb, xb = np.nonzero(b)
    if not len(ya) or not len(yb):
        return False
    y0, y1 = max(ya.min() - px, yb.min(), 0), min(ya.max() + px, yb.max()) + 1
    x0, x1 = max(xa.min() - px, xb.min(), 0), min(xa.max() + px, xb.max()) + 1
    if y0 >= y1 or x0 >= x1:
        return False
    Y0, X0 = max(0, y0 - px), max(0, x0 - px)
    grown = cv2.dilate(a[Y0:y1 + px, X0:x1 + px].astype(np.uint8), np.ones((px, px), np.uint8)) > 0
    return int((grown & b[Y0:y1 + px, X0:x1 + px].astype(bool)).sum()) > TOUCH_MIN_PIXELS


def score_frame(truth: Sequence[np.ndarray], found: Sequence[np.ndarray],
                iou_ok: float = 0.5) -> Counter:
    """Counts for one frame of labelled and predicted masks (bool arrays)."""
    from scipy.optimize import linear_sum_assignment
    c = Counter(frames=1, animals=len(truth))
    pairs = [(i, j) for i, j in itertools.combinations(range(len(truth)), 2)
             if touches(truth[i], truth[j])]
    in_touch = {k for p in pairs for k in p}
    shared = np.array([[np.count_nonzero(t & f) for f in found] for t in truth],
                      float).reshape(len(truth), len(found))
    at = np.array([np.count_nonzero(t) for t in truth], float)
    af = np.array([np.count_nonzero(f) for f in found], float)
    iou = shared / np.maximum(at[:, None] + af[None] - shared, 1)
    match = {}
    if iou.size:
        match = {int(i): int(j) for i, j in zip(*linear_sum_assignment(-iou)) if iou[i, j] >= iou_ok}
    c["found"] = len(match)
    c["extra"] = len(found) - len(match)
    c["pairs"] = len(pairs)
    c["pairs_apart"] = sum(i in match and j in match for i, j in pairs)
    c["pairs_merged"] = sum(any(shared[i, k] > COVERED * at[i] and shared[j, k] > COVERED * at[j]
                                for k in range(len(found))) for i, j in pairs)
    c["iou_alone"] = sum(iou[i, j] for i, j in match.items() if i not in in_touch)
    c["n_alone"] = sum(i not in in_touch for i in match)
    c["iou_touching"] = sum(iou[i, j] for i, j in match.items() if i in in_touch)
    c["n_touching"] = sum(i in in_touch for i in match)
    c["count_right"] = int(len(truth) == len(found))
    return c


def summary(c: Dict[str, float]) -> Dict[str, Optional[float]]:
    """Shares from summed ``score_frame`` counts; None where nothing was counted."""
    def share(a, b):
        return round(float(c[a]) / c[b], 4) if c[b] else None
    c = Counter(c)
    return {"frames": int(c["frames"]), "animals": int(c["animals"]), "found": share("found", "animals"),
            "extra_masks": int(c["extra"]), "count_right": share("count_right", "frames"),
            "touching_pairs": int(c["pairs"]), "pairs_apart": share("pairs_apart", "pairs"),
            "pairs_merged": share("pairs_merged", "pairs"),
            "iou_alone": share("iou_alone", "n_alone"), "iou_touching": share("iou_touching", "n_touching")}


def describe(s: Dict) -> str:
    def pct(v):
        return "-" if v is None else f"{100 * v:.0f}%"
    return (f"{s['animals']} animals: {pct(s['found'])} found, {s['extra_masks']} extra masks; "
            f"{s['touching_pairs']} touching pairs: {pct(s['pairs_apart'])} a mask each, "
            f"{pct(s['pairs_merged'])} one mask over both")
