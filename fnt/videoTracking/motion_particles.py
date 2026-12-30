"""Moving animals from a fixed camera with no model: motion particles and their tracks.

For a camera that does not move, filming a scene in which nothing moves but the animals
(an indoor arena: no wind, no passing shadows), every pixel that differs from the scene's
background *and has just changed* belongs to an animal, or to something an animal has
just pushed. A pushed object moves a little and stops; an animal keeps going. So:

1. **Background**: the median of frames spread over the last minute. An animal that sits
   still for most of that minute joins the background; one that moves through does not.
2. **Particles**: connected patches that differ from the background (the whole body, not
   only its leading edge) of which a share has changed over the last ~0.13 s. A patch
   that differs but has not changed -- a sitting animal, the place an animal sat in, an
   object left somewhere new -- is not a particle.
3. **Tracks**: particles linked from frame to frame by predicted position (constant
   velocity, optimal assignment). Two animals in contact are one patch: both tracks
   follow it, flagged ``merged``.
4. A track counts as a moving animal only once its path is a body length or two long
   (:mod:`trail_chase` drops shorter ones): a pushed object's track is short and ends
   where the object came to rest.

Each particle carries its patch's ellipse (long and short axis, angle) and, on request,
its mask. No training, no labels: the only thing to give is the animal's body length in
pixels (:func:`estimate_body_px` guesses it from the video).

What this is for: counting fast social events (:mod:`trail_chase`), free masks of moving
animals (a mask model's blind spot is the blurred, running animal), and telling animals
from scenery. What it is not for: outdoor video, a camera that moves, or anything that
needs the animals while they sit still -- a still animal is, by design, not a particle.

Measured on the 2021_8x8 overhead camera (2026-12-19) against 363 hand-drawn masks: 82%
of moving mice had a particle on them (IoU >= 0.3; 95% of the fastest), median IoU 0.70,
and 98% of particles touched a hand mask.

Coordinates in the tables are full-frame pixels and video frame numbers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

COLS = ["frame", "track", "x", "y", "area", "major", "minor", "angle", "moved", "contrast",
        "merged", "bx", "by", "bw", "bh"]
#: Frames are shrunk until a body is about this long: enough for a patch's shape, and
#: four times fewer pixels than full size on a close camera.
WORK_BODY_PX = 75.0
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
#: Where the background is worked out: "auto" (an NVIDIA graphics card if there is one),
#: "cpu" or "cuda". The numbers are the same.
DEVICE = "auto"
#: Smaller stacks of pictures than this (pixels in all) are not worth sending to the card.
GPU_FROM = 10_000_000
#: ... and this many go to it at a time: several runs share a small card.
GPU_AT_ONCE = 10_000_000
#: Processor threads for reading video (None: the reader's own choice). One is best when
#: several runs share the machine.
READ_THREADS: Optional[int] = None


@dataclass
class Params:
    """Settings. Lengths are full-frame pixels; the grey-level thresholds are for 8-bit
    frames."""
    fps: float = 15.0
    body_px: float = 40.0                 # body length, nose to tail base
    body_w_px: Optional[float] = None     # body width (default 0.375 x the length)
    scale: Optional[float] = None         # frames are shrunk by this (default: see WORK_BODY_PX)
    fg_thr: int = 24                      # differs from the background by more than this
    mot_thr: int = 14                     # changed since moved_lag_s ago by more than this
    moved_share: float = 0.12             # share of a patch that must have changed
    moved_lag_s: float = 2 / 15
    max_miss_s: float = 4 / 15            # a track survives this long without a particle
    bg_keep_s: float = 60.0               # the background looks this far back
    bg_every_s: float = 10 / 15           # ... at one frame per this long
    bg_update_s: float = 5.0              # ... and is worked out again this often

    def __post_init__(self):
        if self.body_w_px is None:
            self.body_w_px = 0.375 * self.body_px
        if self.scale is None:
            self.scale = min(1.0, WORK_BODY_PX / max(self.body_px, 1e-6))
        b, w = self.body_px * self.scale, self.body_w_px * self.scale
        self.body = b                                      # working pixels from here on
        self.one = 0.785 * b * w                           # one animal's area (an ellipse)
        self.amin, self.amax = 0.28 * self.one, 9.0 * self.one
        self.gate0 = 0.9 * b                               # a particle this far from where its track should be is not it
        self.lag = max(1, int(round(self.moved_lag_s * self.fps)))
        self.max_miss = max(1, int(round(self.max_miss_s * self.fps)))
        self.bg_every = max(1, int(round(self.bg_every_s * self.fps)))
        self.bg_n = max(3, int(round(self.bg_keep_s / self.bg_every_s)))
        self.bg_update = max(1, int(round(self.bg_update_s * self.fps)))


# ---------------------------------------------------------------- the background
@lru_cache(maxsize=None)
def _cuda():
    """torch if it has a CUDA card to work on, else None."""
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except Exception:                   # torch missing or broken: the processor does it
        return None


def median_image(stack: np.ndarray, device: Optional[str] = None) -> np.ndarray:
    """The median of uint8 pictures (n, h, w), cut to whole grey levels: numpy's numbers, on
    the graphics card when there is one (about 8 times faster for a 1080-line arena)."""
    global DEVICE
    device = device or DEVICE
    torch = _cuda() if device != "cpu" and (device == "cuda" or stack.size >= GPU_FROM) else None
    if torch is None and device == "cuda":
        raise RuntimeError("no CUDA graphics card that torch can use")
    if torch is not None:
        try:
            n, out = len(stack), np.empty(stack.shape[1:], np.uint8)
            rows = max(1, GPU_AT_ONCE // max(1, n * stack.shape[2]))   # sorting takes ten times a strip's own size
            for y in range(0, stack.shape[1], rows):
                s = torch.from_numpy(stack[:, y:y + rows]).cuda().sort(dim=0).values
                m = s[n // 2]
                if n % 2 == 0:          # the mean of the middle two
                    m = ((s[n // 2 - 1].to(torch.int16) + m.to(torch.int16)) // 2).to(torch.uint8)
                out[y:y + rows] = m.cpu().numpy()
            return out
        except RuntimeError as e:       # most likely another job has filled the card
            if device == "cuda":
                raise
            print(f"graphics card not used for the background ({str(e).splitlines()[0][:120]})", flush=True)
            DEVICE = "cpu"
    return np.median(stack, axis=0).astype(np.uint8)


# ---------------------------------------------------------------- one frame
def _patches(fg: np.ndarray, amin: float, amax: float):
    """The connected patches of a 0/1 picture with ``amin`` to ``amax`` pixels, in the order
    ``cv2.connectedComponentsWithStats`` numbers them: (patch as a bool array the size of
    its box, x0, y0, w, h, area, centre x, centre y). Labelling and measuring the whole
    picture was the slowest step of a frame; patches are few, so outline them and label
    only the boxes that could hold one of the right size."""
    outlines, tree = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for k, line in enumerate(outlines):
        if tree[0, k, 3] != -1:         # the edge of a hole, not of a patch
            continue
        x0, y0, w, h = cv2.boundingRect(line)
        if w * h < amin:
            continue
        _, lab, st, cen = cv2.connectedComponentsWithStats(fg[y0:y0 + h, x0:x0 + w], connectivity=8)
        i = lab[line[0, 0, 1] - y0, line[0, 0, 0] - x0]        # others may reach into the box
        area = int(st[i, cv2.CC_STAT_AREA])
        if not amin <= area <= amax:
            continue
        own = lab == i
        first = int(np.argmax(own[:2 - y0 % 2].any(axis=0))) + x0     # OpenCV numbers by first 2 x 2 block
        found.append(((y0 // 2, first // 2), own, x0, y0, w, h, area,
                      (round(cen[i, 0] * area) + x0 * area) / area, (round(cen[i, 1] * area) + y0 * area) / area))
    found.sort(key=lambda f: f[0])
    return [f[1:] for f in found]


def detect(grey: np.ndarray, before: np.ndarray, bg: np.ndarray, keep: Optional[np.ndarray],
           P: Params, masks: bool = False):
    """Particles of one working-size grey frame.

    ``before`` is the frame ``P.lag`` frames earlier, ``bg`` the background, ``keep`` a
    uint8 0/1 image of where to look (None: everywhere). Returns an (n, 12) float array:
    x, y, area, major, minor, angle (rad), moved share, contrast, box x, y, w, h -- and,
    with ``masks``, the n patches as bool arrays the size of their boxes."""
    d = cv2.absdiff(grey, bg)
    fg = cv2.threshold(d, P.fg_thr, 1, cv2.THRESH_BINARY)[1]
    if keep is not None:
        fg = cv2.bitwise_and(fg, keep)
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, _K3), cv2.MORPH_CLOSE, _K5)
    rows, crops = [], []
    for own, x0, y0, w, h, area, cx, cy in _patches(fg, P.amin, P.amax):
        moved = float((cv2.absdiff(grey[y0:y0 + h, x0:x0 + w],
                                   before[y0:y0 + h, x0:x0 + w])[own] > P.mot_thr).mean())
        if moved < P.moved_share:
            continue
        m = cv2.moments(own.astype(np.uint8), binaryImage=True)
        a, b, c = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
        t = np.sqrt(max((a - b) ** 2 / 4 + c * c, 0))
        l1, l2 = (a + b) / 2 + t, max((a + b) / 2 - t, 0)
        rows.append((cx, cy, area, 4 * np.sqrt(l1), 4 * np.sqrt(l2),
                     0.5 * np.arctan2(2 * c, a - b), moved,
                     float(d[y0:y0 + h, x0:x0 + w][own].mean()), x0, y0, w, h))
        if masks:
            crops.append(own)
    out = np.array(rows, np.float32).reshape(-1, 12)
    return (out, crops) if masks else out


class Tracker:
    """Links particles frame by frame; ``rows`` collects COLS (working pixels)."""

    def __init__(self, P: Params):
        self.P, self.live, self.next, self.rows = P, [], 0, []
        self.last: List[Tuple[int, int, bool]] = []      # (track, particle index, merged) of the last step

    def step(self, fi: int, det: np.ndarray):
        P, live = self.P, self.live
        taken = np.zeros(len(det), bool)
        got: List[Optional[int]] = [None] * len(live)
        self.last = []
        if len(live) and len(det):
            pred = np.array([(t["x"] + t["vx"] * (t["miss"] + 1), t["y"] + t["vy"] * (t["miss"] + 1))
                             for t in live])
            D = np.hypot(pred[:, None, 0] - det[None, :, 0], pred[:, None, 1] - det[None, :, 1])
            gate = np.array([P.gate0 + 0.5 * np.hypot(t["vx"], t["vy"]) * (t["miss"] + 1) for t in live])
            C = np.where(D <= gate[:, None], D, 1e6)
            from scipy.optimize import linear_sum_assignment
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 1e6:
                    got[i] = int(j)
                    taken[j] = True
            for i, t in enumerate(live):  # no particle of its own: has it merged into a larger one?
                if got[i] is None:
                    px, py = pred[i]
                    pad = 0.5 * P.body
                    inb = ((det[:, 8] - pad <= px) & (px <= det[:, 8] + det[:, 10] + pad)
                           & (det[:, 9] - pad <= py) & (py <= det[:, 9] + det[:, 11] + pad)
                           & (det[:, 2] >= 1.4 * t["area"]))
                    if inb.any():
                        got[i] = -int(np.where(inb)[0][np.argmin(D[i][inb])]) - 1
        keep = []
        for i, t in enumerate(live):
            j = got[i]
            if j is None:
                t["miss"] += 1
                if t["miss"] <= P.max_miss:
                    keep.append(t)
                continue
            merged = j < 0
            j = -j - 1 if merged else j
            dt = t["miss"] + 1
            x, y = float(det[j, 0]), float(det[j, 1])
            t["vx"] = 0.6 * (x - t["x"]) / dt + 0.4 * t["vx"]
            t["vy"] = 0.6 * (y - t["y"]) / dt + 0.4 * t["vy"]
            t["x"], t["y"], t["miss"] = x, y, 0
            if not merged:
                t["area"] = 0.8 * t["area"] + 0.2 * float(det[j, 2])
            self.rows.append((fi, t["id"], x, y) + tuple(det[j, 2:8]) + (int(merged),) + tuple(det[j, 8:12]))
            self.last.append((t["id"], j, merged))
            keep.append(t)
        for j in np.where(~taken)[0]:
            # A particle no track claimed; if a merged track sits on it this frame it is not new.
            if any(g is not None and g < 0 and -g - 1 == j for g in got):
                continue
            t = dict(id=self.next, x=float(det[j, 0]), y=float(det[j, 1]), vx=0.0, vy=0.0, miss=0,
                     area=float(det[j, 2]))
            self.next += 1
            self.rows.append((fi, t["id"], t["x"], t["y"]) + tuple(det[j, 2:8]) + (0,) + tuple(det[j, 8:12]))
            self.last.append((t["id"], int(j), False))
            keep.append(t)
        self.live = keep


# ---------------------------------------------------------------- a stream of frames
class Engine:
    """Particles of a stream of full frames, fed in order.

    Keeps the background (frames sampled over the last minute) and the frame of a moment
    ago. ``roi``: an ``mtt_roi.ROI`` or a bool image of where to look (None: everywhere);
    ``exclude``: boxes (x0, y0, x1, y1) in full-frame pixels left out as well -- a
    burned-in clock ticks every second."""

    def __init__(self, P: Params, roi=None, exclude: Sequence[Sequence[float]] = ()):
        self.P, self._roi, self._exclude = P, roi, list(exclude)
        self.box: Optional[Tuple[int, int, int, int]] = None       # x0, y0, x1, y1 in full-frame pixels
        self.keep: Optional[np.ndarray] = None
        self.pool: List[np.ndarray] = []
        self.recent: List[np.ndarray] = []
        self.bg: Optional[np.ndarray] = None
        self.n = 0
        self._since_bg = 0

    def _setup(self, h: int, w: int):
        keep = np.ones((h, w), bool)
        if self._roi is not None:
            keep = self._roi.keep_mask(h, w) if hasattr(self._roi, "keep_mask") else np.asarray(self._roi, bool)
        for x0, y0, x1, y1 in self._exclude:
            keep[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)] = False
        ys, xs = np.nonzero(keep)
        if not len(ys):
            raise ValueError("the ROI leaves nothing to look at")
        self.box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        x0, y0, x1, y1 = self.box
        k = keep[y0:y1, x0:x1].astype(np.uint8)
        self.keep = None if k.all() else self.work(k, cv2.INTER_NEAREST)

    def work(self, img: np.ndarray, interp=cv2.INTER_AREA) -> np.ndarray:
        s = self.P.scale
        if s >= 1.0:
            return img
        return cv2.resize(img, (max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))),
                          interpolation=interp)

    def prepare(self, frame: np.ndarray) -> np.ndarray:
        """A full frame (grey or BGR) -> the working image: grey, cut to the ROI's box,
        shrunk."""
        if self.box is None:
            self._setup(*frame.shape[:2])
        x0, y0, x1, y1 = self.box
        g = frame[y0:y1, x0:x1]
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        return self.work(np.ascontiguousarray(g))

    def _median(self):
        pool = self.pool[::max(1, len(self.pool) // 45)]
        self.bg = median_image(np.stack(pool))
        self._since_bg = 0

    def prime(self, frames: Sequence[np.ndarray]):
        """Background frames from before the stream starts (full frames, oldest first,
        one per ``bg_every_s``)."""
        for f in frames:
            self.pool.append(self.prepare(f))
        self.pool = self.pool[-self.P.bg_n:]
        if self.pool:
            self._median()

    def feed(self, frame: np.ndarray, masks: bool = False):
        """The next frame's particles (see :func:`detect`), in working pixels."""
        P = self.P
        g = self.prepare(frame)
        if self.n % P.bg_every == 0:
            self.pool.append(g)
            self.pool = self.pool[-P.bg_n:]
        self._since_bg += 1
        # Early on the background is a few frames old: work it out often until it has a few seconds behind it.
        if self.bg is None or self._since_bg >= P.bg_update or (len(self.pool) <= 8 and self.n % P.bg_every == 0):
            self._median()
        before = self.recent[0] if self.recent else g
        out = detect(g, before, self.bg, self.keep, P, masks)
        self.recent.append(g)
        self.recent = self.recent[-P.lag:]
        self.n += 1
        return out

    def to_frame(self, det: np.ndarray) -> np.ndarray:
        """Particle rows in full-frame pixels."""
        s, (x0, y0, _, _) = self.P.scale, self.box
        out = det.astype(np.float64).copy()
        if len(out):
            out[:, [0, 1, 3, 4, 8, 9, 10, 11]] /= s
            out[:, 2] /= s * s
            out[:, [0, 8]] += x0
            out[:, [1, 9]] += y0
        return out

    def full_mask(self, det_row: np.ndarray, crop: np.ndarray, h: int, w: int) -> np.ndarray:
        """One particle's patch as a full-frame bool mask."""
        s, (x0, y0, _, _) = self.P.scale, self.box
        bx, by = int(det_row[8]), int(det_row[9])
        m = np.zeros((h, w), bool)
        if s >= 1.0:
            ys, xs = np.nonzero(crop)
            m[np.clip(ys + by + y0, 0, h - 1), np.clip(xs + bx + x0, 0, w - 1)] = True
            return m
        fw, fh = max(1, int(round(crop.shape[1] / s))), max(1, int(round(crop.shape[0] / s)))
        big = cv2.resize(crop.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0
        fx, fy = int(round(bx / s)) + x0, int(round(by / s)) + y0
        fw, fh = min(fw, w - fx), min(fh, h - fy)
        if fw > 0 and fh > 0:
            m[fy:fy + fh, fx:fx + fw] = big[:fh, :fw]
        return m


def _open(video: str, grey: bool = False) -> cv2.VideoCapture:
    cap = None
    if READ_THREADS and hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap = cv2.VideoCapture(video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, int(READ_THREADS)])
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(video)
    if grey:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    return cap


@lru_cache(maxsize=256)
def _is_grey(video: str) -> bool:
    """Whether a video is stored in grey and reads the same without the usual turn to colour
    and back (its first frame is compared)."""
    cap = _open(video)
    ok = int(cap.get(cv2.CAP_PROP_CODEC_PIXEL_FORMAT)) == cv2.VideoWriter_fourcc(*"Y800")
    if ok:
        ok, colour = cap.read()
    cap.release()
    if not ok:
        return False
    cap = _open(video, grey=True)
    ok, grey = cap.read()
    cap.release()
    return bool(ok and grey.ndim == 2 and grey.shape == colour.shape[:2]
                and np.array_equal(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), grey))


def _frames(video: str, start: int, n: int, colour: bool = False) -> Iterator[Tuple[int, np.ndarray]]:
    """(frame number, picture) of ``n`` frames from ``start``: BGR, or grey where the video is
    stored in grey (``colour``: always BGR)."""
    cap = _open(video, grey=not colour and _is_grey(video))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
    for i in range(int(n)):
        ok, img = cap.read()
        if not ok:
            break
        yield start + i, img
    cap.release()


def history(video: str, start_frame: int, P: Params) -> List[np.ndarray]:
    """Frames for the background of a stream that starts at ``start_frame``: one per
    ``bg_every_s`` over the ``bg_keep_s`` before it. Starting at the head of the video
    there is nothing before, so the first ``bg_keep_s`` of the video stand in (looking
    ahead once is better than calling the animals in the first frame background)."""
    span, start = int(round(P.bg_keep_s * P.fps)), int(start_frame)
    first, n = (max(0, start - span), min(start, span)) if start >= span // 4 else (start, span)
    return [img for i, img in _frames(video, first, n) if (i - first) % P.bg_every == 0]


def video_fps(video: str, default: float = 15.0) -> float:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps > 0 else float(default)         # a video that cannot be opened gives -1


def track_window(video: str, start_frame: int = 0, n_frames: Optional[int] = None,
                 P: Optional[Params] = None, roi=None, exclude: Sequence[Sequence[float]] = (),
                 prime: bool = True, progress: Optional[Callable[[int, int], None]] = None,
                 on_frame: Optional[Callable] = None, watch: Optional[Callable] = None):
    """Motion-particle tracks of a stretch of video, as a table (COLS; full-frame pixels,
    video frame numbers). Returns (table, frames read).

    ``on_frame(frame number, image, rows, crops, engine, tracker)`` is called for every
    frame with its particles in working pixels and their patches -- for callers that want
    the masks. ``watch(frame number, image, rows, engine, tracker)`` is called for every frame
    too, after the tracker's step and without the patches: for a live preview. The image is
    BGR for ``on_frame``; ``watch`` alone gets a grey one from a video stored in grey."""
    import pandas as pd

    P = P or Params(fps=video_fps(video))
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    if n_frames is None:
        n_frames = max(0, total - int(start_frame))
    eng, trk = Engine(P, roi, exclude), Tracker(P)
    if prime:
        eng.prime(history(video, start_frame, P))
    read = 0
    for fi, img in _frames(video, int(start_frame), int(n_frames), colour=on_frame is not None):
        if on_frame is None:
            det = eng.feed(img)
        else:
            det, crops = eng.feed(img, masks=True)
        trk.step(fi, det)
        if on_frame is not None:
            on_frame(fi, img, det, crops, eng, trk)
        if watch is not None:
            watch(fi, img, det, eng, trk)
        read += 1
        if progress and (read % 150 == 0 or read == n_frames):
            progress(read, int(n_frames))
    T = pd.DataFrame(trk.rows, columns=COLS) if trk.rows else pd.DataFrame(columns=COLS)
    if len(T):
        T[COLS[2:10] + COLS[11:]] = eng.to_frame(T[COLS[2:10] + COLS[11:]].to_numpy(np.float64))
        T[["frame", "track", "merged"]] = T[["frame", "track", "merged"]].astype(int)
    return T, read


# ---------------------------------------------------------------- body length
def estimate_body_px(video: str, start_frame: int = 0, n_frames: int = 900, roi=None,
                     exclude: Sequence[Sequence[float]] = ()) -> Optional[float]:
    """A guess at the body length in pixels from the video itself: the long axis of
    lone, fast-moving patches, taken at their most common size. None when too little
    moves in the stretch. Check it against a frame; give ``body_px`` by hand if in doubt."""
    fps = video_fps(video)
    cap = cv2.VideoCapture(video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not w or not h:
        return None
    s = min(1.0, 640.0 / max(w, h))                 # a first pass at a small size, any body length
    P = Params(fps=fps, body_px=40.0 / s, scale=s)
    P.amin, P.amax = 25.0, 0.02 * (w * s) * (h * s)
    T, _ = track_window(video, start_frame, n_frames, P, roi, exclude)
    if not len(T):
        return None
    T = T[(T.merged == 0) & (T.moved >= 0.3) & (T.major >= 1.5 * T.minor)]
    T = T[T.groupby("track").frame.transform("size") >= max(3, int(0.3 * fps))]
    if len(T) < 30:
        return None
    # The long axis of a moving patch takes in some tail and motion blur: on the 2021_8x8
    # cameras its median is 1.05 (overhead) to 1.33 (close, side-on) times the body length
    # the chase rules were set with.
    return float(np.median(T.major) / 1.15)


# ---------------------------------------------------------------- as a detector
class ParticleDetector:
    """Motion particles as a frame detector for :mod:`behavior_features` (frame ->
    [(full-frame bool mask, score)]). Frames must come in order; call :meth:`prime` with
    the video and the first frame number first, or the first minute has a poor
    background. The score is the share of the patch that moved."""

    def __init__(self, P: Params, roi=None, exclude: Sequence[Sequence[float]] = ()):
        self.engine = Engine(P, roi, exclude)

    def prime(self, video: str, start_frame: int):
        self.engine.prime(history(video, start_frame, self.engine.P))

    def __call__(self, frame: np.ndarray):
        det, crops = self.engine.feed(frame, masks=True)
        h, w = frame.shape[:2]
        return [(self.engine.full_mask(det[i], crops[i], h, w), float(det[i, 6])) for i in range(len(det))]


def add_moving(model_detector, particle_detector, covered: float = 0.3):
    """A detector that gives the model's masks plus every particle the model missed (less
    than ``covered`` of the particle under a model mask): the model for animals at rest,
    motion for the running, blurred ones it loses."""

    def detect(frame):
        dets = list(model_detector(frame))
        parts = particle_detector(frame)
        if not parts:
            return dets
        seen = np.zeros(frame.shape[:2], bool)
        for m, _ in dets:
            seen |= m
        for m, s in parts:
            n = int(m.sum())
            if n and np.count_nonzero(m & seen) < covered * n:
                dets.append((m, s))
        return dets

    return detect


# ---------------------------------------------------------------- files
def tracks_path(out_dir: str, video: str, start_frame: int) -> str:
    return os.path.join(out_dir, f"{os.path.splitext(os.path.basename(video))[0]}_{int(start_frame)}_particles.csv")


def write_tracks(path: str, T) -> None:
    tmp = path + ".tmp"
    T.round(3).to_csv(tmp, index=False)
    os.replace(tmp, path)
