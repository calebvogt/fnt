"""Chases on video, for a person to check what :mod:`trail_chase` counted.

Three films from a ``motion-chases`` output folder (``chases.csv`` and its tracks):

* **reel** (``chase_reel.mp4``): every chase in turn, cut close around the animals, with
  each moving animal's trail drawn, the chaser and the chased marked, and the chase's
  place, time, length and speed written on it; on request, the two animals' speed
  against time under it.
* **tiles** (``chase_tiles.mp4``): the same clips a dozen to the screen, each looping,
  page after page -- a quick look at many chases at once. Each tile carries the chase's
  number, the ``bout_id`` of ``bouts.csv``, so one that looks wrong can be found in the
  review window (``behavior_review --bouts``) and rejected there.
* **explained** (``chase_explained.mp4``, on request): a few chases in four panels that
  show how each was found -- the video; what differs from the last minute's background
  and what of that has just changed; the particles and their tracks with speeds; and the
  trail rule at work (the trail the leader has just run, the follower on it, the path
  followed so far against what a chase needs).

Colours are the same everywhere and safe for colour-blind viewers: the chaser orange, the
chased blue, another running animal yellow, a slow one grey.
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import trail_chase as tc

ORANGE, BLUE, YELLOW, GREY, WHITE, BLACK = (0, 159, 230), (233, 180, 86), (66, 228, 240), (170, 170, 170), \
    (255, 255, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
STRIP = 120            # height of the speed trace under a reel clip
Track = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]      # frames, x, y, speed (body lengths a second)


# ---------------------------------------------------------------- reading and writing
def read_rows(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load_tracks(path: str) -> Dict[int, Track]:
    """A window's prepared tracks (``frame, track, cx, cy, speed``), one entry per track
    with a row for every frame from its first to its last."""
    import pandas as pd

    T = pd.read_csv(path)
    out = {}
    for t, d in T.groupby("track"):
        d = d.sort_values("frame")
        out[int(t)] = (d.frame.to_numpy(int), d.cx.to_numpy(float), d.cy.to_numpy(float), d.speed.to_numpy(float))
    return out


def from_prepared(tracks: Dict[int, Dict[str, np.ndarray]], fps: float, body_px: float) -> Dict[int, Track]:
    return {int(t): (R["f"], R["x"], R["y"], R["v"] * fps / body_px) for t, R in tracks.items()}


class Writer:
    """An MP4 that plays anywhere (H.264 through ffmpeg when it is installed, else
    OpenCV's MPEG-4)."""

    def __init__(self, path: str, w: int, h: int, fps: float):
        self.path, self.w, self.h, self.n = path, w - w % 2, h - h % 2, 0
        self.proc, self.cv = None, None
        exe = shutil.which("ffmpeg")
        if exe:
            self.proc = subprocess.Popen(
                [exe, "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                 f"{self.w}x{self.h}", "-r", f"{fps:.3f}", "-i", "pipe:0", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.w, self.h))

    def write(self, img: np.ndarray):
        img = np.ascontiguousarray(img[:self.h, :self.w])
        if self.proc is not None:
            self.proc.stdin.write(img.tobytes())
        else:
            self.cv.write(img)
        self.n += 1

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg could not write the clip (exit code {self.proc.returncode})")
        elif self.cv is not None:
            self.cv.release()


def _frames(video: str, start: int, n: int) -> Iterator[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(start)))
    for i in range(int(n)):
        ok, img = cap.read()
        if not ok:
            break
        yield max(0, int(start)) + i, img
    cap.release()


# ---------------------------------------------------------------- drawing
def text(img, s: str, x: int, y: int, scale: float = 0.5, colour=WHITE, bold: bool = False):
    """Text on a see-through dark plate, readable on any frame."""
    th = 2 if bold else 1
    (tw, tht), base = cv2.getTextSize(s, FONT, scale, th)
    x, y = int(x), int(y)
    x0, y0, x1, y1 = max(0, x - 3), max(0, y - tht - 3), min(img.shape[1], x + tw + 3), min(img.shape[0], y + base)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.45).astype(np.uint8)
    cv2.putText(img, s, (x, y), FONT, scale, colour, th, cv2.LINE_AA)


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def crop_box(points: np.ndarray, body_px: float, w: int, h: int, aspect: float = 4 / 3,
             margin_bl: float = 2.5, min_bl: float = 14.0) -> Tuple[int, int, int, int]:
    """A box of the given shape around the points, a few body lengths wider, inside the
    frame: x0, y0, x1, y1."""
    if not len(points):
        return 0, 0, w, h
    x0, y0 = points.min(0) - margin_bl * body_px
    x1, y1 = points.max(0) + margin_bl * body_px
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw = max(x1 - x0, min_bl * body_px, (y1 - y0) * aspect)
    bh = bw / aspect
    if bh > h:
        bh, bw = float(h), h * aspect
    if bw > w:
        bw, bh = float(w), w / aspect
    x0 = min(max(0.0, cx - bw / 2), w - bw)
    y0 = min(max(0.0, cy - bh / 2), h - bh)
    return int(x0), int(y0), int(x0 + bw), int(y0 + bh)


def chase_points(c: Dict, tracks: Dict[int, Track], pad: int, run_bls: float) -> np.ndarray:
    """Where the chase happened: the chaser and the chased around it, and anything else
    that ran during it."""
    f0, f1 = int(c["frame0"]), int(c["frame1"])
    pts = []
    for t, (f, x, y, v) in tracks.items():
        mine = t in (int(c["leader"]), int(c["follower"]))
        m = (f >= f0 - (pad if mine else 0)) & (f <= f1 + (pad if mine else 0))
        if not mine:
            m &= v >= run_bls
        if m.any():
            pts.append(np.column_stack([x[m], y[m]]))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def draw_tracks(img, fi: int, tracks: Dict[int, Track], box, k: float, body_px: float, fps: float,
                leader: int, follower: int, rule: tc.Rule = tc.OPEN, speeds: bool = False):
    """Every animal on frame ``fi``: its trail over the last moment and a ring where it is."""
    x0, y0 = box[0], box[1]
    lag = max(2, int(rule.lag_s * fps))
    r = max(6, int(0.6 * body_px * k))
    for t, (f, x, y, v) in tracks.items():
        i = fi - f[0]
        if i < 0 or i >= len(f):
            continue
        role = "chaser" if t == follower else "chased" if t == leader else ""
        fast = v[i] >= rule.run_bls
        col = ORANGE if t == follower else BLUE if t == leader else YELLOW if fast else GREY
        a = max(0, i - lag)
        pts = np.column_stack([(x[a:i + 1] - x0) * k, (y[a:i + 1] - y0) * k]).astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, BLACK, 4 if role else 3, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, col, 2 if role else 1, cv2.LINE_AA)
        p = (int(pts[-1][0]), int(pts[-1][1]))
        cv2.circle(img, p, r, BLACK, 4 if role else 3, cv2.LINE_AA)
        cv2.circle(img, p, r, col, 2 if role or fast else 1, cv2.LINE_AA)
        label = role
        if speeds and (fast or role):
            label = (label + " " if label else "") + f"{v[i]:.1f}"
        if label:
            text(img, label, p[0] + r + 3, p[1] - r // 2, 0.45, col)


def speed_strip(width: int, height: int, first: int, last: int, series, cursor: Optional[int] = None,
                span: Optional[Tuple[int, int]] = None, run_bls: float = tc.OPEN.run_bls,
                top: Optional[float] = None) -> np.ndarray:
    """Speed against time as a picture ``width`` x ``height``: frames ``first`` to
    ``last`` along x, body lengths a second up y. ``series``: (frames, speeds, colour,
    name) per animal; ``cursor``: the frame on show; ``span``: the bout, shaded; the
    dashed line is the running threshold."""
    img = np.full((height, width, 3), 28, np.uint8)
    left, bottom, head = 44, height - 16, 8
    vmax = top or max([run_bls * 1.6] + [float(np.max(v)) for _, v, _, _ in series if len(v)])
    vmax = float(np.ceil(vmax / 5.0) * 5.0)

    def X(f):
        return left + int(round((f - first) / max(1, last - first) * (width - left - 8)))

    def Y(v):
        return bottom - int(round(min(v, vmax) / vmax * (bottom - head)))

    if span:
        cv2.rectangle(img, (X(span[0]), head), (X(span[1]), bottom), (48, 48, 48), -1)
    for v in np.arange(0, vmax + 0.1, 5.0):
        cv2.line(img, (left, Y(v)), (width - 8, Y(v)), (60, 60, 60), 1)
        cv2.putText(img, f"{v:g}", (left - 30, Y(v) + 4), FONT, 0.38, GREY, 1, cv2.LINE_AA)
    for x in range(left, width - 8, 12):                       # the running threshold, dashed
        cv2.line(img, (x, Y(run_bls)), (min(x + 6, width - 8), Y(run_bls)), GREY, 1)
    for f, v, col, name in series:
        m = (np.asarray(f) >= first) & (np.asarray(f) <= last)
        if m.sum() > 1:
            pts = np.array([[X(a), Y(b)] for a, b in zip(np.asarray(f)[m], np.asarray(v)[m])], np.int32)
            cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
    x = width - 10
    for f, v, col, name in reversed(series):
        (tw, _), _ = cv2.getTextSize(name, FONT, 0.42, 1)
        x -= tw + 12
        cv2.putText(img, name, (x, head + 12), FONT, 0.42, col, 1, cv2.LINE_AA)
    cv2.putText(img, "speed, body lengths a second", (left + 4, head + 12), FONT, 0.42, GREY, 1, cv2.LINE_AA)
    if cursor is not None:
        cv2.line(img, (X(cursor), head), (X(cursor), bottom), WHITE, 1)
    return img


def label_of(c: Dict) -> str:
    """Where and when: the windows table's own columns (trial, night, ...) when it has
    them, else the video's name."""
    own = [f"{k} {c[k]}" for k in ("trial", "night", "hour", "camera", "zone") if str(c.get(k, "")).strip()]
    where = ", ".join(own) if own else os.path.splitext(os.path.basename(str(c.get("video", ""))))[0]
    return f"{where}  {hms(float(c['frame0']) / max(float(c.get('_fps', 15.0)), 1e-6))}"


def clip(c: Dict, tracks: Dict[int, Track], body_px: float, fps: float, size: Tuple[int, int] = (960, 720),
         pad_s: float = 2.0, rule: tc.Rule = tc.OPEN) -> Iterator[Tuple[np.ndarray, int]]:
    """The frames of one chase's clip, ``pad_s`` before to ``pad_s`` after, cut around
    the animals, with the tracks drawn: (image, video frame number)."""
    f0, f1 = int(c["frame0"]), int(c["frame1"])
    pad = int(round(pad_s * fps))
    box = None
    leader, follower = int(c["leader"]), int(c["follower"])
    for fi, img in _frames(c["video"], f0 - pad, f1 - f0 + 1 + 2 * pad):
        if box is None:
            h, w = img.shape[:2]
            box = crop_box(chase_points(c, tracks, pad, rule.run_bls), body_px, w, h, size[0] / size[1])
            k = size[0] / (box[2] - box[0])
        out = cv2.resize(img[box[1]:box[3], box[0]:box[2]], size, interpolation=cv2.INTER_LINEAR)
        draw_tracks(out, fi, tracks, box, k, body_px, fps, leader, follower, rule)
        yield out, fi


def caption(img, c: Dict, fi: int, number: int, total: int, fps: float, pad_s: float = 2.0, small: bool = False):
    """What a clip's frame says about its chase (in place). ``small``: a tile -- the
    number, the length and the speed only."""
    f0, f1 = int(c["frame0"]), int(c["frame1"])
    pad = int(round(pad_s * fps))
    h, w = img.shape[:2]
    n = f1 - f0 + 1 + 2 * pad
    on = f0 <= fi <= f1
    if on:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), ORANGE, 3 if small else 6)
    if small:
        text(img, f"#{number}", 8, 22, 0.6, WHITE, True)
        text(img, f"{float(c['path_bl']):.0f} BL at {float(c['speed_bls']):.1f}/s", 8, h - 12, 0.5)
    else:
        text(img, f"chase {number} ({number + 1} of {total})", 12, 28, 0.7, WHITE, True)
        text(img, label_of(c), 12, 54, 0.55)
        text(img, "CHASE" if on else "before" if fi < f0 else "after", w - 110, 30, 0.7, ORANGE if on else GREY, on)
        text(img, f"trail followed {float(c['path_bl']):.0f} body lengths at {float(c['speed_bls']):.1f} a second "
                  f"(fastest {float(c['vmax_bls']):.1f}); {float(c['span_s']):.1f} s", 12, h - 38, 0.52)
        text(img, "orange: chaser   blue: chased   yellow: another running   grey: slow", 12, h - 14, 0.48, GREY)
    cv2.rectangle(img, (int(w * pad / n), h - 4), (int(w * (pad + f1 - f0) / n), h - 1), ORANGE, -1)
    cv2.rectangle(img, (0, h - 4), (int(w * (fi - (f0 - pad) + 1) / n), h - 3), WHITE, -1)


# ---------------------------------------------------------------- the reel and the tiles
def _chases(folder_or_csv: str) -> Tuple[List[Dict], str]:
    path = folder_or_csv if folder_or_csv.lower().endswith(".csv") else os.path.join(folder_or_csv, "chases.csv")
    folder = os.path.dirname(os.path.abspath(path))
    rows = read_rows(path)
    win = {r["window"]: r for r in read_rows(os.path.join(folder, "windows.csv"))}
    for i, r in enumerate(rows):
        w = win.get(r.get("window", ""), {})
        r["_id"] = i
        r["_body"] = float(w.get("body_px") or 0)
        r["_scene"] = w.get("scene") or "open"
    return rows, folder


def render(chases: str, out_dir: Optional[str] = None, pad_s: float = 2.0, grid: Tuple[int, int] = (4, 3),
           limit: Optional[int] = None, body_px: Optional[float] = None, reel: bool = True, tiles: bool = True,
           speed: bool = False, log=print, preview=None) -> Dict[str, str]:
    """The reel and the tiles of a ``motion-chases`` folder (or its ``chases.csv``).
    ``limit``: the first so many chases only. ``preview``: a fnt.live_preview
    window shown the film as it is made. Returns the files written."""
    from . import motion_particles as mp

    rows, folder = _chases(chases)
    out_dir = out_dir or folder
    os.makedirs(out_dir, exist_ok=True)
    rows = [r for r in rows if r.get("tracks_csv") and os.path.exists(r["tracks_csv"])]
    if limit:
        rows = rows[:int(limit)]
    if not rows:
        log("no chases with tracks to show (run motion-chases without --no-tracks)")
        return {}
    fps_of: Dict[str, float] = {}
    cache: Tuple[str, Dict[int, Track]] = ("", {})
    cols, nrow = grid
    tw, th = 1920 // cols - 1920 // cols % 2, 0
    th = int(tw * 3 / 4) - int(tw * 3 / 4) % 2
    paths = {}
    fps0 = fps_of.setdefault(rows[0]["video"], mp.video_fps(rows[0]["video"]))
    W_reel = Writer(os.path.join(out_dir, "chase_reel.mp4"), 960, 720 + (STRIP if speed else 0), fps0) if reel else None
    W_tile = Writer(os.path.join(out_dir, "chase_tiles.mp4"), tw * cols, th * nrow, fps0) if tiles else None
    page: List[List[bytes]] = []

    def flush():
        if not page or W_tile is None:
            return
        n = max(len(p) for p in page)
        for i in range(n):
            canvas = np.zeros((th * nrow, tw * cols, 3), np.uint8)
            for j, p in enumerate(page):
                tile = cv2.imdecode(np.frombuffer(p[i % len(p)], np.uint8), cv2.IMREAD_COLOR)
                canvas[(j // cols) * th:(j // cols + 1) * th, (j % cols) * tw:(j % cols + 1) * tw] = tile
            W_tile.write(canvas)
        page.clear()

    for i, c in enumerate(rows):
        fps = fps_of.setdefault(c["video"], mp.video_fps(c["video"]))
        c["_fps"] = fps
        if cache[0] != c["tracks_csv"]:
            cache = (c["tracks_csv"], load_tracks(c["tracks_csv"]))
        body = float(body_px or c["_body"] or 40.0)
        rule = tc.BOX if c["_scene"] == "box" else tc.OPEN
        tile: List[bytes] = []
        if preview is not None:
            preview.status(f"Chase {i + 1} of {len(rows)}", [os.path.basename(str(c["video"]))])
            preview.progress(i, len(rows), "chases")
        for img, fi in clip(c, cache[1], body, fps, (960, 720), pad_s, rule):
            if preview is not None and preview.due():
                preview.show(img)
            if W_tile is not None:
                small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
                caption(small, c, fi, c["_id"], len(rows), fps, pad_s, small=True)
                tile.append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
            if W_reel is not None:
                caption(img, c, fi, c["_id"], len(rows), fps, pad_s)
                if not speed:
                    W_reel.write(img)
                    continue
                f0, f1, pad = int(c["frame0"]), int(c["frame1"]), int(round(pad_s * fps))
                series = [(cache[1][t][0], cache[1][t][3], col, name)
                          for t, col, name in ((int(c["follower"]), ORANGE, "chaser"), (int(c["leader"]), BLUE, "chased"))
                          if t in cache[1]]
                W_reel.write(np.vstack([img, speed_strip(960, STRIP, f0 - pad, f1 + pad, series, fi, (f0, f1),
                                                         rule.run_bls)]))
        if tile:
            page.append(tile)
        if len(page) == cols * nrow:
            flush()
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            log(f"clips: {i + 1}/{len(rows)}")
    flush()
    for key, W in (("reel", W_reel), ("tiles", W_tile)):
        if W is not None:
            W.close()
            paths[key] = W.path
    return paths


# ---------------------------------------------------------------- how a chase was found
def explain(video: str, frame0: int, frame1: int, writer_or_path, body_px: float, roi=None,
            exclude: Sequence[Sequence[float]] = (), scene: str = "open", pad_s: float = 2.0,
            panel: Tuple[int, int] = (720, 540), title: str = "", fps: Optional[float] = None) -> int:
    """Four panels on one stretch of video (``frame0`` to ``frame1``, with ``pad_s``
    either side), tracked afresh so each step can be shown. ``writer_or_path``: a
    :class:`Writer` to add to, or a file to write. Returns the frames written."""
    from . import motion_particles as mp

    fps = fps or mp.video_fps(video)
    P = mp.Params(fps=fps, body_px=body_px)
    rule = tc.BOX if scene == "box" else tc.OPEN
    pad, warm = int(round(pad_s * fps)), int(round(3.0 * fps))
    start = max(0, int(frame0) - pad - warm)
    n = int(frame1) + pad - start + 1
    T, _ = mp.track_window(video, start, n, P, roi, exclude)
    prepared = tc.prepare(T, body_px, fps, rule) if len(T) >= 6 else {}
    tracks = from_prepared(prepared, fps, body_px)
    E = tc.episodes(prepared, body_px, fps, rule) if prepared else []
    E = [e for e in E if e["f1"] >= frame0 - pad and e["f0"] <= frame1 + pad]
    found = (tc.box_chases if scene == "box" else tc.chases)(T, body_px, fps, rule, prepared) if prepared else []
    found = [c for c in found if c["frame1"] >= frame0 and c["frame0"] <= frame1]
    top = max(E, key=lambda e: e["path"]) if E else None
    leader = found[0]["leader"] if found else top["leader"] if top else -1
    follower = found[0]["follower"] if found else top["follower"] if top else -1
    pw, ph = panel
    own = isinstance(writer_or_path, str)
    W = Writer(writer_or_path, 2 * pw, 2 * ph, fps) if own else writer_or_path
    state = dict(box=None, k=1.0, path=0.0, prev=[], n=0)
    c0 = dict(frame0=frame0, frame1=frame1, leader=leader, follower=follower)

    def on_frame(fi, img, det, crops, eng, trk):
        g = eng.prepare(img)
        state["prev"].append(g)
        state["prev"] = state["prev"][-(P.lag + 1):]
        if fi < frame0 - pad:
            return
        h, w = img.shape[:2]
        if state["box"] is None:
            state["box"] = crop_box(chase_points(c0, tracks, pad, rule.run_bls), body_px, w, h, pw / ph)
            state["k"] = pw / (state["box"][2] - state["box"][0])
        box, k = state["box"], state["k"]

        def cut(full):
            return cv2.resize(full[box[1]:box[3], box[0]:box[2]], (pw, ph), interpolation=cv2.INTER_LINEAR)

        # 1. the video
        a = cut(img)
        text(a, "1. The video", 10, 26, 0.65, WHITE, True)
        if title:
            text(a, title, 10, 50, 0.5)
        # 2. differs from the background (blue), and of that what has just changed (orange)
        d = cv2.absdiff(g, eng.bg) > P.fg_thr
        if eng.keep is not None:
            d &= eng.keep > 0
        ch = d & (cv2.absdiff(g, state["prev"][0]) > P.mot_thr)
        shade = (cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) * 0.35).astype(np.uint8)
        shade[d] = BLUE
        shade[ch] = ORANGE
        bx0, by0, bx1, by1 = eng.box
        full = np.zeros((h, w, 3), np.uint8)
        full[by0:by1, bx0:bx1] = cv2.resize(shade, (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_NEAREST)
        b = cut(full)
        rows = eng.to_frame(det) if len(det) else np.zeros((0, 12))
        for r in rows:
            cv2.ellipse(b, (int((r[0] - box[0]) * k), int((r[1] - box[1]) * k)),
                        (max(2, int(r[3] * k / 2) + 3), max(2, int(r[4] * k / 2) + 3)), float(np.degrees(r[5])),
                        0, 360, WHITE, 1, cv2.LINE_AA)
        text(b, "2. What is not background, and has just moved", 10, 26, 0.65, WHITE, True)
        text(b, "blue: differs from the last minute's background", 10, ph - 54, 0.48, BLUE)
        text(b, "orange: has changed in the last 0.13 s", 10, ph - 34, 0.48, ORANGE)
        text(b, "white outline: a patch kept as a particle (an animal's size, part of it moving)", 10, ph - 14, 0.45)
        # 3. particles linked into tracks
        c = cut(img)
        draw_tracks(c, fi, tracks, box, k, body_px, fps, -1, -1, rule, speeds=True)
        text(c, "3. Particles linked into tracks", 10, 26, 0.65, WHITE, True)
        text(c, f"numbers: speed, body lengths a second; yellow: running (over {rule.run_bls:g})", 10, ph - 14, 0.48)
        # 4. the rule
        e_ = cut(img)
        lag, min_lag = int(rule.lag_s * fps), tc._n(rule.min_lag_s, fps)
        now = [e for e in E if e["f0"] <= fi <= e["f1"]]
        pairs = {(e["leader"], e["follower"]) for e in E} or ({(leader, follower)} if leader >= 0 else set())
        band = e_.copy()
        for lead, _ in pairs:
            if lead not in tracks:
                continue
            f, x, y, v = tracks[lead]
            i0, i1 = fi - lag - f[0], fi - min_lag - f[0]
            i0, i1 = max(0, i0), min(len(f) - 1, i1)
            if i1 > i0:
                pts = np.column_stack([(x[i0:i1 + 1] - box[0]) * k, (y[i0:i1 + 1] - box[1]) * k]).astype(np.int32)
                run = v[i0:i1 + 1] >= rule.run_bls
                for j in range(len(pts) - 1):
                    if run[j] and run[j + 1]:
                        cv2.line(band, tuple(pts[j]), tuple(pts[j + 1]), BLUE,
                                 max(2, int(2 * rule.trail_bl * body_px * k)), cv2.LINE_AA)
        e_ = cv2.addWeighted(band, 0.45, e_, 0.55, 0)
        draw_tracks(e_, fi, tracks, box, k, body_px, fps, leader, follower, rule)
        for e in now:
            f, x, y, v = tracks[e["follower"]]
            i = fi - f[0]
            if 0 <= i < len(f):
                state["path"] += v[i] / fps
                p = (int((x[i] - box[0]) * k), int((y[i] - box[1]) * k))
                cv2.circle(e_, p, max(4, int(0.3 * body_px * k)), ORANGE, -1, cv2.LINE_AA)
        text(e_, "4. The rule: running the trail another has just run", 10, 26, 0.65, WHITE, True)
        if scene == "box":
            text(e_, "in a box: two run at once and both leave together", 10, 50, 0.5)
        else:
            text(e_, f"blue band: where the leader ran in the last {rule.lag_s:g} s", 10, 50, 0.5, BLUE)
        if now:
            text(e_, "ON THE TRAIL", pw - 190, 26, 0.7, ORANGE, True)
        need = rule.min_path_bl
        done = state["path"] >= need
        text(e_, f"trail followed so far: {state['path']:.1f} body lengths (a chase needs {need:g})", 10, ph - 34,
             0.5, ORANGE if done else WHITE)
        counted = any(q["frame0"] <= fi for q in found)
        text(e_, "counted as a chase" if (found and done and counted) else
             ("not a chase" if fi > frame1 and not found else ""), 10, ph - 12, 0.6, ORANGE if found else GREY, True)
        if done and found and found[0]["frame0"] <= fi <= found[0]["frame1"]:
            cv2.rectangle(e_, (0, 0), (pw - 1, ph - 1), ORANGE, 5)
        W.write(np.vstack([np.hstack([a, b]), np.hstack([c, e_])]))
        state["n"] += 1

    mp.track_window(video, start, n, P, roi, exclude, on_frame=on_frame)
    if own:
        W.close()
    return state["n"]


def explain_chases(chases: str, out_dir: Optional[str] = None, count: int = 3, which: Sequence[int] = (),
                   roi=None, exclude: Sequence[Sequence[float]] = (), body_px: Optional[float] = None,
                   pad_s: float = 2.0, log=print) -> Optional[str]:
    """``chase_explained.mp4``: a few chases of a ``motion-chases`` folder in four
    panels. ``which``: chase numbers; else ``count`` spread over the table, longest
    trails first among them."""
    from . import motion_particles as mp

    rows, folder = _chases(chases)
    if not rows:
        return None
    if which:
        pick = [rows[i] for i in which if 0 <= i < len(rows)]
        if len(pick) < len(which):
            log(f"no chase {', '.join(str(i) for i in which if not 0 <= i < len(rows))}: "
                f"the table has 0 to {len(rows) - 1}")
    else:
        pick = sorted(rows, key=lambda r: -float(r["path_bl"]))[::max(1, len(rows) // max(count, 1))][:count]
    out = os.path.join(out_dir or folder, "chase_explained.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    W = None
    for i, c in enumerate(pick):
        fps = mp.video_fps(c["video"])
        c["_fps"] = fps
        if W is None:
            W = Writer(out, 1440, 1080, fps)
        body = float(body_px or c["_body"] or 40.0)
        explain(c["video"], int(c["frame0"]), int(c["frame1"]), W, body, tc.roi_for(roi, c["video"]), exclude,
                c["_scene"], pad_s, title=f"chase {c['_id']}: {label_of(c)}", fps=fps)
        log(f"explained: {i + 1}/{len(pick)}")
    if W is None:
        return None
    W.close()
    return out
