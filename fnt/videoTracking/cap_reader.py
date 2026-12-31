"""Which animal is it, from the mark it wears: an ID written on a head cap, or a pattern bleached into its back.

Nobody labels anything. A UWB tag at rest cannot say who is who in a pile, but at many moments of a trial the tags put
exactly one animal in a box and everyone else well away from it. The camera's picture at such a moment shows a known
animal. ``learn-caps`` collects those pictures, trains a small network on them and tests it on days it has not seen;
``read-caps`` then reads the marks of tracked animals.

A mark is seen from above, turned any way, often blurred or tilted out of sight. The reader therefore gives a chance to
every name, and what it says counts only as far as it was right about pictures of other days (:func:`calibrate`): a
picture without a legible mark says close to nothing. Animals whose names start with M or F also get a sex, which is
often legible when the number is not.

    python -m fnt.videoTracking.mask_tracker_cli learn-caps --config caps.json
    python -m fnt.videoTracking.mask_tracker_cli read-caps --reader <out folder> <_MaskTracker folders, or folders of them>

``caps.json`` (a ``ledger.json`` with ``model`` added will do)::

    {"uwb": "<FNT UWB CSV, or uwb_reads.npz>",  "zones": "<CSV: zone_name, x, y (box corners, metres)>",
     "videos": {"Z1": ["<video, or a pattern such as .../RZ1_Cam1/*_processed.mp4>", ...], ...},
     "model": "<Mask Tracker model folder>",     finds the animal in the picture
     "out": "<folder>",
     "offset_s": 120.1,                          camera clock minus UWB clock; or "calibration", name-chases' file
     "gone": {"F9476": "2026-02-16 10:32"},      animals that left the trial, or whose tag stopped
     "video_starts": {"<video name>": "2026-02-09 00:00:00"}}          only if the file names don't tell

``learn-caps`` writes into ``out``: ``reader.pt`` and ``reader.json`` (the reader), ``pictures/`` and ``pictures.csv``
(what it learned from; used again if they are there), ``test.csv`` (each picture of the days held back, with the name
given) and ``check_these.jpg`` (pictures where the reader is sure of another name than the tag's: a wrong reading, or
tags mixed up).

``read-caps`` writes into each _MaskTracker folder ``cap_reads.csv`` (one row per picture) and ``cap_evidence.csv``:
one row per stretch of a track in which the animal touched no other, with the evidence for every name in nats
(``ev_<name>``, 0 for the best), the best name, its margin over the next, and the same for the sex.
"""
from __future__ import annotations

import glob
import json
import os
import queue
import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from .uwb_names import Reads, cache_reads, load_reads, offset_at

# one animal alone in a box, by the tags
DEEP_M = 0.05              # it is this far inside the walls
FAR_M = 0.50               # everybody else is this far outside them
AROUND_S = 5               # for this long before and after
EVERY_S = 5                # moments this far apart
PER = 70                   # pictures of an animal per box and day
# the picture
CONF, CLEAR = 0.25, 0.60   # the model sees one animal at CONF, and it is at least this sure of it
CROP = 2.1                 # side of the picture, in animal lengths (the longer side of its box, middle value)
SIDE = 256                 # pixels the network sees
LONELY = 0.6               # share of the moments that must show exactly one animal, or the clocks are off
# learning
EPOCHS = 22
TRAIN_SHARE = 0.6          # of the days, for the test
WRONG = 0.01               # chance that a picture misleads however sure the reader is
SURE = 0.9
BACKBONE = "yolo11s-seg"   # its first ten layers


# ------------------------------------------------------------------ the moments
def alone_seconds(U: Reads, boxes: Dict[str, Tuple[float, float, float, float]]) -> pd.DataFrame:
    """UWB seconds (box, second, animal) in which the tags put one animal alone in a box, everyone else far off."""
    A = len(U.names)
    n = int(max((d[0][-1] for d in U.d if len(d[0])), default=0)) + 30
    X = np.full((A, n), np.nan, np.float32)
    Y = X.copy()
    away = np.zeros((A, n), bool)                            # has left the trial
    for i, (s, x, y) in enumerate(U.d):
        g = pd.DataFrame({"s": np.floor(s).astype(np.int64), "x": x, "y": y})
        g = g[g.s >= 0].groupby("s").median()
        for M, v in ((X, g.x), (Y, g.y)):
            M[i, g.index] = v
            M[i] = pd.Series(M[i]).rolling(15, center=True, min_periods=4).median()
        if i in U.gone:
            k = max(int(U.gone[i]), 0)
            away[i, k:] = True
            X[i, k:] = Y[i, k:] = np.nan
    known = (~np.isnan(X) | away).all(0)
    out = []
    for name, (x0, x1, y0, y1) in boxes.items():
        inside = (X > x0 + DEEP_M) & (X < x1 - DEEP_M) & (Y > y0 + DEEP_M) & (Y < y1 - DEEP_M)
        d = np.hypot(np.maximum(np.maximum(x0 - X, X - x1), 0), np.maximum(np.maximum(y0 - Y, Y - y1), 0))
        far = (np.nan_to_num(d, nan=9.0) > FAR_M) | away
        ok = known & (inside.sum(0) == 1) & ((inside | far).all(0))
        ok = pd.Series(ok.astype(float)).rolling(2 * AROUND_S + 1, center=True).min().fillna(0).to_numpy() > 0
        t = np.flatnonzero(ok)
        t = t[t % EVERY_S == 0]
        out.append(pd.DataFrame({"box": name, "second": t, "animal": np.array(U.names, object)[inside[:, t].argmax(0)]}))
    M = pd.concat(out, ignore_index=True)
    return M


def in_videos(M: pd.DataFrame, starts: Dict[str, List[Tuple[float, str]]], offset: Callable[[float], float]) -> pd.DataFrame:
    """``M`` with the video each moment is in and the seconds ``into`` it. ``starts``: box -> [(first frame, clock second; path)]."""
    out = []
    for box, g in M.groupby("box"):
        v = sorted(starts.get(box, []))
        if not v:
            continue
        cam = g.second.to_numpy(float) + np.array([offset(s) for s in g.second])
        j = np.searchsorted([a for a, _ in v], cam) - 1
        into = cam - np.array([a for a, _ in v])[np.maximum(j, 0)]
        k = (j >= 0) & (into > 1)
        out.append(g[k].assign(video=[v[q][1] for q in j[k]], into=into[k], day=(cam[k] // 86400).astype(int)))
    return pd.concat(out, ignore_index=True) if out else M.iloc[:0].assign(video="", into=0.0, day=0)


def spread(M: pd.DataFrame, per: int = PER, seed: int = 1) -> pd.DataFrame:
    """At most ``per`` moments of each animal per box and day, drawn at random."""
    return M.sample(frac=1, random_state=seed).groupby(["box", "animal", "day"]).head(per).sort_values(["video", "into"], ignore_index=True)


# ------------------------------------------------------------------ the pictures
def frames_at(jobs: Dict[str, Sequence[Tuple[object, float]]], workers: int = 4, by_second: bool = True):
    """Frames out of many videos: ``jobs`` is path -> [(key, second or frame)] in order. Yields (key, frame or None)."""
    todo, done = queue.Queue(), queue.Queue(maxsize=24)
    for v in jobs:
        todo.put(v)
    stop = threading.Event()
    n = max(1, min(workers, len(jobs)))

    def put(item):
        while not stop.is_set():
            try:
                return done.put(item, timeout=.5)
            except queue.Full:
                pass

    def work():
        try:
            while not stop.is_set():
                try:
                    v = todo.get_nowait()
                except queue.Empty:
                    break
                c = cv2.VideoCapture(v)
                if not c.isOpened():
                    raise OSError(f"cannot open {v}")
                fps = c.get(cv2.CAP_PROP_FPS) or 30.0
                for key, at in jobs[v]:
                    c.set(cv2.CAP_PROP_POS_FRAMES, int(at * fps) if by_second else int(at))
                    ok, im = c.read()
                    put((key, im if ok else None))
                c.release()
        except Exception as e:                               # shown where the frames are used
            put(e)
        put(None)
    for _ in range(n):
        threading.Thread(target=work, daemon=True).start()
    try:
        while n:
            item = done.get()
            if item is None:
                n -= 1
            elif isinstance(item, Exception):
                raise item
            else:
                yield item
    finally:
        stop.set()


def crop(frame: np.ndarray, x: float, y: float, side: int) -> np.ndarray:
    """The grey square of ``side`` pixels around (x, y); past the frame's edge the edge is repeated."""
    h = side // 2
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x, y = int(np.clip(x, 0, g.shape[1] - 1)), int(np.clip(y, 0, g.shape[0] - 1))
    p = g[max(y - h, 0):y + h, max(x - h, 0):x + h]
    return cv2.copyMakeBorder(p, max(h - y, 0), max(y + h - g.shape[0], 0), max(h - x, 0), max(x + h - g.shape[1], 0),
                              cv2.BORDER_REPLICATE)


def shrink(p: np.ndarray) -> np.ndarray:
    return cv2.resize(p, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def look(infer, video: str, frame: np.ndarray) -> Tuple[int, Optional[np.ndarray], float]:
    """(animals seen, the box of the one if there is one, how sure the model is of it)."""
    infer.use_source(video)
    d = infer.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), CONF)
    k = len(d["scores"])
    return k, (np.asarray(d["boxes"], float)[0] if k == 1 else None), (float(d["scores"][0]) if k == 1 else 0.0)


def _sheet(pics: List[Tuple[str, np.ndarray]], cols: int = 8, px: int = 160) -> np.ndarray:
    rows = []
    t = [cv2.putText(cv2.cvtColor(cv2.resize(p, (px, px)), cv2.COLOR_GRAY2BGR), s, (4, 16), 0, .45, (0, 255, 255), 1, cv2.LINE_AA)
         for s, p in pics]
    t += [np.zeros((px, px, 3), np.uint8)] * (-len(t) % cols)
    for i in range(0, len(t), cols):
        rows.append(np.hstack(t[i:i + cols]))
    return np.vstack(rows)


def check_clock(M: pd.DataFrame, infer, offset: Callable[[float], float], starts, log: Callable, n: int = 120) -> None:
    """The tags say one animal is there: the camera must mostly show one. Stops a run whose clocks don't agree."""
    def share(Q):
        q = Q.sample(min(n, len(Q)), random_state=3).sort_values(["video", "into"])
        jobs = {v: [(v, s) for s in g.into] for v, g in q.groupby("video")}
        k = [look(infer, v, im)[0] for v, im in frames_at(jobs) if im is not None]
        return (np.mean(np.array(k) == 1) if k else 0.0), len(k)
    one, k = share(M)
    log(f"clock check: one animal in view at {one:.0%} of {k} moments when the tags put one there")
    if one >= LONELY:
        return
    back = in_videos(M[["box", "second", "animal"]], starts, lambda s: -offset(s))
    other = share(back)[0] if len(back) else 0.0
    raise ValueError(f"the tags put one animal alone in a box, but the camera shows exactly one at only {one:.0%} of those moments "
                     f"(it should be most). " + (f"With the offset turned round it is {other:.0%}: offset_s must be camera clock minus "
                                                 "UWB clock." if other > max(one + .2, LONELY) else
                                                 "The clock offset, the zones or the model does not fit these videos."))


def collect(M: pd.DataFrame, infer, out: str, side: int = 0, log: Callable = print, preview=None) -> Tuple[pd.DataFrame, int]:
    """The pictures of the moments ``M`` into ``out``/pictures and pictures.csv. ``side`` 0: from the animals' size."""
    from .. import live_preview
    pv = preview or live_preview.NoPreview()
    os.makedirs(os.path.join(out, "pictures"), exist_ok=True)
    rows, last, held, seen = [], [], [], {0: 0, 1: 0, 2: 0, "unread": 0}
    jobs = {v: [(i, s) for i, s in zip(g.index, g.into)] for v, g in M.groupby("video", sort=False)}

    def keep(i, im, b):
        r = M.loc[i]
        p = crop(im, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, side)
        name = f"{r.box}_{r.animal}_{int(r.second)}.jpg".replace(" ", "_")
        cv2.imwrite(os.path.join(out, "pictures", name), p, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append((name, r.box, r.animal, int(r.day), int(r.second), r.video))
        last.append((r.animal, p))
        del last[:-32]
    for k, (i, im) in enumerate(frames_at(jobs)):
        if im is None:
            seen["unread"] += 1
            continue
        n, b, p = look(infer, M.at[i, "video"], im)
        seen[min(n, 2)] += 1
        if n == 1 and p >= CLEAR:
            if side:
                keep(i, im, b)
            else:                                            # the first ones tell how big these animals are
                held.append((i, im, b))
                if len(held) == 40:
                    side = _side(held)
                    for h in held:
                        keep(*h)
                    held = []
        if last and pv.due():
            pv.show(_sheet(last))
        pv.progress(k + 1, len(M), f"{len(rows)} pictures")
        if (k + 1) % 500 == 0:
            log(f"{k + 1} of {len(M)} moments, {len(rows)} pictures")
    if held:
        side = _side(held)
        for h in held:
            keep(*h)
    log(f"{len(rows)} pictures of {len(M)} moments (nobody seen {seen[0]}, one {seen[1]}, more {seen[2]}, not readable {seen['unread']})")
    D = pd.DataFrame(rows, columns=["file", "box", "animal", "day", "second", "video"]).sort_values(["second", "box"], ignore_index=True)
    return D, side


def _side(held) -> int:
    return int(round(CROP * np.median([max(b[2] - b[0], b[3] - b[1]) for _, _, b in held]) / 2)) * 2


# ------------------------------------------------------------------ the network
def make_net(k: int, weights: Optional[str] = None):
    """Backbone, the strongest answer anywhere in the picture, one number per name. ``weights``: a pretrained YOLO file."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from ultralytics import YOLO

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            m = YOLO(weights or BACKBONE + ".yaml").model.model
            self.b = nn.Sequential(*[m[i] for i in range(10)])
            self.h = nn.Linear(512, k)
            for p in self.parameters():
                p.requires_grad_(True)

        def forward(self, x):
            return self.h(F.dropout(self.b(x).amax((2, 3)), .3, self.training))
    torch.manual_seed(0)
    return Net()


def _batch(X, i, dev):
    return (X[i].to(dev).float() / 255)[:, None].expand(-1, 3, -1, -1)


def _vary(x):
    """Turned any way, a little larger, smaller, moved, lighter, darker. Never mirrored: the marks can be writing."""
    import torch
    import torch.nn.functional as F
    n, dev = len(x), x.device
    r = lambda *s: torch.rand(*s, device=dev) - .5           # noqa: E731
    a, z, t = 2 * np.pi * r(n), 1 + .2 * r(n), .12 * r(n, 2)
    M = torch.stack([torch.stack([a.cos() * z, -a.sin() * z, t[:, 0]], 1), torch.stack([a.sin() * z, a.cos() * z, t[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(M, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    return ((x - .4) * (1 + .5 * r(n, 1, 1, 1)) + .4 + .2 * r(n, 1, 1, 1)).clamp(0, 1)


def even_weights(D: pd.DataFrame) -> np.ndarray:
    """Sampling weights that give each animal the same share of every box's pictures, so the box does not tell the name."""
    g = D.groupby(["box", "animal"]).file.transform("size").to_numpy(float)
    w = 1 / np.maximum(g, 25) * (D.groupby("box").animal.transform("nunique").to_numpy() > 1)
    if not w.sum():
        w = 1 / g
    return w / w.sum()


def fit(X, y: np.ndarray, w: np.ndarray, k: int, device: str, epochs: int = EPOCHS, weights: Optional[str] = None,
        tick: Optional[Callable] = None):
    """A network trained on pictures ``X`` (uint8 tensor, n x SIDE x SIDE) named ``y``."""
    import torch
    import torch.nn.functional as F
    net, rng, yt = make_net(k, weights).to(device), np.random.default_rng(0), torch.tensor(y)
    opt = torch.optim.AdamW([{"params": net.b.parameters(), "lr": 3e-4}, {"params": net.h.parameters(), "lr": 3e-3}], weight_decay=.02)
    steps = max(epochs * len(y) // 32, 4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-4, 3e-3], total_steps=steps)
    net.train()
    for s in range(steps):
        i = rng.choice(len(y), 32, p=w)
        loss = F.cross_entropy(net(_vary(_batch(X, i, device))), yt[i].to(device), label_smoothing=.03)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if tick and s % 20 == 0:
            tick(s, steps, float(loss.detach()))
    return net.eval()


def chances(net, X, device: str) -> np.ndarray:
    """The network's raw chances [n, names]: the mean over four turns of each picture."""
    import torch
    out = []
    with torch.no_grad():
        for j in range(0, len(X), 64):
            x = _batch(X, slice(j, j + 64), device)
            out.append(sum(net(torch.rot90(x, r, (2, 3))).softmax(1) for r in range(4)).cpu().numpy() / 4)
    return np.concatenate(out) if out else np.zeros((0, net.h.out_features))


# ------------------------------------------------------------------ what a reading is worth
def nats(P: np.ndarray, temper: float) -> np.ndarray:
    """Evidence of single pictures: log chances, held back as far as the test found them too sure."""
    q = np.maximum(P, 1e-9) ** temper
    q /= q.sum(1, keepdims=True)
    return np.log((1 - WRONG) * q + WRONG / P.shape[1])


def together(L: np.ndarray, again: float) -> np.ndarray:
    """Evidence of several pictures of one animal. They are no independent looks, so n of them count for n ** (1 - again)."""
    return L.sum(0) / len(L) ** again


def _loss(E: np.ndarray, y: np.ndarray) -> float:
    E = E - E.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(E).sum(1)) - E[np.arange(len(y)), y]))


def calibrate(P: np.ndarray, y: np.ndarray, group: np.ndarray) -> Dict[str, float]:
    """``temper`` and ``again`` that make the held-back days' readings mean what they say. ``group``: pictures of one visit."""
    T = np.arange(.2, 1.55, .05)
    temper = float(T[np.argmin([_loss(nats(P, t), y) for t in T])])
    L, G = nats(P, temper), [i for i in pd.Series(np.arange(len(y))).groupby(np.asarray(group)).apply(list) if len(i) > 1]
    again = 1.0
    if len(G) >= 20:
        yy, R = np.array([y[i[0]] for i in G]), np.arange(0, 1.01, .05)
        again = float(R[np.argmin([_loss(np.array([together(L[i], r) for i in G]), yy) for r in R])])
    return dict(temper=round(temper, 2), again=round(again, 2))


def sexes(names: Sequence[str]) -> Optional[np.ndarray]:
    """True for males, if every name is M or F and a number (and both are there)."""
    s = [str(n)[:1].upper() for n in names]
    return np.array([c == "M" for c in s]) if set(s) == {"M", "F"} and all(str(n)[1:2].isdigit() for n in names) else None


def split_days(D: pd.DataFrame) -> np.ndarray:
    """True for the pictures to train on in the test: the first days, or with fewer than three days the first hours."""
    days = np.sort(D.day.unique())
    if len(days) >= 3:
        return D.day.to_numpy() <= days[max(int(round(TRAIN_SHARE * len(days))), 1) - 1]
    s = D.second.to_numpy()
    return s <= np.quantile(s, TRAIN_SHARE)


def score(P: np.ndarray, y: np.ndarray, names: Sequence[str]) -> Dict:
    ok, p = P.argmax(1) == y, P.max(1)
    s = p >= SURE
    out = dict(pictures=len(y), right=float(ok.mean()), sure=float(s.mean()), sure_right=float(ok[s].mean()) if s.any() else None,
               per_animal={str(n): [int((y == i).sum()), round(float(ok[y == i].mean()), 3)] for i, n in enumerate(names) if (y == i).any()})
    male = sexes(names)
    if male is not None:
        m = P[:, male].sum(1)
        q = np.maximum(m, 1 - m) >= SURE
        r = (m > .5) == male[y]
        out.update(sex_right=float(r.mean()), sex_sure=float(q.mean()), sex_sure_right=float(r[q].mean()) if q.any() else None)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


# ------------------------------------------------------------------ learn
def read_config(config) -> Dict:
    """caps.json (or a dict), its paths made whole; ``videos`` becomes box -> list of files."""
    cfg, base = dict(config) if not isinstance(config, str) else None, os.getcwd()
    if cfg is None:
        with open(config, encoding="utf-8") as fh:
            cfg = json.load(fh)
        base = os.path.dirname(os.path.abspath(config))
    whole = lambda p: os.path.normpath(os.path.join(base, p))              # noqa: E731
    for k in ("uwb", "zones", "out", "calibration", "model"):
        if cfg.get(k):
            cfg[k] = whole(cfg[k])
    if cfg.get("videos"):
        vids = {}
        for z, v in cfg["videos"].items():
            v = [v] if isinstance(v, str) else v
            vids[z] = [f for p in v for f in ([whole(p)] if os.path.exists(whole(p)) else sorted(glob.glob(whole(p))))]
            if not vids[z]:
                raise FileNotFoundError(2, f"no videos for {z}", str(v))
        cfg["videos"] = vids
    elif cfg.get("cameras"):                                 # a ledger.json: the videos its folders were tracked from
        from .social_contacts import _video_of
        cfg["videos"] = {z: [_video_of(whole(d))["video"] for d in v] for z, v in cfg["cameras"].items()}
    missing = [k for k in ("uwb", "zones", "videos", "model", "out") if not cfg.get(k)]
    if missing:
        raise ValueError(f"the config lacks {', '.join(missing)}")
    if cfg.get("offset_s") is None and not cfg.get("calibration"):
        raise ValueError("give offset_s (camera clock minus UWB clock) or calibration")
    return cfg


def clock_starts(videos: Dict[str, List[str]], given: Dict[str, str], day0: pd.Timestamp) -> Dict[str, List[Tuple[float, str]]]:
    """Each video's first frame, in clock seconds since ``day0``."""
    from .mtt_exits_suggest import video_starts
    epoch, told, out = (day0 - pd.Timestamp(0)).total_seconds(), {}, {}
    for box, files in videos.items():
        out[box] = []
        for f in files:
            d, name = os.path.split(f)
            g = given.get(name) or given.get(os.path.splitext(name)[0])
            if g:
                out[box].append(((pd.Timestamp(g) - day0).total_seconds(), f))
                continue
            if d not in told:                                # a name can count on the day's earlier files: ask for the folder
                told[d] = video_starts(sorted(v for e in (".mp4", ".avi", ".mkv", ".mov") for v in glob.glob(os.path.join(glob.escape(d), "*" + e))))
            if name not in told[d]:
                raise ValueError(f"cannot tell the clock time of {name}: give it under \"video_starts\"")
            out[box].append((told[d][name] - epoch, f))
    return out


def _device(device: str) -> str:
    import torch
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"


def learn(config, device: str = "auto", epochs: int = EPOCHS, log: Callable = print, preview=None, infer=None,
          weights: Optional[str] = None) -> Dict:
    """``learn-caps``. Returns what goes into reader.json."""
    import torch
    from .. import live_preview
    pv = preview or live_preview.NoPreview()
    cfg, dev = read_config(config), _device(device)
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    table, made = os.path.join(out, "pictures.csv"), os.path.join(out, "pictures.json")
    if os.path.exists(table) and os.path.exists(made):
        D = pd.read_csv(table, dtype={"animal": str, "box": str})
        with open(made, encoding="utf-8") as fh:
            side = int(json.load(fh)["crop_px"])
        log(f"{len(D)} pictures already there ({table}); move the file away to collect them again")
    else:
        pv.status("Head caps: finding moments with one animal alone")
        npz = cfg["uwb"] if cfg["uwb"].lower().endswith(".npz") else os.path.join(out, "uwb_reads.npz")
        if npz != cfg["uwb"] and (not os.path.exists(npz) or os.path.getmtime(npz) < os.path.getmtime(cfg["uwb"])):
            part = os.path.join(out, "uwb_reads_partial.npz")
            os.replace(cache_reads(cfg["uwb"], part, log), npz)
        U, day0 = load_reads(npz, cfg.get("gone"))
        z = pd.read_csv(cfg["zones"])
        zones = {str(k): (g.x.min(), g.x.max(), g.y.min(), g.y.max()) for k, g in z.groupby("zone_name")}
        unknown = set(cfg["videos"]) - set(zones)
        if unknown:
            raise ValueError(f"videos: no such box in the zones file: {', '.join(sorted(unknown))}")
        if cfg.get("offset_s") is not None:
            offset = lambda s: float(cfg["offset_s"])        # noqa: E731
        else:
            with open(cfg["calibration"], encoding="utf-8") as fh:
                cal = json.load(fh)
            offset = lambda s: offset_at(cal, s)             # noqa: E731
        starts = clock_starts(cfg["videos"], cfg.get("video_starts") or {}, day0)
        M = in_videos(alone_seconds(U, {k: zones[k] for k in cfg["videos"]}), starts, offset)
        if not len(M):
            raise ValueError("no moment with one animal alone in a filmed box (does every tag report? give animals that left under \"gone\")")
        log(f"{len(M)} moments with one animal alone: " + ", ".join(f"{a} {n}" for a, n in M.animal.value_counts().sort_index().items()))
        if infer is None:
            from .yolo_inference import YOLOInference
            infer = YOLOInference(cfg["model"], device=device)
            infer.load_model()
        check_clock(M, infer, offset, starts, log)
        pv.status("Head caps: collecting pictures", ["the name is the tag's"])
        D, side = collect(spread(M, int(cfg.get("per") or PER)), infer, out, int(cfg.get("crop_px") or 0), log, pv)
        D.to_csv(table, index=False)
        with open(made, "w", encoding="utf-8") as fh:
            json.dump(dict(crop_px=side), fh)
    few = D.animal.value_counts()
    names = sorted(few[few >= 20].index)
    if len(names) < 2:
        raise ValueError(f"pictures of fewer than two animals ({few.to_dict()}): nothing to tell apart")
    left_out = sorted(set(D.animal) - set(names))
    if left_out:
        log(f"too few pictures to learn: {', '.join(left_out)}")
    D = D[D.animal.isin(names)].reset_index(drop=True)
    pics = []
    for f in D.file:
        p = cv2.imread(os.path.join(out, "pictures", f), 0)
        if p is None:
            raise FileNotFoundError(2, "picture listed in pictures.csv not found", os.path.join(out, "pictures", f))
        pics.append(shrink(p))
    X, y = torch.from_numpy(np.stack(pics)), D.animal.map({n: i for i, n in enumerate(names)}).to_numpy()
    if weights is None:
        from .sam2_checkpoint_manager import ensure_yolo_checkpoint
        weights = str(ensure_yolo_checkpoint(BACKBONE + ".pt"))

    def tick(what, a, b):
        def f(s, n, loss):
            pv.status(what, [f"step {s} of {n}", f"loss {loss:.3f}"])
            pv.progress(a + (b - a) * s / n, 1)
        return f
    tr = split_days(D)
    te = ~tr & np.isin(y, y[tr])
    info = dict(names=names, crop_px=side, side=SIDE, backbone=BACKBONE, pictures=int(len(D)), epochs=epochs, left_out=left_out)
    cal, test = dict(temper=.5, again=1.0), None
    if te.sum() >= 20 and len(np.unique(y[tr])) >= 2:
        if pv.on:
            pv.show(_sheet([(D.animal[i], pics[i]) for i in np.random.default_rng(0).choice(len(D), min(32, len(D)), False)]), force=True)
        log(f"test: learning from {tr.sum()} pictures, then naming {te.sum()} later ones")
        P = chances(fit(X[tr], y[tr], even_weights(D[tr]), len(names), dev, epochs, weights, tick("Head caps: test on later days", 0, .4)), X[te], dev)
        q = D[te]
        cal = calibrate(P, y[te], (q.box + "_" + q.animal + "_" + (q.second // 60).astype(str)).to_numpy())
        test = score(np.exp(nats(P, cal["temper"])), y[te], names)
        p = np.exp(nats(P, cal["temper"]))
        T = q.assign(read=np.array(names)[p.argmax(1)], chance=p.max(1).round(4))
        T.to_csv(os.path.join(out, "test.csv"), index=False)
        odd = T[(T.read != T.animal) & (T.chance >= .8)].sort_values("chance", ascending=False).head(48)
        if len(odd):
            cv2.imwrite(os.path.join(out, "check_these.jpg"), _sheet([(f"{r.animal}? {r.read}", pics[i]) for i, r in odd.iterrows()], 8, 220))
        log(describe(test))
    else:
        log("too few pictures of later times for a test: the readings are given little weight")
    net = fit(X, y, even_weights(D), len(names), dev, epochs, weights, tick("Head caps: learning from all pictures", .4, 1))
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(out, "reader.pt"))
    info.update(cal, test=test)
    with open(os.path.join(out, "reader.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    pv.progress(1, 1)
    return info


def describe(t: Dict) -> str:
    pc = lambda v: "-" if v is None else f"{v:.1%}"          # noqa: E731
    s = f"names: {pc(t['right'])} of {t['pictures']} pictures right; sure in {pc(t['sure'])}, of those {pc(t['sure_right'])} right"
    if "sex_right" in t:
        s += f"\nsex: {pc(t['sex_right'])} right; sure in {pc(t['sex_sure'])}, of those {pc(t['sex_sure_right'])} right"
    return s + "\n" + ", ".join(f"{a} {r:.0%} of {n}" for a, (n, r) in t["per_animal"].items())


# ------------------------------------------------------------------ read
class Reader:
    """A trained reader: ``evidence(pictures)`` gives nats per picture and name."""

    def __init__(self, folder: str, device: str = "auto"):
        import torch
        with open(os.path.join(folder, "reader.json"), encoding="utf-8") as fh:
            self.info = json.load(fh)
        self.names, self.crop_px = self.info["names"], int(self.info["crop_px"])
        self.temper, self.again = float(self.info["temper"]), float(self.info["again"])
        self.male, self.device = sexes(self.names), _device(device)
        self.net = make_net(len(self.names))
        self.net.load_state_dict(torch.load(os.path.join(folder, "reader.pt"), map_location="cpu", weights_only=True))
        self.net.to(self.device).eval()

    def evidence(self, pictures: Sequence[np.ndarray]) -> np.ndarray:
        import torch
        if not len(pictures):
            return np.zeros((0, len(self.names)))
        return nats(chances(self.net, torch.from_numpy(np.stack([shrink(p) for p in pictures])), self.device), self.temper)


def stretches(frame: np.ndarray, obj: np.ndarray, box: np.ndarray, side: int, gap: int) -> Tuple[np.ndarray, np.ndarray]:
    """For each detection: the number of its stretch (a track's run without touching another, or a gap over ``gap`` frames;
    -1 while touching), and whether nobody else reaches into its picture (else the mark could be the other's)."""
    n = len(frame)
    touch, clear = np.zeros(n, bool), np.ones(n, bool)
    c = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2]
    order = np.argsort(frame, kind="stable")
    cut = np.flatnonzero(np.diff(frame[order])) + 1
    for i in np.split(order, cut):
        if len(i) < 2:
            continue
        b, m = box[i], c[i]
        over = (b[:, None, 0] < b[None, :, 2]) & (b[None, :, 0] < b[:, None, 2]) & (b[:, None, 1] < b[None, :, 3]) & (b[None, :, 1] < b[:, None, 3])
        near = np.abs(m[:, None] - m[None]).max(2) < .75 * side  # half the picture and half an animal
        np.fill_diagonal(over, False)
        np.fill_diagonal(near, False)
        touch[i], clear[i] = over.any(1), ~near.any(1)
    run, k = np.full(n, -1), 0
    for o in np.unique(obj):
        i = np.flatnonzero(obj == o)
        i = i[np.argsort(frame[i], kind="stable")]
        prev = None
        for j in i:
            if touch[j]:
                prev = None
                continue
            if prev is None or frame[j] - prev > gap:
                k += 1
            run[j], prev = k - 1, frame[j]
    return run, clear


def summarize(L: np.ndarray, names: Sequence[str], again: float) -> Dict:
    """One row's worth of evidence from the readings ``L`` [pictures, names] of one animal."""
    E = together(L, again)
    E = E - E.max()
    o = np.argsort(-E)
    d = dict(pictures=len(L), animal=names[o[0]], margin=round(float(E[o[0]] - E[o[1]]), 2))
    male = sexes(names)
    if male is not None:
        m, f = np.logaddexp.reduce(E[male]) - np.log(male.sum()), np.logaddexp.reduce(E[~male]) - np.log((~male).sum())
        d.update(sex="M" if m > f else "F", sex_margin=round(float(abs(m - f)), 2))
    d.update({f"ev_{a}": round(float(v), 2) for a, v in zip(names, E)})
    return d


def read_folder(folder: str, reader: Reader, every_s: float = 2.0, log: Callable = print, preview=None) -> pd.DataFrame:
    """cap_reads.csv and cap_evidence.csv of one _MaskTracker folder."""
    from .. import live_preview
    from .social_contacts import _video_of
    from .track_store import TrackMaskReader
    pv = preview or live_preview.NoPreview()
    v = _video_of(folder)
    if not v["h5"]:
        raise FileNotFoundError(2, "no track store (*_tracks.h5; track with --save-masks)", folder)
    with TrackMaskReader(v["h5"]) as r:
        frame, obj, box = r.frame.astype(int), r.object_id.astype(int), r.bbox.astype(float)
    run, clear = stretches(frame, obj, box, reader.crop_px, int(v["fps"]))
    ok = np.flatnonzero((run >= 0) & clear)
    slot = (frame[ok] // max(int(every_s * v["fps"]), 1))
    ok = ok[~pd.Series(list(zip(run[ok], slot))).duplicated().to_numpy()] if len(ok) else ok
    at: Dict[int, List[int]] = {}
    for i in ok:
        at.setdefault(int(frame[i]), []).append(int(i))
    rows, pics, idx, last = [], [], [], []

    def flush():
        E = reader.evidence(pics)
        for i, e, p in zip(idx, E, pics):
            q = np.exp(e)
            rows.append((run[i], obj[i], frame[i], *np.round(e, 3)))
            last.append((f"{reader.names[int(q.argmax())]} {q.max():.0%}", p))
        del last[:-32], pics[:], idx[:]
    for k, (f, im) in enumerate(frames_at({v["video"]: [(f, f) for f in sorted(at)]}, 1, by_second=False)):
        if im is not None:
            for i in at[f]:
                pics.append(crop(im, (box[i, 0] + box[i, 2]) / 2, (box[i, 1] + box[i, 3]) / 2, reader.crop_px))
                idx.append(i)
        if len(pics) >= 64:
            flush()
            if pv.due():
                pv.show(_sheet(last))
        pv.progress(k + 1, len(at))
    if pics:
        flush()
    R = pd.DataFrame(rows, columns=["stretch", "object_id", "frame", *reader.names])
    R.to_csv(os.path.join(folder, "cap_reads.csv"), index=False)
    span = {s: (frame[run == s].min(), frame[run == s].max()) for s in R.stretch.unique()}
    head = ["stretch", "object_id", "frame_first", "frame_last"]
    T = pd.DataFrame([dict(stretch=s, object_id=int(g.object_id.iloc[0]), frame_first=span[s][0], frame_last=span[s][1],
                           **summarize(g[reader.names].to_numpy(), reader.names, reader.again)) for s, g in R.groupby("stretch")])
    if not len(T):
        T = pd.DataFrame(columns=[*head, "pictures", "animal", "margin"])
    T.to_csv(os.path.join(folder, "cap_evidence.csv"), index=False)
    log(f"{os.path.basename(folder)}: {len(R)} pictures, {len(T)} stretches" +
        (f", {(T.margin >= 3).mean():.0%} of them named with 3 nats or more" if len(T) else ""))
    return T


def read(items: Iterable[str], reader: str, every_s: float = 2.0, device: str = "auto", log: Callable = print, preview=None) -> int:
    """``read-caps``: every _MaskTracker folder among or under ``items``."""
    from .rest_bouts import find_folders
    F = find_folders(list(items))
    if not F:
        raise ValueError("no _MaskTracker folders there")
    R = Reader(reader, device)
    for i, d in enumerate(F):
        if preview is not None:
            preview.status(f"Reading caps, video {i + 1} of {len(F)}", [os.path.basename(d)])
        read_folder(d, R, every_s, log, preview)
    return len(F)
