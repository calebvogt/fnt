"""Who is in each chase: names for motion tracks from UWB tags.

``motion-chases`` finds chases without knowing the animals: its tracks are moving patches with numbers. When every
animal wears a UWB tag, the tags say who it was. One ping is too coarse for that (it falls a quarter of a metre from
its animal, now and then a metre), but a running animal gives many pings along its path, and only one tag's pings lie
along any one path. So nothing here asks "whose ping is nearest now"; it asks "whose pings fit this whole path".

**Clocks and floor** (:func:`calibrate`, once per trial). The cameras' clock and the UWB clock differ, by an offset
that can change between video files. Animals running alone settle it: each such track is given the tag whose pings lie
closest along it, when the next best is far worse; from those pairs come the map from the picture to the floor
(second order, so some lens bend is taken up) and the offset, overall, by day and for each video file. A fifth of the
stretches is kept out of the fit and only measured. Everything is fitted in rounds from a rough start: four points
whose place is known in the picture and on the floor.

**Names** (:func:`name_event`). Around a chase every track is cut into pieces where it touches another, since tracks
can switch animals there. One integer programme names all pieces at once: how well each tag's pings fit each piece,
links between pieces that are probably one animal (across a contact, a short loss, or where an animal stood still), and
no animal in two places. The window grows (20, 40, 80 s each side) until both names are clear. A name's *margin* is how
much worse the best solution without it would be, in nats (log units of likelihood). A chase counts as named when both
margins reach ``sure`` (6). Raw pings are used, not smoothed positions: smoothing drags a runner's position behind it.

The naming knows nothing of sex, rank, pairs, or who chases whom: who is in front comes from the video.

    python -m fnt.videoTracking.mask_tracker_cli name-chases --config chase_names.json

``chase_names.json``::

    {"chases": "<motion-chases folder>",            windows.csv, chases.csv and the tracks (beside it or one folder down)
     "uwb": "<FNT UWB smoothed CSV>",
     "start_points": {"px": [[697, 853], ...], "m": [[0.718, 0.714], ...]},     four or more: picture, floor
     "out": "<folder>",
     "fps": 30, "frame_size": [1920, 1080],
     "offset_range_s": [-30, 200],                  where to look for: camera clock minus UWB clock
     "gone": {"F9476": "2026-02-16 10:32"},         animals that left before the end: nobody's name after that
     "leave_out": "<CSV with columns from, to>"}    clock times to skip in the fit (people in view)

``windows.csv`` needs a ``file_clock`` column: the camera's clock at the start of each stretch (columns of
``motion-chases --windows`` are carried through). Times are local clock times in both files.

Writes ``chases_named.csv`` (each chase with leader_name, follower_name, their margins, named), ``calibration.json``
and ``uwb_reads.npz`` (the reads in a quick form). The last two are used again if they are there.
"""
from __future__ import annotations

import glob
import json
import os
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .trail_chase import parse_pairs

SURE = 6.0                 # nats: both names at or above this and the chase counts as named
TOUCH_M = 0.10             # two tracks this close (m) may have switched animals
MIN_PIECE = 5              # frames
VMAX = 1.6                 # m/s: faster than this between two pieces is two animals
UNNAMED = -1.0             # nats: what leaving a piece without a name costs
LINK = {"contact": 1.0, "bridge": 3.0, "still": 1.5}       # nats for one animal on both pieces

# How far a ping lies from its own animal, measured on lone running voles of ten trials: two bell curves (share and sd
# in metres of each) and a small share anywhere on the floor (AREA_M2). Errors of neighbouring pings go together:
# their correlation falls from RHO0 over RHO_S seconds to RHO_T, and is gone after 6 s.
PING = (0.75, 0.14, 0.245, 0.28, 0.005)
AREA_M2 = 9.0
RHO0, RHO_S, RHO_T = 0.5, 0.75, 0.05


# ------------------------------------------------------------------ inputs
class Reads:
    """The tags' raw positions by animal; times are clock seconds since 00:00 of ``day0``."""

    def __init__(self, names: Sequence[str], animal, s, x, y, gone: Optional[Dict[str, float]] = None):
        self.names = [str(n) for n in names]
        animal = np.asarray(animal)
        self.d = []
        for i in range(len(self.names)):
            m = animal == i
            o = np.argsort(np.asarray(s)[m], kind="stable")
            self.d.append(tuple(np.asarray(v)[m][o].astype(np.float64) for v in (s, x, y)))
        self.gone = {self.names.index(k): float(v) for k, v in (gone or {}).items() if k in self.names}

    def between(self, i: int, s0: float, s1: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s, x, y = self.d[i]
        a, b = np.searchsorted(s, [s0, s1])
        return s[a:b], x[a:b], y[a:b]


def cache_reads(uwb_csv: str, out: str, log: Callable = print) -> str:
    """An FNT UWB export (raw positions; animal = sex + identity) as a small file that opens in no time."""
    use = ["Timestamp", "location_x", "location_y", "sex", "identity"]
    parts, day0 = [], None
    for c in pd.read_csv(uwb_csv, usecols=use, dtype={"sex": str, "identity": str, "Timestamp": str}, chunksize=4_000_000):
        t = pd.to_datetime(c.Timestamp.str.replace(r"(Z|[+-]\d\d:?\d\d)$", "", regex=True), format="ISO8601")
        day0 = t.min().normalize() if day0 is None else min(day0, t.min().normalize())
        a = c.sex.fillna("") + c.identity.fillna("").str.replace(r"\.0$", "", regex=True)
        parts.append(pd.DataFrame({"a": a, "t": t, "x": c.location_x.astype(np.float32), "y": c.location_y.astype(np.float32)}))
    u = pd.concat(parts, ignore_index=True)
    u = u[(u.a != "") & u.x.notna() & u.y.notna()].sort_values("t", kind="stable")
    names = sorted(u.a.unique())
    np.savez(out, names=np.array(names), day0=np.array(str(day0)), a=u.a.map({n: i for i, n in enumerate(names)}).to_numpy(np.int8),
             s=(u.t - day0).dt.total_seconds().to_numpy(), x=u.x.to_numpy(), y=u.y.to_numpy())
    log(f"{len(u)} reads of {len(names)} animals: {', '.join(names)}")
    return out


def load_reads(path: str, gone: Optional[Dict[str, str]] = None) -> Tuple[Reads, pd.Timestamp]:
    z = np.load(path)
    day0 = pd.Timestamp(str(z["day0"]))
    unknown = set(gone or {}) - {str(n) for n in z["names"]}
    if unknown:
        raise ValueError(f"gone: no such animal in the UWB file: {', '.join(sorted(unknown))}")
    left = {k: (pd.Timestamp(v) - day0).total_seconds() for k, v in (gone or {}).items()}
    return Reads(z["names"], z["a"], z["s"], z["x"], z["y"], left), day0


def load_windows(folder: str, day0: pd.Timestamp) -> pd.DataFrame:
    """The folder's stretches that have tracks, with ``s0``: the camera second of the video's frame 0."""
    w = pd.read_csv(os.path.join(folder, "windows.csv"))
    if "file_clock" not in w:
        raise ValueError(f"{os.path.join(folder, 'windows.csv')} has no file_clock column (the camera's clock at each "
                         "stretch's start); give it to motion-chases --windows as a column")
    w["clock0"] = pd.to_datetime(w.file_clock)
    w["s0"] = (w.clock0 - day0).dt.total_seconds() - w.start_s
    end = "_tracks.csv"
    files = {os.path.basename(f)[:-len(end)]: f for p in ("*", "*/*") for f in glob.glob(os.path.join(glob.escape(folder), p + end))}
    w["tracks_csv"] = w.window.map(files)
    return w[w.tracks_csv.notna()].reset_index(drop=True)


# ------------------------------------------------------------------ picture to floor, camera clock to UWB clock
class FloorMap:
    """Picture position (px) to floor position (m), second order."""

    def __init__(self, terms, norm):
        self.terms, self.norm = np.asarray(terms, float), tuple(norm)      # norm: centre x, centre y, scale (px)

    def __call__(self, px) -> np.ndarray:
        return self.quad(np.asarray(px, float).reshape(-1, 2), self.norm) @ self.terms

    @staticmethod
    def quad(p: np.ndarray, norm) -> np.ndarray:
        u, v = (p[:, 0] - norm[0]) / norm[2], (p[:, 1] - norm[1]) / norm[2]
        return np.c_[np.ones(len(u)), u, v, u * u, u * v, v * v]

    @classmethod
    def from_points(cls, px, m, frame_size=(1920, 1080)) -> "FloorMap":
        """The rough start: a plain perspective map through the known points."""
        import cv2
        px, m = np.float32(px), np.float32(m)
        if len(px) < 4 or len(px) != len(m):
            raise ValueError("start_points needs at least four points, each with px and m")
        H = cv2.findHomography(m, px)[0]
        if H is None:
            raise ValueError("start_points: the points must not lie on one line")
        w, h = frame_size
        norm = (w / 2, h / 2, w * 500 / 1920)
        x, y = np.linspace(w / 2 - .8 * norm[2], w / 2 + 1.12 * norm[2], 12), np.linspace(.055 * h, .945 * h, 12)
        g = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        q = np.c_[g, np.ones(len(g))] @ np.linalg.inv(H).T
        return cls(np.linalg.lstsq(cls.quad(g, norm), q[:, :2] / q[:, 2:], rcond=None)[0], norm)


def offset_at(cal: Dict, s: float) -> float:
    """Camera clock minus UWB clock at camera second ``s``: the video file's own, else its day's."""
    v = [q[1] for q in cal.get("files", []) if q[0] <= s] or [q[1] for q in cal["steps"] if q[0] <= s]
    return float(v[-1] if v else cal["steps"][0][1])


def _distances(U: Reads, s: np.ndarray, p: np.ndarray, off: float, need: int = 5) -> np.ndarray:
    """Median distance (m) of each animal's pings to a path (camera seconds, floor metres)."""
    out = np.full(len(U.names), 9.0)
    for i in range(len(U.names)):
        t, x, y = U.between(i, s[0] - off, s[-1] - off)
        if len(t) >= need:
            t = t + off
            out[i] = np.median(np.hypot(np.interp(t, s, p[:, 0]) - x, np.interp(t, s, p[:, 1]) - y))
    return out


def _clear(d: np.ndarray) -> int:
    """The animal a lone path plainly belongs to, else -1."""
    s = np.sort(d)
    return int(np.argmin(d)) if s[0] < .45 and (len(s) < 2 or s[1] > s[0] + .5) else -1


def _lone_tracks(csv: str, s0: float, fps: float, min_px: float) -> List[Dict]:
    """Tracks of 4 s or more that touch no other and go somewhere."""
    X = pd.read_csv(csv)
    if not len(X):
        return []
    X = X[X.groupby("track").frame.transform("size") >= 4 * fps]
    X = X[X.groupby("track").merged.transform("max") == 0]
    out = []
    for _, q in X.groupby("track"):
        xy = q[["cx", "cy"]].to_numpy()
        if np.hypot(*np.ptp(xy, axis=0)) >= min_px:
            out.append(dict(s=s0 + q.frame.to_numpy() / fps, xy=xy))
    return out


def _read_all(W: pd.DataFrame, fps: float, min_px: float, have: Dict[str, List[Dict]], tick: Callable) -> None:
    """The lone tracks of ``W``'s stretches into ``have`` (by file), several files at once: opening them is most of the work."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [(w.tracks_csv, w.s0) for w in W.itertuples() if w.tracks_csv not in have]
    with ThreadPoolExecutor(8) as ex:
        for n, (q, rows) in enumerate(zip(todo, ex.map(lambda q: _lone_tracks(q[0], q[1], fps, min_px), todo))):
            have[q[0]] = rows
            tick("reading lone tracks", n + 1, len(todo))


def _by_time(rows: List[Dict], fit: Callable, bin_s: float = 21600.0, need: int = 12, same: float = 0.4) -> List[Tuple]:
    """The offset over time: six-hour bins, joined while they agree -> [(from second, offset, bins)]."""
    bins: Dict[int, List[Dict]] = {}
    for r in rows:
        bins.setdefault(int(r["s"][0] // bin_s), []).append(r)
    seg: List[List] = []
    for k in sorted(bins):
        if len(bins[k]) < need:
            continue
        o = fit(bins[k])
        if seg and abs(o - np.median(seg[-1][1])) <= same:
            seg[-1][1].append(o)
        else:
            seg.append([k * bin_s, [o]])
    return [(a, float(np.median(v)), len(v)) for a, v in seg]


def calibrate(U: Reads, W: pd.DataFrame, start: FloorMap, fps: float = 30.0, offset_range=(-30.0, 200.0), most: int = 2500,
              skip: Optional[np.ndarray] = None, seed: int = 5, log: Callable = print, tick: Optional[Callable] = None) -> Dict:
    """The trial's picture-to-floor map and clock offsets, from animals running alone. ``skip``: stretches to leave out."""
    tick = tick or (lambda *a: None)
    W = W[~skip].reset_index(drop=True) if skip is not None else W
    rng = np.random.default_rng(seed)
    min_px = start.norm[2] / 2
    have: Dict[str, List[Dict]] = {}
    _read_all(W, fps, min_px, have, tick)
    R = [dict(r, held=w.Index % 5 == 0) for w in W.itertuples() for r in have[w.tracks_csv]]
    R = [R[i] for i in np.sort(rng.permutation(len(R))[:most])]
    log(f"{len(R)} lone tracks from {len(W)} stretches")
    if len(R) < 30:
        raise ValueError(f"only {len(R)} tracks of an animal running alone: too few to fit the clocks and the floor map")
    fm = start

    def fit_cost(o, rows, fm, cap=1.0):
        return np.mean([min(_distances(U, r["s"], r["p"], o).min(), cap) for r in rows])

    def place(fm):
        for r in R:
            r["p"] = fm(r["xy"])
    place(fm)
    sub = [R[i] for i in rng.permutation(len(R))[:150]]
    grid = np.arange(offset_range[0], offset_range[1], 4.0)
    o = grid[int(np.argmin([fit_cost(x, sub, fm) for x in grid]))]
    fine = np.arange(o - 5, o + 5.1, .5)
    o = float(fine[int(np.argmin([fit_cost(x, sub, fm) for x in fine]))])
    log(f"first offset {o:.1f} s")
    for it in range(4):
        tick("fitting clocks and floor", it, 4)
        P, Q = [], []
        for r in R:
            r["who"] = _clear(_distances(U, r["s"], r["p"], o))
            if r["who"] < 0 or r["held"]:
                continue
            t, x, y = U.between(r["who"], r["s"][0] - o, r["s"][-1] - o)
            t = t + o
            P.append(np.c_[np.interp(t, r["s"], r["xy"][:, 0]), np.interp(t, r["s"], r["xy"][:, 1])])
            Q.append(np.c_[x, y])
        if len(P) < 15:
            raise ValueError(f"only {len(P)} lone tracks fit one tag plainly at offset {o:.1f} s: check start_points, "
                             "offset_range_s, and that the UWB file is this trial's")
        A, Y = FloorMap.quad(np.concatenate(P), fm.norm), np.concatenate(Q)
        w = np.ones(len(A))
        for _ in range(15):                                  # far-off pings count for little
            B = np.linalg.lstsq(A * w[:, None], Y * w[:, None], rcond=None)[0]
            w = 1 / np.sqrt(1 + (np.linalg.norm(A @ B - Y, axis=1) / .15) ** 2)
        fm = FloorMap(B, fm.norm)
        place(fm)
        named = [r for r in R if r["who"] >= 0]

        def fit(rows, cap=1.0, mid=o, half=2.0):
            f = np.arange(mid - half, mid + half + .01, .1)
            return float(np.round(f[int(np.argmin([np.mean([min(_distances(U, r["s"], r["p"], x)[r["who"]], cap)
                                                            for r in rows]) for x in f]))], 2))
        o = fit(named[:400])
        held = [_distances(U, r["s"], r["p"], o)[r["who"]] for r in named if r["held"]]
        held_m = float(np.median(held)) if held else float("nan")
        log(f"round {it + 1}: offset {o:.1f} s, {len(named)} of {len(R)} lone tracks named, held-out distance {held_m:.3f} m")
    steps = _by_time(named, lambda rows: round(fit(rows, .6, o, 4.0), 1)) or [(0.0, o, 0)]
    cal = dict(offset_s=o, steps=steps, map=fm.terms.tolist(), norm=list(fm.norm), animals=U.names, n_tracks=len(named),
               held_out_m=held_m)
    cal["files"] = _file_offsets(U, W, fm, cal, fps, min_px, have, log, tick)
    return cal


def _file_offsets(U, W, fm, cal, fps, min_px, have, log, tick, clear: float = 15.0, reach_s: float = 12.0,
                  most: int = 60) -> List[Tuple[float, float, int]]:
    """Each video file's own offset: [camera second of its frame 0, offset, lone tracks it rests on].

    A file's name gives its start to the second only, and the clocks step between files (a day's first files can be many
    seconds off the rest); at a run a second is half a metre or more. The file's lone tracks are scored against the pings
    at every offset within ``reach_s`` of the trial's, and the best is taken when it beats any more than 1 s away by
    ``clear`` nats. A file with too little to go on (0 tracks) gets the offset of the nearest file within 12 h, else its
    day's."""
    rng = np.random.default_rng(0)
    got, groups = {}, list(W.groupby("s0"))
    for n, (s0, Q) in enumerate(groups):
        tick("each video file's clock", n + 1, len(groups))
        R = [dict(r, p=fm(r["xy"])) for f in Q.tracks_csv for r in have[f]]
        R = [R[i] for i in np.sort(rng.permutation(len(R))[:most])]
        if not R:
            continue

        def evidence(o):                                     # some animal's, whichever, or none of them (a passer-by)
            v = 0.0
            for r in R:
                q = np.r_[scores(U, o, r["s"], r["p"]), 0.0]
                v += np.logaddexp.reduce(q) - np.log(len(q))
            return v
        near = offset_at(cal, s0 + Q.start_s.min()) + np.arange(-reach_s, reach_s + .01, .5)
        E = np.array([evidence(o) for o in near])
        k = int(np.argmax(E))
        if E[k] - E[np.abs(near - near[k]) > 1].max() >= clear:
            fine = near[k] + np.arange(-.6, .61, .1)
            got[s0] = (float(np.round(fine[int(np.argmax([evidence(o) for o in fine]))], 1)), len(R))
    out = []
    for s0, Q in groups:
        if s0 in got:
            out.append((float(s0), *got[s0]))
            continue
        by = min(got, key=lambda q: abs(q - s0), default=None)
        out.append((float(s0), got[by][0] if by is not None and abs(by - s0) <= 43200
                    else offset_at({"steps": cal["steps"]}, s0 + Q.start_s.min()), 0))
    own = [q[1] for q in out if q[2]]
    log(f"{len(own)} of {len(out)} video files have their own offset" + (f" ({min(own):.1f} to {max(own):.1f} s)" if own else ""))
    return out


# ------------------------------------------------------------------ how well a tag's pings fit a path
def gain(d: np.ndarray) -> np.ndarray:
    """Nats for one ping at ``d`` m from the path: 'this is its animal' against 'its animal is somewhere else'."""
    a, s, b, r, c = PING
    g = lambda k: np.exp(-d * d / (2 * k * k)) / (2 * np.pi * k * k)      # noqa: E731
    return np.log((a * g(s) + b * g(r) + c / AREA_M2) * AREA_M2)


def ping_weights(s: np.ndarray) -> np.ndarray:
    """Each ping's share of an independent look: 1 / (sum of its error correlations with the others)."""
    if not len(s):
        return s
    lag = np.abs(s[:, None] - s[None])
    R = np.where(lag < 6, np.maximum(RHO0 * np.exp(-lag / RHO_S), RHO_T), 0.0)
    np.fill_diagonal(R, 1.0)
    return 1 / R.sum(1)


def scores(U: Reads, off: float, s: np.ndarray, p: np.ndarray, only: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Nats per animal for a path (camera seconds, floor metres); 0 says nothing. ``only``: pings of this time only."""
    out = np.zeros(len(U.names))
    lo, hi = (s[0], s[-1]) if only is None else (max(s[0], only[0]), min(s[-1], only[1]))
    if hi <= lo:
        return out
    for i in range(len(U.names)):
        t, x, y = U.between(i, lo - off, hi - off)
        if len(t):
            t = t + off
            d = np.hypot(np.interp(t, s, p[:, 0]) - x, np.interp(t, s, p[:, 1]) - y)
            out[i] = (gain(d) * ping_weights(t)).sum()
    return out


# ------------------------------------------------------------------ pieces of tracks, and one programme that names them
def pieces(X: pd.DataFrame, fm: FloorMap, a: int, b: int) -> List[Dict]:
    """The tracks between frames ``a`` and ``b``, cut where two touch: track, frames f, floor p, prev (the piece before
    the contact, if the track goes on)."""
    X = X[(X.frame >= a) & (X.frame <= b)]
    tr = {}
    for k, q in X.groupby("track"):
        f = np.arange(q.frame.iloc[0], q.frame.iloc[-1] + 1)
        tr[int(k)] = dict(f=f, p=fm(np.c_[np.interp(f, q.frame, q.cx), np.interp(f, q.frame, q.cy)]),
                          hit=np.interp(f, q.frame, q.merged) > 0)
    ids = list(tr)
    for i, u in enumerate(ids):
        for v in ids[i + 1:]:
            A, B = tr[u], tr[v]
            lo, hi = max(A["f"][0], B["f"][0]), min(A["f"][-1], B["f"][-1])
            if hi < lo:
                continue
            sa, sb = slice(lo - A["f"][0], hi - A["f"][0] + 1), slice(lo - B["f"][0], hi - B["f"][0] + 1)
            m = np.linalg.norm(A["p"][sa] - B["p"][sb], axis=1) < TOUCH_M
            A["hit"][sa] |= m
            B["hit"][sb] |= m
    P: List[Dict] = []
    for k, r in tr.items():
        h = np.convolve(r["hit"], np.ones(5))[2:2 + len(r["hit"])] > 0
        e = np.flatnonzero(np.diff(np.r_[1, h.astype(int), 1]))
        last = None
        for s, t in zip(e[::2], e[1::2]):
            if t - s >= MIN_PIECE:
                P.append(dict(track=k, f=r["f"][s:t], p=r["p"][s:t], prev=last))
                last = len(P) - 1
    return P


def links(P: List[Dict], fps: float) -> List[Tuple[int, int, float]]:
    """Pairs of pieces that are probably one animal, and how much that is worth."""
    L = []
    for j, q in enumerate(P):
        if q["prev"] is not None:
            L.append((q["prev"], j, LINK["contact"]))
        for i, r in enumerate(P):
            g = (q["f"][0] - r["f"][-1]) / fps
            if g <= 0 or r["track"] == q["track"] or g > 60:
                continue
            d = np.linalg.norm(q["p"][0] - r["p"][-1])
            if g <= 2 and d < .12 + .5 * g:
                L.append((i, j, LINK["bridge"] * (1 - g / 4) * (1 - d / (.12 + .5 * g) / 2)))
            elif d < .12:                                    # it stood still, unseen, and moved off again
                L.append((i, j, LINK["still"] * (1 - g / 90)))
    return L


def clashes(P: List[Dict], fps: float) -> List[Tuple[int, int]]:
    """Pairs of pieces that cannot be one animal: seen at once apart, or too far apart for the time between."""
    C = []
    for i, r in enumerate(P):
        for j in range(i + 1, len(P)):
            q = P[j]
            lo, hi = max(r["f"][0], q["f"][0]), min(r["f"][-1], q["f"][-1])
            if hi >= lo:
                d = np.linalg.norm(r["p"][lo - r["f"][0]:hi - r["f"][0] + 1] - q["p"][lo - q["f"][0]:hi - q["f"][0] + 1], axis=1)
                if d.max() > .15:
                    C.append((i, j))
            else:
                u, v = (r, q) if r["f"][-1] < q["f"][0] else (q, r)
                g = (v["f"][0] - u["f"][-1]) / fps
                if g < 3 and np.linalg.norm(v["p"][0] - u["p"][-1]) > .25 + VMAX * g:
                    C.append((i, j))
    return C


class Solver:
    """Names for all pieces at once (scipy's HiGHS), solved again with something forbidden to see what it costs."""

    def __init__(self, P: List[Dict], na: int, L: List[Tuple], C: List[Tuple[int, int]], gone: Sequence[int] = ()):
        # clashes as groups: pieces seen at one moment, all apart, share one "at most one of them" row (far tighter)
        allc, left, groups = set(C), set(C), []
        for q in P:
            f = q["f"][0]
            now = [i for i, r in enumerate(P) if r["f"][0] <= f <= r["f"][-1]]
            pr = {(i, j) for k, i in enumerate(now) for j in now[k + 1:]}
            if len(now) > 1 and pr <= allc and pr & left:
                groups.append(now)
                left -= pr
        groups += [list(c) for c in sorted(left)]
        self.n, self.na, self.gone = len(P), na, list(gone)
        nx = self.n * na
        r, c, v, hi = [], [], [], []

        def row(ix, vs, h):
            r.extend([len(hi)] * len(ix)), c.extend(ix), v.extend(vs), hi.append(h)
        for i in range(self.n):
            row([i * na + a for a in range(na)], [1] * na, 1)
        for q in groups:
            for a in range(na):
                row([i * na + a for i in q], [1] * len(q), 1)
        for k, (i, j, _) in enumerate(L):
            for a in range(na):
                z = nx + k * na + a
                row([z, i * na + a], [1, -1], 0)
                row([z, j * na + a], [1, -1], 0)
        self.rows, self.N = (r, c, v, hi), nx + len(L) * na
        self.whole = np.r_[np.ones(nx), np.zeros(len(L) * na)]
        self.w = np.repeat([w for _, _, w in L], na) if L else np.zeros(0)

    def solve(self, S: np.ndarray, ban: Sequence[Tuple[int, int]] = (), bound: bool = False):
        """-> (animal per piece, -1 none; the solution's worth in nats). ``bound``: the most it could be worth."""
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
        r, c, v, hi = self.rows
        ub = np.ones(self.N)
        for a in self.gone:
            ub[a:self.n * self.na:self.na] = 0
        for i, a in ban:
            ub[i * self.na + a] = 0
        A = coo_matrix((v, (r, c)), (len(hi), self.N)).tocsr()
        o = milp(-np.r_[(S - UNNAMED).ravel(), self.w], constraints=LinearConstraint(A, -np.inf, hi), bounds=Bounds(0, ub),
                 integrality=self.whole, options=dict(time_limit=20))
        if o.x is None:
            return None, np.nan
        X = o.x[:self.n * self.na].reshape(self.n, self.na)
        worth = -o.mip_dual_bound if bound and o.mip_dual_bound is not None else -o.fun
        return np.where(X.max(1) > .5, X.argmax(1), -1), worth


def _piece_at(P: List[Dict], track: int, a: int, b: int) -> Optional[int]:
    """The piece of a track that covers most of frames a..b (None: it is in contact throughout)."""
    n, best = max(((min(q["f"][-1], b) - max(q["f"][0], a) + 1, -i) for i, q in enumerate(P) if q["track"] == track),
                  default=(0, 0))
    return -best if n > 0 else None


def name_event(X: pd.DataFrame, U: Reads, fm: FloorMap, off: float, s0: float, frame0: int, frame1: int, pairs, fps: float = 30.0,
               steps: Sequence[float] = (20, 40, 80), sure: float = SURE, parts: bool = False) -> Dict:
    """The names of one chase's two animals (of its longest pair of tracks). ``X``: the stretch's tracks; ``s0``: camera
    second of frame 0; ``pairs``: (leader, follower, from, to) tracks and frames. ``parts``: also the names given by the
    pings before, after and during the chase alone, as a check. ``solution`` holds the pieces and names, for drawing."""
    lead, follow, a, b = max(pairs, key=lambda e: e[3] - e[2])
    nm = lambda i: U.names[i] if i >= 0 else ""             # noqa: E731
    t0, t1 = s0 + frame0 / fps, s0 + frame1 / fps
    for pad in steps:
        P = pieces(X, fm, frame0 - int(pad * fps), frame1 + int(pad * fps))
        il, im = _piece_at(P, lead, a, b), _piece_at(P, follow, a, b)
        if il is None or im is None:
            return dict(status="touching throughout", window_s=pad)
        sv = Solver(P, len(U.names), links(P, fps), clashes(P, fps), [i for i, s in U.gone.items() if t0 - off - pad > s])
        S = np.array([scores(U, off, s0 + q["f"] / fps, q["p"]) for q in P])

        def read(S):
            x, best = sv.solve(S)
            if x is None:
                return None
            return x, [best - sv.solve(S, ban=[(i, x[i])], bound=True)[1] if x[i] >= 0 else 0.0 for i in (il, im)], best
        r = read(S)
        if r is None:
            return dict(status="no solution", window_s=pad)
        x, g, best = r
        if min(g) >= sure:
            break
    out = dict(status="ok", window_s=pad, leader_name=nm(x[il]), follower_name=nm(x[im]), leader_margin=g[0], follower_margin=g[1],
               named=bool(x[il] >= 0 and x[im] >= 0 and min(g) >= sure))
    if x[il] >= 0 and x[im] >= 0:                            # the same two the other way round
        ban = [(il, k) for k in range(len(U.names)) if k != x[im]] + [(im, k) for k in range(len(U.names)) if k != x[il]]
        out["swap_margin"] = best - sv.solve(S, ban=ban, bound=True)[1]
    if parts:
        when = {"before": (-1e12, t0), "after": (t1, 1e12), "during": (t0, t1)}
        E = {k: np.array([scores(U, off, s0 + q["f"] / fps, q["p"], v) for q in P]) for k, v in when.items()}
        E["outside"] = E["before"] + E["after"]
        for k, Sk in E.items():
            r = read(Sk)
            if r:
                out.update({f"{k}_leader": nm(r[0][il]), f"{k}_follower": nm(r[0][im]), f"{k}_leader_margin": r[1][0],
                            f"{k}_follower_margin": r[1][1]})
    out["solution"] = [(q["p"], nm(k), i in (il, im)) for i, (q, k) in enumerate(zip(P, x))]
    return out


# ------------------------------------------------------------------ a whole trial
_W: Dict = {}              # a worker's own copy of the trial


def _start_worker(reads_npz, gone, cal, fps, sure, shift, parts, picture):
    U, _ = load_reads(reads_npz, gone)
    _W.update(U=U, cal=cal, fm=FloorMap(cal["map"], cal["norm"]), fps=fps, sure=sure, shift=shift, parts=parts, picture=picture)


def _name_window(job) -> List[Tuple[int, Dict]]:
    csv, s0, rows = job
    X = pd.read_csv(csv)
    out = []
    for idx, f0, f1, text in rows:
        off = offset_at(_W["cal"], s0 + f0 / _W["fps"]) + _W["shift"]
        d = name_event(X, _W["U"], _W["fm"], off, s0, f0, f1, parse_pairs(text), _W["fps"], sure=_W["sure"], parts=_W["parts"])
        sol = d.pop("solution", None)
        if sol and _W["picture"]:
            pings = [np.c_[_W["U"].between(i, s0 + f0 / _W["fps"] - off, s0 + f1 / _W["fps"] - off)[1:]] for i in range(len(_W["U"].names))]
            d["picture"] = ([(p[::3], n, k) for p, n, k in sol], pings)
        out.append((idx, d))
    return out


#: Line colours by animal: told apart without red against green, and each carries its name.
COLOURS = [(255, 176, 86), (0, 200, 255), (200, 120, 255), (255, 255, 120), (90, 140, 255), (220, 220, 220), (255, 120, 180), (120, 255, 255)]


def draw(solution, pings, names: Sequence[str], size: int = 720) -> np.ndarray:
    """One chase from above, on the floor: the tracks around it in grey, the chase's two in their animal's colour, pings as dots."""
    import cv2
    pts = np.concatenate([p for p, _, _ in solution])
    lo, hi = pts.min(0) - .15, pts.max(0) + .15
    k = size / float((hi - lo).max())
    to = lambda p: np.round((np.asarray(p, float).reshape(-1, 2) - lo) * k).astype(np.int32)       # noqa: E731
    img = np.full((size, size, 3), 24, np.uint8)
    col = {n: COLOURS[i % len(COLOURS)] for i, n in enumerate(names)}
    for p, n, main in sorted(solution, key=lambda q: q[2]):
        cv2.polylines(img, [to(p)], False, col.get(n, (150, 150, 150)) if main else (90, 90, 90), 4 if main else 1, cv2.LINE_AA)
    shown = {n for _, n, main in solution if main and n}
    for i, q in enumerate(pings):
        if names[i] in shown:
            for c in to(q):
                cv2.circle(img, tuple(int(v) for v in c), 4, col[names[i]], 1, cv2.LINE_AA)
    for p, n, main in solution:
        if main:
            c = to(p[-1])[0]
            cv2.putText(img, n or "?", (int(np.clip(c[0] + 8, 0, size - 90)), int(np.clip(c[1], 20, size - 8))), cv2.FONT_HERSHEY_SIMPLEX, .7,
                        col.get(n, (150, 150, 150)), 2, cv2.LINE_AA)
    return img


def read_config(path: str) -> Dict:
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    missing = [k for k in ("chases", "uwb", "start_points", "out") if not cfg.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    here = os.path.dirname(os.path.abspath(path))
    for k in ("chases", "uwb", "out", "leave_out"):
        if cfg.get(k):
            cfg[k] = os.path.normpath(os.path.join(here, cfg[k]))
    return cfg


def run(config, sure: float = SURE, shift_s: float = 0.0, sample: int = 0, workers: Optional[int] = None, recalibrate: bool = False,
        calibrate_only: bool = False, parts: bool = False, log: Callable = print, preview=None) -> Dict[str, str]:
    """Name a motion-chases folder's chases. ``shift_s``: move the UWB clock by this much, a chance check (hardly any chase
    should then be named). ``sample``: only this many chases, drawn at random."""
    from .. import live_preview
    pv = preview or live_preview.NoPreview()
    cfg = read_config(config) if isinstance(config, str) else dict(config)
    out, fps = cfg["out"], float(cfg.get("fps", 30))
    for k in ("chases", "uwb"):
        if not os.path.exists(cfg[k]):
            raise FileNotFoundError(2, "not found", cfg[k])
    os.makedirs(out, exist_ok=True)
    npz, cal_json = os.path.join(out, "uwb_reads.npz"), os.path.join(out, "calibration.json")
    if not os.path.exists(npz) or os.path.getmtime(npz) < os.path.getmtime(cfg["uwb"]):
        pv.status("Reading the UWB file", [cfg["uwb"]])
        tmp = os.path.join(out, "uwb_reads_partial.npz")
        os.replace(cache_reads(cfg["uwb"], tmp, log), npz)
        recalibrate = recalibrate or os.path.exists(cal_json)
    U, day0 = load_reads(npz, cfg.get("gone"))
    W = load_windows(cfg["chases"], day0)
    if not len(W):
        raise FileNotFoundError(2, "no tracks (*_tracks.csv)", cfg["chases"])
    if recalibrate or not os.path.exists(cal_json):
        skip = None
        if cfg.get("leave_out"):
            z = pd.read_csv(cfg["leave_out"], parse_dates=["from", "to"])
            skip = np.array([bool(((z["from"] <= t) & (z["to"] >= t)).any()) for t in W.clock0])
        start = FloorMap.from_points(cfg["start_points"]["px"], cfg["start_points"]["m"], cfg.get("frame_size", (1920, 1080)))

        def tick(what, done, total):
            pv.status("Clocks and floor map", [what])
            pv.progress(done, total)
        cal = calibrate(U, W, start, fps, cfg.get("offset_range_s", (-30, 200)), skip=skip, log=log, tick=tick)
        with open(cal_json, "w", encoding="utf-8") as fh:
            json.dump(cal, fh, indent=1)
    with open(cal_json, encoding="utf-8") as fh:
        cal = json.load(fh)
    if cal["animals"] != U.names:
        raise ValueError(f"{cal_json} was made for other animals; run again with --recalibrate")
    if calibrate_only:
        return {"calibration": cal_json}

    C = pd.read_csv(os.path.join(cfg["chases"], "chases.csv"))
    if "pairs" not in C:
        raise ValueError("chases.csv has no pairs column (made before 2026-12-26): run chase-clips --add-pairs first")
    if sample and sample < len(C):
        C = C.sample(sample, random_state=1).sort_index()
    w = W.set_index("window")
    lost = ~C.window.isin(w.index)
    if lost.any():
        log(f"{int(lost.sum())} chases left without names: their stretch has no tracks file")
    jobs = [(w.tracks_csv[k], float(w.s0[k]), list(zip(q.index, q.frame0, q.frame1, q.pairs))) for k, q in C[~lost].groupby("window")]
    jobs.sort(key=lambda j: -len(j[2]))                      # big ones first, so no worker is left with one at the end
    workers = max(1, min(len(jobs), workers or max(1, min(6, (os.cpu_count() or 2) // 2))))
    args = (npz, cfg.get("gone"), cal, fps, sure, shift_s, parts, pv.on)
    res: Dict[int, Dict] = OrderedDict()

    def take(rows):
        for idx, d in rows:
            pic = d.pop("picture", None)
            res[idx] = d
            if pic is not None and pv.due():
                pv.show(draw(pic[0], pic[1], U.names))
        k = sum(bool(d.get("named")) for d in res.values())
        pv.status("Naming chases", [f"{k} of {len(res)} with both names clear ({100 * k / max(1, len(res)):.0f}%)"])
        pv.progress(len(res), int((~lost).sum()))
    if workers == 1:
        _start_worker(*args)
        for j in jobs:
            take(_name_window(j))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=args) as ex:
            for rows in ex.map(_name_window, jobs):
                take(rows)
    R = pd.DataFrame.from_dict(res, orient="index").reindex(C.index)
    if "named" not in R:
        R["named"] = False
    R["status"] = R.status.fillna("no tracks") if "status" in R else "no tracks"
    R["named"] = R.named.fillna(False).astype(bool)
    N = pd.concat([C, R], axis=1)
    path = os.path.join(out, "chases_named.csv" if not shift_s else f"chases_named_shift{shift_s:g}.csv")
    N.to_csv(path, index=False)
    log(f"{int(N.named.sum())} of {len(N)} chases with both names clear (margins of {sure:g} nats or more)")
    return {"chases_named": path, "calibration": cal_json}
