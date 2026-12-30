"""Which animal is in which box, second by second: UWB tags and the boxes' cameras read together.

A camera on a box counts well and cannot name; a UWB tag names and cannot say for sure which side of a wall it is on.
A tag at rest is worse than one on a runner: about a third of the pings of a vole asleep in a half-metre box fall
outside it, and the error stays the same for up to a minute, so UWB alone shows visits that never happened. A real
visit goes through a door, and the camera sees that (``mtt_counts``: arrivals and departures at the exits).

The ledger gives every animal one place at each second, the floor or one of the boxes, and finds the history of the whole
group that fits best:

- each animal's raw pings, weighed for how long their errors last (:func:`ping_evidence`);
- a change of place is cheap when the box's camera saw an animal come or go within a couple of seconds, dear when it
  saw nothing, and in between when no camera was recording; box to box always leads over the floor;
- a box holds at least the animals its camera shows; more are possible (one may lie under another or behind the hide)
  but each costs a little.

All animals are solved together (dynamic programming over every arrangement of the group, exact), because the camera's
count ties them: if two are seen in Z3 and only one tag can be there besides F1, F1 is there. A place's *margin* is how
much worse the best history is that puts the animal elsewhere at that second, in nats. At ``SURE`` (6) or more the
place is taken as known.

Sex, rank and who is paired with whom are not used.

    python -m fnt.videoTracking.mask_tracker_cli location-ledger --config ledger.json

``ledger.json``::

    {"uwb": "<FNT UWB smoothed CSV>",  "zones": "<CSV: zone_name, x, y (box corners, metres)>",
     "cameras": {"Z1": ["<..._MaskTracker folder>", ...], ...},      tracked and counted (mtt_counts) videos of each box
     "out": "<folder>",
     "offset_s": 120.1,                       camera clock minus UWB clock; or
     "calibration": "<calibration.json>",     name-chases' file, for an offset that changes over the trial
     "start": "2026-02-09 00:00", "stop": "2026-02-09 02:40",        camera clock; default: the videos' span
     "gone": {"F9476": "2026-02-16 10:32"},   "arena": [0, 3.21, 0, 3.02],
     "video_starts": {"<_MaskTracker folder name>": "2026-02-09 00:00:00"}}     only if the file names don't tell

Writes ``ledger.csv`` (one row per stay: animal, place, start, stop, seconds, margin (median), sure (share of the stay),
pings), ``ledger_seconds.npz`` (place and margin per animal and second) and ``ledger_summary.json``.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .uwb_names import PING, SURE, Reads, cache_reads, load_reads, offset_at

FLOOR = 0                  # place 0; the boxes follow in the order of the zones
# nats
DOOR = 1.0                 # a change of place with a door event of that box within NEAR_S
DOOR_LATE = 3.0            # ... within LATE_S
UNSEEN = 9.0               # ... with the camera recording and nothing seen at the door
BLIND = 4.0                # ... with no recording
NEAR_S, LATE_S = 2, 5
SEEN = 0.5                 # per second, for each animal in view that no tag accounts for
EXTRA = 0.03               # per second, for each animal in a box beyond those the camera counts there
# How the errors of a resting tag's pings go together (correlation by lag, measured on long stays in boxes, 2026-12-30)
REST = ((0.30, 5.0), (0.15, 40.0))


# ------------------------------------------------------------------ evidence
def _cdf(z):
    from scipy.special import ndtr
    return ndtr(z)


def _in_rect(x, y, rect, s):
    """Density of a ping at (x, y) from an animal anywhere in ``rect`` (x0, x1, y0, y1), with a bell-shaped error of sd ``s``."""
    x0, x1, y0, y1 = rect
    return ((_cdf((x1 - x) / s) - _cdf((x0 - x) / s)) / (x1 - x0)) * ((_cdf((y1 - y) / s) - _cdf((y0 - y) / s)) / (y1 - y0))


def place_density(x: np.ndarray, y: np.ndarray, boxes: Sequence[Sequence[float]], arena: Sequence[float]) -> np.ndarray:
    """[pings, 1 + boxes]: how likely each ping is from an animal on the floor and in each box."""
    a, s, b, r, c = PING
    area = lambda q: (q[1] - q[0]) * (q[3] - q[2])          # noqa: E731
    rect = lambda q: (a * _in_rect(x, y, q, s) + b * _in_rect(x, y, q, r)) / (a + b)      # noqa: E731
    B = [rect(q) for q in boxes]
    left = area(arena) - sum(area(q) for q in boxes)
    floor = (rect(arena) * area(arena) - sum(area(q) * d for q, d in zip(boxes, B))) / left
    # the odd ping lands anywhere: a floor under every density, high enough that no single ping decides
    return (1 - 4 * c) * np.maximum(np.stack([floor, *B], 1), 0) + 4 * c / area(arena)


def ping_evidence(U: Reads, i: int, off: float, t0: float, n: int, boxes, arena) -> Tuple[np.ndarray, np.ndarray]:
    """Nats for each place at each of ``n`` seconds from camera second ``t0`` ([n, places], 0 = says nothing), and the pings.

    Pings close in time repeat each other's error, so each counts as 1 / (the sum of its error's correlations with
    all others): six pings a second for a minute are worth about four independent looks, not 360."""
    span = 120
    s, x, y = U.between(i, t0 - off - span, t0 - off + n + span)
    sec = np.floor(s + off - t0).astype(int) + span
    m = (sec >= 0) & (sec < n + 2 * span)
    s, x, y, sec = s[m], x[m], y[m], sec[m]
    count = np.bincount(sec, minlength=n + 2 * span).astype(float)
    lag = np.arange(-span, span + 1)
    corr = sum(h * np.exp(-np.abs(lag) / k) for h, k in REST)
    shared = np.convolve(count, corr, "same")
    w = 1 / (1 + shared)
    L = np.log(place_density(x, y, boxes, arena))
    L -= L.mean(1, keepdims=True)
    E = np.zeros((n + 2 * span, L.shape[1]))
    np.add.at(E, sec, L * w[sec][:, None])
    return E[span:span + n], count[span:span + n]


def box_record(folders: Sequence[str], t0: float, n: int, starts: Dict[str, float]) -> Dict[str, np.ndarray]:
    """One box's camera over ``n`` seconds from camera second ``t0``: on (recording), least (animals that must be in view),
    most (the count, those hiding included), come and go (seconds to the nearest arrival and departure)."""
    on, least, most = np.zeros(n, bool), np.zeros(n), np.zeros(n)
    come, go = [], []
    for d in folders:
        with open(os.path.join(d, "run_settings.json"), encoding="utf-8") as fh:
            rs = json.load(fh)
        fps, s0 = float(rs.get("fps") or 30), starts[d] - t0
        a, b = int(np.ceil(s0)), int(np.floor(s0 + (rs.get("frames") or 0) / fps))
        if b <= 0 or a >= n:
            continue
        on[max(a, 0):min(b, n)] = True
        c = pd.read_csv(os.path.join(d, "counts.csv"))
        sec = np.floor(c.time_s + s0).astype(int)
        q = pd.DataFrame({"s": sec, "v": c.in_space}).groupby("s").v.median()
        q = q[(q.index >= 0) & (q.index < n)]
        most[q.index] = q.to_numpy()
        g = pd.read_csv(os.path.join(d, "segments.csv"))
        for r in g.itertuples():                             # what the masks show, not what conservation adds
            if r.time_end_s - r.time_start_s >= 1.0 and r.animals > 0:
                u, v = int(np.ceil(r.time_start_s + s0)), int(np.floor(r.time_end_s + s0))
                least[max(u, 0):max(min(v, n), 0)] += min(r.at_least, r.animals)
        e = pd.read_csv(os.path.join(d, "count_events.csv"))
        e = e[e["at"] == "exit"]
        come += list(e.time_s[e.event == "arrive"] + s0)
        go += list(e.time_s[e.event == "leave"] + s0)

    def away(ev):
        ev = np.sort(np.asarray(ev, float))
        t = np.arange(n) + .5
        if not len(ev):
            return np.full(n, np.inf)
        j = np.clip(np.searchsorted(ev, t), 1, len(ev) - 1) if len(ev) > 1 else np.zeros(n, int)
        return np.minimum(np.abs(t - ev[j]), np.abs(t - ev[j - 1])) if len(ev) > 1 else np.abs(t - ev[0])
    return dict(on=on, least=least, most=np.maximum(most, least), come=away(come), go=away(go))


def door_cost(on: np.ndarray, away: np.ndarray) -> np.ndarray:
    c = np.where(away <= NEAR_S, DOOR, np.where(away <= LATE_S, DOOR_LATE, UNSEEN))
    return np.where(on, c, BLIND)


# ------------------------------------------------------------------ the group's best history
def solve(E: np.ndarray, come: np.ndarray, go: np.ndarray, on: np.ndarray, least: np.ndarray, most: np.ndarray,
          tick: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Places and margins of ``A`` animals over ``n`` seconds: E [A, n, places] nats; come, go, on, least, most [boxes, n].
    -> (place [A, n], margin [A, n]). Exact, over all places^A arrangements; one animal moves at a time, and a step is
    half a second, so two can pass a door in the same second."""
    A, n, K = E.shape
    if K ** A > 100_000:                                     # 7 animals and 4 boxes: 1.5 GB an hour
        raise ValueError(f"{A} animals in {K} places are too many to solve together; give fewer boxes or animals")
    shape = (K,) * A
    grid = np.indices(shape, dtype=np.int8)
    here = np.stack([(grid == z).sum(0) for z in range(1, K)])            # animals in each box, per arrangement
    ax = lambda v, i: v.reshape([K if k == i else 1 for k in range(A)])   # noqa: E731
    E, inn, out = E.astype(np.float32), come.astype(np.float32), go.astype(np.float32)
    m = np.arange(A + 1)

    def gain(t):
        g = np.zeros(shape, np.float32)
        for i in range(A):
            g += ax(E[i, t], i)
        for z in range(K - 1):
            if on[z, t]:
                pen = SEEN * np.maximum(least[z, t] - m, 0) + EXTRA * np.maximum(m - most[z, t], 0)
                if pen.any():
                    g -= pen.astype(np.float32)[here[z]]
        return g

    def move(V, t, back):
        """The best worth after one animal at most has moved at second ``t`` (backwards: before it moves)."""
        new = V.copy()
        into, leave = (inn[:, t], out[:, t]) if not back else (out[:, t], inn[:, t])
        for i in range(A):
            v, w = np.moveaxis(V, i, 0), np.moveaxis(new, i, 0)
            c = [-1] + [1] * (A - 1)
            np.maximum(w[0], (v[1:] - leave.reshape(c)).max(0), out=w[0])
            np.maximum(w[1:], v[0][None] - into.reshape(c), out=w[1:])
        return new
    F = np.empty((n, *shape), np.float32)
    V = np.zeros(shape, np.float32)
    G0 = 0.0
    for t in range(n):
        if t:
            V = move(move(V, t, False), t, False)
        V = V + gain(t)
        top = V.max()
        V -= top
        G0 += float(top)
        F[t] = V
        if tick and t % 200 == 0:
            tick(t, 2 * n)
    place, margin = np.empty((A, n), np.int8), np.empty((A, n), np.float32)
    B = np.zeros(shape, np.float32)
    for t in range(n - 1, -1, -1):
        M = F[t] + B
        for i in range(A):
            best = M.max(axis=tuple(k for k in range(A) if k != i))
            p = int(np.argmax(best))
            place[i, t] = p
            margin[i, t] = best[p] - np.partition(best, -2)[-2] if K > 1 else np.inf
        if t:
            B = B + gain(t)
            B = move(move(B, t, True), t, True)
            B -= B.max()
        if tick and t % 200 == 0:
            tick(2 * n - t, 2 * n)
    return place, margin


def stays(place: np.ndarray, margin: np.ndarray, pings: np.ndarray, names: Sequence[str], places: Sequence[str], t0: pd.Timestamp,
          here: Optional[np.ndarray] = None) -> pd.DataFrame:
    """One row per stay. ``here`` [A, n]: False once an animal has left the trial."""
    rows = []
    for i, a in enumerate(names):
        p = place[i].astype(int)
        if here is not None:
            p = np.where(here[i], p, -1)
        e = np.flatnonzero(np.diff(p)) + 1
        for s, t in zip(np.r_[0, e], np.r_[e, len(p)]):
            if p[s] < 0:
                continue
            g = margin[i, s:t]
            rows.append(dict(animal=a, place=places[p[s]], start=t0 + pd.Timedelta(seconds=int(s)), stop=t0 + pd.Timedelta(seconds=int(t)),
                             seconds=int(t - s), margin=round(float(np.median(g)), 1), sure=round(float(np.mean(g >= SURE)), 3),
                             pings=int(pings[i, s:t].sum())))
    return pd.DataFrame(rows, columns=["animal", "place", "start", "stop", "seconds", "margin", "sure", "pings"])


# ------------------------------------------------------------------ a run
def _chunk(job):
    k, E, come, go, on, least, most = job
    return k, *solve(E, come, go, on, least, most)


def video_clock(folder: str) -> float:
    """Clock time (seconds since 1970, as written) of a tracked video's first frame, from its folder's file names."""
    import glob
    from .mtt_exits_suggest import video_starts
    d, name = os.path.split(os.path.normpath(folder))
    base = name[:-len("_MaskTracker")] if name.endswith("_MaskTracker") else name
    vids = [v for e in (".mp4", ".avi", ".mkv", ".mov") for v in glob.glob(os.path.join(glob.escape(d), "*" + e))]
    s = video_starts(sorted(vids))
    for v, t in s.items():
        if os.path.splitext(v)[0] == base:
            return float(t)
    raise ValueError(f"cannot tell the clock time of {base}: give it under \"video_starts\"")


def read_config(config) -> Dict:
    """ledger.json (or a dict), its paths made whole."""
    if not isinstance(config, str):
        cfg = dict(config)
    else:
        with open(config, encoding="utf-8") as fh:
            cfg = json.load(fh)
        base = os.path.dirname(os.path.abspath(config))
        for k in ("uwb", "zones", "out", "calibration"):
            if cfg.get(k):
                cfg[k] = os.path.normpath(os.path.join(base, cfg[k]))
        cfg["cameras"] = {z: [os.path.normpath(os.path.join(base, d)) for d in v] for z, v in (cfg.get("cameras") or {}).items()}
    missing = [k for k in ("uwb", "zones", "cameras", "out") if not cfg.get(k)]
    if missing:
        raise ValueError(f"the config lacks {', '.join(missing)}")
    return cfg


def video_offsets(cfg: Dict, day0: pd.Timestamp) -> Dict[str, float]:
    """Each tracked video's first frame, in clock seconds since ``day0``."""
    epoch, given, out = (day0 - pd.Timestamp(0)).total_seconds(), cfg.get("video_starts") or {}, {}
    for d in (d for v in cfg["cameras"].values() for d in v):
        g = given.get(d) or given.get(os.path.basename(d))
        out[d] = (pd.Timestamp(g) - day0).total_seconds() if g else video_clock(d) - epoch
    return out


def prepare(cfg: Dict, log: Callable = print) -> Dict:
    """Everything :func:`solve` needs, from a config."""
    z = pd.read_csv(cfg["zones"])
    zones = {k: (g.x.min(), g.x.max(), g.y.min(), g.y.max()) for k, g in z.groupby("zone_name")}
    names = [k for k in zones if k in cfg["cameras"]] if cfg.get("only_filmed") else list(zones)
    unknown = set(cfg["cameras"]) - set(zones)
    if unknown:
        raise ValueError(f"cameras: no such box in the zones file: {', '.join(sorted(unknown))}")
    boxes = [zones[k] for k in names]
    b = np.array(boxes)
    arena = cfg.get("arena") or [b[:, 0].min() - .2, b[:, 1].max() + .2, b[:, 2].min() - .2, b[:, 3].max() + .2]
    npz = os.path.join(cfg["out"], "uwb_reads.npz")
    if cfg["uwb"].lower().endswith(".npz"):
        npz = cfg["uwb"]
    elif not os.path.exists(npz) or os.path.getmtime(npz) < os.path.getmtime(cfg["uwb"]):
        part = os.path.join(cfg["out"], "uwb_reads_partial.npz")
        os.replace(cache_reads(cfg["uwb"], part, log), npz)
    U, day0 = load_reads(npz, cfg.get("gone"))
    ends = {}
    for d in (d for v in cfg["cameras"].values() for d in v):
        for f in ("run_settings.json", "counts.csv", "segments.csv", "count_events.csv"):
            if not os.path.exists(os.path.join(d, f)):
                raise FileNotFoundError(2, "not found (run mtt_counts on the video first)", os.path.join(d, f))
    starts = video_offsets(cfg, day0)
    for d in starts:
        with open(os.path.join(d, "run_settings.json"), encoding="utf-8") as fh:
            rs = json.load(fh)
        ends[d] = starts[d] + (rs.get("frames") or 0) / float(rs.get("fps") or 30)
    at = lambda v: (pd.Timestamp(v) - day0).total_seconds()             # noqa: E731
    t0 = np.floor(at(cfg["start"]) if cfg.get("start") else min(starts.values()))
    t1 = np.ceil(at(cfg["stop"]) if cfg.get("stop") else max(ends.values()))
    n = int(t1 - t0)
    if n <= 0:
        raise ValueError("start is not before stop")
    if cfg.get("calibration"):
        with open(cfg["calibration"], encoding="utf-8") as fh:
            cal = json.load(fh)
        off = offset_at(cal, (t0 + t1) / 2)
    elif cfg.get("offset_s") is not None:
        off = float(cfg["offset_s"])
    else:
        raise ValueError("give offset_s (camera clock minus UWB clock) or calibration")
    keep = [i for i in range(len(U.names)) if not (i in U.gone and U.gone[i] <= t0)]
    ev = [ping_evidence(U, i, off, t0, n, boxes, arena) for i in keep]
    E, pings = np.stack([e for e, _ in ev]), np.stack([p for _, p in ev])
    here = np.ones((len(keep), n), bool)
    for a, i in enumerate(keep):
        if i in U.gone:
            here[a, max(int(U.gone[i] - t0), 0):] = False
            E[a, ~here[a]] = 0
    rec = [box_record(cfg["cameras"].get(k, []), t0, n, starts) for k in names]
    S = lambda k: np.stack([r[k] for r in rec])              # noqa: E731
    on = S("on")
    # the masks of all boxes cannot show more animals than there are: where they do, the claim is shared down
    least = S("least")
    over = least.sum(0) > here.sum(0)
    least[:, over] = np.floor(least[:, over] * here.sum(0)[over] / least.sum(0)[over])
    return dict(E=E, pings=pings, here=here, on=on, least=least, most=S("most"), come=door_cost(on, S("come")),
                go=door_cost(on, S("go")), names=[U.names[i] for i in keep], places=["floor", *names], n=n, offset_s=off,
                start=day0 + pd.Timedelta(seconds=float(t0)), over=float(over.mean()))


def run(config, workers: Optional[int] = None, chunk_s: int = 3600, lap_s: int = 600, log: Callable = print, preview=None) -> Dict[str, str]:
    """Solve a stretch in chunks that overlap by ``lap_s`` on each side (the overlap is dropped), several at once."""
    from .. import live_preview
    pv = preview or live_preview.NoPreview()
    cfg = read_config(config)
    os.makedirs(cfg["out"], exist_ok=True)
    pv.status("Reading the tags and the boxes' counts", [])
    D = prepare(cfg, log)
    n, A = D["n"], len(D["names"])
    log(f"{A} animals, {len(D['places']) - 1} boxes, {n / 3600:.2f} h from {D['start']}, clocks {D['offset_s']:.1f} s apart")
    cuts = list(range(0, n, chunk_s))
    if len(cuts) > 1 and n - cuts[-1] < lap_s:
        cuts.pop()
    ends = cuts[1:] + [n]
    keys = ("come", "go", "on", "least", "most")
    span = [(max(a - lap_s, 0), min(b + lap_s, n)) for a, b in zip(cuts, ends)]
    jobs = ((k, D["E"][:, u:v], *(D[q][:, u:v] for q in keys)) for k, (u, v) in enumerate(span))
    place, margin = np.zeros((A, n), np.int8), np.zeros((A, n), np.float32)
    done = np.zeros(n, bool)

    def take(r):
        k, p, g = r
        a, b, u = cuts[k], ends[k], span[k][0]
        place[:, a:b], margin[:, a:b] = p[:, a - u:b - u], g[:, a - u:b - u]
        done[a:b] = True
        if pv.due():
            pv.show(draw(place, margin, done, D))
        pv.status("Location ledger", [f"{done.sum() / 3600:.1f} of {n / 3600:.1f} h solved, "
                                      f"{100 * np.mean(margin[:, done] >= SURE):.0f}% of animal-seconds sure"])
        pv.progress(int(done.sum()), n)
    workers = max(1, min(len(cuts), workers or max(1, min(4, (os.cpu_count() or 2) // 2))))
    if workers == 1:
        for j in jobs:
            take(_chunk(j))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(_chunk, jobs):
                take(r)
    T = stays(place, margin, D["pings"], D["names"], D["places"], D["start"], D["here"])
    paths = {"ledger": os.path.join(cfg["out"], "ledger.csv"), "seconds": os.path.join(cfg["out"], "ledger_seconds.npz"),
             "summary": os.path.join(cfg["out"], "ledger_summary.json")}
    T.to_csv(paths["ledger"], index=False)
    np.savez_compressed(paths["seconds"], place=place, margin=margin, pings=D["pings"].astype(np.int16), here=D["here"], names=np.array(D["names"]),
                        places=np.array(D["places"]), start=np.array(str(D["start"])))
    H = D["here"]
    count = np.stack([((place == z) & H).sum(0) for z in range(1, len(D["places"]))])
    summary = dict(animals=D["names"], places=D["places"], start=str(D["start"]), hours=round(n / 3600, 3), offset_s=D["offset_s"],
                   sure_share={a: round(float(np.mean(margin[i][H[i]] >= SURE)), 3) for i, a in enumerate(D["names"])},
                   box_changes=int(((T.place != "floor")).sum()),
                   seconds_all_seen_animals_placed={z: round(float(np.mean(count[k][D["on"][k]] >= D["least"][k][D["on"][k]])), 3)
                                                    for k, z in enumerate(D["places"][1:]) if D["on"][k].any()},
                   seconds_masks_exceed_the_group=round(D["over"], 4))
    with open(paths["summary"], "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    log(f"{100 * np.mean(margin[H] >= SURE):.0f}% of animal-seconds sure ({SURE:g} nats or more), {summary['box_changes']} box stays")
    return paths


def draw(place, margin, done, D, width: int = 1200) -> np.ndarray:
    """The ledger so far: a lane per animal, a colour per box, pale where not sure."""
    import cv2
    from .uwb_names import COLOURS
    A, n = place.shape
    lane, top = 46, 40
    img = np.full((top + A * lane + 10, width + 90, 3), 24, np.uint8)
    pal = [(70, 70, 70), *COLOURS]
    at = np.minimum((np.arange(width) * n / width).astype(int), n - 1)
    for i in range(A):
        y = top + i * lane
        cv2.putText(img, D["names"][i], (6, y + 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 230, 230), 1, cv2.LINE_AA)
        c = np.array(pal, float)[place[i, at] % len(pal)]
        c[margin[i, at] < SURE] *= .45
        c[~done[at]] = 24
        img[y + 6:y + lane - 6, 84:84 + width] = c.astype(np.uint8)[None]
    x = 84
    for k, p in enumerate(D["places"]):
        cv2.rectangle(img, (x, 12), (x + 16, 28), pal[k % len(pal)], -1)
        cv2.putText(img, p, (x + 22, 26), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1, cv2.LINE_AA)
        x += 90
    return img
