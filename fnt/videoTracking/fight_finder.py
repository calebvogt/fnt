"""Candidate fights from motion tracks: two animals locked together and moving hard.

Fights (biting, wrestling) are rare in a roomy arena and short, and they matter. So this casts wide: it lists every
moment that could be one, the most violent first, for a person to look at. It does not decide. What a fight looks like
to a fixed camera (:mod:`motion_particles`):

- two animals become **one patch** (the tracks are flagged ``merged``, or the patch is larger than one animal);
- the patch's centre **stays about where it is** while much of it changes from frame to frame: it turns, and its outline swells
  and shrinks, as the two roll over each other. Two animals that run past or after one another are one patch too, but
  that patch travels, along its own long axis;
- it often **ends with a bolt**: one runs off, or is chased; and it often **starts again** within seconds.

Animals that rest together are not particles at all (nothing moves), so a huddle is not listed, nor is one in which
somebody stretches: too little of the patch changes for too short a time.

    python -m fnt.videoTracking.mask_tracker_cli find-fights --chases <motion-chases folder> [--from ... --to ...]

The folder's tracks must have the patch's shape (``motion-chases`` saves it since 2026-12-30); older ones can be made
again with the same command. Writes ``fights.csv`` (one row per candidate with everything it was ranked on) and
``fight_bouts.csv``, the same list as a :mod:`behavior_review` session.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .trail_chase import SHAPE, _n, _runs


@dataclass
class Params:
    big: float = 1.45            # a patch this many times one animal's area holds two
    gap_s: float = 0.35          # contact broken for less than this goes on
    min_s: float = 0.4           # shortest contact
    moved: float = 0.22          # share of the patch that changes, median over the contact
    path_bls: float = 4.0        # how fast the patch's centre moves along its path (body lengths a second): faster is a
    #                              run together. The path, not the net travel: two that chase round a dish come back to where they began
    turn_dps: float = 90.0       # turning at least this fast, or ...
    swell: float = 0.8           # ... its area changing by this many animals a second
    bolt_bls: float = 5.0        # somebody runs off at this speed ...
    bolt_s: float = 1.5          # ... within this long of the contact's end
    full_s: float = 2.0          # contact this long counts in full
    join_s: float = 4.0          # contacts this close in time ...
    join_bl: float = 5.0         # ... and place are one event


def one_animal(T: pd.DataFrame) -> float:
    """One animal's patch area: the median of unmerged patches on the move."""
    q = T[(T.merged == 0) & (T.speed > 2)]
    q = q if len(q) >= 50 else T[T.merged == 0]
    return float(q.area.median()) if len(q) else 0.0


def contacts(T: pd.DataFrame, body_px: float, fps: float, P: Params = Params(), one: Optional[float] = None) -> List[Dict]:
    """Every stretch of hard contact in a table of tracks (frame, track, cx, cy, speed, merged, area, SHAPE)."""
    one = one or one_animal(T)
    if not one:
        return []
    out = []
    tr = {k: q.sort_values("frame") for k, q in T.groupby("track")}
    for k, q in tr.items():
        f = q.frame.to_numpy()
        two = (q.merged.to_numpy() > 0) | (q.area.to_numpy() > P.big * one)
        seen = np.zeros(f[-1] - f[0] + 1, bool)              # by frame: a track may have holes
        seen[f[two] - f[0]] = True
        for a, b in _runs(seen, _n(P.gap_s, fps), _n(P.min_s, fps)):
            a, b = np.searchsorted(f, [a + f[0], b + f[0]])
            s = slice(a, b + 1)
            dur = (f[b] - f[a] + 1) / fps
            x, y = q.cx.to_numpy()[s], q.cy.to_numpy()[s]
            ang = np.unwrap(2 * q.angle.to_numpy()[s]) / 2
            lon = 1 - np.clip(q.minor.to_numpy()[s] / np.maximum(q.major.to_numpy()[s], 1e-6), 0, 1)     # round patches have no direction
            # steps of a tenth of a second: a frame's flicker is not a turn
            h = _n(.1, fps)
            turn = float((np.abs(ang[h:] - ang[:-h]) * np.minimum(1, 2 * lon[h:])).sum() / h / dur) if len(ang) > h else 0.0
            m = max(1, _n(.2, fps))                              # over fifths of a second: the centre of a tumbling pair jitters
            px, py = x[::m], y[::m]
            path = float(np.hypot(np.diff(px), np.diff(py)).sum() / body_px / max((len(px) - 1) * m / fps, 1e-6)) if len(px) > 1 else 0.0
            ar = q.area.to_numpy()[s] / one
            swell = float(np.abs(ar[h:] - ar[:-h]).sum() / h / dur) if len(ar) > h else 0.0
            out.append(dict(track=int(k), frame0=int(f[a]), frame1=int(f[b]), dur_s=dur, x=float(np.median(x)), y=float(np.median(y)),
                            moved=float(q.moved.iloc[s].median()), turn_dps=np.degrees(turn), swell=swell, size=float(np.median(ar)),
                            path_bls=path))
    # both tracks of a pair carry the same patch: keep the longer
    out.sort(key=lambda c: -c["dur_s"])
    kept: List[Dict] = []
    for c in out:
        if not any(c["frame0"] <= d["frame1"] and d["frame0"] <= c["frame1"] and np.hypot(c["x"] - d["x"], c["y"] - d["y"]) < 1.5 * body_px for d in kept):
            kept.append(c)
    # who runs off, and how fast somebody was going before
    F = {k: q.frame.to_numpy() for k, q in tr.items()}
    for c in kept:
        for name, a, b in (("before_bls", c["frame0"] - _n(1.0, fps), c["frame0"]), ("bolt_bls", c["frame1"], c["frame1"] + _n(P.bolt_s, fps))):
            top, who = 0.0, -1
            for k, q in tr.items():
                i, j = np.searchsorted(F[k], [a, b + 1])
                if j <= i:
                    continue
                w = q.iloc[i:j]
                near = np.hypot(w.cx - c["x"], w.cy - c["y"]) < (2.5 + 8 * np.abs(w.frame - (c["frame1"] if name == "bolt_bls" else c["frame0"])) / fps) * body_px
                v = float(w.speed[near & (w.merged == 0)].max()) if (near & (w.merged == 0)).any() else 0.0
                if v > top:
                    top, who = v, int(k)
            c[name] = top
            if name == "bolt_bls":
                c["runner"] = who if top >= P.bolt_bls else -1
    return sorted(kept, key=lambda c: c["frame0"])


def fights(T: pd.DataFrame, body_px: float, fps: float, P: Params = Params()) -> List[Dict]:
    """The candidates of one table of tracks: contacts that are hard enough, joined into events, each with a ``score``."""
    good = [c for c in contacts(T, body_px, fps, P)
            if c["moved"] >= P.moved and c["path_bls"] <= P.path_bls and (c["turn_dps"] >= P.turn_dps or c["swell"] >= P.swell)]
    ev: List[List[Dict]] = []
    for c in good:
        if ev and c["frame0"] - max(q["frame1"] for q in ev[-1]) <= P.join_s * fps and \
                np.hypot(c["x"] - ev[-1][-1]["x"], c["y"] - ev[-1][-1]["y"]) <= P.join_bl * body_px:
            ev[-1].append(c)
        else:
            ev.append([c])
    out = []
    for g in ev:
        w = np.array([c["dur_s"] for c in g])
        mean = lambda k: float(np.average([c[k] for c in g], weights=w))          # noqa: E731
        on = set().union(*(range(c["frame0"], c["frame1"] + 1) for c in g))      # two pairs at once count once
        d = dict(frame0=g[0]["frame0"], frame1=max(c["frame1"] for c in g), span_s=(max(c["frame1"] for c in g) - g[0]["frame0"] + 1) / fps, contact_s=len(on) / fps,
                 contacts=len(g), x=g[0]["x"], y=g[0]["y"], track=g[0]["track"], runner=g[-1]["runner"], bolt_bls=max(c["bolt_bls"] for c in g),
                 before_bls=g[0]["before_bls"], **{k: mean(k) for k in ("moved", "turn_dps", "swell", "path_bls", "size")})
        # how violent, and whether it broke off in a run or went on in rounds; each part tops out, so no one of them carries
        # a candidate. All of it counts for less when the contact was brief: that is a pair passing, or meeting in a doorway.
        hard = (min(d["moved"] / .5, 1.5) + min(d["turn_dps"] / 270, 1.5) + min(d["swell"] / 2.5, 1.5)
                + (1.0 if any(c["runner"] >= 0 for c in g) else 0.0) + min(.25 * (len(g) - 1), .75) - min(d["path_bls"] / P.path_bls, 1.0))
        d["score"] = max(hard, 0.0) * min(d["contact_s"] / P.full_s, 1.0) ** .5
        out.append(d)
    return out


COLS = ["score", "frame0", "frame1", "t0_s", "t1_s", "span_s", "contact_s", "contacts", "moved", "turn_dps", "swell", "size",
        "path_bls", "before_bls", "bolt_bls", "track", "runner", "x", "y", "tracks_csv"]


def run(folder: str, out_dir: Optional[str] = None, since: Optional[str] = None, until: Optional[str] = None, top: int = 0,
        P: Params = Params(), log: Callable = print, preview=None) -> Dict[str, str]:
    """List a motion-chases folder's candidate fights. ``since``, ``until``: only stretches starting in this span of the camera's
    clock (needs a file_clock column). ``top``: the review list keeps this many of the best (0: all)."""
    from .. import live_preview
    from .motion_particles import video_fps
    pv = preview or live_preview.NoPreview()
    out_dir = out_dir or folder
    W = pd.read_csv(os.path.join(folder, "windows.csv"))
    if since or until:
        if "file_clock" not in W:
            raise ValueError("--from and --to need a file_clock column in windows.csv")
        t = pd.to_datetime(W.file_clock)
        W = W[(t >= (pd.Timestamp(since) if since else t.min())) & (t <= (pd.Timestamp(until) if until else t.max()))]
    end = "_tracks.csv"
    files = {os.path.basename(f)[:-len(end)]: f for p in ("*", "*/*") for f in glob.glob(os.path.join(glob.escape(folder), p + end))}
    carry = [c for c in W.columns if c not in ("video", "start_s", "dur_s", "window", "seconds_read", "body_px", "scene", "chases")]
    rows, old, fps_of = [], 0, {}
    for i, w in enumerate(W.itertuples(index=False)):
        f = files.get(w.window)
        if not f:
            log(f"no tracks for {w.window}: skipped")
            continue
        T = pd.read_csv(f)
        if any(k not in T for k in ("area", *SHAPE)):
            old += 1
            continue
        fps = fps_of.get(w.video) or fps_of.setdefault(w.video, video_fps(w.video, 30.0))
        start = float(w.start_s)
        for d in fights(T, float(w.body_px), fps, P) if len(T) else []:
            r = dict({c: getattr(w, c) for c in carry}, video=w.video, window=w.window, tracks_csv=f, t0_s=d["frame0"] / fps, t1_s=d["frame1"] / fps, **d)
            if "file_clock" in carry:
                r["clock"] = pd.Timestamp(w.file_clock) + pd.Timedelta(seconds=r["t0_s"] - start)
            rows.append(r)
        pv.status("Looking for fights", [str(w.window), f"{len(rows)} candidates so far"])
        pv.progress(i + 1, len(W), f"{len(rows)} candidates")
        if rows and pv.due():
            pv.show(draw(T, rows[-1]))
    if old:
        raise ValueError(f"{old} of {len(W)} stretches were tracked before the patches' shape was saved: run motion-chases on them again")
    D = pd.DataFrame(rows, columns=carry + (["clock"] if "file_clock" in carry else []) + ["video", "window"] + COLS).sort_values("score", ascending=False)
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: os.path.join(out_dir, k + ".csv") for k in ("fights", "fight_bouts")}
    num = D.select_dtypes("number").columns
    D[num] = D[num].round(3)
    D.to_csv(paths["fights"], index=False)
    B = D.head(top) if top else D
    B = B.reset_index(drop=True)
    pd.DataFrame(dict(bout_id=range(len(B)), kind="fight", focal=B.track, other=B.runner, frame0=B.frame0, frame1=B.frame1, dur_s=B.span_s.astype(float).round(3),
                      video=B.video, tracks_csv=B.tracks_csv, tracks_h5="", segments="", cx=B.x.astype(float).round(1), cy=B.y.astype(float).round(1),
                      pairs="")).to_csv(paths["fight_bouts"], index=False)
    log(f"{len(D)} candidate fights in {len(W)} stretches")
    return paths


def draw(T: pd.DataFrame, d: Dict, size: int = 640) -> np.ndarray:
    """One candidate: the patch's ellipse frame by frame, dark to bright, with the tracks around it."""
    import cv2
    q = T[(T.frame >= d["frame0"] - 30) & (T.frame <= d["frame1"] + 45) & (np.hypot(T.cx - d["x"], T.cy - d["y"]) < 6 * T.major.median())]
    img = np.full((size, size, 3), 24, np.uint8)
    k = size / (12 * float(T.major.median()))
    to = lambda x, y: (int((x - d["x"]) * k + size / 2), int((y - d["y"]) * k + size / 2))       # noqa: E731
    for r in q.itertuples():
        inside = d["frame0"] <= r.frame <= d["frame1"]
        v = int(80 + 175 * np.clip((r.frame - d["frame0"]) / max(d["frame1"] - d["frame0"], 1), 0, 1))
        col = (60, int(v * .7), v) if inside else (90, 90, 90)
        cv2.ellipse(img, to(r.cx, r.cy), (max(1, int(r.major * k / 2)), max(1, int(r.minor * k / 2))), float(np.degrees(r.angle)), 0, 360, col, 1, cv2.LINE_AA)
    cv2.putText(img, f"score {d['score']:.1f}  {d['contact_s']:.1f} s", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 1, cv2.LINE_AA)
    return img
