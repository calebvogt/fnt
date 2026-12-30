"""Chases from tracks alone: one animal running along the trail another has just run.

No identities and no postures are needed, only where each moving animal was on each
frame (:mod:`motion_particles` tracks, or any table with ``frame``, ``track``, ``x``,
``y``), so chases can be counted for a whole group.

**Open arena** (:func:`chases`). At a given frame the follower is *on the trail* of the
leader when it is running, is within about a body length of a place the leader ran
through a moment earlier (0.13-1.6 s), and is heading the way the leader was heading
there. Runs of such frames (short gaps bridged) are episodes; episodes of any pair that
follow one another within a few seconds are one chase -- tracks break when an animal
passes under something, so one chase is often several track pairs. A chase counts when
its trail-following path is long enough and the follower fast enough. Animals running
side by side, or at the same time in different places, are never on each other's trail,
however fast they go.

**Box with one way out** (:func:`box_chases`), e.g. a nest box or resource zone seen by
its own camera: a chase there is too short to leave a trail. It counts when two animals
run at once and both leave (their tracks end) within a moment and a couple of body
lengths of each other.

Thresholds are in body lengths and seconds, so they carry between cameras and frame
rates. Defaults are the settings checked against hand scoring of the 2021_8x8 MUP trials
(2026-12-19; 5 trials, 1,298 chase and fight events scored by a person in sampled
10-minute stretches): chases per trial-night from tracks against hers r = 0.84, trial
totals 0.84-1.26 x hers; event by event, about 0.6 of hers are found and about 0.6 of
those found are hers, the rest mostly pursuits she did not score. Fights without a
pursuit are not found: at these resolutions a fight is not told from other contact.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Rule:
    run_bls: float = 3.75        # running: body lengths a second (~0.33 m/s for a mouse)
    trail_bl: float = 0.9        # on the trail: this close to where the leader ran
    sep_bl: float = 14.0         # ... with the leader no further than this away now
    lag_s: float = 1.6           # the trail looked at: from min_lag_s to lag_s behind the leader
    min_lag_s: float = 2 / 15
    heading_cos: float = 0.5     # heading within 60 degrees of the leader's there
    gap_s: float = 0.4           # gaps bridged within an episode
    min_s: float = 8 / 15        # shortest episode
    join_s: float = 8.0          # episodes this close are one chase ...
    pause_s: float = 2.0         # ... but after a pause longer than this only when both animals are the same two
    carry_s: float = 3.0         # the same animal on a new track: it starts within this long of the old one's end,
    carry_bl: float = 8.0        # ... no further than 2 + this x the gap (s) body lengths from where that one ended
    min_path_bl: float = 8.0     # a chase: at least this much trail followed
    min_speed_bls: float = 5.0   # ... at this mean speed
    min_track_bl: float = 2.0    # a track with a shorter path is not a moving animal (a pushed object, flicker)
    stitch_s: float = 10 / 15    # a track starting this soon after another ended, where it was heading, is the same animal
    # Box rule.
    co_memory_s: float = 0.4     # animals dart in turn: one that ran this recently still counts as running
    exit_s: float = 23 / 15      # both leave within this long
    exit_bl: float = 2.0         # ... and this far of each other
    second_bls: float = 5.0      # the slower of the two reaches this speed


OPEN = Rule()
BOX = Rule(trail_bl=1.5, sep_bl=10.0)


def _n(seconds: float, fps: float, least: int = 1) -> int:
    return max(least, int(round(seconds * fps)))


def _runs(c: np.ndarray, gap: int, minlen: int) -> List[Tuple[int, int]]:
    idx = np.where(c)[0]
    if not len(idx):
        return []
    cut = np.where(np.diff(idx) > gap + 1)[0]
    st = np.concatenate([[idx[0]], idx[cut + 1]])
    en = np.concatenate([idx[cut], [idx[-1]]])
    return [(int(a), int(b)) for a, b in zip(st, en) if b - a + 1 >= minlen]


# ---------------------------------------------------------------- tracks
#: The patch's shape, kept with the tracks (:mod:`fight_finder` reads it): its ellipse's long and short axis (px) and
#: angle (radians), and the share of it that has just changed.
SHAPE = ("major", "minor", "angle", "moved")


def prepare(T, body_px: float, fps: float, rule: Rule = OPEN) -> Dict[int, Dict[str, np.ndarray]]:
    """Track rows (``frame``, ``track``, ``x``, ``y``; optionally ``merged``, ``area`` and the patch's
    shape, :data:`SHAPE`) -> {track: arrays f, x, y, vx, vy, v (px per frame), merged, area, ...}: gaps filled,
    tracks that continue one another stitched (under the first one's id), positions
    smoothed, and tracks too short to be a moving animal dropped."""
    T = T.sort_values(["track", "frame"])
    if "merged" not in T:
        T = T.assign(merged=0)
    if "area" not in T:
        T = T.assign(area=0.0)
    dup = T.duplicated(["frame", "x", "y"], keep=False)        # two tracks on one particle: both merged
    T = T.assign(merged=np.where(dup, 1, T.merged))
    shape = all(k in T for k in SHAPE)
    if shape:                                               # an ellipse's angle is the same half a turn on: fill gaps in its double
        T = T.assign(c2=np.cos(2 * T.angle), s2=np.sin(2 * T.angle))
    keep = ("area",) + (("major", "minor", "moved", "c2", "s2") if shape else ())
    tr = {}
    for t, d in T.groupby("track"):
        f = d.frame.to_numpy()
        if len(f) < 4:
            continue
        ff = np.arange(f[0], f[-1] + 1)
        tr[t] = dict(f=ff, x=np.interp(ff, f, d.x.to_numpy(float)), y=np.interp(ff, f, d.y.to_numpy(float)),
                     merged=np.interp(ff, f, d.merged.to_numpy(float)) > 0,
                     **{k: np.interp(ff, f, d[k].to_numpy(float)) for k in keep})
    # Stitch: b starts within stitch_s of a's end, where a's last velocity would have put it.
    ids = sorted(tr, key=lambda t: tr[t]["f"][0])
    nxt, used = {}, set()
    max_gap, back = _n(rule.stitch_s, fps), _n(4 / 15, fps)
    for a in (ids if rule.stitch_s > 0 else []):
        A = tr[a]
        k = min(back, len(A["f"]) - 1)
        vx, vy = (A["x"][-1] - A["x"][-1 - k]) / k, (A["y"][-1] - A["y"][-1 - k]) / k
        best, bd = None, 1e9
        for b in ids:
            if b == a or b in used:
                continue
            g = tr[b]["f"][0] - A["f"][-1]
            if g < 1 or g > max_gap:
                continue
            d = np.hypot(tr[b]["x"][0] - (A["x"][-1] + vx * g), tr[b]["y"][0] - (A["y"][-1] + vy * g))
            if d < 1.2 * body_px + 0.4 * np.hypot(vx, vy) * g and d < bd:
                best, bd = b, d
        if best is not None:
            nxt[a] = best
            used.add(best)
    out = {}
    win = _n(5 / 15, fps) | 1
    for a in ids:
        if a in used:
            continue
        chain = [a]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        f = np.concatenate([tr[c]["f"] for c in chain])
        ff = np.arange(f[0], f[-1] + 1)
        if len(ff) < 6:
            continue
        R = dict(f=ff)
        for key in ("x", "y") + keep:
            R[key] = np.interp(ff, f, np.concatenate([tr[c][key] for c in chain]))
        if shape:
            R["angle"] = np.arctan2(R.pop("s2"), R.pop("c2")) / 2
        R["merged"] = np.interp(ff, f, np.concatenate([tr[c]["merged"] for c in chain]).astype(float)) > 0.5
        ker = np.ones(win) / win
        xs = np.convolve(np.pad(R["x"], win // 2, mode="edge"), ker, "valid")
        ys = np.convolve(np.pad(R["y"], win // 2, mode="edge"), ker, "valid")
        vx, vy = np.gradient(xs), np.gradient(ys)
        R.update(x=xs, y=ys, vx=vx, vy=vy, v=np.hypot(vx, vy))
        if R["v"].sum() < rule.min_track_bl * body_px:
            continue
        out[int(a)] = R
    return out


def tracks_table(tracks: Dict[int, Dict[str, np.ndarray]], fps: float, body_px: float):
    """Prepared tracks as rows (frame, track, cx, cy, speed in body lengths a second,
    merged, area and, when the tracks have it, the patch's :data:`SHAPE`): what
    :mod:`behavior_review` reads to centre its view on a bout."""
    import pandas as pd

    parts = [pd.DataFrame({"frame": R["f"], "track": t, "cx": R["x"], "cy": R["y"],
                           "speed": R["v"] * fps / body_px, "merged": R["merged"].astype(int),
                           "area": R["area"], **{k: R[k] for k in SHAPE if k in R}})
             for t, R in tracks.items()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["frame", "track", "cx", "cy", "speed", "merged", "area", *SHAPE])


# ---------------------------------------------------------------- trail following
def pair_episodes(L: Dict, F: Dict, body_px: float, fps: float, rule: Rule = OPEN) -> List[Dict]:
    """Episodes in which track ``F`` follows the trail of track ``L``."""
    v_run = rule.run_bls * body_px / fps
    lag, min_lag = int(rule.lag_s * fps), _n(rule.min_lag_s, fps)
    min_fr, gap = _n(rule.min_s, fps), _n(rule.gap_s, fps)
    t0, t1 = max(F["f"][0], L["f"][0] + min_lag), min(F["f"][-1], L["f"][-1] + lag)
    if t1 - t0 < min_fr:
        return []
    ft = np.arange(t0, t1 + 1)
    fi = ft - F["f"][0]
    qx, qy, qvx, qvy, qv = F["x"][fi], F["y"][fi], F["vx"][fi], F["vy"][fi], F["v"][fi]
    if (qv >= v_run).sum() < min_fr:
        return []
    ks = np.arange(min_lag, lag + 1)
    li = ft[None, :] - ks[:, None] - L["f"][0]                  # the leader's index a lag earlier
    ok = (li >= 0) & (li < len(L["f"]))
    lic = np.clip(li, 0, len(L["f"]) - 1)
    D = np.hypot(qx[None, :] - L["x"][lic], qy[None, :] - L["y"][lic])
    D[~ok] = 1e9
    D[L["v"][lic] < v_run] = 1e9                                # only where the leader was running
    cols = np.arange(len(ft))
    kk = D.argmin(0)
    d, lk = D[kk, cols], lic[kk, cols]
    cos = (qvx * L["vx"][lk] + qvy * L["vy"][lk]) / np.maximum(qv * L["v"][lk], 1e-6)
    now = ft - L["f"][0]
    has = (now >= 0) & (now < len(L["f"]))
    nowc = np.clip(now, 0, len(L["f"]) - 1)
    sep = np.hypot(qx - L["x"][nowc], qy - L["y"][nowc])        # to the leader now (its last place once it is gone)
    c = (qv >= v_run) & (d <= rule.trail_bl * body_px) & (cos >= rule.heading_cos) & (sep <= rule.sep_bl * body_px)
    out = []
    for a, b in _runs(c, gap, min_fr):
        s = slice(a, b + 1)
        out.append(dict(f0=int(ft[a]), f1=int(ft[b]), dur=(b - a + 1) / fps,
                        path=float(qv[s].sum() / body_px), v_f=float(qv[s].mean() * fps / body_px),
                        vmax=float(qv[s].max() * fps / body_px),
                        merged=bool(F["merged"][fi[s]].any() or L["merged"][nowc[s]][has[s]].any()),
                        x=float(qx[s].mean()), y=float(qy[s].mean())))
    return out


def episodes(tracks: Dict[int, Dict], body_px: float, fps: float, rule: Rule = OPEN) -> List[Dict]:
    """Trail-following episodes of every ordered pair of tracks, in time order."""
    v_run = rule.run_bls * body_px / fps
    min_fr, lag = _n(rule.min_s, fps), int(rule.lag_s * fps)
    fast = [t for t in tracks if (tracks[t]["v"] >= v_run).sum() >= min_fr]
    E = []
    for a in fast:
        for b in fast:
            if a == b:
                continue
            if tracks[b]["f"][0] > tracks[a]["f"][-1] + lag or tracks[b]["f"][-1] < tracks[a]["f"][0]:
                continue
            for e in pair_episodes(tracks[a], tracks[b], body_px, fps, rule):
                e.update(leader=int(a), follower=int(b))
                E.append(e)
    return sorted(E, key=lambda e: (e["f0"], e["f1"]))


def _chase_of(cur: List[Dict], fps: float) -> Dict:
    w = np.array([e["dur"] for e in cur])
    top = max(cur, key=lambda e: e["path"])
    f0, f1 = min(e["f0"] for e in cur), max(e["f1"] for e in cur)
    return dict(frame0=int(f0), frame1=int(f1), span_s=(f1 - f0 + 1) / fps, dur_s=float(w.sum()),
                path_bl=float(sum(e["path"] for e in cur)),
                speed_bls=float(np.average([e["v_f"] for e in cur], weights=w)),
                vmax_bls=float(max(e["vmax"] for e in cur)), n_episodes=len(cur),
                n_pairs=len({(e["leader"], e["follower"]) for e in cur}),
                leader=top["leader"], follower=top["follower"],
                pairs=[(int(e["leader"]), int(e["follower"]), int(e["f0"]), int(e["f1"]))
                       for e in sorted(cur, key=lambda e: e["f0"])],
                merged=bool(any(e["merged"] for e in cur)),
                x=float(np.average([e["x"] for e in cur], weights=w)),
                y=float(np.average([e["y"] for e in cur], weights=w)))


def group(E: List[Dict], join_s: float, fps: float) -> List[Dict]:
    """Episodes (time order) -> spans: episodes that overlap or follow within ``join_s``
    are one, whoever is in them. The leader and follower are those of the longest episode."""
    out: List[Dict] = []
    cur: List[Dict] = []
    end = -1e18
    for e in E:
        if cur and e["f0"] > end + join_s * fps:
            out.append(_chase_of(cur, fps))
            cur = []
        end = e["f1"] if not cur else max(end, e["f1"])
        cur.append(e)
    if cur:
        out.append(_chase_of(cur, fps))
    return out


def _carries_on(t: int, ids, tracks: Dict[int, Dict], body_px: float, fps: float, rule: Rule) -> bool:
    """Is track ``t`` one of ``ids``, or the same animal on a new track (it starts soon
    after one of them ended, near where that one ended)?"""
    if t in ids:
        return True
    T = tracks.get(t)
    if T is None:
        return False
    for s in ids:
        S = tracks.get(s)
        if S is None:
            continue
        gap = T["f"][0] - S["f"][-1]
        if 0 < gap <= rule.carry_s * fps and np.hypot(T["x"][0] - S["x"][-1], T["y"][0] - S["y"][-1]) \
                <= (2.0 + rule.carry_bl * gap / fps) * body_px:
            return True
    return False


def group_pairs(E: List[Dict], tracks: Dict[int, Dict], body_px: float, fps: float, rule: Rule = OPEN) -> List[Dict]:
    """Episodes (time order) -> chases, each with one chaser.

    A chase is one animal's pursuit: every episode in it has the same follower (the same
    track, or its continuation after a break). Episodes that overlap or follow within
    ``pause_s`` are one chase even when the animal chased changes (a chaser that turns
    from one animal to the next without stopping). After a longer pause, up to
    ``join_s``, an episode belongs to the chase only when the chased animal is the same
    too: an animal that chases one, wanders, and then chases another has made two
    chases. The chaser is never also the chased within its chase: an episode that says
    so (the two turning at the end) is dropped."""
    turn = fps * 1.0
    E = [e for e in E if not any(
        o["leader"] == e["follower"] and o["follower"] == e["leader"] and o["path"] > e["path"]
        and o["f0"] <= e["f1"] + turn and e["f0"] <= o["f1"] + turn for o in E)]
    cl: List[Dict] = []
    for e in sorted(E, key=lambda e: (e["f0"], e["f1"])):
        hit = None
        for c in reversed(cl):
            gap = e["f0"] - c["end"]
            if gap > rule.join_s * fps or not _carries_on(e["follower"], c["F"], tracks, body_px, fps, rule):
                continue
            if gap <= rule.pause_s * fps or _carries_on(e["leader"], c["L"], tracks, body_px, fps, rule):
                hit = c
                break
        if hit is None:
            hit = dict(L=set(), F=set(), eps=[], end=e["f1"])
            cl.append(hit)
        hit["L"].add(e["leader"])
        hit["F"].add(e["follower"])
        hit["eps"].append(e)
        hit["end"] = max(hit["end"], e["f1"])
    out = []
    for c in cl:
        out.append(_chase_of(c["eps"], fps))
    return sorted(out, key=lambda c: (c["frame0"], c["frame1"]))


def chases(T, body_px: float, fps: float, rule: Rule = OPEN, tracks: Optional[Dict] = None) -> List[Dict]:
    """Chases of an open arena in a table of tracks. One dict per chase: frame0, frame1,
    span_s, dur_s (time on the trail), path_bl (trail followed, body lengths), speed_bls
    (the follower's mean speed), vmax_bls, n_episodes, n_pairs, leader, follower (track
    ids, as in :func:`prepare`), merged (the two touched), x, y (where)."""
    if tracks is None:
        tracks = prepare(T, body_px, fps, rule)
    found = group_pairs(episodes(tracks, body_px, fps, rule), tracks, body_px, fps, rule)
    return [dict(c, kind="chase") for c in found
            if c["path_bl"] >= rule.min_path_bl and c["speed_bls"] >= rule.min_speed_bls]


# ---------------------------------------------------------------- a box with one way out
def box_chases(T, body_px: float, fps: float, rule: Rule = BOX, tracks: Optional[Dict] = None) -> List[Dict]:
    """Chases in a small box with one way out: two animals run at once (or one runs the
    other's trail) and both leave within a moment of each other, close together. Same
    fields as :func:`chases` where they apply (leader: the faster, follower: the other)."""
    if tracks is None:
        tracks = prepare(T, body_px, fps, rule)
    if len(tracks) < 2:
        return []
    v_run = rule.run_bls * body_px / fps
    f_min = min(R["f"][0] for R in tracks.values())
    nf = max(R["f"][-1] for R in tracks.values()) - f_min + 1
    ids = [t for t in tracks if (tracks[t]["v"] >= v_run).sum() >= _n(0.2, fps)]
    spans: List[Tuple[int, int]] = []
    if len(ids) >= 2:
        run = np.zeros((len(ids), nf), bool)
        for i, t in enumerate(ids):
            run[i, tracks[t]["f"] - f_min] = tracks[t]["v"] >= v_run
        rr = run.copy()
        for s in range(1, _n(rule.co_memory_s, fps) + 1):
            rr[:, s:] |= run[:, :-s]
        spans += [(a + f_min, b + f_min) for a, b in _runs(rr.sum(0) >= 2, _n(0.4, fps), _n(4 / 15, fps))]
    spans += [(c["frame0"], c["frame1"]) for c in group(episodes(tracks, body_px, fps, rule), 1.5, fps)]
    if not spans:
        return []
    spans.sort()
    joined = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= joined[-1][1] + int(2.0 * fps):
            joined[-1][1] = max(joined[-1][1], b)
        else:
            joined.append([a, b])
    pad, late = _n(8 / 15, fps), _n(rule.exit_s, fps)
    out = []
    for a, b in joined:
        act = []
        for t, R in tracks.items():
            m = (R["f"] >= a - pad) & (R["f"] <= b + pad)
            if m.sum() >= 3 and (R["v"][m] >= v_run).any():
                act.append((float(R["v"][m].max()), t, R, m))
        if len(act) < 2:
            continue
        act.sort(key=lambda x: -x[0])
        ends = [(R["f"][-1], R["x"][-1], R["y"][-1]) for _, _, R, _ in act if a - pad <= R["f"][-1] <= b + late]
        together = any(abs(p[0] - q[0]) <= late and np.hypot(p[1] - q[1], p[2] - q[2]) <= rule.exit_bl * body_px
                       for i, p in enumerate(ends) for q in ends[i + 1:])
        v2 = act[1][0] * fps / body_px
        if not together or v2 < rule.second_bls:
            continue
        xs = np.concatenate([R["x"][m] for _, _, R, m in act[:2]])
        ys = np.concatenate([R["y"][m] for _, _, R, m in act[:2]])
        out.append(dict(kind="chase", frame0=int(a), frame1=int(b), span_s=(b - a + 1) / fps,
                        dur_s=(b - a + 1) / fps, path_bl=float(sum(R["v"][m].sum() for _, _, R, m in act) / body_px),
                        speed_bls=float(v2), vmax_bls=float(act[0][0] * fps / body_px), n_episodes=1,
                        n_pairs=1, leader=int(act[0][1]), follower=int(act[1][1]),
                        pairs=[(int(act[0][1]), int(act[1][1]), int(a), int(b))],
                        merged=bool(any(R["merged"][m].any() for _, _, R, m in act)),
                        x=float(xs.mean()), y=float(ys.mean())))
    return out


# ---------------------------------------------------------------- from a behaviour window's rows
def chases_from_rows(rows: List[Dict], fps: float, rule: Rule = OPEN) -> List[Dict]:
    """Trail chases among the animals of a :mod:`behavior_features` window (its track
    rows: ``t``, ``track``, ``cx``, ``cy``, ``body_ref``). Frames in the result are
    window indices (``t``)."""
    import pandas as pd

    if not rows:
        return []
    rows = [r for r in rows if r.get("cx") not in (None, "") and r.get("cy") not in (None, "")]
    body = [float(r["body_ref"]) for r in rows if r.get("body_ref") not in (None, "")]
    body_px = float(np.median(body)) if body else 0.0
    if not body_px > 0:
        return []
    T = pd.DataFrame({"frame": [int(r["t"]) for r in rows], "track": [int(r["track"]) for r in rows],
                      "x": [float(r["cx"]) for r in rows], "y": [float(r["cy"]) for r in rows],
                      "merged": [int(float(r.get("merged") or 0)) for r in rows],
                      "area": [float(r.get("area") or 0) for r in rows]})
    # Mask tracks are already whole animals: no stitching across ids, and none dropped as too short.
    plain = Rule(**{**rule.__dict__, "stitch_s": 0.0, "min_track_bl": 0.0})
    return chases(T, body_px, fps, plain)


# ---------------------------------------------------------------- counting chases in videos
PIECE_S = 600.0      # a long stretch is tracked in pieces this long
OVERLAP_S = 8.0      # ... each starting this much early, so a chase on a boundary is seen whole by one of them
PIECE_IDS = 100000   # track ids of piece k are offset by k times this
CHASE_COLS = ["video", "window", "frame0", "frame1", "t0_s", "t1_s", "span_s", "dur_s", "path_bl", "speed_bls",
              "vmax_bls", "n_episodes", "n_pairs", "leader", "follower", "merged", "x", "y", "tracks_csv", "pairs"]


# ---------------------------------------------------------------- watching a count
class Watch:
    """Draws a count on a :mod:`fnt.live_preview` window as it runs: every moving animal
    (its patch, and the trail of its last two seconds; orange when it is running, grey
    when slower) and the chases seen so far in this stretch (a blue ring where each
    happened, with its number).

    The chases shown are found by running the rule on the last half minute of tracks
    every few seconds, so they appear a moment after they happen. They are for the eye
    only: the count is made from the whole stretch's tracks when it ends."""

    LOOK_S, EVERY_S, TRAIL_S = 30.0, 3.0, 2.0
    RUN, SLOW, CHASE = (0, 159, 230), (150, 150, 150), (233, 180, 86)        # BGR: orange, grey, sky blue

    def __init__(self, preview, P, scene: str, f0: int, f1: int, lines: Optional[List[str]] = None,
                 run: Optional[Tuple[int, int, int]] = None):
        self.run = run                            # (this stretch's place, stretches in all, chases before it)
        self._outline = None
        self.pv, self.P, self.scene, self.f0, self.f1 = preview, P, scene, int(f0), int(f1)
        self.rule, self.find = (BOX, box_chases) if scene == "box" else (OPEN, chases)
        self.lines = list(lines or [])
        self.seen: List[Dict] = []                # chases shown so far: frame0, frame1, x, y
        self.piece()

    def piece(self):
        """A new piece of the stretch: its tracker starts again."""
        self.trails: Dict[int, List[Tuple[int, float, float]]] = {}
        self._ptr, self._next_look = 0, None

    def __call__(self, fi, img, det, eng, trk):
        fps = self.P.fps
        full = eng.to_frame(det) if len(det) else det
        keep = int(self.TRAIL_S * fps)
        for tid, j, _merged in trk.last:
            tr = self.trails.setdefault(tid, [])
            tr.append((fi, float(full[j, 0]), float(full[j, 1])))
            del tr[:-keep]
        if fi % 15 == 0:
            for tid in [t for t, tr in self.trails.items() if tr[-1][0] < fi - 2 * self.P.max_miss]:
                del self.trails[tid]
        if self._next_look is None:
            self._next_look = fi + int(self.EVERY_S * fps)
        if fi >= self._next_look:
            self._next_look = fi + int(self.EVERY_S * fps)
            self._look(fi, eng, trk)
        if self.pv.due():
            self._draw(fi, img, full, eng, trk)

    def _look(self, fi, eng, trk):
        import pandas as pd
        from . import motion_particles as mp

        rows, lo = trk.rows, fi - int(self.LOOK_S * self.P.fps)
        while self._ptr < len(rows) and rows[self._ptr][0] < lo:
            self._ptr += 1
        if len(rows) - self._ptr < 6:
            return
        T = pd.DataFrame(rows[self._ptr:], columns=mp.COLS)
        cols = mp.COLS[2:10] + mp.COLS[11:]
        T[cols] = eng.to_frame(T[cols].to_numpy(np.float64))
        T[["frame", "track", "merged"]] = T[["frame", "track", "merged"]].astype(int)
        try:
            found = self.find(T, self.P.body_px, self.P.fps, self.rule)
        except Exception:                                    # the preview must never stop a count
            return
        for c in found:
            for s in self.seen:
                if c["frame0"] <= s["frame1"] and c["frame1"] >= s["frame0"]:
                    s["frame0"], s["frame1"] = min(s["frame0"], c["frame0"]), max(s["frame1"], c["frame1"])
                    break
            else:
                self.seen.append(dict(frame0=c["frame0"], frame1=c["frame1"], x=c["x"], y=c["y"]))

    def _draw(self, fi, img, full, eng, trk):
        import cv2

        P, fps = self.P, self.P.fps
        pic = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        k = max(1, int(round(pic.shape[0] / 540)))
        if self._outline is None and eng.box is not None:     # where it looks: the ROI's outline, once
            x0, y0, x1, y1 = eng.box
            if eng.keep is None:
                self._outline = [np.array([[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]], np.int32)]
            else:
                m = cv2.resize(eng.keep, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
                self._outline = [c.reshape(-1, 2) + (x0, y0) for c in
                                 cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        if self._outline:
            cv2.polylines(pic, self._outline, True, (110, 110, 110), k, cv2.LINE_AA)
        running = 0
        for tid, j, _merged in trk.last:
            tr = self.trails.get(tid) or []
            n = min(len(tr), max(2, int(round(0.2 * fps))))
            v = 0.0
            if n >= 2 and tr[-1][0] > tr[-n][0]:
                v = np.hypot(tr[-1][1] - tr[-n][1], tr[-1][2] - tr[-n][2]) / (tr[-1][0] - tr[-n][0]) * fps / P.body_px
            fast = v >= self.rule.run_bls
            running += fast
            col = self.RUN if fast else self.SLOW
            if len(tr) >= 2:
                cv2.polylines(pic, [np.array([(p[1], p[2]) for p in tr], np.int32)], False, col, k, cv2.LINE_AA)
            x, y, _a, major, minor, ang = (float(q) for q in full[j, :6])
            cv2.ellipse(pic, (int(x), int(y)), (max(2, int(major / 2)), max(2, int(minor / 2))),
                        float(np.degrees(ang)), 0, 360, col, k, cv2.LINE_AA)
            if fast:
                cv2.putText(pic, f"{v:.1f}", (int(x + major / 2 + 3 * k), int(y - 3 * k)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45 * k, col, k, cv2.LINE_AA)
        for n, s in enumerate(self.seen, 1):
            new = fi - s["frame1"] < 4 * fps
            r = int((1.6 if new else 1.0) * P.body_px)
            cv2.circle(pic, (int(s["x"]), int(s["y"])), r, self.CHASE, (2 if new else 1) * k, cv2.LINE_AA)
            cv2.putText(pic, f"chase {n}" if new else str(n), (int(s["x"]) + r + 2 * k, int(s["y"]) + 4 * k),
                        cv2.FONT_HERSHEY_SIMPLEX, (0.6 if new else 0.45) * k, self.CHASE, k, cv2.LINE_AA)
        if eng.box is not None:                               # fill the window with the part that is looked at
            x0, y0, x1, y1 = eng.box
            pad = int(P.body_px)
            pic = pic[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        self.pv.show(pic)
        done, span = fi - self.f0, max(1, self.f1 - self.f0)
        if self.run:
            i, n, before = self.run
            self.pv.progress(i + min(1.0, done / span), n, f"{before + len(self.seen)} chases so far")
        self.pv.status(None, self.lines + [
            f"at {fi / fps:,.0f} s of the video  ({_mmss(done / fps)} of {_mmss(span / fps)} of this stretch)",
            f"moving animals now: {len(trk.last)}   running ({self.rule.run_bls:g} body lengths/s or more): {running}",
            f"chases seen in this stretch so far: {len(self.seen)}   (the count is made when the stretch ends)",
            "orange: running, with its speed in body lengths/s   grey: moving slower   blue ring: a chase"])


def _mmss(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 60}:{s % 60:02d}"


def pairs_text(pairs) -> str:
    """A chase's episodes as text for a table: ``leader>follower@frame0-frame1`` joined
    by ``;``. A chase is often several pairs of tracks one after another (tracks break
    under cover), and this says which two to mark at each moment."""
    return ";".join(f"{le}>{fo}@{a}-{b}" for le, fo, a, b in pairs)


def parse_pairs(text: str) -> List[Tuple[int, int, int, int]]:
    out = []
    for part in (text or "").split(";"):
        try:
            who, when = part.split("@")
            le, fo = who.split(">")
            a, b = when.split("-")
            out.append((int(le), int(fo), int(a), int(b)))
        except ValueError:
            continue
    return out


def add_pairs(folder: str) -> int:
    """Fill the ``pairs`` column of a ``motion-chases`` folder counted before there was
    one, from its saved tracks (no video is read). Returns the chases filled."""
    import csv
    import pandas as pd

    def load(name):
        p = os.path.join(folder, name)
        with open(p, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            return list(rd), list(rd.fieldnames or [])

    chases_, ccols = load("chases.csv")
    bouts, bcols = load("bouts.csv")
    wins = {r["window"]: r for r in load("windows.csv")[0]}
    cache: Dict[str, List[Dict]] = {}
    n = 0
    for i, c in enumerate(chases_):
        if c.get("pairs"):
            continue
        w, path = wins.get(c.get("window", ""), {}), c.get("tracks_csv", "")
        if not path or not os.path.exists(path) or not w.get("body_px"):
            continue
        body, box = float(w["body_px"]), w.get("scene") == "box"
        if path not in cache:
            T = pd.read_csv(path).rename(columns={"cx": "x", "cy": "y"})
            from .motion_particles import video_fps
            fps = video_fps(c["video"])
            rule = Rule(**{**(BOX if box else OPEN).__dict__, "stitch_s": 0.0, "min_track_bl": 0.0})
            tr = prepare(T, body, fps, rule) if len(T) >= 6 else {}
            cache[path] = episodes(tr, body, fps, rule) if tr else []
        f0, f1 = int(c["frame0"]), int(c["frame1"])
        mine = [(e["leader"], e["follower"], e["f0"], e["f1"]) for e in cache[path] if e["f1"] >= f0 and e["f0"] <= f1]
        if not mine:
            mine = [(int(c["leader"]), int(c["follower"]), f0, f1)]
        c["pairs"] = pairs_text(mine)
        if i < len(bouts):
            bouts[i]["pairs"] = c["pairs"]
        n += 1
    for name, rows, cols in (("chases.csv", chases_, ccols), ("bouts.csv", bouts, bcols)):
        cols = cols + ["pairs"] if "pairs" not in cols else cols
        tmp = os.path.join(folder, name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        os.replace(tmp, os.path.join(folder, name))
    return n


def recount(folder: str, out_dir: str, rule: Optional[Rule] = None, log=print) -> Dict[str, str]:
    """Count a ``motion-chases`` folder again from its saved tracks (no video is read),
    with the rules as they are now or ``rule``: ``chases.csv``, ``windows.csv`` and
    ``bouts.csv`` in ``out_dir``. For trying a change of rule on stretches already
    tracked. The saved tracks are already stitched and cleaned, so those two steps are
    not repeated."""
    import csv
    import pandas as pd
    from .motion_particles import video_fps

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(folder, "windows.csv"), newline="", encoding="utf-8") as fh:
        wins = list(csv.DictReader(fh))
    all_chases: List[Dict] = []
    fps_of: Dict[str, float] = {}
    for w in wins:
        path = os.path.join(folder, w["window"] + "_tracks.csv")
        box = w.get("scene") == "box"
        base = rule or (BOX if box else OPEN)
        r = Rule(**{**base.__dict__, "stitch_s": 0.0, "min_track_bl": 0.0})
        found: List[Dict] = []
        if os.path.exists(path):
            T = pd.read_csv(path).rename(columns={"cx": "x", "cy": "y"})
            fps = fps_of.setdefault(w["video"], video_fps(w["video"]))
            raw: List[Dict] = []
            for _, Tp in T.groupby(T.track // PIECE_IDS):       # as tracked: piece by piece (pieces overlap by a few seconds)
                if len(Tp) >= 6:
                    raw += (box_chases if box else chases)(Tp, float(w["body_px"]), fps, r)
            for c in sorted(raw, key=lambda c: (c["frame0"], c["frame1"])):
                if not found or c["frame0"] > found[-1]["frame1"]:      # the overlap shows a chase twice: keep the first
                    found.append(c)
            for c in found:
                c.update({k: v for k, v in w.items() if k not in ("chases", "seconds_read", "body_px", "scene")},
                         t0_s=c["frame0"] / fps, t1_s=c["frame1"] / fps, tracks_csv=os.path.abspath(path),
                         pairs=pairs_text(c.get("pairs", [])))
        w["chases"] = len(found)
        all_chases += found
    extra = [k for k in (wins[0] if wins else {}) if k not in ("video", "start_s", "dur_s", "window", "seconds_read",
                                                             "body_px", "scene", "chases")]
    paths = {k: os.path.join(out_dir, k + ".csv") for k in ("chases", "windows", "bouts")}
    for key, cols, rows in (
            ("chases", extra + CHASE_COLS, all_chases), ("windows", list(wins[0]) if wins else [], wins),
            ("bouts", BOUT_COLS_OUT, [_bout(i, c) for i, c in enumerate(all_chases)])):
        with open(paths[key], "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, cols, extrasaction="ignore")
            wr.writeheader()
            for row in rows:
                wr.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    log(f"{len(all_chases)} chases in {len(wins)} windows -> {out_dir}")
    return paths


BOUT_COLS_OUT = ["bout_id", "kind", "focal", "other", "frame0", "frame1", "dur_s", "video", "tracks_csv", "tracks_h5",
                 "segments", "cx", "cy", "pairs"]


def _bout(i: int, c: Dict) -> Dict:
    return dict(bout_id=i, kind="chase", focal=c["follower"], other=c["leader"], frame0=c["frame0"],
                frame1=c["frame1"], dur_s=c["span_s"], video=c["video"], tracks_csv=c.get("tracks_csv", ""),
                tracks_h5="", segments="", cx=c["x"], cy=c["y"], pairs=c.get("pairs", ""))


def count_window(video: str, start_s: float, dur_s: Optional[float], P, scene: str = "open", roi=None,
                 exclude=(), progress=None, tracks_out: Optional[str] = None, preview=None,
                 preview_lines: Optional[List[str]] = None,
                 preview_run: Optional[Tuple[int, int, int]] = None) -> Tuple[List[Dict], int]:
    """Chases in ``dur_s`` seconds of ``video`` from ``start_s`` (None: to the end), by
    motion particles (``P``: :class:`motion_particles.Params`). ``scene``: "open" (an
    arena: :func:`chases`) or "box" (:func:`box_chases`). Returns (chases, frames read);
    with ``tracks_out`` the prepared tracks are written there (frame, track, cx, cy, ...).
    ``preview``: a :mod:`fnt.live_preview` window to draw the tracking on as it runs
    (:class:`Watch`); ``preview_lines`` are written above its own lines, and
    ``preview_run`` (this stretch's place, stretches in all, chases before it) lets its
    progress bar cover a whole run."""
    import cv2
    import pandas as pd
    from . import motion_particles as mp

    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    fps = P.fps
    f0 = int(round(start_s * fps))
    f1 = total if dur_s is None else min(total or 10 ** 12, f0 + int(round(dur_s * fps)))
    rule, find = (BOX, box_chases) if scene == "box" else (OPEN, chases)
    piece, lap = int(round(PIECE_S * fps)), int(round(OVERLAP_S * fps))
    found: List[Dict] = []
    kept_tracks = []
    read = 0
    a = f0
    watch = Watch(preview, P, scene, f0, f1, preview_lines, preview_run) \
        if getattr(preview, "on", False) and f1 > f0 else None
    while a < f1:
        b = min(f1, a + piece)
        s = max(f0, a - lap) if a > f0 else a
        if watch is not None:
            watch.piece()
        T, n = mp.track_window(video, s, b - s, P, roi, exclude,
                               progress=(lambda i, m, base=read: progress(base + i, f1 - f0)) if progress else None,
                               watch=watch)
        read += max(0, n - (a - s))
        if len(T) >= 6:
            tracks = prepare(T, P.body_px, fps, rule)
            found += [dict(c, _piece=len(kept_tracks)) for c in find(T, P.body_px, fps, rule, tracks)]
            tab = tracks_table(tracks, fps, P.body_px)
            tab["track"] += len(kept_tracks) * PIECE_IDS      # track ids start again in every piece: keep them apart
            kept_tracks.append(tab if tracks_out else None)
        if n < b - s:
            break
        a = b
    found.sort(key=lambda c: (c["frame0"], c["frame1"]))
    out: List[Dict] = []
    for c in found:                      # the overlap of two pieces shows a chase twice: keep the first
        if out and c["frame0"] <= out[-1]["frame1"]:
            continue
        c = dict(c, video=video, t0_s=c["frame0"] / fps, t1_s=c["frame1"] / fps)
        k = c.pop("_piece")
        c["leader"], c["follower"] = c["leader"] + k * PIECE_IDS, c["follower"] + k * PIECE_IDS
        c["pairs"] = pairs_text([(le + k * PIECE_IDS, fo + k * PIECE_IDS, a, b) for le, fo, a, b in c.get("pairs", [])])
        out.append(c)
    if tracks_out:
        tab = pd.concat(kept_tracks, ignore_index=True) if kept_tracks else tracks_table({}, fps, P.body_px)
        tmp = tracks_out + ".tmp"
        tab.round(2).to_csv(tmp, index=False)
        os.replace(tmp, tracks_out)
    return out, read


def read_windows(path: str) -> List[Dict]:
    """A windows table: columns ``video``, ``start_s``, ``dur_s`` (empty: to the end);
    any other columns (trial, night, ...) are carried to the outputs."""
    import csv

    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [dict(r) for r in csv.DictReader(fh) if (r.get("video") or "").strip()]


def _check_name_fits(out_dir: str, video_name: str) -> None:
    """Stop before any video is read when the longest tracks file could not be written:
    Windows refuses paths past 259 characters, and a run would find out only after
    tracking its first window."""
    path = os.path.join(os.path.abspath(out_dir), video_name + "_0000000_tracks.csv.tmp")
    try:
        with open(path, "w", encoding="utf-8"):
            pass
        os.remove(path)
    except OSError as e:
        raise RuntimeError(f"cannot write the tracks files in this output folder: the path is {len(path)} characters "
                           f"and Windows allows 259. Give --out a shorter folder.\n  {path}" if len(path) > 259
                           else f"cannot write in the output folder: {e}") from e


def run(windows: List[Dict], out_dir: str, body_px: Optional[float] = None, scene: str = "open", roi=None,
        exclude=(), tracks: bool = True, log=print, preview=None) -> Dict[str, str]:
    """Count chases in every window (dicts with ``video``, ``start_s``, ``dur_s``) and
    write, in ``out_dir``: ``chases.csv`` (one row per chase), ``windows.csv`` (one row per
    window with its count), ``bouts.csv`` (the chases as a :mod:`behavior_review`
    session) and, with ``tracks``, each window's tracks. Windows already counted (listed
    in ``windows.csv``) are skipped, so a stopped run picks up where it left off.
    ``preview``: a :mod:`fnt.live_preview` window that shows the tracking as it runs."""
    import csv
    from . import motion_particles as mp

    os.makedirs(out_dir, exist_ok=True)
    if tracks and windows:
        _check_name_fits(out_dir, max((os.path.splitext(os.path.basename(w["video"].strip()))[0] for w in windows), key=len))
    paths = {k: os.path.join(out_dir, k + ".csv") for k in ("chases", "windows", "bouts")}
    extra = [k for k in (windows[0] if windows else {}) if k not in ("video", "start_s", "dur_s")]

    def load(p):
        if not os.path.exists(p):
            return []
        with open(p, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def save(p, cols, rows):
        tmp = p + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: (round(v, 3) if isinstance(v, float) else v) for c, v in r.items()})
        os.replace(tmp, p)

    done, all_chases = load(paths["windows"]), load(paths["chases"])
    seen = {(r["video"], r["start_s"], r["dur_s"]) for r in done}
    body: Dict[str, float] = {}
    for i, w in enumerate(windows):
        video = w["video"].strip()
        start = float(w.get("start_s") or 0)
        dur = float(w["dur_s"]) if str(w.get("dur_s") or "").strip() else None
        key = (video, str(start), "" if dur is None else str(dur))
        if key in seen:
            continue
        fps = mp.video_fps(video)
        if body_px:
            bl = float(body_px)
        else:
            from .frame_activity import camera_key
            cam = "|".join(camera_key(video))
            if cam not in body:
                guess = mp.estimate_body_px(video, int(start * fps), int(60 * fps), roi_for(roi, video), exclude)
                if guess is None:
                    raise RuntimeError(f"could not guess the body length from {video}: give --body-px")
                body[cam] = guess
                log(f"body length guessed at {guess:.0f} px for {os.path.basename(video)} (check it; --body-px sets it)")
            bl = body[cam]
        P = mp.Params(fps=fps, body_px=bl)
        name = f"{os.path.splitext(os.path.basename(video))[0]}_{int(round(start * fps))}"
        tr_path = os.path.join(out_dir, name + "_tracks.csv") if tracks else None
        if preview is not None:
            preview.status(f"Counting chases: stretch {i + 1} of {len(windows)}", [os.path.basename(video)])
            preview.progress(i, len(windows), f"{len(all_chases)} chases so far")
        found, read = count_window(video, start, dur, P, scene, roi_for(roi, video), exclude, tracks_out=tr_path,
                                   preview=preview, preview_run=(i, len(windows), len(all_chases)),
                                   preview_lines=[os.path.basename(video), f"body length {bl:.0f} px, "
                                                  f"{'box' if scene == 'box' else 'open arena'} rule"])
        for c in found:
            c.update({k: w.get(k, "") for k in extra}, window=name, tracks_csv=tr_path or "")
        all_chases += found
        done.append(dict({k: w.get(k, "") for k in extra}, video=video, start_s=key[1], dur_s=key[2], window=name,
                         seconds_read=round(read / fps, 1), body_px=round(bl, 1), scene=scene, chases=len(found)))
        seen.add(key)
        save(paths["chases"], extra + CHASE_COLS, all_chases)
        save(paths["windows"], extra + ["video", "start_s", "dur_s", "window", "seconds_read", "body_px", "scene", "chases"], done)
        log(f"[{i + 1}/{len(windows)}] {name}: {len(found)} chases in {read / fps:.0f} s")
        if preview is not None:
            preview.progress(i + 1, len(windows), f"{len(all_chases)} chases so far")
    bouts = [dict(bout_id=i, kind="chase", focal=c["follower"], other=c["leader"], frame0=c["frame0"],
                  frame1=c["frame1"], dur_s=c["span_s"], video=c["video"], tracks_csv=c.get("tracks_csv", ""),
                  tracks_h5="", segments="", cx=c["x"], cy=c["y"], pairs=c.get("pairs", ""))
             for i, c in enumerate(all_chases)]
    save(paths["bouts"], ["bout_id", "kind", "focal", "other", "frame0", "frame1", "dur_s", "video", "tracks_csv",
                          "tracks_h5", "segments", "cx", "cy", "pairs"], bouts)
    return paths


def roi_for(roi, video: str):
    """``roi`` for one video: an ``mtt_roi.ROI`` may hold per-trial outlines."""
    return roi.for_source(video) if roi is not None and hasattr(roi, "for_source") else roi
