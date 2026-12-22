"""Basic behaviours from tracks alone: what can be told from where each moving animal
was on each frame, and how fast (:mod:`motion_particles` tracks, as ``motion-chases``
saves them, or any table with ``frame``, ``track``, ``x``, ``y``). No model, no labels,
no identities, no postures.

One animal (the actor):

* ``run``    -- at or over the running speed for a second or more
* ``dart``   -- a burst at running speed shorter than that
* ``walk``   -- moving, under the running speed
* ``pause``  -- hardly moving, inside a track (a track ends soon after its animal stops)

Two animals (actor, recipient):

* ``approach`` -- the two close in by some body lengths and end near each other; the actor
  is the one that did more of the closing
* ``leave``    -- the two start near each other and draw apart; the actor did more of it
* ``near``     -- within a body length or so of each other for a second or more (mutual)
* ``follow``   -- the actor moves along the trail the recipient has just made (the trail
  rule of :mod:`trail_chase` with its speed floors lowered), not fast enough for a chase
* ``chase``    -- the chase rule of :func:`trail_chase.chases`

**What it cannot see.** A sitting animal is not a moving patch: huddling, grooming,
sniffing and fights without a pursuit need masks (Mask Tracker). Tracks are pieces: an
animal that stops and starts again is a new track, so nothing here says who an animal
is, and ``near`` ends when both animals stop moving. Thresholds are in body lengths and
seconds, so they carry between cameras and frame rates; apart from the chase rule they
are first settings, not yet checked against hand scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import trail_chase as tc

SOLO = ["run", "dart", "walk", "pause"]
SOCIAL = ["approach", "leave", "near", "follow", "chase"]
KINDS = SOLO + SOCIAL
MUTUAL = {"near"}
# For the review window (behavior_review --ethogram): keys 1-9 in this order.
ETHOGRAM = ["run", "dart", "walk", "pause", "approach", "leave", "near", "follow", "chase"]
# Colours for drawings (BGR, Okabe-Ito): one per kind.
COLOURS = {"run": (0, 159, 230), "dart": (66, 228, 240), "walk": (115, 158, 0), "pause": (150, 150, 150),
           "approach": (233, 180, 86), "leave": (167, 121, 204), "near": (178, 114, 0),
           "follow": (0, 94, 213), "chase": (60, 60, 200)}
EVENT_COLS = ["kind", "frame0", "frame1", "t0_s", "dur_s", "actor", "recipient", "x", "y", "speed_bls",
              "vmax_bls", "recipient_vmax_bls", "path_bl", "min_dist_bl", "pairs"]


@dataclass
class Params:
    """Thresholds, in body lengths (BL) and seconds."""
    run_bls: float = 3.75          # running (the chase rule's running speed)
    walk_bls: float = 0.75         # moving at all; slower is a pause
    run_s: float = 1.0             # a run lasts at least this; a shorter burst is a dart
    dart_s: float = 0.25           # shortest dart
    walk_s: float = 1.0            # shortest walk
    pause_s: float = 1.0           # shortest pause
    gap_s: float = 0.3             # gaps bridged inside one bout
    near_bl: float = 1.5           # near each other: centres this close
    near_s: float = 1.0            # ... for this long
    close_bl: float = 2.0          # an approach ends, and a leave starts, within this
    travel_bl: float = 3.0         # ... and changes the distance by at least this
    closing_bls: float = 0.75      # the distance is changing: at least this fast
    reach_bl: float = 12.0         # pairs further apart than this the whole time are not looked at
    follow_run_bls: float = 1.5    # following: the trail rule with running lowered to this
    follow_path_bl: float = 4.0    # ... and at least this much trail followed
    chase: tc.Rule = field(default_factory=lambda: tc.OPEN)


# Settings by species. Body lengths cover size, not speed: at the same body lengths a second one species may
# be fleeing while another only walks, so the speed thresholds are each species' own. "default" is what the
# first version used. The vole and mouse entries start equal to it: neither has been set against hand scoring
# yet (voles: the lab PC, from Caleb's vole reviews; mice: the home PC, from Summer's scoring and Caleb's mouse
# reviews). The chase rule inside each is trail_chase's, set on mice.
SPECIES: Dict[str, Params] = {"default": Params(), "vole": Params(), "mouse": Params()}


def settings(P: Params, species: str = "default") -> Dict:
    """The settings as plain values, for writing beside the results."""
    d = {k: v for k, v in P.__dict__.items() if k != "chase"}
    return dict(species=species, **d, chase=dict(P.chase.__dict__))


def _bouts(mask: np.ndarray, gap: int, least: int) -> List[tuple]:
    return tc._runs(np.asarray(mask, bool), gap, least)


def _event(kind: str, f0: int, f1: int, fps: float, actor, recipient="", **kw) -> Dict:
    e = dict(kind=kind, frame0=int(f0), frame1=int(f1), t0_s=f0 / fps, dur_s=(f1 - f0 + 1) / fps, actor=int(actor),
             recipient="" if recipient == "" else int(recipient), x=np.nan, y=np.nan, speed_bls=np.nan,
             vmax_bls=np.nan, recipient_vmax_bls=np.nan, path_bl=np.nan, min_dist_bl=np.nan, pairs="")
    e.update(kw)
    return e


def solo_events(tracks: Dict[int, Dict[str, np.ndarray]], body_px: float, fps: float,
                P: Optional[Params] = None) -> List[Dict]:
    """Runs, darts, walks and pauses of every track (prepared: :func:`trail_chase.prepare`)."""
    P = P or Params()
    k = fps / body_px
    gap = tc._n(P.gap_s, fps)
    out = []
    for t, R in tracks.items():
        v = R["v"] * k
        fast, slow = v >= P.run_bls, v < P.walk_bls
        taken = np.zeros(len(v), bool)

        def add(kind, a, b):
            s = slice(a, b + 1)
            out.append(_event(kind, R["f"][a], R["f"][b], fps, t, x=float(R["x"][s].mean()), y=float(R["y"][s].mean()),
                              speed_bls=float(v[s].mean()), vmax_bls=float(v[s].max()),
                              path_bl=float(R["v"][s].sum() / body_px)))

        for a, b in _bouts(fast, gap, tc._n(P.dart_s, fps)):
            add("run" if (b - a + 1) / fps >= P.run_s else "dart", a, b)
            taken[a:b + 1] = True
        for a, b in _bouts(slow & ~taken, gap, tc._n(P.pause_s, fps)):
            add("pause", a, b)
            taken[a:b + 1] = True
        for a, b in _bouts(~fast & ~slow & ~taken, gap, tc._n(P.walk_s, fps)):
            add("walk", a, b)
    return out


def pair_events(tracks: Dict[int, Dict[str, np.ndarray]], body_px: float, fps: float,
                P: Optional[Params] = None) -> List[Dict]:
    """Approaches, leaves and time near each other, for every two tracks seen together."""
    P = P or Params()
    k = fps / body_px
    gap = tc._n(P.gap_s, fps)
    ids = sorted(tracks, key=lambda t: tracks[t]["f"][0])
    out = []
    for i, a in enumerate(ids):
        A = tracks[a]
        for b in ids[i + 1:]:
            B = tracks[b]
            if B["f"][0] > A["f"][-1]:
                break                                           # ids are in order of first frame
            f0, f1 = max(A["f"][0], B["f"][0]), min(A["f"][-1], B["f"][-1])
            if f1 - f0 + 1 < tc._n(0.3, fps):
                continue
            ia, ib = slice(f0 - A["f"][0], f1 - A["f"][0] + 1), slice(f0 - B["f"][0], f1 - B["f"][0] + 1)
            dx, dy = B["x"][ib] - A["x"][ia], B["y"][ib] - A["y"][ia]
            d = np.hypot(dx, dy)
            if d.min() > P.reach_bl * body_px:
                continue
            ux, uy = dx / np.maximum(d, 1e-6), dy / np.maximum(d, 1e-6)
            ca = (A["vx"][ia] * ux + A["vy"][ia] * uy) * k       # a's speed towards b, BL/s
            cb = -(B["vx"][ib] * ux + B["vy"][ib] * uy) * k      # b's speed towards a
            dbl = d / body_px
            mx, my = (A["x"][ia] + B["x"][ib]) / 2, (A["y"][ia] + B["y"][ib]) / 2
            va, vb = A["v"][ia] * k, B["v"][ib] * k

            def meet(kind, s, e, who_a: bool, **kw):
                sl = slice(s, e + 1)
                act, rec, v, vr = (a, b, va, vb) if who_a else (b, a, vb, va)
                out.append(_event(kind, f0 + s, f0 + e, fps, act, rec, x=float(mx[sl].mean()), y=float(my[sl].mean()),
                                  speed_bls=float(v[sl].mean()), vmax_bls=float(v[sl].max()),
                                  recipient_vmax_bls=float(vr[sl].max()), path_bl=float(v[sl].sum() / fps), min_dist_bl=float(dbl[sl].min()), **kw))

            for s, e in _bouts(dbl <= P.near_bl, gap, tc._n(P.near_s, fps)):
                meet("near", s, e, True)
            for sign, kind in ((1.0, "approach"), (-1.0, "leave")):
                rate = sign * (ca + cb)
                for s, e in _bouts(rate >= P.closing_bls, gap, tc._n(0.3, fps)):
                    change = sign * (dbl[s] - dbl[e])
                    near_end = dbl[e] if sign > 0 else dbl[s]
                    if change < P.travel_bl or near_end > P.close_bl:
                        continue
                    sl = slice(s, e + 1)
                    meet(kind, s, e, bool((sign * ca[sl]).sum() >= (sign * cb[sl]).sum()))
    return out


def trail_events(T, tracks: Dict[int, Dict[str, np.ndarray]], body_px: float, fps: float,
                 P: Optional[Params] = None, scene: str = "open") -> List[Dict]:
    """Chases (as :mod:`trail_chase` counts them) and follows: pursuits found with the
    running speed lowered that no chase covers."""
    P = P or Params()
    out = []
    found = tc.box_chases(T, body_px, fps, tc.BOX, tracks) if scene == "box" else tc.chases(T, body_px, fps, P.chase, tracks)
    spans = []

    def add(kind, c):
        top, gap = 0.0, np.inf                 # the fled animal's top speed; the closest the two came
        for le, fo, a, b in c.get("pairs", []):
            L, F = tracks.get(le), tracks.get(fo)
            if L is None or F is None:
                continue
            m = (L["f"] >= a) & (L["f"] <= b)
            if m.any():
                top = max(top, float(L["v"][m].max()) * fps / body_px)
            f0, f1 = max(a, L["f"][0], F["f"][0]), min(b, L["f"][-1], F["f"][-1])
            if f1 >= f0:
                il, jf = slice(f0 - L["f"][0], f1 - L["f"][0] + 1), slice(f0 - F["f"][0], f1 - F["f"][0] + 1)
                gap = min(gap, float(np.hypot(L["x"][il] - F["x"][jf], L["y"][il] - F["y"][jf]).min()) / body_px)
        out.append(_event(kind, c["frame0"], c["frame1"], fps, c["follower"], c["leader"], x=c["x"], y=c["y"],
                          speed_bls=c["speed_bls"], vmax_bls=c["vmax_bls"], path_bl=c["path_bl"],
                          recipient_vmax_bls=top if top > 0 else np.nan, min_dist_bl=gap if np.isfinite(gap) else np.nan,
                          pairs=tc.pairs_text(c.get("pairs", []))))

    for c in found:
        add("chase", c)
        spans.append((c["frame0"], c["frame1"]))
    if scene != "box":
        slow = tc.Rule(**{**P.chase.__dict__, "run_bls": P.follow_run_bls, "min_speed_bls": 0.0,
                          "min_path_bl": P.follow_path_bl})
        for c in tc.group(tc.episodes(tracks, body_px, fps, slow), slow.join_s, fps):
            if c["path_bl"] < slow.min_path_bl or any(c["frame0"] <= b and c["frame1"] >= a for a, b in spans):
                continue
            add("follow", c)
    return out


def events(T, body_px: float, fps: float, P: Optional[Params] = None, scene: str = "open",
           tracks: Optional[Dict] = None) -> List[Dict]:
    """Every behaviour in a table of tracks (``frame``, ``track``, ``x``, ``y``), in time
    order. One dict per bout: kind, frame0, frame1, t0_s, dur_s, actor, recipient (track
    ids; empty for one animal), x, y (where), speed_bls and vmax_bls (the actor's),
    recipient_vmax_bls (two animals: the other's top speed; in a chase, the fled animal's),
    path_bl, min_dist_bl (two animals: the closest they came), pairs (chase and follow: the track pairs)."""
    P = P or Params()
    if tracks is None:
        tracks = tc.prepare(T, body_px, fps, P.chase if scene != "box" else tc.BOX)
    E = solo_events(tracks, body_px, fps, P) + pair_events(tracks, body_px, fps, P) \
        + trail_events(T, tracks, body_px, fps, P, scene)
    return sorted(E, key=lambda e: (e["frame0"], e["frame1"], KINDS.index(e["kind"])))


def summary(E: Sequence[Dict]) -> Dict[str, float]:
    """Bouts and seconds of each kind: ``n_<kind>``, ``s_<kind>``."""
    out: Dict[str, float] = {}
    for kind in KINDS:
        sel = [e for e in E if e["kind"] == kind]
        out["n_" + kind] = len(sel)
        out["s_" + kind] = round(float(sum(e["dur_s"] for e in sel)), 2)
    return out


# ---------------------------------------------------------------- a folder of tracks
def _tracks_path(folder: str, window: str) -> Optional[str]:
    import glob

    p = os.path.join(folder, window + "_tracks.csv")
    if os.path.exists(p):
        return p
    hit = glob.glob(os.path.join(glob.escape(folder), "*", glob.escape(window) + "_tracks.csv"))
    return hit[0] if hit else None


def draw(tracks: Dict[int, Dict[str, np.ndarray]], E: Sequence[Dict], size=(1080, 1920), background=None,
         kinds: Sequence[str] = KINDS) -> np.ndarray:
    """A picture of one stretch: every track in grey, each bout drawn over its actor's
    path in its kind's colour, on ``background`` (dimmed) or black."""
    import cv2

    if background is not None:
        img = (background.astype(np.float32) * 0.35).astype(np.uint8)
    else:
        img = np.zeros((size[0], size[1], 3), np.uint8)
    for R in tracks.values():
        pts = np.stack([R["x"], R["y"]], 1).round().astype(np.int32)
        cv2.polylines(img, [pts], False, (70, 70, 70), 1, cv2.LINE_AA)
    for e in sorted(E, key=lambda e: KINDS.index(e["kind"])):
        if e["kind"] not in kinds or e["kind"] == "pause":
            continue
        for t in ([e["actor"]] if e["kind"] not in MUTUAL else [e["actor"], e["recipient"]]):
            R = tracks.get(t)
            if R is None:
                continue
            m = (R["f"] >= e["frame0"]) & (R["f"] <= e["frame1"])
            if m.sum() > 1:
                pts = np.stack([R["x"][m], R["y"][m]], 1).round().astype(np.int32)
                cv2.polylines(img, [pts], False, COLOURS[e["kind"]], 2 if e["kind"] in SOLO else 3, cv2.LINE_AA)
    y = 28
    for kind in kinds:
        n = sum(1 for e in E if e["kind"] == kind)
        cv2.putText(img, f"{kind} {n}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOURS[kind], 2, cv2.LINE_AA)
        y += 28
    return img


def _frame(video: str, index: int):
    import cv2

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(index)))
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def run(folder: str, out_dir: Optional[str] = None, P: Optional[Params] = None, review: int = 0, seed: int = 0,
        review_kinds: Sequence[str] = SOCIAL, log=print, preview=None, species: str = "default") -> Dict[str, str]:
    """Score every stretch of a ``motion-chases`` folder (its ``windows.csv`` and the
    tracks beside it, or one folder down) and write, in ``out_dir`` (default: the
    folder): ``behaviors.csv`` (one row per bout), ``behavior_windows.csv`` (one row per
    stretch: bouts and seconds of each kind) and, with ``review`` > 0,
    ``behavior_bouts.csv``: that many bouts of each of ``review_kinds``, drawn at random,
    as a :mod:`behavior_review` session. ``species`` names the settings (:data:`SPECIES`;
    ``P`` overrides them); it is written in a ``species`` column of both tables, and the
    settings themselves in ``behavior_settings.json``. ``preview``: a :mod:`fnt.live_preview` window
    that shows each stretch's tracks with the bouts drawn on them."""
    import csv
    import pandas as pd

    import json

    if species not in SPECIES:
        raise ValueError(f"unknown species {species!r}: one of {', '.join(SPECIES)}")
    P = P or SPECIES[species]
    out_dir = out_dir or folder
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "behavior_settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings(P, species), fh, indent=1)
    with open(os.path.join(folder, "windows.csv"), newline="", encoding="utf-8") as fh:
        windows = list(csv.DictReader(fh))
    carry = [k for k in (windows[0] if windows else {}) if k not in ("video", "start_s", "dur_s", "window", "seconds_read",
                                                                     "body_px", "scene", "chases", "species")]
    rows, per = [], []
    for i, w in enumerate(windows):
        p = _tracks_path(folder, w["window"])
        body, scene = float(w.get("body_px") or 0), w.get("scene") or "open"
        fps = None
        E, tracks = [], {}
        if p and body > 0:
            T = pd.read_csv(p).rename(columns={"cx": "x", "cy": "y"})
            if len(T) >= 6:
                from .motion_particles import video_fps
                fps = _FPS.get(w["video"]) or _FPS.setdefault(w["video"], video_fps(w["video"]))
                rule = tc.BOX if scene == "box" else P.chase
                # saved tracks are already stitched and smoothed: do not stitch them again
                tracks = tc.prepare(T, body, fps, tc.Rule(**{**rule.__dict__, "stitch_s": 0.0, "min_track_bl": 0.0}))
                E = events(T, body, fps, P, scene, tracks)
        elif not p:
            log(f"no tracks for {w['window']}: skipped")
        base = dict({k: w.get(k, "") for k in carry}, species=species)
        for e in E:
            rows.append(dict(base, video=w["video"], window=w["window"], tracks_csv=p, **e))
        per.append(dict(base, video=w["video"], start_s=w.get("start_s", ""), dur_s=w.get("dur_s", ""), window=w["window"],
                        seconds_read=w.get("seconds_read", ""), tracks=len(tracks), **summary(E)))
        if preview is not None:
            preview.status(f"Scoring behaviours: stretch {i + 1} of {len(windows)}",
                           [os.path.basename(w["video"]), f"{len(tracks)} tracks, {len(E)} bouts in this stretch",
                            f"{len(rows)} bouts so far"])
            preview.progress(i + 1, len(windows), f"{len(rows)} bouts so far")
            if getattr(preview, "on", False) and preview.due() and tracks:
                first = min(int(R["f"][0]) for R in tracks.values())
                preview.show(draw(tracks, E, background=_frame(w["video"], first)))
        if (i + 1) % 50 == 0 or i + 1 == len(windows):
            log(f"[{i + 1}/{len(windows)}] {len(rows)} bouts")
    paths = {"behaviors": os.path.join(out_dir, "behaviors.csv"),
             "behavior_windows": os.path.join(out_dir, "behavior_windows.csv"),
             "behavior_settings": os.path.join(out_dir, "behavior_settings.json")}

    def save(path, frame):
        tmp = path + ".tmp"
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)

    cols = carry + ["species", "video", "window"] + EVENT_COLS + ["tracks_csv"]
    D = pd.DataFrame(rows, columns=cols)
    save(paths["behaviors"], D.round(3))
    save(paths["behavior_windows"], pd.DataFrame(per))
    if review > 0 and len(D):
        rng = np.random.default_rng(seed)
        pick = np.concatenate([rng.choice(np.flatnonzero((D.kind == k).to_numpy()),
                                          min(review, int((D.kind == k).sum())), replace=False)
                               for k in review_kinds if (D.kind == k).any()] or [np.array([], int)])
        S = D.iloc[rng.permutation(pick)].reset_index(drop=True)
        B = pd.DataFrame(dict(bout_id=range(len(S)), kind=S.kind, focal=S.actor, other=S.recipient, frame0=S.frame0,
                              frame1=S.frame1, dur_s=S.dur_s.round(3), video=S.video, tracks_csv=S.tracks_csv,
                              tracks_h5="", segments="", cx=S.x.round(1), cy=S.y.round(1), pairs=S.pairs))
        paths["behavior_bouts"] = os.path.join(out_dir, "behavior_bouts.csv")
        save(paths["behavior_bouts"], B)
    return paths


_FPS: Dict[str, float] = {}
