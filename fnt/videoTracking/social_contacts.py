"""Who huddles with whom, and for how long: still contact groups in the boxes, with the location ledger's names.

A huddle needs no behaviour model. It is a group of touching animals that stays put, and the box's camera shows that
(``mtt_counts``: groups of touching masks, how many animals each holds, where it is each second). Who is in it comes from
the location ledger (``social_ledger``): the animals that are in that box at that second.

For each second and box:

- a **huddle** is a contact group of two or more animals whose centre has moved less than ``STILL`` of a body length
  over the last ten seconds. Two animals must be **seen** in it (two masks, or the area of more than one): the count
  also gives a group the animals it knows to be in the box and cannot see, and one vole asleep beside a hidden one is
  no huddle. Brief stirring (``BRIDGE_S``) does not end it, and it counts from ``MIN_S`` on;
- its members are **sure** when the group is the only one in the box, holds as many animals as the ledger has there, and
  the ledger is sure of each of them. Otherwise (another vole beside the pile, one behind the hide, a doubtful tag)
  the animals in the box are **possible** members and are written as that, never as sure.

    python -m fnt.videoTracking.mask_tracker_cli social-contacts --config ledger.json      (after location-ledger)

Writes into the ledger's folder:

    huddles.csv         one row per huddle: box, start, stop, seconds, size (median animals), sure, members, possible
    huddle_pairs.csv    one row per pair of animals and huddle: seconds sure, seconds possible
    pair_totals.csv     one row per pair: hours sure, hours possible, hours in one box, hours both tags were heard, and
                        the share of heard time huddled (sure)
    huddle_bouts.csv    the huddles as a :mod:`behavior_review` session: the pile outlined, its members' names above it
"""
from __future__ import annotations

import itertools
import json
import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .uwb_names import SURE

STILL = 0.5                # body lengths moved in STILL_S: less is resting
STILL_S = 10
BRIDGE_S = 5               # stirring, or a group lost for this long, does not end a huddle
TWO = 1.25                 # a group is seen to hold two: two masks, or one of at least this many animals' area ...
TWO_S = 15                 # ... for half the time within this many seconds either way
MIN_S = 30                 # a huddle lasts at least this long
HEARD_S = 60               # a tag counts as heard within this long of a ping


def _runs(m: np.ndarray, bridge: int, least: int) -> List[tuple]:
    """[from, to) of the true stretches, gaps up to ``bridge`` closed, at least ``least`` long."""
    e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    out: List[List[int]] = []
    for a, b in zip(e[::2], e[1::2]):
        if out and a - out[-1][1] <= bridge:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= least]


def box_groups(folders: Sequence[str], starts: Dict[str, float], t0: float, n: int) -> pd.DataFrame:
    """The box's contact groups by second: t (second of the stretch), segment, animals (counted), still, two (at least two
    are seen), x, y, video, groups (in the box then)."""
    rows = []
    for d in folders:
        g_csv = os.path.join(d, "group_seconds.csv")
        if not os.path.exists(g_csv):
            raise FileNotFoundError(2, "not found (run mtt_counts again: it now writes this file)", g_csv)
        with open(os.path.join(d, "counts_settings.json"), encoding="utf-8") as fh:
            one = float(json.load(fh)["single_area_used"])
        body = 1.6 * np.sqrt(one)                            # an animal's length, from its area (twice as long as wide)
        g = pd.read_csv(g_csv)
        seg = pd.read_csv(os.path.join(d, "segments.csv")).set_index("segment").animals
        g["animals"] = g.segment.map(seg).to_numpy()
        g = g[g.animals > 0]
        g["t"] = np.floor(g.second + starts[d] - t0).astype(int)
        g = g[(g.t >= 0) & (g.t < n)]
        if not len(g):
            continue
        # moved: against where some group of the box was ten seconds before (a group's number changes when one joins)
        xy = {t: q[["x", "y"]].to_numpy() for t, q in g.groupby("t")}
        still = np.zeros(len(g), bool)
        for i, (t, x, y) in enumerate(zip(g.t, g.x, g.y)):
            was = [xy[u] for u in (t - STILL_S, t + STILL_S) if u in xy]
            still[i] = any(np.hypot(w[:, 0] - x, w[:, 1] - y).min() < STILL * body for w in was)
        g["still"] = still
        two = ((g.masks >= 2) | (g.area_animals >= TWO)).astype(float).groupby(g.t).max()
        two = two.reindex(range(int(g.t.min()), int(g.t.max()) + 1)).rolling(2 * TWO_S + 1, 1, center=True).mean()
        g["two"] = g.t.map(two).to_numpy() >= .5
        rows.append(g[["t", "segment", "animals", "still", "two", "x", "y"]].assign(video=d))
    if not rows:
        return pd.DataFrame(columns=["t", "segment", "animals", "still", "two", "x", "y", "video", "groups"])
    G = pd.concat(rows, ignore_index=True)
    G["groups"] = G.groupby("t").segment.transform("size")
    return G


def huddles(G: pd.DataFrame, place: np.ndarray, margin: np.ndarray, z: int, n: int, names: Sequence[str]) -> List[Dict]:
    """The huddles of box ``z`` (its number in the ledger). Each: a, b (seconds), size, and per animal the seconds sure and possible."""
    big = G[(G.animals >= 2) & G.still & G.two]
    # the largest still group at each second; a second pile in one half-metre box is rare and is left to "possible"
    top = big.sort_values("animals").groupby("t").last()
    has = np.zeros(n, bool)
    has[top.index] = True
    size, alone = np.zeros(n, int), np.zeros(n, bool)
    size[top.index] = top.animals
    alone[top.index] = top.groups == 1
    inside = place == z
    known = (margin >= SURE) | ~inside
    # sure: every animal the ledger has in the box is sure and in the one group, and nobody it is unsure of could be there
    clear = has & alone & (inside.sum(0) >= 2) & (size >= inside.sum(0)) & known.all(0)
    out = []
    for a, b in _runs(has, BRIDGE_S, MIN_S):
        s = clear[a:b]
        h = has[a:b]
        members = {}
        for i, nm in enumerate(names):
            u, v = inside[i, a:b] & s, inside[i, a:b] & h & ~s
            if u.any() or v.any():
                members[nm] = (int(u.sum()), int(v.sum()))
        out.append(dict(a=a, b=b, size=float(np.median(size[a:b][h])), seconds=int(h.sum()), sure_s=int(s.sum()), members=members,
                        sure_mask=s, possible_mask=h & ~s))
    return out


def group_text(G: pd.DataFrame, h: Dict, place: np.ndarray, k: int, names: Sequence[str], frame: Callable) -> str:
    """Who is in huddle ``h`` and where it lies, for :mod:`behavior_review`: ``frame:names@x,y;...``, one entry per change
    of its members that lasts, and one whenever the pile has shifted. "?": only possible. ``frame``: second -> video frame."""
    T = np.arange(h["a"], h["b"])
    top = G[(G.animals >= 2) & G.still & G.two & G.t.isin(T)].sort_values("animals").groupby("t").last()
    if not len(top):
        return ""
    who = []
    for t in top.index:
        j = t - h["a"]
        q = "" if h["sure_mask"][j] else "?"
        who.append(" + ".join(n + q for i, n in enumerate(names) if place[i, t] == k))
    out, last, at = [], None, None
    for i, (t, w) in enumerate(zip(top.index, who)):
        xy = (float(top.x.iloc[i]), float(top.y.iloc[i]))
        lasts = i == 0 or all(v == w for v in who[i:i + BRIDGE_S])
        if (w != last and lasts) or np.hypot(xy[0] - at[0], xy[1] - at[1]) > 40:
            if w != last and lasts:
                last = w
            at = xy
            out.append(f"{frame(t)}:{last}@{xy[0]:.0f},{xy[1]:.0f}")
    return ";".join(out)


def _video_of(folder: str) -> Dict:
    """The tracked video of a _MaskTracker folder: its path, frames a second, frames, and the mask file."""
    with open(os.path.join(folder, "run_settings.json"), encoding="utf-8") as fh:
        rs = json.load(fh)
    h5 = [f for f in os.listdir(folder) if f.endswith("_tracks.h5")]
    return dict(video=rs["video"], fps=float(rs.get("fps") or 30), frames=int(rs.get("frames") or 0),
                h5=os.path.join(folder, h5[0]) if h5 else "")


def run(config, log: Callable = print, preview=None) -> Dict[str, str]:
    from .. import live_preview
    from .social_ledger import read_config, video_offsets
    pv = preview or live_preview.NoPreview()
    cfg = read_config(config)
    npz = os.path.join(cfg["out"], "ledger_seconds.npz")
    if not os.path.exists(npz):
        raise FileNotFoundError(2, "not found (run location-ledger first)", npz)
    z = np.load(npz)
    place, margin, pings, here = z["place"].astype(int), z["margin"], z["pings"], z["here"]
    names, places = [str(v) for v in z["names"]], [str(v) for v in z["places"]]
    start, n = pd.Timestamp(str(z["start"])), place.shape[1]
    place = np.where(here, place, -1)
    day0 = pd.Timestamp(0)
    t0 = (start - day0).total_seconds()
    starts = video_offsets(cfg, day0)
    at = lambda s: start + pd.Timedelta(seconds=int(s))      # noqa: E731
    H, P, B, films = [], [], [], {}
    sure_s = np.zeros((len(names),) * 2)
    poss_s = np.zeros_like(sure_s)
    filmed = [k for k in places[1:] if cfg["cameras"].get(k)]
    for q, box in enumerate(filmed):
        pv.status("Huddles", [f"box {box}"])
        k = places.index(box)
        G = box_groups(cfg["cameras"][box], starts, t0, n)
        for h in huddles(G, place, margin, k, n, names):
            num = len(H) + 1
            sure = [m for m, (s, _) in h["members"].items() if s > 0]
            H.append(dict(huddle=num, box=box, start=at(h["a"]), stop=at(h["b"]), seconds=h["seconds"], size=h["size"],
                          sure_share=round(h["sure_s"] / h["seconds"], 3), members=" ".join(sure),
                          possible=" ".join(m for m in h["members"] if m not in sure)))
            # one review entry per video the huddle is in; a few seconds before and after show who comes and goes
            for d in dict.fromkeys(G[(G.t >= h["a"]) & (G.t < h["b"])].video):
                if d not in films:
                    films[d] = _video_of(d) if os.path.exists(os.path.join(d, "run_settings.json")) else None
                v = films[d]
                if not v:
                    continue
                last = v["frames"] - 1 if v["frames"] else 10 ** 9
                frame = lambda t: int(np.clip(round((t + t0 - starts[d]) * v["fps"]), 0, last))      # noqa: E731,B023
                text = group_text(G[G.video == d], h, place, k, names, frame)
                if text:
                    f0, f1 = frame(h["a"] - 5), frame(h["b"] + 5)
                    B.append(dict(bout_id=f"{num}_{len(B)}", kind="huddle", focal="", other="", frame0=f0, frame1=f1, dur_s=round((f1 - f0) / v["fps"], 1),
                                  video=v["video"], tracks_csv="", tracks_h5=v["h5"], group=text, huddle=num, box=box))
            for i, j in itertools.combinations([names.index(m) for m in h["members"]], 2):
                both = (place[i, h["a"]:h["b"]] == k) & (place[j, h["a"]:h["b"]] == k)
                s, p = int((both & h["sure_mask"]).sum()), int((both & h["possible_mask"]).sum())
                if s + p:
                    sure_s[i, j] += s
                    poss_s[i, j] += p
                    P.append(dict(huddle=num, box=box, animal_1=names[i], animal_2=names[j], start=at(h["a"]), seconds_sure=s,
                                  seconds_possible=p))
        pv.progress(q + 1, len(filmed))
        log(f"{box}: {sum(h['box'] == box for h in H)} huddles")
    hear = np.stack([np.convolve(p > 0, np.ones(2 * HEARD_S + 1), "same") > 0 for p in pings]) & here
    T = []
    for i, j in itertools.combinations(range(len(names)), 2):
        heard = int((hear[i] & hear[j]).sum())
        T.append(dict(animal_1=names[i], animal_2=names[j], hours_huddled_sure=sure_s[i, j] / 3600, hours_huddled_possible=poss_s[i, j] / 3600,
                      hours_in_one_box=float(((place[i] == place[j]) & (place[i] > 0)).sum()) / 3600, hours_both_heard=heard / 3600,
                      share_of_heard=sure_s[i, j] / heard if heard else np.nan))
    paths = {k: os.path.join(cfg["out"], k + ".csv") for k in ("huddles", "huddle_pairs", "pair_totals", "huddle_bouts")}
    pd.DataFrame(H, columns=["huddle", "box", "start", "stop", "seconds", "size", "sure_share", "members", "possible"]).to_csv(paths["huddles"], index=False)
    pd.DataFrame(P, columns=["huddle", "box", "animal_1", "animal_2", "start", "seconds_sure", "seconds_possible"]).to_csv(paths["huddle_pairs"], index=False)
    pd.DataFrame(T).round(4).to_csv(paths["pair_totals"], index=False)
    pd.DataFrame(B, columns=["bout_id", "kind", "focal", "other", "frame0", "frame1", "dur_s", "video", "tracks_csv", "tracks_h5", "group",
                             "huddle", "box"]).to_csv(paths["huddle_bouts"], index=False)
    tot = sum(h["seconds"] for h in H)
    log(f"{len(H)} huddles, {tot / 3600:.2f} h; members sure for {100 * sum(h['seconds'] * h['sure_share'] for h in H) / max(tot, 1):.0f}% of that time")
    return paths
