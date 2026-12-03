"""Exits proposed from where tracks start and end.

A fixed camera looking into an enclosed space (a resource zone, a nest box) sees its animals arrive and leave only
through a few openings. Every whole-video track begins where an animal came into view and ends where it left, so
once a camera's videos are tracked, its exits are where tracks start and end, more than anywhere else. Most starts
and ends are not arrivals or departures, so these are set aside first:

- **file edge**: a track that starts within ``edge_s`` of the video's first frame or ends within ``edge_s`` of its
  last (the recording started or stopped, not the animal);
- **flicker**: a track shorter than ``min_track_s``;
- **bridge**: an end followed within ``bridge_s`` by a start close by (or a start that follows such an end): the
  tracker lost the animal for a moment, in a huddle, under bedding, behind a feeder;
- **crowd**: a start or end with another animal close by (a pile merging or splitting).

What is left ("free" starts and ends) piles up at the exits. A blurred map of them is made, its peaks are the
proposed exits, and each exit's outline is where the map falls to ``level`` of its peak. Proposals are written to
the folder's ``exits.json`` with ``source: "auto"`` and a score (the share of free starts and ends inside them);
a person confirms them in the exits window (``mask_tracker_cli exits``), which marks them "checked". A camera
whose exits are already checked is never overwritten.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from .mtt_exits import load_exits, median_frame, save_camera_exits
from .mtt_runs import SETTINGS_FILE, output_dir_for


@dataclass
class SuggestSettings:
    edge_s: float = 1.0          # starts/ends this close to a video's first/last frame are the file's
    min_track_s: float = 1.0     # shorter tracks are flicker
    bridge_s: float = 5.0        # an end, then a start this soon and close by: the tracker lost the animal a moment
    bridge_frac: float = 0.10    # "close by" for bridges, a share of the frame's short side
    crowd_frac: float = 0.10     # another animal this close at a start/end: a pile merging or splitting
    sigma_frac: float = 0.035    # blur of the map, a share of the short side
    peak_frac: float = 0.10      # peaks below this share of the highest are not exits
    level: float = 0.35          # an exit's outline: where the map falls to this share of its peak
    min_events: int = 10         # an exit needs at least this many free starts/ends inside it ...
    min_share: float = 0.04      # ... and at least this share of them
    grow: float = 1.0            # each exit's outline is grown outward by this share of its radius: the starts/ends
                                 # pile up mid-opening, the outline must reach its edges (VoleCosm cut-outs: 1.0)
    max_exits: int = 8
    min_agree: float = 0.4       # checked against a position system: an exit needs it to agree this often there


KINDS = ("free", "inside", "bridge", "crowd", "flicker", "edge")


def run_events(out_dir: str, cfg: SuggestSettings = SuggestSettings()) -> Optional[Tuple[pd.DataFrame, Tuple[int, int]]]:
    """One run's track starts and ends: DataFrame of event ("start"/"end"), object_id, frame, x, y and kind
    (one of KINDS), with the frame size; None when the folder holds no finished run."""
    rs_path, tr_path = os.path.join(out_dir, SETTINGS_FILE), os.path.join(out_dir, "trajectories.csv")
    if not (os.path.exists(rs_path) and os.path.exists(tr_path)):
        return None
    with open(rs_path, encoding="utf-8") as f:
        rs = json.load(f)
    if rs.get("complete") is False:
        return None
    fps = float(rs.get("fps") or 30.0)
    w, h = int(rs.get("width") or 0), int(rs.get("height") or 0)
    t = pd.read_csv(tr_path, usecols=["frame", "object_id", "x", "y"]).dropna(subset=["x", "y"])
    if t.empty:
        return pd.DataFrame(columns=["event", "object_id", "frame", "x", "y", "kind", "fps"]), (w, h)
    if not (w and h):
        w, h = int(t.x.max()) + 1, int(t.y.max()) + 1
    n_frames = int(rs.get("frames") or t.frame.max() + 1)
    short = min(w, h)
    t = t.sort_values(["object_id", "frame"])
    g = t.groupby("object_id")
    ev = pd.concat([g.head(1).assign(event="start"), g.tail(1).assign(event="end")], ignore_index=True)
    span = g.frame.agg(["min", "max"])
    ev["dur_s"] = ev.object_id.map((span["max"] - span["min"]) / fps)

    # nearest other animal at the event's frame
    other = ev[["frame", "object_id", "x", "y"]].reset_index().merge(
        t.rename(columns={"object_id": "o", "x": "ox", "y": "oy"}), on="frame")
    other = other[other.o != other.object_id]
    near = np.hypot(other.x - other.ox, other.y - other.oy).groupby(other["index"]).min()
    ev["near_px"] = near.reindex(ev.index).fillna(np.inf).values

    # bridges: an end, then another track's start within bridge_s and bridge_frac
    ends, starts = ev[ev.event == "end"], ev[ev.event == "start"]
    bridged = set()
    if len(ends) and len(starts):
        sf, sx, sy, si = starts.frame.values, starts.x.values, starts.y.values, starts.index.values
        order = np.argsort(sf)
        sf, sx, sy, si = sf[order], sx[order], sy[order], si[order]
        for i, r in ends.iterrows():
            lo, hi = np.searchsorted(sf, r.frame, "right"), np.searchsorted(sf, r.frame + cfg.bridge_s * fps, "right")
            if hi > lo:
                d = np.hypot(sx[lo:hi] - r.x, sy[lo:hi] - r.y)
                hit = d <= cfg.bridge_frac * short
                if hit.any():
                    bridged.add(i)
                    bridged.update(si[lo:hi][hit].tolist())

    kind = np.full(len(ev), "free", dtype=object)
    kind[ev.index.isin(list(bridged))] = "bridge"
    kind[(ev.near_px <= cfg.crowd_frac * short).values] = "crowd"
    kind[(ev.dur_s < cfg.min_track_s).values] = "flicker"
    edge = ((ev.event == "start") & (ev.frame <= cfg.edge_s * fps)) | \
           ((ev.event == "end") & (ev.frame >= n_frames - 1 - cfg.edge_s * fps))
    kind[edge.values] = "edge"
    ev["kind"] = kind
    ev["fps"] = fps
    return ev[["event", "object_id", "frame", "x", "y", "kind", "fps"]], (w, h)


def camera_events(videos: Sequence[str], cfg: SuggestSettings = SuggestSettings(),
                  log: Callable[[str], None] = print) -> Tuple[pd.DataFrame, Optional[Tuple[int, int]]]:
    """Starts and ends over a camera's tracked videos (column ``video`` added), and the frame size."""
    parts, size = [], None
    for v in videos:
        r = run_events(output_dir_for(v), cfg)
        if r is None:
            continue
        ev, wh = r
        if size is None:
            size = wh
        elif wh != size:            # another framing (e.g. 4K among 1080p): scale to the first
            ev = ev.assign(x=ev.x * size[0] / wh[0], y=ev.y * size[1] / wh[1])
        parts.append(ev.assign(video=os.path.basename(v)))
    if not parts:
        return pd.DataFrame(columns=["event", "object_id", "frame", "x", "y", "kind", "fps", "video"]), None
    ev = pd.concat(parts, ignore_index=True)
    log(f"{len(parts)} tracked video(s): " + ", ".join(f"{k} {int((ev.kind == k).sum())}" for k in KINDS))
    return ev, size


def video_starts(videos: Sequence[str]) -> Dict[str, float]:
    """Wall-clock time of each video's first frame (seconds since 1970 on the local clock, as if it were UTC), from NVR segment names
    (``camera_timeline``: day bucket + the lengths of the day's earlier segments). Videos it can't place are left
    out."""
    from fnt.videoProcessing.camera_timeline import CameraTrack
    try:
        tr = CameraTrack.from_paths("camera", list(videos))
    except Exception:
        return {}
    return {os.path.basename(s.path): (pd.Timestamp(s.start).tz_localize(None) - pd.Timestamp(0)).total_seconds()
            for s in tr.segments if s.start is not None}


def presence_per_second(uwb: pd.DataFrame, box: Tuple[float, float, float, float], margin: float = 0.10,
                        cols: Optional[Dict[str, str]] = None) -> pd.Series:
    """Animals inside a box (x0, x1, y0, y1, metres, grown by ``margin``) per epoch second, from position fixes.
    ``cols`` names the animal, time and x/y columns. Numeric times are taken as they are; text times are read as the
    wall clock written (seconds since 1970 as if it were UTC, as ``video_starts``)."""
    c = {"animal": "identity", "time": "Timestamp", "x": "smoothed_x", "y": "smoothed_y", **(cols or {})}
    t = uwb[c["time"]]
    if pd.api.types.is_numeric_dtype(t):
        sec = t.astype(float)
    else:           # wall clock as written, to the second (an offset such as "-07:00" is dropped)
        sec = (pd.to_datetime(t.astype(str).str[:19]) - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    x0, x1, y0, y1 = box
    inside = uwb[c["x"]].between(x0 - margin, x1 + margin) & uwb[c["y"]].between(y0 - margin, y1 + margin)
    s = pd.DataFrame({"s": sec.astype(np.int64), "a": uwb[c["animal"]]})[inside.values]
    return s.groupby("s").a.nunique()


def confirm_events(ev: pd.DataFrame, starts: Dict[str, float], presence: pd.Series,
                   offset_s: float = 0.0, near_s: float = 5.0, far_s: float = 30.0) -> pd.Series:
    """Whether a position system agrees each start/end is an arrival/departure: the animals in the box over
    ``near_s``..``far_s`` after the event outnumber (start) or fall short of (end) those as long before it, by at
    least half an animal on average. "yes", "no", or "" (no time or no fixes). Position-system second = video
    clock second + ``offset_s``."""
    lo, hi = int(presence.index.min()) if len(presence) else 0, int(presence.index.max()) if len(presence) else 0
    full = presence.reindex(range(lo, hi + 1), fill_value=0).to_numpy(float) if len(presence) else np.zeros(0)
    out = []
    for v, f, e, fps in zip(ev.video.values, ev.frame.values, ev.event.values, ev.fps.values):
        t0 = starts.get(v)
        if t0 is None or not len(full):
            out.append("")
            continue
        u = int(round(t0 + f / fps + offset_s))
        a0, a1, b0, b1 = u - int(far_s), u - int(near_s), u + int(near_s), u + int(far_s)
        if a0 < lo or b1 > hi:
            out.append("")
            continue
        before, after = full[a0 - lo:a1 - lo].mean(), full[b0 - lo:b1 - lo].mean()
        d = after - before
        out.append("yes" if (d >= 0.5 if e == "start" else d <= -0.5) else "no")
    return pd.Series(out, index=ev.index)


def density(x: np.ndarray, y: np.ndarray, w: int, h: int, sigma_px: float, scale: int = 4) -> np.ndarray:
    """Blurred count of points per pixel on a grid ``scale`` times coarser than the frame."""
    gw, gh = max(1, w // scale), max(1, h // scale)
    m = np.zeros((gh, gw), np.float32)
    xi = np.clip((np.asarray(x) / scale).astype(int), 0, gw - 1)
    yi = np.clip((np.asarray(y) / scale).astype(int), 0, gh - 1)
    np.add.at(m, (yi, xi), 1.0)
    s = max(sigma_px / scale, 0.5)
    return cv2.GaussianBlur(m, (0, 0), s)


def propose(ev: pd.DataFrame, size: Tuple[int, int], cfg: SuggestSettings = SuggestSettings()) -> List[Dict]:
    """Exits from the free starts and ends: [{"polygon": [[x, y], ...], "events": n, "starts": n, "ends": n,
    "peak": share of the highest peak}], strongest first."""
    w, h = size
    free = ev[ev.kind == "free"]
    if len(free) < cfg.min_events:
        return []
    scale = 4
    m = density(free.x.values, free.y.values, w, h, cfg.sigma_frac * min(w, h), scale)
    top = float(m.max())
    if top <= 0:
        return []
    k = max(3, int(round(2 * cfg.sigma_frac * min(w, h) / scale)) | 1)
    peaks = (m == cv2.dilate(m, np.ones((k, k), np.uint8))) & (m >= cfg.peak_frac * top)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-m[ys, xs])
    taken = np.zeros(m.shape, bool)
    fx = np.clip((free.x.values / scale).astype(int), 0, m.shape[1] - 1)
    fy = np.clip((free.y.values / scale).astype(int), 0, m.shape[0] - 1)
    hid = ev[ev.kind == "inside"]
    hx = np.clip((hid.x.values / scale).astype(int), 0, m.shape[1] - 1)
    hy = np.clip((hid.y.values / scale).astype(int), 0, m.shape[0] - 1)
    blobs = []
    for py, px in zip(ys[order], xs[order]):
        if taken[py, px]:
            continue
        region = (m >= cfg.level * m[py, px]).astype(np.uint8)
        n, lab = cv2.connectedComponents(region)
        blob = lab == lab[py, px]
        blob &= ~taken                               # a weaker peak's outline stops at a stronger one's
        taken |= blob
        inside = blob[fy, fx]
        if inside.sum() >= max(cfg.min_events, cfg.min_share * len(free)):
            blobs.append((int(inside.sum()), py, px, blob, inside))
    # the most used openings first: by how many starts/ends they hold, not by how sharp the peak is (a wide
    # opening spreads its events)
    blobs.sort(key=lambda b: -b[0])
    out = []
    for _, py, px, blob, inside in blobs:
        shape = blob.astype(np.uint8)
        if cfg.grow > 0:
            # the starts/ends cluster at the middle of an opening; an animal crossing near its edge must still be in it
            r = int(round(cfg.grow * np.sqrt(shape.sum() / np.pi)))
            if r > 0:
                shape = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        cs, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(float)
        if len(c) < 3:
            continue
        poly = [[min(w, (x + 0.5) * scale), min(h, (y + 0.5) * scale)] for x, y in c]
        sel = free[inside]
        n_in = int(blob[hy, hx].sum()) if len(hid) else 0
        e = {"polygon": poly, "events": int(inside.sum()), "starts": int((sel.event == "start").sum()),
             "ends": int((sel.event == "end").sum()), "peak": round(float(m[py, px] / top), 3)}
        if len(hid):        # checked against a position system: how often it agreed here
            e["inside"] = n_in
            e["agree"] = round(e["events"] / (e["events"] + n_in), 3)
        out.append(e)
        if len(out) >= cfg.max_exits:
            break
    return out


def preview(frame: np.ndarray, ev: pd.DataFrame, exits: List[Dict], title: str = "",
            rejected: Sequence[Dict] = ()) -> np.ndarray:
    """The camera's median frame with its proposed exits shaded (amber), the free starts (green) and ends (magenta)
    as faint dots, so where they pile up shows, and the starts/ends the position system put inside the box (the
    animal hid, it did not leave) in pale blue. ``rejected``: places where tracks start and end but the position
    system mostly disagrees (a hide, not an exit), outlined in grey."""
    img = frame.copy()
    shade = img.copy()
    for e in exits:
        cv2.fillPoly(shade, [np.round(e["polygon"]).astype(np.int32)], (0, 190, 255))
    img = cv2.addWeighted(shade, 0.45, img, 0.55, 0)
    h, w = img.shape[:2]
    r = max(2, min(h, w) // 270)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
    out = img.astype(np.float32)
    for kind, event, col in (("inside", None, (255, 190, 120)), ("free", "start", (60, 220, 60)),
                             ("free", "end", (230, 60, 230))):
        sel = ev[(ev.kind == kind) & ((ev.event == event) if event else True)]
        cnt = np.zeros((h, w), np.float32)
        np.add.at(cnt, (np.clip(sel.y.values.astype(int), 0, h - 1), np.clip(sel.x.values.astype(int), 0, w - 1)), 1)
        cnt = cv2.filter2D(cnt, -1, disk, borderType=cv2.BORDER_CONSTANT)
        a = (1 - 0.7 ** cnt)[..., None]          # one dot is faint; where many pile up the colour is solid
        out = out * (1 - a) + np.array(col, np.float32) * a
    img = out.clip(0, 255).astype(np.uint8)
    for e in rejected:
        p = np.round(e["polygon"]).astype(np.int32)
        cv2.polylines(img, [p], True, (150, 150, 150), 1, cv2.LINE_AA)
        cx, cy = p.mean(axis=0).astype(int)
        cv2.putText(img, f"{e['agree']:.0%}", (int(cx) - 20, int(cy) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (90, 90, 90), 2, cv2.LINE_AA)
    for i, e in enumerate(exits, 1):
        p = np.round(e["polygon"]).astype(np.int32)
        cv2.polylines(img, [p], True, (0, 190, 255), 2, cv2.LINE_AA)
        cx, cy = p.mean(axis=0).astype(int)
        lab = f"{i}" + (f" {e['agree']:.0%}" if "agree" in e else "")
        cv2.putText(img, lab, (int(cx) - 8, int(cy) + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, lab, (int(cx) - 8, int(cy) + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                    cv2.LINE_AA)
    if title:
        head = np.full((48, img.shape[1], 3), 255, np.uint8)
        cv2.putText(head, title, (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        img = np.vstack([head, img])
    return img


def suggest_camera(folder: str, camera: str, videos: Sequence[str], cfg: SuggestSettings = SuggestSettings(),
                   write: bool = False, force: bool = False, preview_dir: Optional[str] = None,
                   presence: Optional[pd.Series] = None, offset_s: float = 0.0,
                   log: Callable[[str], None] = print) -> Dict:
    """Propose one camera's exits from its tracked videos; optionally save them (``source: "auto"``) and a preview
    image (``<preview_dir>/exits_<folder>_<camera>.png``). With ``presence`` (animals in this camera's box per
    second from a position system, ``presence_per_second``; its second = video clock + ``offset_s``) a free start or
    end the position system disagrees with becomes "inside" and is not used. Returns a summary."""
    name = f"{os.path.basename(folder)}/{camera}"
    ev, size = camera_events(videos, cfg, log=lambda m: log(f"{name}: {m}"))
    res = {"camera": name, "videos": int(ev.video.nunique()) if len(ev) else 0, "exits": [], "written": False}
    if size is None:
        log(f"{name}: no tracked videos")
        return res
    if presence is not None:
        ok = confirm_events(ev, video_starts(videos), presence, offset_s)
        free = ev.kind == "free"
        ev.loc[free & (ok == "no"), "kind"] = "inside"
        n_yes, n_no = int((free & (ok == "yes")).sum()), int((free & (ok == "no")).sum())
        log(f"{name}: position system agrees with {n_yes} free start(s)/end(s), not with {n_no} "
            f"({int((free & (ok == '')).sum())} not checked)")
        res["confirmed"], res["inside"] = n_yes, n_no
    exits, rejected = propose(ev, size, cfg), []
    if presence is not None:
        rejected = [e for e in exits if e.get("agree", 1.0) < cfg.min_agree]
        exits = [e for e in exits if e.get("agree", 1.0) >= cfg.min_agree]
        if rejected:
            log(f"{name}: {len(rejected)} place(s) left out where the position system mostly disagrees "
                f"(hides): " + ", ".join(f"{e['agree']:.0%}" for e in rejected))
    res["rejected"] = rejected
    n_free = int((ev.kind == "free").sum())
    score = round(sum(e["events"] for e in exits) / n_free, 3) if n_free else 0.0
    res.update(exits=exits, score=score, free=n_free)
    log(f"{name}: {len(exits)} exit(s) proposed, holding {score:.0%} of {n_free} free starts/ends")
    if preview_dir:
        fr = median_frame(list(videos))
        if fr is not None:
            if (fr.shape[1], fr.shape[0]) != tuple(size):
                fr = cv2.resize(fr, tuple(size))
            os.makedirs(preview_dir, exist_ok=True)
            p = os.path.join(preview_dir, f"exits_{os.path.basename(folder)}_{camera}.png")
            cv2.imwrite(p, preview(fr, ev, exits, f"{name}: {len(exits)} exit(s), {score:.0%} of {n_free}", rejected))
            res["preview"] = p
    if write:
        if load_exits(folder).get(camera, {}).get("source") == "checked" and not force:
            log(f"{name}: exits already checked by a person; left as they are (--force to replace)")
        elif exits:
            save_camera_exits(folder, camera, [e["polygon"] for e in exits], size, source="auto", score=score,
                              settings=asdict(cfg),
                              exit_info=[{k: e[k] for k in ("agree", "events", "starts", "ends") if k in e}
                                         for e in exits])
            res["written"] = True
            log(f"{name}: saved to {os.path.join(folder, 'exits.json')} (auto; confirm in the exits window)")
    return res
