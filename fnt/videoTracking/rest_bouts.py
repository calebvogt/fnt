"""Rest from the masks: when an animal, or a pile of them, lies still, how long, and curled up or stretched out.

No behaviour model. Once a second the animals' masks are joined into groups that touch (one animal alone is a group of
one), so a pile needs no telling apart. A group's **change** is the share of its outline's area that is not the same as a
second before (1 - overlap / union). A mask is never drawn twice exactly alike: a sleeping animal's changes by a few
percent, that of one that grooms, turns or walks by far more.

- **still**: the change, as its middle value over ``SMOOTH_S`` seconds, is below ``STILL``;
- **quiet**: still for ``QUIET_S`` seconds or more;
- **rest**: still for ``REST_S`` seconds or more. In mice, 40 s without movement on video agrees with sleep on EEG; no
  such check has been made in voles, so this is rest that is probably mostly sleep, not sleep.

A stir of up to ``STIR_S`` seconds does not end a bout and is counted (``stirs``).

    python -m fnt.videoTracking.mask_tracker_cli rest-bouts <_MaskTracker folders, or folders of them>
    python -m fnt.videoTracking.mask_tracker_cli rest-bouts --config ledger.json       (after location-ledger: by animal)

Writes into each _MaskTracker folder:

    rest_seconds.csv    second, group, x, y, area, masks, change, roundness (1 a disc, near 0 a line), still
    rest_bouts.csv      start_s, stop_s, seconds, kind (rest, quiet), x, y, masks (middle value), roundness, stirs

and with ``--config``, into the ledger's folder:

    animal_rest_bouts.csv   animal, box, start, stop, seconds, sure_s, company (animals in the box with it)
    animal_rest.csv         per animal: hours placed in a filmed box, hours at rest there (sure, possible), and their share

An animal is at rest when every group its box's camera sees is; when only some are, whose rest it is stays open and the
seconds are left out. It is sure when the ledger is sure of the animal.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

STILL = 0.05               # share of the outline that changes in a second: less is lying still
SMOOTH_S = 11
STIR_S = 3
QUIET_S = 10
REST_S = 40
SCALE = 2                  # masks are compared on every 2nd pixel each way
JOIN = 9                   # groups: masks this close (pixels of that scale)
LEAST = 0.15               # a group smaller than this share of a middling mask is a speck
Patch = Tuple[np.ndarray, int, int]                        # a piece of the picture and its top left corner (x, y)
COLUMNS = ["second", "group", "x", "y", "area", "masks", "change", "roundness"]


def _patch(m) -> Optional[Patch]:
    """A mask as the piece of the picture it covers: (piece, x, y); None for an empty one."""
    if isinstance(m, tuple):
        return m if m[0].any() else None
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return (m[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], int(xs[0]), int(ys[0])) if len(ys) else None


def group_seconds(frames: Iterable[Tuple[int, List]], least: float) -> pd.DataFrame:
    """One row per second and group from ``(second, masks)`` in order (already at ``SCALE``; each a bool picture, or the
    piece of it the mask covers as (piece, x, y)). A group keeps its number from the second before's group it shares most
    with; ``change`` is empty where there was none a second or two before."""
    rows: List[tuple] = []
    before, was, new = None, -9, 0
    kernel = np.ones((JOIN, JOIN), np.uint8)
    for s, masks in frames:
        masks = [p for p in map(_patch, masks) if p is not None]
        if not masks:
            before = None
            continue
        # everything happens in the window that holds this second's masks
        x0, y0 = min(x for _, x, _ in masks) - JOIN, min(y for _, _, y in masks) - JOIN
        union = np.zeros((max(y + m.shape[0] for m, _, y in masks) + JOIN - y0,
                          max(x + m.shape[1] for m, x, _ in masks) + JOIN - x0), bool)
        for m, x, y in masks:
            union[y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]] |= m
        _, lab = cv2.connectedComponents(cv2.dilate(union.astype(np.uint8), kernel))
        lab = lab * union
        tops = [int(np.bincount(lab[y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]][m]).argmax())
                for m, x, y in masks]
        now = np.full(union.shape, -1, np.int64)
        then = None if before is None or s - was > 2 else _moved(before, (x0, y0), union.shape)
        sizes: Dict[int, int] = {}
        taken = {}
        parts = sorted((k for k in np.unique(lab) if k), key=lambda k: -np.count_nonzero(lab == k))
        for k in parts:
            a = lab == k
            area = int(a.sum())
            if area < least:
                continue
            number, change = None, np.nan
            if then is not None:
                old = then[a]
                old = old[old >= 0]
                if old.size:
                    g = int(np.bincount(old).argmax())
                    shared = int(np.count_nonzero(old == g))
                    change = 1 - shared / (area + before[3][g] - shared)
                    number = g if g not in taken else None
                else:
                    change = 1.0
            if number is None:
                number, new = new, new + 1
            taken[number] = True
            now[a] = number
            sizes[number] = area
            ys, xs = np.nonzero(a)
            w = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]))) if area > 2 else np.array([0., 1.])
            rows.append((s, number, (xs.mean() + x0) * SCALE, (ys.mean() + y0) * SCALE, area * SCALE ** 2, tops.count(k), change,
                         float(np.sqrt(max(w[0], 0) / w[1])) if w[1] > 0 else 0.))
        before, was = (now, x0, y0, sizes), s
    return pd.DataFrame(rows, columns=COLUMNS)


def _moved(before: tuple, corner: Tuple[int, int], shape: Tuple[int, int]) -> np.ndarray:
    """The groups of the second before, seen in this second's window."""
    old, x0, y0, _ = before
    dx, dy = x0 - corner[0], y0 - corner[1]
    out = np.full(shape, -1, np.int64)
    a, b = max(dy, 0), min(dy + old.shape[0], shape[0])
    c, d = max(dx, 0), min(dx + old.shape[1], shape[1])
    if a < b and c < d:
        out[a:b, c:d] = old[a - dy:b - dy, c - dx:d - dx]
    return out


def mark_still(T: pd.DataFrame, still: float = STILL) -> pd.DataFrame:
    """Adds ``still``: the middle change over ``SMOOTH_S`` seconds (at least half of them seen) is below ``still``."""
    out = np.zeros(len(T), bool)
    for _, q in T.groupby("group"):
        c = pd.Series(q.change.to_numpy(), index=q.second.to_numpy())
        c = c.reindex(range(int(c.index.min()), int(c.index.max()) + 1))
        mid = c.rolling(SMOOTH_S, min_periods=SMOOTH_S // 2 + 1, center=True).median()
        out[T.index.get_indexer(q.index)] = (mid.reindex(q.second) < still).to_numpy()
    return T.assign(still=out)


def bouts(T: pd.DataFrame) -> pd.DataFrame:
    """The quiet and rest bouts of ``mark_still``'s table."""
    from .social_contacts import _runs
    rows = []
    for g, q in T.groupby("group"):
        s = q.second.to_numpy()
        a = int(s.min())
        m = np.zeros(int(s.max()) - a + 1, bool)
        m[s[q.still.to_numpy()] - a] = True
        for b, e in _runs(m, STIR_S, QUIET_S):
            r = q[(q.second >= a + b) & (q.second < a + e)]
            rows.append((a + b, a + e, e - b, "rest" if e - b >= REST_S else "quiet", r.x.median(), r.y.median(),
                         float(r.masks.median()), r.roundness.median(), len(_runs(~m[b:e], 0, 1)), g))
    cols = ["start_s", "stop_s", "seconds", "kind", "x", "y", "masks", "roundness", "stirs", "group"]
    return pd.DataFrame(rows, columns=cols).sort_values("start_s", ignore_index=True).round({"x": 1, "y": 1, "roundness": 3})


def read_masks(h5: str, fps: float) -> Tuple[float, Iterator[Tuple[int, List[Patch]]]]:
    """The middling mask area of a track store (pixels), and its (second, masks at SCALE, each the piece of the picture
    it covers): the first analysed frame of each second."""
    from .track_store import TrackMaskReader
    r = TrackMaskReader(h5)

    def scaled(p):
        m, x, y = p
        a, b = -x % SCALE, -y % SCALE                 # the first pixel on the coarser grid
        return m[b::SCALE, a::SCALE], (x + a) // SCALE, (y + b) // SCALE

    def seconds():
        last = -1
        with r:
            for f in r.frames_present():
                s = int(f // fps)
                if s == last:
                    continue
                last = s
                masks = [r.mask_patch(i) for i in r.rows_for_frame(f)]
                yield s, [scaled(p) for p in masks if p is not None]
    return (float(np.median(r.area)) if r.n_rows else 0.0), seconds()


def video_rest(folder: str, still: float = STILL) -> Dict[str, str]:
    """rest_seconds.csv and rest_bouts.csv of one _MaskTracker folder."""
    from .social_contacts import _video_of
    v = _video_of(folder)
    if not v["h5"]:
        raise FileNotFoundError(2, "no track store with masks (*_tracks.h5; track with --save-masks)", folder)
    one, seconds = read_masks(v["h5"], v["fps"])
    T = mark_still(group_seconds(seconds, LEAST * one / SCALE ** 2), still)
    paths = {k: os.path.join(folder, k + ".csv") for k in ("rest_seconds", "rest_bouts")}
    T.round({"x": 1, "y": 1, "change": 4, "roundness": 3}).to_csv(paths["rest_seconds"], index=False)
    bouts(T).to_csv(paths["rest_bouts"], index=False)
    return paths


def find_folders(items: Sequence[str]) -> List[str]:
    """The _MaskTracker folders among ``items`` and under them."""
    out: List[str] = []
    for p in items:
        if p.rstrip("\\/").endswith("_MaskTracker"):
            out.append(p)
            continue
        for d, subs, _ in os.walk(p):
            hit = [s for s in subs if s.endswith("_MaskTracker")]
            out += [os.path.join(d, s) for s in sorted(hit)]
            subs[:] = [s for s in subs if s not in hit and not s.startswith("_")]
    return list(dict.fromkeys(out))


def box_state(folders: Sequence[str], starts: Dict[str, float], t0: float, n: int) -> np.ndarray:
    """Per second of the ledger: 1 every group the box's camera sees is at rest, 0 none is, -1 some are or nobody is seen."""
    seen, resting = np.zeros(n, int), np.zeros(n, int)
    for d in folders:
        T = pd.read_csv(os.path.join(d, "rest_seconds.csv"))
        B = pd.read_csv(os.path.join(d, "rest_bouts.csv"))
        off = starts[d] - t0
        t = np.floor(T.second.to_numpy() + off).astype(int)
        np.add.at(seen, t[(t >= 0) & (t < n)], 1)
        for b in B[B.kind == "rest"].itertuples():
            s = T[(T.group == b.group) & (T.second >= b.start_s) & (T.second < b.stop_s)].second.to_numpy()
            t = np.floor(s + off).astype(int)
            np.add.at(resting, t[(t >= 0) & (t < n)], 1)
    return np.where(seen == 0, -1, np.where(resting >= seen, 1, np.where(resting == 0, 0, -1)))


def animal_bouts(place: np.ndarray, margin: np.ndarray, state: Dict[int, np.ndarray], names: Sequence[str]) -> tuple:
    """(bouts, totals) by animal, from the box each is in each second (``place``) and the boxes' ``box_state``."""
    from .social_contacts import _runs
    from .uwb_names import SURE
    rows, tot = [], []
    for i, nm in enumerate(names):
        placed = known = rest = sure = 0
        for z, st in state.items():
            here = place[i] == z
            placed += int(here.sum())
            known += int((here & (st >= 0)).sum())
            m = here & (st == 1)
            rest += int(m.sum())
            sure += int((m & (margin[i] >= SURE)).sum())
            for a, b in _runs(m, STIR_S, REST_S):
                others = (place[:, a:b] == z).sum(0) - 1
                rows.append((nm, z, a, b, b - a, int((m[a:b] & (margin[i, a:b] >= SURE)).sum()), float(np.median(others))))
        tot.append((nm, placed / 3600, known / 3600, sure / 3600, (rest - sure) / 3600, rest / known if known else np.nan))
    return (pd.DataFrame(rows, columns=["animal", "box", "a", "b", "seconds", "sure_s", "company"]),
            pd.DataFrame(tot, columns=["animal", "hours_in_filmed_boxes", "hours_known", "hours_rest_sure", "hours_rest_possible",
                                       "share_at_rest"]).round(4))


def _done(folder: str) -> Dict[str, str]:
    """The folder's rest tables when they are newer than its track, else {}."""
    paths = {k: os.path.join(folder, k + ".csv") for k in ("rest_seconds", "rest_bouts")}
    try:
        made = min(os.path.getmtime(p) for p in paths.values())
        return paths if made >= max(os.path.getmtime(os.path.join(folder, f)) for f in os.listdir(folder)
                                    if f.endswith("_tracks.h5")) else {}
    except (OSError, ValueError):
        return {}


def run(items: Sequence[str] = (), config: Optional[str] = None, still: float = STILL, log: Callable = print,
        preview=None, reuse: bool = False) -> Dict[str, str]:
    """``reuse``: keep the tables of a video made since it was tracked (with whatever ``still`` they were made)."""
    from .. import live_preview
    pv = preview or live_preview.NoPreview()
    cfg = None
    if config:
        from .social_ledger import read_config, video_offsets
        cfg = read_config(config)
        npz = os.path.join(cfg["out"], "ledger_seconds.npz")
        if not os.path.exists(npz):
            raise FileNotFoundError(2, "not found (run location-ledger first)", npz)
        items = [d for v in cfg["cameras"].values() for d in v]
    folders = find_folders(items)
    if not folders:
        raise ValueError("no _MaskTracker folders there")
    paths: Dict[str, str] = {}
    skipped = []
    for k, d in enumerate(folders):
        pv.status("Rest", [os.path.basename(d)[-60:]])
        try:
            p = (reuse and _done(d)) or video_rest(d, still)
        except OSError as e:                  # no track store, or one a broken-off run left half-written
            if cfg is not None or len(folders) == 1:
                raise                         # the ledger needs every video it names
            skipped.append(d)
            log(f"{os.path.basename(d)}: left out, no readable track ({e})")
            continue
        B = pd.read_csv(p["rest_bouts"])
        r = B[B.kind == "rest"]
        log(f"{os.path.basename(d)}: {len(r)} rest bouts, {r.seconds.sum() / 3600:.2f} h")
        paths = p if len(folders) == 1 else {"folders": f"{len(folders)}, a rest_bouts.csv in each"}
        pv.progress(k + 1, len(folders))
    if cfg is None:
        if len(skipped) == len(folders):
            raise ValueError("none of the folders has a readable track store (*_tracks.h5; track with --save-masks)")
        if skipped:
            paths = {"folders": f"{len(folders) - len(skipped)}, a rest_bouts.csv in each", "left out": f"{len(skipped)} without a readable track"}
        return paths
    z = np.load(npz)
    names, places = [str(v) for v in z["names"]], [str(v) for v in z["places"]]
    place = np.where(z["here"], z["place"].astype(int), -1)
    start, day0 = pd.Timestamp(str(z["start"])), pd.Timestamp(0)
    starts, t0 = video_offsets(cfg, day0), (start - day0).total_seconds()
    state = {places.index(b): box_state(cfg["cameras"][b], starts, t0, place.shape[1]) for b in places[1:] if cfg["cameras"].get(b)}
    A, tot = animal_bouts(place, z["margin"], state, names)
    A["box"] = [places[b] for b in A.box]
    A["start"], A["stop"] = (start + pd.to_timedelta(A[c], unit="s") for c in ("a", "b"))
    out = {k: os.path.join(cfg["out"], k + ".csv") for k in ("animal_rest_bouts", "animal_rest")}
    A[["animal", "box", "start", "stop", "seconds", "sure_s", "company"]].to_csv(out["animal_rest_bouts"], index=False)
    tot.to_csv(out["animal_rest"], index=False)
    with open(os.path.join(cfg["out"], "rest_settings.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(still=still, smooth_s=SMOOTH_S, stir_s=STIR_S, quiet_s=QUIET_S, rest_s=REST_S), fh, indent=1)
    return {**paths, **out}
