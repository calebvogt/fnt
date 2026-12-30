"""The location ledger and the huddles read from it, on a made-up hour whose truth is known.

Three animals, two boxes on a 3 x 3 m floor. Tags give three pings a second whose error lasts (a resting tag is wrong the
same way for up to a minute). The boxes' cameras see every arrival and departure, never who it was.

Runs under pytest, or directly.
"""
import json

import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking import social_contacts as sc
from fnt.videoTracking import social_ledger as sl
from fnt.videoTracking.uwb_names import Reads

NAMES, N, OFF, DAY = ["F1", "M1", "M2"], 1500, 7.0, pd.Timestamp("2026-01-05")
BOX = {"Z1": (.2, .7, .2, .7), "Z2": (2.3, 2.8, 2.3, 2.8)}
ARENA = [0, 3, 0, 3]
# place by second: F1 and M1 meet in Z1 and stay; M2 passes from the floor through Z2 and joins them for a while
TRUTH = np.zeros((3, N), int)
TRUTH[0, 200:1400] = 1
TRUTH[1, 300:1200] = 1
TRUTH[2, 100:400] = 2
TRUTH[2, 700:900] = 1


def pings(rng, place, rate=3):
    """A tag's reads: its place's middle (or a slow walk on the floor), plus an error that drifts and one that jumps."""
    n = len(place) * rate
    t = np.sort(rng.uniform(0, len(place), n))
    p = place[t.astype(int)]
    mid = np.array([[1.5, 1.5], [.45, .45], [2.55, 2.55]])[p]
    walk = np.c_[np.sin(t / 40), np.cos(t / 55)] * .6
    drift = np.cumsum(rng.normal(size=(n, 2)), 0) * .02
    drift = .09 * (drift - pd.DataFrame(drift).rolling(200, 1, center=True).mean().to_numpy()) / .1
    q = mid + np.where(p[:, None] == 0, walk, 0) + drift + rng.normal(size=(n, 2)) * .1
    return t, q


def reads(seed=0, silent=()):
    rng = np.random.default_rng(seed)
    a, s, xy = [], [], []
    for i in range(3):
        t, q = pings(rng, TRUTH[i])
        k = np.ones(len(t), bool)
        for j, u, v in silent:
            k &= ~((i == j) & (t >= u) & (t < v))
        a.append(np.full(k.sum(), i)), s.append(t[k] + 1000 - OFF), xy.append(q[k])
    xy = np.concatenate(xy)
    return Reads(NAMES, np.concatenate(a), np.concatenate(s), xy[:, 0], xy[:, 1])


def film(folder, z, still=True):
    """What mtt_counts writes for a box's video that starts at second 1000 of the day."""
    folder.mkdir(parents=True)
    inside = TRUTH == z
    c = inside.sum(0)
    e = np.flatnonzero(np.diff(c)) + 1
    rows, ev, gs = [], [], []
    for a, b in zip(np.r_[0, e], np.r_[e, N]):
        if c[a]:
            rows.append(dict(segment=len(rows), time_start_s=a, time_end_s=b, animals=c[a], at_least=c[a]))
            x = 500 + (0 if still else 1) * 90 * (np.arange(a, b) % 7)
            gs.append(pd.DataFrame(dict(segment=len(rows) - 1, second=np.arange(a, b), x=x, y=400.0, area_animals=c[a], masks=c[a])))
    for t in e:
        ev.append(dict(time_s=t, event="arrive" if c[t] > c[t - 1] else "leave", animals=1, at="exit"))
    pd.DataFrame(rows).to_csv(folder / "segments.csv", index=False)
    pd.DataFrame(ev).to_csv(folder / "count_events.csv", index=False)
    pd.concat(gs).to_csv(folder / "group_seconds.csv", index=False)
    pd.DataFrame(dict(time_s=np.arange(N), in_space=c)).to_csv(folder / "counts.csv", index=False)
    (folder / "run_settings.json").write_text(json.dumps(dict(video=str(folder.name) + ".mp4", frames=N * 30, fps=30.0)))
    (folder / "counts_settings.json").write_text(json.dumps(dict(single_area_used=10000.0)))


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    d = tmp_path_factory.mktemp("ledger")
    film(d / "a_MaskTracker", 1), film(d / "b_MaskTracker", 2)
    U = reads()
    np.savez(d / "uwb.npz", names=np.array(NAMES), day0=np.array(str(DAY)), a=np.concatenate([np.full(len(q[0]), i) for i, q in enumerate(U.d)]),
             **{k: np.concatenate([q[j] for q in U.d]) for j, k in enumerate("sxy")})
    pd.DataFrame([dict(zone_name=k, x=x, y=y) for k, (a, b, c, e) in BOX.items() for x, y in ((a, c), (b, c), (b, e), (a, e))]).to_csv(d / "zones.csv", index=False)
    t0 = str(DAY + pd.Timedelta(seconds=1000))
    cfg = dict(uwb="uwb.npz", zones="zones.csv", out="out", offset_s=OFF, arena=ARENA, cameras=dict(Z1=["a_MaskTracker"], Z2=["b_MaskTracker"]),
               video_starts=dict(a_MaskTracker=t0, b_MaskTracker=t0))
    (d / "ledger.json").write_text(json.dumps(cfg))
    return d


@pytest.fixture(scope="module")
def solved(trial):
    paths = sl.run(str(trial / "ledger.json"), workers=1, chunk_s=800, lap_s=300, log=lambda m: None)
    return paths, np.load(paths["seconds"])


def test_everyone_is_where_they_were(solved):
    p, g = solved[1]["place"], solved[1]["margin"]
    assert (p == TRUTH).mean() > .99
    assert (p == TRUTH)[g >= sl.SURE].mean() > .995 and (g >= sl.SURE).mean() > .8


def test_no_visits_that_never_happened(solved):
    t = pd.read_csv(solved[0]["ledger"])
    assert (t.place != "floor").sum() == 4 and set(t.columns) >= {"animal", "place", "start", "stop", "margin", "sure", "pings"}


def test_the_cameras_place_a_silent_tag():
    """M1's tag is silent while it walks in: only the camera's second animal says it is there."""
    U = reads(silent=[(1, 250, 700)])
    boxes = list(BOX.values())
    E = np.stack([sl.ping_evidence(U, i, OFF, 1000, N, boxes, ARENA)[0] for i in range(3)])
    c = np.stack([(TRUTH == z).sum(0) for z in (1, 2)])
    ev = np.abs(np.diff(c, prepend=0, axis=1)) > 0
    near = np.stack([[np.abs(np.flatnonzero(q) - t).min() for t in range(N)] for q in ev])
    on = np.ones((2, N), bool)
    door = sl.door_cost(on, near)
    seen, _ = sl.solve(E, door, door, on, c, c)
    assert (seen[1, 330:690] == 1).mean() > .95 and (seen[0, 330:690] == 1).all()


def test_a_tag_at_rest_is_not_counted_ping_by_ping():
    s = np.arange(0, 600, .2)
    U = Reads(["A"], np.zeros(len(s), int), s, np.full(len(s), .45), np.full(len(s), .45))
    e, k = sl.ping_evidence(U, 0, 0.0, 100, 300, list(BOX.values()), ARENA)
    one = np.log(sl.place_density(np.array([.45]), np.array([.45]), list(BOX.values()), ARENA))[0]
    assert k.sum() == 1500 and 5 < (e[:, 1] - e[:, 0]).sum() / (one[1] - one[0]) < 60


def test_an_animal_that_left_is_nowhere_afterwards(trial):
    cfg = json.loads((trial / "ledger.json").read_text())
    cfg.update({k: str(trial / cfg[k]) for k in ("uwb", "zones")}, out=str(trial / "gone"), gone={"M2": str(DAY + pd.Timedelta(seconds=1600))},
               cameras={z: [str(trial / d) for d in v] for z, v in cfg["cameras"].items()})
    t = pd.read_csv(sl.run(cfg, workers=1, log=lambda m: None)["ledger"], parse_dates=["stop"])
    assert t[t.animal == "M2"].stop.max() == DAY + pd.Timedelta(seconds=1600)


def test_huddles_have_the_right_members_and_hours(trial, solved):
    paths = sc.run(str(trial / "ledger.json"), log=lambda m: None)
    h, t = pd.read_csv(paths["huddles"]), pd.read_csv(paths["pair_totals"]).set_index(["animal_1", "animal_2"])
    assert len(h) == 1 and h.box[0] == "Z1" and set(h.members[0].split()) == set(NAMES)
    assert abs(h.seconds[0] - 900) < 25
    T = t.hours_huddled_sure * 3600
    # the review list: one outline, who is in it from which frame on
    b = pd.read_csv(paths["huddle_bouts"])
    assert len(b) == 1 and b.kind[0] == "huddle" and abs(b.frame0[0] - (h.seconds[0] * 0 + 295) * 30) < 15 * 30
    from fnt.videoTracking.behavior_review import parse_group
    g = parse_group(b.group[0])
    who = {t: max((e for e in g if e[0] <= t * 30), key=lambda e: e[0])[1] for t in (500, 800, 1100)}
    assert who == {500: "F1 + M1", 800: "F1 + M1 + M2", 1100: "F1 + M1"} and g[0][2] == (500.0, 400.0)
    assert abs(T["F1", "M1"] - 900) < 60 and abs(T["F1", "M2"] - 200) < 30 and abs(T["M1", "M2"] - 200) < 30


def test_a_group_on_the_move_is_no_huddle(tmp_path):
    film(tmp_path / "a_MaskTracker", 1, still=False)
    d = str(tmp_path / "a_MaskTracker")
    G = sc.box_groups([d], {d: 0.0}, 0.0, N)
    assert len(G) and not sc.huddles(G, TRUTH, np.full(TRUTH.shape, 20.0), 1, N, NAMES)


def test_one_vole_beside_a_hidden_one_is_no_huddle(tmp_path):
    """The count puts the animal it cannot see into the one group in view: its area still says one vole."""
    film(tmp_path / "a_MaskTracker", 1)
    d = str(tmp_path / "a_MaskTracker")
    p = tmp_path / "a_MaskTracker" / "group_seconds.csv"
    g = pd.read_csv(p)
    g.assign(area_animals=1.02, masks=1).to_csv(p, index=False)
    assert not sc.huddles(sc.box_groups([d], {d: 0.0}, 0.0, N), TRUTH, np.full(TRUTH.shape, 20.0), 1, N, NAMES)
    dip = g.second % 50 < 12                                 # one mask lost now and then does not end a huddle
    g.assign(area_animals=np.where(dip, 1.1, 1.5), masks=np.where(dip, 1, 2)).to_csv(p, index=False)
    assert len(sc.huddles(sc.box_groups([d], {d: 0.0}, 0.0, N), TRUTH, np.full(TRUTH.shape, 20.0), 1, N, NAMES)) == 1


def test_a_doubtful_member_is_only_possible():
    G = pd.DataFrame(dict(t=np.arange(300, 700), segment=0, animals=2, still=True, two=True, x=0, y=0, groups=1))
    g = np.full(TRUTH.shape, 20.0)
    g[1] = 1.0
    h = sc.huddles(G, TRUTH, g, 1, N, NAMES)
    assert len(h) == 1 and h[0]["sure_s"] == 0 and h[0]["members"]["M1"] == (0, 400)


def test_a_missing_count_is_said(trial):
    cfg = json.loads((trial / "ledger.json").read_text())
    with pytest.raises(ValueError, match="no such box"):
        sl.prepare(dict(cfg, zones=str(trial / "zones.csv"), cameras={"Z9": []}))
    with pytest.raises(ValueError, match="lacks zones, cameras"):
        sl.read_config(dict(uwb="x", out="y"))
