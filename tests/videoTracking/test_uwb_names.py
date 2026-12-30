"""Names for motion tracks from UWB tags, on made-up animals whose names are known.

Four animals run on a 3 x 3 m floor under one camera (400 px a metre, a slightly turned picture); each carries a tag
heard twice a second, a quarter of a metre off now and then. The camera's clock is 12.3 s ahead of the tags'.
"""
import json

import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking import uwb_names as un

FPS, OFF, DAY = 30.0, 12.3, pd.Timestamp("2026-01-05")
NAMES = ["F1", "F2", "M1", "M2"]
TURN = np.array([[np.cos(.05), -np.sin(.05)], [np.sin(.05), np.cos(.05)]])


def to_px(m):
    return (np.asarray(m) - 1.5) @ TURN * 400 * [1, -1] + [960, 540]


def path(rng, seconds, speed=.6):
    """Running about: a smooth walk between random places, one position a frame."""
    pts = [rng.uniform(.4, 2.6, 2)]
    while sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)) < speed * seconds + 1 if len(pts) > 1 else True:
        q = rng.uniform(.4, 2.6, 2)
        if np.linalg.norm(q - pts[-1]) > .8:
            pts.append(q)
    pts = np.array(pts)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    at = np.arange(int(seconds * FPS)) / FPS * speed
    return np.c_[np.interp(at, d, pts[:, 0]), np.interp(at, d, pts[:, 1])]


def pings(rng, p, s0, rate=2.0):
    """The tag's reads along a path that starts at camera second ``s0``."""
    t = np.sort(rng.uniform(0, len(p) / FPS, int(rate * len(p) / FPS)))
    f = np.minimum((t * FPS).astype(int), len(p) - 1)
    sd = np.where(rng.random(len(t)) < .75, .14, .28)
    return s0 + t - OFF, p[f] + rng.normal(size=(len(t), 2)) * sd[:, None]


def reads(rows, gone=None):
    a = np.concatenate([np.full(len(s), i) for i, s, _ in rows])
    s = np.concatenate([s for _, s, _ in rows])
    xy = np.concatenate([q for _, _, q in rows])
    return un.Reads(NAMES, a, s, xy[:, 0], xy[:, 1], gone)


def tracks(paths, start=0):
    return pd.concat([pd.DataFrame({"frame": np.arange(len(p)) + start, "track": k, "cx": to_px(p)[:, 0], "cy": to_px(p)[:, 1],
                                    "merged": 0}) for k, p in enumerate(paths)], ignore_index=True)


def true_map():
    g = np.stack(np.meshgrid(np.linspace(0, 3, 8), np.linspace(0, 3, 8)), -1).reshape(-1, 2)
    norm = (960, 540, 500)
    return un.FloorMap(np.linalg.lstsq(un.FloorMap.quad(to_px(g), norm), g, rcond=None)[0], norm)


@pytest.fixture(scope="module")
def scene():
    """A 60-s stretch at camera second 1000: all four running, M1 with F1 half a second behind it."""
    rng = np.random.default_rng(1)
    lead = path(rng, 60)
    P = [np.r_[np.repeat(lead[:1], 15, 0), lead[:-15]], path(rng, 60), lead, path(rng, 60)]       # F1, F2, M1, M2
    rows = [(i, *pings(rng, p, 1000.0)) for i, p in enumerate(P)]
    order = [2, 0, 3, 1]                                     # track numbers say nothing about names
    return tracks([P[i] for i in order]), rows


def name(X, U, off=OFF, **k):
    return un.name_event(X, U, true_map(), off, 1000.0, 600, 900, [(0, 1, 600, 900)], FPS, **k)


def test_both_names_are_found_and_the_leader_is_the_videos(scene):
    r = name(scene[0], reads(scene[1]))
    assert (r["leader_name"], r["follower_name"], r["named"]) == ("M1", "F1", True)
    assert min(r["leader_margin"], r["follower_margin"]) >= un.SURE


def test_the_wrong_clock_names_nobody(scene):
    assert not name(scene[0], reads(scene[1]), off=OFF + 25)["named"]


def test_a_silent_tag_is_not_guessed(scene):
    r = name(scene[0], reads([q for q in scene[1] if q[0] != 0]))
    assert r["follower_margin"] < un.SURE and not r["named"]       # at most a suggestion: nobody else fits


def test_an_animal_that_left_is_nobodys_name(scene):
    r = name(scene[0], reads(scene[1], gone={"F1": 100.0}))
    assert "F1" not in (r["leader_name"], r["follower_name"])


def test_parts_agree_with_the_whole(scene):
    r = name(scene[0], reads(scene[1]), parts=True)
    assert (r["outside_leader"], r["outside_follower"]) == ("M1", "F1")


def test_tracks_are_cut_where_they_touch():
    a = np.c_[np.linspace(.5, 2.5, 120), np.full(120, 1.5)]
    b = np.c_[np.full(120, 1.5), np.linspace(.5, 2.5, 120)]
    P = un.pieces(tracks([a, b]), true_map(), 0, 119)
    assert [q["track"] for q in P] == [0, 0, 1, 1] and P[1]["prev"] == 0 and P[3]["prev"] == 2
    assert (0, 2) in un.clashes(P, FPS) and (0, 1, un.LINK["contact"]) in un.links(P, FPS)


def test_close_pings_count_less_than_far_ones():
    w = un.ping_weights(np.array([0.0, .1, 30.0]))
    assert w[2] == pytest.approx(1.0) and w[0] < .75
    assert un.gain(np.array([0.1]))[0] > 0 > un.gain(np.array([1.5]))[0]


def test_one_offset_for_each_file_else_the_days():
    cal = {"steps": [(0.0, 5.0, 3), (100.0, 7.0, 2)], "files": [(50.0, 5.5, 9)]}
    assert [un.offset_at(cal, s) for s in (10, 60, 500)] == [5.0, 5.5, 5.5]
    assert un.offset_at({"steps": cal["steps"]}, 500) == 7.0


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    """A whole small trial on disk: 42 stretches of 40 s in three files, one animal alone in most, a chase in seven."""
    d = tmp_path_factory.mktemp("trial")
    (d / "chases" / "part1").mkdir(parents=True)
    rng = np.random.default_rng(3)
    W, C, U = [], [], []
    for n in range(42):
        file, start = n // 14, (n % 14) * 60.0
        s0 = 30000.0 + file * 7200 + start
        late = 6.0 if file == 1 else 0.0                     # the second file's clock is 6 s off the others'
        who = [int(rng.integers(4))]
        P = [path(rng, 40)]
        if n % 6 == 0:                                       # another runs 0.7 m behind it
            who.append((who[0] + 1) % 4)
            P.append(np.r_[np.repeat(P[0][:1], 35, 0), P[0][:-35]])
        for i in range(4):
            p = P[who.index(i)] if i in who else np.tile(rng.uniform(.4, 2.6, 2), (len(P[0]), 1))
            t, q = pings(rng, p, s0 - late)
            U.append(pd.DataFrame({"sex": NAMES[i][0], "identity": NAMES[i][1:], "location_x": q[:, 0], "location_y": q[:, 1],
                                   "Timestamp": [(DAY + pd.Timedelta(seconds=x)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "-0700" for x in t]}))
        win = f"cam_{n}"
        T = tracks(P, start=int(start * FPS))
        T.to_csv(d / "chases" / "part1" / f"{win}_tracks.csv", index=False)
        W.append(dict(window=win, start_s=start, file_clock=DAY + pd.Timedelta(seconds=s0)))
        if len(who) == 2:
            a = int(start * FPS) + 300
            C.append(dict(window=win, frame0=a, frame1=a + 300, pairs=f"0>1@{a}-{a + 300}", truth=f"{NAMES[who[0]]}>{NAMES[who[1]]}"))
    pd.DataFrame(W).to_csv(d / "chases" / "windows.csv", index=False)
    pd.DataFrame(C).to_csv(d / "chases" / "chases.csv", index=False)
    pd.concat(U).to_csv(d / "uwb.csv", index=False)
    m = [[.5, .5], [.5, 2.5], [2.5, 2.5], [2.5, .5]]
    cfg = dict(chases="chases", uwb="uwb.csv", out="names", offset_range_s=[-20, 40],
               start_points=dict(px=(to_px(m) + [[15, -10], [-12, 14], [10, 12], [-14, -9]]).tolist(), m=m))
    (d / "chase_names.json").write_text(json.dumps(cfg))
    return d


def test_a_trial_from_files_to_names(trial):
    out = un.run(str(trial / "chase_names.json"), workers=1, log=lambda m: None)
    cal = json.load(open(out["calibration"]))
    assert abs(cal["offset_s"] - OFF) < .15 and cal["held_out_m"] < .3
    assert [q[1] for q in cal["files"]] == pytest.approx([OFF, OFF + 6, OFF], abs=.25)
    N = pd.read_csv(out["chases_named"])
    assert len(N) == 7 and N.named.mean() >= .7
    n = N[N.named]
    assert (n.leader_name + ">" + n.follower_name == n.truth).all()


def test_the_chance_check_names_hardly_any(trial):
    out = un.run(str(trial / "chase_names.json"), workers=1, shift_s=25.0, log=lambda m: None)
    assert pd.read_csv(out["chases_named"]).named.sum() == 0


def test_what_is_missing_is_said(trial, tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({"chases": "x"}))
    with pytest.raises(ValueError, match="uwb, start_points, out"):
        un.run(str(tmp_path / "c.json"))
    cfg = json.loads((trial / "chase_names.json").read_text())
    with pytest.raises(ValueError, match="no such animal"):
        un.load_reads(str(trial / "names" / "uwb_reads.npz"), {"M9": "2026-01-06"})
    with pytest.raises(ValueError, match="four points"):
        un.FloorMap.from_points(cfg["start_points"]["px"][:3], cfg["start_points"]["m"][:3])


def test_the_picture_draws(scene):
    r = name(scene[0], reads(scene[1]))
    img = un.draw(r["solution"], [np.empty((0, 2))] * 4, NAMES)
    assert img.shape == (720, 720, 3) and (img != 24).any()
