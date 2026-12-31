"""learn-caps / read-caps: the moments with one animal alone, the clock check, what a reading is worth, and a small run from
UWB file to evidence table on drawn videos (random weights: no download).

Runs under pytest.
"""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking import cap_reader as cr
from fnt.videoTracking.uwb_names import Reads

BOX = {"Z1": (0.0, 0.5, 0.0, 0.5), "Z2": (2.0, 2.5, 0.0, 0.5)}


def reads(paths, gone=None, n=200):
    """``paths``: animal -> function(second) -> (x, y) or None."""
    a, s, x, y = [], [], [], []
    for i, f in enumerate(paths.values()):
        for t in range(n):
            p = f(t)
            if p is not None:
                a.append(i), s.append(t + .5), x.append(p[0]), y.append(p[1])
    return Reads(list(paths), a, s, x, y, gone)


def test_alone_needs_one_inside_and_everybody_else_far():
    M = cr.alone_seconds(reads({"M1": lambda t: (.25, .25), "F2": lambda t: (.25, .30) if t < 100 else (1.5, 1.5)}), BOX)
    assert set(M.box) == {"Z1"} and set(M.animal) == {"M1"}
    assert M.second.min() > 100 and M.second.max() > 180 and (M.second % cr.EVERY_S == 0).all()
    near = cr.alone_seconds(reads({"M1": lambda t: (.25, .25), "F2": lambda t: (.7, .25)}), BOX)
    assert len(near) == 0                                    # 20 cm outside the wall may well be inside


def test_a_silent_tag_could_be_anywhere_unless_the_animal_has_gone():
    p = {"M1": lambda t: (.25, .25), "F2": lambda t: (1.5, 1.5) if t < 60 else None}
    assert cr.alone_seconds(reads(p), BOX).second.max() < 75
    assert cr.alone_seconds(reads(p, {"F2": 60}), BOX).second.max() > 180


def test_moments_go_to_the_right_video_and_the_offset_is_added():
    M = pd.DataFrame({"box": "Z1", "second": [100, 1000], "animal": "M1"})
    got = cr.in_videos(M, {"Z1": [(1100.0, "b.mp4"), (150.0, "a.mp4")]}, lambda s: 120.0)
    assert got.video.tolist() == ["a.mp4", "b.mp4"] and got.into.tolist() == [70.0, 20.0]


def test_crop_past_the_edge_keeps_its_size():
    f = np.arange(100 * 80, dtype=np.uint8).reshape(80, 100)
    assert cr.crop(f, 2, 78, 40).shape == (40, 40)
    assert (cr.crop(f, 50, 40, 40) == f[20:60, 30:70]).all()


def test_a_reader_that_is_too_sure_is_held_back():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 900)
    said = np.where(rng.random(900) < .7, y, (y + 1) % 3)      # right 70 % of the time, claims 99 %
    P = np.full((900, 3), .005)
    P[np.arange(900), said] = .99
    c = cr.calibrate(P, y, np.arange(900))
    top = np.exp(cr.nats(P, c["temper"])).max(1).mean()
    assert abs(top - .7) < .07


def test_the_same_picture_again_is_no_new_evidence():
    rng = np.random.default_rng(2)
    y = np.repeat(rng.integers(0, 2, 200), 5)                 # visits of five pictures that all say the same
    said = np.where(np.repeat(rng.random(200) < .8, 5), y, 1 - y)
    P = np.full((1000, 2), .2)
    P[np.arange(1000), said] = .8
    assert cr.calibrate(P, y, np.repeat(np.arange(200), 5))["again"] >= .8


def test_unreadable_says_nothing_and_sex_can_be_known_without_the_name():
    names = ["F1", "F2", "M3", "M4"]
    d = cr.summarize(cr.nats(np.full((3, 4), .25), 1), names, 1)
    assert d["margin"] == 0 and d["sex_margin"] == 0
    d = cr.summarize(cr.nats(np.array([[.01, .01, .49, .49]]), 1), names, 1)
    assert d["sex"] == "M" and d["sex_margin"] > 2 and d["margin"] < .1
    assert cr.sexes(["A1", "B2"]) is None and cr.sexes(["M1", "M2"]) is None


def test_pictures_are_drawn_evenly_from_each_box():
    D = pd.DataFrame({"box": ["Z1"] * 130 + ["Z2"] * 60, "animal": ["M1"] * 100 + ["F2"] * 30 + ["M1"] * 60, "file": "x"})
    w = cr.even_weights(D)
    assert w[:100].sum() == pytest.approx(w[100:130].sum())
    assert w[130:].sum() == 0                                # a box with one animal would teach the box


def test_a_stretch_ends_where_animals_touch_and_a_near_mark_is_not_read():
    b = lambda x: [x, 0, x + 40, 40]                         # noqa: E731
    frame = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    obj = np.array([1, 2] * 4)
    box = np.array([b(0), b(300), b(0), b(30), b(0), b(60), b(0), b(300)], float)
    run, clear = cr.stretches(frame, obj, box, 100, 30)
    assert run[2] == run[3] == -1 and len(set(run[[0, 4]])) == 2 and run[4] == run[6]
    assert clear.tolist() == [True, True, False, False, False, False, True, True]


# ------------------------------------------------------------------ whole run on drawn videos
class StandIn:
    """One box per dark body."""
    device = "cpu"

    def use_source(self, path):
        pass

    def predict(self, rgb, conf):
        n, lab, st, _ = cv2.connectedComponentsWithStats((rgb[:, :, 0] < 90).astype(np.uint8))
        k = [i for i in range(1, n) if st[i, 4] > 200]
        return dict(scores=np.ones(len(k)), boxes=np.array([[st[i, 0], st[i, 1], st[i, 0] + st[i, 2], st[i, 1] + st[i, 3]] for i in k]), masks=None)


def animal(t):
    """Visits of 40 s with 40 s of nobody between them, by turns."""
    return "" if t % 80 >= 40 else "M1" if (t // 80) % 2 == 0 else "F2"


@pytest.fixture
def trial(tmp_path):
    lag, n = 60, 1600
    v = cv2.VideoWriter(str(tmp_path / "cam.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 2, (160, 120))
    for i in range(2 * (n + lag)):
        t = i / 2 - lag
        f = np.full((120, 160, 3), 150, np.uint8)
        if t >= 0 and animal(int(t)) and 2 < t % 40 < 38:
            cv2.rectangle(f, (60, 45), (100, 75), (30, 30, 30), -1)
            cv2.circle(f, (70, 60), 8, (250, 250, 250), -1 if animal(int(t)) == "M1" else 2)
        v.write(f)
    v.release()
    rows = []
    for a in ("M1", "F2"):
        for t in range(n):
            x, y = (.25, .25) if animal(t) == a and 1 < t % 40 < 39 else (1.5, 1.5)
            rows.append((pd.Timestamp("2026-01-01") + pd.Timedelta(seconds=t + .5), x, y, a[0], a[1:]))
    pd.DataFrame(rows, columns=["Timestamp", "location_x", "location_y", "sex", "identity"]).to_csv(tmp_path / "uwb.csv", index=False)
    pd.DataFrame([("Z1", 0, 0), ("Z1", .5, .5)], columns=["zone_name", "x", "y"]).to_csv(tmp_path / "zones.csv", index=False)
    cfg = dict(uwb="uwb.csv", zones="zones.csv", videos={"Z1": "*.avi"}, model="none", out="caps", offset_s=lag,
               video_starts={"cam.avi": "2026-01-01 00:00"})
    (tmp_path / "caps.json").write_text(json.dumps(cfg), encoding="utf-8")
    return tmp_path


def test_clocks_that_do_not_agree_stop_the_run(trial):
    cfg = json.loads((trial / "caps.json").read_text())
    cfg["offset_s"] = 20
    (trial / "bad.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):     # 40 s off: the camera sees an empty box
        cr.learn(str(trial / "bad.json"), "cpu", 1, lambda m: None, infer=StandIn(), weights=cr.BACKBONE + ".yaml")


def test_from_tags_to_evidence(trial, monkeypatch):
    monkeypatch.setattr(cr, "SIDE", 64)
    said = []
    info = cr.learn(str(trial / "caps.json"), "cpu", 1, said.append, infer=StandIn(), weights=cr.BACKBONE + ".yaml")
    out = trial / "caps"
    assert info["names"] == ["F2", "M1"] and info["test"]["pictures"] >= 20
    assert all((out / f).exists() for f in ("reader.pt", "reader.json", "pictures.csv", "test.csv"))
    D = pd.read_csv(out / "pictures.csv")
    assert (D.animal == [animal(s) for s in D.second]).all()   # the name is the animal the video shows
    assert "clock check: one animal in view at 100%" in " ".join(said)
    said.clear()
    cr.learn(str(trial / "caps.json"), "cpu", 1, said.append, weights=cr.BACKBONE + ".yaml")
    assert "already there" in said[0]                         # the pictures are used again, no model needed

    from fnt.videoTracking import track_store
    d = trial / "cam_MaskTracker"
    d.mkdir()
    (d / "run_settings.json").write_text(json.dumps(dict(video=str(trial / "cam.avi"), fps=2, frames=920)))
    (d / "cam_tracks.h5").write_bytes(b"")
    class Store:
        frame = np.arange(300, 340)
        object_id = np.ones(40, int)
        bbox = np.tile([60, 45, 100, 75], (40, 1))
        def __init__(self, p): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setattr(track_store, "TrackMaskReader", Store)
    assert cr.read([str(trial)], str(out), 2.0, "cpu", lambda m: None) == 1
    T = pd.read_csv(d / "cap_evidence.csv")
    assert len(T) == 1 and T.pictures[0] == 10 and {"ev_F2", "ev_M1", "sex", "margin"} <= set(T)
