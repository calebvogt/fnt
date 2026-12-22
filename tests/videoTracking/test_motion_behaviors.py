"""Basic behaviours from tracks alone (no video), on drawn paths: 40-px body, 15 frames a second.

Runs under pytest, or directly.
"""
import csv
import os

import numpy as np
import pandas as pd

from fnt.videoTracking import motion_behaviors as mb

FPS, BODY = 15.0, 40.0


def line(n, speed_bls, x0=100.0, y0=200.0, start=0, direction=1.0):
    """``n`` frames along x at ``speed_bls`` body lengths a second."""
    return pd.DataFrame({"frame": np.arange(n) + start, "x": x0 + direction * speed_bls * BODY / FPS * np.arange(n),
                         "y": float(y0)})


def table(*tracks):
    return pd.concat([t.assign(track=i, merged=0, area=470.0) for i, t in enumerate(tracks)], ignore_index=True)


def kinds(E, *which):
    return [e for e in E if e["kind"] in which]


def test_a_long_fast_stretch_is_a_run_and_a_short_one_a_dart():
    E = mb.events(table(line(45, 6)), BODY, FPS)
    assert [e["kind"] for e in E] == ["run"] and 5 < E[0]["speed_bls"] < 7 and E[0]["recipient"] == ""
    slow = line(30, 1.5)
    burst = line(8, 7, x0=slow.x.iloc[-1], start=30)
    after = line(30, 1.5, x0=burst.x.iloc[-1], start=38)
    E = mb.events(table(pd.concat([slow, burst, after])), BODY, FPS)
    assert len(kinds(E, "dart")) == 1 and not kinds(E, "run") and len(kinds(E, "walk")) == 2


def test_walking_and_pausing():
    walk = line(30, 1.5)
    still = pd.DataFrame({"frame": np.arange(30, 60), "x": walk.x.iloc[-1], "y": 200.0})
    E = mb.events(table(pd.concat([walk, still]), line(60, 6, y0=900.0)), BODY, FPS)   # the runner keeps the walker's track
    mine = [e for e in E if e["actor"] == 0 and e["recipient"] == ""]
    assert [e["kind"] for e in mine] == ["walk", "pause"]


def test_the_one_that_moves_is_the_one_that_approaches_and_leaves():
    still = pd.DataFrame({"frame": np.arange(150), "x": 600.0 + 0.4 * np.sin(np.arange(150)), "y": 200.0})
    there = line(52, 2.0, x0=600 - 8 * BODY)                         # walks up to a body length or so away
    stay = pd.DataFrame({"frame": np.arange(52, 90), "x": there.x.iloc[-1], "y": 200.0})
    back = line(52, 2.0, x0=there.x.iloc[-1], start=90, direction=-1.0)
    E = mb.pair_events(mb.tc.prepare(table(still, pd.concat([there, stay, back])), BODY, FPS,
                                     mb.tc.Rule(min_track_bl=0.0)), BODY, FPS)
    ap, le, ne = kinds(E, "approach"), kinds(E, "leave"), kinds(E, "near")
    assert len(ap) == 1 and (ap[0]["actor"], ap[0]["recipient"]) == (1, 0)
    assert len(le) == 1 and (le[0]["actor"], le[0]["recipient"]) == (1, 0)
    assert len(ne) == 1 and ne[0]["min_dist_bl"] < 1.5 and ap[0]["frame1"] < le[0]["frame0"]


def test_passing_far_apart_is_nothing_social():
    E = mb.events(table(line(60, 2.0), line(60, 2.0, y0=200 + 6 * BODY, x0=900, direction=-1.0)), BODY, FPS)
    assert not kinds(E, *mb.SOCIAL)


def test_slow_trail_following_is_a_follow_and_fast_a_chase():
    E = mb.events(table(line(90, 2.5), line(90, 2.5, x0=100 - 2.5 * BODY * 0.6)), BODY, FPS)
    fo = kinds(E, "follow")
    assert len(fo) == 1 and (fo[0]["actor"], fo[0]["recipient"]) == (1, 0) and not kinds(E, "chase")
    E = mb.events(table(line(60, 8), line(60, 8, x0=100 - 8 * BODY * 0.5)), BODY, FPS)
    ch = kinds(E, "chase")
    assert len(ch) == 1 and (ch[0]["actor"], ch[0]["recipient"]) == (1, 0) and not kinds(E, "follow")
    assert 7 < ch[0]["recipient_vmax_bls"] < 9 and 3.5 < ch[0]["min_dist_bl"] < 4.5      # the fled animal's top speed; the gap


def test_summary_counts_every_kind():
    S = mb.summary(mb.events(table(line(45, 6)), BODY, FPS))
    assert S["n_run"] == 1 and 2.5 < S["s_run"] <= 3.0 and S["n_chase"] == 0 and set(S) == {p + k for p in ("n_", "s_") for k in mb.KINDS}


def test_run_scores_a_folder_and_draws_a_review_session(tmp_path, monkeypatch):
    from fnt.videoTracking import motion_particles
    monkeypatch.setattr(motion_particles, "video_fps", lambda v: FPS)
    mb._FPS.clear()
    T = table(line(60, 8), line(60, 8, x0=100 - 8 * BODY * 0.5))
    tracks = mb.tc.prepare(T, BODY, FPS)
    (tmp_path / "part1").mkdir()
    mb.tc.tracks_table(tracks, FPS, BODY).to_csv(tmp_path / "part1" / "w0_tracks.csv", index=False)
    with open(tmp_path / "windows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["trial", "video", "start_s", "dur_s", "window", "seconds_read", "body_px", "scene", "chases"])
        w.writeheader()
        w.writerow(dict(trial="T1", video="v.mp4", start_s=0, dur_s=4, window="w0", seconds_read=4, body_px=BODY, scene="open", chases=1))
        w.writerow(dict(trial="T1", video="v.mp4", start_s=4, dur_s=4, window="w1", seconds_read=4, body_px=BODY, scene="open", chases=0))
    said = []
    paths = mb.run(str(tmp_path), review=5, log=said.append, species="vole")
    import json
    S = json.load(open(paths["behavior_settings"]))
    assert S["species"] == "vole" and S["run_bls"] == mb.SPECIES["vole"].run_bls and S["chase"]["min_path_bl"] == 8.0
    D, W, B = (pd.read_csv(paths[k]) for k in ("behaviors", "behavior_windows", "behavior_bouts"))
    assert (D.species == "vole").all() and (W.species == "vole").all()
    assert set(D.kind) >= {"run", "chase"} and (D.trial == "T1").all() and D.tracks_csv.map(os.path.exists).all()
    assert list(W.n_chase) == [1, 0] and W.tracks.tolist() == [2, 0]
    assert set(B.kind) <= set(mb.SOCIAL) and "chase" in set(B.kind) and {"focal", "other", "frame0", "pairs"} <= set(B.columns)
    assert any("no tracks for w1" in m for m in said)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
