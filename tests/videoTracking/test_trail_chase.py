"""Chases from tracks alone (no video): the trail rule and the box rule on drawn paths.

Paths are in pixels with a 40-px body at 15 frames a second unless a test says otherwise.

Runs under pytest, or directly.
"""
import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking import trail_chase as tc

FPS, BODY = 15.0, 40.0


def lap(n, speed_bls, lag_s=0.0, fps=FPS, body=BODY, radius_bl=3.0, centre=(400.0, 300.0), start=0):
    """``n`` frames of running round a circle at ``speed_bls``; ``lag_s`` behind."""
    t = (np.arange(n) - lag_s * fps) / fps
    a = speed_bls * t / radius_bl
    return pd.DataFrame({"frame": np.arange(n) + start, "x": centre[0] + radius_bl * body * np.cos(a),
                         "y": centre[1] + radius_bl * body * np.sin(a)})


def table(*tracks):
    return pd.concat([t.assign(track=i, merged=0, area=470.0) for i, t in enumerate(tracks)], ignore_index=True)


def test_running_the_others_trail_is_a_chase():
    found = tc.chases(table(lap(60, 8), lap(60, 8, lag_s=0.5)), BODY, FPS)
    assert len(found) == 1
    c = found[0]
    assert (c["leader"], c["follower"]) == (0, 1)
    assert c["path_bl"] > 20 and 7 < c["speed_bls"] < 9 and c["kind"] == "chase"


def test_running_side_by_side_is_not():
    a = pd.DataFrame({"frame": np.arange(60), "x": 100 + 20.0 * np.arange(60), "y": 200.0})
    b = a.assign(y=200.0 + 3 * BODY)
    assert tc.chases(table(a, b), BODY, FPS) == []


def test_running_at_once_in_different_places_is_not():
    assert tc.chases(table(lap(60, 8), lap(60, 8, centre=(1200.0, 300.0))), BODY, FPS) == []


def test_walking_after_another_is_not():
    assert tc.chases(table(lap(90, 2), lap(90, 2, lag_s=0.5)), BODY, FPS) == []


def test_a_short_dash_is_not():
    assert tc.chases(table(lap(12, 8), lap(12, 8, lag_s=0.4)), BODY, FPS) == []


def test_a_broken_track_is_still_one_chase():
    follower = lap(60, 8, lag_s=0.5)
    first, second = follower[follower.frame < 25], follower[follower.frame > 29]
    T = pd.concat([lap(60, 8).assign(track=0), first.assign(track=1), second.assign(track=2)], ignore_index=True)
    found = tc.chases(T.assign(merged=0, area=470.0), BODY, FPS)
    assert len(found) == 1 and found[0]["leader"] == 0 and found[0]["follower"] in (1, 2)


def test_a_chase_under_cover_and_out_again_is_one_chase():
    """Both vanish for 2.5 s mid-chase (new track ids after): still one chase, joined."""
    a, b = lap(150, 8), lap(150, 8, lag_s=0.5)
    gone = (a.frame >= 50) & (a.frame < 88)
    T = pd.concat([a[a.frame < 50].assign(track=0), b[b.frame < 50].assign(track=1),
                   a[a.frame >= 88].assign(track=2), b[b.frame >= 88].assign(track=3)], ignore_index=True)
    assert gone.any()
    found = tc.chases(T.assign(merged=0, area=470.0), BODY, FPS)
    assert len(found) == 1 and found[0]["n_pairs"] == 2


@pytest.mark.parametrize("fps, body", [(30.0, 40.0), (15.0, 150.0), (25.0, 90.0)])
def test_thresholds_carry_between_frame_rates_and_sizes(fps, body):
    n = int(4 * fps)
    chase = table(lap(n, 8, fps=fps, body=body), lap(n, 8, lag_s=0.5, fps=fps, body=body))
    walk = table(lap(n, 2, fps=fps, body=body), lap(n, 2, lag_s=0.5, fps=fps, body=body))
    assert len(tc.chases(chase, body, fps)) == 1
    assert tc.chases(walk, body, fps) == []


def dash(n, x0, y, v, start=0):
    """A straight dash to the right from ``x0`` at ``v`` px a frame."""
    return pd.DataFrame({"frame": np.arange(n) + start, "x": x0 + v * np.arange(n), "y": float(y)})


def test_two_that_run_and_leave_a_box_together_are_a_chase():
    body = 150.0
    v = 7.0 * body / FPS
    # Both sit, then bolt for the way out on the right; their tracks end there together.
    a = pd.concat([dash(20, 300, 400, 0.0), dash(12, 300, 400, v, start=20)])
    b = pd.concat([dash(23, 150, 430, 0.0), dash(12, 150, 430, v, start=23)])
    found = tc.box_chases(table(a, b), body, FPS)
    assert len(found) == 1 and found[0]["kind"] == "chase"
    # One bolts and leaves; the other runs a little and stays: not a chase.
    stays = pd.concat([dash(23, 150, 430, 0.0), dash(12, 150, 430, v, start=23), dash(40, 150 + 12 * v, 430, 0.0, start=35)])
    assert tc.box_chases(table(a, stays), body, FPS) == []


def test_a_behaviour_windows_rows_give_chases():
    lead, foll = lap(60, 8), lap(60, 8, lag_s=0.5)
    rows = [{"t": int(r.frame), "track": k, "cx": r.x, "cy": r.y, "body_ref": BODY}
            for k, d in ((1, lead), (2, foll)) for r in d.itertuples()]
    found = tc.chases_from_rows(rows, FPS)
    assert len(found) == 1 and (found[0]["leader"], found[0]["follower"]) == (1, 2)
    assert tc.chases_from_rows([], FPS) == []


def test_the_behaviour_rules_take_the_trail_chase_once():
    from fnt.videoTracking import behavior_features as bf

    lead, foll = lap(60, 8), lap(60, 8, lag_s=0.5)
    rows = [{"t": int(r.frame), "frame": int(r.frame), "track": k, "cx": r.x, "cy": r.y, "body_ref": BODY,
             "speed": 8.0, "area": 470, "merged": 0, "me_head": 1.0, "me_mid": 1.0, "me_rear": 1.0}
            for k, d in ((1, lead), (2, foll)) for r in d.itertuples()]
    bouts = bf.candidate_bouts(rows, [], FPS, 60)
    chases = [b for b in bouts if b["kind"] == "chase"]
    assert len(chases) == 1 and (chases[0]["focal"], chases[0]["other"]) == (2, 1)



def test_a_chase_lists_every_pair_of_tracks_it_is_made_of():
    lead = lap(60, 8)
    a, b = lap(60, 8, lag_s=0.5).iloc[:25], lap(60, 8, lag_s=0.5).iloc[40:]      # the follower's track breaks for 1 s
    T = pd.concat([lead.assign(track=0), a.assign(track=1), b.assign(track=2)], ignore_index=True).assign(merged=0, area=470.0)
    found = tc.chases(T, BODY, FPS)
    assert len(found) == 1
    pairs = found[0]["pairs"]
    assert {p[1] for p in pairs} == {1, 2} and all(p[0] == 0 for p in pairs)
    assert tc.parse_pairs(tc.pairs_text(pairs)) == pairs
    assert tc.parse_pairs("") == [] and tc.parse_pairs("junk") == []



def straight(n, x0, y, v_bls, start=0, back=False):
    step = v_bls * BODY / FPS * (-1 if back else 1)
    return pd.DataFrame({"frame": np.arange(n) + start, "x": x0 + step * np.arange(n), "y": float(y)})


def test_chasing_one_then_after_a_pause_another_is_two_chases():
    # 0 flees along y = 100 with 1 behind it; five seconds later 1 goes after 2 somewhere else.
    first = [straight(40, 300, 100, 8), straight(40, 300 - 3 * BODY, 100, 8)]
    second = [straight(40, 300, 500, 8, start=115), straight(40, 300 - 3 * BODY, 500, 8, start=115)]
    idle = pd.DataFrame({"frame": np.arange(40, 115), "x": first[1].x.iloc[-1], "y": np.linspace(100, 500, 75)})
    chaser = pd.concat([first[1], idle, second[1]], ignore_index=True)
    T = pd.concat([first[0].assign(track=0), chaser.assign(track=1), second[0].assign(track=2)],
                  ignore_index=True).assign(merged=0, area=470.0)
    found = tc.chases(T, BODY, FPS)
    assert len(found) == 2
    assert [(c["leader"], c["follower"]) for c in found] == [(0, 1), (2, 1)]
    joined = tc.group(tc.episodes(tc.prepare(T, BODY, FPS), BODY, FPS), 8.0, FPS)
    assert len(joined) == 1, "by time alone the two would be one span"


def test_the_same_two_after_a_pause_are_still_one_chase():
    lead = pd.concat([straight(30, 300, 100, 8), straight(45, 300 + 30 * 8 * BODY / FPS, 100, 0.5, start=30),
                      straight(30, 300 + 30 * 8 * BODY / FPS + 20, 100, 8, start=75)], ignore_index=True)
    foll = lead.assign(x=lead.x.shift(8).bfill() - 0.0)
    found = tc.chases(table(lead, foll), BODY, FPS)
    assert len(found) == 1 and found[0]["n_episodes"] == 2


def test_an_animal_holds_one_role_in_a_chase():
    E = [dict(f0=0, f1=40, dur=2.7, path=20.0, v_f=8.0, vmax=9.0, merged=False, x=0.0, y=0.0, leader=0, follower=1),
         dict(f0=38, f1=48, dur=0.7, path=4.0, v_f=6.0, vmax=7.0, merged=False, x=0.0, y=0.0, leader=1, follower=0)]
    got = tc.group_pairs(E, {}, BODY, FPS)
    assert len(got) == 1 and got[0]["pairs"] == [(0, 1, 0, 40)], "the chased is not shown chasing as both turn"


def test_a_folder_can_be_counted_again_from_its_tracks(tmp_path):
    import csv
    d = tmp_path / "counted"
    d.mkdir()
    T = table(lap(60, 8), lap(60, 8, lag_s=0.5)).rename(columns={"x": "cx", "y": "cy"})
    T["speed"] = 8.0
    T[["frame", "track", "cx", "cy", "speed", "merged"]].to_csv(d / "w0_tracks.csv", index=False)
    video = str(tmp_path / "v.avi")
    import cv2
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    with open(d / "windows.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["trial", "video", "start_s", "dur_s", "window", "seconds_read", "body_px", "scene", "chases"])
        wr.writerow(["T1", video, 0, 4, "w0", 4, BODY, "open", 0])
    paths = tc.recount(str(d), str(tmp_path / "again"), log=lambda m: None)
    chases_ = pd.read_csv(paths["chases"])
    assert len(chases_) == 1 and chases_.trial[0] == "T1" and tc.parse_pairs(chases_.pairs[0])
    assert pd.read_csv(paths["windows"]).chases[0] == 1 and len(pd.read_csv(paths["bouts"])) == 1



def test_a_chaser_turning_to_another_animal_without_stopping_is_one_chase():
    E = [dict(f0=0, f1=30, dur=2.0, path=16.0, v_f=8.0, vmax=9.0, merged=False, x=0.0, y=0.0, leader=0, follower=1),
         dict(f0=40, f1=60, dur=1.4, path=11.0, v_f=8.0, vmax=9.0, merged=False, x=0.0, y=0.0, leader=2, follower=1),
         dict(f0=45, f1=62, dur=1.2, path=9.0, v_f=8.0, vmax=9.0, merged=False, x=0.0, y=0.0, leader=4, follower=3)]
    got = tc.group_pairs(E, {}, BODY, FPS)
    assert [[p[:2] for p in c["pairs"]] for c in got] == [[(0, 1), (2, 1)], [(4, 3)]], \
        "one chaser, two animals chased in turn; another chaser at the same time is its own chase"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_a_too_long_output_folder_is_refused_before_any_video_is_read(tmp_path, monkeypatch):
    import builtins
    real = builtins.open

    def windows_open(path, *a, **k):                    # as Windows without long paths switched on
        if len(str(path)) > 259:
            raise FileNotFoundError(2, "No such file or directory", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(builtins, "open", windows_open)
    with pytest.raises(RuntimeError, match="shorter folder"):
        tc.run([dict(video="x" * 250 + ".mp4", start_s=0, dur_s=1)], str(tmp_path / "out"))
    tc._check_name_fits(str(tmp_path), "short")
    assert not list(tmp_path.glob("*.tmp"))
