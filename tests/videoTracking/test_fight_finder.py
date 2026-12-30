"""Candidate fights on drawn patches: a tumble is listed; a run together, a rest and a brush past are not.

Runs under pytest, or directly.
"""
import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking import fight_finder as ff
from fnt.videoTracking import trail_chase as tc

FPS, BODY, ONE = 30.0, 100.0, 5000.0


def alone(track, x, y, f0, speed=0.0):
    n = len(x)
    return pd.DataFrame(dict(frame=np.arange(n) + f0, track=track, cx=x, cy=y, speed=speed, merged=0, area=ONE, major=100.0, minor=55.0,
                             angle=0.0, moved=.5))


def runner(track, f0, n, x0, y0, bls=8.0):
    return alone(track, x0 + np.arange(n) * bls * BODY / FPS, np.full(n, float(y0)), f0, bls)


def patch(track, f0, n, turn_dps, moved, travel_bls=0.0, swell=0.0, x0=500.0):
    t = np.arange(n) / FPS
    a = np.radians(turn_dps) * t
    return pd.DataFrame(dict(frame=np.arange(n) + f0, track=track, cx=x0 + travel_bls * BODY * t, cy=500.0, speed=travel_bls, merged=1,
                             area=ONE * (1.8 + swell * np.sin(t * 12)), major=150.0, minor=80.0, angle=(a + np.pi / 2) % np.pi - np.pi / 2, moved=moved))


def scene(*parts):
    return pd.concat([runner(90, 2000, 120, 100, 900), *parts], ignore_index=True)


def test_a_tumble_that_ends_in_a_bolt_is_found_and_scores_high():
    T = scene(patch(1, 100, 60, 400, .5, swell=.3), patch(2, 100, 60, 400, .5, swell=.3), runner(2, 160, 40, 520, 500))
    f = ff.fights(T, BODY, FPS)
    assert len(f) == 1 and (f[0]["frame0"], f[0]["frame1"]) == (100, 159)
    assert f[0]["runner"] == 2 and f[0]["bolt_bls"] > 5 and f[0]["score"] > 3 and 330 < f[0]["turn_dps"] < 420


def test_the_same_tumble_without_a_bolt_scores_less():
    a = ff.fights(scene(patch(1, 100, 60, 400, .5), runner(2, 160, 40, 520, 500)), BODY, FPS)[0]
    b = ff.fights(scene(patch(1, 100, 60, 400, .5)), BODY, FPS)[0]
    assert b["runner"] == -1 and a["score"] > b["score"] + .9


@pytest.mark.parametrize("p", [
    dict(turn_dps=20, moved=.5, travel_bls=8.0),             # two running as one patch
    dict(turn_dps=10, moved=.5),                             # moving, but neither turning nor changing its outline
    dict(turn_dps=300, moved=.1),                            # little of it changes: stirring in a huddle
])
def test_other_contact_is_not(p):
    assert ff.fights(scene(patch(1, 100, 60, **p)), BODY, FPS) == []


def test_a_brush_past_is_too_short():
    assert ff.fights(scene(patch(1, 100, 6, 500, .6)), BODY, FPS) == []


def test_two_chasing_round_a_dish_are_not():
    p = patch(1, 100, 60, 300, .8, swell=.3)
    a = np.linspace(0, 2 * np.pi, 60)                        # once round in two seconds, 10 body lengths of path, back where it began
    assert ff.fights(scene(p.assign(cx=500 + 160 * np.cos(a), cy=500 + 160 * np.sin(a))), BODY, FPS) == []
    assert len(ff.fights(scene(p.assign(cx=500 + 30 * np.cos(a))), BODY, FPS)) == 1


def test_two_patches_as_large_as_two_animals_need_no_flag():
    assert len(ff.fights(scene(patch(1, 100, 60, 400, .5).assign(merged=0)), BODY, FPS)) == 1


def test_a_long_tumble_ranks_above_a_short_one():
    f = ff.fights(scene(patch(1, 100, 60, 400, .5), patch(1, 900, 15, 400, .5)), BODY, FPS)
    assert f[0]["score"] > 1.5 * f[1]["score"]


def test_rounds_close_together_are_one_event():
    f = ff.fights(scene(patch(1, 100, 30, 400, .5), patch(1, 190, 30, 400, .5), patch(1, 900, 30, 400, .5)), BODY, FPS)
    assert [q["contacts"] for q in f] == [2, 1]


def test_the_shape_survives_preparing_and_saving():
    n = 60
    ang = np.linspace(1.4, 1.4 + 1.0, n)                     # passes the vertical, where the angle jumps by half a turn
    T = pd.DataFrame(dict(frame=np.arange(n), track=1, x=np.arange(n) * 20.0, y=100.0, area=ONE, merged=0, major=100.0, minor=50.0,
                          angle=(ang + np.pi / 2) % np.pi - np.pi / 2, moved=.4))
    out = tc.tracks_table(tc.prepare(T.drop(index=[20, 21]), BODY, FPS), FPS, BODY)
    assert set(tc.SHAPE) <= set(out.columns)
    assert np.allclose(np.sin(out.angle - ang), 0, atol=.02)
    assert "angle" not in tc.tracks_table(tc.prepare(T[["frame", "track", "x", "y"]], BODY, FPS), FPS, BODY)


def test_a_folder_from_tracks_to_a_review_list(tmp_path):
    T = scene(patch(1, 100, 60, 400, .5), patch(1, 900, 30, 200, .3))
    T.to_csv(tmp_path / "v_0_tracks.csv", index=False)
    W = pd.DataFrame([dict(file_clock="2026-01-05 10:00:00", video="v.mp4", start_s=0.0, dur_s=60, window="v_0", body_px=BODY, scene="open", chases=0)])
    W.to_csv(tmp_path / "windows.csv", index=False)
    p = ff.run(str(tmp_path), log=lambda m: None, top=1)
    D, B = pd.read_csv(p["fights"]), pd.read_csv(p["fight_bouts"])
    assert len(D) == 2 and D.score.is_monotonic_decreasing and D.clock[0].startswith("2026-01-05 10:00:03")
    assert len(B) == 1 and B.kind[0] == "fight" and {"focal", "other", "frame0", "frame1", "tracks_csv", "cx", "cy"} <= set(B.columns)
    assert len(pd.read_csv(ff.run(str(tmp_path), log=lambda m: None, since="2026-01-05 11:00")["fights"])) == 0
    T.drop(columns="angle").to_csv(tmp_path / "v_0_tracks.csv", index=False)
    with pytest.raises(ValueError, match="run motion-chases on them again"):
        ff.run(str(tmp_path), log=lambda m: None)
