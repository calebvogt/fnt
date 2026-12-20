"""Films for checking chases by eye: the reel, the tiles and the four-panel explanation.

The synthetic clip of test_motion_particles (two mice running laps, one 0.6 s behind the
other) is counted by the command-line runner, then filmed. The tests check that each
film is written, is as long as the chases it shows, and that the orange chase border is
on the frames inside the chase and not on those before it.

Runs under pytest, or directly.
"""
import os

import cv2
import numpy as np
import pytest

from fnt.videoTracking import chase_clips as cc
from fnt.videoTracking import trail_chase as tc

from test_motion_particles import BODY, FPS, N, make_video


def frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
    cap.release()
    return out


@pytest.fixture(scope="module")
def counted(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    video = str(d / "CAM1_clip.avi")
    make_video(video)
    out = str(d / "out")
    tc.run([{"video": video, "start_s": 0, "dur_s": N / FPS, "trial": "T1"}], out, body_px=BODY, log=lambda m: None)
    rows = cc.read_rows(os.path.join(out, "chases.csv"))
    assert len(rows) == 1
    return out, rows[0]


def test_the_reel_and_the_tiles_show_every_chase(counted):
    out, c = counted
    paths = cc.render(out, pad_s=1.0, grid=(2, 2), log=lambda m: None)
    n = int(c["frame1"]) - int(c["frame0"]) + 1 + 2 * FPS
    reel, tiles = frames(paths["reel"]), frames(paths["tiles"])
    n = min(n, N - max(0, int(c["frame0"]) - FPS))          # the clip stops where the video does
    assert abs(len(reel) - n) <= 1 and len(tiles) == len(reel)
    assert reel[0].shape[:2] == (720, 960) and tiles[0].shape[1] == 1920


def test_the_chase_border_is_on_the_chase_only():
    img = np.full((240, 320, 3), 128, np.uint8)
    c = dict(frame0=30, frame1=60, path_bl=20, speed_bls=8, vmax_bls=9, span_s=2, video="CAM1_clip.avi")
    before, during = img.copy(), img.copy()
    cc.caption(before, c, 10, 0, 1, FPS)
    cc.caption(during, c, 40, 0, 1, FPS)
    orange = np.array(cc.ORANGE)
    assert (during[100, 1] == orange).all() and not (before[100, 1] == orange).all()


def test_lettering_sits_on_a_see_through_plate():
    img = np.full((60, 300, 3), 200, np.uint8)
    cc.text(img, "chaser", 10, 30)
    plate = img[18, 8]                                      # left of the letters, inside the plate
    assert 40 < plate[0] < 200, "the plate should darken the frame, not black it out"


def test_the_explanation_has_four_panels_and_finds_the_chase(counted, tmp_path):
    out, c = counted
    path = cc.explain_chases(out, str(tmp_path), count=1, pad_s=0.5, log=lambda m: None)
    got = frames(path)
    assert got and got[0].shape[:2] == (1080, 1440)
    last = got[len(got) // 2]
    panel4 = last[540:, 720:]
    assert (np.abs(panel4[2, 300].astype(int) - np.array(cc.ORANGE)) < 40).all(), "panel 4 marks the counted chase"


def test_the_reel_can_carry_a_speed_trace(counted, tmp_path):
    paths = cc.render(counted[0], str(tmp_path), pad_s=0.5, tiles=False, speed=True, log=lambda m: None)
    assert frames(paths["reel"])[0].shape[:2] == (720 + cc.STRIP, 960)


def test_the_speed_strip_draws_each_animal_in_its_colour():
    f = np.arange(100)
    img = cc.speed_strip(400, 120, 0, 99, [(f, np.full(100, 10.0), cc.ORANGE, "chaser"),
                                           (f, np.full(100, 2.0), cc.BLUE, "chased")], cursor=50, span=(20, 80))
    assert img.shape == (120, 400, 3)
    rows_orange = np.where((img[:, 200] == np.array(cc.ORANGE)).all(1))[0]
    rows_blue = np.where((img[:, 200] == np.array(cc.BLUE)).all(1))[0]
    assert len(rows_orange) and len(rows_blue) and rows_orange.mean() < rows_blue.mean()   # faster is higher


def test_pairs_can_be_filled_in_for_a_folder_counted_before(counted):
    import csv
    out, c = counted
    assert c["pairs"], "a new count lists its pairs"
    for name in ("chases.csv", "bouts.csv"):                     # as an older count left them
        p = os.path.join(out, name)
        rows = cc.read_rows(p)
        cols = [k for k in rows[0] if k != "pairs" and not k.startswith("_")]
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    assert tc.add_pairs(out) == 1
    got = tc.parse_pairs(cc.read_rows(os.path.join(out, "bouts.csv"))[0]["pairs"])
    assert got and all(int(c["frame0"]) <= p[3] and p[2] <= int(c["frame1"]) for p in got)


def test_crop_box_stays_inside_the_frame_and_keeps_its_shape():
    pts = np.array([[5.0, 5.0], [60.0, 40.0]])
    x0, y0, x1, y1 = cc.crop_box(pts, 40, 640, 480)
    assert x0 >= 0 and y0 >= 0 and x1 <= 640 and y1 <= 480
    assert abs((x1 - x0) / (y1 - y0) - 4 / 3) < 0.02


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
