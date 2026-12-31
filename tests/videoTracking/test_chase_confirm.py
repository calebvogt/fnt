"""confirm-chases: a chase stays only when the mask model sees two animals around it. No model is needed here: a stand-in
counts bright squares in small drawn videos.

Runs under pytest.
"""
import cv2
import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking import chase_confirm as cc


def film(path, squares, n=60, fps=30.0):
    """A video with ``squares(i)`` -> [(x, y, side)] bright squares in frame i."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for i in range(n):
        f = np.zeros((240, 320, 3), np.uint8)
        for x, y, s in squares(i):
            f[y:y + s, x:x + s] = 255
        w.write(f)
    w.release()
    return str(path)


class StandIn:
    """One mask per bright square."""
    device = "cpu"

    def use_source(self, path):
        self.path = path

    def predict(self, rgb, conf):
        n, lab, st, _ = cv2.connectedComponentsWithStats((rgb[:, :, 0] > 127).astype(np.uint8))
        keep = [k for k in range(1, n) if st[k, 4] > 20]
        return dict(scores=np.ones(len(keep)), boxes=np.zeros((len(keep), 4)), masks=np.array([lab == k for k in keep]))


def folder(tmp_path, videos):
    pd.DataFrame([dict(video=v, frame0=25, frame1=35, t0_s=25 / 30, t1_s=35 / 30, span_s=.33, leader=2, follower=1, x=10., y=10.,
                       tracks_csv="", pairs="2>1@25-35") for v in videos]).to_csv(tmp_path / "chases.csv", index=False)
    return str(tmp_path)


def test_one_animal_is_not_a_chase_and_two_are(tmp_path):
    one = film(tmp_path / "one.avi", lambda i: [(20 + 3 * i, 100, 30)])
    two = film(tmp_path / "two.avi", lambda i: [(20 + 3 * i, 100, 30), (100 + 3 * i, 100, 30)])
    out = cc.confirm(folder(tmp_path, [one, two]), "", infer=StandIn(), log=lambda m: None)
    assert out.confirmed.tolist() == [0, 1]
    assert out.two_seen.tolist()[0] == 0 and out.most_seen.tolist() == [1, 2]
    bouts = pd.read_csv(tmp_path / "bouts_confirmed.csv")
    assert bouts.video.tolist() == [two] and bouts.focal.tolist() == [1]


def test_running_past_a_sitting_animal_is_not_a_chase(tmp_path):
    sits = film(tmp_path / "sits.avi", lambda i: [(5 + 5 * i, 60, 30), (200, 160, 30)])
    missed_at_times = film(tmp_path / "blinks.avi", lambda i: [(5 + 5 * i, 60, 30)] + ([(200, 160, 30)] if i % 9 < 5 else []))
    out = cc.confirm(folder(tmp_path, [sits, missed_at_times]), "", infer=StandIn(), log=lambda m: None)
    assert (out.two_seen >= cc.LEAST).all() and out.confirmed.tolist() == [0, 0]


def test_the_body_length_comes_from_the_count(tmp_path):
    v = film(tmp_path / "two.avi", lambda i: [(20 + 3 * i, 100, 30), (100 + 3 * i, 100, 30)])
    f = folder(tmp_path, [v])
    pd.read_csv(tmp_path / "chases.csv").assign(window="a").to_csv(tmp_path / "chases.csv", index=False)
    pd.DataFrame([dict(window="a", body_px=400.)]).to_csv(tmp_path / "windows.csv", index=False)
    assert cc.confirm(f, "", infer=StandIn(), log=lambda m: None).confirmed.tolist() == [0]     # too slow for so long a body


def test_a_tail_on_its_own_is_not_a_second_animal(tmp_path):
    v = film(tmp_path / "tail.avi", lambda i: [(20 + 3 * i, 100, 40), (80 + 3 * i, 100, 10)])
    assert cc.confirm(folder(tmp_path, [v]), "", infer=StandIn(), log=lambda m: None).confirmed.tolist() == [0]


def test_two_in_a_single_frame_are_not_enough(tmp_path):
    v = film(tmp_path / "flash.avi", lambda i: [(20, 100, 30)] + ([(200, 100, 30)] if i < 12 else []))
    out = cc.confirm(folder(tmp_path, [v]), "", infer=StandIn(), log=lambda m: None)
    assert out.two_seen.tolist() == [1] and out.confirmed.tolist() == [0]


def test_the_count_is_left_as_it_was_and_an_empty_one_is_fine(tmp_path):
    f = folder(tmp_path, [film(tmp_path / "one.avi", lambda i: [(20, 100, 30)])])
    before = (tmp_path / "chases.csv").read_bytes()
    cc.confirm(f, "", infer=StandIn(), log=lambda m: None)
    assert (tmp_path / "chases.csv").read_bytes() == before
    pd.read_csv(tmp_path / "chases.csv").iloc[:0].to_csv(tmp_path / "chases.csv", index=False)
    assert len(cc.confirm(f, "", infer=StandIn(), log=lambda m: None)) == 0
    assert len(pd.read_csv(tmp_path / "bouts_confirmed.csv")) == 0


def test_no_chases_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="motion-chases"):
        cc.confirm(str(tmp_path), "", infer=StandIn())
