"""The live preview of command-line runs (fnt.live_preview) and what motion-chases draws on it."""
import argparse
import csv
import os

import numpy as np
import pytest

from fnt import live_preview as lp
from fnt.videoTracking import trail_chase as tc

from test_motion_particles import BODY, make_video


class Recorder:
    """Stands in for the window: keeps what a run shows."""

    on = True

    def __init__(self):
        self.pictures, self.heads, self.lines, self.bars = [], [], [], []

    def due(self):
        return True

    def show(self, image=None, force=False):
        self.pictures.append(image.shape)
        return True

    def status(self, headline=None, lines=None):
        if headline:
            self.heads.append(headline)
        if lines:
            self.lines.append(list(lines))

    def progress(self, done, total, note=""):
        self.bars.append((done, total, note))

    def pump(self):
        pass

    def close(self):
        pass


def test_every_command_gets_the_same_switch_on_by_default(monkeypatch):
    monkeypatch.delenv("FNT_LIVE_PREVIEW", raising=False)
    p = argparse.ArgumentParser()
    lp.add_argument(p)
    assert p.parse_args([]).live_preview == "on" and p.parse_args(["--live-preview", "off"]).live_preview == "off"
    monkeypatch.setenv("FNT_LIVE_PREVIEW", "off")                 # a session without a screen turns the default off
    p = argparse.ArgumentParser()
    lp.add_argument(p)
    assert p.parse_args([]).live_preview == "off" and p.parse_args(["--live-preview", "on"]).live_preview == "on"


def test_off_is_a_stand_in_that_does_nothing():
    pv = lp.open("off", "x")
    assert isinstance(pv, lp.NoPreview) and not pv.on and not pv.due() and not pv.show(np.zeros((4, 4), np.uint8))
    pv.status("a", ["b"]), pv.progress(1, 2), pv.close()


def test_no_screen_means_no_window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("FNT_LIVE_PREVIEW_FORCE", raising=False)
    assert isinstance(lp.open("on", "x"), lp.NoPreview)


def test_the_window_shows_pictures_a_few_times_a_second_and_closing_it_only_stops_the_preview(monkeypatch):
    pytest.importorskip("PyQt5")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("FNT_LIVE_PREVIEW_FORCE", "1")
    said = []
    pv = lp.open("on", "Test run", log=said.append)
    assert isinstance(pv, lp.LivePreview) and pv.due()
    assert pv.show(np.zeros((90, 160, 3), np.uint8)) and pv._pix.width() == 160
    assert not pv.show(np.zeros((90, 160), np.uint8))            # one was drawn a moment ago
    assert pv.show(np.zeros((90, 160), np.uint8), force=True)     # grey pictures too
    pv.status("Stretch 1 of 2", ["a line"])
    pv.progress(1, 4, "3 found")
    assert pv._head.text() == "Stretch 1 of 2" and pv._lines.text() == "a line" and pv._bar.value() == 250
    pv._win.close()                                               # the person closes the window
    assert said == ["live preview closed; the run carries on"] and not pv.due()
    assert not pv.show(np.zeros((9, 16, 3), np.uint8), force=True)
    pv.status("still running"), pv.progress(2, 4), pv.close()     # ... and nothing the run calls fails


def test_a_count_draws_itself_and_counts_the_same(tmp_path):
    clip = str(tmp_path / "CAM1_clip.avi")
    make_video(clip)
    windows = [{"video": clip, "start_s": 0, "dur_s": 12}]
    seen = Recorder()
    with_pv = tc.run(windows, str(tmp_path / "a"), body_px=BODY, log=lambda m: None, preview=seen)
    without = tc.run(windows, str(tmp_path / "b"), body_px=BODY, log=lambda m: None)
    a, b = (list(csv.DictReader(open(p["chases"]))) for p in (with_pv, without))
    assert len(a) == len(b) == 1 and a[0]["frame0"] == b[0]["frame0"] and a[0]["path_bl"] == b[0]["path_bl"]
    assert len(seen.pictures) > 100 and all(len(s) == 3 and s[2] == 3 for s in seen.pictures)
    assert seen.heads[0] == "Counting chases: stretch 1 of 1"
    assert any("chases seen in this stretch so far: 1" in "\n".join(x) for x in seen.lines)     # shown before the stretch ends
    assert seen.bars[-1][:2] == (1, 1) and any(0 < d < 1 for d, _, _ in seen.bars)


def test_the_command_takes_the_switch(tmp_path, capsys):
    from fnt.videoTracking import mask_tracker_cli

    clip = str(tmp_path / "CAM1_clip.avi")
    make_video(clip, n=60)
    assert mask_tracker_cli.main(["motion-chases", "--videos", clip, "--out", str(tmp_path / "o"), "--body-px", str(BODY),
                                  "--live-preview", "off"]) == 0
    assert os.path.exists(tmp_path / "o" / "windows.csv")


def test_one_thread_gives_the_same_tracks(tmp_path):
    import cv2
    from fnt.videoTracking import mask_tracker_cli

    clip, before = str(tmp_path / "CAM1_clip.avi"), cv2.getNumThreads()
    make_video(clip, n=60)
    run = ["motion-chases", "--videos", clip, "--body-px", str(BODY), "--live-preview", "off", "--out"]
    try:
        assert mask_tracker_cli.main(run + [str(tmp_path / "all")]) == 0
        assert mask_tracker_cli.main(run + [str(tmp_path / "one"), "--threads", "1"]) == 0
        assert cv2.getNumThreads() == 1
    finally:
        cv2.setNumThreads(before)
    a, b = (open(next((tmp_path / d).glob("*_tracks.csv"))).read() for d in ("all", "one"))
    assert a == b and a.count("\n") > 10


def test_slow_drawing_makes_the_picture_change_less_often(monkeypatch):
    pytest.importorskip("PyQt5")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("FNT_LIVE_PREVIEW_FORCE", "1")
    now = [1000.0]
    monkeypatch.setattr(lp.time, "time", lambda: now[0])
    pv = lp.open("on", "Test run", log=lambda m: None)
    drawn = 0
    for _ in range(1000):                                         # 100 s of work, a frame every 0.1 s
        now[0] += 0.1
        if pv.due():
            now[0] += 0.1                                         # the caller takes 0.1 s to draw
            drawn += pv.show(np.zeros((90, 160, 3), np.uint8))
    assert 30 <= drawn <= 60                                      # about 5% of the time, not every frame
    pv.close()
