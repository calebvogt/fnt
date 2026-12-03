"""Exits proposed from where tracks start and end (mtt_exits_suggest): what counts as an arrival or departure, the
proposal at a busy opening, the check against a position system, and saving without overwriting checked exits."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking import mtt_exits_suggest as X
from fnt.videoTracking.mtt_exits import load_exits, save_camera_exits

W, H, FPS, N = 640, 480, 10.0, 3000
EXIT = (600.0, 240.0)
CENTRE = (320.0, 240.0)


def _track(oid, f0, n, a, b):
    t = np.linspace(0, 1, n)
    return pd.DataFrame({"frame": np.arange(f0, f0 + n), "object_id": oid,
                         "x": a[0] + (b[0] - a[0]) * t, "y": a[1] + (b[1] - a[1]) * t})


def _run(folder, name, rows):
    video = os.path.join(folder, name + ".mp4")
    out = os.path.join(folder, name + "_MaskTracker")
    os.makedirs(out)
    open(video, "wb").close()                   # only its name is needed (cameras_in)
    pd.concat(rows, ignore_index=True).to_csv(os.path.join(out, "trajectories.csv"), index=False)
    with open(os.path.join(out, "run_settings.json"), "w") as f:
        json.dump({"complete": True, "frames": N, "fps": FPS, "width": W, "height": H}, f)
    return video


@pytest.fixture
def camera(tmp_path):
    """One video: 12 visits in and out of the right-hand opening, plus one of each kind of start/end that is not."""
    d = str(tmp_path / "RZ1_Cam1")
    os.makedirs(d)
    rows, oid = [], 0
    for k in range(12):                                     # in at the exit, to the centre, back out
        oid += 1
        rows.append(pd.concat([_track(oid, 20 + 200 * k, 30, EXIT, CENTRE),
                               _track(oid, 50 + 200 * k, 30, CENTRE, EXIT)]))
    rows.append(_track(100, 2500, 4, (100, 100), (102, 100)))                 # flicker
    rows.append(_track(101, 2520, 30, (100, 400), (200, 400)))                # lost a moment ...
    rows.append(_track(102, 2560, 30, (205, 402), (300, 400)))                # ... and found again: a bridge
    rows.append(_track(103, 2600, 30, (100, 300), (150, 300)))                # two ending side by side: a pile
    rows.append(_track(104, 2600, 30, (100, 320), (160, 310)))
    rows.append(_track(105, N - 40, 40, (400, 100), (420, 100)))              # still in view when the file ends
    return d, _run(d, "CAM1_x", rows)


def test_starts_and_ends_classed(camera):
    d, video = camera
    ev, size = X.run_events(os.path.join(d, "CAM1_x_MaskTracker"))
    assert size == (W, H)
    k = ev.set_index(["object_id", "event"]).kind
    assert k[(1, "start")] == "free" and k[(1, "end")] == "free"
    assert k[(100, "start")] == "flicker"
    assert k[(101, "end")] == "bridge" and k[(102, "start")] == "bridge"
    assert k[(103, "end")] == "crowd" and k[(104, "end")] == "crowd"
    assert k[(105, "end")] == "edge"


def test_exit_proposed_at_the_opening(camera):
    d, video = camera
    ev, size = X.camera_events([video])
    ex = X.propose(ev, size)
    assert len(ex) >= 1
    top = np.array(ex[0]["polygon"])
    assert top[:, 0].min() <= EXIT[0] <= top[:, 0].max() and top[:, 1].min() <= EXIT[1] <= top[:, 1].max()
    assert ex[0]["starts"] == 12 and ex[0]["ends"] == 12


def test_position_system_check():
    ev = pd.DataFrame({"video": "v", "frame": [100, 100, 1900], "event": ["end", "start", "end"], "fps": 10.0})
    # one animal in the box until second 1010 (frame 100 of a video starting at 1000), none after; then none
    presence = pd.Series(1, index=range(900, 1010)).reindex(range(900, 1200), fill_value=0)
    ok = X.confirm_events(ev, {"v": 1000.0}, presence)
    assert list(ok) == ["yes", "no", ""]          # the end agrees; the start doesn't; second 1190 is too near the end of the fixes
    # the offset moves the video clock onto the position system's
    assert X.confirm_events(ev.iloc[:1], {"v": 1100.0}, presence, offset_s=-100).iloc[0] == "yes"


def test_presence_per_second_reads_wall_clock_text():
    u = pd.DataFrame({"identity": [1, 2, 1], "Timestamp": ["2026-11-18 00:00:00.5-07:00"] * 2 + ["2026-11-18 00:00:01-07:00"],
                      "smoothed_x": [0.5, 3.0, 0.5], "smoothed_y": [0.5, 0.5, 0.5]})
    p = X.presence_per_second(u, (0, 1, 0, 1))
    t0 = (pd.Timestamp("2026-11-18") - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    assert p.to_dict() == {t0: 1, t0 + 1: 1}


def test_hides_left_out_with_a_position_system(camera, monkeypatch):
    d, video = camera
    monkeypatch.setattr(X, "video_starts", lambda videos: {os.path.basename(video): 0.0})
    # the box always holds one animal: no start or end is an arrival or departure
    flat = pd.Series(1, index=range(-100, 400))
    r = X.suggest_camera(d, "CAM1", [video], presence=flat)
    assert r["exits"] == [] and r["inside"] > 0 and r["rejected"] == []


def test_write_keeps_checked_exits(camera, tmp_path):
    d, video = camera
    r = X.suggest_camera(d, "CAM1", [video], write=True, preview_dir=None)
    assert r["written"]
    saved = load_exits(d)["CAM1"]
    assert saved["source"] == "auto" and 0 < saved["score"] <= 1
    save_camera_exits(d, "CAM1", [[(1, 1), (5, 1), (5, 5)]], (W, H))          # a person checked them
    r = X.suggest_camera(d, "CAM1", [video], write=True)
    assert not r["written"] and load_exits(d)["CAM1"]["exits"] == [[[1, 1], [5, 1], [5, 5]]]
    assert X.suggest_camera(d, "CAM1", [video], write=True, force=True)["written"]


def test_preview_draws(camera):
    d, video = camera
    ev, size = X.camera_events([video])
    img = X.preview(np.full((H, W, 3), 128, np.uint8), ev, X.propose(ev, size), "t")
    assert img.shape == (H + 48, W, 3) and (img != 128).any()


def test_cli(camera, tmp_path):
    from fnt.videoTracking.mask_tracker_cli import main
    d, video = camera
    assert main(["exits-suggest", "--videos", d, "--write"]) == 0
    assert load_exits(d)["CAM1"]["source"] == "auto"
