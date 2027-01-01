"""Counting animals through huddles (mtt_counts): the model's masks in a huddle
say little about how many animals lie there; the animals that walked in and out
through the camera's exits (exits.json, the Exits window) do. An animal lost
anywhere else is hiding, not gone.

Runs under pytest, or directly.
"""
import json

import numpy as np
import pandas as pd
import pytest

from fnt.videoTracking.frame_activity import camera_key
from fnt.videoTracking.mtt_counts import CountSettings, count_video
from fnt.videoTracking.mtt_exits import save_camera_exits

W, H, FPS = 400, 200, 10.0
EXIT = [(0, 80), (20, 80), (20, 120), (0, 120)]          # the entrance, left wall
VIDEO = "VoleCosm_Camera1_{68E5}_20260209000000_processed.mp4"


def _write(tmp_path, rows, n_frames, exits=True):
    video = tmp_path / VIDEO
    out = tmp_path / (video.stem + "_MaskTracker")
    out.mkdir()
    df = pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "confidence"])
    df["object_id"] = 1
    df["bbox_x1"], df["bbox_x2"] = df.x - df.w / 2, df.x + df.w / 2
    df["bbox_y1"], df["bbox_y2"] = df.y - df.h / 2, df.y + df.h / 2
    df["mask_area"] = df.w * df.h * 0.7
    df.to_csv(out / "trajectories.csv", index=False)
    (out / "run_settings.json").write_text(json.dumps(
        {"fps": FPS, "width": W, "height": H, "frames": n_frames, "video": str(video),
         "settings": {"frame_step": 1}}))
    if exits:
        save_camera_exits(str(tmp_path), camera_key(str(video))[1], [EXIT], (W, H))
    return video


def _animal(frames, x0, x1, y=100):
    xs = np.linspace(x0, x1, len(frames))
    return [(f, x, y, 40, 20, 0.9) for f, x in zip(frames, xs)]


def _count(video, **kw):
    count_video(str(video), CountSettings(animals=4, gap_s=0.5, **kw), log=None)
    out = video.parent / (video.stem + "_MaskTracker")
    return (pd.read_csv(out / "counts.csv").set_index("frame"),
            pd.read_csv(out / "count_events.csv"))


def test_a_huddle_counts_the_animals_that_went_in_not_its_masks(tmp_path):
    rows = []
    rows += _animal(range(3, 20), 12, 200)                 # A comes in, walks to the middle
    rows += [(f, 200, 100, 40, 20, 0.9) for f in range(20, 45)]      # and waits there
    rows += _animal(range(25, 45), 12, 150)                # B comes in later, joins A
    for f in range(45, 120):                               # A and B huddle: the model draws 1-4 masks
        k = 1 + (f % 4)
        rows += [(f, 200 + 6 * i, 100 + 3 * i, 40, 20, 0.8) for i in range(k)]
    rows += _animal(range(120, 140), 200, 12)              # one leaves through the exit
    rows += [(f, 200, 100, 40, 20, 0.9) for f in range(120, 160)]   # the other stays
    c, ev = _count(_write(tmp_path, rows, 160))
    assert c.loc[10, "in_view"] == 1
    assert (c.loc[50:115, "in_view"] == 2).all()           # the huddle: 2, whatever the masks
    assert c.loc[c.index >= 145, "in_view"].eq(1).all()
    assert set(ev["at"]) == {"exit"}
    assert (ev.event == "arrive").sum() == 2 and (ev.event == "leave").sum() == 1


def test_a_huddle_there_from_the_start_is_counted_back_from_the_animals_leaving(tmp_path):
    rows = []
    for f in range(0, 60):                                 # 3 animals huddled from the first frame: 2 masks
        rows += [(f, 200 + 8 * i, 100, 40, 20, 0.8) for i in range(2)]
    for j, f0 in enumerate((60, 80, 100)):                 # each leaves in turn through the exit
        rows += _animal(range(f0, f0 + 15), 200, 12)
        rows += [(f, 200, 100, 40, 20, 0.8) for f in range(f0, f0 + 20) if j < 2]
    c, ev = _count(_write(tmp_path, rows, 120))
    assert (c.loc[5:55, "in_view"] == 3).all()


def test_an_animal_lost_away_from_the_exits_is_hiding_not_gone(tmp_path):
    rows = []
    rows += _animal(range(3, 20), 12, 300)                 # comes in, walks under the feeder
    rows += _animal(range(70, 90), 300, 12)                # comes out 5 s later, leaves
    c, ev = _count(_write(tmp_path, rows, 100))
    assert (c.loc[25:65, "in_view"] == 0).all()
    assert (c.loc[25:65, "hiding"] == 1).all() and (c.loc[25:65, "in_space"] == 1).all()
    assert c.loc[95, "in_space"] == 0
    assert list(ev.event) == ["arrive", "into hiding", "out of hiding", "leave"]


def test_a_position_system_lets_a_hidden_animal_leave_unseen(tmp_path):
    rows = _animal(range(3, 20), 12, 300)                  # comes in, goes behind cover, never seen again
    video = _write(tmp_path, rows, 400)                    # 40 s
    c, ev = _count(video)                                  # video alone: hiding to the end
    assert (c.loc[c.index >= 30, "hiding"] == 1).all()
    gone = np.r_[np.ones(15), np.zeros(25)]                # UWB: in the box until 15 s, then gone
    count_video(str(video), CountSettings(animals=4, gap_s=0.5), log=None, presence=gone)
    out = video.parent / (video.stem + "_MaskTracker")
    c = pd.read_csv(out / "counts.csv").set_index("frame")
    ev = pd.read_csv(out / "count_events.csv")
    assert (c.loc[30:140, "hiding"] == 1).all()            # still hidden while UWB has it in the box
    assert (c.loc[c.index >= 160, "in_space"] == 0).all()  # gone once UWB says so
    assert "left unseen" in set(ev.event)
    assert c.loc[100, "presence"] == 1 and c.loc[300, "presence"] == 0


def test_a_position_system_keeps_a_resting_animal_hidden(tmp_path):
    rows = _animal(range(3, 20), 12, 300)                  # comes in and rests out of sight
    rows += _animal(range(360, 390), 300, 12)              # out again 34 s later, leaves
    video = _write(tmp_path, rows, 400)
    pres = np.r_[np.ones(39), np.zeros(1)]
    count_video(str(video), CountSettings(animals=4, gap_s=0.5), log=None, presence=pres)
    out = video.parent / (video.stem + "_MaskTracker")
    c = pd.read_csv(out / "counts.csv").set_index("frame")
    ev = pd.read_csv(out / "count_events.csv")
    assert (c.loc[30:350, "in_space"] == 1).all()
    assert "left unseen" not in set(ev.event)


def test_animals_side_by_side_each_with_its_own_mask_count_apart(tmp_path):
    rows = _animal(range(0, 30), 12, 300, y=40)            # a walker: one animal's mask size
    for f in range(40, 100):                               # two curled up side by side: each
        rows += [(f, 200, 100, 26, 20, 0.9), (f, 227, 100, 26, 20, 0.9)]   # smaller than a walker
    c, ev = _count(_write(tmp_path, rows, 100, exits=False))
    assert (c.loc[45:95, "in_view"] == 2).all()            # not 1, though the pair's area is ~1.3


def test_without_exits_every_start_and_end_is_an_arrival_or_departure(tmp_path):
    rows = _animal(range(3, 20), 12, 300) + _animal(range(70, 90), 300, 12)
    c, ev = _count(_write(tmp_path, rows, 100, exits=False))
    assert (c.loc[25:65, "in_space"] == 0).all() and set(ev["at"]) == {"unknown"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def _store(path, pictures, held=()):
    """A mask store of ``pictures`` (a list of masks for each frame); frames in ``held`` repeat the one before."""
    from fnt.videoTracking.track_store import TrackMaskWriter
    H, W = pictures[0][0].shape
    with TrackMaskWriter(str(path), fps=10, frame_count=len(pictures), width=W, height=H) as w:
        for f, masks in enumerate(pictures):
            if f in held:
                masks = pictures[f] = pictures[f - 1]
            w.add_frame(f, {k + 1: dict(mask=m, score=.9, bbox=[0, 0, 1, 1], centroid=(0, 0), area=int(m.sum()))
                            for k, m in enumerate(masks)})


def _walkers(n=60, H=241, W=323):
    yy, xx = np.mgrid[:H, :W]
    disc = lambda x, y, r=17: (xx - x) ** 2 + (yy - y) ** 2 <= r * r            # noqa: E731
    return [[disc(20 + 4 * f, 60), disc(290 - 4 * f, 75), disc(W - 1, H - 1)] for f in range(n)]


def test_held_frames_give_the_same_segments_as_looking_at_them(tmp_path):
    from fnt.videoTracking import mtt_counts as C
    d = tmp_path / "v_MaskTracker"
    d.mkdir()
    _store(d / "v_tracks.h5", _walkers(), held=set(range(20, 30)) | {41, 42, 55})
    got = []
    for quick in (True, False):
        det = C.load_detections(str(d))
        assert det.same_masks(det.rows[21][0], det.rows[20][0]) and not det.same_masks(det.rows[2][0], det.rows[1][0])
        if not quick:
            det.same_masks = None
        got.append(C.build_segments(det, CountSettings(), log=None))
    assert got[0] == got[1] and len(got[0]) > 3


def test_groups_in_the_window_are_those_of_the_whole_grid(tmp_path):
    # a mask in the far corner makes the window the whole grid; without it the window is small
    from fnt.videoTracking import mtt_counts as C
    d = tmp_path / "v_MaskTracker"
    d.mkdir()
    _store(d / "v_tracks.h5", [p + [np.pad(np.ones((3, 3), bool), ((0, 238), (0, 320)))] for p in _walkers()])
    det = C.load_detections(str(d))
    for f in (3, 20, 33, 34, 50):
        rows = det.rows[f]
        small, everything = (C._frame_groups(det, r, CountSettings())[1] for r in (rows[:2], rows))
        want = [g[1:] for g in everything if set(g[1]) <= set(rows[:2])]
        assert [g[1:] for g in small] == want


def test_a_folder_of_videos_several_at_once(tmp_path, capsys):
    from fnt.videoTracking import mtt_counts as C
    for n in "abc":
        d = tmp_path / f"{n}_MaskTracker"
        d.mkdir()
        if n == "c":
            (d / "c_tracks.h5").write_bytes(b"")                   # a run that was killed
        else:
            _store(d / f"{n}_tracks.h5", _walkers(20))
    assert C.main([str(tmp_path), "--workers", "2", "--live-preview", "off"]) == 1
    out = capsys.readouterr()
    assert "3/3" in out.out and "c_MaskTracker" in out.err
    assert (tmp_path / "a_MaskTracker" / "counts.csv").exists() and (tmp_path / "b_MaskTracker" / "counts.csv").exists()
    assert C.main([str(tmp_path), "--skip-existing", "--live-preview", "off", "--workers", "2"]) == 1       # c again
    assert "2 video(s) already counted" in capsys.readouterr().out


def test_a_video_with_nobody_in_it_gives_tables_that_can_be_read(tmp_path):
    from fnt.videoTracking.mtt_counts import SEGMENT_COLUMNS
    from fnt.videoTracking.track_store import TrackMaskWriter
    d = tmp_path / "v_MaskTracker"
    d.mkdir()
    TrackMaskWriter(str(d / "v_tracks.h5"), fps=10, frame_count=50, width=320, height=240).close()
    count_video(str(d), log=None)
    s = pd.read_csv(d / "segments.csv")
    assert list(s.columns) == SEGMENT_COLUMNS and not len(s)
    assert not len(pd.read_csv(d / "count_events.csv")) and not len(pd.read_csv(d / "group_seconds.csv"))
    c = pd.read_csv(d / "counts.csv")
    assert len(c) and (c.in_space == 0).all()


def test_the_segment_table_has_every_column(tmp_path):
    from fnt.videoTracking.mtt_counts import SEGMENT_COLUMNS
    d = tmp_path / "v_MaskTracker"
    d.mkdir()
    _store(d / "v_tracks.h5", _walkers(20))
    count_video(str(d), log=None)
    s = pd.read_csv(d / "segments.csv")
    assert list(s.columns) == SEGMENT_COLUMNS and s.drop(columns=["from_segments", "to_segments"]).notna().all().all()
