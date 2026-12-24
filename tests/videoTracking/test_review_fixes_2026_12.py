"""Mask Tracker review of 2026-12: behaviour, proofreader, sources, batch lists, bout review."""
import csv
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest

import fnt.videoTracking.mask_tracker_gui as G
from fnt.videoTracking import behavior_review as br
from fnt.videoTracking import ethogram as eth
from fnt.videoTracking import mask_tracker_batch as batch
from fnt.videoTracking import mask_tracker_cli as cli
from fnt.videoTracking import mask_tracker_parallel as par
from fnt.videoTracking import mtt_flatfield as ffm
from fnt.videoTracking import mtt_roi
from fnt.videoTracking import track_proofreader as pr
from test_empty_frames import FRAMES, square_mask, window


def _rows(frames, beh="rest", oid=1):
    return [{"frame": f, "object_id": oid, "behavior": beh, "confidence": 1.0, "gap": 1.0} for f in frames]


# ------------------------------------------------------------------ behaviour
def test_bouts_of_a_run_that_read_every_third_frame_are_whole():
    bouts = eth.bouts_from_frames(_rows(range(0, 30, 3)) + _rows(range(60, 75, 3), "run"))
    assert [(b.behavior, b.start, b.end) for b in bouts] == [("rest", 0, 29), ("run", 60, 74)]
    bouts = eth.bouts_from_frames(_rows([0, 1, 2, 10, 11]))
    assert [(b.start, b.end) for b in bouts] == [(0, 2), (10, 11)]


def test_classification_refuses_to_skip_frames():
    from fnt.videoTracking.mask_tracker_inference import MaskInferenceConfig
    with pytest.raises(ValueError, match="every frame"):
        par.infer_one_video("v.mp4", "m", MaskInferenceConfig(frame_step=3), (None, ["a"], "cpu", None))


def test_no_behaviour_before_the_animal_is_there(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from fnt.videoTracking import mask_tracker_inference as inf

    def fake_run(video, model, config, track_callback=None, **k):
        m = np.zeros((40, 40), bool)
        m[5:20, 5:20] = True
        for f in range(40):
            matched = {1: {"mask": m, "bbox": (5, 5, 20, 20)}}
            if f >= 20:
                matched[2] = {"mask": m, "bbox": (5, 5, 20, 20)}
            track_callback(matched, f, 30.0)
        return {"output_dir": str(tmp_path)}
    monkeypatch.setattr(inf, "run_inference_on_video", fake_run)
    model = lambda x: torch.tensor([[5.0, 0.0]])                       # noqa: E731
    res = par.infer_one_video("v.mp4", "m", inf.MaskInferenceConfig(), (model, ["rest", "run"], "cpu", None),
                              cls_window=5)
    df = pd.read_csv(res["behavior_csv"])
    assert df[df.object_id == 1].frame.min() == 0 and df[df.object_id == 2].frame.min() == 20


# ------------------------------------------------------------------ the proofreader
def test_behaviours_follow_a_swap(tmp_path):
    frame = np.repeat(np.arange(10), 2)
    old = np.tile([1, 2], 10)
    new = old.copy()
    late = frame >= 5
    new[late] = 3 - old[late]
    rows = _rows(range(10), "rest", 1) + _rows(range(10), "run", 2) + _rows([0], "x", 3)
    path = tmp_path / "behavior_predictions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    assert pr.remap_behavior(str(tmp_path), frame, old, new) == 10
    df = pd.read_csv(path)
    one = df[df.object_id == 1].sort_values("frame").behavior.tolist()
    assert one == ["rest"] * 5 + ["run"] * 5
    assert (tmp_path / "behavior_predictions_original.csv").exists()
    # track 2 deleted: its rows go
    ids = df.object_id.to_numpy()
    assert pr.remap_behavior(str(tmp_path), frame, old, np.where(old == 2, 0, old)) == 10
    assert set(pd.read_csv(path).object_id) == {1, 3} and 2 in ids


def test_joining_tracks_leaves_one_detection_a_frame():
    class R:
        frame = np.array([0, 1, 2, 2, 3])
    d = pr.TrackProofreaderDialog.__new__(pr.TrackProofreaderDialog)
    d.reader, d._ids = R(), np.array([5, 5, 5, 7, 7])
    assert "2 frame" not in d._both_present(5, 7) and "1 frame" in d._both_present(5, 7)
    assert d._join(5, 7) == 2
    assert d._ids.tolist() == [7, 7, 0, 7, 7]


@pytest.mark.parametrize("n_frames", [50, 5000])
def test_the_occupancy_grid(n_frames):
    rng = np.random.default_rng(0)
    frame = np.sort(rng.integers(0, n_frames, 400))
    ids = rng.integers(0, 6, 400)

    class Bar:
        LABEL_W = 0
        width = staticmethod(lambda: 200)
        set_playhead = set_selected = staticmethod(lambda *_: None)

        def set_data(self, ids, grid, n):
            self.got = ids, grid
    d = pr.TrackProofreaderDialog.__new__(pr.TrackProofreaderDialog)
    d.reader = type("R", (), {"frame": frame, "frame_count": n_frames})()
    d._ids, d.timeline, d._frame_idx = ids, Bar(), 0
    d._selected_ids = lambda: []
    d._refresh_timeline()
    live, grid = d.timeline.got
    assert live == [1, 2, 3, 4, 5]
    n = grid.shape[1]
    for i, oid in enumerate(live):                    # the slow way
        mine = set(frame[ids == oid])
        for b in range(n):
            lo = b * n_frames // n
            hi = max((b + 1) * n_frames // n, lo + 1)
            assert grid[i, b] == any(f in mine for f in range(lo, hi))


# ------------------------------------------------------------------ sources with one name
def test_a_second_video_of_the_same_name_gets_its_folder(tmp_path):
    vids = []
    for k, day in enumerate(("day1", "day2")):
        (tmp_path / day).mkdir()
        v = str(tmp_path / day / "cam1.avi")
        w = cv2.VideoWriter(v, cv2.VideoWriter_fourcc(*"MJPG"), 15, (64, 48))
        for _ in range(3):
            w.write(np.full((48, 64, 3), 40 + 150 * k, np.uint8))
        w.release()
        vids.append(v)
    proj = tmp_path / "p"
    proj.mkdir()
    json.dump({"source_videos": [], "video_paths": []}, open(proj / "project_config.json", "w"))
    res = cli.extract_frames(str(proj), [(v, 1) for v in vids])
    assert res["frames"] == ["cam1_frame_000001.png", "day2_cam1_frame_000001.png"]
    a, b = (cv2.imread(str(proj / "training_frames" / n)).mean() for n in res["frames"])
    assert a < 100 < b
    src = mtt_roi.frame_sources(str(proj))
    assert [mtt_roi.frame_source(n, src) for n in res["frames"]] == vids
    assert mtt_roi.frame_stem(vids[0], vids) == "cam1" and mtt_roi.frame_stem(vids[1], vids) == "day2_cam1"
    # one file on a mapped drive and by its server path is not a second video
    gone = ["Z:/s/trial/cam/a.mp4", "\\\\server\\s\\trial\\cam\\a.mp4"]
    assert mtt_roi.source_stems(gone) == {"a": gone[0]}


# ------------------------------------------------------------------ lists, sidecars, grey
def test_folders_leave_out_what_tracking_wrote(tmp_path):
    for p in ("a.mp4", "a_MaskTracker/a_annotated.mp4", "_TO_DELETE_tracking/x/b.mp4", "sub/c.mp4"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"")
    lst = tmp_path / "list.txt"
    lst.write_text(f"# the good ones\n{tmp_path / 'a.mp4'}\n")
    assert [os.path.basename(v) for v in batch.find_videos([str(tmp_path)])] == ["a.mp4", "c.mp4"]
    assert batch.find_videos([str(lst)]) == [str(tmp_path / "a.mp4")]


def test_a_grey_flat_field_greys_cameras_without_a_map():
    ff = ffm.FlatField(cameras={"CAM1": ffm.CameraFlat(np.ones((4, 4), np.float32), 0, 255)}, grey=True)
    img = np.zeros((8, 8, 3), np.uint8)
    img[..., 0] = 90
    flat = ff.for_source("C:/x/CAM9_a.mp4")
    assert (flat.apply(img) == ff.apply(img, "C:/x/CAM9_a.mp4")).all() and (flat.apply(img)[..., 1] == 30).all()
    ff.set_grey(False)
    assert ff.for_source("C:/x/CAM9_a.mp4") is None


# ------------------------------------------------------------------ the review of bouts
def _bouts(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["video", "frame0", "frame1", "kind"])
        w.writeheader()
        w.writerows(rows)


def test_decisions_stay_with_their_bout_when_the_list_is_rebuilt(tmp_path):
    p = str(tmp_path / "b.csv")
    a, b, c = ({"video": "v.mp4", "frame0": f, "frame1": f + 9, "kind": "chase"} for f in (0, 100, 200))
    dec = {str(i): [{"bout_id": str(i), "seg": "0", "frame0": str(r["frame0"]), "frame1": str(r["frame1"]),
                     "kind": "chase", "decision": d}] for i, (r, d) in enumerate(((a, "accept"), (b, "reject")))}
    _bouts(p, [a, b])
    got, left = br.matched_review(br.load_bouts(p), dec)
    assert got == dec and left == 0
    _bouts(p, [c, b])                              # a is gone, b has a new number... the same one here
    got, left = br.matched_review(br.load_bouts(p), dec)
    assert {k: v[0]["decision"] for k, v in got.items()} == {"1": "reject"} and left == 1
    _bouts(p, [b, c, a])
    got, left = br.matched_review(br.load_bouts(p), dec)
    assert {k: v[0]["decision"] for k, v in got.items()} == {"0": "reject", "2": "accept"} and left == 0


# ------------------------------------------------------------------ the window
def test_one_save_for_many_changes(monkeypatch):
    w = window()
    cat = w._coco.categories[0]["id"]
    for n in FRAMES:
        w._coco.add_annotation_from_mask(w._coco.get_or_add_image(n, 64, 48), cat, square_mask())
    saves = []
    real = w._coco.export
    monkeypatch.setattr(w._coco, "export", lambda *a, **k: saves.append(1) or real(*a, **k))
    with w._coco.one_save():
        for a in list(w._coco.annotations):
            w._coco.remove_annotation(a["id"])
    assert len(saves) == 1 and not json.load(open(w._coco.auto_save_path))["annotations"]
    w.close()


def test_a_run_that_cannot_start_says_so_and_closes(monkeypatch, capsys):
    from types import SimpleNamespace
    w = window()
    closed = []
    monkeypatch.setattr(w, "close", lambda: closed.append(1))
    monkeypatch.setattr(G.QTimer, "singleShot", staticmethod(lambda ms, fn: fn()))
    monkeypatch.setattr(G, "inference_settings", lambda a: {})
    monkeypatch.setattr(w, "_sysprofile_worker", None, raising=False)
    w._launch_inference(SimpleNamespace(infer=[str(w._project_dir)], infer_model=None, quit_when_done=True))
    assert w.exit_code == 1 and closed and "nothing to track" in capsys.readouterr().out
    monkeypatch.undo()
    w.close()


def test_closing_during_a_run_asks(monkeypatch):
    class Running:
        stopped = False
        isRunning = lambda self: not self.stopped                      # noqa: E731
        request_stop = lambda self: setattr(self, "stopped", True)     # noqa: E731
        wait = lambda self, ms: True                                   # noqa: E731
    w = window()
    w._inference_worker = run = Running()
    monkeypatch.setattr(G.QMessageBox, "question", lambda *a, **k: G.QMessageBox.Cancel)
    assert not w.close() and not run.stopped
    monkeypatch.setattr(G.QMessageBox, "question", lambda *a, **k: G.QMessageBox.Yes)
    assert w.close() and run.stopped


def test_predictions_do_not_undo_labels_made_meanwhile(tmp_path, monkeypatch):
    from fnt.videoTracking import mtt_predict as mp
    from fnt.videoTracking.mask_tracker_annotator import COCOAnnotationManager
    (tmp_path / "annotations").mkdir()
    (tmp_path / "training_frames").mkdir()
    json.dump({"categories": ["mouse"]}, open(tmp_path / "project_config.json", "w"))
    for n in ("a.png", "b.png"):
        cv2.imwrite(str(tmp_path / "training_frames" / n), np.zeros((48, 64, 3), np.uint8))
    path = str(tmp_path / "annotations" / "annotations.json")
    c = COCOAnnotationManager()
    cat = c.add_category("mouse")
    c.export(path)

    def label_a(*a, **k):                         # someone labels a.png while the model runs
        c.add_annotation_from_mask(c.get_or_add_image("a.png", 64, 48), cat, square_mask())
        c.export(path)
        return object()
    monkeypatch.setattr(mp, "load_engine", label_a)
    from fnt.videoTracking.mask_tracker_annotator import mask_bbox, mask_to_rle
    m = square_mask()
    monkeypatch.setattr(mp, "frame_detections", lambda *a: [
        {"category_id": 1, "score": .9, "segmentation": mask_to_rle(m), "bbox": list(mask_bbox(m)),
         "area": int(m.sum())}])
    mp.predict_frames(str(tmp_path), "m")
    d = json.load(open(path))
    names = {i["id"]: i["file_name"] for i in d["images"]}
    assert sorted((names[a["image_id"]], bool(a.get("inferred"))) for a in d["annotations"]) == [
        ("a.png", False), ("b.png", True)]


def test_held_frames_stay_marked_after_proofreading(tmp_path):
    from fnt.videoTracking.track_store import TrackMaskReader, TrackMaskWriter, trajectories_dataframe
    path = str(tmp_path / "v_tracks.h5")
    with TrackMaskWriter(path, video_path="v.mp4", frame_count=6, width=64, height=48, has_masks=False) as w:
        for i in range(6):
            w.add_frame(i, {1: {"bbox": [1, 1, 6, 6], "centroid": (3, 3), "score": 0.9}})
    old = tmp_path / "trajectories.csv"
    old.write_text("frame,held\n0,0\n1,1\n2,1\n3,0\n")
    with TrackMaskReader(path) as rd:
        df = trajectories_dataframe(rd, held_from=str(old))
        assert list(df["held"]) == [0, 1, 1, 0, 0, 0]
        old.write_text("frame\n0\n")                              # a run without the gate
        assert "held" not in trajectories_dataframe(rd, held_from=str(old))
        assert "held" not in trajectories_dataframe(rd)


def test_the_window_switch_has_one_name_everywhere(monkeypatch):
    from fnt.videoTracking import mask_tracker_batch as mb
    from fnt.videoTracking import mask_tracker_cli as cli
    monkeypatch.setenv("FNT_LIVE_PREVIEW", "on")
    monkeypatch.setattr(mb, "find_videos", lambda v: ["a.mp4"])
    monkeypatch.setattr(mb, "order_coarse_to_fine", lambda v: v)
    got = []
    monkeypatch.setattr(mb, "run_batch", lambda *a, gate=None, **k: got.append(gate) or {"done": 1, "videos": 1})
    base = ["infer-videos", "--model", "m", "--videos", "a.mp4"]
    assert cli.main([*base, "--live-preview", "off", "--activity-gate", "--activity-hi", "3"]) == 0
    assert cli.main([*base, "--no-window", "--gate", "--gate-hi", "3"]) == 0
    assert got == [{"hi": 3.0}, {"hi": 3.0}]


def test_the_proofreaders_left_hand_keys(tmp_path):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication
    from fnt.videoTracking.track_store import TrackMaskWriter
    _app = QApplication.instance() or QApplication([])
    path = str(tmp_path / "v_tracks.h5")
    spans = {1: (0, 100), 2: (20, 100), 3: (50, 60)}
    with TrackMaskWriter(path, video_path="v.mp4", frame_count=100, width=64, height=48, has_masks=False) as w:
        for i in range(100):
            w.add_frame(i, {o: {"bbox": [o, 1, o + 5, 6], "centroid": (o + 2, 3), "score": 0.9}
                            for o, (a, b) in spans.items() if a <= i < b})
    d = pr.TrackProofreaderDialog(path)

    def press(key, mod=Qt.NoModifier):
        QTest.keyClick(d, key, mod)
        return d._frame_idx
    assert press(Qt.Key_D) == 1 and press(Qt.Key_D, Qt.ShiftModifier) == 11 and press(Qt.Key_A) == 10
    assert [press(Qt.Key_F) for _ in range(4)] == [20, 50, 60, 60]       # tracks start and end
    assert press(Qt.Key_F, Qt.ShiftModifier) == 50
    press(Qt.Key_S)                                                       # three in the frame: which two?
    assert not d._dirty
    d._seek(70)
    press(Qt.Key_S)                                                       # two: those
    late = d.reader.frame >= 70
    assert d._dirty and list(d._ids[late][:2]) == [2, 1] and list(d._ids[~late][:1]) == [1]
    press(Qt.Key_Z, Qt.ControlModifier)
    assert list(d._ids[late][:2]) == [1, 2]
    d._dirty = False
    d.reject()
