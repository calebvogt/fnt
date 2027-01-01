"""Whole-video tracking from the command line, and what a run leaves behind.

Each <video>_MaskTracker folder gets run_settings.json and inference.log;
``mask_tracker_cli track`` takes every Inference setting as a flag (or an
earlier run's, with --settings-from) and opens the window on them; --redo moves
the old tracking files aside instead of deleting them, keeping the folder and its ROI drawing.

Runs under pytest, or directly.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

import fnt.videoTracking.mask_tracker_cli as C  # noqa: E402
import fnt.videoTracking.mask_tracker_inference as MI  # noqa: E402
import fnt.videoTracking.mtt_runs as R  # noqa: E402

N_FRAMES = 12
_APP = []


def _app():
    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    return _APP[0]


def make_video(path, n=N_FRAMES):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (64, 48))
    for i in range(n):
        vw.write(np.full((48, 64, 3), 40, np.uint8))
    vw.release()


class _FakeModel:
    """One 10x10 animal per frame, none on frames 3 and 7."""
    categories = {"1": "vole"}

    def __init__(self, model_dir, device="auto", inference_size=0, use_masks=True):
        self.i = 0

    def load_model(self):
        print("[Fake] model loaded")

    def predict(self, frame, conf, max_det):
        i, self.i = self.i, self.i + 1
        if i in (3, 7):
            return {"boxes": np.zeros((0, 4), np.float32), "masks": None,
                    "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int32)}
        m = np.zeros(frame.shape[:2], bool)
        m[10:20, 10 + i:20 + i] = True
        return {"boxes": np.array([[10 + i, 10, 20 + i, 20]], np.float32), "masks": m[None],
                "scores": np.array([0.9], np.float32), "labels": np.array([1], np.int32)}


@pytest.fixture
def tracked(monkeypatch, tmp_path):
    monkeypatch.setattr(MI, "MaskRCNNInference", _FakeModel)
    monkeypatch.setattr(MI, "_detect_architecture", lambda d: "maskrcnn")
    video = str(tmp_path / "cam1.avi")
    make_video(video)
    cfg = MI.MaskInferenceConfig(confidence_threshold=0.4, max_detections=1, use_masks=True,
                                 save_masks=False)
    res = MI.run_inference_on_video(video, str(tmp_path / "model"), cfg,
                                    create_tracked_video=False,
                                    run_info={"parallel": {"workers": 3, "worker": 2}})
    return video, res


# --- the run record -----------------------------------------------------------

def test_a_run_records_its_settings_and_log(tracked):
    video, res = tracked
    rec = R.read_run_settings(res["output_dir"])
    assert rec["complete"] is True and rec["frames_processed"] == N_FRAMES
    assert rec["frames_without_detection"] == 2
    assert rec["settings"]["confidence_threshold"] == 0.4
    assert rec["settings"]["max_detections"] == 1
    assert rec["create_tracked_video"] is False
    assert rec["parallel"] == {"workers": 3, "worker": 2}
    assert rec["tracks"] >= 1 and rec["fnt_version"] and rec["finished"]
    log = open(os.path.join(res["output_dir"], R.LOG_FILE), encoding="utf-8").read()
    assert "[Fake] model loaded" in log and "[MTT Inference] Done" in log


def test_tracking_folders_never_count_as_videos(tracked, tmp_path):
    video, res = tracked
    (tmp_path / "cam1_MaskTracker" / "cam1_annotated.mp4").write_bytes(b"x")
    assert R.find_track_videos([str(tmp_path)]) == [video]


def test_video_list_with_bom_keeps_first_video(tmp_path):
    # PowerShell 5's Set-Content -Encoding utf8 starts the file with a BOM.
    lst = tmp_path / "videos.txt"
    lst.write_bytes("\ufeffC:/a/cam1.mp4\r\nC:/a/cam2.mp4\r\n".encode("utf-8"))
    assert R.find_track_videos([str(lst)]) == ["C:/a/cam1.mp4", "C:/a/cam2.mp4"]


def test_a_killed_run_is_tracked_again(monkeypatch, tmp_path):
    # A killed process never reaches the closing code: what counts is the record on disk while the model runs.
    monkeypatch.setattr(MI, "MaskRCNNInference", _FakeModel)
    monkeypatch.setattr(MI, "_detect_architecture", lambda d: "maskrcnn")
    video = str(tmp_path / "cam1.avi")
    make_video(video)
    seen = []
    orig = _FakeModel.predict

    def predict(self, f, c, m):
        out = R.output_dir_for(video)
        seen.append((any(n.endswith("_tracks.h5") for n in os.listdir(out)), R.has_tracking_output(video)))
        return orig(self, f, c, m)
    monkeypatch.setattr(_FakeModel, "predict", predict)
    cfg = MI.MaskInferenceConfig(confidence_threshold=0.4, max_detections=1, use_masks=True, save_masks=True)
    MI.run_inference_on_video(video, str(tmp_path / "model"), cfg, create_tracked_video=False)
    assert seen and set(seen) == {(True, False)}                 # a mask store is there, but does not count yet
    assert R.has_tracking_output(video)                          # finished: it does


# --- every Nth frame ------------------------------------------------------------

def test_every_nth_frame_keeps_the_video_frame_numbers(monkeypatch, tmp_path):
    monkeypatch.setattr(MI, "MaskRCNNInference", _FakeModel)
    monkeypatch.setattr(MI, "_detect_architecture", lambda d: "maskrcnn")
    video = str(tmp_path / "cam1.avi")
    make_video(video)
    cfg = MI.MaskInferenceConfig(confidence_threshold=0.4, max_detections=1, use_masks=True,
                                 save_masks=False, frame_step=3)
    res = MI.run_inference_on_video(video, str(tmp_path / "model"), cfg, create_tracked_video=True)
    import pandas as pd
    df = pd.read_csv(res["csv_path"])
    # analysed: frames 0, 3, 6, 9 (the model's 4th call, frame 9, finds nothing)
    assert sorted(df["frame"]) == [0, 3, 6]
    assert list(df["time_s"]) == pytest.approx([0.0, 0.2, 0.4])          # 15 fps video
    assert df["speed"].dropna().gt(0).all()
    rec = R.read_run_settings(res["output_dir"])
    assert rec["frames_processed"] == N_FRAMES and rec["settings"]["frame_step"] == 3
    cap = cv2.VideoCapture(res["annotated_video"])
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4 and cap.get(cv2.CAP_PROP_FPS) == pytest.approx(5)
    cap.release()


def test_activity_gate_holds_the_still_frames(monkeypatch, tmp_path):
    # Analysed frames 0, 3, 6, 9; the gate sends only 0 and 6 to the model.
    monkeypatch.setattr(MI, "MaskRCNNInference", _FakeModel)
    monkeypatch.setattr(MI, "_detect_architecture", lambda d: "maskrcnn")
    monkeypatch.setattr(MI, "activity_plan", lambda v, n, fps, step, g: ({0, 6}, {"hi": 2.0}))
    calls = []
    orig = _FakeModel.predict
    monkeypatch.setattr(_FakeModel, "predict", lambda self, f, c, m: calls.append(1) or orig(self, f, c, m))
    video = str(tmp_path / "cam1.avi")
    make_video(video)
    cfg = MI.MaskInferenceConfig(confidence_threshold=0.4, max_detections=1, use_masks=True,
                                 save_masks=True, frame_step=3, activity_gate={})
    res = MI.run_inference_on_video(video, str(tmp_path / "model"), cfg, create_tracked_video=False)
    import pandas as pd
    df = pd.read_csv(res["csv_path"]).sort_values("frame")
    assert len(calls) == 2                                       # the model ran on 0 and 6 only
    assert list(df["frame"]) == [0, 3, 6, 9]                     # still a uniform grid
    assert list(df["held"]) == [0, 1, 0, 1]
    assert df["object_id"].nunique() == 1                       # holding keeps the one track
    h0, h3 = df[df.frame == 0].iloc[0], df[df.frame == 3].iloc[0]
    assert (h3["x"], h3["y"]) == (h0["x"], h0["y"])            # a held frame repeats the last position
    rec = R.read_run_settings(res["output_dir"])
    assert rec["activity_gate"]["planned"] and rec["activity_gate"]["held_frames"] == 2
    from fnt.videoTracking.track_store import TrackMaskReader
    with TrackMaskReader(res["tracks_h5"]) as rd:
        assert sorted(rd.frames_present()) == [0, 3, 6, 9]            # masks on held frames too
        m0 = rd.mask_for_row(rd.rows_for_frame(0)[0])
        m3 = rd.mask_for_row(rd.rows_for_frame(3)[0])
        assert m0 is not None and np.array_equal(m0, m3)


def test_activity_gate_without_an_index_detects_every_analysed_frame(monkeypatch, tmp_path):
    monkeypatch.setattr(MI, "MaskRCNNInference", _FakeModel)
    monkeypatch.setattr(MI, "_detect_architecture", lambda d: "maskrcnn")
    video = str(tmp_path / "cam1.avi")                         # AVI: no MP4 index to read
    make_video(video)
    cfg = MI.MaskInferenceConfig(confidence_threshold=0.4, max_detections=1, use_masks=True,
                                 save_masks=False, frame_step=3, activity_gate={})
    res = MI.run_inference_on_video(video, str(tmp_path / "model"), cfg, create_tracked_video=False)
    import pandas as pd
    df = pd.read_csv(res["csv_path"])
    assert sorted(df["frame"]) == [0, 3, 6] and "held" not in df.columns
    assert R.read_run_settings(res["output_dir"])["activity_gate"]["planned"] is False


def test_activity_gate_flags():
    d = C.inference_settings(_track_args(["--activity-gate", "--frame-step", "3"]))
    assert d == {"activity_gate": {}, "frame_step": 3}
    d = C.inference_settings(_track_args(["--activity-hi", "2.5", "--activity-low-fps", "1"]))
    assert d == {"activity_gate": {"hi": 2.5, "low_fps": 1.0}}
    assert C.inference_settings(_track_args(["--no-activity-gate"])) == {"activity_gate": None}
    a = _track_args(["--activity-gate", "--activity-lo", "1.5"])
    again = argparse.ArgumentParser()
    C.add_inference_settings(again)
    assert C.inference_settings(again.parse_args(C.settings_argv(a))) == C.inference_settings(a)


# --- settings from the command line ---------------------------------------------

def _track_args(argv):
    return C._parser().parse_args(["track", "--videos", "v.mp4"] + argv)


def test_every_setting_has_a_flag():
    a = _track_args(["--conf", "0.6", "--max-objects", "2", "--max-disappear", "never",
                     "--iou", "0.4", "--matching", "greedy", "--resolution", "512",
                     "--infer-device", "cuda", "--no-masks", "--no-tracked-video",
                     "--save-masks", "--no-preview", "--classifier", "none",
                     "--parallel", "auto", "--frame-step", "3"])
    d = C.inference_settings(a)
    assert d == {"confidence_threshold": 0.6, "max_detections": 2, "max_disappeared_frames": 0,
                 "iou_match_threshold": 0.4, "matching_algorithm": "greedy", "inference_size": 512,
                 "device": "cuda", "use_masks": False, "create_tracked_video": False,
                 "save_masks": True, "show_preview": False, "classifier_dir": None,
                 "parallel": "auto", "frame_step": 3}
    assert C.inference_settings(_track_args([])) == {}       # nothing given: the tab's values


def test_flags_survive_the_trip_to_the_window():
    a = _track_args(["--conf", "0.6", "--no-masks", "--parallel", "3", "--quit-when-done"])
    again = argparse.ArgumentParser()
    C.add_inference_settings(again)
    b = again.parse_args(C.settings_argv(a))
    assert C.inference_settings(b) == C.inference_settings(a) and b.quit_when_done


def test_settings_from_an_earlier_run_and_a_flag_wins(tracked):
    video, res = tracked
    d = C.inference_settings(_track_args(["--settings-from", res["output_dir"], "--conf", "0.7"]))
    assert d["max_detections"] == 1 and d["use_masks"] is True
    assert d["confidence_threshold"] == 0.7
    assert d["create_tracked_video"] is False
    assert d["model_dir"].endswith("model")


def test_bad_parallel_is_refused():
    with pytest.raises(ValueError):
        C.inference_settings(_track_args(["--parallel", "lots"]))


# --- the track command ----------------------------------------------------------

def _project(tmp_path):
    proj = tmp_path / "proj"
    run = proj / "models" / "run1"
    run.mkdir(parents=True)
    (proj / "project_config.json").write_text(json.dumps({"project_dir": str(proj)}))
    (run / "weights.pt").write_bytes(b"")
    return str(proj), str(run)


def test_track_opens_the_models_project_on_the_videos(monkeypatch, tmp_path):
    import fnt.videoTracking.mask_tracker_gui as G
    proj, run = _project(tmp_path)
    vids = tmp_path / "videos"
    vids.mkdir()
    make_video(str(vids / "a.avi"))
    seen = {}
    monkeypatch.setattr(G, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    C.main(["track", "--videos", str(vids), "--model", run, "--parallel", "auto", "--conf", "0.5"])
    argv = seen["argv"]
    assert argv[:2] == ["--project", proj]
    assert argv[argv.index("--infer") + 1] == str(vids / "a.avi")
    assert argv[argv.index("--infer-model") + 1] == run
    assert "--parallel" in argv and "--conf" in argv


def test_redo_moves_the_old_tracking_aside_and_keeps_the_roi_drawing(monkeypatch, tmp_path):
    import fnt.videoTracking.mask_tracker_gui as G
    proj, run = _project(tmp_path)
    vids = tmp_path / "videos"
    vids.mkdir()
    make_video(str(vids / "a.avi"))
    out = vids / "a_MaskTracker"
    out.mkdir()
    (out / "a_trajectories.csv").write_text("frame\n0\n")
    (out / "run_settings.json").write_text("{}")
    (out / "a_roiConfig.json").write_text("{}")
    assert R.has_tracking_output(str(vids / "a.avi"))
    monkeypatch.setattr(G, "main", lambda argv: 0)
    C.main(["track", "--videos", str(vids), "--model", run, "--redo"])
    assert (out / "a_roiConfig.json").exists()                              # the drawing stays
    assert not (out / "a_trajectories.csv").exists()
    assert (vids / "_TO_DELETE_tracking" / "a_MaskTracker" / "a_trajectories.csv").exists()
    assert (vids / "_TO_DELETE_tracking" / "a_MaskTracker" / "run_settings.json").exists()
    assert not R.has_tracking_output(str(vids / "a.avi"))                   # so it is tracked again


def test_track_needs_a_project_for_a_loose_model(tmp_path, capsys):
    loose = tmp_path / "loose"
    loose.mkdir()
    assert C.main(["track", "--videos", str(tmp_path), "--model", str(loose)]) == 2


# --- the tab shows what the run uses ----------------------------------------------

def test_settings_go_into_the_inference_tab(monkeypatch):
    _app()
    import fnt.videoTracking.mask_tracker_gui as G
    from PyQt5.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    win = G.MaskTrackerWindow()
    win._apply_inference_settings({
        "confidence_threshold": 0.65, "max_detections": 1, "max_disappeared_frames": 45,
        "iou_match_threshold": 0.25, "matching_algorithm": "greedy", "inference_size": 512,
        "device": "cpu", "use_masks": True, "save_masks": False, "create_tracked_video": False,
        "show_preview": False, "classifier_dir": None, "parallel": "3", "frame_step": 3})
    assert win.spin_track_confidence.value() == pytest.approx(0.65)
    assert win.spin_track_max_det.value() == 1
    assert win.combo_track_disappear.currentText() == "45"
    assert win.combo_track_matching.currentText().startswith("Greedy")
    assert win.combo_track_resolution.currentText() == "512px"
    assert win.combo_track_device.currentText() == "CPU"
    assert win.chk_track_masks.isChecked() and not win.chk_save_masks.isChecked()
    assert not win.chk_create_tracked_video.isChecked() and not win.chk_inference_preview.isChecked()
    assert win.chk_parallel_videos.isChecked() and win.spin_parallel_videos.value() == 3
    assert win.spin_track_step.value() == 3
    win.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows' 260-character path limit")
def test_redo_moves_files_aside_past_the_windows_path_limit(tmp_path):
    """The NVR's long video names put files in _TO_DELETE_tracking over 260 characters (VC-T015 day 2, --redo)."""
    n = (250 - len(str(tmp_path)) - len("/_MaskTracker/_tracks.h5")) // 2      # source just under 260
    stem = ("VoleCosm_Camera1_{68E56750-0315-0001-AA58-CF38820D26F4}_20261117000000(001)" * 2)[:n]
    video = tmp_path / f"{stem}.mp4"
    out = tmp_path / f"{stem}_MaskTracker"
    out.mkdir()
    src = os.path.join(str(out), f"{stem}_tracks.h5")
    open(src, "w").write("h5")
    (out / "trajectories.csv").write_text("frame\n")
    assert len(src) < 260 < len(src) + len("_TO_DELETE_tracking") + 1
    dest = R.move_tracking_aside(str(video))
    assert os.path.isdir(out) and not os.listdir(out)
    assert sorted(os.listdir(R._long(dest))) == sorted([f"{stem}_tracks.h5", "trajectories.csv"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_frames_detected_together_give_the_same_track(monkeypatch, tmp_path):
    # On a GPU several analysed frames go to the model in one pass.
    import pandas as pd
    sizes = []

    class Batched(_FakeModel):
        def load_model(self):
            super().load_model()
            self.device = "cuda"

        def predict_many(self, frames, conf, max_det):
            sizes.append(len(frames))
            return [self.predict(f, conf, max_det) for f in frames]

    monkeypatch.setattr(MI, "_detect_architecture", lambda d: "maskrcnn")
    monkeypatch.setattr(MI, "DETECT_BATCH", 4)
    out = []
    for name, model in (("one", _FakeModel), ("four", Batched)):
        monkeypatch.setattr(MI, "MaskRCNNInference", model)
        (tmp_path / name).mkdir()
        video = str(tmp_path / name / "cam1.avi")
        make_video(video)
        cfg = MI.MaskInferenceConfig(confidence_threshold=0.4, max_detections=1, use_masks=True, save_masks=False)
        out.append(MI.run_inference_on_video(video, str(tmp_path / "model"), cfg, create_tracked_video=False))
    a, b = (pd.read_csv(r["csv_path"]) for r in out)
    assert max(sizes) == 4 and a.equals(b)
    assert [R.read_run_settings(r["output_dir"])["frames_processed"] for r in out] == [N_FRAMES, N_FRAMES]


def test_only_preview_frames_that_are_due_are_drawn(monkeypatch, tmp_path):
    monkeypatch.setattr(MI, "MaskRCNNInference", _FakeModel)
    monkeypatch.setattr(MI, "_detect_architecture", lambda d: "maskrcnn")
    drawn, shown = [], []
    orig = MI._draw_annotations
    monkeypatch.setattr(MI, "_draw_annotations", lambda *a, **k: drawn.append(1) or orig(*a, **k))

    def preview(rgb, frame):
        shown.append(frame)
    preview.due = lambda: not shown                  # wants one frame, then no more
    video = str(tmp_path / "cam1.avi")
    make_video(video)
    cfg = MI.MaskInferenceConfig(confidence_threshold=0.4, max_detections=1, use_masks=True, save_masks=False)
    MI.run_inference_on_video(video, str(tmp_path / "model"), cfg, frame_callback=preview, create_tracked_video=False)
    assert shown == [0] and len(drawn) == 1


def test_mask_pixels_and_runs_match_a_scan_of_the_whole_frame():
    from fnt.videoTracking.mask_tracker_annotator import mask_to_rle
    rng = np.random.default_rng(0)
    for k in range(400):
        h, w = rng.integers(1, 12, 2)
        m = rng.random((h, w)) < rng.choice([0, 0.05, 0.4, 1])
        m[:rng.integers(0, h)] = False
        m[:, :rng.integers(0, w)] = False
        assert all(np.array_equal(x, y) for x, y in zip(MI.mask_pixels(m), np.nonzero(m)))
        flat = m.ravel(order="F")
        runs = np.diff(np.concatenate(([0], np.flatnonzero(flat[1:] != flat[:-1]) + 1, [flat.size]))).tolist()
        assert mask_to_rle(m) == {"counts": ([0] if flat[0] else []) + runs, "size": [h, w]}
        assert mask_to_rle(m.astype(np.uint8)) == mask_to_rle(m)
