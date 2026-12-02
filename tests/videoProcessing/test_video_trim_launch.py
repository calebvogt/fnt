"""Video Trim and Crop can be started from the command line, on screen.

``--clips CSV --start`` queues the clips listed in the CSV and presses Start
Batch Processing, so a dictated or queued run still shows its progress;
``--quit-when-done`` closes the window after a batch with no failures.

Runs under pytest, or directly.
"""
import os
import shutil
import subprocess
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

import fnt.videoProcessing.video_trim_pyqt as T  # noqa: E402

_APP = []


def _window(monkeypatch):
    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    w = T.VideoTrimTool()
    started = []
    monkeypatch.setattr(w, "start_batch_processing", lambda: started.append(1))
    return w, started


def _settle():
    for _ in range(3):
        _APP[0].processEvents()
        time.sleep(0.25)
    _APP[0].processEvents()


def _video(path, seconds=4, fps=10, size=(64, 48)):
    """A small MJPG .avi whose frames count up in brightness."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(int(seconds * fps)):
        vw.write(np.full((size[1], size[0], 3), (i * 5) % 255, np.uint8))
    vw.release()
    return path


def _csv(path, rows, header="video,start,stop,name,output_dir"):
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_parse_time():
    assert T.parse_time("95.5") == 95.5
    assert T.parse_time("1:35.5") == 95.5
    assert T.parse_time("0:01:35.5") == 95.5
    with pytest.raises(ValueError):
        T.parse_time("1:")


def test_read_clip_list_resolves_paths_from_the_csv_folder(tmp_path):
    c = _csv(tmp_path / "clips.csv", ["raw/a.mp4,1.5,0:00:10,T1_A,clips",
                                      "raw/a.mp4,12,20,T1_B,"])
    clips = T.read_clip_list(str(c))
    assert clips[0] == {"video": os.path.join(str(tmp_path), "raw/a.mp4"), "start": 1.5,
                        "stop": 10.0, "name": "T1_A",
                        "output_dir": os.path.join(str(tmp_path), "clips")}
    assert clips[1]["output_dir"] is None


def test_read_clip_list_names_a_missing_value(tmp_path):
    c = _csv(tmp_path / "clips.csv", ["a.mp4,1,,T1_A,"])
    with pytest.raises(ValueError, match="no stop"):
        T.read_clip_list(str(c))


def test_clips_and_start_queue_and_press_start(monkeypatch, tmp_path):
    _video(tmp_path / "a.avi")
    c = _csv(tmp_path / "clips.csv", ["a.avi,0.5,2,first,out", "a.avi,2,3.5,second.mp4,"])
    w, started = _window(monkeypatch)
    try:
        T.apply_launch_args(w, T._launch_parser().parse_args(["--clips", str(c), "--start"]))
        _settle()
        q = w.processing_queue
        assert [x.output_filename for x in q] == ["first.mp4", "second.mp4"]
        assert q[0].start_time == 0.5 and q[0].duration == pytest.approx(1.5)
        assert q[0].output_dir == os.path.join(str(tmp_path), "out")
        assert q[1].output_dir is None
        assert w.queue_table.rowCount() == 2 and started == [1]
    finally:
        w.close()


def test_without_start_it_only_queues(monkeypatch, tmp_path):
    _video(tmp_path / "a.avi")
    c = _csv(tmp_path / "clips.csv", ["a.avi,0,1,first,"])
    w, started = _window(monkeypatch)
    try:
        T.apply_launch_args(w, T._launch_parser().parse_args(["--clips", str(c)]))
        _settle()
        assert len(w.processing_queue) == 1 and started == []
    finally:
        w.close()


def test_a_clip_past_the_end_of_its_video_stops_the_launch(monkeypatch, tmp_path):
    _video(tmp_path / "a.avi", seconds=2)
    c = _csv(tmp_path / "clips.csv", ["a.avi,5,8,late,"])
    w, started = _window(monkeypatch)
    try:
        with pytest.raises(SystemExit, match="does not fit"):
            T.apply_launch_args(w, T._launch_parser().parse_args(["--clips", str(c), "--start"]))
        assert started == []
    finally:
        w.close()


def test_quit_when_done_closes_after_a_clean_batch(monkeypatch, tmp_path):
    w, _ = _window(monkeypatch)
    T.apply_launch_args(w, T._launch_parser().parse_args(["--quit-when-done"]))
    w.show()
    w._batch_results = [True]
    w.on_batch_finished(True, "Batch complete: 1 successful, 0 failed")
    time.sleep(1.7)
    _settle()
    assert not w.isVisible()


def test_clips_and_start_open_the_progress_window_not_the_tool(tmp_path):
    _video(tmp_path / "a.avi")
    c = _csv(tmp_path / "clips.csv", ["a.avi,0.5,2,first,out", "a.avi,2,3.5,second,"])
    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    args = T._launch_parser().parse_args(["--clips", str(c), "--start"])
    w = T.progress_window_for(args)
    try:
        assert isinstance(w, T.TrimProgressWindow)
        assert [x.output_filename for x in w.clips] == ["first.mp4", "second.mp4"]
        assert w.table.rowCount() == 2 and w.state == ["waiting", "waiting"]
    finally:
        w.close()
    # without --start, or with --full-window, the full tool opens instead
    assert T.progress_window_for(T._launch_parser().parse_args(["--clips", str(c)])) is None
    assert T.progress_window_for(T._launch_parser().parse_args(
        ["--clips", str(c), "--start", "--full-window"])) is None


def test_progress_window_rows_follow_the_worker(tmp_path):
    _video(tmp_path / "a.avi", seconds=4)
    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    clips = [T.make_clip_config(str(tmp_path / "a.avi"), 0, 2, "x"),
             T.make_clip_config(str(tmp_path / "a.avi"), 2, 4, "y")]
    w = T.TrimProgressWindow(clips)
    w.CLOSE_AFTER_MS = 100
    w.show()
    w._on_message("[1/2] Trimming x.mp4 (0.0s → 2.0s)", "info")
    w._on_progress(0, 40)
    w._refresh()
    assert w.state == ["cutting", "waiting"] and w.bars[0].value() == 40
    w._on_clip_finished(0, True, "")
    w._on_clip_finished(1, False, "")
    w._on_all_finished(False, "Batch complete: 1 successful, 1 failed")
    _settle()
    assert w.state == ["done", "failed"] and w.isVisible()      # a failure keeps it up
    assert "1 failed" in w.windowTitle()
    w.close()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_progress_window_cuts_the_clips_and_closes(tmp_path):
    _video(tmp_path / "a.avi", seconds=4)
    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    w = T.TrimProgressWindow([T.make_clip_config(str(tmp_path / "a.avi"), 1, 3, "cut",
                                                 str(tmp_path / "out"))])
    w.CLOSE_AFTER_MS = 200
    w.show()
    w.start()
    for _ in range(120):
        _APP[0].processEvents()
        time.sleep(0.1)
        if not w.isVisible():
            break
    assert (tmp_path / "out" / "cut.mp4").exists()
    assert w.ok and not w.isVisible()


needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH")


@needs_ffmpeg
def test_worker_writes_the_clip_into_output_dir(tmp_path):
    _video(tmp_path / "a.avi", seconds=4)
    clip = T.VideoTrimConfig(str(tmp_path / "a.avi"))
    clip.start_time, clip.duration = 1.0, 2.0
    clip.output_filename, clip.output_dir = "cut.mp4", str(tmp_path / "out" / "deeper")
    clip.width, clip.height, clip.fps, clip.total_duration = 64, 48, 10.0, 4.0
    done = []
    worker = T.BatchTrimWorker([clip])
    worker.all_finished.connect(lambda ok, msg: done.append(ok))
    worker.run()  # synchronously, in this thread
    out = tmp_path / "out" / "deeper" / "cut.mp4"
    assert done == [True] and out.exists() and not (tmp_path / "cut.mp4").exists()
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(out)], capture_output=True,
                               text=True).stdout)
    assert dur == pytest.approx(2.0, abs=0.15)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
