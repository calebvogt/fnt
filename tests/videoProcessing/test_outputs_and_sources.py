"""Outputs of the video and audio tools: a source is never replaced, an earlier output stays until the new one is
whole, and what failed is said (review of 2026-12)."""
import json
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from fnt.paths import partial_path, put_in_place, same_file


@pytest.fixture(scope="module")
def app():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _video(path, seconds=3, rate=30, size="160x120", source="testsrc"):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"{source}=s={size}:r={rate}:d={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", str(rate), path], check=True)
    return path


def _seconds(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return float(r.stdout)


# ------------------------------------------------------------------ paths
def test_same_file_however_it_is_written(tmp_path):
    p = tmp_path / "a.mp4"
    p.write_bytes(b"1")
    assert same_file(str(p), str(tmp_path) + "/a.mp4")
    assert not same_file(str(p), str(tmp_path / "b.mp4"))


def test_put_in_place_replaces_and_leaves_nothing_behind(tmp_path):
    final, tmp = tmp_path / "out.mp4", tmp_path / "new.mp4"
    final.write_text("old")
    tmp.write_text("new")
    put_in_place(str(tmp), str(final))
    assert final.read_text() == "new" and os.listdir(tmp_path) == ["out.mp4"]


def test_a_copy_that_breaks_off_leaves_the_old_file(tmp_path, monkeypatch):
    import errno
    final, tmp = tmp_path / "out.mp4", tmp_path / "new.mp4"
    final.write_text("old")
    tmp.write_text("new")

    def other_drive(a, b):
        raise OSError(errno.EXDEV, "other drive")

    def breaks(a, b):
        open(b, "w").write("ne")
        raise OSError("the share went away")
    monkeypatch.setattr("fnt.paths.os.replace", other_drive)
    monkeypatch.setattr("fnt.paths.shutil.copy2", breaks)
    with pytest.raises(OSError):
        put_in_place(str(tmp), str(final))
    assert final.read_text() == "old" and tmp.read_text() == "new"
    assert not os.path.exists(partial_path(str(final)))


# ------------------------------------------------------------------ Video Trim
def _clip(video, name, **kw):
    from fnt.videoProcessing.video_trim_pyqt import VideoTrimConfig
    c = VideoTrimConfig(video)
    c.output_filename, c.start_time, c.duration = name, 0.0, 2.0
    c.total_duration, c.fps, c.width, c.height = 3.0, 30.0, 160, 120
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _trim(*clips):
    from fnt.videoProcessing.video_trim_pyqt import BatchTrimWorker
    w = BatchTrimWorker(list(clips))
    said, done = [], []
    w.session_message.connect(lambda m, level: said.append(m))
    w.all_finished.connect(lambda ok, m: done.append(ok))
    w.run()
    return done[0], said


def test_trim_never_writes_over_its_source(app, tmp_path):
    src = _video(str(tmp_path / "v.mp4"))
    before = open(src, "rb").read()
    ok, said = _trim(_clip(src, "v.mp4"))
    assert not ok and any("source video" in m for m in said)
    assert open(src, "rb").read() == before


def test_a_cropped_clip_keeps_every_frame(app, tmp_path):
    src = _video(str(tmp_path / "v.mp4"))
    ok, _ = _trim(_clip(src, "crop.mp4", crop_polygon=[(0, 0), (150, 0), (150, 110), (0, 110)]))
    assert ok and sorted(os.listdir(tmp_path)) == ["crop.mp4", "v.mp4"]
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "crop.mp4"), "-vf", "mpdecimate=hi=1:lo=1:frac=1",
                        "-fps_mode", "vfr", "-f", "framemd5", "-"], capture_output=True, text=True)
    kept = [ln for ln in r.stdout.splitlines() if ln and not ln.startswith("#")]
    assert len(kept) >= 58                    # 60 frames; at 25 fps underneath only 50 differed


# ------------------------------------------------------------------ Compress WAVs
def _wav(path, seconds=0.2):
    import soundfile as sf
    sf.write(path, np.random.default_rng(0).normal(0, .1, int(250000 * seconds)), 250000)


def test_a_wav_that_fails_is_reported(app, tmp_path):
    from fnt.usv.compress_wavs_pyqt import CompressWorker
    _wav(str(tmp_path / "good.wav"))
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    w = CompressWorker(str(tmp_path), str(tmp_path / "proc"), "pcm_s16le")
    end = []
    w.finished.connect(lambda ok, m: end.append((ok, m)))
    w.run()
    assert end[0][0] is False and "1 of 2" in end[0][1] and w.failed == ["bad.wav"]
    assert os.listdir(tmp_path / "proc") == ["good.wav"]


def test_compressing_into_the_same_folder_is_refused(app, tmp_path):
    from fnt.usv.compress_wavs_pyqt import CompressWorker
    _wav(str(tmp_path / "a.wav"))
    before = (tmp_path / "a.wav").read_bytes()
    w = CompressWorker(str(tmp_path), os.path.join(str(tmp_path), "."), "adpcm_ms")
    end = []
    w.finished.connect(lambda ok, m: end.append(ok))
    w.run()
    assert end == [False] and (tmp_path / "a.wav").read_bytes() == before


# ------------------------------------------------------------------ Scoring Studio
def test_scores_come_back_as_they_were_saved(app, tmp_path):
    from fnt.videoProcessing.behavior_scoring_studio_pyqt import BehaviorScoringStudioWindow
    from fnt.videoProcessing.ethogram import ScoringSession
    video = str(tmp_path / "v.mp4")
    s = ScoringSession(video)
    folder = s.output_folder()
    os.makedirs(folder)
    with open(folder / "ethogram_config.json", "w") as f:
        json.dump(s.config_dict(), f)
    cols = ["frame", "time", "time_seconds", "subject", "behavior", "category", "modifier", "type", "status", "comment"]
    pd.DataFrame([[30, "0:01", 1.0, "001", "groom", "", "", "state", "START", ""],
                  [60, "0:02", 2.0, "nan", "rear", "nan", "nan", "point", "POINT", "nan"]], columns=cols
                 ).to_csv(folder / "scoring.csv", index=False)

    class W:
        sessions = {}
    load = BehaviorScoringStudioWindow._scan_for_existing_scoring
    assert load(W(), video)
    a, b = W.sessions[video].events
    assert (a.frame, a.subject, a.modifiers, a.comment) == (30, "001", {}, "")
    assert (b.subject, b.modifiers, b.comment) == ("", {}, "")        # healed: saved as nan by earlier versions
    open(folder / "scoring.csv", "w").write("\n")                      # an ethogram, no events yet
    assert load(W(), video) and W.sessions[video].events == []


# ------------------------------------------------------------------ Concatenation
def _joiner(folder, minutes=0, **kw):
    from fnt.videoProcessing import video_concatenate_pyqt as vc
    cls = next(c for c in vars(vc).values() if isinstance(c, type) and hasattr(c, "concatenate_folder"))
    w = cls([str(folder)], "joined.mp4", **kw)
    w.enable_chunking, w.chunk_duration_minutes = minutes > 0, minutes
    w.said = []
    w.progress_update.connect(w.said.append)
    return w


def test_files_of_different_frame_rate_keep_their_length(app, tmp_path):
    _video(str(tmp_path / "a.mp4"), 4, 30)
    _video(str(tmp_path / "b.mp4"), 4, 25)
    w = _joiner(tmp_path)
    assert w.concatenate_folder(str(tmp_path)), w.said
    out = os.listdir(tmp_path / "concatenated_output")
    assert len(out) == 1 and abs(_seconds(str(tmp_path / "concatenated_output" / out[0])) - 8) < 0.3


def _crashing(w, crashes):
    """The real join, cut off as a crash would for the first len(crashes) runs: the last part it wrote is broken, or
    (0 parts) nothing but a broken first part is there."""
    real, seen = w._run_ffmpeg_concat, []

    def run(files, folder, output, **kw):
        seen.append(([os.path.basename(f) for f in files], round(kw.get("start_in_first", 0), 1)))
        before = set(os.listdir(os.path.dirname(output)))
        ok, lines = real(files, folder, output, **kw)
        assert ok, lines
        if len(seen) > len(crashes):
            return True, []
        new = sorted(set(os.listdir(os.path.dirname(output))) - before)
        for n in new[crashes[len(seen) - 1] + 1:]:
            os.remove(os.path.join(os.path.dirname(output), n))
        return False, ["frame= 10 time=00:00:00.30 "]
    w._run_ffmpeg_concat = run
    return seen


def test_a_crash_in_split_mode_loses_no_footage(app, tmp_path):
    for n in "abc":
        _video(str(tmp_path / f"{n}.mp4"), 5)
    w = _joiner(tmp_path, minutes=0.05)                         # 3-s parts of 15 s
    seen = _crashing(w, [2])                                    # two whole parts (6 s), the third broken
    assert w.concatenate_folder(str(tmp_path)), w.said
    assert seen[1][0] == ["b.mp4", "c.mp4"] and 0 < seen[1][1] < 5      # from where the second part ended
    d = tmp_path / "concatenated_output"
    assert abs(sum(_seconds(str(d / n)) for n in os.listdir(d)) - 15) < 0.5


def test_a_video_left_out_is_named_and_the_folder_fails(app, tmp_path):
    for n in "ab":
        _video(str(tmp_path / f"{n}.mp4"), 4)
    w = _joiner(tmp_path, minutes=0.05)
    seen = _crashing(w, [0])                                    # broke within the first file, no whole part
    assert not w.concatenate_folder(str(tmp_path))
    assert seen[1] == (["b.mp4"], 0) and any("NOT in the result" in m and "a.mp4" in m for m in w.said)


def test_a_second_run_leaves_the_first_ones_parts(app, tmp_path):
    _video(str(tmp_path / "a.mp4"), 6)
    assert _joiner(tmp_path, minutes=0.05).concatenate_folder(str(tmp_path))
    d = tmp_path / "concatenated_output"
    first = {n: (d / n).stat().st_mtime_ns for n in os.listdir(d)}
    assert _joiner(tmp_path, minutes=0.05).concatenate_folder(str(tmp_path))
    assert len(os.listdir(d)) == 2 * len(first)
    assert all((d / n).stat().st_mtime_ns == t for n, t in first.items())
