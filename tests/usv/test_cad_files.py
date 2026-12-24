"""Classic Audio Detector: a recording's calls stay in its own CSV, and deleted calls stay deleted."""
import numpy as np
import pandas as pd
import pytest

sf = pytest.importorskip("soundfile")


@pytest.fixture
def win(tmp_path):
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from fnt.usv import classic_audio_detector as cad
    cls = next(c for c in vars(cad).values() if isinstance(c, type) and hasattr(c, "_store_current_detections"))
    for n in ("a", "c"):
        sf.write(str(tmp_path / f"{n}.wav"), np.random.default_rng(0).normal(0, .1, 50000), 250000)
    (tmp_path / "b.wav").write_bytes(b"not audio")
    pd.DataFrame({"start_seconds": [0.05, 0.1], "stop_seconds": [0.06, 0.12], "min_freq_hz": [4e4, 4e4],
                  "max_freq_hz": [6e4, 6e4], "peak_freq_hz": [5e4, 5e4], "status": ["pending", "pending"]}
                 ).to_csv(tmp_path / "a_FNT_CAD_detections.csv", index=False)
    w = cls()
    w.audio_files = [str(tmp_path / f"{n}.wav") for n in "abc"]
    w.current_file_idx = 0
    w._load_current_file()
    yield w
    w.audio_files = []
    w.close()
    app.processEvents()


def test_calls_are_not_saved_under_an_unreadable_file(win, tmp_path):
    assert len(win.detections_df) == 2
    win.on_file_selected(1)
    win.on_file_selected(2)
    assert not (tmp_path / "b_FNT_CAD_detections.csv").exists()
    assert not (tmp_path / "c_FNT_CAD_detections.csv").exists()
    win.on_file_selected(0)
    assert len(win.detections_df) == 2


def test_the_last_call_deleted_stays_deleted(win, tmp_path):
    win.delete_current()
    win.delete_current()
    assert win.detections_df is None
    win.all_detections.clear()
    win.on_file_selected(2)
    win.on_file_selected(0)
    assert win.detections_df is None or len(win.detections_df) == 0
    left = pd.read_csv(tmp_path / "a_FNT_CAD_detections.csv")
    assert len(left) == 0 and "start_seconds" in left.columns
