"""Faults found in the December 2026 review of MAD, one test each.

What they share: the screen said one thing and the ``.mad`` file another. The
``.mad`` is the record, so every test here reads it back.
"""
import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402
from scipy.io import wavfile  # noqa: E402

import fnt.usv.mad_pyqt as M  # noqa: E402
from fnt.usv.usv_detector import fnt_mask_store as MS  # noqa: E402
from fnt.usv.usv_detector import mad_batch as MB  # noqa: E402
from fnt.usv.usv_detector import mad_examples as MX  # noqa: E402
from fnt.usv.usv_detector.mad_project import (  # noqa: E402
    MADProjectConfig, create_mad_project)

SR = 250_000
_WIN = None


def _wav(path, seconds=2):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wavfile.write(path, SR, (np.random.default_rng(0).normal(
        0, .05, SR * seconds) * 32767).astype(np.int16))
    return path


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    global _WIN
    root = str(tmp_path_factory.mktemp("mad_review"))
    wavs = [_wav(os.path.join(root, "rec", n)) for n in ("a.wav", "b.wav")]
    proj = os.path.join(root, "proj")
    create_mad_project(proj)
    app = QApplication.instance() or QApplication([])
    w = M.MADMainWindow()
    w._maybe_prompt_next_file = lambda *a, **k: None    # a dialog that waits
    w._activate_project(MADProjectConfig.load(proj))
    w._register_audio_files(wavs)
    w._append_audio_paths(wavs)
    w._wait_for_audio_load()
    _WIN = (w, app)
    yield w
    w.close()


@pytest.fixture
def gui(win):
    """The window on a.wav with one pending detection, blob 7, in its .mad."""
    w = win
    if w.current_file_idx != 0 or w._loaded_wav_path != w.audio_files[0]:
        w.file_list.setCurrentRow(0)
        w._wait_for_audio_load()
    h5 = MS.masks_sibling_path(w.audio_files[0])
    if os.path.isfile(h5):
        for i in MS.td_list_ids(h5):
            MS.td_delete(h5, i)
        MS.clear_pred_masks(h5)
    m = np.zeros((20, 40), np.uint8)
    m[5:12, 5:30] = 1
    MS.set_grid_attrs(h5, sample_rate=SR, nperseg=512, noverlap=384, nfft=1024,
                      n_freq_bins=513, n_time_frames=w.spectrogram.n_time_frames)
    MS.write_pred_masks(h5, [
        {"blob_id": 7, "mask": m, "f_off": 100, "t_off": 300, "score": 0.8,
         "model_name": "m1", "threshold": 0.5, "min_blob_pixels": 50},
        {"blob_id": 8, "mask": m, "f_off": 200, "t_off": 2000, "score": 0.6,
         "model_name": "m1", "threshold": 0.5, "min_blob_pixels": 50,
         "harmonic_call_id": "8", "harmonic_n": 2}])
    sg = w.spectrogram
    sg.annotations = [{
        "id": "pred_7", "blob_id": 7, "category": "USV", "f0": 105, "f1": 112,
        "t0": 305, "t1": 330, "mask": m[5:12, 5:30].astype(bool),
        "status": "prediction", "score": 0.8,
        "provenance": {"model_name": "m1"}}]
    sg._selected_ann_idx = 0
    sg._selected_set = {0}
    w._box_sel_ids = set()
    w._undo_stack = []
    w._store_write_errors = []
    return w, h5


def _kinds(h5):
    return {k: MS.td_get_kind(h5, k) for k in MS.td_list_ids(h5)}


# ------------------------------------------------------------ while loading
@pytest.mark.parametrize("act", ["_accept_current_pred", "_reject_current_pred",
                                 "_delete_selected_annotation",
                                 "_confirm_pending", "_accept_all_preds"])
def test_a_key_pressed_while_a_recording_opens_does_nothing(gui, act):
    w, h5 = gui
    other = MS.masks_sibling_path(w.audio_files[1])
    w.current_file_idx = 1                  # picked in the list, not open yet
    w._loading_path = w.audio_files[1]
    try:
        getattr(w, act)()
        assert not os.path.isfile(other) or not MS.td_list_ids(other)
        assert w.spectrogram.annotations[0]["status"] == "prediction"
    finally:
        w.current_file_idx = 0
        w._loading_path = None
    assert MS.td_list_ids(h5) == []


# --------------------------------------------------------------------- undo
def test_undoing_a_reject_puts_the_label_back(gui):
    w, h5 = gui
    w._accept_current_pred()
    assert list(_kinds(h5).values()) == ["label"]
    w.spectrogram._selected_ann_idx = 0
    w._reject_current_pred()
    assert list(_kinds(h5).values()) == ["rejected"]
    w._undo_review_action()
    assert list(_kinds(h5).values()) == ["label"]
    assert w.spectrogram.annotations[0]["status"] == "accepted"


def test_undoing_the_reject_of_a_detection_leaves_no_negative(gui):
    w, h5 = gui
    w._reject_current_pred()
    assert list(_kinds(h5).values()) == ["negative"]
    w._undo_review_action()
    assert _kinds(h5) == {}
    assert w.spectrogram.annotations[0]["status"] == "prediction"


def test_undoing_an_accept_after_a_reject_restores_the_rejection(gui):
    w, h5 = gui
    w._reject_current_pred()
    w.spectrogram._selected_ann_idx = 0
    w._accept_current_pred()
    assert "label" in _kinds(h5).values()
    w._undo_review_action()
    assert list(_kinds(h5).values()) == ["negative"]


def test_u_without_a_stroke_removes_nothing(gui):
    w, _h5 = gui
    w._undo_last()
    assert len(w.spectrogram.annotations) == 1


# -------------------------------------------------------------- what is kept
def test_accept_all_keeps_the_score_and_the_model(gui):
    w, h5 = gui
    w._accept_all_preds()
    (i,) = MS.td_list_ids(h5)
    meta = MS.td_read_example(h5, i)["meta"]
    assert meta["score"] == pytest.approx(0.8)
    assert meta["model_name"] == "m1"


def test_an_edited_shape_keeps_its_note_and_tags(gui):
    w, h5 = gui
    w._accept_current_pred()
    ann = w.spectrogram.annotations[0]
    assert w._write_call_annotation(ann, note="odd one", tags=["check"])
    ann["mask"] = np.ones_like(ann["mask"])
    w._on_annotation_edit_finished(0)
    (i,) = MS.td_list_ids(h5)
    ex = MS.td_read_example(h5, i)
    assert ex["meta"]["note"] == "odd one"
    assert ex["meta"]["tags"] == ["check"]
    assert ex["meta"]["model_name"] == "m1"


def test_a_note_is_written_to_the_mad_not_only_the_projects_copy(gui):
    w, h5 = gui
    w._accept_current_pred()
    MX.rebuild_training_store(w._project.training_data_dir, w.audio_files)
    ann = w.spectrogram.annotations[0]
    assert w._write_call_annotation(ann, note="here")
    assert MS.td_read_example(h5, ann["id"])["meta"]["note"] == "here"


def test_a_rejected_call_does_not_come_back_from_the_projects_copy(gui):
    w, h5 = gui
    w._accept_current_pred()
    MX.rebuild_training_store(w._project.training_data_dir, w.audio_files)
    (i,) = MS.td_list_ids(h5)
    MS.td_set_kind(h5, i, "rejected")       # as on another computer
    grid = (513, w.spectrogram.n_time_frames)
    assert w._load_confirmed_annotations(w.audio_files[0], grid) == []


def test_a_reject_that_could_not_be_saved_is_not_shown(gui, monkeypatch):
    w, h5 = gui
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

    def fail(*a, **k):
        w._on_store_write_failed("td_commit_example", h5, OSError("no space"))
        raise OSError("no space")
    monkeypatch.setattr(MS, "td_commit_example", fail)
    w._reject_current_pred()
    assert w.spectrogram.annotations[0]["status"] == "prediction"


def test_quick_inference_leaves_the_other_detections_as_they_are(gui):
    w, h5 = gui
    sg = w.spectrogram
    dt = sg.hop / SR
    df = SR / 1024
    prob = np.zeros((513, 600), np.float32)
    prob[150:160, 320:360] = 0.9
    w._apply_view_inference_results(
        [{"start_s": 320 * dt + w._frame_time_origin_s(),
          "stop_s": 360 * dt + w._frame_time_origin_s(),
          "min_freq_hz": 150 * df, "max_freq_hz": 160 * df, "score": 0.9}],
        0.0, 600 * dt, prob, 0, model_name="m2")
    crops = MS.read_all_pred_masks(h5)
    assert set(crops) == {"8", "9"}         # 7 was in view and replaced
    assert crops["8"]["score"] == pytest.approx(0.6)
    assert crops["8"]["model_name"] == "m1"
    assert int(crops["8"]["harmonic_n"]) == 2
    assert crops["9"]["model_name"] == "m2"
    assert [a["blob_id"] for a in sg.annotations] == [9]


def test_packing_two_recordings_with_one_name_keeps_both(win, tmp_path):
    a = _wav(str(tmp_path / "day1" / "x.wav"), 1)
    b = str(tmp_path / "day2" / "x.wav")
    os.makedirs(os.path.dirname(b))
    wavfile.write(b, SR, np.zeros(SR, np.int16))
    rdir = str(tmp_path / "recordings")
    first = win._pack_destination(rdir, a, set())
    second = win._pack_destination(rdir, b, {win._path_key(first)})
    assert first != second
    assert os.path.basename(first) == os.path.basename(second) == "x.wav"
    os.makedirs(rdir)
    import shutil
    shutil.copy2(a, first)                  # there, but not in the project
    assert win._pack_destination(rdir, b, set()) == second
    assert win._pack_destination(rdir, a, set()) == first


# ------------------------------------------------------------------- stores
@pytest.mark.parametrize("call", [
    lambda p: MS.td_set_kind(p, "x", "rejected"),
    lambda p: MS.delete_pred_mask(p, 1),
    lambda p: MS.delete_pred_masks(p, [1])])
def test_a_store_that_cannot_be_written_says_so(tmp_path, call):
    p = str(tmp_path / "broken.mad")
    with open(p, "wb") as f:
        f.write(b"not a store")
    with pytest.raises(Exception):
        call(p)


def test_training_stops_when_recordings_are_unreachable(tmp_path):
    here = _wav(str(tmp_path / "here.wav"), 1)
    away = str(tmp_path / "drive" / "away.wav")
    with pytest.raises(MX.MissingRecordings, match="1 of 2"):
        MX.rebuild_training_store(str(tmp_path / "td"), [here, away])
    assert MX.rebuild_training_store(str(tmp_path / "td"), [here, away],
                                     allow_missing=True) == 0


def test_a_project_file_survives_a_save_that_fails(tmp_path, monkeypatch):
    create_mad_project(str(tmp_path / "p"))
    cfg = MADProjectConfig.load(str(tmp_path / "p"))
    path = os.path.join(cfg.project_dir, "mad_project_info.json")
    before = open(path).read()
    monkeypatch.setattr(json, "dump",
                        lambda d, f, **k: (f.write("{"), 1 / 0))
    with pytest.raises(ZeroDivisionError):
        cfg.save()
    assert open(path).read() == before
    assert not [n for n in os.listdir(cfg.project_dir) if n.endswith(".tmp")]


# ------------------------------------------------------------------- resume
def _settings(model):
    return MB.RunSettings(model_name=model, threshold=0.5, min_blob_pixels=50)


def _run(root, stamp, model, wavs):
    d = os.path.join(MB.batch_runs_dir(root), stamp)
    with MB.RunManifest(d) as m:
        m.write_info(_settings(model).to_info())
        for w in wavs:
            m.record({"wav_path": w, "n_detections": 0}, status="ok")


def test_a_file_run_again_with_another_model_is_not_done(tmp_path):
    root = str(tmp_path)
    w1, w2 = (str(tmp_path / n) for n in ("1.wav", "2.wav"))
    _run(root, "20260101_000000", "A", [w1, w2])
    _run(root, "20260102_000000", "B", [w1])
    key = lambda p: os.path.normcase(os.path.abspath(p))  # noqa: E731
    assert MB.completed_by_settings(root, _settings("A")) == {key(w2)}
    assert MB.completed_by_settings(root, _settings("B")) == {key(w1)}


def test_a_quiet_recording_is_done_when_its_store_says_so(tmp_path):
    w = _wav(str(tmp_path / "q.wav"), 1)
    h5 = MS.masks_sibling_path(w)
    MS.write_pred_masks(h5, [])
    assert not MB.file_already_done(w, _settings("A"))
    MS.set_infer_run_attrs(h5, last_infer_model="A", last_infer_threshold=0.5,
                           last_infer_min_blob=50, last_infer_merge=0.0)
    assert MB.file_already_done(w, _settings("A"))
    assert not MB.file_already_done(w, _settings("B"))


# ------------------------------------------------------------------ keys, banner, quick inference
def test_one_class_is_not_asked_for(gui, monkeypatch):
    gui, _h5 = gui

    def paint(f0, t0):
        sg = gui.spectrogram
        sg._pending[f0:f0 + 10, t0:t0 + 30] = M.MASK_POSITIVE
        sg._note_pending_region(f0, f0 + 10, t0, t0 + 30)
    asked = []
    monkeypatch.setattr(gui, "_ask_class_for_confirm", lambda n, c, last: asked.append(c) or None)
    monkeypatch.setattr(gui._project, "classes", ["USV"])
    monkeypatch.setattr(gui._project, "last_class", "USV")
    paint(10, 100)
    gui._confirm_pending()
    assert not asked and MS.td_count(MS.masks_sibling_path(gui.audio_files[0])) == 1
    monkeypatch.setattr(gui._project, "classes", ["USV", "squeak"])
    paint(30, 200)
    gui._confirm_pending()
    assert asked == [["USV", "squeak"]]
    gui._clear_pending()


def test_a_failed_save_stays_on_screen_until_one_works(gui, monkeypatch):
    gui, _h5 = gui
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(MS, "UNSAVED", {})
    h5 = MS.masks_sibling_path(gui.audio_files[0])

    @MS._reporting_write
    def write(path, ok):
        if not ok:
            raise OSError("unable to lock file")
    for _ in range(2):
        with pytest.raises(OSError):
            write(h5, False)
    gui._show_unsaved()
    assert not gui.lbl_unsaved.isHidden() and os.path.basename(h5) + " (2)" in gui.lbl_unsaved.text()
    write(h5, True)
    gui._show_unsaved()
    assert gui.lbl_unsaved.isHidden()


def test_quick_inference_uses_the_panels_settings(gui, monkeypatch):
    gui, _h5 = gui
    got = {}

    class Worker:
        def __init__(self, **kw):
            got.update(kw)

            class Sig:
                def connect(self, *_):
                    pass
            self.progress_signal = self.finished_signal = self.error_signal = Sig()

        def start(self):
            pass

        def isRunning(self):
            return False
    monkeypatch.setattr(M, "MADViewInferenceWorker", Worker)
    monkeypatch.setattr(gui, "_selected_deploy_model_path", lambda: "m/weights.pt")
    monkeypatch.setattr(gui, "_log_model_info_for_q", lambda *a, **k: None)
    before = gui.spin_infer_threshold.value(), gui.spin_infer_min_blob.value()
    gui.spin_infer_threshold.setValue(0.3)
    gui.spin_infer_min_blob.setValue(20)
    gui._quick_inference_current_file()
    gui.spin_infer_threshold.setValue(before[0])
    gui.spin_infer_min_blob.setValue(before[1])
    gui.spectrogram._infer_loading = False
    gui.btn_quick_infer.setEnabled(True)
    gui._view_infer_worker = None
    assert got["threshold"] == pytest.approx(0.3) and got["min_blob_pixels"] == 20


# ------------------------------------------------------------------ the command line
def test_a_mistyped_input_stops_the_command(tmp_path, capsys):
    from fnt.usv.usv_detector import cli
    wav = _wav(str(tmp_path / "rec" / "a.wav"), 1)
    gone = str(tmp_path / "rek")
    for args in (["wheel", "--input", wav, gone], ["add-specs", "--input", gone], ["add-ridge", "--input", wav, gone],
                 ["analyze", "--model", gone, "--input", wav],
                 ["embeddings", "--model", gone, "--input", wav, "--out", str(tmp_path / "e.npz")]):
        assert cli.main(args) == 2, args
        assert "rek" in capsys.readouterr().err
    assert cli.main(["wheel", "--input", wav]) == 2                 # there, but never analysed
    assert os.listdir(str(tmp_path)) == ["rec"]          # no run folder for a missing model
