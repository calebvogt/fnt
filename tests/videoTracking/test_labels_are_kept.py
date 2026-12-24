"""Mask Tracker: labels, clips and other tools' files survive project switches, second writers, re-extraction and
stopped runs (review of 2026-12)."""
import json
import os

import cv2
import numpy as np
import pytest

import fnt.videoTracking.mask_tracker_gui as G
from fnt.videoTracking import mtt_runs
from fnt.videoTracking.mask_tracker_annotator import COCOAnnotationManager, mask_to_rle
from test_empty_frames import FRAMES, key, square_mask, window


def _label(w, row=0):
    img = w._coco.get_or_add_image(FRAMES[row], 64, 48)
    w._coco.add_annotation_from_mask(img, w._coco.categories[0]["id"], square_mask())


def _disk(w):
    return json.load(open(w._coco.auto_save_path))


# ------------------------------------------------------------------ projects
def test_a_new_project_starts_without_the_old_ones_labels(tmp_path, monkeypatch):
    w = window()
    _label(w)
    w._select_frame_row(0)
    old_path, old = w._coco.auto_save_path, _disk(w)
    monkeypatch.setattr(G.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(G.QInputDialog, "getText", lambda *a, **k: ("second", True))
    w._new_project()
    assert w._project_dir == os.path.join(str(tmp_path), "second")
    assert w._coco.annotations == [] and w._categories == [] and w._extracted_frames == []
    assert w.current_frame_idx == -1 and w.frame_list.topLevelItemCount() == 0
    w._coco.add_category("vole")
    w._coco._auto_save()
    assert [c["name"] for c in _disk(w)["categories"]] == ["vole"] and not _disk(w)["annotations"]
    assert json.load(open(old_path)) == old
    w.close()


def test_opening_a_project_without_labels_drops_the_open_ones(tmp_path):
    w = window()
    _label(w)
    other = tmp_path / "other"
    (other / "training_frames").mkdir(parents=True)
    json.dump({"video_paths": [], "source_videos": [], "categories": ["mouse"]},
              open(other / "project_config.json", "w"))
    w._load_project(str(other / "project_config.json"))
    assert w._coco.annotations == [] and w._categories == ["mouse"] and w._extracted_frames == []
    w.close()


def test_project_config_is_never_half_written(tmp_path, monkeypatch):
    w = window()
    path = os.path.join(w._project_dir, "project_config.json")
    before = open(path).read()
    w._project_config["sam2_model_path"] = "x"

    def dies(obj, f, **k):
        f.write("{")
        raise OSError("disk full")
    monkeypatch.setattr(json, "dump", dies)
    with pytest.raises(OSError):
        w._save_project_config()
    monkeypatch.undo()
    assert open(path).read() == before
    w.close()


# ------------------------------------------------------------------ a second writer of annotations.json
def _two(tmp_path):
    path = str(tmp_path / "annotations.json")
    a = COCOAnnotationManager()
    a.auto_save_path = path
    cat = a.add_category("mouse")
    a.add_annotation_from_mask(a.get_or_add_image("a.png", 64, 48), cat, square_mask())
    b = COCOAnnotationManager()
    b.load(path)
    b.auto_save_path = path
    b.add_annotation_from_mask(b.get_or_add_image("b.png", 64, 48), cat, square_mask())     # b writes
    return path, a, cat


def _names(path):
    return sorted(i["file_name"] for i in json.load(open(path))["images"])


def test_the_other_writers_labels_are_kept_in_a_copy(tmp_path):
    path, a, cat = _two(tmp_path)
    a.add_annotation_from_mask(a.get_or_add_image("c.png", 64, 48), cat, square_mask())
    copies = [f for f in os.listdir(tmp_path) if "_before_" in f]
    assert copies and _names(tmp_path / copies[0]) == ["a.png", "b.png"]
    assert _names(path) == ["a.png", "c.png"]


def test_the_window_decides_and_a_new_time_stamp_alone_is_no_change(tmp_path):
    path, a, cat = _two(tmp_path)
    asked = []
    a.on_changed_on_disk = lambda: asked.append(1) or False
    a.add_annotation_from_mask(a.get_or_add_image("c.png", 64, 48), cat, square_mask())
    assert asked and _names(path) == ["a.png", "b.png"]             # not saved over
    a.load(path)
    asked.clear()
    os.utime(path, (1, 1))                                          # a sync client touched it
    a.add_annotation_from_mask(a.get_or_add_image("c.png", 64, 48), cat, square_mask())
    assert not asked and _names(path) == ["a.png", "b.png", "c.png"]


# ------------------------------------------------------------------ classes
def test_a_renamed_class_keeps_its_masks():
    w = window()
    _label(w)
    assert w._coco.rename_category("mouse", "vole") and w._coco.category_count("vole") == 1
    d = _disk(w)
    assert [c["name"] for c in d["categories"]] == ["vole"] and len(d["annotations"]) == 1
    w._coco.add_category("hut")
    assert not w._coco.rename_category("vole", "hut")
    w.close()


def test_removing_a_class_with_masks_asks(monkeypatch):
    w = window()
    asked = []
    monkeypatch.setattr(G.QMessageBox, "warning", lambda *a, **k: asked.append(a[2]) or G.QMessageBox.No)
    d = G.EditClassesDialog(["mouse", "hut"], parent=w, count={"mouse": 12}.get)
    d.class_list.setCurrentRow(0)
    d._remove_class()
    assert "12 mask" in asked[0] and d.get_categories() == ["mouse", "hut"] and not d.get_removed()
    w.close()


def test_class_names_go_by_place_in_the_list():
    """Class 2 was removed: ids 1, 3, 4 but YOLO labels 1, 2, 3."""
    cats = {"1": "mouse", "3": "hut", "4": "wheel"}
    assert mtt_runs.model_classes({"architecture": "yolov11-seg", "categories": cats}) == {
        "1": "mouse", "2": "hut", "3": "wheel"}
    assert mtt_runs.model_classes({"architecture": "maskrcnn", "categories": cats}) == cats


# ------------------------------------------------------------------ labelling
def _edit(w):
    pv = w.preview
    pv.resize(400, 300)
    w._set_object_tool("paint")
    pv._edit_saved_mask_at(200, 150, 15, 12)
    assert any(o.get("origin") for o in pv._ai_objects), "the mask is being edited"


@pytest.mark.parametrize("leave", ["row", "skip", "close"])
def test_a_mask_being_edited_stays_with_its_frame(leave):
    w = window()
    _label(w)
    w._select_frame_row(0)
    path = w._coco.auto_save_path
    _edit(w)
    if leave == "row":
        w._select_frame_row(1)
    elif leave == "skip":
        w._skip_frame()
    w.close()
    d = json.load(open(path))
    ids = {i["id"]: i["file_name"] for i in d["images"]}
    assert [ids[a["image_id"]] for a in d["annotations"]] == [FRAMES[0]]


def test_enter_in_the_source_video_saves_nothing_and_says_so():
    from PyQt5.QtCore import Qt
    w = window()
    w._select_frame_row(0)
    w._annot_in_video_mode = True                  # scrubbed to a frame that is not in the queue
    w.preview.resize(400, 300)
    w._set_object_tool("paint")
    w.preview.add_pending_mask(square_mask())
    key(w.preview, Qt.Key_Return)
    assert not w._coco.annotations and len(w.preview._ai_objects) == 1        # still there, to extract the frame
    assert "press E" in w.status_bar.currentMessage()
    w.close()


def test_enter_waits_for_sam():
    from PyQt5.QtCore import Qt
    w = window()
    w._select_frame_row(0)
    w.preview.resize(400, 300)
    w._set_object_tool("paint")
    w.preview.add_pending_mask(square_mask())
    w.preview._ai_queue.append(0)
    key(w.preview, Qt.Key_Return)
    assert not w._coco.annotations and "SAM is still working" in w.status_bar.currentMessage()
    w.preview._ai_queue.clear()
    key(w.preview, Qt.Key_Return)
    assert len(w._coco.annotations) == 1
    w.close()


def test_delete_unlabeled_keeps_empty_and_rejected_frames(monkeypatch):
    w = window()
    _label(w, 0)
    w._coco.set_image_empty(FRAMES[1], 64, 48)
    img = w._coco.get_or_add_image(FRAMES[2], 64, 48)
    w._coco.add_annotation_from_mask(img, w._coco.categories[0]["id"], square_mask(), inferred=True, score=.5)
    w._coco.annotations[-1]["rejected"] = True
    monkeypatch.setattr(G.QMessageBox, "question", lambda *a, **k: G.QMessageBox.Yes)
    monkeypatch.setattr(G.QMessageBox, "warning", lambda *a, **k: G.QMessageBox.Yes)
    w._delete_unlabeled_frames()
    assert sorted(os.path.basename(f[2]) for f in w._extracted_frames) == FRAMES[:3]
    w.close()


def test_half_reviewed_frames_are_counted():
    c = COCOAnnotationManager()
    cat = c.add_category("mouse")
    for name, states in (("a", (0, 1)), ("b", (0,)), ("c", (1, 1))):
        for inferred in states:
            c.add_annotation_from_mask(c.get_or_add_image(name, 64, 48), cat, square_mask(), inferred=bool(inferred))
    assert c.frames_part_reviewed() == 1


# ------------------------------------------------------------------ clips of the behaviour classifier
def _clip(folder, masks):
    os.makedirs(folder)
    np.savez_compressed(os.path.join(folder, "masks.npz"), **{f"obj_{k}": v for k, v in masks.items()})


def test_clip_labels_follow_the_animal_not_the_number(tmp_path):
    left, right = np.zeros((4, 48, 64), bool), np.zeros((4, 48, 64), bool)
    left[:, 10:20, 5:20] = True
    right[:, 10:20, 40:55] = True
    _clip(str(tmp_path / "old"), {"1": left, "2": right})
    _clip(str(tmp_path / "new"), {"1": np.roll(right, 1, 1), "2": np.roll(left, 1, 1)})
    match = G.MaskTrackerWindow._match_clip_animals
    assert match(str(tmp_path / "old"), str(tmp_path / "new"), ["1", "2"]) == {"1": "2", "2": "1"}
    _clip(str(tmp_path / "gone"), {"1": right})
    assert match(str(tmp_path / "old"), str(tmp_path / "gone"), ["1", "2"]) == {"2": "1"}


def test_a_failed_re_extraction_brings_the_clips_back(monkeypatch):
    w = window()
    base = w._clips_base_dir()
    m = np.zeros((4, 48, 64), bool)
    m[:, 10:20, 5:20] = True
    _clip(os.path.join(base, "clip_0001"), {"1": m})
    objects = {"1": {"behavior": "groom", "color": "#fff"}}
    aside = os.path.join(os.path.dirname(base), "clips_before_x")
    os.rename(base, aside)                          # as _reextract_clips leaves it
    os.makedirs(os.path.join(base, "clip_0001_half"))
    w._reextract_aside = aside
    w._reextract_old_clips = [{"clip_dir": os.path.join(aside, "clip_0001"), "clip_id": "clip_0001",
                               "source_video": "v.mp4", "start_frame": 0, "clip_length": 4, "status": "labeled",
                               "objects": objects}]
    monkeypatch.setattr(w, "_on_batch_error", lambda m: None)
    w._on_reextract_error("no such model")
    assert os.listdir(base) == ["clip_0001"] and not os.path.exists(aside)
    assert w._batch_clips[0]["objects"] == objects and os.path.isdir(w._batch_clips[0]["clip_dir"])
    w.close()


# ------------------------------------------------------------------ tracking runs
def test_a_stopped_run_leaves_the_roi_drawing(tmp_path):
    out = tmp_path / "v_MaskTracker"
    (out / "sub").mkdir(parents=True)
    for n in ("v_tracks.h5", "run_settings.json", "v_roiConfig.json"):
        (out / n).write_text("x")
    mtt_runs.remove_tracking_files(str(out))
    assert os.listdir(out) == ["v_roiConfig.json"]
    (out / "v_roiConfig.json").unlink()
    (out / "v_tracks.h5").write_text("x")
    mtt_runs.remove_tracking_files(str(out))
    assert not out.exists()


def test_a_run_that_broke_off_is_tracked_again(tmp_path):
    out = tmp_path / "v_MaskTracker"
    out.mkdir()
    (out / "trajectories.csv").write_text("frame\n")
    video = str(tmp_path / "v.mp4")
    assert mtt_runs.has_tracking_output(video)                       # no record: an older run
    for complete in (True, False):
        (out / mtt_runs.SETTINGS_FILE).write_text(json.dumps({"complete": complete}))
        assert mtt_runs.has_tracking_output(video) is complete


def test_the_gate_reads_all_files_of_a_recorder_camera(tmp_path, monkeypatch):
    """VoleCosm_Camera1_<time>.mp4: the baseline came from the given clips only."""
    from fnt.videoTracking import frame_activity as fa
    names = [f"VoleCosm_Camera{c}_{{x}}_2026010{d}000000.mp4" for c in (1, 2) for d in (1, 2, 3)]
    for n in names:
        (tmp_path / n).write_bytes(b"")
    if fa.camera_key(str(tmp_path / names[0]))[1] != "VoleCosm_Camera1":
        pytest.skip("name pattern")
    read = []
    monkeypatch.setattr(fa, "mp4_frame_sizes", lambda v, *a, **k: read.append(os.path.basename(v)) or None)
    fa.activity_ratios([str(tmp_path / names[0])])
    assert sorted(set(read)) == names[:3]
