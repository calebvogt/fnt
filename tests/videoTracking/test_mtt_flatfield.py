"""Per-camera flat-field correction (mtt_flatfield): a lamp's bright centre and dark edges evened
out, the same way for labelling, training and every prediction.

Runs under pytest, or directly.
"""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fnt.videoTracking import mtt_flatfield as F  # noqa: E402

H, W = 90, 160


def _vignette(strength=3.0):
    """Light falling from `strength` x at the centre to 1 x at the corners."""
    y, x = np.mgrid[0:H, 0:W]
    r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2)) / np.sqrt(2)
    return 1 + (strength - 1) * (1 - r)


def _frames(n=12, seed=0):
    """Even grey bedding (40 +- 10) under the lamp, with a dark 'mouse' somewhere each time."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = np.clip(40 + rng.normal(0, 10, (H, W)), 0, 255)
        x, y = rng.integers(10, W - 30), rng.integers(10, H - 20)
        base[y:y + 10, x:x + 20] = 5
        out.append(np.clip(base * _vignette(), 0, 255).astype(np.uint8))
    return out


def _centre_corner(img):
    g = img if img.ndim == 2 else img[:, :, 0]
    return float(g[35:55, 70:90].mean()), float(g[2:12, 2:12].mean())


def test_build_and_apply_even_out_the_lamp():
    cam = F.build_camera(_frames())
    raw = _frames(1, seed=5)[0]
    c0, k0 = _centre_corner(raw)
    assert c0 / k0 > 2                                  # the lamp: centre much brighter
    out = cam.apply(raw)
    c1, k1 = _centre_corner(out)
    assert 0.75 < c1 / k1 < 1.33                        # evened out
    assert out.dtype == np.uint8 and out.shape == raw.shape
    colour = cam.apply(cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR))
    assert colour.shape == (H, W, 3) and np.array_equal(colour[:, :, 1], out)


def test_clips_of_another_size_in_a_cameras_folder_are_left_out():
    odd = [cv2.resize(f, (W // 2, H // 2)) for f in _frames(3, seed=11)]
    cam = F.build_camera(_frames() + odd)
    c, k = _centre_corner(cam.apply(_frames(1, seed=5)[0]))
    assert 0.75 < c / k < 1.33
    assert cam.apply(odd[0]).shape == odd[0].shape          # and it still corrects them


def test_round_trip_and_camera_by_folder():
    ff = F.FlatField(cameras={"A7_Ch1": F.build_camera(_frames())}, frames_per_camera=12, built="2026-12-02")
    back = F.FlatField.from_dict(json.loads(json.dumps(ff.to_dict())))
    assert back.cameras["A7_Ch1"].gain.shape == (F.GRID[1], F.GRID[0])
    assert back.for_source(r"Z:\data\T001\Video\A7_Ch1\clip.mp4") is not None
    assert back.for_source("/data/T001/Video/B1_Ch6/clip.mp4") is None
    raw = _frames(1, seed=3)[0]
    assert np.array_equal(back.apply(raw, "x/B1_Ch6/v.mp4"), raw)          # no map: unchanged
    assert np.abs(back.apply(raw, "x/A7_Ch1/v.mp4").astype(int)
                  - ff.cameras["A7_Ch1"].apply(raw).astype(int)).max() <= 1
    assert F.FlatField.from_dict(None) is None and F.FlatField.from_dict({"cameras": {}}) is None


def _write_videos(folder, n=5):
    folder.mkdir(parents=True)
    paths = []
    for i, f in enumerate(_frames(n * 3, seed=len(str(folder)))[::3]):
        p = str(folder / f"{folder.name}_clip{i}.avi")
        vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
        for _ in range(5):
            vw.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        vw.release()
        paths.append(p)
    return paths


def _project(tmp_path):
    a = _write_videos(tmp_path / "T001" / "A7_Ch1")
    b = _write_videos(tmp_path / "T002" / "B1_Ch6")
    proj = tmp_path / "proj"
    (proj / "training_frames").mkdir(parents=True)
    (proj / "project_config.json").write_text(json.dumps({"project_dir": str(proj), "categories": ["mouse"],
                                                          "source_videos": [a[0], b[0]]}))
    return proj, a, b


def test_cli_builds_every_cameras_map_from_all_its_videos(tmp_path):
    from fnt.videoTracking.mask_tracker_cli import main
    proj, a, b = _project(tmp_path)
    assert main(["flatfield-build", "--project", str(proj), "--frames", "5"]) == 0
    ff = F.project_flatfield(str(proj))
    assert sorted(ff.cameras) == ["A7_Ch1", "B1_Ch6"] and ff.frames_per_camera == 5
    cfg = json.loads((proj / "project_config.json").read_text())
    assert cfg["categories"] == ["mouse"] and len(cfg["source_videos"]) == 2           # the rest kept
    assert main(["flatfield-build", "--project", str(proj), "--clear"]) == 0
    assert F.project_flatfield(str(proj)) is None


def test_training_export_corrects_each_frame_by_its_camera(tmp_path):
    from fnt.videoTracking.yolo_training import convert_coco_to_yolo
    from fnt.videoTracking.mask_tracker_annotator import mask_to_rle
    proj, a, b = _project(tmp_path)
    stem = os.path.splitext(os.path.basename(a[0]))[0]
    name = f"{stem}_frame_000001.png"
    raw = cv2.cvtColor(_frames(1, seed=9)[0], cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(proj / "training_frames" / name), raw)
    m = np.zeros((H, W), bool)
    m[40:50, 70:90] = True
    coco = {"images": [{"id": 1, "file_name": name, "width": W, "height": H}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "segmentation": mask_to_rle(m),
                             "bbox": [70, 40, 20, 10], "area": 200, "iscrowd": 0}],
            "categories": [{"id": 1, "name": "mouse", "supercategory": ""}]}
    cj = tmp_path / "coco.json"
    cj.write_text(json.dumps(coco))
    ff = F.FlatField(cameras={"A7_Ch1": F.build_camera(_frames())})
    out = tmp_path / "yolo"
    convert_coco_to_yolo(str(cj), str(proj / "training_frames"), str(out), 0.5, flatfield=ff.to_dict())
    exported = next(p for p in out.rglob(name))
    c, k = _centre_corner(cv2.imread(str(exported)))
    assert 0.75 < c / k < 1.33
    label = next(p for p in out.rglob(stem + "_frame_000001.txt")).read_text().split()
    xy = np.array(label[1:], float).reshape(-1, 2)
    assert np.allclose([xy[:, 0].min() * W, xy[:, 1].min() * H], [70, 40], atol=1)   # labels unmoved


def test_yolo_inference_corrects_frames_of_the_source_camera():
    from fnt.videoTracking.yolo_inference import YOLOInference

    class Seen:
        def __init__(self):
            self.imgs = []

        def predict(self, img, **kw):
            self.imgs.append(img.copy())

            class R:
                masks = None
                boxes = None
            r = R()
            r.boxes = type("B", (), {"xyxy": None})()
            return [r]

    cams = {"A7_Ch1": F.build_camera(_frames()), "B1_Ch6": F.build_camera(_frames(seed=4))}
    eng = YOLOInference("unused", device="cpu", use_masks=True)
    eng.model = Seen()
    eng._ff_all = F.FlatField(cameras=cams)
    raw = cv2.cvtColor(_frames(1, seed=7)[0], cv2.COLOR_GRAY2RGB)
    eng.use_source("x/A7_Ch1/v.mp4")
    try:
        eng.predict(raw, confidence_threshold=0.25)
    except Exception:
        pass                                         # the stub returns no detections to unpack
    c, k = _centre_corner(eng.model.imgs[-1])
    assert 0.75 < c / k < 1.33
    eng.use_source("x/C9_Ch9/v.mp4")                 # a camera without a map: left as it is
    try:
        eng.predict(raw, confidence_threshold=0.25)
    except Exception:
        pass
    assert np.array_equal(eng.model.imgs[-1][:, :, ::-1], raw)


def test_gui_shows_training_frames_corrected(tmp_path):
    from types import SimpleNamespace
    from fnt.videoTracking.mask_tracker_gui import MaskTrackerWindow
    proj, a, b = _project(tmp_path)
    ff = F.FlatField(cameras={"A7_Ch1": F.build_camera(_frames())})
    # only the window's _flat_correct is exercised, on a stand-in holding its project config
    win = SimpleNamespace(_project_config={"source_videos": [a[0], b[0]], "flatfield": ff.to_dict()})
    show = lambda img, path: MaskTrackerWindow._flat_correct(win, img, path)
    stem = os.path.splitext(os.path.basename(a[0]))[0]
    raw = cv2.cvtColor(_frames(1, seed=8)[0], cv2.COLOR_GRAY2BGR)
    c, k = _centre_corner(show(raw, str(proj / "training_frames" / f"{stem}_frame_000010.png")))
    assert 0.75 < c / k < 1.33                                                   # a frame cut from A7
    c, k = _centre_corner(show(raw, a[1]))                                       # a frame of an A7 video
    assert 0.75 < c / k < 1.33
    other = os.path.splitext(os.path.basename(b[0]))[0]
    assert np.array_equal(show(raw, f"{other}_frame_000010.png"), raw)          # B1 has no map
    c, k = _centre_corner(show(raw, "unregistered_frame_000001.png"))   # unknown source, one camera: it
    assert 0.75 < c / k < 1.33


def test_gui_view_row_flat_field_and_levels_change_only_the_display(tmp_path):
    """F / the Flat-field button show the frame raw or corrected; Brightness, Contrast and Auto (L)
    change what is shown; SAM's input stays the corrected frame; masks and zoom are kept."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QKeyEvent
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from fnt.videoTracking.mask_tracker_gui import MaskTrackerWindow
    proj, a, b = _project(tmp_path)
    ff = F.FlatField(cameras={"A7_Ch1": F.build_camera(_frames())})
    cfg = json.loads((proj / "project_config.json").read_text())
    cfg["flatfield"] = ff.to_dict()
    (proj / "project_config.json").write_text(json.dumps(cfg))
    stem = os.path.splitext(os.path.basename(a[0]))[0]
    frame = proj / "training_frames" / f"{stem}_frame_000010.png"
    raw = cv2.cvtColor(_frames(1, seed=8)[0], cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(frame), raw)
    w = MaskTrackerWindow()
    w._launched = True
    w._load_project(str(proj / "project_config.json"))
    assert w.btn_flat.isVisibleTo(w) and w.btn_flat.isChecked()
    sam = []
    w._segmenter = type("S", (), {"predictor": object(), "set_image": lambda self, im: sam.append(im)})()
    w._load_annotation_frame(str(frame))
    shown = lambda: cv2.cvtColor(w.preview._image_rgb, cv2.COLOR_RGB2BGR)
    corrected = shown()
    c, k = _centre_corner(corrected)
    assert 0.75 < c / k < 1.33                                          # corrected on screen
    w.preview._zoom = 2.0
    key = lambda k: w.preview.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, k, Qt.NoModifier))
    key(Qt.Key_F)
    assert np.array_equal(shown(), raw) and w.btn_flat.text() == "Raw frame (F)"
    assert w.preview._zoom == 2.0                                       # the view is kept
    key(Qt.Key_F)
    assert np.array_equal(shown(), corrected)
    w.sld_brightness.setValue(50)
    assert shown().mean() > corrected.mean() + 30
    w.btn_levels_reset.click()
    assert np.array_equal(shown(), corrected)
    key(Qt.Key_L)
    assert w.btn_auto_levels.isChecked() and np.percentile(shown(), 99.5) >= 250
    key(Qt.Key_L)
    assert np.array_equal(shown(), corrected)
    assert len(sam) == 1 and np.array_equal(cv2.cvtColor(sam[0], cv2.COLOR_RGB2BGR), corrected)
    w.close()


def test_sam_click_with_masks_hidden_shows_them_again():
    """Frame Only (V) hides pending masks too; a SAM click turns the masks back on, so the
    mask being made is never invisible (seen 2026-12-08: SAM 'drew nothing')."""
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from fnt.videoTracking.mask_tracker_gui import MaskTrackerWindow
    w = MaskTrackerWindow()
    w.preview.set_frame(np.zeros((H, W, 3), np.uint8))
    w.preview.drawing_mode = "ai"
    w.preview.set_show_masks(False)
    assert w.btn_view_masks.text() == "Frame Only (V)"
    w.preview.add_sam_click(40, 40)
    assert w.preview.show_masks and w.btn_view_masks.text() == "Frame + Masks (V)"
    w.close()


def _colour(seed=3):
    """A frame with colour in it (as an IR camera gives in daylight), BGR."""
    g = _frames(1, seed=seed)[0]
    out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    out[10:40, 20:80, 2] = 220            # a red tube
    out[50:80, 90:150, 0] = 200           # something blue
    return out


def test_greyscale_flat_field_makes_every_frame_grey_and_round_trips(tmp_path):
    cam = F.build_camera(_frames())
    colour = _colour()
    kept = F.FlatField(cameras={"A7_Ch1": cam}).apply(colour, "x/A7_Ch1/v.mp4")
    assert not np.array_equal(kept[:, :, 0], kept[:, :, 2])                  # off: colour kept
    ff = F.FlatField.from_dict(F.FlatField(cameras={"A7_Ch1": F.build_camera(_frames())},
                                           grey=True).to_dict())
    assert ff.grey and ff.cameras["A7_Ch1"].grey and "greyscale" in ff.describe()
    for out in (ff.apply(colour, "x/A7_Ch1/v.mp4"),                          # its camera
                ff.for_source("x/A7_Ch1/v.mp4").apply(colour),               # as training and tracking call it
                ff.apply(colour, "x/B1_Ch6/v.mp4")):                         # a camera with no map
        assert out.shape == colour.shape
        assert np.array_equal(out[:, :, 0], out[:, :, 1]) and np.array_equal(out[:, :, 1], out[:, :, 2])
    grey = cv2.cvtColor(_frames(1, seed=4)[0], cv2.COLOR_GRAY2BGR)
    assert np.array_equal(F.to_grey(grey), grey)                             # grey frames unchanged
    assert np.array_equal(F.to_grey(colour), F.to_grey(colour[:, :, ::-1]))  # RGB or BGR: same grey
    assert "grey" not in F.FlatField(cameras={"A7_Ch1": cam}).to_dict()      # old configs unchanged


def test_cli_turns_greyscale_on_and_off_keeping_the_maps(tmp_path):
    from fnt.videoTracking.mask_tracker_cli import main
    proj, a, b = _project(tmp_path)
    assert main(["flatfield-grey", "--project", str(proj)]) == 1             # no flat-field yet
    assert main(["flatfield-build", "--project", str(proj), "--frames", "5", "--grey"]) == 0
    ff = F.project_flatfield(str(proj))
    assert ff.grey and sorted(ff.cameras) == ["A7_Ch1", "B1_Ch6"]
    gain = ff.cameras["A7_Ch1"].gain.copy()
    assert main(["flatfield-grey", "--project", str(proj), "--off"]) == 0
    ff = F.project_flatfield(str(proj))
    assert not ff.grey and np.allclose(ff.cameras["A7_Ch1"].gain, gain)
    assert main(["flatfield-grey", "--project", str(proj)]) == 0
    assert F.project_flatfield(str(proj)).grey


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
