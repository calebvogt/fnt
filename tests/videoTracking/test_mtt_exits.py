"""Exits: exits.json per video folder, the cameras found in folders, and the editor saving
what is drawn or confirmed."""
import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fnt.videoTracking.mtt_exits import cameras_in, load_exits, median_frame, save_camera_exits


def _clip(path, value, n=3, size=(64, 48)):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
    for _ in range(n):
        w.write(np.full((size[1], size[0], 3), value, np.uint8))
    w.release()


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "T001"
    d.mkdir()
    for i, v in enumerate((50, 60, 250)):
        _clip(str(d / f"CAM13_2022-01-01_0{i}_00_00_000.mp4"), v)
    _clip(str(d / "CAM14_2022-01-01_00_00_00_000.mp4"), 100)
    return str(d)


def test_save_keeps_other_cameras(folder):
    assert load_exits(folder) == {}
    save_camera_exits(folder, "CAM13", [[(1, 2), (3, 2), (3, 4)]], (64, 48), "auto", score=0.7)
    save_camera_exits(folder, "CAM14", [[(5, 5), (9, 5), (9, 9), (5, 9)], [(1, 1), (2, 2)]], (64, 48))
    ex = load_exits(folder)
    assert ex["CAM13"] == {"exits": [[[1, 2], [3, 2], [3, 4]]], "frame_size": [64, 48],
                           "source": "auto", "score": 0.7}
    assert ex["CAM14"]["source"] == "checked"
    assert len(ex["CAM14"]["exits"]) == 1          # a two-corner outline is not an exit


def test_cameras_and_median(folder):
    for sub in ("CAM13_2022-01-01_00_00_00_000_MaskTracker", "_TO_DELETE_tracking"):
        os.makedirs(os.path.join(folder, sub))               # tracking output: not cameras
        _clip(os.path.join(folder, sub, "CAM15_annotated.mp4"), 10)
    cams = cameras_in([os.path.dirname(folder)])
    key13 = (os.path.abspath(folder), "CAM13")
    assert set(cams) == {key13, (os.path.abspath(folder), "CAM14")}
    assert [os.path.basename(v)[:8] for v in cams[key13]] == ["CAM13_20"] * 3
    med = median_frame(cams[key13])
    assert med.shape == (48, 64, 3)
    assert abs(int(med.mean()) - 60) <= 3           # the bright clip is outvoted


def _window(folder, **kw):
    from PyQt5.QtWidgets import QApplication
    global _APP
    _APP = QApplication.instance() or QApplication([])    # kept: a QApplication that goes deletes its widgets
    from fnt.videoTracking.mtt_exits_editor import ExitsWindow
    cams = cameras_in([folder])
    w = ExitsWindow(cams, **kw)
    for k in w.keys:                                              # load frames synchronously
        w._on_loaded((k, median_frame(cams[k])))
    w.resize(900, 600)
    w.show()
    return w


def _drag(cv, a, b):
    """Left-drag on the canvas from a to b (widget points); QTest.mouseMove sends nothing offscreen."""
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QApplication
    for kind, pt, btns in ((QEvent.MouseButtonPress, a, Qt.LeftButton), (QEvent.MouseMove, b, Qt.LeftButton),
                           (QEvent.MouseButtonRelease, b, Qt.NoButton)):
        QApplication.sendEvent(cv, QMouseEvent(kind, QPointF(pt), Qt.LeftButton, btns, Qt.NoModifier))


def _key(w, k, mods=None):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QKeyEvent
    w.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, k, mods if mods is not None else Qt.NoModifier))


def test_editor_accept_reject_and_next(folder):
    from PyQt5.QtCore import Qt
    a, b, c = [(1, 1), (5, 1), (5, 5)], [(20, 20), (30, 20), (30, 30)], [(40, 5), (50, 5), (50, 15)]
    save_camera_exits(folder, "CAM14", [a, b, c], (64, 48), "auto", score=0.8,
                      exit_info=[{"agree": 0.7, "events": 50}, {"agree": 0.2, "events": 9}, {"agree": 0.5}])
    w = _window(folder, focus=["T001/CAM14"])
    assert [k[1] for k in w.keys] == ["CAM14", "CAM13"]         # focus first
    cv = w.canvas
    assert cv.states == ["pending"] * 3 and cv.sel == 0
    assert "UWB agrees 70%" in w.exit_list.item(0).text()
    _key(w, Qt.Key_A)                                             # exit 1 accepted, exit 2 selected
    assert cv.states == ["ok", "pending", "pending"] and cv.sel == 1
    _key(w, Qt.Key_R)                                             # exit 2 rejected: gone
    assert len(cv.polys) == 2 and cv.sel == 1
    _key(w, Qt.Key_Space)                                         # one still pending: saved, not checked
    assert w.cur[1] == "CAM13"
    saved = load_exits(folder)["CAM14"]
    assert saved["source"] == "auto" and len(saved["exits"]) == 2
    assert [i.get("accepted", False) for i in saved["exit_info"]] == [True, False]
    _key(w, Qt.Key_Space, Qt.ShiftModifier)                       # back: exit 1 still accepted
    assert w.cur[1] == "CAM14" and cv.states == ["ok", "pending"]
    _key(w, Qt.Key_E)                                             # mid-edit, A keeps the edit and accepts:
    _key(w, Qt.Key_A)                                             # the last one, so saved and next camera
    assert w.cur[1] == "CAM13" and cv.editing is None
    saved = load_exits(folder)["CAM14"]
    assert saved["source"] == "checked"
    assert saved["exits"] == [[list(p) for p in a], [list(p) for p in c]]
    assert [i.get("agree") for i in saved["exit_info"]] == [0.7, 0.5]
    assert not any("accepted" in i for i in saved["exit_info"])
    w.close()


def test_editor_move_edit_undo(folder):
    from PyQt5.QtCore import QPoint, Qt
    save_camera_exits(folder, "CAM14", [[(10, 10), (30, 10), (30, 30), (10, 30)]], (64, 48), "auto")
    w = _window(folder, focus=["T001/CAM14"])
    cv = w.canvas
    at = lambda x, y: QPoint(*[int(round(v)) for v in cv.to_widget(x, y)])
    # drag the exit's body: the whole shape moves
    _drag(cv, at(20, 20), at(25, 22))
    p = np.array(cv.polys[0])
    assert np.allclose(p.min(axis=0), (15, 12), atol=0.5) and np.allclose(p.max(axis=0), (35, 32), atol=0.5)
    # edit corners: drag one
    _key(w, Qt.Key_E)
    assert cv.editing == 0
    _drag(cv, at(35, 32), at(40, 40))
    assert np.allclose(cv.polys[0][2], (40, 40), atol=0.5)
    _key(w, Qt.Key_Escape)                                        # Esc undoes the corner edit
    assert cv.editing is None and np.allclose(cv.polys[0][2], (35, 32), atol=0.5)
    cv.scale_exit(0, 2.0)                                         # grow (the right-click menu's action)
    assert np.ptp(np.array(cv.polys[0])[:, 0]) == pytest.approx(40, abs=0.5)
    _key(w, Qt.Key_Z, Qt.ControlModifier)                         # undo the grow
    _key(w, Qt.Key_Z, Qt.ControlModifier)                         # and the move
    assert np.allclose(np.array(cv.polys[0]).min(axis=0), (10, 10), atol=0.5)
    w.close()


def test_editor_draw_new_and_done(folder):
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QPushButton
    w = _window(folder)
    cv = w.canvas
    cam = w.cur[1]
    at = lambda x, y: QPoint(*[int(round(v)) for v in cv.to_widget(x, y)])
    cv.start_draw()
    for x, y in ((2, 2), (12, 2), (12, 12)):
        QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, at(x, y))
    _key(w, Qt.Key_Return)                                        # closes the outline
    assert len(cv.polys) == 1 and cv.states == ["ok"] and not cv.draw_mode
    cv.start_draw()
    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, at(30, 30))
    _key(w, Qt.Key_Escape)                                        # drops an outline in progress
    assert len(cv.polys) == 1 and not cv.draw_mode
    assert w.isVisible()                                          # Esc never closes the window
    done = [b for b in w.findChildren(QPushButton) if b.text().startswith("Done")]
    done[0].click()                                               # saves, closes
    assert not w.isVisible()
    saved = load_exits(folder)[cam]
    assert saved["source"] == "checked"
    assert np.allclose(saved["exits"][0], [[2, 2], [12, 2], [12, 12]], atol=0.5)


