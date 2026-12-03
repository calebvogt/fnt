"""Reviewing and drawing each camera's exits (mtt_exits) on its median frame.

``ExitsWindow`` lists every folder x camera, unchecked ones first, then by the given focus order. It works like the
Mask Tracker labelling window (dark, same keys):

- **Proposed exits** (``mask_tracker_cli exits-suggest --write``) come in pending, dashed yellow, listed with how
  often UWB agreed there. **A** accepts the selected one (green), **Shift+A** every one on the camera; **R**, **D**
  or **Delete** rejects it (removed).
- **Left-drag** an exit to move it; click one to select it. **Right-click** an exit for its menu: accept, reject,
  edit corners, grow, shrink. **E** edits the selected exit's corners: drag a corner, right-click its edge to add
  one, right-click a corner to remove it; **Enter** keeps the edit, **Esc** undoes it.
- **Right-click** empty frame, or **Add exit**, to draw a new one: click its corners, **Enter** (or a click on the
  first corner, or a double-click) closes it, **Esc** drops it.
- Wheel zooms, middle- or left-drag on empty frame pans, **+**/**-** zoom, **0** fits. **Ctrl+Z** undoes.
- **Space** (also **Enter** or **N**): save and next camera; **Shift+Space** (or **B**): back. A camera is saved
  as checked once no proposal on it is pending; deciding its last proposal (A, Shift+A or R, also mid-edit) saves
  it and opens the next camera. **Done** saves and closes.
"""
from __future__ import annotations

import copy
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (QApplication, QHBoxLayout, QLabel, QListWidget, QMenu, QPushButton,
                             QVBoxLayout, QWidget)

from .mtt_exits import load_exits, median_frame, save_camera_exits

PENDING_COLOR = QColor("#f2d024")
OK_COLOR = QColor("#3ddc84")
DRAW_COLOR = QColor("#2979ff")
HANDLE_PX = 7          # a corner within this many screen pixels is grabbed
SNAP_PX = 12           # a click this close to the first corner closes a new outline

Poly = List[Tuple[float, float]]


def _inside(poly: Poly, x: float, y: float) -> bool:
    return len(poly) >= 3 and cv2.pointPolygonTest(np.array(poly, np.float32), (float(x), float(y)), False) >= 0


class ExitCanvas(QWidget):
    """The median frame with the exits over it: select, move, reshape, draw. Coordinates are frame pixels."""
    changed = pyqtSignal()               # an exit moved, reshaped, appeared or went
    before_change = pyqtSignal()         # about to change one (for undo)
    edit_started = pyqtSignal()
    edit_reverted = pyqtSignal()         # Esc out of a corner edit: the exit is back as it was
    selected = pyqtSignal(int)           # -1: none
    menu_requested = pyqtSignal(object, object)   # (global position, exit index or None)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(400, 300)
        self._pixmap: Optional[QPixmap] = None
        self.img_w, self.img_h = 1920, 1080
        self.loading = "Loading..."
        self.polys: List[Poly] = []
        self.states: List[str] = []      # per exit: "pending" or "ok"
        self.labels: List[str] = []      # per exit: shown beside its number
        self.sel: Optional[int] = None
        self.editing: Optional[int] = None
        self._edit_backup: Optional[Poly] = None
        self.drawing: List[Tuple[float, float]] = []
        self.draw_mode = False
        self._hover: Optional[Tuple[float, float]] = None
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self._drag = None

    # ---------------------------------------------------------------- frame and view
    def set_frame(self, frame_rgb: Optional[np.ndarray], polys: Sequence[Poly], states: Sequence[str],
                  labels: Sequence[str] = ()) -> None:
        if frame_rgb is not None:
            rgb = np.ascontiguousarray(frame_rgb[:, :, :3])
            self.img_h, self.img_w = rgb.shape[:2]
            self._rgb = rgb
            self._pixmap = QPixmap.fromImage(QImage(rgb.data, self.img_w, self.img_h, 3 * self.img_w,
                                                    QImage.Format_RGB888).copy())
            self.loading = ""
        self.polys = [[tuple(map(float, q)) for q in p] for p in polys]
        self.states = list(states)
        self.labels = list(labels) + [""] * (len(self.polys) - len(labels))
        self.sel = self.editing = None
        self.drawing, self.draw_mode, self._drag = [], False, None
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self.update()

    def _scale(self) -> float:
        return min(self.width() / self.img_w, self.height() / self.img_h) * self.zoom

    def _origin(self) -> Tuple[float, float]:
        s = self._scale()
        return ((self.width() - self.img_w * s) / 2 + self.pan[0], (self.height() - self.img_h * s) / 2 + self.pan[1])

    def to_widget(self, x: float, y: float) -> Tuple[float, float]:
        ox, oy = self._origin()
        s = self._scale()
        return ox + x * s, oy + y * s

    def to_img(self, wx: float, wy: float) -> Tuple[float, float]:
        ox, oy = self._origin()
        s = self._scale()
        return (wx - ox) / s, (wy - oy) / s

    def zoom_by(self, f: float, at: Optional[Tuple[float, float]] = None) -> None:
        at = at or (self.width() / 2, self.height() / 2)
        ix, iy = self.to_img(*at)
        self.zoom = float(np.clip(self.zoom * f, 0.5, 20.0))
        wx, wy = self.to_widget(ix, iy)
        self.pan[0] += at[0] - wx
        self.pan[1] += at[1] - wy
        self.update()

    def fit(self) -> None:
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self.update()

    # ---------------------------------------------------------------- hit tests
    def exit_at(self, wx: float, wy: float) -> Optional[int]:
        x, y = self.to_img(wx, wy)
        order = ([self.sel] if self.sel is not None else []) + [i for i in range(len(self.polys))[::-1]
                                                                 if i != self.sel]
        for i in order:
            if _inside(self.polys[i], x, y):
                return i
        return None

    def corner_at(self, i: int, wx: float, wy: float) -> Optional[int]:
        best, bd = None, HANDLE_PX
        for k, q in enumerate(self.polys[i]):
            px, py = self.to_widget(*q)
            d = np.hypot(px - wx, py - wy)
            if d <= bd:
                best, bd = k, d
        return best

    def edge_at(self, i: int, wx: float, wy: float) -> Optional[Tuple[int, Tuple[float, float]]]:
        """The edge of exit i nearest the point (within a few screen pixels): (index to insert at, point)."""
        p = [self.to_widget(*q) for q in self.polys[i]]
        best, bd = None, HANDLE_PX * 1.5
        for k in range(len(p)):
            (x0, y0), (x1, y1) = p[k], p[(k + 1) % len(p)]
            dx, dy = x1 - x0, y1 - y0
            t = float(np.clip(((wx - x0) * dx + (wy - y0) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1))
            d = np.hypot(x0 + t * dx - wx, y0 + t * dy - wy)
            if d <= bd:
                best, bd = (k + 1, self.to_img(x0 + t * dx, y0 + t * dy)), d
        return best

    # ---------------------------------------------------------------- edits
    def select(self, i: Optional[int]) -> None:
        if self.editing is not None and i != self.editing:
            self.finish_edit(keep=True)
        self.sel = i
        self.selected.emit(-1 if i is None else i)
        self.update()

    def start_edit(self, i: Optional[int] = None) -> None:
        i = self.sel if i is None else i
        if i is None or not 0 <= i < len(self.polys):
            return
        self.cancel_draw()
        self.sel, self.editing = i, i
        self._edit_backup = list(self.polys[i])
        self.edit_started.emit()
        self.update()

    def finish_edit(self, keep: bool = True) -> None:
        if self.editing is None:
            return
        if not keep and self._edit_backup is not None:
            self.polys[self.editing] = self._edit_backup
            self.edit_reverted.emit()
            self.changed.emit()
        self.editing, self._edit_backup = None, None
        self.update()

    def start_draw(self) -> None:
        self.finish_edit(keep=True)
        self.draw_mode, self.drawing = True, []
        self.setCursor(Qt.CrossCursor)
        self.update()

    def cancel_draw(self) -> None:
        self.draw_mode, self.drawing = False, []
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def close_draw(self) -> bool:
        if len(self.drawing) < 3:
            return False
        self.before_change.emit()
        self.polys.append(list(self.drawing))
        self.states.append("ok")                 # drawn by a person: decided
        self.labels.append("")
        self.cancel_draw()
        self.select(len(self.polys) - 1)
        self.changed.emit()
        return True

    def scale_exit(self, i: int, f: float) -> None:
        self.before_change.emit()
        p = np.array(self.polys[i], float)
        c = p.mean(axis=0)
        self.polys[i] = [tuple(v) for v in c + (p - c) * f]
        self.changed.emit()
        self.update()

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, ev):
        if self.loading:
            return
        wx, wy = ev.x(), ev.y()
        if ev.button() == Qt.MiddleButton:
            self._drag = ("pan", (wx, wy), list(self.pan))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if ev.button() == Qt.RightButton:
            if self.draw_mode:
                if not self.close_draw():
                    self.cancel_draw()
                return
            if self.editing is not None:
                k = self.corner_at(self.editing, wx, wy)
                if k is not None:
                    if len(self.polys[self.editing]) > 3:
                        self.before_change.emit()
                        del self.polys[self.editing][k]
                        self.changed.emit()
                        self.update()
                    return
                e = self.edge_at(self.editing, wx, wy)
                if e is not None:
                    self.before_change.emit()
                    self.polys[self.editing].insert(e[0], e[1])
                    self.changed.emit()
                    self.update()
                    return
            i = self.exit_at(wx, wy)
            if i is not None:
                self.select(i)
            self.menu_requested.emit(ev.globalPos(), i)
            return
        if ev.button() != Qt.LeftButton:
            return
        if self.draw_mode:
            x, y = self.to_img(wx, wy)
            if len(self.drawing) >= 3:
                fx, fy = self.to_widget(*self.drawing[0])
                if np.hypot(fx - wx, fy - wy) <= SNAP_PX:
                    self.close_draw()
                    return
            self.drawing.append((x, y))
            self.update()
            return
        if self.editing is not None:
            k = self.corner_at(self.editing, wx, wy)
            if k is not None:
                self.before_change.emit()
                self._drag = ("corner", self.editing, k)
                return
        i = self.exit_at(wx, wy)
        if i is not None:
            self.select(i)
            self.before_change.emit()
            self._drag = ("move", i, self.to_img(wx, wy), list(self.polys[i]), False)
            self.setCursor(Qt.SizeAllCursor)
            return
        self._drag = ("pan", (wx, wy), list(self.pan))
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, ev):
        wx, wy = ev.x(), ev.y()
        if self.draw_mode:
            self._hover = self.to_img(wx, wy)
            self.update()
        d = self._drag
        if d is None:
            if not self.draw_mode:
                over = self.exit_at(wx, wy) is not None
                corner = self.editing is not None and self.corner_at(self.editing, wx, wy) is not None
                self.setCursor(Qt.PointingHandCursor if corner else Qt.OpenHandCursor if over else Qt.ArrowCursor)
            return
        if d[0] == "pan":
            self.pan = [d[2][0] + wx - d[1][0], d[2][1] + wy - d[1][1]]
        elif d[0] == "move":
            _, i, (x0, y0), orig, _moved = d
            x, y = self.to_img(wx, wy)
            self.polys[i] = [(px + x - x0, py + y - y0) for px, py in orig]
            self._drag = (d[0], i, (x0, y0), orig, True)
        elif d[0] == "corner":
            self.polys[d[1]][d[2]] = self.to_img(wx, wy)
        self.update()

    def mouseReleaseEvent(self, ev):
        d, self._drag = self._drag, None
        if d is not None and (d[0] == "corner" or (d[0] == "move" and d[4])):
            self.changed.emit()
        if not self.draw_mode:
            self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, ev):
        if self.draw_mode and ev.button() == Qt.LeftButton:
            self.close_draw()
        elif ev.button() == Qt.LeftButton and self.exit_at(ev.x(), ev.y()) is not None:
            self.start_edit(self.exit_at(ev.x(), ev.y()))

    def wheelEvent(self, ev):
        dy = ev.angleDelta().y()
        if dy:
            self.zoom_by(1.15 if dy > 0 else 1 / 1.15, (ev.x(), ev.y()))

    # ---------------------------------------------------------------- drawing
    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        if self.loading or self._pixmap is None:
            painter.setPen(QColor("#aaaaaa"))
            painter.drawText(self.rect(), Qt.AlignCenter, self.loading)
            painter.end()
            return
        ox, oy = self._origin()
        s = self._scale()
        painter.drawPixmap(QRectF(ox, oy, self.img_w * s, self.img_h * s), self._pixmap,
                           QRectF(0, 0, self.img_w, self.img_h))
        for i, p in enumerate(self.polys):
            pending = i < len(self.states) and self.states[i] == "pending"
            col = PENDING_COLOR if pending else OK_COLOR
            poly = QPolygonF([QPointF(*self.to_widget(*q)) for q in p])
            pen = QPen(col, 3.5 if i == self.sel else 2.0)
            if pending:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 90 if i == self.sel else 55)))
            painter.drawPolygon(poly)
            c = poly.boundingRect().center()
            text = f"{i + 1}" + (f"  {self.labels[i]}" if i < len(self.labels) and self.labels[i] else "")
            painter.setPen(QPen(QColor("#000000")))
            painter.drawText(QRectF(c.x() - 79, c.y() - 9, 160, 20), Qt.AlignCenter, text)
            painter.setPen(QPen(QColor("#ffffff")))
            painter.drawText(QRectF(c.x() - 80, c.y() - 10, 160, 20), Qt.AlignCenter, text)
            if i == self.editing:
                painter.setPen(QPen(QColor("#ffffff"), 1.5))
                painter.setBrush(QColor(col.red(), col.green(), col.blue(), 230))
                for q in p:
                    painter.drawEllipse(QPointF(*self.to_widget(*q)), 5, 5)
        if self.draw_mode and self.drawing:
            pts = list(self.drawing) + ([self._hover] if self._hover else [])
            painter.setPen(QPen(DRAW_COLOR, 2.0))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolyline(QPolygonF([QPointF(*self.to_widget(*q)) for q in pts]))
            painter.setBrush(DRAW_COLOR)
            for q in self.drawing:
                painter.drawEllipse(QPointF(*self.to_widget(*q)), 4, 4)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            painter.drawEllipse(QPointF(*self.to_widget(*self.drawing[0])), SNAP_PX * 0.6, SNAP_PX * 0.6)
        painter.end()


class ExitsWindow(QWidget):
    """Step through ``cameras`` ({(folder, camera): videos}) and review or draw their exits."""
    _loaded = pyqtSignal(object)

    def __init__(self, cameras: Dict[Tuple[str, str], List[str]], focus: Sequence[str] = (), parent=None):
        super().__init__(parent)
        from .mask_tracker_gui import DARK_STYLESHEET
        self.setStyleSheet(DARK_STYLESHEET)
        self.setWindowTitle("Mask Tracker — Exits")
        rank = {k: i for i, k in enumerate(focus)}
        self.cameras = cameras
        self.info: List[Dict] = []          # per exit of the current camera: its proposal (UWB agreement, events)
        self.saved = {k: load_exits(k[0]).get(k[1], {}) for k in cameras}
        self.keys = sorted(cameras, key=lambda k: (self.saved[k].get("source") == "checked",
                                                   rank.get(self.label(k), len(rank)), self.label(k)))
        self.frames: Dict[Tuple[str, str], np.ndarray] = {}
        self._pending = set()
        self.cur: Optional[Tuple[str, str]] = None
        self._dirty = False
        self._undo: List[tuple] = []

        self.canvas = ExitCanvas(self)
        self.canvas.changed.connect(self._edited)
        self.canvas.before_change.connect(self._snapshot)
        self._edit_mark = 0
        self.canvas.edit_started.connect(lambda: setattr(self, "_edit_mark", len(self._undo)))
        self.canvas.edit_reverted.connect(lambda: self._undo.__delitem__(slice(self._edit_mark, None)))
        self.canvas.selected.connect(self._canvas_selected)
        self.canvas.menu_requested.connect(self._menu)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._go)
        self.lbl = QLabel()
        self.lbl.setWordWrap(True)
        self.exit_list = QListWidget()
        self.exit_list.setMaximumHeight(170)
        self.exit_list.currentRowChanged.connect(self._list_selected)

        def button(text, slot, tip="", style=""):
            b = QPushButton(text)
            b.clicked.connect(slot)
            b.setToolTip(tip)
            if style:
                b.setStyleSheet(style)
            b.setAutoDefault(False)
            b.setFocusPolicy(Qt.NoFocus)
            return b

        b_acc = button("Accept (A)", self.accept_exit, "Accept the selected exit; Shift+A: all on this camera",
                       "QPushButton { background-color: #1e6b3c; color: white; }")
        b_rej = button("Reject (R)", self.reject_exit, "Reject (remove) the selected exit; also D or Delete",
                       "QPushButton { background-color: #7a2323; color: white; }")
        b_edit = button("Edit corners (E)", lambda: self.canvas.start_edit(), "Drag corners; right-click an edge "
                        "to add one, a corner to remove it; Enter keeps, Esc undoes")
        b_add = button("Add exit", self.canvas.start_draw, "Click the corners round an opening; Enter closes it")
        b_all = button("Accept all (Shift+A)", self.accept_all)
        b_prev = button("Back (Shift+Space)", lambda: self.step(-1))
        b_next = button("Save, next camera (Space)", lambda: self.step(1),
                        "Saves this camera (as checked once nothing on it is pending) and opens the next")
        b_done = button("Done (save and close)", self.close)
        hint = QLabel(
            "<b>Dashed yellow</b> = proposed (pending), <b>green</b> = accepted.<br>"
            "<b>A</b> accept, <b>Shift+A</b> all, <b>R</b>/<b>D</b>/<b>Del</b> reject.<br>"
            "<b>Drag</b> an exit to move it. <b>Right-click</b> it: accept, reject, edit corners, grow, shrink. "
            "<b>E</b> / double-click: edit corners (drag; right-click an edge adds a corner, a corner removes "
            "it; Enter keeps, Esc undoes).<br>"
            "<b>Right-click</b> empty frame: add an exit (click corners, Enter closes, Esc drops).<br>"
            "Wheel zoom, drag empty frame to pan, <b>0</b> fit. <b>Ctrl+Z</b> undo.<br>"
            "<b>Space</b> save and next camera (also Enter, N), <b>Shift+Space</b> back (also B). Deciding "
            "the last proposal on a camera opens the next one.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #999999; font-size: 11px;")

        side = QVBoxLayout()
        side.addWidget(QLabel("Cameras:"))
        side.addWidget(self.list, 1)
        side.addWidget(self.lbl)
        side.addWidget(QLabel("Exits:"))
        side.addWidget(self.exit_list)
        row = QHBoxLayout()
        row.addWidget(b_acc)
        row.addWidget(b_rej)
        side.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(b_edit)
        row.addWidget(b_add)
        side.addLayout(row)
        side.addWidget(b_all)
        side.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(b_prev)
        row.addWidget(b_next, 1)
        side.addLayout(row)
        side.addWidget(b_done)
        side_w = QWidget()
        side_w.setLayout(side)
        side_w.setFixedWidth(320)
        banner = QLabel("Exits: the openings where animals enter and leave this camera's view (a resource zone's "
                        "wall cut-outs and gaps, with the strip just outside). Not cover inside the view (a feeder, "
                        "a water tower, a tube): an animal that vanishes there is hiding, not gone.")
        banner.setWordWrap(True)
        banner.setStyleSheet("font-size: 12px; padding: 4px; color: #bbbbbb;")
        left = QVBoxLayout()
        left.addWidget(banner)
        left.addWidget(self.canvas, 1)
        lay = QHBoxLayout(self)
        lay.addLayout(left, 1)
        lay.addWidget(side_w)
        screen = QApplication.primaryScreen()
        if screen is not None:
            g = screen.availableGeometry()
            self.resize(int(g.width() * 0.85), int(g.height() * 0.85))

        self._loaded.connect(self._on_loaded)
        self._fill_list()
        if self.keys:
            self.list.setCurrentRow(0)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def label(key: Tuple[str, str]) -> str:
        return f"{os.path.basename(key[0])}/{key[1]}"

    def _status(self, key) -> str:
        s = self.saved[key]
        if s.get("source") == "checked":
            return "checked"
        if s.get("exits"):
            return s.get("source", "?") + (f" {s['score']:.2f}" if "score" in s else "")
        return "none"

    def _fill_list(self) -> None:
        row = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for k in self.keys:
            self.list.addItem(f"{self.label(k)}   [{self._status(k)}]")
        if row >= 0:
            self.list.setCurrentRow(row)
        self.list.blockSignals(False)

    def _load(self, key) -> None:
        if key in self.frames or key in self._pending:
            return
        self._pending.add(key)

        def work():
            fr = median_frame(self.cameras[key])
            try:
                self._loaded.emit((key, fr))
            except RuntimeError:                  # the window was closed while loading
                pass
        threading.Thread(target=work, daemon=True).start()

    def _on_loaded(self, item) -> None:
        key, fr = item
        self._pending.discard(key)
        self.frames[key] = (cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if fr is not None
                            else np.zeros((1080, 1920, 3), np.uint8))
        if key == self.cur:
            self._show()

    @staticmethod
    def _label_of(inf: Dict) -> str:
        return f"UWB {inf['agree']:.0%}" if "agree" in inf else ""

    def _show(self) -> None:
        key = self.cur
        s = self.saved[key]
        fr = self.frames.get(key)
        exits = s.get("exits", [])
        if fr is not None and s.get("frame_size"):
            w0, h0 = s["frame_size"]
            sx, sy = fr.shape[1] / w0, fr.shape[0] / h0
            exits = [[(x * sx, y * sy) for x, y in p] for p in exits]
        if fr is None:
            self.canvas.loading = f"Loading the median frame of {self.label(key)}..."
        n = len(exits)
        self.info = [dict(i) for i in (s.get("exit_info") or [])][:n]
        self.info += [{} for _ in range(n - len(self.info))]
        checked = s.get("source") in (None, "checked")
        states = ["ok" if checked or i.get("accepted") else "pending" for i in self.info]
        self.canvas.set_frame(fr, exits, states, [self._label_of(i) for i in self.info])
        self._dirty = False
        self._undo = []
        pend = [i for i, st in enumerate(states) if st == "pending"]
        if pend and fr is not None:
            self.canvas.select(pend[0])
        self._refresh_info()

    def _refresh_info(self) -> None:
        key = self.cur
        if key is None:
            return
        c = self.canvas
        n_pend = c.states.count("pending")
        self.lbl.setText(f"<b>{self.label(key)}</b><br>{len(self.cameras[key])} videos; saved: {self._status(key)}"
                         + (" (edited)" if self._dirty else "")
                         + (f"<br><b>{n_pend} pending</b>" if n_pend else
                            "<br>Nothing pending: Space saves it as checked and opens the next camera."))
        self.exit_list.blockSignals(True)
        self.exit_list.clear()
        for i in range(len(c.polys)):
            inf = self.info[i] if i < len(self.info) else {}
            parts = [f"Exit {i + 1}"]
            if "agree" in inf:
                parts.append(f"UWB agrees {inf['agree']:.0%}")
            if "events" in inf:
                parts.append(f"{inf['events']} in/out")
            if inf.get("drawn"):
                parts.append("drawn")
            self.exit_list.addItem(", ".join(parts) + ("  [pending]" if c.states[i] == "pending" else "  [ok]"))
        self.exit_list.setCurrentRow(-1 if c.sel is None else c.sel)
        self.exit_list.blockSignals(False)

    # ------------------------------------------------------------ undo
    def _snapshot(self) -> None:
        c = self.canvas
        self._undo.append((copy.deepcopy(c.polys), list(c.states), list(c.labels), copy.deepcopy(self.info)))
        del self._undo[:-50]

    def undo(self) -> None:
        if not self._undo:
            return
        c = self.canvas
        c.polys, c.states, c.labels, self.info = self._undo.pop()
        c.editing = None
        c.sel = None if c.sel is None or c.sel >= len(c.polys) else c.sel
        self._dirty = True
        c.update()
        self._refresh_info()

    # ------------------------------------------------------------ actions
    def _save(self) -> None:
        key = self.cur
        if key is None or not self._dirty or self.canvas.loading:
            return
        c = self.canvas
        c.finish_edit(keep=True)
        pending = "pending" in c.states
        info = []
        for i, inf in enumerate(self.info):
            inf = {k: v for k, v in inf.items() if k != "accepted"}
            if pending and c.states[i] == "ok":
                inf["accepted"] = True             # remembered until the whole camera is decided
            info.append(inf)
        extra = {k: v for k, v in self.saved[key].items()
                 if k not in ("exits", "frame_size", "source", "exit_info")}
        if any(info):
            extra["exit_info"] = info
        source = self.saved[key].get("source", "auto") if pending else "checked"
        save_camera_exits(key[0], key[1], c.polys, (c.img_w, c.img_h), source, **extra)
        self.saved[key] = load_exits(key[0]).get(key[1], {})
        self._dirty = False

    def _go(self, row: int) -> None:
        if not 0 <= row < len(self.keys):
            return
        self._save()
        self.cur = self.keys[row]
        for k in self.keys[row:row + 3]:                 # this one and the next two
            self._load(k)
        self._show()
        self._fill_list()
        self.canvas.setFocus()

    def step(self, d: int) -> None:
        c = self.canvas
        if c.editing is not None:
            c.finish_edit(keep=True)
        if not c.states.count("pending") and self.cur is not None and \
                self.saved[self.cur].get("source") != "checked" and not c.loading:
            self._dirty = True                           # every exit decided (or none): saved as checked
        row = self.list.currentRow() + d
        if 0 <= row < len(self.keys):
            self.list.setCurrentRow(row)
        else:
            self._save()
            self._fill_list()
            self._refresh_info()

    def confirm_next(self) -> None:
        """Accept every pending exit, save as checked, next camera."""
        self.accept_all()
        self.step(1)

    def _edited(self) -> None:
        c = self.canvas
        while len(self.info) < len(c.polys):              # an exit drawn here: decided by drawing it
            self.info.append({"drawn": True})
        self._dirty = True
        self._refresh_info()

    def _canvas_selected(self, i: int) -> None:
        self.exit_list.blockSignals(True)
        self.exit_list.setCurrentRow(i)
        self.exit_list.blockSignals(False)

    def _list_selected(self, row: int) -> None:
        self.canvas.select(row if row >= 0 else None)

    def _next_pending(self, had_pending: bool = False) -> None:
        """Select the next pending exit; when a decision just settled the camera's last one, save it and open the
        next camera."""
        c = self.canvas
        pend = [i for i, st in enumerate(c.states) if st == "pending"]
        if had_pending and not pend:
            self.step(1)
            return
        c.select(pend[0] if pend else None)
        self._refresh_info()

    def accept_exit(self) -> None:
        c = self.canvas
        if c.sel is None or c.states[c.sel] != "pending":
            return
        c.finish_edit(keep=True)
        self._snapshot()
        c.states[c.sel] = "ok"
        self._dirty = True
        self._next_pending(had_pending=True)

    def accept_all(self) -> None:
        c = self.canvas
        if "pending" not in c.states:
            return
        c.finish_edit(keep=True)
        self._snapshot()
        c.states = ["ok"] * len(c.states)
        self._dirty = True
        self._next_pending(had_pending=True)

    def reject_exit(self) -> None:
        c = self.canvas
        i = c.sel
        if i is None or not 0 <= i < len(c.polys):
            return
        self._snapshot()
        c.finish_edit(keep=True)
        was_pending = c.states[i] == "pending"
        del c.polys[i], c.states[i], c.labels[i]
        if i < len(self.info):
            del self.info[i]
        c.sel = None
        self._dirty = True
        c.update()
        self._next_pending(had_pending=was_pending)

    def _menu(self, pos, i) -> None:
        c = self.canvas
        menu = QMenu(self)
        if i is not None:
            pend = c.states[i] == "pending"
            a_acc = menu.addAction("✔ Accept exit (A)")
            a_acc.setEnabled(pend)
            a_rej = menu.addAction("✖ Reject exit (R)")
            menu.addSeparator()
            a_edit = menu.addAction("Edit corners (E)")
            a_grow = menu.addAction("Grow 15%")
            a_shrink = menu.addAction("Shrink 15%")
            menu.addSeparator()
        a_add = menu.addAction("Add exit here...")
        a_all = menu.addAction("✔ Accept all on this camera (Shift+A)")
        a_all.setEnabled("pending" in c.states)
        act = menu.exec_(pos)
        if act is None:
            return
        if act == a_add:
            c.start_draw()
            if i is None:                                # start the outline where the menu was opened
                wp = c.mapFromGlobal(pos)
                c.drawing.append(c.to_img(wp.x(), wp.y()))
        elif act == a_all:
            self.accept_all()
        elif i is not None:
            if act == a_acc:
                self.accept_exit()
            elif act == a_rej:
                self.reject_exit()
            elif act == a_edit:
                c.start_edit(i)
            elif act in (a_grow, a_shrink):
                c.scale_exit(i, 1.15 if act == a_grow else 1 / 1.15)

    def keyPressEvent(self, ev):
        c, k, mods = self.canvas, ev.key(), ev.modifiers()
        busy = c.draw_mode or c.editing is not None
        if k in (Qt.Key_Return, Qt.Key_Enter):
            if c.draw_mode:
                c.close_draw()
            elif c.editing is not None:
                c.finish_edit(keep=True)
            else:
                self.step(1)
        elif k == Qt.Key_Escape:
            if c.draw_mode:
                c.cancel_draw()
            elif c.editing is not None:
                c.finish_edit(keep=False)
            else:
                c.select(None)
        elif k == Qt.Key_Backspace and c.draw_mode and c.drawing:
            c.drawing.pop()
            c.update()
        elif k == Qt.Key_Z and mods & Qt.ControlModifier:
            self.undo()
        elif k == Qt.Key_Space and not c.draw_mode:
            self.step(-1 if mods & Qt.ShiftModifier else 1)
        elif k == Qt.Key_A and not c.draw_mode:
            self.accept_all() if mods & Qt.ShiftModifier else self.accept_exit()
        elif k in (Qt.Key_R, Qt.Key_D, Qt.Key_Delete) and not c.draw_mode:
            self.reject_exit()
        elif k == Qt.Key_E and not c.draw_mode:
            if c.editing is None:
                c.start_edit()
            else:
                c.finish_edit(keep=True)
        elif k == Qt.Key_N and not busy:
            self.step(1)
        elif k == Qt.Key_B and not busy:
            self.step(-1)
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            c.zoom_by(1.2)
        elif k == Qt.Key_Minus:
            c.zoom_by(1 / 1.2)
        elif k == Qt.Key_0:
            c.fit()
        else:
            super().keyPressEvent(ev)

    def closeEvent(self, ev):
        self.canvas.finish_edit(keep=True)
        self._save()
        super().closeEvent(ev)
