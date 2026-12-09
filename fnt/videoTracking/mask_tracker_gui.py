"""FNT Mask Tracker (MTT).

Unified GUI for instance segmentation annotation and Mask R-CNN training.
Two tabs:
  - Annotator: load videos, extract frames, annotate with manual/AI masks
  - Training: augment dataset and train a torchvision Mask R-CNN

All code written from scratch for FieldNeuroToolbox.
"""
from __future__ import annotations

import bisect
import concurrent.futures
import copy
import json
import math
import os
import random
import re
import shutil
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar, QMessageBox,
    QGroupBox, QSpinBox, QComboBox, QDialog, QGridLayout, QAction, QMenuBar,
    QListWidget, QListWidgetItem, QSizePolicy, QScrollArea,
    QTreeWidget, QTreeWidgetItem, QHeaderView,
    QInputDialog, QStatusBar, QFrame, QMenu, QTabWidget, QTabBar,
    QDoubleSpinBox, QDialogButtonBox, QLineEdit, QCheckBox, QSlider,
    QTextEdit, QSplitter, QToolTip, QAbstractSpinBox, QAbstractSlider,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPointF, QRectF, QTimer, QSettings
from PyQt5.QtGui import (
    QIcon, QImage, QPixmap, QFont, QFontMetrics, QColor, QPainter, QPen, QBrush,
    QPolygonF, QWheelEvent, QMouseEvent, QKeyEvent, QPainterPath,
)

from .ethogram import BEHAVIOR_COLORS

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

DARK_STYLESHEET = """
    QMainWindow, QWidget { background-color: #2b2b2b; color: #cccccc; }
    QMenuBar { background-color: #2b2b2b; color: #cccccc; }
    QMenuBar::item:selected { background-color: #3c3c3c; }
    QMenu { background-color: #2b2b2b; color: #cccccc; border: 1px solid #555555; }
    QMenu::item:selected { background-color: #2979ff; }
    QGroupBox { border: 1px solid #555555; border-radius: 4px;
                margin-top: 8px; padding-top: 14px; font-weight: bold; }
    QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
    QPushButton { background-color: #3c3c3c; border: 1px solid #555555;
                  border-radius: 3px; padding: 5px 10px; color: #cccccc; }
    QPushButton:hover { background-color: #4a4a4a; }
    QPushButton:pressed { background-color: #555555; }
    QPushButton:disabled { color: #666666; background-color: #333333; }
    QPushButton:checked { background-color: #2979ff; color: white; }
    QListWidget { background-color: #1e1e1e; border: 1px solid #444444;
                  color: #cccccc; }
    QListWidget::item:selected { background-color: #2979ff; color: white; }
    QTreeWidget { background-color: #1e1e1e; border: 1px solid #444444;
                  color: #cccccc; }
    QTreeWidget::item:selected { background-color: #2979ff; color: white; }
    QHeaderView::section { background-color: #333333; color: #cccccc;
                           border: 1px solid #444444; padding: 2px 6px; }
    QComboBox { background-color: #3c3c3c; border: 1px solid #555555;
                border-radius: 3px; padding: 3px 6px; color: #cccccc; }
    QComboBox QAbstractItemView { background-color: #3c3c3c; color: #cccccc;
                                   selection-background-color: #2979ff; }
    QSpinBox, QDoubleSpinBox { background-color: #3c3c3c; border: 1px solid #555555;
                                border-radius: 3px; padding: 2px; color: #cccccc; }
    QProgressBar { border: 1px solid #555555; border-radius: 3px;
                   text-align: center; background-color: #1e1e1e; color: #cccccc; }
    QProgressBar::chunk { background-color: #2979ff; border-radius: 3px; }
    QScrollArea { border: none; }
    QTabWidget::pane { border: 1px solid #555555; }
    QTabBar::tab { background-color: #3c3c3c; color: #cccccc; padding: 6px 16px;
                   border: 1px solid #555555; border-bottom: none; border-radius: 3px 3px 0 0; }
    QTabBar::tab:selected { background-color: #2b2b2b; color: white; }
    QTabBar::tab:hover { background-color: #4a4a4a; }
    QScrollBar:vertical {
        background-color: #1e1e1e; width: 12px;
        border: 1px solid #3f3f3f; border-radius: 3px;
    }
    QScrollBar::handle:vertical {
        background-color: #0078d4; border-radius: 2px; min-height: 20px; margin: 1px;
    }
    QScrollBar::handle:vertical:hover { background-color: #106ebe; }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background-color: #1e1e1e; }
    QScrollBar:horizontal {
        background-color: #1e1e1e; height: 14px;
        border: 1px solid #3f3f3f; border-radius: 3px;
    }
    QScrollBar::handle:horizontal {
        background-color: #0078d4; border-radius: 2px; min-width: 20px; margin: 1px;
    }
    QScrollBar::handle:horizontal:hover { background-color: #106ebe; }
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background-color: #1e1e1e; }
    QStatusBar { background-color: #252525; color: #999999; }
    QLabel { color: #cccccc; }
    QToolTip { background-color: #1e1e1e; color: #dddddd;
               border: 1px solid #2979ff; border-radius: 3px; padding: 4px 6px; }
"""

CLASS_COLORS = [
    (0, 120, 255),   # blue
    (255, 80, 0),    # orange
    (0, 200, 80),    # green
    (200, 0, 200),   # purple
    (255, 200, 0),   # yellow
    (0, 200, 200),   # cyan
    (255, 100, 100), # red
    (100, 255, 200), # mint
]


def _class_color(index: int) -> Tuple[int, int, int]:
    return CLASS_COLORS[index % len(CLASS_COLORS)]


def _tipped_label(text: str, tooltip: str) -> QLabel:
    """Row label carrying the same tooltip as the control beside it.

    Users hover the label as often as the widget, so both need the hint.
    """
    lbl = QLabel(text)
    lbl.setToolTip(tooltip)
    return lbl


BEHAVIOR_PRESETS = {
    "Rodent Solo": [
        "locomotion", "idle", "rearing", "self-grooming",
    ],
    "Rodent Social": [
        "locomotion", "idle", "rearing", "self-grooming",
        "huddle", "attack", "flee",
    ],
}


# ======================================================================
# Annotation data structures
# ======================================================================
class PathLabel(QLabel):
    """A word-wrapping label that can also break inside paths.

    A plain wrapping QLabel cannot break a path (no spaces), so its minimum
    width is the whole path: one long project folder widened the Mask tab's
    content to ~620 px inside a ~360 px panel on Windows and clipped every row.
    A zero-width space after each separator gives the layout break points;
    text() still returns what was set.
    """

    _BREAK_AFTER = ("\\", "/", "_", "-", ".")

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._raw = ""
        self.setWordWrap(True)
        self.setText(text)

    def setText(self, text: str):
        self._raw = text or ""
        shown = self._raw
        for ch in self._BREAK_AFTER:
            shown = shown.replace(ch, ch + "​")
        super().setText(shown)

    def text(self) -> str:
        return self._raw


class AnnotationObject:
    def __init__(self, points: List[Tuple[float, float]], category: str,
                 ann_id: int = -1, is_ai: bool = False, inferred: bool = False,
                 score: Optional[float] = None, rejected: bool = False):
        self.points = list(points)
        # Other pieces of the same mask (a tail coming out past another mouse):
        # drawn with it; ``points`` stays the largest piece (vertices, label).
        self.extra: List[List[Tuple[float, float]]] = []
        self.category = category
        self.ann_id = ann_id
        self.is_ai = is_ai
        self.inferred = inferred
        self.score = score              # the model's confidence in this one mask
        self.rejected = rejected        # a prediction the reviewer rejected (kept as a record)
        self._anchor_key = None
        self._anchor: Optional[Tuple[float, float]] = None

    def label_anchor(self) -> Tuple[float, float]:
        """Where the label and its dot go: the point inside the mask farthest
        from its edge (the middle of a mouse's back). The mean of the outline's
        vertices, used before, was pulled along the tail, whose long thin
        outline holds many of them."""
        key = hash(tuple(map(tuple, self.points)))
        if key == self._anchor_key and self._anchor is not None:
            return self._anchor
        pts = np.asarray(self.points, dtype=np.float64)
        x0, y0 = np.floor(pts.min(axis=0)) - 1
        x1, y1 = np.ceil(pts.max(axis=0)) + 2
        m = np.zeros((int(y1 - y0), int(x1 - x0)), np.uint8)
        cv2.fillPoly(m, [np.round(pts - (x0, y0)).astype(np.int32)], 1)
        if m.any():
            d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
            iy, ix = np.unravel_index(int(np.argmax(d)), d.shape)
            self._anchor = (float(ix + x0), float(iy + y0))
        else:
            self._anchor = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
        self._anchor_key = key
        return self._anchor


# ======================================================================
# Category selector dialog (replaces QInputDialog dropdown)
# ======================================================================
PICKER_KEYS = "1234567890QWERTYUIOP"


class ClassPickerDialog(QDialog):
    """A keypad for the class of the mask just accepted (projects with several classes).

    One button per class with its key (1-9, 0, then Q-P); a key or a click picks, Enter
    keeps the highlighted class (the active one), Esc goes back to the pending mask."""

    def __init__(self, categories: List[str], current: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Class")
        self.categories = list(categories)[:len(PICKER_KEYS)]
        self.selected: Optional[str] = None
        self._default = current if current in self.categories else (self.categories[0] if self.categories else None)
        self.setStyleSheet(
            "QDialog { background-color: #2b2b2b; color: #cccccc; }"
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555; text-align: left; "
            "border-radius: 3px; padding: 6px 10px; color: #dddddd; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
            "QPushButton:default { border: 2px solid #2979ff; }")
        grid = QGridLayout(self)
        prompt = QLabel("Class? Key or click; Enter keeps the highlighted one.")
        prompt.setWordWrap(True)
        grid.addWidget(prompt, 0, 0, 1, 2)
        for i, cat in enumerate(self.categories):
            btn = QPushButton(f"{PICKER_KEYS[i]}   {cat}")
            btn.setAutoDefault(False)
            if cat == self._default:
                btn.setDefault(True)
            btn.clicked.connect(lambda _c, c=cat: self._pick(c))
            grid.addWidget(btn, 1 + i // 2, i % 2)

    def _pick(self, cat: str):
        self.selected = cat
        self.accept()

    def keyPressEvent(self, e):
        text = e.text().upper()
        if text and text in PICKER_KEYS[:len(self.categories)]:
            self._pick(self.categories[PICKER_KEYS.index(text)])
        elif e.key() in (Qt.Key_Return, Qt.Key_Enter) and self._default:
            self._pick(self._default)
        else:
            super().keyPressEvent(e)


class CategorySelectDialog(QDialog):
    """List-based category selector with the last-used category pre-selected."""

    def __init__(self, categories: List[str], last_used: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Assign Category")
        self.setMinimumWidth(260)
        self.setStyleSheet(
            "QDialog { background-color: #2b2b2b; color: #cccccc; }"
            "QListWidget { background-color: #1e1e1e; border: 1px solid #444; color: #cccccc; }"
            "QListWidget::item { padding: 4px 8px; }"
            "QListWidget::item:selected { background-color: #2979ff; color: white; }"
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 5px 14px; color: #cccccc; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
        )
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select category for this annotation:"))

        self.cat_list = QListWidget()
        for cat in categories:
            self.cat_list.addItem(cat)
        self.cat_list.itemDoubleClicked.connect(self.accept)
        layout.addWidget(self.cat_list)

        btn_row = QHBoxLayout()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)
        self.btn_ok = QPushButton("OK")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_ok)
        layout.addLayout(btn_row)

        # Pre-select last used category
        sel_row = 0
        if last_used:
            for i in range(self.cat_list.count()):
                if self.cat_list.item(i).text() == last_used:
                    sel_row = i
                    break
        if self.cat_list.count() > 0:
            self.cat_list.setCurrentRow(sel_row)
            self.cat_list.setFocus()

    def selected_category(self) -> Optional[str]:
        item = self.cat_list.currentItem()
        return item.text() if item else None


# ======================================================================
# Edit Object Classes dialog
# ======================================================================
class EditClassesDialog(QDialog):
    def __init__(self, categories: List[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Object Classes")
        self.setMinimumWidth(300)
        self.setStyleSheet(
            "QDialog { background-color: #2b2b2b; color: #cccccc; }"
            "QListWidget { background-color: #1e1e1e; border: 1px solid #444; color: #cccccc; }"
            "QListWidget::item:selected { background-color: #2979ff; color: white; }"
            "QLineEdit { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 4px; color: #cccccc; }"
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 5px 10px; color: #cccccc; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
        )
        layout = QVBoxLayout(self)

        self.class_list = QListWidget()
        for cat in categories:
            self.class_list.addItem(cat)
        layout.addWidget(self.class_list)

        add_row = QHBoxLayout()
        self.txt_new = QLineEdit()
        self.txt_new.setPlaceholderText("New class name...")
        self.txt_new.returnPressed.connect(self._add_class)
        add_row.addWidget(self.txt_new, 1)
        btn_add = QPushButton("Add")
        btn_add.clicked.connect(self._add_class)
        add_row.addWidget(btn_add)
        layout.addLayout(add_row)

        btn_remove = QPushButton("Remove Selected")
        btn_remove.clicked.connect(self._remove_class)
        layout.addWidget(btn_remove)

        btn_close = QPushButton("Done")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

        self._removed: List[str] = []

    def _add_class(self):
        name = self.txt_new.text().strip()
        if not name:
            return
        for i in range(self.class_list.count()):
            if self.class_list.item(i).text() == name:
                return
        self.class_list.addItem(name)
        self.txt_new.clear()

    def _remove_class(self):
        row = self.class_list.currentRow()
        if row < 0:
            return
        name = self.class_list.item(row).text()
        self._removed.append(name)
        self.class_list.takeItem(row)

    def get_categories(self) -> List[str]:
        return [self.class_list.item(i).text() for i in range(self.class_list.count())]

    def get_removed(self) -> List[str]:
        return list(self._removed)


# ======================================================================
# Preview widget with zoom, pan, polygon drawing, point dragging
# ======================================================================
class AnnotationPreviewWidget(QWidget):
    annotation_accepted = pyqtSignal()
    ai_prediction_requested = pyqtSignal()
    zoom_changed = pyqtSignal(float)
    mode_changed = pyqtSignal(str)
    advance_frame_requested = pyqtSignal()
    # Space: +1 = next tick on the source-video timeline, -1 = previous.
    timeline_advance_requested = pyqtSignal(int)
    annotation_edited = pyqtSignal(int)
    delete_annotation_requested = pyqtSignal(int)
    approve_annotation_requested = pyqtSignal(int)
    edit_mode_blocked = pyqtSignal()
    edit_cancelled = pyqtSignal()
    category_hotkey = pyqtSignal(int)          # 0-based class index (keys 1-9, 0 = 10th)
    empty_frame_requested = pyqtSignal()       # mark / unmark the frame empty (button)
    queue_step_requested = pyqtSignal(int)     # N / B: next / back in the queue
    sam_toggle_requested = pyqtSignal()        # M: SAM labeling on / off (as in MAD)
    e_key_requested = pyqtSignal()             # E: empty frame (queue) / extract (video)
    sam_pending_changed = pyqtSignal()         # SAM pending objects changed (U, right-click)
    skip_requested = pyqtSignal()              # S: leave this frame, go to the next to label
    tool_requested = pyqtSignal(str)           # P / X: Paint / Eraser on or off
    brush_radius_changed = pyqtSignal(int)     # wheel in Paint / Eraser
    edit_as_pending_requested = pyqtSignal(int)  # menu: edit a saved mask as a pending object
    review_requested = pyqtSignal(str)         # A / R / Shift+A: accept, reject, accept_all
    prediction_selected = pyqtSignal()         # a click picked the prediction to review
    replace_prediction_requested = pyqtSignal(int)  # SAM click on a prediction: drop it
    masks_view_changed = pyqtSignal(bool)      # V: masks shown / hidden
    flat_toggle_requested = pyqtSignal()       # F: flat-field correction shown / raw frame
    auto_levels_requested = pyqtSignal()       # L: auto brightness / contrast on / off
    edit_cancelled_restore = pyqtSignal(object)  # Esc on an Edit Mask: the saved masks to put back
    reassign_annotation_requested = pyqtSignal(int, str)  # obj_idx, new class

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        # Set by the window: asked before Enter saves pending masks (the class keypad);
        # False keeps them pending. And whether the tool stays on after a save.
        self.before_finish = None
        self.keep_tool_after_save = False
        self.setMouseTracking(True)

        self._image_rgb: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._img_w = 0
        self._img_h = 0
        # The project's region of interest (mtt_roi.ROI): what the model will
        # not see is shaded, with the masks (V hides both).
        self.roi = None

        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._panning = False
        self._pan_start = None
        self.busy_text: Optional[str] = None     # set_busy(): overlay + clicks ignored
        self._ai_click_start = None

        self.drawing_mode = "navigate"
        self._drawing_active = False
        self._current_points: List[Tuple[float, float]] = []
        self._drawing_accepted = False

        self._ai_positive_points: List[Tuple[int, int]] = []
        self._ai_negative_points: List[Tuple[int, int]] = []
        self._ai_mask: Optional[np.ndarray] = None
        self._ai_mask_contour_pts: List[Tuple[float, float]] = []
        self._ai_score: float = 0.0
        # SAM objects: one pending object per mouse. A click on or near a
        # pending object refines it (a foot or tail SAM left out), as in MAD;
        # a click elsewhere starts a new one, and Shift+click always does (a
        # mouse touching another). Right-click inside an object excludes that
        # spot from it. Each object is predicted from its own points, so
        # touching mice stay apart, and Enter saves every object as its own
        # mask. Paint and Eraser edit the pending objects directly.
        self._ai_objects: List[Dict] = []
        self._ai_queue: List[int] = []                 # object ids waiting for SAM
        self._ai_history: List[Tuple] = []             # undo stack (U)
        self._ai_next_id = 1
        # The pending object being edited: the Eraser erases from it alone (two
        # mice side by side: a stroke along their shared edge ate into both).
        self._focus_id: Optional[int] = None
        self.brush_radius = 8                          # image px
        self._painting = False
        self._paint_erasing = False                    # this stroke erases
        self._paint_last: Optional[Tuple[int, int]] = None
        self._paint_target: Optional[int] = None
        self._stroke_snapshot: Optional[Dict] = None
        self._cursor_widget_pos: Optional[Tuple[int, int]] = None

        self.annotation_keys_enabled = True

        self._drag_obj_idx: Optional[int] = None
        self._drag_pt_idx: Optional[int] = None
        self._dragging_point = False

        self._editing_obj_idx: Optional[int] = None

        # Kept in sync by the window; used for the Change Class context menu.
        self.available_categories: List[str] = []

        self.annotations: List[AnnotationObject] = []
        # The model's mask under review (A / R act on it); None = the first.
        self.review_idx: Optional[int] = None
        # V: the masks drawn over the frame, or the bare frame (as MAD's
        # Spec + Mask / Spec only). Clicks still work while they are hidden.
        self.show_masks = True

        self._pending_annotation: Optional[List[Tuple[float, float]]] = None
        self._pending_is_ai = False

    def set_frame(self, image_rgb: np.ndarray, reset_view: bool = False):
        h, w = image_rgb.shape[:2]
        self._image_rgb = image_rgb
        self._img_w, self._img_h = w, h
        bytes_per_line = 3 * w
        qimg = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimg)
        if reset_view or self._zoom == 1.0:
            self._reset_view()
        self.update()

    def clear(self):
        self._pixmap = None
        self._image_rgb = None
        self._clear_drawing()
        self.annotations.clear()
        self.update()

    def cancel_pending(self):
        """Esc / Clear: drop the pending objects. A mask brought back with Edit
        Mask goes back saved, as in MAD: what the Eraser removed stays removed,
        pixels painted on (a proposal until Enter) are dropped. The window puts
        it back from (stored annotation, pixels erased)."""
        restore = [(o["origin"], o["erase"]) for o in self._ai_objects if o.get("origin")]
        self._clear_drawing()
        self.update()
        if restore:
            self.edit_cancelled_restore.emit(restore)

    def _clear_drawing(self):
        self._drawing_active = False
        self._drawing_accepted = False
        self._current_points.clear()
        self._ai_positive_points.clear()
        self._ai_negative_points.clear()
        self._ai_mask = None
        self._ai_mask_contour_pts.clear()
        self._ai_score = 0.0
        self._ai_objects.clear()
        self._ai_queue.clear()
        self._ai_history.clear()
        self._focus_id = None
        self._painting = False
        self._stroke_snapshot = None
        self._editing_obj_idx = None
        self._pending_annotation = None
        self.update()

    # -- SAM / paint pending objects -------------------------------------
    #: Objects smaller than this (px) are not saved on Enter.
    MIN_OBJECT_PX = 30
    #: Pending-object outline colours, one per object in turn.
    _OBJECT_COLORS = [(255, 220, 50), (80, 200, 255), (255, 120, 200), (120, 255, 120),
                      (255, 160, 60), (190, 140, 255)]
    #: Drawing modes that work on pending objects (Enter saves them).
    OBJECT_TOOLS = ("ai", "paint", "erase")

    def _object(self, obj_id: int) -> Optional[Dict]:
        return next((o for o in self._ai_objects if o["id"] == obj_id), None)

    def _new_object(self) -> Dict:
        obj = {"id": self._ai_next_id, "pos": [], "neg": [], "sam": None, "score": None,
               "add": None, "erase": None, "mask": None, "outline": [], "version": 0}
        self._ai_next_id += 1
        self._ai_objects.append(obj)
        self._focus_id = obj["id"]
        return obj

    def focus_object(self) -> Optional[Dict]:
        """The pending object being edited (the newest one touched), or None."""
        obj = self._object(self._focus_id) if self._focus_id is not None else None
        if obj is None and self._ai_objects:
            obj = self._ai_objects[-1]
            self._focus_id = obj["id"]
        return obj

    def object_at(self, ix: float, iy: float) -> Optional[Dict]:
        """The pending object whose mask covers image point (ix, iy), newest first."""
        x, y = int(ix), int(iy)
        for o in reversed(self._ai_objects):
            m = o["mask"]
            if m is not None and 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x]:
                return o
        return None

    def _near_px(self) -> int:
        """A click this close (image px) to a pending object refines it: 2% of
        the longer image side (38 px at 1920), at least 6."""
        return max(6, int(round(0.02 * max(self._img_w, self._img_h))))

    def object_near(self, ix: float, iy: float) -> Optional[Dict]:
        """The pending object under image point (ix, iy), else the nearest one
        within :meth:`_near_px`, else None."""
        hit = self.object_at(ix, iy)
        if hit is not None:
            return hit
        x, y, r = int(ix), int(iy), self._near_px()
        best, best_d = None, None
        for o in self._ai_objects:
            m = o["mask"]
            if m is None:
                continue
            y0, x0 = max(0, y - r), max(0, x - r)
            ys, xs = np.nonzero(m[y0:y + r + 1, x0:x + r + 1])
            if ys.size == 0:
                continue
            d = float(np.min(np.hypot(ys + y0 - y, xs + x0 - x)))
            if d <= r and (best_d is None or d < best_d):
                best, best_d = o, d
        return best

    def _queue(self, obj: Dict):
        obj["version"] += 1
        if obj["pos"] and obj["id"] not in self._ai_queue:
            self._ai_queue.append(obj["id"])

    def _combine(self, obj: Dict):
        """Object mask = SAM mask, plus painted pixels, minus erased pixels."""
        m = np.zeros((self._img_h, self._img_w), bool)
        if obj["sam"] is not None:
            m |= obj["sam"]
        if obj["add"] is not None:
            m |= obj["add"]
        if obj["erase"] is not None:
            m &= ~obj["erase"]
        obj["mask"] = m if m.any() else None
        pieces = self._mask_pieces(m) if obj["mask"] is not None else []
        obj["outline"] = pieces[0] if pieces else []
        obj["extra"] = pieces[1:]

    def add_sam_click(self, ix: float, iy: float, positive: bool = True,
                      new_object: bool = False) -> Optional[int]:
        """A SAM click at image point (ix, iy). Positive: refine the pending
        object it lands on or near, else (or with ``new_object``) start a new
        one. Negative: exclude the spot from the object it lands in (ignored
        elsewhere). Returns the object id, or None."""
        self._show_masks_for_labeling()
        pt = (int(ix), int(iy))
        if new_object:
            target = None
        else:
            target = self.object_near(ix, iy) if positive else self.object_at(ix, iy)
        if not positive:
            if target is None:
                return None
            target["neg"].append(pt)
            self._ai_history.append(("neg", target["id"]))
        elif target is None:
            target = self._new_object()
            target["pos"].append(pt)
            self._ai_history.append(("new", target["id"]))
        else:
            target["pos"].append(pt)
            self._ai_history.append(("pos", target["id"]))
        self._focus_id = target["id"]
        self._drawing_active = True
        self._queue(target)
        self.update()
        return target["id"]

    def has_ai_jobs(self) -> bool:
        return bool(self._ai_queue)

    def next_ai_job(self):
        """(object id, version, positive points, negative points) of the next
        object to predict, taken off the queue; None if nothing waits."""
        while self._ai_queue:
            obj = self._object(self._ai_queue.pop(0))
            if obj is not None and obj["pos"]:
                return obj["id"], obj["version"], list(obj["pos"]), list(obj["neg"])
        return None

    #: A refined mask may grow to at most this many times the object's last
    #: SAM mask (a click on a blurry tail scored the whole dish highest).
    MAX_GROWTH = 2.5

    def choose_candidate(self, obj: Dict, cands: np.ndarray,
                         scores: Optional[np.ndarray] = None) -> int:
        """Index of the SAM candidate mask to use for ``obj``: the best-scoring
        one that covers all of its clicks, none of its excluded spots, and no
        more than MAX_GROWTH times its last mask; each rule is dropped in turn
        (size, then the clicks, then the exclusions) when no candidate passes.
        SAM's own top score was both overlapping mice after one was excluded."""
        h, w = cands.shape[1:]
        sc = np.zeros(len(cands)) if scores is None else np.asarray(scores, float)
        order = [int(i) for i in np.argsort(-sc, kind="stable")]
        prev = None if obj["sam"] is None else int(obj["sam"].sum())

        def hits(m, pts):
            return [bool(m[y, x]) for x, y in pts if 0 <= y < h and 0 <= x < w]

        def no_neg(m):
            return not any(hits(m, obj["neg"]))

        def all_pos(m):
            return all(hits(m, obj["pos"]))

        def small(m):
            return prev is None or int(m.sum()) <= self.MAX_GROWTH * prev

        for rule in (lambda m: no_neg(m) and all_pos(m) and small(m),
                     lambda m: no_neg(m) and all_pos(m),
                     no_neg):
            ok = [i for i in order if rule(cands[i])]
            if ok:
                return ok[0]
        return order[0]

    def set_object_mask(self, obj_id: int, version: int, mask: np.ndarray,
                        scores: Optional[np.ndarray] = None) -> bool:
        """Store SAM's prediction for an object: ``mask`` is one mask or SAM's
        candidates (with ``scores``), chosen by :meth:`choose_candidate`; the
        components holding one of its positive points (else the largest) are
        kept, holes filled. Ignored if the object is gone or its points
        changed meanwhile (a newer prediction is queued)."""
        obj = self._object(obj_id)
        if obj is None or obj["version"] != version:
            return False
        cands = np.asarray(mask)
        if cands.ndim == 2:
            cands = cands[None]
        cands = cands > 0
        if cands.shape[1:] != (self._img_h, self._img_w):
            return False
        i = self.choose_candidate(obj, cands, scores)
        m = cands[i]
        obj["score"] = None if scores is None else float(np.asarray(scores)[i])
        if m.any():
            n, lbl = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
            keep = {int(lbl[y, x]) for x, y in obj["pos"]
                    if 0 <= y < lbl.shape[0] and 0 <= x < lbl.shape[1] and lbl[y, x] > 0}
            if not keep:
                keep = {int(np.argmax(np.bincount(lbl.ravel())[1:])) + 1}
            m = np.isin(lbl, list(keep))
            # A mouse has no holes; fill them (SAM's lower-scored candidates
            # can be speckled).
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
            filled = np.zeros(m.shape, np.uint8)
            cv2.drawContours(filled, cs, -1, 1, thickness=-1)
            m = filled > 0
        obj["sam"] = m
        self._combine(obj)
        self.update()
        return True

    def add_pending_mask(self, mask: np.ndarray, origin: Optional[Dict] = None) -> Optional[int]:
        """A finished mask brought back as a pending object (edit it with SAM,
        Paint or Eraser; Enter saves it again). ``origin`` is the stored
        annotation it came from: Esc puts that back unchanged."""
        m = np.asarray(mask) > 0
        if m.shape != (self._img_h, self._img_w) or not m.any():
            return None
        obj = self._new_object()
        obj["origin"] = origin
        obj["add"] = m.copy()
        self._combine(obj)
        self._ai_history.append(("new", obj["id"]))
        self._drawing_active = True
        self.update()
        return obj["id"]

    def has_ai_pending(self) -> bool:
        return any(o["mask"] is not None for o in self._ai_objects)

    def pending_components(self) -> List[np.ndarray]:
        """The masks Enter saves: one per pending object (big enough)."""
        return [o["mask"] for o in self._ai_objects
                if o["mask"] is not None and int(o["mask"].sum()) >= self.MIN_OBJECT_PX]

    def undo_ai_click(self) -> bool:
        """U: undo the last SAM click or paint / erase stroke."""
        if not self._ai_history:
            return False
        entry = self._ai_history.pop()
        kind = entry[0]
        if kind == "stroke":
            created, snap = entry[1], entry[2]
            for oid, (add, erase) in snap.items():
                obj = self._object(oid)
                if obj is not None:
                    obj["add"], obj["erase"] = add, erase
                    self._combine(obj)
            for oid in created:
                obj = self._object(oid)
                if obj is not None:
                    self._ai_objects.remove(obj)
        else:
            obj = self._object(entry[1])
            if obj is not None:
                if kind == "new":
                    self._ai_objects.remove(obj)
                    if obj["id"] in self._ai_queue:
                        self._ai_queue.remove(obj["id"])
                else:
                    (obj["pos"] if kind == "pos" else obj["neg"]).pop()
                    if obj["pos"]:
                        self._queue(obj)
                    else:
                        obj["sam"] = None
                        self._combine(obj)
        if not self._ai_objects:
            self._drawing_active = False
        self.update()
        return True

    def drop_object_at(self, ix: float, iy: float) -> bool:
        """Shift+right-click: remove the pending object under (ix, iy)."""
        obj = self.object_at(ix, iy)
        if obj is None:
            return False
        self._ai_objects.remove(obj)
        if obj["id"] in self._ai_queue:
            self._ai_queue.remove(obj["id"])
        self._ai_history = [h for h in self._ai_history
                            if not (h[0] != "stroke" and h[1] == obj["id"])]
        if not self._ai_objects:
            self._drawing_active = False
        self.update()
        return True

    # paint / erase strokes
    def _disc(self, cx: int, cy: int) -> Tuple[slice, slice, np.ndarray]:
        r = max(1, int(self.brush_radius))
        y0, y1 = max(0, cy - r), min(self._img_h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(self._img_w, cx + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        return slice(y0, y1), slice(x0, x1), (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r

    def _snap(self, obj: Dict):
        if self._stroke_snapshot is not None and obj["id"] not in self._stroke_snapshot["snap"]:
            self._stroke_snapshot["snap"][obj["id"]] = (
                None if obj["add"] is None else obj["add"].copy(),
                None if obj["erase"] is None else obj["erase"].copy())

    def _stamp(self, cx: int, cy: int, combine: bool = True):
        """One brush disc at image point (cx, cy) into the target object's
        layers. ``combine`` False leaves the object's mask and outline to the
        caller (a stroke recomputes them once per mouse move, not per disc:
        per disc, a fast stroke fell behind the mouse and ran on after it)."""
        ys, xs, disc = self._disc(cx, cy)
        if disc.size == 0:
            return
        if self._paint_erasing:
            for obj in [self._object(self._paint_target)] if self._paint_target is not None else []:
                if obj is None or obj["mask"] is None or not (obj["mask"][ys, xs] & disc).any():
                    continue
                self._snap(obj)
                if obj["erase"] is None:
                    obj["erase"] = np.zeros((self._img_h, self._img_w), bool)
                obj["erase"][ys, xs] |= disc
                if obj["add"] is not None:
                    obj["add"][ys, xs] &= ~disc
                if combine:
                    self._combine(obj)
        else:
            obj = self._object(self._paint_target)
            if obj is None:
                return
            self._snap(obj)
            if obj["add"] is None:
                obj["add"] = np.zeros((self._img_h, self._img_w), bool)
            obj["add"][ys, xs] |= disc
            if obj["erase"] is not None:
                obj["erase"][ys, xs] &= ~disc
            if combine:
                self._combine(obj)

    def _stamp_line(self, p0: Tuple[int, int], p1: Tuple[int, int]):
        steps = max(1, int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) / max(1, self.brush_radius / 2)))
        for i in range(1, steps + 1):
            t = i / steps
            self._stamp(int(round(p0[0] + (p1[0] - p0[0]) * t)),
                        int(round(p0[1] + (p1[1] - p0[1]) * t)), combine=False)
        obj = self._object(self._paint_target) if self._paint_target is not None else None
        if obj is not None:
            self._combine(obj)

    def _touches(self, obj: Dict, ix: float, iy: float, r: float) -> bool:
        """Whether ``obj``'s mask has a pixel within ``r`` px of (ix, iy)."""
        m = obj.get("mask")
        if m is None:
            return False
        r = max(1, int(round(r)))
        x, y = int(ix), int(iy)
        y0, y1 = max(0, y - r), min(m.shape[0], y + r + 1)
        x0, x1 = max(0, x - r), min(m.shape[1], x + r + 1)
        if y0 >= y1 or x0 >= x1:
            return False
        yy, xx = np.ogrid[y0:y1, x0:x1]
        return bool((m[y0:y1, x0:x1] & ((yy - y) ** 2 + (xx - x) ** 2 <= r * r)).any())

    def _show_masks_for_labeling(self):
        """Frame Only (V) hides pending masks too: a SAM click or a Paint / Eraser stroke
        brings the masks back, so the mask being made is never invisible."""
        if not self.show_masks:
            self.set_show_masks(True)

    def _begin_stroke(self, ix: float, iy: float, erase: bool, new_object: bool = False,
                      add_piece: bool = False):
        self._show_masks_for_labeling()
        self._painting = True
        self._paint_erasing = erase
        self._stroke_snapshot = {"created": [], "snap": {}}
        if not erase:
            # On a pending object: that one. Touching the object being edited
            # (within the brush, so a stroke started just off its edge extends
            # it rather than starting a new object that then takes the Eraser's
            # focus): that one. Anywhere else, or with Shift: a new object, so
            # an animal next to the one being edited gets its own mask instead
            # of being merged into it. With Ctrl: the object being edited, however
            # far away -- a separate piece of the same animal (a tail on the far
            # side of a plank or of another mouse).
            target = None if new_object else (
                self.focus_object() if add_piece else None) or self.object_at(ix, iy)
            if target is None and not new_object:
                f = self.focus_object()
                if f is not None and self._touches(f, ix, iy, self.brush_radius + 2):
                    target = f
            if target is None:
                target = self._new_object()
                self._stroke_snapshot["created"].append(target["id"])
            self._paint_target = target["id"]
            self._focus_id = target["id"]
        else:
            # The Eraser works on the object being edited; with none, on the one
            # under the brush.
            target = self.focus_object() if self._focus_id is not None else None
            if target is not None and not self._touches(target, ix, iy, self.brush_radius + 2):
                # Off the object being edited: the one under the brush, if any
                # (a Paint stroke beside it may have started a new object)
                target = self.object_at(ix, iy) or target
            if target is None:
                target = self.object_at(ix, iy)
            self._paint_target = target["id"] if target is not None else None
        self._drawing_active = True
        self._paint_last = (int(ix), int(iy))
        self._stamp(*self._paint_last)
        self.update()

    def _end_stroke(self):
        if not self._painting:
            return
        self._painting = False
        snap = self._stroke_snapshot or {"created": [], "snap": {}}
        self._stroke_snapshot = None
        if snap["created"] or snap["snap"]:
            self._ai_history.append(("stroke", snap["created"], snap["snap"]))
        # objects erased away entirely are dropped
        self._ai_objects = [o for o in self._ai_objects if o["mask"] is not None or o["pos"]]
        if not self._ai_objects:
            self._drawing_active = False
        self.update()

    @staticmethod
    def _mask_pieces(mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Every piece's outline, largest first (``_mask_outline`` is the first)."""
        from .mask_tracker_annotator import MASK_SIMPLIFY_EPS
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            approx = cv2.approxPolyDP(c, MASK_SIMPLIFY_EPS, True)
            pts = [(float(q[0][0]), float(q[0][1])) for q in approx]
            if len(pts) >= 3:
                out.append(pts)
        return out

    @staticmethod
    def _mask_outline(mask: np.ndarray) -> List[Tuple[float, float]]:
        from .mask_tracker_annotator import MASK_SIMPLIFY_EPS
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        approx = cv2.approxPolyDP(max(contours, key=cv2.contourArea), MASK_SIMPLIFY_EPS, True)
        return [(float(p[0][0]), float(p[0][1])) for p in approx]

    def _reset_view(self):
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0

    def zoom_by(self, factor: float, at: Optional[Tuple[float, float]] = None) -> None:
        """Zoom by ``factor`` (0.5x-20x of the fitted frame), keeping the
        point ``at`` (widget pixels; default the middle of the view) still."""
        if self._pixmap is None:
            return
        old = self._zoom
        self._zoom = max(0.5, min(20.0, old * factor))
        if self._zoom == old:
            return
        mx, my = at if at is not None else (self.width() / 2, self.height() / 2)
        base = self._base_scale()
        # where the fitted frame's corner sits before panning (see _img_to_widget)
        cx = (self.width() - self._img_w * base) / 2
        cy = (self.height() - self._img_h * base) / 2
        r = self._zoom / old
        self._pan_x = (mx - cx) - (mx - cx - self._pan_x) * r
        self._pan_y = (my - cy) - (my - cy - self._pan_y) * r
        self.zoom_changed.emit(self._zoom)
        self.update()

    def fit_view(self) -> None:
        """The whole frame fitted to the view again (100%)."""
        self._reset_view()
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _base_scale(self) -> float:
        if self._pixmap is None:
            return 1.0
        pw, ph = self._pixmap.width(), self._pixmap.height()
        ww, wh = self.width(), self.height()
        return min(ww / pw, wh / ph)

    def _effective_scale(self) -> float:
        return self._base_scale() * self._zoom

    def _img_to_widget(self, ix: float, iy: float) -> Tuple[float, float]:
        s = self._effective_scale()
        base = self._base_scale()
        dw, dh = self._img_w * base, self._img_h * base
        ox = (self.width() - dw) / 2 + self._pan_x
        oy = (self.height() - dh) / 2 + self._pan_y
        return ox + ix * s, oy + iy * s

    def _widget_to_img(self, wx: float, wy: float) -> Optional[Tuple[float, float]]:
        s = self._effective_scale()
        if s == 0:
            return None
        base = self._base_scale()
        dw, dh = self._img_w * base, self._img_h * base
        ox = (self.width() - dw) / 2 + self._pan_x
        oy = (self.height() - dh) / 2 + self._pan_y
        ix = (wx - ox) / s
        iy = (wy - oy) / s
        if 0 <= ix < self._img_w and 0 <= iy < self._img_h:
            return ix, iy
        return None

    def _point_radius(self) -> float:
        return max(2.0, min(6.0, 4.0 / self._zoom))

    def _find_point_at(self, wx: float, wy: float) -> Optional[Tuple[int, int]]:
        threshold = max(8.0, 10.0 / self._zoom)
        for oi, ann in enumerate(self.annotations):
            for pi, (px, py) in enumerate(ann.points):
                sx, sy = self._img_to_widget(px, py)
                if math.hypot(wx - sx, wy - sy) < threshold:
                    return oi, pi
        return None

    def _find_annotation_at(self, wx: float, wy: float, labels: bool = True) -> Optional[int]:
        """The mask under widget point (wx, wy); with ``labels``, a mask's name
        label (and its dot) picks it too."""
        pt = QPointF(wx, wy)
        for oi, rect in (reversed(list(getattr(self, "_label_rects", {}).items()))
                         if labels else ()):
            if oi < len(self.annotations) and rect.contains(pt):
                return oi
        for oi in range(len(self.annotations) - 1, -1, -1):
            ann = self.annotations[oi]
            if len(ann.points) < 3:
                continue
            poly = QPolygonF()
            for px, py in ann.points:
                sx, sy = self._img_to_widget(px, py)
                poly.append(QPointF(sx, sy))
            if poly.containsPoint(pt, Qt.OddEvenFill):
                return oi
        return None

    def _insert_contour_point(self, wx: float, wy: float):
        """Insert a new editable vertex on the contour edge closest to the click."""
        if self._editing_obj_idx is None:
            return
        ann = self.annotations[self._editing_obj_idx]
        pts = ann.points
        if len(pts) < 3:
            return

        best_dist = float("inf")
        best_seg = -1
        best_proj = None

        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            ax, ay = self._img_to_widget(*pts[i])
            bx, by = self._img_to_widget(*pts[j])
            dx, dy = bx - ax, by - ay
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-6:
                continue
            t = max(0.0, min(1.0, ((wx - ax) * dx + (wy - ay) * dy) / seg_len_sq))
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(wx - px, wy - py)
            if d < best_dist:
                best_dist = d
                best_seg = i
                best_proj = (t, pts[i], pts[j])

        max_dist = max(15.0, 20.0 / self._zoom)
        if best_proj is None or best_dist > max_dist:
            return

        t, (x0, y0), (x1, y1) = best_proj
        new_x = x0 + t * (x1 - x0)
        new_y = y0 + t * (y1 - y0)
        insert_idx = best_seg + 1
        ann.points.insert(insert_idx, (new_x, new_y))

        self._drag_obj_idx = self._editing_obj_idx
        self._drag_pt_idx = insert_idx
        self._dragging_point = True
        self.update()

    # -- Events --
    def wheelEvent(self, event: QWheelEvent):
        if self._pixmap is None:
            return
        if self.drawing_mode in ("paint", "erase") and not (event.modifiers() & Qt.ControlModifier):
            # In Paint / Eraser the wheel sizes the brush (Ctrl+wheel zooms), as in MAD.
            step = 1 if event.angleDelta().y() > 0 else -1
            self.brush_radius = int(max(1, min(80, self.brush_radius + step * max(1, self.brush_radius // 8))))
            self.brush_radius_changed.emit(self.brush_radius)
            self.update()
            return
        delta = event.angleDelta().y()
        if delta == 0:              # a sideways trackpad swipe: not a zoom out
            return
        self.zoom_by(1.15 if delta > 0 else 1.0 / 1.15, (event.x(), event.y()))

    def mousePressEvent(self, event: QMouseEvent):
        if self._pixmap is None or self.busy_text:
            return

        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start = (event.x(), event.y(), self._pan_x, self._pan_y)
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.RightButton:
            if self.annotation_keys_enabled:
                if self._editing_obj_idx is not None:
                    self._insert_contour_point(event.x(), event.y())
                    return
                if self.drawing_mode in self.OBJECT_TOOLS:
                    coords = self._widget_to_img(event.x(), event.y())
                    if self.drawing_mode == "paint" and coords:
                        # Right-drag erases without leaving the brush, as in MAD.
                        self._edit_saved_mask_at(event.x(), event.y(), *coords)
                        self._begin_stroke(coords[0], coords[1], erase=True)
                        return
                    if coords and self.object_at(*coords) is not None:
                        if event.modifiers() & Qt.ShiftModifier:
                            self.drop_object_at(*coords)          # Shift: drop it
                        elif self.drawing_mode == "ai":
                            self.add_sam_click(*coords, positive=False)   # exclude spot
                            self._request_ai_prediction()
                        self.sam_pending_changed.emit()
                        return
                    # Anywhere else nothing, as in MAD (the menu's "Add Manual
                    # Mask" here read as if SAM mode had switched itself off),
                    # except on a finished mask: its menu.
                    if self._find_annotation_at(event.x(), event.y()) is None:
                        return
                self._show_context_menu(event.globalPos(), event.x(), event.y())
            elif hasattr(self, "_cls_mask_handler") and self._cls_mask_handler:
                coords = self._widget_to_img(event.x(), event.y())
                if coords:
                    handled = self._cls_mask_handler(
                        int(coords[0]), int(coords[1]), event.globalPos()
                    )
                    if handled:
                        return
            return

        if event.button() == Qt.LeftButton:
            if not self.annotation_keys_enabled:
                self._panning = True
                self._pan_start = (event.x(), event.y(), self._pan_x, self._pan_y)
                self.setCursor(Qt.ClosedHandCursor)
                return

            # While a mask is being edited, the only left-button action is
            # dragging that mask's own vertices; anything else pans. Drawing a
            # new mask stays locked out until the edit is committed (Enter) or
            # cancelled (Escape) — see also mouseDoubleClickEvent.
            if self._editing_obj_idx is not None:
                hit = self._find_point_at(event.x(), event.y())
                if hit is not None and hit[0] == self._editing_obj_idx:
                    self._drag_obj_idx, self._drag_pt_idx = hit
                    self._dragging_point = True
                    return
                self._panning = True
                self._pan_start = (event.x(), event.y(), self._pan_x, self._pan_y)
                self.setCursor(Qt.ClosedHandCursor)
                return

            if self.drawing_mode == "navigate":
                # A click on one of the model's masks picks it for review.
                hit_ann = self._find_annotation_at(event.x(), event.y())
                if (hit_ann is not None and self.annotations[hit_ann].inferred
                        and not self.annotations[hit_ann].rejected):
                    self.review_idx = hit_ann
                    self.prediction_selected.emit()
                    self.update()
                self._panning = True
                self._pan_start = (event.x(), event.y(), self._pan_x, self._pan_y)
                self.setCursor(Qt.ClosedHandCursor)
                return

            coords = self._widget_to_img(event.x(), event.y())
            if coords is None:
                return
            ix, iy = coords

            hit = (self._find_point_at(event.x(), event.y())
                   if self.drawing_mode not in self.OBJECT_TOOLS else None)
            if hit is not None:
                self._drag_obj_idx, self._drag_pt_idx = hit
                self._dragging_point = True
                return

            if self.drawing_mode == "manual":
                if not self._drawing_active:
                    self._drawing_active = True
                    self._drawing_accepted = False
                    self._current_points.clear()
                self._current_points.append((ix, iy))
                self.update()

            elif self.drawing_mode in ("paint", "erase"):
                shift = bool(event.modifiers() & Qt.ShiftModifier)
                ctrl = bool(event.modifiers() & Qt.ControlModifier)
                if not shift:
                    self._edit_saved_mask_at(event.x(), event.y(), ix, iy)
                self._begin_stroke(ix, iy, erase=self.drawing_mode == "erase",
                                   new_object=shift and self.drawing_mode == "paint",
                                   add_piece=ctrl and not shift)
            elif self.drawing_mode == "ai":
                # In SAM mode a click places a point (on release, so a drag
                # still pans), as in MAD; see mouseReleaseEvent.
                self._panning = True
                self._pan_start = (event.x(), event.y(), self._pan_x, self._pan_y)
                self._ai_click_start = (event.x(), event.y())
                self.setCursor(Qt.ClosedHandCursor)

    def _edit_saved_mask_at(self, wx: float, wy: float, ix: float, iy: float):
        """A Paint / Eraser stroke that starts on a saved mask (and no pending
        object) brings that mask back as a pending object first, so the stroke
        edits it; clicking a saved mask with the Eraser used to do nothing."""
        if self.object_at(ix, iy) is not None or self._ai_objects:
            return          # a mask is being edited: strokes stay on it
        # Only the mask itself, not its name label: on a small animal the label
        # covers its neighbour, and painting that neighbour grabbed this mask
        # and merged the two (2026-11-12, two voles side by side).
        idx = self._find_annotation_at(wx, wy, labels=False)
        if idx is not None:
            self.edit_as_pending_requested.emit(idx)

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """SAM points come from single clicks (press + release); the second
        click of a double-click must not add a duplicate point."""
        return

    #: A SAM-mode press that moves less than this (px) before release is a
    #: click (place a point); more is a pan.
    _CLICK_SLOP = 5

    def _add_ai_point(self, wx: float, wy: float, new_object: bool = False):
        """A SAM click at widget position (wx, wy): refines the pending object it
        lands on or near, else starts a new one (always new with Shift)."""
        if self._editing_obj_idx is not None:
            self.edit_mode_blocked.emit()
            return
        coords = self._widget_to_img(wx, wy)
        if coords is None:
            return
        # A SAM click on one of the model's masks (and no pending object there)
        # replaces it: the prediction is dropped (Ctrl+Z restores it) and SAM
        # segments the animal from the click. Reviewing a coarse prediction was
        # reject, then click, then Enter.
        if self.object_near(*coords) is None:
            hit = self._find_annotation_at(wx, wy)
            if (hit is not None and self.annotations[hit].inferred
                    and not self.annotations[hit].rejected):
                self.replace_prediction_requested.emit(hit)
        self.add_sam_click(coords[0], coords[1], positive=True, new_object=new_object)
        self._request_ai_prediction()

    def _show_context_menu(self, global_pos, wx: float, wy: float):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #2b2b2b; color: #cccccc; border: 1px solid #555; }"
            "QMenu::item:selected { background-color: #2979ff; }"
            "QMenu::item:disabled { color: #666666; }"
        )
        act_manual = menu.addAction("Add Manual Mask")
        menu.addSeparator()
        hit_idx = self._find_annotation_at(wx, wy)
        act_approve = menu.addAction("✔ Approve Mask")
        act_edit = menu.addAction("Edit Mask")
        act_delete = menu.addAction("Delete Mask")
        class_menu = None
        class_actions = {}
        if hit_idx is not None and self.available_categories:
            class_menu = menu.addMenu("Change Class")
            current_cat = self.annotations[hit_idx].category
            for cat in self.available_categories:
                a = class_menu.addAction(cat)
                if cat == current_cat:
                    a.setCheckable(True)
                    a.setChecked(True)
                class_actions[a] = cat
        if hit_idx is None:
            act_approve.setEnabled(False)
            act_edit.setEnabled(False)
            act_delete.setEnabled(False)
        elif hit_idx is not None:
            ann = self.annotations[hit_idx]
            if not ann.inferred:
                act_approve.setEnabled(False)
        # Approve all inferred on this frame
        act_approve_all = None
        has_any_inferred = any(a.inferred for a in self.annotations)
        if has_any_inferred:
            menu.addSeparator()
            act_approve_all = menu.addAction("✔ Approve All on Frame")

        act_clear_all = None
        if self.annotations:
            menu.addSeparator()
            act_clear_all = menu.addAction("Clear All Masks on Frame")

        action = menu.exec_(global_pos)
        if action == act_manual:
            self.drawing_mode = "manual"
            self.mode_changed.emit("Manual Mask")
        elif action == act_approve and hit_idx is not None:
            self.approve_annotation_requested.emit(hit_idx)
        elif action == act_approve_all and act_approve_all is not None:
            # Approve all inferred annotations on this frame
            for i in range(len(self.annotations) - 1, -1, -1):
                if self.annotations[i].inferred:
                    self.approve_annotation_requested.emit(i)
        elif action == act_edit and hit_idx is not None:
            # Back as a pending object (dashed) to reshape with SAM, Paint or
            # Eraser; Enter saves it again.
            self.edit_as_pending_requested.emit(hit_idx)
        elif action == act_delete and hit_idx is not None:
            self.delete_annotation_requested.emit(hit_idx)
        elif action in class_actions and hit_idx is not None:
            self.reassign_annotation_requested.emit(hit_idx, class_actions[action])
        elif action == act_clear_all and act_clear_all is not None:
            for i in range(len(self.annotations) - 1, -1, -1):
                self.delete_annotation_requested.emit(i)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self.drawing_mode in ("paint", "erase"):
            self._cursor_widget_pos = (event.x(), event.y())
            if self._painting:
                coords = self._widget_to_img(event.x(), event.y())
                if coords is not None and self._paint_last is not None:
                    p = (int(coords[0]), int(coords[1]))
                    self._stamp_line(self._paint_last, p)
                    self._paint_last = p
            self.update()
            if self._painting:
                return
        if self._panning and self._pan_start is not None:
            dx = event.x() - self._pan_start[0]
            dy = event.y() - self._pan_start[1]
            self._pan_x = self._pan_start[2] + dx
            self._pan_y = self._pan_start[3] + dy
            self.update()
            return
        if self._dragging_point and self._drag_obj_idx is not None:
            coords = self._widget_to_img(event.x(), event.y())
            if coords is not None:
                ann = self.annotations[self._drag_obj_idx]
                ann.points[self._drag_pt_idx] = coords
                self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        click = getattr(self, "_ai_click_start", None)
        self._ai_click_start = None
        if self._painting:
            self._end_stroke()
            self.sam_pending_changed.emit()
            return
        if self.busy_text:
            click = None
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            if (click is not None and event.button() == Qt.LeftButton
                    and self.drawing_mode == "ai"
                    and abs(event.x() - click[0]) <= self._CLICK_SLOP
                    and abs(event.y() - click[1]) <= self._CLICK_SLOP):
                # A click, not a drag: undo the few pixels of pan and place
                # the point where the button went down.
                if self._pan_start is not None:
                    self._pan_x, self._pan_y = self._pan_start[2], self._pan_start[3]
                self._add_ai_point(click[0], click[1],
                                   new_object=bool(event.modifiers() & Qt.ShiftModifier))
            return
        if self._dragging_point:
            self._dragging_point = False
            self._drag_obj_idx = None
            self._drag_pt_idx = None

    def keyPressEvent(self, event: QKeyEvent):
        if not self.annotation_keys_enabled:
            super().keyPressEvent(event)
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._editing_obj_idx is not None:
                idx = self._editing_obj_idx
                self._editing_obj_idx = None
                self.mode_changed.emit("Navigate")
                self.update()
                self.annotation_edited.emit(idx)
            elif self._drawing_active:
                if self.before_finish is None or self.before_finish():
                    self._finish_annotation()
            else:
                self.advance_frame_requested.emit()
        elif event.key() == Qt.Key_Escape:
            if self._editing_obj_idx is not None:
                self._editing_obj_idx = None
                self.mode_changed.emit("Navigate")
                self.update()
                self.edit_cancelled.emit()
            elif self.drawing_mode in self.OBJECT_TOOLS and self._drawing_active:
                # Drop the pending objects (an edited saved mask goes back as it
                # was) but keep the tool.
                self.cancel_pending()
            else:
                self._clear_drawing()
                self.drawing_mode = "navigate"
                self.mode_changed.emit("Navigate")
        elif event.key() == Qt.Key_Space:
            # Enter walks the queue (next unlabeled frame); Space walks the
            # timeline of the current source video, tick to tick.
            backwards = bool(event.modifiers() & Qt.ShiftModifier)
            self.timeline_advance_requested.emit(-1 if backwards else 1)
        elif event.key() == Qt.Key_A and not self._drawing_active:
            # As in MAD: A accepts the prediction under review, Shift+A every
            # prediction on the frame.
            self.review_requested.emit(
                "accept_all" if event.modifiers() & Qt.ShiftModifier else "accept")
        elif event.key() in (Qt.Key_R, Qt.Key_D, Qt.Key_Delete) and not self._drawing_active \
                and self._editing_obj_idx is None:
            self.review_requested.emit("reject")
        elif event.key() in (Qt.Key_N, Qt.Key_B) and not self._drawing_active \
                and self._editing_obj_idx is None:
            # N / B: next / back in the Training Frames Queue, row by row.
            self.queue_step_requested.emit(1 if event.key() == Qt.Key_N else -1)
        elif event.key() == Qt.Key_S and self._editing_obj_idx is None:
            self.skip_requested.emit()
        elif event.key() == Qt.Key_U and self.drawing_mode in self.OBJECT_TOOLS \
                and not self._painting:
            if self.undo_ai_click():
                self.sam_pending_changed.emit()
        elif event.key() == Qt.Key_M and self._editing_obj_idx is None:
            self.sam_toggle_requested.emit()
        elif event.key() == Qt.Key_V:
            self.set_show_masks(not self.show_masks)
        elif event.key() == Qt.Key_F:
            self.flat_toggle_requested.emit()
        elif event.key() == Qt.Key_L:
            self.auto_levels_requested.emit()
        elif event.key() in (Qt.Key_P, Qt.Key_X) and self._editing_obj_idx is None \
                and not self._painting:
            self.tool_requested.emit("paint" if event.key() == Qt.Key_P else "erase")
        elif event.key() == Qt.Key_E and not self._drawing_active \
                and self._editing_obj_idx is None:
            self.e_key_requested.emit()
        elif Qt.Key_1 <= event.key() <= Qt.Key_9:
            self.category_hotkey.emit(event.key() - Qt.Key_1)
        elif event.key() == Qt.Key_0:
            self.category_hotkey.emit(9)
        elif event.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_by(1.2)
        elif event.key() == Qt.Key_Minus:
            self.zoom_by(1 / 1.2)
        else:
            super().keyPressEvent(event)

    def _finish_annotation(self):
        if self.drawing_mode == "manual" and self._drawing_active and len(self._current_points) >= 3:
            self._pending_annotation = list(self._current_points)
            self._pending_is_ai = False
            self._drawing_accepted = True
            self.update()
            self.annotation_accepted.emit()
            self.drawing_mode = "navigate"
            self.mode_changed.emit("Navigate")
        elif self.drawing_mode in self.OBJECT_TOOLS and self._drawing_active and self.has_ai_pending():
            # One annotation per connected pending object, as MAD does.
            for comp in self.pending_components():
                outline = self._mask_outline(comp)
                if len(outline) < 3:
                    continue
                self._pending_annotation = outline
                self._pending_extra = self._mask_pieces(comp)[1:]
                self._pending_is_ai = True
                self._ai_mask = comp
                self._drawing_accepted = True
                self.annotation_accepted.emit()       # the window saves it
            self._clear_drawing()
            if not self.keep_tool_after_save:
                self.drawing_mode = "navigate"        # Enter turns the tool off
                self.mode_changed.emit("Navigate")

    def set_show_masks(self, on: bool):
        """V: masks over the frame, or the bare frame."""
        self.show_masks = bool(on)
        self.update()
        self.masks_view_changed.emit(self.show_masks)

    def current_prediction(self) -> Optional[int]:
        """Index of the prediction under review: the one clicked, else the
        first of the frame's model masks; None if the frame has none."""
        i = self.review_idx
        if (i is not None and 0 <= i < len(self.annotations)
                and self.annotations[i].inferred and not self.annotations[i].rejected):
            return i
        return next((k for k, a in enumerate(self.annotations)
                     if a.inferred and not a.rejected), None)

    def mode_name(self) -> str:
        return {"ai": "AI-Assisted Mask", "paint": "Paint", "erase": "Eraser"}.get(
            self.drawing_mode, "Navigate")

    def accept_annotation(self, category: str, ann_id: int = -1):
        if self._pending_annotation is None:
            return
        ann = AnnotationObject(
            self._pending_annotation, category, ann_id=ann_id,
            is_ai=self._pending_is_ai,
        )
        ann.extra = list(getattr(self, "_pending_extra", None) or [])
        self._pending_extra = []
        self.annotations.append(ann)
        self._clear_drawing()

    def get_pending_points(self) -> Optional[List[Tuple[float, float]]]:
        return self._pending_annotation

    def get_pending_ai_mask(self) -> Optional[np.ndarray]:
        if self._pending_is_ai and self._ai_mask is not None:
            return self._ai_mask
        return None

    def set_ai_mask(self, mask: np.ndarray, score: float):
        self._ai_mask = mask
        self._ai_score = score
        mask_u8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            # Same tolerance as storage (MASK_SIMPLIFY_EPS): the displayed
            # contour becomes ground truth if the user edits it, so a coarse
            # display polygon would silently degrade the saved mask.
            from .mask_tracker_annotator import MASK_SIMPLIFY_EPS
            approx = cv2.approxPolyDP(largest, MASK_SIMPLIFY_EPS, True)
            self._ai_mask_contour_pts = [(float(p[0][0]), float(p[0][1])) for p in approx]
        else:
            self._ai_mask_contour_pts = []
        self.update()

    def _request_ai_prediction(self):
        self.ai_prediction_requested.emit()

    # -- Painting --
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(30, 30, 30))

        if self._pixmap is None:
            painter.setPen(QColor(100, 100, 100))
            painter.drawText(self.rect(), Qt.AlignCenter, "No image loaded")
            painter.end()
            return

        s = self._effective_scale()
        base = self._base_scale()
        dw, dh = self._img_w * base, self._img_h * base
        ox = (self.width() - dw) / 2 + self._pan_x
        oy = (self.height() - dh) / 2 + self._pan_y

        painter.drawPixmap(
            int(ox), int(oy),
            int(self._img_w * s), int(self._img_h * s),
            self._pixmap,
        )
        if self.roi is not None and self.show_masks:
            from .mtt_roi_editor import paint_roi
            paint_roi(painter, self.roi, self._img_w, self._img_h, self._img_to_widget)

        pr = self._point_radius()
        cat_counters: Dict[str, int] = {}
        under_review = self.current_prediction()
        self._label_rects = {}

        for ai, ann in enumerate(self.annotations if self.show_masks else []):
            if ann.rejected:
                r, g, b = (230, 70, 70)
            elif ann.inferred:
                r, g, b = (255, 200, 0)
            else:
                ci = ai % len(CLASS_COLORS)
                r, g, b = CLASS_COLORS[ci]
            color = QColor(r, g, b)
            is_editing = (ai == self._editing_obj_idx)

            if len(ann.points) >= 3:
                poly = QPolygonF()
                for px, py in ann.points:
                    wx, wy = self._img_to_widget(px, py)
                    poly.append(QPointF(wx, wy))
                painter.setBrush(Qt.NoBrush)
                if is_editing:
                    painter.setPen(QPen(color, 2.0, Qt.DashLine))
                elif ann.rejected:
                    painter.setPen(QPen(color, 1.5, Qt.DashLine))
                elif ai == under_review:
                    # The prediction A / R act on: white, as MAD marks the
                    # selected detection.
                    painter.setPen(QPen(QColor(255, 255, 255), 2.5))
                    painter.setBrush(QBrush(QColor(255, 255, 255, 40)))
                else:
                    painter.setPen(QPen(color, 1.5))
                painter.drawPolygon(poly)
                for piece in ann.extra:
                    if len(piece) >= 3:
                        painter.drawPolygon(QPolygonF([QPointF(*self._img_to_widget(px, py))
                                                       for px, py in piece]))

            if is_editing:
                painter.setPen(QPen(QColor(0, 0, 0), 1))
                painter.setBrush(QBrush(color))
                for px, py in ann.points:
                    wx, wy = self._img_to_widget(px, py)
                    painter.drawEllipse(QPointF(wx, wy), pr + 1, pr + 1)

            if ann.category and len(ann.points) >= 3:
                cat_counters[ann.category] = cat_counters.get(ann.category, 0) + 1
                instance_num = cat_counters[ann.category]
                cx, cy = ann.label_anchor()
                wcx, wcy = self._img_to_widget(cx, cy)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(QColor(255, 255, 255)))
                painter.drawEllipse(QPointF(wcx, wcy), 3, 3)
                # As in MAD: a prediction still to review is named in
                # parentheses with its own confidence, "(mouse_1 0.42)", in
                # yellow (white while selected); an accepted mask is plain.
                label = f"{ann.category}_{instance_num}"
                if ann.rejected:
                    label = "(rejected)"
                elif ann.inferred:
                    label = (f"({label} {ann.score:.2f})" if ann.score is not None
                             else f"({label})")
                font = painter.font()
                font.setPixelSize(max(10, min(14, int(12 * self._zoom ** 0.3))))
                font.setBold(True)
                painter.setFont(font)
                painter.setPen(QPen(QColor(0, 0, 0), 3))
                painter.drawText(QPointF(wcx + 5, wcy - 5), label)
                if ann.rejected:
                    lbl_color = QColor(240, 110, 110)
                elif ann.inferred:
                    lbl_color = (QColor(255, 255, 255) if ai == under_review
                                 else QColor(255, 200, 0))
                else:
                    lbl_color = QColor(r, g, b).lighter(140)
                painter.setPen(QPen(lbl_color))
                painter.drawText(QPointF(wcx + 5, wcy - 5), label)
                fm = QFontMetrics(font)
                self._label_rects[ai] = QRectF(wcx - 6, wcy - 5 - fm.ascent() - 2,
                                               fm.horizontalAdvance(label) + 14, fm.height() + 9)

        if self._drawing_active and self.show_masks:
            if self.drawing_mode == "manual":
                self._paint_manual_drawing(painter, pr)
            elif self.drawing_mode in self.OBJECT_TOOLS:
                self._paint_ai_drawing(painter, pr)
        if self.drawing_mode in ("paint", "erase") and self._cursor_widget_pos is not None:
            r = self.brush_radius * self._effective_scale()
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(255, 80, 80) if self.drawing_mode == "erase"
                                else QColor(255, 220, 50), 1, Qt.DashLine))
            painter.drawEllipse(QPointF(*self._cursor_widget_pos), r, r)

        if self._drawing_accepted and self._pending_annotation:
            pen = QPen(QColor(0, 220, 0), 2)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            poly = QPolygonF()
            for px, py in self._pending_annotation:
                wx, wy = self._img_to_widget(px, py)
                poly.append(QPointF(wx, wy))
            if len(self._pending_annotation) >= 3:
                painter.drawPolygon(poly)

        if self.busy_text:
            # Dim the frame and say why clicks are ignored (see set_busy).
            painter.fillRect(self.rect(), QColor(0, 0, 0, 150))
            f = painter.font()
            f.setPointSize(max(16, f.pointSize() + 8))
            f.setBold(True)
            painter.setFont(f)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(self.rect(), Qt.AlignCenter, self.busy_text)

        painter.end()

    def set_busy(self, text: Optional[str]):
        """Cover the frame with a message and ignore clicks until cleared
        (None). Used while SAM2 loads: clicks made before the model is ready
        cannot be served, and a burst of them is what crashed a session."""
        self.busy_text = text or None
        self.setCursor(Qt.WaitCursor if self.busy_text else Qt.ArrowCursor)
        self.update()

    def _paint_manual_drawing(self, painter: QPainter, pr: float):
        if not self._current_points:
            return
        painter.setPen(QPen(QColor(255, 220, 50), 2))
        for i in range(len(self._current_points) - 1):
            x1, y1 = self._img_to_widget(*self._current_points[i])
            x2, y2 = self._img_to_widget(*self._current_points[i + 1])
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        painter.setBrush(QBrush(QColor(255, 220, 50)))
        painter.setPen(QPen(QColor(0, 0, 0), 1))
        for px, py in self._current_points:
            wx, wy = self._img_to_widget(px, py)
            painter.drawEllipse(QPointF(wx, wy), pr, pr)

    def _paint_ai_drawing(self, painter: QPainter, pr: float):
        """Pending objects: outline + light fill in each object's colour."""
        focus = self.focus_object()
        for i, obj in enumerate(self._ai_objects):
            r, g, b = self._OBJECT_COLORS[i % len(self._OBJECT_COLORS)]
            if len(obj["outline"]) >= 3:
                width = 3.5 if (obj is focus and len(self._ai_objects) > 1) else 2
                painter.setPen(QPen(QColor(r, g, b), width, Qt.DashLine))
                painter.setBrush(QBrush(QColor(r, g, b, 22)))
                for piece in [obj["outline"]] + list(obj.get("extra") or []):
                    poly = QPolygonF()
                    for px, py in piece:
                        wx, wy = self._img_to_widget(px, py)
                        poly.append(QPointF(wx, wy))
                    painter.drawPolygon(poly)

# ======================================================================
# Worker threads
# ======================================================================
class FrameScrubber(QWidget):
    """Timeline of the current source video, drawn under the Mask-tab preview.

    One tick per Training Frames Queue entry cut from this video, coloured by
    its labeling state with the same palette as the queue list: grey = queued
    and unlabeled, yellow = model prediction awaiting review, green = has an
    accepted mask. The playhead is the frame on screen, coloured by its state
    (white queued, yellow predicted, green labeled; blue: a frame not in the
    queue), drawn on a SLEAP-style track.

    The widget only reports seeks; the window decides what a seek means (a
    queue frame opens with its masks, any other frame in video mode).
    Keyboard focus is refused so the arrow keys keep scrubbing through the
    preview widget after a click here.
    """

    seek_requested = pyqtSignal(int)

    STATE_COLORS = {
        "queued": QColor("#cccccc"),
        "predicted": QColor("#e6c830"),
        "labeled": QColor("#4fc456"),
    }
    # Draw order when several ticks share a pixel: the most advanced state is
    # painted last, so a labeled frame is never hidden behind a queued one.
    STATE_RANK = {"queued": 0, "predicted": 1, "labeled": 2}
    #: Playhead on a frame that is not in the queue (plain video). On a queue
    #: frame it takes the frame's state: white = queued, yellow = predicted,
    #: green = labeled.
    PLAYHEAD_COLOR = QColor("#4d8fe0")

    _PAD = 6             # groove inset from each edge, px
    _SNAP_PX = 4         # a click this close to a tick lands on the tick
    _SEEK_DELAY_MS = 30  # drag seeks are coalesced: decoding is slower than the mouse

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(22)
        self.setMinimumWidth(120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setCursor(Qt.PointingHandCursor)

        self._n_frames = 0
        self._fps = 30.0
        self._position = 0
        self._empty_text = ""
        self._marks: Dict[int, str] = {}
        self._sorted_marks: List[int] = []
        self._by_state: Dict[str, List[int]] = {}
        self._dragging = False
        self._pending_seek: Optional[int] = None
        self._seek_timer = QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.timeout.connect(self._flush_seek)

    # -- state -----------------------------------------------------------
    def set_range(self, n_frames: int, fps: float = 30.0):
        n_frames = max(0, int(n_frames))
        fps = float(fps) if fps and fps > 0 else 30.0
        if n_frames != self._n_frames or fps != self._fps:
            self._n_frames = n_frames
            self._fps = fps
            self._position = min(self._position, max(0, n_frames - 1))
            self.update()

    def set_position(self, frame_idx: int):
        if self._n_frames == 0:
            return
        frame_idx = max(0, min(int(frame_idx), self._n_frames - 1))
        if frame_idx != self._position:
            self._position = frame_idx
            self.update()

    def set_empty_text(self, text: str):
        """Hint drawn on the bare groove while there is no timeline."""
        if text != self._empty_text:
            self._empty_text = text
            self.update()

    def set_marks(self, marks: Dict[int, str]):
        """``{frame_idx: state}`` with state one of STATE_COLORS' keys."""
        self._marks = dict(marks)
        self._sorted_marks = sorted(self._marks)
        self._by_state = {s: [] for s in self.STATE_COLORS}
        for f in self._sorted_marks:
            self._by_state.setdefault(self._marks[f], []).append(f)
        self.update()

    def has_marks(self) -> bool:
        return bool(self._sorted_marks)

    def playhead_color(self) -> QColor:
        """The playhead's colour: the state of the frame on screen (white
        queued, yellow predicted, green labeled), or blue off the queue."""
        here = self._marks.get(self._position)
        if here == "queued":
            return QColor("#ffffff")
        return self.STATE_COLORS.get(here, self.PLAYHEAD_COLOR)

    def next_mark(self, after: int) -> Optional[int]:
        """First tick strictly after ``after``, wrapping to the first tick."""
        if not self._sorted_marks:
            return None
        i = bisect.bisect_right(self._sorted_marks, after)
        if i < len(self._sorted_marks):
            return self._sorted_marks[i]
        return self._sorted_marks[0]

    def prev_mark(self, before: int) -> Optional[int]:
        """Last tick strictly before ``before``, wrapping to the last tick."""
        if not self._sorted_marks:
            return None
        i = bisect.bisect_left(self._sorted_marks, before) - 1
        if i >= 0:
            return self._sorted_marks[i]
        return self._sorted_marks[-1]

    @staticmethod
    def format_timecode(frame_idx: int, fps: float) -> str:
        secs = frame_idx / fps if fps and fps > 0 else 0.0
        hours, rem = divmod(int(secs), 3600)
        mins, s = divmod(rem, 60)
        return f"{hours}:{mins:02d}:{s:02d}"

    # -- geometry --------------------------------------------------------
    def _groove_span(self) -> Tuple[float, float]:
        return float(self._PAD), float(max(self._PAD + 1, self.width() - self._PAD))

    def _frame_to_x(self, frame_idx: int) -> float:
        x0, x1 = self._groove_span()
        if self._n_frames <= 1:
            return x0
        return x0 + (x1 - x0) * frame_idx / (self._n_frames - 1)

    def _x_to_frame(self, x: float) -> int:
        x0, x1 = self._groove_span()
        if self._n_frames <= 1:
            return 0
        t = (x - x0) / (x1 - x0)
        return max(0, min(self._n_frames - 1, int(round(t * (self._n_frames - 1)))))

    def _mark_near_x(self, x: float) -> Optional[int]:
        best, best_d = None, float(self._SNAP_PX)
        for f in self._sorted_marks:
            d = abs(self._frame_to_x(f) - x)
            if d <= best_d:
                best, best_d = f, d
        return best

    # -- mouse -----------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton and self._n_frames > 0:
            self._dragging = True
            self._seek_to_x(event.x(), immediate=True)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._dragging:
            self._seek_to_x(event.x())
        elif self._n_frames > 0:
            f = self._mark_near_x(event.x())
            if f is not None:
                text = (f"frame {f:,} · {self.format_timecode(f, self._fps)}"
                        f" — {self._marks[f]}")
            else:
                f = self._x_to_frame(event.x())
                text = f"frame {f:,} · {self.format_timecode(f, self._fps)}"
            QToolTip.showText(event.globalPos(), text, self)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            self._flush_seek()
            return
        super().mouseReleaseEvent(event)

    def _seek_to_x(self, x: float, immediate: bool = False):
        f = self._x_to_frame(x)
        if immediate:
            # A click lands on the tick it was aimed at; a drag stays free.
            near = self._mark_near_x(x)
            if near is not None:
                f = near
        self.set_position(f)
        self._pending_seek = f
        if immediate:
            self._flush_seek()
        elif not self._seek_timer.isActive():
            self._seek_timer.start(self._SEEK_DELAY_MS)

    def _flush_seek(self):
        self._seek_timer.stop()
        if self._pending_seek is None:
            return
        f, self._pending_seek = self._pending_seek, None
        self.seek_requested.emit(f)

    # -- painting --------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = self.height()
        x0, x1 = self._groove_span()
        gy, gh = h / 2 - 3, 6
        groove = QRectF(x0, gy, x1 - x0, gh)

        if self._n_frames == 0:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#333333"))
            p.drawRoundedRect(groove, 3, 3)
            if self._empty_text:
                p.setPen(QColor("#777777"))
                font = p.font()
                font.setPointSize(8)
                p.setFont(font)
                p.drawText(self.rect(), Qt.AlignCenter, self._empty_text)
            return

        # The track, as in SLEAP's seekbar: a framed box with a line through
        # the middle; ticks for the queue frames cut from this video, coloured
        # by state; the playhead takes the state of the frame on screen.
        track = QRectF(x0, 3.0, x1 - x0, h - 6.0)
        p.setPen(QPen(QColor("#5a5a5a"), 1.0))
        p.setBrush(QColor("#262626"))
        p.drawRect(track)
        p.setPen(QPen(QColor("#6e6e6e"), 1.0))
        p.drawLine(QPointF(x0, h / 2), QPointF(x1, h / 2))
        px = self._frame_to_x(self._position)

        for state in sorted(self.STATE_COLORS, key=self.STATE_RANK.get):
            color = self.STATE_COLORS[state]
            for f in self._by_state.get(state, ()):
                x = self._frame_to_x(f)
                p.fillRect(QRectF(x - 1.0, 4.0, 2.0, h - 8.0), color)

        head = self.playhead_color()
        pen = QPen(QColor("#111111"))
        pen.setWidthF(1.0)
        p.setPen(pen)
        p.setBrush(head)
        p.drawRoundedRect(QRectF(px - 3.0, 0.5, 6.0, h - 1.0), 2.0, 2.0)


class SAM2LoadWorker(QThread):
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, segmenter):
        super().__init__()
        self.segmenter = segmenter

    def run(self):
        try:
            self.segmenter.load_model()
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))


class SAM2PredictWorker(QThread):
    # Not "finished": that would hide QThread.finished, which is what tells
    # the window the thread has really stopped (see _request_ai_prediction).
    predicted = pyqtSignal(object, object)     # candidate masks (k, H, W), their scores
    error = pyqtSignal(str)

    def __init__(self, segmenter, pos_points, neg_points):
        super().__init__()
        self.segmenter = segmenter
        self.pos_points = pos_points
        self.neg_points = neg_points

    def run(self):
        try:
            if hasattr(self.segmenter, "predict_candidates"):
                masks, scores = self.segmenter.predict_candidates(self.pos_points, self.neg_points)
            else:
                mask, score = self.segmenter.predict_mask(self.pos_points, self.neg_points)
                masks, scores = np.asarray(mask)[None], np.array([score], float)
            self.predicted.emit(masks, scores)
        except Exception as e:
            self.error.emit(str(e))


class AugmentWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, coco_json, images_dir, output_dir, config=None):
        super().__init__()
        self.coco_json = coco_json
        self.images_dir = images_dir
        self.output_dir = output_dir
        self.config = config

    def run(self):
        try:
            from .mask_tracker_augmentation import augment_coco_dataset
            out_path = augment_coco_dataset(
                self.coco_json, self.images_dir, self.output_dir,
                config=self.config,
                progress_callback=lambda cur, total: self.progress.emit(cur, total),
            )
            self.finished.emit(out_path)
        except Exception as e:
            self.error.emit(str(e))


class SegPreviewPanel(QWidget):
    """Per-epoch prediction previews, as in MAD's training window: each epoch
    adds a page of tiles (a fixed set of validation frames, so a tile can be
    compared epoch to epoch) with the ground-truth outline, the predicted mask
    and that frame's Dice. Scrub back through earlier epochs; follows the
    latest unless you scroll back or untick Follow latest."""

    MAX_HISTORY = 150
    COLUMNS = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pages: List[Tuple[int, Optional[float], list]] = []
        self._view = 0
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Prev")
        self.btn_next = QPushButton("Next ▶")
        self.btn_latest = QPushButton("Latest")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.chk_follow = QCheckBox("Follow latest")
        self.chk_follow.setChecked(True)
        self.btn_prev.clicked.connect(lambda: self._go(self._view - 1))
        self.btn_next.clicked.connect(lambda: self._go(self._view + 1))
        self.btn_latest.clicked.connect(lambda: self._go(len(self._pages) - 1))
        self.slider.valueChanged.connect(self._go)
        for wdg in (self.btn_prev, self.slider, self.btn_next, self.btn_latest, self.chk_follow):
            nav.addWidget(wdg, 1 if wdg is self.slider else 0)
        v.addLayout(nav)
        self.lbl = QLabel("Waiting for the first epoch…")
        self.lbl.setStyleSheet("color: #cccccc; font-size: 11px;")
        v.addWidget(self.lbl)
        legend = QLabel("<span style='color:#39ff88'>▢ outline = your mask</span>"
                        "&nbsp;&nbsp;&nbsp;<span style='color:#ff6666'>■ fill = predicted</span>")
        legend.setStyleSheet("font-size: 10px;")
        legend.setToolTip(
            "Each tile is a held-out validation frame (never trained on), the\n"
            "same frames every epoch. Green outline: the mask you drew. Red fill:\n"
            "what the model predicts (confidence >= 0.25). Red inside green is\n"
            "right; red outside green is a false detection; green without red is\n"
            "a miss. dice = 2 x overlap / (predicted + labeled pixels), over the\n"
            "whole frame. A frame with no animal shows 'empty': any red there is\n"
            "a false detection.")
        v.addWidget(legend)
        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setSpacing(6)
        self._grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._grid_host)
        v.addWidget(scroll, 1)

    def clear(self):
        self._pages.clear()
        self._view = 0
        self.slider.setRange(0, 0)
        self.lbl.setText("Waiting for the first epoch…")
        self._render()

    def add_page(self, epoch: int, val_dice: Optional[float], tiles: list):
        self._pages.append((epoch, val_dice, tiles))
        if len(self._pages) > self.MAX_HISTORY:
            self._pages.pop(0)
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(self._pages) - 1)
        self.slider.blockSignals(False)
        if self.chk_follow.isChecked():
            self._go(len(self._pages) - 1)
        else:
            self._update_label()

    def _go(self, i: int):
        if not self._pages:
            return
        i = max(0, min(int(i), len(self._pages) - 1))
        self._view = i
        self.chk_follow.setChecked(i == len(self._pages) - 1)
        self.slider.blockSignals(True)
        self.slider.setValue(i)
        self.slider.blockSignals(False)
        self._update_label()
        self._render()

    def _update_label(self):
        if not self._pages:
            return
        epoch, d, tiles = self._pages[self._view]
        self.lbl.setText(
            f"Epoch {epoch}  ·  mean Dice {d:.3f} over the frames with animals"
            if d is not None else f"Epoch {epoch}")

    @staticmethod
    def tile_pixmap(t: dict) -> QPixmap:
        rgb = cv2.cvtColor(t["img"], cv2.COLOR_GRAY2RGB)
        if t["pred"].any():
            over = rgb.copy()
            over[t["pred"]] = (255, 80, 80)
            rgb = cv2.addWeighted(over, 0.45, rgb, 0.55, 0)
        if t["gt"].any():
            cs, _ = cv2.findContours(t["gt"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, (57, 255, 136), 1)
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())

    @staticmethod
    def tile_title(t: dict) -> str:
        found = f"{t['n_pred']} found"
        if t["n_gt"] == 0:
            return "empty · " + ("clean" if t["dice"] is None else f"{found} (false)")
        return f"dice {t['dice']:.2f} · {t['n_gt']} labeled, {found}"

    def _render(self):
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        if not self._pages:
            return
        for k, t in enumerate(self._pages[self._view][2]):
            cell = QWidget()
            cv = QVBoxLayout(cell)
            cv.setContentsMargins(0, 0, 0, 0)
            cv.setSpacing(2)
            title = QLabel(self.tile_title(t))
            ok = t["dice"] is None or (t["n_gt"] and t["dice"] >= 0.7)
            title.setStyleSheet(f"color: {'#cccccc' if ok else '#ff9e80'}; font-size: 10px;")
            title.setToolTip(t["name"])
            img = QLabel()
            img.setPixmap(self.tile_pixmap(t))
            img.setToolTip(t["name"])
            cv.addWidget(title)
            cv.addWidget(img)
            self._grid.addWidget(cell, k // self.COLUMNS, k % self.COLUMNS)


class SegTrainingWindow(QDialog):
    """The segmentation training window, popped out like MAD's: the loss/mAP
    graph and the log on the left, the per-epoch prediction previews on the
    right. Closing it hides it; training goes on, and Show Training Window
    (Train panel) brings it back."""

    def __init__(self, main, graph_panel: QWidget, preview_panel: QWidget):
        # Unowned (no parent): Windows keeps an owned window stacked above its
        # owner, so the main window could not be brought in front of it.
        super().__init__(None)
        self._main = main
        # Unowned, it no longer inherits the main window's stylesheet either.
        self.setStyleSheet(DARK_STYLESHEET)
        self.setModal(False)
        self.setWindowTitle("Segmentation Training")
        self.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint
                            | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
        split = QSplitter(Qt.Horizontal, self)
        split.addWidget(graph_panel)
        split.addWidget(preview_panel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(split)
        self.resize(1500, 860)
        split.setSizes([800, 700])      # previews get room for three columns

    def closeEvent(self, event):
        """Launched with --training-window-only this window is all of Mask
        Tracker: closing it quits, after asking if a run is still going."""
        if getattr(self._main, "_window_only", False):
            if not self._main._window_only_may_close():
                event.ignore()
                return
            event.accept()
            QTimer.singleShot(0, QApplication.instance().quit)
            return
        super().closeEvent(event)


class TrainWorker(QThread):
    progress = pyqtSignal(int, int, object)  # iteration, total, metrics
    finished = pyqtSignal(object)  # summary dict
    error = pyqtSignal(str)

    def __init__(self, config_dict):
        super().__init__()
        self.config_dict = config_dict
        self._stop_flag = False
        self._pause_flag = False

    def request_stop(self):
        self._stop_flag = True
        self._pause_flag = False

    def request_pause(self):
        self._pause_flag = True

    def request_resume(self):
        self._pause_flag = False

    def run(self):
        # Suppress Metal stderr noise (harmless "command buffer" warnings)
        # at the file-descriptor level so it doesn't flood the terminal.
        import platform
        _saved_fd = None
        _null_fd = None
        if platform.system() == "Darwin":
            try:
                _saved_fd = os.dup(2)
                _null_fd = os.open(os.devnull, os.O_WRONLY)
                os.dup2(_null_fd, 2)
            except OSError:
                _saved_fd = None

        try:
            print("[MTT TrainWorker] Starting training thread...")
            print(f"[MTT TrainWorker] Config: {self.config_dict}")
            import time as _pause_time

            arch = self.config_dict.pop("_architecture", "maskrcnn")

            def _check_stop():
                while self._pause_flag and not self._stop_flag:
                    _pause_time.sleep(0.2)
                return self._stop_flag

            if arch == "yolo":
                from .yolo_training import YOLOTrainingConfig, train_yolo_seg
                config = YOLOTrainingConfig(**self.config_dict)
                result = train_yolo_seg(
                    config,
                    progress=lambda it, total, metrics: self.progress.emit(it, total, metrics),
                    should_stop=_check_stop,
                )
            else:
                from .mask_tracker_training import MaskRCNNTrainingConfig, train_mask_rcnn
                config = MaskRCNNTrainingConfig(**self.config_dict)
                result = train_mask_rcnn(
                    config,
                    progress=lambda it, total, metrics: self.progress.emit(it, total, metrics),
                    should_stop=_check_stop,
                )

            print(f"[MTT TrainWorker] Training finished: {result.get('iterations_completed')} iterations")
            self.finished.emit(result)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))
        finally:
            if _saved_fd is not None:
                os.dup2(_saved_fd, 2)
                os.close(_saved_fd)
            if _null_fd is not None:
                os.close(_null_fd)


# Specks off a predicted mask, and one mask per animal: shared with the
# headless prediction (mask_tracker_cli predict-frames).
from .mask_tracker_batch import drop_fragments  # noqa: E402
from .mask_tracker_parallel_view import InferenceGrid, ParallelInferenceWorker  # noqa: E402
from .mtt_predict import drop_overlapping as _drop_overlapping  # noqa: E402


class PostTrainInferenceWorker(QThread):
    """Run the trained model on unlabeled frames and emit inferred annotations."""
    progress = pyqtSignal(int, int)  # current_frame, total_frames
    frame_result = pyqtSignal(str, object)  # filename, list of {segmentation, bbox, area, category_id}
    finished = pyqtSignal(int)  # total inferred count
    error = pyqtSignal(str)

    def __init__(self, model_dir: str, frame_paths: list, max_det: int = 1,
                 confidence: float = 0.5, categories: dict = None):
        super().__init__()
        self.model_dir = model_dir
        self.frame_paths = frame_paths
        self.max_det = max_det
        self.confidence = confidence
        self.categories = categories or {}
        self._stop_flag = False

    def request_stop(self):
        self._stop_flag = True

    def run(self):
        try:
            from .mtt_predict import frame_detections, load_engine
            engine = load_engine(self.model_dir, device="auto")

            total = len(self.frame_paths)
            inferred_count = 0
            # Per-trial ROIs: each frame prepared with its source video's trial's
            # (frames live in <project>/training_frames/).
            from .mtt_roi import frame_source, frame_sources
            sources = {}
            if hasattr(engine, "use_source") and self.frame_paths:
                sources = frame_sources(os.path.dirname(os.path.dirname(self.frame_paths[0])))

            for i, path in enumerate(self.frame_paths):
                if self._stop_flag:
                    break
                if sources:
                    engine.use_source(frame_source(path, sources) or "")

                img = cv2.imread(path)
                if img is None:
                    self.progress.emit(i + 1, total)
                    continue

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                detections = frame_detections(engine, img_rgb, self.confidence, self.max_det)
                if detections:
                    filename = os.path.basename(path)
                    self.frame_result.emit(filename, detections)
                    inferred_count += len(detections)

                self.progress.emit(i + 1, total)

            self.finished.emit(inferred_count)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))


class InferenceWorker(QThread):
    progress = pyqtSignal(int, int)  # frame_idx, total_frames
    frame_ready = pyqtSignal(object, int)  # annotated_rgb (np.ndarray), frame_idx
    video_finished = pyqtSignal(object)  # result dict
    all_done = pyqtSignal()
    error = pyqtSignal(str)
    log = pyqtSignal(str)

    def __init__(self, video_paths, model_dir, config_dict,
                 classifier_dir=None, nc_threshold=0.5,
                 cls_window=15, show_preview=True,
                 min_bout=5, uncertain_gap=0.10,
                 create_tracked_video=True):
        super().__init__()
        self.video_paths = list(video_paths)
        self.model_dir = model_dir
        self.config_dict = config_dict
        self.classifier_dir = classifier_dir
        self.nc_threshold = nc_threshold
        self.cls_window = cls_window
        self.show_preview = show_preview
        self.min_bout = min_bout
        self.uncertain_gap = uncertain_gap
        self.create_tracked_video = create_tracked_video
        self._stop_flag = False
        self._pause_flag = False

    def request_stop(self):
        self._stop_flag = True
        self._pause_flag = False

    def request_pause(self):
        self._pause_flag = True

    def request_resume(self):
        self._pause_flag = False

    def _load_classifier(self):
        """Load the behavior classifier (see mask_tracker_parallel.load_classifier)."""
        from .mask_tracker_parallel import load_classifier
        return load_classifier(self.classifier_dir)

    @staticmethod
    def _apply_min_bout_filter(rows, min_bout):
        """Replace behavior bouts shorter than min_bout frames with NC."""
        from .mask_tracker_parallel import apply_min_bout_filter
        apply_min_bout_filter(rows, min_bout)

    def run(self):
        import io, sys
        _real_stdout = sys.stdout

        class _LogCapture(io.TextIOBase):
            def __init__(self, worker, real):
                self._worker = worker
                self._real = real
            def write(self, s):
                if s and s.strip():
                    self._worker.log.emit(s.rstrip())
                return len(s) if s else 0
            def flush(self):
                pass

        sys.stdout = _LogCapture(self, _real_stdout)
        try:
            from .mask_tracker_inference import MaskInferenceConfig
            from .mask_tracker_parallel import infer_one_video
            import time as _pause_time

            config = MaskInferenceConfig(**self.config_dict)
            cls_info = self._load_classifier()

            def _check_stop():
                while self._pause_flag and not self._stop_flag:
                    _pause_time.sleep(0.2)
                return self._stop_flag

            def _on_frame(frame_rgb, frame_idx):
                if self.show_preview:
                    self.frame_ready.emit(frame_rgb, frame_idx)

            for video_path in self.video_paths:
                if self._stop_flag:
                    break
                result = infer_one_video(
                    video_path, self.model_dir, config, cls_info,
                    cls_window=self.cls_window, nc_threshold=self.nc_threshold,
                    uncertain_gap=self.uncertain_gap, min_bout=self.min_bout,
                    create_tracked_video=self.create_tracked_video,
                    progress=lambda f, t: self.progress.emit(f, t),
                    should_stop=_check_stop,
                    stop_requested=lambda: self._stop_flag,
                    frame_callback=_on_frame,
                    run_info={"classifier": self.classifier_dir},
                )
                if result.get("stopped"):
                    break
                self.video_finished.emit(result)

            self.all_done.emit()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))
        finally:
            sys.stdout = _real_stdout


class _ClipExtractWorker(QThread):
    """Extract masks for a short clip (N frames) at a specific position."""
    finished_ok = pyqtSignal(dict)  # {obj_id: [list of det dicts per frame]}
    error = pyqtSignal(str)

    def __init__(self, model_dir, video_path, start_frame, clip_length,
                 confidence, max_det):
        super().__init__()
        self.model_dir = model_dir
        self.video_path = video_path
        self.start_frame = start_frame
        self.clip_length = clip_length
        self.confidence = confidence
        self.max_det = max_det

    def run(self):
        try:
            from .silhouette_extractor import SilhouetteExtractor, _detect_architecture
            from .mask_tracker_inference import MaskInferenceConfig, MultiObjectTracker

            architecture = _detect_architecture(self.model_dir)
            if architecture == "yolov11-seg":
                from .yolo_inference import YOLOInference
                inference = YOLOInference(
                    self.model_dir, device="cpu",
                    inference_size=0, use_masks=True,
                )
            else:
                from .mask_tracker_inference import MaskRCNNInference
                inference = MaskRCNNInference(
                    self.model_dir, device="cpu",
                    inference_size=0, use_masks=True,
                )
            inference.load_model()

            config = MaskInferenceConfig(
                confidence_threshold=self.confidence,
                max_detections=self.max_det,
                use_masks=True,
            )
            tracker = MultiObjectTracker(config)
            if hasattr(inference, "use_source"):     # its camera's flat-field / trial's ROI
                inference.use_source(self.video_path)

            cap = cv2.VideoCapture(self.video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

            # {obj_id: [det_or_None per clip frame]}
            object_frames: dict = {}

            for i in range(self.clip_length):
                ret, frame = cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detections = inference.predict(
                    frame_rgb, self.confidence, self.max_det,
                )
                fi = self.start_frame + i
                matched = tracker.update(
                    detections, fi, fps, frame_hw=(frame_h, frame_w),
                )
                seen = set()
                for obj_id, det in matched.items():
                    if obj_id not in object_frames:
                        object_frames[obj_id] = [None] * i
                    object_frames[obj_id].append(det)
                    seen.add(obj_id)
                for obj_id in object_frames:
                    if obj_id not in seen:
                        object_frames[obj_id].append(None)

            cap.release()
            self.finished_ok.emit(object_frames)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))


class _BatchClipExtractWorker(QThread):
    """Extract multiple clips from videos, saving each to disk."""
    clip_ready = pyqtSignal(int, str)  # clip_idx, clip_dir
    all_done = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, model_dir, clip_positions, clip_length, confidence,
                 max_det, clips_base_dir, start_clip_num):
        super().__init__()
        self.model_dir = model_dir
        self.clip_positions = clip_positions  # [(video_path, start_frame), ...]
        self.clip_length = clip_length
        self.confidence = confidence
        self.max_det = max_det
        self.clips_base_dir = clips_base_dir
        self.start_clip_num = start_clip_num
        self._stop_flag = False

    def request_stop(self):
        self._stop_flag = True

    def run(self):
        try:
            from .silhouette_extractor import _detect_architecture
            from .mask_tracker_inference import MaskInferenceConfig, MultiObjectTracker

            architecture = _detect_architecture(self.model_dir)
            if architecture == "yolov11-seg":
                from .yolo_inference import YOLOInference
                inference = YOLOInference(
                    self.model_dir, device="cpu",
                    inference_size=0, use_masks=True,
                )
            else:
                from .mask_tracker_inference import MaskRCNNInference
                inference = MaskRCNNInference(
                    self.model_dir, device="cpu",
                    inference_size=0, use_masks=True,
                )
            inference.load_model()

            config = MaskInferenceConfig(
                confidence_threshold=self.confidence,
                max_detections=self.max_det,
                use_masks=True,
            )

            current_cap = None
            current_path = None

            for clip_idx, (video_path, start_frame) in enumerate(self.clip_positions):
                if self._stop_flag:
                    break

                if video_path != current_path:
                    if current_cap is not None:
                        current_cap.release()
                    current_cap = cv2.VideoCapture(video_path)
                    current_path = video_path
                    if hasattr(inference, "use_source"):     # its camera's flat-field / trial's ROI
                        inference.use_source(video_path)

                fps = current_cap.get(cv2.CAP_PROP_FPS) or 30.0
                frame_h = int(current_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frame_w = int(current_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                current_cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

                tracker = MultiObjectTracker(config)
                object_frames: dict = {}
                raw_frames = []

                for i in range(self.clip_length):
                    ret, frame = current_cap.read()
                    if not ret:
                        break
                    raw_frames.append(frame)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    detections = inference.predict(
                        frame_rgb, self.confidence, self.max_det,
                    )
                    fi = start_frame + i
                    matched = tracker.update(
                        detections, fi, fps, frame_hw=(frame_h, frame_w),
                    )
                    seen = set()
                    for obj_id, det in matched.items():
                        if obj_id not in object_frames:
                            object_frames[obj_id] = [None] * i
                        object_frames[obj_id].append(det)
                        seen.add(obj_id)
                    for obj_id in object_frames:
                        if obj_id not in seen:
                            object_frames[obj_id].append(None)

                # Save clip to disk
                clip_num = self.start_clip_num + clip_idx
                clip_id = f"clip_{clip_num:04d}"
                clip_dir = os.path.join(self.clips_base_dir, clip_id)
                os.makedirs(clip_dir, exist_ok=True)

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    os.path.join(clip_dir, "frames.mp4"),
                    fourcc, fps, (frame_w, frame_h),
                )
                for f in raw_frames:
                    writer.write(f)
                writer.release()

                mask_arrays = {}
                for obj_id, fdata in object_frames.items():
                    per_frame = []
                    for det in fdata:
                        if det is not None and det.get("mask") is not None:
                            per_frame.append(det["mask"].astype(bool))
                        else:
                            per_frame.append(
                                np.zeros((frame_h, frame_w), dtype=bool)
                            )
                    mask_arrays[f"obj_{obj_id}"] = np.stack(per_frame, axis=0)
                np.savez_compressed(
                    os.path.join(clip_dir, "masks.npz"), **mask_arrays,
                )

                objects = {}
                for obj_id in object_frames:
                    objects[str(obj_id)] = {"behavior": None, "color": None}
                meta = {
                    "clip_id": clip_id,
                    "source_video": video_path,
                    "start_frame": start_frame,
                    "clip_length": len(raw_frames),
                    "fps": fps,
                    "frame_width": frame_w,
                    "frame_height": frame_h,
                    "num_objects": len(object_frames),
                    "status": "pending",
                    "objects": objects,
                }
                with open(os.path.join(clip_dir, "meta.json"), "w") as f:
                    json.dump(meta, f, indent=2)

                self.clip_ready.emit(clip_idx, clip_dir)

            if current_cap is not None:
                current_cap.release()

            self.all_done.emit()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))


class _ClassifierTrainWorker(QThread):
    """Train a behavior classifier on composite images."""
    epoch_done = pyqtSignal(int, float, float, float)  # epoch, train_loss, val_loss, val_acc
    log_message = pyqtSignal(str)
    finished = pyqtSignal(object)  # summary dict
    error = pyqtSignal(str)

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self._stop_flag = False

    def request_stop(self):
        self._stop_flag = True

    def run(self):
        import platform
        _saved_fd = None
        _null_fd = None
        if platform.system() == "Darwin":
            try:
                _saved_fd = os.dup(2)
                _null_fd = os.open(os.devnull, os.O_WRONLY)
                os.dup2(_null_fd, 2)
            except OSError:
                _saved_fd = None
        try:
            self._train()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))
        finally:
            if _saved_fd is not None:
                os.dup2(_saved_fd, 2)
                os.close(_saved_fd)
            if _null_fd is not None:
                os.close(_null_fd)

    def _train(self):
        import time as _time
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset, random_split
        from torchvision import transforms, models

        from .behavior_classifier import (
            INPUT_KIND_SCENE, build_scene_model, classification_report,
            feature_stats, grouped_split, normalize_features,
        )
        from .silhouette_extractor import (
            PAIRWISE_FIELDS, load_clip_masks_npz, scene_sample_from_clip,
        )

        samples = self.config["samples"]
        labels = self.config["labels"]
        class_names = self.config["class_names"]
        epochs = self.config["epochs"]
        lr = self.config["lr"]
        batch_size = self.config["batch_size"]
        val_split = self.config["val_split"]
        augment = self.config["augment"]
        freeze_backbone = self.config.get("freeze_backbone", False)
        backbone = self.config["backbone"]
        output_dir = self.config["output_dir"]

        os.makedirs(output_dir, exist_ok=True)
        train_start = _time.time()

        self.log_message.emit(f"[Classifier] Output directory: {output_dir}")
        self.log_message.emit(
            f"[Classifier] Dataset: {len(samples)} labeled animals, "
            f"{len(class_names)} classes ({', '.join(class_names)})"
        )
        self.log_message.emit(
            f"[Classifier] Config: backbone={backbone}, epochs={epochs}, "
            f"lr={lr:.4f}, batch_size={batch_size}, val_split={val_split}, augment={augment}"
        )

        # Build every sample up front. A six-channel 128px composite is under
        # 100 kB, so a few hundred clips sit comfortably in memory, and doing
        # it here means the neighbour geometry is computed once rather than
        # once per epoch.
        self.log_message.emit("[Classifier] Building scene composites...")
        images: list = []
        vectors: list = []
        kept_labels: list = []
        kept_videos: list = []
        kept_clips: list = []
        n_social = 0
        cache: Dict[str, Dict] = {}
        for sample, label in zip(samples, labels):
            clip_dir = sample["clip_dir"]
            if self._stop_flag:
                break
            if clip_dir not in cache:
                cache[clip_dir] = load_clip_masks_npz(clip_dir)
            masks_dict = cache[clip_dir]
            if not masks_dict:
                continue
            obj_id = int(sample["obj_id"])
            if obj_id not in masks_dict:
                continue
            scene, vec = scene_sample_from_clip(
                masks_dict, obj_id, fps=sample.get("fps", 30.0),
            )
            images.append(scene)
            vectors.append(vec)
            kept_labels.append(label)
            kept_videos.append(sample.get("video") or "")
            kept_clips.append(clip_dir)
            if len(masks_dict) > 1:
                n_social += 1
        cache.clear()

        if len(images) < 2:
            raise RuntimeError(
                "Could not build training samples from the labeled clips. "
                "Check that each clip folder still contains masks.npz."
            )

        labels = kept_labels
        vectors = np.stack(vectors).astype(np.float32)
        self.log_message.emit(
            f"[Classifier] Built {len(images)} samples; {n_social} have a "
            f"neighbour in frame, {len(images) - n_social} are solo"
        )
        if n_social == 0:
            self.log_message.emit(
                "[Classifier] ⚠ No clip contains more than one animal. Social "
                "categories such as huddle or attack cannot be learned from "
                "solo clips — extract clips at moments with two animals."
            )

        class SceneDataset(Dataset):
            """Six-channel composite plus its whitened pairwise vector.

            Augmentation rotates and flips the image only. The pairwise
            entries are deliberately left alone because they are already
            invariant to it: distances do not change under rotation, and the
            angles are relative to the focal animal's own axis rather than to
            the frame.
            """

            def __init__(self, idxs, transform=None):
                self.idxs = list(idxs)
                self.transform = transform
                self.targets = [labels[i] for i in self.idxs]

            def __len__(self):
                return len(self.idxs)

            def __getitem__(self, k):
                i = self.idxs[k]
                img = torch.from_numpy(
                    images[i].astype(np.float32) / 255.0
                ).permute(2, 0, 1)
                if self.transform:
                    img = self.transform(img)
                return img, torch.from_numpy(normed[i]), labels[i]

        aug_transform = None
        if augment:
            aug_rotation = self.config.get("aug_rotation", 15)
            aug_list = []
            if aug_rotation >= 180:
                aug_list.append(transforms.RandomHorizontalFlip())
                aug_list.append(transforms.RandomVerticalFlip())
                aug_list.append(transforms.RandomRotation(180))
            elif aug_rotation > 0:
                aug_list.append(transforms.RandomHorizontalFlip())
                aug_list.append(transforms.RandomRotation(aug_rotation))
            if aug_list:
                aug_transform = transforms.Compose(aug_list)

        # Whole source videos are held out, never individual samples: the same
        # huddle seen from each of its two mice, or the next clip of the same
        # session, would otherwise sit on both sides of the split and score
        # memory of the session instead of recognition of the behaviour.
        train_idx, val_idx, split_info = grouped_split(
            labels, kept_videos, kept_clips, val_split,
            seed=int(self.config.get("split_seed", 0)),
        )
        if not train_idx:
            train_idx = val_idx[:]
            val_idx = []
        if val_idx:
            held = split_info["val_units"]
            if split_info["unit"] == "video":
                self.log_message.emit(
                    f"[Classifier] Validation: {len(held)} of "
                    f"{split_info['n_units']} source videos held out whole"
                )
                for v in held:
                    self.log_message.emit(f"[Classifier]   val video: {v}")
            else:
                self.log_message.emit(
                    f"[Classifier] ⚠ All clips come from one video, so validation "
                    f"holds out {len(held)} whole clips of that video. The score is "
                    f"optimistic: label clips from more videos for an honest one."
                )
        for c in split_info["train_only_classes"]:
            self.log_message.emit(
                f"[Classifier] ⚠ '{class_names[c]}' comes from a single "
                f"{split_info['unit']}, so it stays in training and is not validated."
            )
        for c in split_info["classes_without_val"]:
            if c not in split_info["train_only_classes"] and val_idx:
                self.log_message.emit(
                    f"[Classifier] ⚠ '{class_names[c]}' has no validation examples."
                )
        with open(os.path.join(output_dir, "split.json"), "w") as f:
            json.dump({
                "unit": split_info["unit"],
                "seed": split_info["seed"],
                "val_fraction": val_split,
                "val_units": split_info["val_units"],
                "per_class": {class_names[c]: v
                              for c, v in split_info["per_class"].items()},
                "train_only_classes": [class_names[c]
                                       for c in split_info["train_only_classes"]],
            }, f, indent=2)

        # Whitening statistics come from the training split alone, so the
        # validation score is not quietly inflated by having seen the
        # distribution of the data it is judging.
        feat_mean, feat_std = feature_stats(vectors[train_idx])
        normed = np.stack([
            normalize_features(v, feat_mean, feat_std) for v in vectors
        ]).astype(np.float32)

        train_ds = SceneDataset(train_idx, aug_transform)
        val_ds = SceneDataset(val_idx, None) if val_idx else None
        n_train = len(train_idx)
        n_val = len(val_idx)

        self.log_message.emit(
            f"[Classifier] Split: {n_train} train, {n_val} val "
            f"(held out by {split_info['unit']})"
        )

        n_classes = len(class_names)

        for cls_idx, cls_name in enumerate(class_names):
            c = split_info["per_class"].get(cls_idx, {"train": 0, "val": 0})
            self.log_message.emit(
                f"[Classifier]   {cls_name}: {c['train']} train, {c['val']} val")

        if n_train < 10 * n_classes:
            self.log_message.emit(
                f"[Classifier] ⚠ Small dataset: {n_train} train samples for {n_classes} classes. "
                f"Consider labeling more clips (aim for 10+ per class) for better results."
            )
        if n_val > 0 and n_val < n_classes:
            self.log_message.emit(
                f"[Classifier] ⚠ Val set ({n_val}) smaller than class count ({n_classes}). "
                f"Val metrics will be noisy."
            )

        # Batches of one break BatchNorm in train mode, and a stratified split
        # can easily leave a remainder of one on a small clip set.
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  drop_last=len(train_ds) % batch_size == 1)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False) if val_ds else None

        model = build_scene_model(
            backbone, n_classes, n_features=vectors.shape[1],
            freeze_backbone=freeze_backbone, in_channels=6,
        )

        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        model = model.to(device)
        n_total = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.log_message.emit(
            f"[Classifier] Model: {backbone} ({n_total:,} params, "
            f"{n_trainable:,} trainable) on {device.upper()}"
        )
        if freeze_backbone:
            self.log_message.emit(
                f"[Classifier] Backbone frozen — training only the classifier head"
            )
        self.log_message.emit(
            f"[Classifier] Optimizer: AdamW (lr={lr:.4f}, weight_decay=1e-4) + CosineAnnealingLR"
        )

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        best_val_loss = float("inf")
        patience_counter = 0
        early_stopping = self.config.get("early_stopping", True)
        patience = self.config.get("patience", 50) if early_stopping else epochs

        if early_stopping:
            self.log_message.emit(f"[Classifier] Starting training for {epochs} epochs (early stopping patience={patience})")
        else:
            self.log_message.emit(f"[Classifier] Starting training for {epochs} epochs (early stopping disabled)")
        best_epoch = 0
        all_train_losses = []
        all_val_losses = []
        best_val_acc = 0.0
        best_report = None
        epoch_metrics: list = []

        for epoch in range(1, epochs + 1):
            if self._stop_flag:
                self.log_message.emit("[Classifier] Training stopped by user.")
                break

            model.train()
            running_loss = 0.0
            n_batches = 0
            for imgs, feats, targets in train_loader:
                imgs = imgs.to(device)
                feats = feats.to(device)
                targets = targets.to(device)
                optimizer.zero_grad()
                outputs = model(imgs, feats)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                n_batches += 1
            scheduler.step()
            train_loss = running_loss / max(n_batches, 1)

            val_loss = 0.0
            val_acc = 0.0
            if val_loader is not None:
                model.eval()
                v_loss = 0.0
                y_true: list = []
                y_pred: list = []
                with torch.no_grad():
                    for imgs, feats, targets in val_loader:
                        imgs = imgs.to(device)
                        feats = feats.to(device)
                        targets = targets.to(device)
                        outputs = model(imgs, feats)
                        v_loss += criterion(outputs, targets).item()
                        y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
                        y_true.extend(targets.cpu().tolist())
                val_loss = v_loss / max(len(val_loader), 1)
                report = classification_report(y_true, y_pred, n_classes)
                val_acc = report["accuracy"]
                epoch_metrics.append(report)
                # Plain accuracy is mostly the commonest behaviour; balanced
                # accuracy and macro F1 weight every behaviour equally.
                scores = (f"val_acc={val_acc:.1%}  "
                          f"bal_acc={report['balanced_accuracy']:.1%}  "
                          f"macro_F1={report['macro_f1']:.2f}")

                all_val_losses.append(val_loss)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_val_acc = val_acc
                    best_report = report
                    patience_counter = 0
                    torch.save(model.state_dict(),
                               os.path.join(output_dir, "best_classifier.pth"))
                    self.log_message.emit(
                        f"[Classifier] Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  "
                        f"val_loss={val_loss:.4f}  {scores}  ★ best"
                    )
                else:
                    patience_counter += 1
                    self.log_message.emit(
                        f"[Classifier] Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  "
                        f"val_loss={val_loss:.4f}  {scores}  "
                        f"(patience {patience_counter}/{patience})"
                    )
            else:
                torch.save(model.state_dict(),
                           os.path.join(output_dir, "best_classifier.pth"))
                self.log_message.emit(
                    f"[Classifier] Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}"
                )

            all_train_losses.append(train_loss)
            self.epoch_done.emit(epoch, train_loss, val_loss, val_acc)

            if patience_counter >= patience:
                self.log_message.emit(
                    f"[Classifier] Early stopping at epoch {epoch} "
                    f"(val loss did not improve for {patience} epochs)"
                )
                break

        elapsed = _time.time() - train_start
        final_epoch = epoch if not self._stop_flag else epoch - 1

        torch.save(model.state_dict(),
                   os.path.join(output_dir, "last_classifier.pth"))
        config_out = {
            "backbone": backbone,
            "class_names": class_names,
            "n_classes": n_classes,
            "input_size": 128,
            "epochs_trained": final_epoch,
            # Marks this as a scene-aware checkpoint. Inference falls back to
            # the legacy single-silhouette path when it is absent.
            "input_kind": INPUT_KIND_SCENE,
            "in_channels": 6,
            "feature_fields": list(PAIRWISE_FIELDS),
            "feature_mean": feat_mean,
            "feature_std": feat_std,
            "n_social_samples": n_social,
        }
        with open(os.path.join(output_dir, "classifier_config.json"), "w") as f:
            json.dump(config_out, f, indent=2)

        # Save per-epoch training log
        import csv as _csv
        log_path = os.path.join(output_dir, "training_log.csv")
        with open(log_path, "w", newline="") as lf:
            writer = _csv.writer(lf)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_acc",
                             "val_balanced_acc", "val_macro_f1"])
            for ei in range(len(all_train_losses)):
                row = [ei + 1, f"{all_train_losses[ei]:.6f}"]
                if ei < len(all_val_losses) and ei < len(epoch_metrics):
                    m = epoch_metrics[ei]
                    row += [f"{all_val_losses[ei]:.6f}", f"{m['accuracy']:.4f}",
                            f"{m['balanced_accuracy']:.4f}", f"{m['macro_f1']:.4f}"]
                else:
                    row += ["", "", "", ""]
                writer.writerow(row)

        # Per-behaviour scores at the best epoch: the confusion matrix (rows
        # are the labelled behaviour, columns what the model said) shows which
        # behaviours it mixes up, which one accuracy figure cannot.
        per_class_out = None
        if best_report is not None:
            cm = best_report["confusion"]
            with open(os.path.join(output_dir, "val_confusion.csv"), "w",
                      newline="") as cf:
                cw = _csv.writer(cf)
                cw.writerow(["labelled / predicted"] + list(class_names))
                for ci, cname in enumerate(class_names):
                    cw.writerow([cname] + [int(x) for x in cm[ci]])

            def _num(x):
                return None if x != x else round(float(x), 4)  # NaN -> null

            per_class_out = {
                cname: {
                    "n_val": int(best_report["support"][ci]),
                    "precision": _num(best_report["precision"][ci]),
                    "recall": _num(best_report["recall"][ci]),
                    "f1": _num(best_report["f1"][ci]),
                }
                for ci, cname in enumerate(class_names)
            }

        # Save training summary
        summary_out = {
            "backbone": backbone,
            "class_names": class_names,
            "n_classes": n_classes,
            "epochs_trained": final_epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
            "best_val_acc": best_val_acc,
            "final_train_loss": all_train_losses[-1] if all_train_losses else None,
            "final_val_loss": all_val_losses[-1] if all_val_losses else None,
            "training_time_sec": round(elapsed, 1),
            "device": str(device),
            "learning_rate": lr,
            "batch_size": batch_size,
            "n_train": n_train,
            "n_val": n_val,
            "val_held_out_by": split_info["unit"],
            "best_val_balanced_acc": (best_report["balanced_accuracy"]
                                      if best_report else None),
            "best_val_macro_f1": best_report["macro_f1"] if best_report else None,
            "val_per_class": per_class_out,
            "early_stopping": early_stopping,
        }
        with open(os.path.join(output_dir, "training_summary.json"), "w") as sf:
            json.dump(summary_out, sf, indent=2)

        self.log_message.emit("─" * 60)
        self.log_message.emit(
            f"[Classifier] Training complete: {final_epoch} epochs in {elapsed:.1f}s "
            f"({elapsed / max(final_epoch, 1):.2f}s/epoch)"
        )
        if best_epoch > 0:
            self.log_message.emit(
                f"[Classifier] Best model: epoch {best_epoch}  "
                f"val_loss={best_val_loss:.4f}  val_acc={best_val_acc:.1%}"
            )
        if per_class_out:
            self.log_message.emit(
                f"[Classifier] Per behaviour at the best epoch "
                f"(balanced acc {best_report['balanced_accuracy']:.1%}, "
                f"macro F1 {best_report['macro_f1']:.2f}):"
            )
            for cname, m in per_class_out.items():
                if m["n_val"] == 0:
                    self.log_message.emit(f"[Classifier]   {cname}: not validated")
                    continue
                prec = "-" if m["precision"] is None else f"{m['precision']:.2f}"
                self.log_message.emit(
                    f"[Classifier]   {cname}: recall {m['recall']:.2f}  "
                    f"precision {prec}  F1 {m['f1']:.2f}  (n={m['n_val']})"
                )
            self.log_message.emit(
                "[Classifier] Confusion matrix: val_confusion.csv")

        if all_train_losses and all_val_losses:
            final_train = all_train_losses[-1]
            final_val = all_val_losses[-1]
            if final_val > 2 * final_train and final_train < 0.1:
                self.log_message.emit(
                    f"[Classifier] ⚠ Overfitting detected: train loss ({final_train:.4f}) "
                    f"is much lower than val loss ({final_val:.4f}). "
                    f"Try: more training data, enable augmentation, or use a smaller backbone."
                )
            if best_val_acc < 0.5 and n_val > 0:
                self.log_message.emit(
                    f"[Classifier] ⚠ Low val accuracy ({best_val_acc:.1%}). "
                    f"The model may not have enough data to learn meaningful patterns. "
                    f"Try labeling more clips (aim for 20+ per class)."
                )
        if len(all_train_losses) >= 3:
            first_third = all_train_losses[:len(all_train_losses) // 3]
            last_third = all_train_losses[-(len(all_train_losses) // 3):]
            if first_third and last_third:
                early_avg = sum(first_third) / len(first_third)
                late_avg = sum(last_third) / len(last_third)
                if early_avg > 0 and (early_avg - late_avg) / early_avg < 0.1:
                    self.log_message.emit(
                        f"[Classifier] ⚠ Train loss did not drop meaningfully "
                        f"(early avg: {early_avg:.4f}, late avg: {late_avg:.4f}). "
                        f"Consider: labeling more clips, increasing learning rate, "
                        f"or checking that composite images look correct."
                    )

        self.log_message.emit(f"[Classifier] Saved: best_classifier.pth, last_classifier.pth, classifier_config.json")
        self.log_message.emit(f"[Classifier] Output: {output_dir}")

        self.finished.emit({
            "output_dir": output_dir,
            "epochs_trained": final_epoch,
            "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
            "class_names": class_names,
        })


class _SilhouetteExtractionWorker(QThread):
    progress = pyqtSignal(int, int, str)  # frame_idx, total_frames, video_name
    video_done = pyqtSignal(str, int)  # video_name, num_tracks
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, model_dir, video_paths, output_dir, confidence, max_det):
        super().__init__()
        self.model_dir = model_dir
        self.video_paths = list(video_paths)
        self.output_dir = output_dir
        self.confidence = confidence
        self.max_det = max_det
        self._stop_flag = False

    def request_stop(self):
        self._stop_flag = True

    def run(self):
        try:
            from .silhouette_extractor import SilhouetteExtractor

            extractor = SilhouetteExtractor(self.model_dir)
            extractor.load_model()

            for vpath in self.video_paths:
                if self._stop_flag:
                    break
                vname = os.path.basename(vpath)
                result = extractor.extract_video(
                    vpath,
                    self.output_dir,
                    confidence_threshold=self.confidence,
                    max_detections=self.max_det,
                    progress=lambda f, t: self.progress.emit(f, t, vname),
                    should_stop=lambda: self._stop_flag,
                )
                self.video_done.emit(vname, result["num_tracks"])

            self.finished.emit()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))


class LiveLossPlot(QWidget):
    """Real-time training loss and validation mAP plot for segmentation.

    Matches the ClassifierLossPlot style: train loss, best loss, and
    mAP50 (mask) on a secondary axis — three clean lines.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._iterations = []
        self._losses = []
        self._best_losses = []
        self._map_iters = []
        self._map_vals = []
        self._total = 100

        try:
            import matplotlib
            matplotlib.use("Qt5Agg")
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            from matplotlib.figure import Figure

            self._fig = Figure(figsize=(8, 4), dpi=100)
            self._fig.patch.set_facecolor("#1e1e1e")
            self._ax = self._fig.add_subplot(111)
            self._setup_axes()
            self._train_line, = self._ax.plot([], [], color="#2979ff", linewidth=1.8,
                                              label="Train loss")
            self._best_line, = self._ax.plot([], [], color="#ff9800", linewidth=1.8,
                                             linestyle="--", label="Best loss")
            self._ax2 = self._ax.twinx()
            self._ax2.yaxis.set_label_position("right")
            self._ax2.yaxis.tick_right()
            self._ax2.set_ylabel("mAP", color="#66bb6a")
            self._ax2.tick_params(axis="y", colors="#66bb6a")
            self._ax2.set_ylim(0, 1.05)
            self._ax2.spines["right"].set_color("#66bb6a")
            self._map_line, = self._ax2.plot([], [], color="#66bb6a", linewidth=1.4,
                                             marker="o", markersize=3,
                                             label="Val mAP50")
            all_handles = [self._train_line, self._best_line, self._map_line]
            all_labels = [h.get_label() for h in all_handles]
            self._ax.legend(all_handles, all_labels,
                            loc="upper right", fontsize=8,
                            facecolor="#2b2b2b", edgecolor="#555555",
                            labelcolor="#cccccc", framealpha=0.9)
            self._fig.subplots_adjust(right=0.88, bottom=0.15)
            self._canvas = FigureCanvasQTAgg(self._fig)
            self._has_mpl = True
        except ImportError:
            self._canvas = QLabel("matplotlib not installed — loss values shown below")
            self._canvas.setAlignment(Qt.AlignCenter)
            self._canvas.setStyleSheet("color: #cccccc; font-size: 13px;")
            self._has_mpl = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas, 1)

        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet("color: #cccccc; font-size: 11px;")
        self._lbl_status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._lbl_status)

    def _setup_axes(self):
        self._ax.set_facecolor("#1e1e1e")
        self._ax.set_xlabel("Epoch", color="#cccccc")
        self._ax.set_ylabel("Loss (log scale)", color="#cccccc")
        self._ax.set_title("Segmentation Training", color="#cccccc", fontsize=11)
        self._ax.set_yscale("log")
        self._ax.tick_params(colors="#999999")
        for spine in self._ax.spines.values():
            spine.set_color("#555555")
        self._ax.set_xlim(0, 10)

    def reset(self, total_iterations: int):
        self._iterations.clear()
        self._losses.clear()
        self._best_losses.clear()
        self._map_iters.clear()
        self._map_vals.clear()
        self._total = total_iterations
        self._lbl_status.setText("Waiting for first epoch...")
        if self._has_mpl:
            self._ax.cla()
            self._ax2.cla()
            self._ax2.yaxis.set_label_position("right")
            self._ax2.yaxis.tick_right()
            self._ax2.set_ylabel("mAP", color="#66bb6a")
            self._ax2.tick_params(axis="y", colors="#66bb6a")
            self._ax2.set_ylim(0, 1.05)
            self._ax2.spines["right"].set_color("#66bb6a")
            self._setup_axes()
            self._train_line, = self._ax.plot([], [], color="#2979ff", linewidth=1.8,
                                              label="Train loss")
            self._best_line, = self._ax.plot([], [], color="#ff9800", linewidth=1.8,
                                             linestyle="--", label="Best loss")
            self._map_line, = self._ax2.plot([], [], color="#66bb6a", linewidth=1.4,
                                             marker="o", markersize=3,
                                             label="Val mAP50")
            all_handles = [self._train_line, self._best_line, self._map_line]
            all_labels = [h.get_label() for h in all_handles]
            self._ax.legend(all_handles, all_labels,
                            loc="upper right", fontsize=8,
                            facecolor="#2b2b2b", edgecolor="#555555",
                            labelcolor="#cccccc", framealpha=0.9)
            self._canvas.draw_idle()

    def add_point(self, iteration: int, loss: float, metrics: dict = None):
        self._iterations.append(iteration)
        self._losses.append(loss)

        best = metrics.get("best_loss", loss) if metrics else loss
        self._best_losses.append(best)

        parts = [f"Epoch {iteration}/{self._total}    Loss: {loss:.4f}"]
        map50 = None
        if metrics:
            map50 = metrics.get("mAP50(M)") or metrics.get("mAP50(B)")
            if map50 is not None:
                parts.append(f"mAP50: {map50:.3f}")
        self._lbl_status.setText("    ".join(parts))

        if not self._has_mpl:
            return

        self._train_line.set_data(self._iterations, self._losses)
        self._best_line.set_data(self._iterations, self._best_losses)

        if map50 is not None:
            self._map_iters.append(iteration)
            self._map_vals.append(map50)
            self._map_line.set_data(self._map_iters, self._map_vals)

        self._ax.set_xlim(0, max(iteration * 1.1, 10))
        positive = [v for v in self._losses + self._best_losses if v > 0]
        if positive:
            y_min = min(positive) * 0.5
            y_max = max(positive) * 2.0
            self._ax.set_ylim(y_min, y_max)
        self._canvas.draw_idle()


class ClassifierLossPlot(QWidget):
    """Real-time training/validation loss and accuracy plot for the behavior classifier."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._epochs = []
        self._train_losses = []
        self._val_losses = []
        self._val_accs = []
        self._total = 50

        try:
            import matplotlib
            matplotlib.use("Qt5Agg")
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            from matplotlib.figure import Figure

            self._fig = Figure(figsize=(8, 4), dpi=100)
            self._fig.patch.set_facecolor("#1e1e1e")
            self._ax = self._fig.add_subplot(111)
            self._setup_axes()
            self._train_line, = self._ax.plot([], [], color="#2979ff", linewidth=1.8,
                                              label="Train loss")
            self._val_line, = self._ax.plot([], [], color="#ff9800", linewidth=1.8,
                                            linestyle="--", label="Val loss")
            self._ax2 = self._ax.twinx()
            self._ax2.yaxis.set_label_position("right")
            self._ax2.yaxis.tick_right()
            self._ax2.set_ylabel("Accuracy", color="#66bb6a")
            self._ax2.tick_params(axis="y", colors="#66bb6a")
            self._ax2.set_ylim(0, 1.05)
            self._ax2.spines["right"].set_color("#66bb6a")
            self._acc_line, = self._ax2.plot([], [], color="#66bb6a", linewidth=1.4,
                                             marker="o", markersize=3,
                                             label="Val accuracy")
            all_handles = [self._train_line, self._val_line, self._acc_line]
            all_labels = [h.get_label() for h in all_handles]
            self._ax.legend(all_handles, all_labels,
                            loc="upper right", fontsize=8,
                            facecolor="#2b2b2b", edgecolor="#555555",
                            labelcolor="#cccccc", framealpha=0.9)
            self._fig.subplots_adjust(right=0.88, bottom=0.15)
            self._canvas = FigureCanvasQTAgg(self._fig)
            self._has_mpl = True
        except ImportError:
            self._canvas = QLabel("matplotlib not installed — loss values shown below")
            self._canvas.setAlignment(Qt.AlignCenter)
            self._canvas.setStyleSheet("color: #cccccc; font-size: 13px;")
            self._has_mpl = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas, 1)
        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet("color: #cccccc; font-size: 11px;")
        self._lbl_status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._lbl_status)

    def _setup_axes(self):
        self._ax.set_facecolor("#1e1e1e")
        self._ax.set_xlabel("Epoch", color="#cccccc")
        self._ax.set_ylabel("Loss", color="#cccccc")
        self._ax.set_title("Classifier Training", color="#cccccc", fontsize=11)
        self._ax.tick_params(colors="#999999")
        for spine in self._ax.spines.values():
            spine.set_color("#555555")
        self._ax.set_xlim(0, 10)

    def reset(self, total_epochs: int):
        self._epochs.clear()
        self._train_losses.clear()
        self._val_losses.clear()
        self._val_accs.clear()
        self._total = total_epochs
        self._lbl_status.setText("Waiting for first epoch...")
        if self._has_mpl:
            self._ax.cla()
            self._ax2.cla()
            self._ax2.yaxis.set_label_position("right")
            self._ax2.yaxis.tick_right()
            self._ax2.set_ylabel("Accuracy", color="#66bb6a")
            self._ax2.tick_params(axis="y", colors="#66bb6a")
            self._ax2.set_ylim(0, 1.05)
            self._ax2.spines["right"].set_color("#66bb6a")
            self._setup_axes()
            self._train_line, = self._ax.plot([], [], color="#2979ff", linewidth=1.8,
                                              label="Train loss")
            self._val_line, = self._ax.plot([], [], color="#ff9800", linewidth=1.8,
                                            linestyle="--", label="Val loss")
            self._acc_line, = self._ax2.plot([], [], color="#66bb6a", linewidth=1.4,
                                             marker="o", markersize=3,
                                             label="Val accuracy")
            all_handles = [self._train_line, self._val_line, self._acc_line]
            all_labels = [h.get_label() for h in all_handles]
            self._ax.legend(all_handles, all_labels,
                            loc="upper right", fontsize=8,
                            facecolor="#2b2b2b", edgecolor="#555555",
                            labelcolor="#cccccc", framealpha=0.9)
            self._canvas.draw_idle()

    def add_point(self, epoch: int, train_loss: float,
                  val_loss: float = None, val_acc: float = None):
        self._epochs.append(epoch)
        self._train_losses.append(train_loss)

        parts = [f"Epoch {epoch}/{self._total}    Train loss: {train_loss:.4f}"]
        if val_loss is not None:
            self._val_losses.append(val_loss)
            parts.append(f"Val loss: {val_loss:.4f}")
        if val_acc is not None:
            self._val_accs.append(val_acc)
            parts.append(f"Val acc: {val_acc:.1%}")
        self._lbl_status.setText("    ".join(parts))

        if not self._has_mpl:
            return

        self._train_line.set_data(self._epochs, self._train_losses)
        if self._val_losses:
            val_epochs = self._epochs[-len(self._val_losses):]
            self._val_line.set_data(val_epochs, self._val_losses)
        if self._val_accs:
            acc_epochs = self._epochs[-len(self._val_accs):]
            self._acc_line.set_data(acc_epochs, self._val_accs)

        self._ax.set_xlim(0, max(epoch * 1.1, 10))
        all_losses = self._train_losses + self._val_losses
        y_max = max(all_losses) * 1.1 + 0.01 if all_losses else 1.0
        self._ax.set_ylim(0, y_max)
        self._canvas.draw_idle()


class TrainingSamplePreview(QWidget):
    """Shows sample validation predictions during/after training.

    Displays a grid of annotated images so the user can visually assess
    model quality without leaving the Training tab.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._images: List[QPixmap] = []
        self._labels: List[str] = []
        self.setMinimumHeight(100)

    def clear(self):
        self._images.clear()
        self._labels.clear()
        self.update()

    def set_images(self, images_rgb: list, labels: list = None):
        """Set a list of (numpy RGB image) to display in a grid."""
        self._images.clear()
        self._labels = labels or []
        for img_rgb in images_rgb:
            h, w = img_rgb.shape[:2]
            bpl = 3 * w
            qimg = QImage(img_rgb.data, w, h, bpl, QImage.Format_RGB888)
            self._images.append(QPixmap.fromImage(qimg.copy()))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(30, 30, 30))

        if not self._images:
            painter.setPen(QColor(100, 100, 100))
            painter.drawText(
                self.rect(), Qt.AlignCenter,
                "Sample predictions will appear here during training"
            )
            painter.end()
            return

        n = len(self._images)
        cols = min(n, max(1, self.width() // 200))
        rows = (n + cols - 1) // cols
        cell_w = self.width() // cols
        cell_h = self.height() // rows
        margin = 4

        for i, pm in enumerate(self._images):
            r, c = divmod(i, cols)
            x = c * cell_w + margin
            y = r * cell_h + margin
            avail_w = cell_w - 2 * margin
            avail_h = cell_h - 2 * margin - 16  # room for label
            scaled = pm.scaled(
                avail_w, avail_h, Qt.KeepAspectRatio, Qt.SmoothTransformation,
            )
            dx = x + (avail_w - scaled.width()) // 2
            dy = y + (avail_h - scaled.height()) // 2
            painter.drawPixmap(dx, dy, scaled)

            if i < len(self._labels):
                painter.setPen(QColor(180, 180, 180))
                font = painter.font()
                font.setPixelSize(10)
                painter.setFont(font)
                painter.drawText(
                    x, y + avail_h + 2, avail_w, 14,
                    Qt.AlignCenter, self._labels[i],
                )

        painter.end()


class FrameExtractWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(list)
    error = pyqtSignal(str)

    # PNG compression is CPU-heavy; level 1 is much faster than the default
    # with only a modest size increase (frames stay lossless for annotation).
    _PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 1]

    def __init__(self, video_paths, output_dir, method, count, max_workers=None):
        super().__init__()
        self.video_paths = list(video_paths)
        self.output_dir = output_dir
        self.method = method
        self.count = count
        if max_workers is None:
            # Extraction is decode + I/O bound; cv2 releases the GIL, so real
            # parallelism is possible. Cap so we don't thrash a network share.
            max_workers = max(1, min(8, (os.cpu_count() or 4)))
        self.max_workers = max_workers

    @staticmethod
    def _compute_indices(total_frames: int, method: int, n: int) -> List[int]:
        if total_frames <= 0:
            return []
        if method == 0:  # uniform sample
            if n >= total_frames:
                return list(range(total_frames))
            step = total_frames / n
            return [int(i * step) for i in range(n)]
        elif method == 1:  # random sample
            n = min(n, total_frames)
            return sorted(random.sample(range(total_frames), n))
        elif method == 2:  # every Nth frame
            return list(range(0, total_frames, max(1, n)))
        return []

    @staticmethod
    def _diverse_indices(cap, total_frames: int, n: int) -> List[int]:
        """Pick n visually diverse frames via k-means over downscaled pixels.

        Long fixed-camera recordings (e.g. open field) yield hundreds of
        near-identical uniform samples; clustering a candidate pool and taking
        one frame per cluster covers distinct postures/positions instead.
        """
        if total_frames <= 0:
            return []
        n = min(n, total_frames)
        # Candidate pool: 8x oversampled, capped so seeks stay cheap.
        n_cand = min(total_frames, max(n * 8, n + 1), 240)
        step = total_frames / n_cand
        candidates = sorted({int(i * step) for i in range(n_cand)})

        feats, kept = [], []
        for fidx in candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ret, frame = cap.read()
            if not ret:
                continue
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)
            feats.append(g.astype(np.float32).ravel() / 255.0)
            kept.append(fidx)
        if len(kept) <= n:
            return kept

        from sklearn.cluster import KMeans
        X = np.asarray(feats)
        km = KMeans(n_clusters=n, n_init=4, random_state=0).fit(X)
        picks = []
        for c in range(n):
            members = np.where(km.labels_ == c)[0]
            if len(members) == 0:
                continue
            dists = np.linalg.norm(X[members] - km.cluster_centers_[c], axis=1)
            picks.append(kept[members[int(np.argmin(dists))]])
        return sorted(set(picks))

    def _process_one(self, vpath):
        """Open a single video, compute its frame indices, and extract them.

        Runs in a worker-pool thread; each thread owns its own VideoCapture.
        Returns (saved_items, skipped_count).
        """
        saved = []
        skipped = 0
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            return saved, skipped
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            stem = Path(vpath).stem
            if self.method == 3:
                indices = self._diverse_indices(cap, total, self.count)
            else:
                indices = self._compute_indices(total, self.method, self.count)
            for fidx in indices:
                fname = f"{stem}_frame_{fidx:06d}.png"
                out_path = os.path.join(self.output_dir, fname)
                if os.path.exists(out_path):
                    # Don't overwrite existing frames
                    saved.append((vpath, fidx, out_path))
                    skipped += 1
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, frame = cap.read()
                if ret:
                    cv2.imwrite(out_path, frame, self._PNG_PARAMS)
                    saved.append((vpath, fidx, out_path))
        finally:
            cap.release()
        return saved, skipped

    def run(self):
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            saved = []
            skipped = 0
            total_videos = len(self.video_paths)
            done = 0
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_workers
            ) as ex:
                futures = {
                    ex.submit(self._process_one, vp): vp
                    for vp in self.video_paths
                }
                for fut in concurrent.futures.as_completed(futures):
                    try:
                        vid_saved, vid_skipped = fut.result()
                        saved.extend(vid_saved)
                        skipped += vid_skipped
                    except Exception as e:
                        print(f"[MTT] Extraction failed for "
                              f"{futures[fut]}: {e}")
                    done += 1
                    self.progress.emit(done, total_videos)
            if skipped:
                print(f"[MTT] Skipped {skipped} existing frames")
            self.finished.emit(saved)
        except Exception as e:
            self.error.emit(str(e))


class SystemProfileWorker(QThread):
    """Detect hardware in the background so startup isn't blocked.

    detect_system_profile() spawns PowerShell subprocesses and imports torch
    (to check CUDA), which together cost several seconds. Running it on the
    main thread froze the window at launch, so we do it off-thread and apply
    the recommended Inference defaults once it finishes.
    """
    finished = pyqtSignal(dict)

    def run(self):
        try:
            from .mask_tracker_inference import detect_system_profile
            profile = detect_system_profile()
        except Exception:
            return
        self.finished.emit(profile)


# ======================================================================
# Main window
# ======================================================================
class MaskTrackerWindow(QMainWindow):
    BASE_TITLE = "Mask Tracker"

    def __init__(self):
        super().__init__()
        self.setWindowTitle(self.BASE_TITLE)
        self._fit_to_screen()
        # Labeling keys reach the frame whatever was clicked last (see
        # eventFilter).
        QApplication.instance().installEventFilter(self)
        self.setStyleSheet(DARK_STYLESHEET)

        self._project_dir: Optional[str] = None
        self._project_config: Dict = {}

        # Two different things that used to share one list.
        #
        # video_paths is the Mask tab's *working set*: what you are browsing
        # to extract frames from. It is user-curated and per-tab.
        #
        # _source_videos is the project's *registry*: every video that ever
        # contributed an extracted frame or a behavior clip. It is never
        # curated by hand, only appended to, and it is what provenance and
        # relinking resolve against. Keeping them separate is what stops
        # Remove Selected from silently orphaning the frames cut from a video.
        self.video_paths: List[str] = []
        self._source_videos: List[str] = []
        self.current_video_idx: int = -1
        self._video_cap: Optional[cv2.VideoCapture] = None
        self._video_frame_count: int = 0
        self._video_fps: float = 30.0
        self._video_frame_idx: int = 0
        self._annot_in_video_mode: bool = False
        # Which file _video_cap holds, and the index its next read() returns
        # (-1 = unknown), so sequential stepping can skip the seek.
        self._video_cap_path: Optional[str] = None
        self._video_cap_pos: int = -1
        # Recently decoded frames of that file (index -> BGR), so stepping
        # back is not a keyframe seek per press; see _read_video_frame.
        self._video_frame_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

        # Timeline under the preview: the video its ticks belong to, and the
        # queue row behind each tick so Space can open that frame.
        self._scrubber_vpath: Optional[str] = None
        self._scrubber_rows: Dict[int, int] = {}
        self._scrubber_refresh_pending = False

        self._extracted_frames: List[Tuple[str, int, str]] = []
        self.current_frame_idx: int = -1
        self._output_dir: Optional[str] = None
        self._skip_delete_frame_warning: bool = False
        # Frame filenames the queue is limited to (--focus), None = every frame
        # in training_frames/.
        self._focus_names: Optional[set] = None
        # Started from the command line: opening a project must not stop at a
        # question nobody is there to answer.
        self._launched: bool = False
        # YOLO input size for the next run; None = the 640 default.
        self._imgsz_override: Optional[int] = None
        self._mosaic_override: Optional[float] = None
        self._copy_paste_override: Optional[float] = None

        self._segmenter = None
        self._sam2_worker: Optional[SAM2LoadWorker] = None
        self._predict_worker: Optional[SAM2PredictWorker] = None
        self._image_set = False
        self._ai_enabled = False

        self._inference_worker: Optional[InferenceWorker] = None
        self._track_model_dirs: List[Optional[str]] = []
        self._cls_model_dirs: List[str] = []
        self._behavior_model_dirs: List[Optional[str]] = []

        from .mask_tracker_annotator import COCOAnnotationManager
        self._coco = COCOAnnotationManager()
        self._categories: List[str] = []
        self._last_used_category: str = ""

        # Undo/redo over annotation operations (Mask tab only)
        self._undo_stack: List[Dict] = []
        self._redo_stack: List[Dict] = []

        self._build_menu_bar()
        self._build_ui()
        self._update_nav_state()

        # Tab activity animation — pixel-art running mouse on right side
        self._mouse_pixmaps = self._build_mouse_sprites()
        self._tab_anim_tick = 0
        self._mouse_active = {}  # track which tabs currently show the mouse
        self._tab_anim_timer = QTimer(self)
        self._tab_anim_timer.timeout.connect(self._update_tab_animations)
        self._tab_anim_timer.start(150)

    #: Keys that act on the frame being labeled, whichever widget has focus.
    _LABELING_KEYS = (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_N,
                      Qt.Key_B, Qt.Key_E, Qt.Key_M, Qt.Key_U, Qt.Key_S, Qt.Key_A,
                      Qt.Key_P, Qt.Key_X, Qt.Key_R, Qt.Key_D, Qt.Key_Delete,
                      Qt.Key_V, Qt.Key_F, Qt.Key_L, Qt.Key_Escape)

    def eventFilter(self, obj, event):
        """Send the labeling keys to the preview from anywhere in this window.

        Keys only reach the widget with keyboard focus. After a click on the
        Mark as Empty Frame button, the frame list or any other control, Space
        pressed that control (unmarking the frame it had just marked) or did
        nothing, instead of moving to the next frame. Text entry -- spin boxes,
        line edits, editable combos -- keeps its keys.
        """
        if (event.type() == event.KeyPress and isinstance(obj, QWidget)
                and obj is not self.preview and obj.window() is self
                and event.key() in self._LABELING_KEYS
                and self.tab_widget.currentIndex() == 0
                and self.preview.annotation_keys_enabled
                and not isinstance(obj, (QLineEdit, QAbstractSpinBox, QTextEdit))
                and not (isinstance(obj, QComboBox) and obj.isEditable())):
            self.preview.setFocus(Qt.OtherFocusReason)
            self.preview.keyPressEvent(event)
            return True
        # Left/Right scrub the source video from anywhere on the Mask tab: the frame
        # list (focused after a click or at startup) used to swallow them.
        if (event.type() == event.KeyPress and isinstance(obj, QWidget)
                and obj is not self and obj.window() is self
                and event.key() in (Qt.Key_Left, Qt.Key_Right)
                and self.tab_widget.currentIndex() == 0
                and not isinstance(obj, (QLineEdit, QAbstractSpinBox, QTextEdit,
                                         QAbstractSlider))
                and not (isinstance(obj, QComboBox) and obj.isEditable())):
            self.keyPressEvent(event)
            return True
        return super().eventFilter(obj, event)

    def _on_e_key(self):
        """E: mark the queue frame empty; in a source video, extract the frame."""
        if self._annot_in_video_mode and self._video_cap is not None:
            self._extract_frame_from_video()
        else:
            self._toggle_empty_frame()

    def _fit_to_screen(self):
        """Open at 90% of the screen's free area (at least 1400 x 900 where it
        fits) and never larger than the screen: the fixed 1400 x 900 with a
        1100 x 750 minimum hung off the bottom of a 768-px laptop screen and
        left most of a 1920 x 1080 one unused."""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.setMinimumSize(1100, 750)
            self.resize(1400, 900)
            return
        avail = screen.availableGeometry()
        self.setMinimumSize(min(1100, avail.width()), min(750, avail.height()))
        w = min(avail.width(), max(1400, int(avail.width() * 0.9)))
        h = min(avail.height(), max(900, int(avail.height() * 0.9)))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2,
                  avail.y() + (avail.height() - h) // 2)

    @staticmethod
    def _build_mouse_sprites() -> list:
        """Generate 4 frames of a running mouse as 16x16 QPixmaps."""
        frames = []
        sz = 16
        leg_poses = [
            (2, 2, -2, 1),
            (1, 3, -1, 3),
            (-1, 1, 2, 2),
            (0, 3, 0, 3),
        ]
        body_color = QColor(200, 200, 200)
        ear_color = QColor(255, 180, 180)
        leg_color = QColor(180, 180, 180)
        tail_color = QColor(170, 170, 170)
        eye_color = QColor(40, 40, 40)

        for fdx, fdy, bdx, bdy in leg_poses:
            pix = QPixmap(sz, sz)
            pix.fill(QColor(0, 0, 0, 0))
            p = QPainter(pix)
            p.setRenderHint(QPainter.Antialiasing)

            p.setPen(QPen(tail_color, 1.2))
            tail = QPainterPath()
            tail.moveTo(2, 8)
            tail.cubicTo(0, 5, 1, 2, 3, 3)
            p.drawPath(tail)

            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(body_color))
            p.drawEllipse(3, 5, 9, 6)
            p.drawEllipse(10, 4, 5, 5)

            p.setBrush(QBrush(ear_color))
            p.drawEllipse(11, 2, 3, 3)
            p.drawEllipse(13, 3, 3, 3)

            p.setBrush(QBrush(eye_color))
            p.drawEllipse(13, 5, 2, 2)

            p.setPen(QPen(leg_color, 1.3))
            p.drawLine(10, 10, int(10 + fdx), int(10 + fdy))
            p.drawLine(5, 10, int(5 + bdx), int(10 + bdy))

            p.end()
            frames.append(pix)
        return frames

    def _update_tab_animations(self):
        self._tab_anim_tick = (self._tab_anim_tick + 1) % len(self._mouse_pixmaps)
        pixmap = self._mouse_pixmaps[self._tab_anim_tick]

        active_map = {
            0: (  # Segmentation (mask model training)
                (hasattr(self, "_train_worker")
                 and self._train_worker is not None
                 and self._train_worker.isRunning())
                or (hasattr(self, "_post_infer_worker")
                    and self._post_infer_worker is not None
                    and self._post_infer_worker.isRunning())
            ),
            1: (  # Classification
                (hasattr(self, "_clip_extract_worker")
                 and self._clip_extract_worker is not None
                 and self._clip_extract_worker.isRunning())
                or (hasattr(self, "_batch_worker")
                    and self._batch_worker is not None
                    and self._batch_worker.isRunning())
                or (hasattr(self, "_cls_train_worker")
                    and self._cls_train_worker is not None
                    and self._cls_train_worker.isRunning())
            ),
            2: (  # Inference
                hasattr(self, "_inference_worker")
                and self._inference_worker is not None
                and self._inference_worker.isRunning()
            ),
        }

        tab_bar = self.tab_widget.tabBar()
        for tab_idx, active in active_map.items():
            was_active = self._mouse_active.get(tab_idx, False)
            if active:
                if not was_active:
                    lbl = QLabel()
                    lbl.setFixedSize(18, 16)
                    lbl.setPixmap(pixmap)
                    tab_bar.setTabButton(tab_idx, QTabBar.RightSide, lbl)
                    self._mouse_active[tab_idx] = lbl
                else:
                    self._mouse_active[tab_idx].setPixmap(pixmap)
            else:
                if was_active:
                    tab_bar.setTabButton(tab_idx, QTabBar.RightSide, None)
                    self._mouse_active[tab_idx] = False

    # ==================================================================
    # Menu bar
    # ==================================================================
    def _build_menu_bar(self):
        menu_bar = self.menuBar()
        menu_bar.setNativeMenuBar(False)
        file_menu = menu_bar.addMenu("File")

        act_new = QAction("New Project...", self)
        act_new.setShortcut("Ctrl+N")
        act_new.triggered.connect(self._new_project)
        file_menu.addAction(act_new)

        act_open = QAction("Open Project...", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._open_project)
        file_menu.addAction(act_open)

        self._recent_menu = file_menu.addMenu("Open Recent")
        self._recent_menu.aboutToShow.connect(self._populate_recent_menu)

        act_save = QAction("Save Project", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self._save_project)
        file_menu.addAction(act_save)

        file_menu.addSeparator()

        act_export = QAction("Export COCO JSON...", self)
        act_export.triggered.connect(self._export_coco)
        file_menu.addAction(act_export)

        act_import = QAction("Import COCO JSON...", self)
        act_import.triggered.connect(self._import_coco)
        file_menu.addAction(act_import)

        file_menu.addSeparator()

        act_locate = QAction("Locate Missing Videos...", self)
        act_locate.setToolTip(
            "Repair references to videos that moved. Fixes the video list, "
            "the project's source registry and each behavior clip's recorded "
            "source in one pass."
        )
        act_locate.triggered.connect(self._locate_missing_videos)
        file_menu.addAction(act_locate)

        act_rebuild = QAction("Rebuild Source Video Links...", self)
        act_rebuild.setToolTip(
            "For frames whose source video this project never recorded.\n"
            "Searches a folder and matches on the video name embedded in each\n"
            "extracted frame's filename."
        )
        act_rebuild.triggered.connect(self._rebuild_source_links)
        file_menu.addAction(act_rebuild)

        file_menu.addSeparator()
        self.act_show_all_frames = QAction("Show All Frames", self)
        self.act_show_all_frames.setToolTip(
            "Leave the focus list (--focus) and show every frame in "
            "training_frames/ again."
        )
        self.act_show_all_frames.setEnabled(False)
        self.act_show_all_frames.triggered.connect(self.show_all_frames)
        file_menu.addAction(self.act_show_all_frames)

        act_predict = QAction("Predict Unreviewed Frames with a Model…", self)
        act_predict.setToolTip(
            "Run a trained model (a folder in models/) on the queue's frames that\n"
            "have no accepted mask and are not marked empty; its masks replace\n"
            "any earlier predictions there, for review.")
        act_predict.triggered.connect(lambda _=False: self._predict_queue_with_model())
        file_menu.addAction(act_predict)

        edit_menu = menu_bar.addMenu("Edit")
        self.act_undo = QAction("Undo", self)
        self.act_undo.setShortcut("Ctrl+Z")
        self.act_undo.triggered.connect(self._undo)
        edit_menu.addAction(self.act_undo)
        self.act_redo = QAction("Redo", self)
        self.act_redo.setShortcut("Ctrl+Shift+Z")
        self.act_redo.triggered.connect(self._redo)
        edit_menu.addAction(self.act_redo)

    # ==================================================================
    # UI construction
    # ==================================================================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(5)
        splitter.setStyleSheet(
            "QSplitter::handle { background-color: #444444; }"
        )

        # Left panel: tabs
        self.tab_widget = QTabWidget()
        # The tab strip never takes keyboard focus: with it focused, Left/Right switch tabs
        # instead of scrubbing frames (it is the first widget to get focus at startup).
        self.tab_widget.setFocusPolicy(Qt.NoFocus)
        self.tab_widget.tabBar().setFocusPolicy(Qt.NoFocus)
        fm = self.fontMetrics()
        min_w = max(300, fm.averageCharWidth() * 44 + 30)
        self.tab_widget.setMinimumWidth(min_w)

        self._build_annotator_tab()
        self._build_classifier_tab()
        self._build_tracking_tab()
        self._inference_tab_idx = 2
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        # Right panel
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(2)

        self._preview_title_row = QWidget()
        _pt_layout = QHBoxLayout(self._preview_title_row)
        _pt_layout.setContentsMargins(4, 2, 4, 2)
        _pt_layout.setSpacing(6)
        self._lbl_preview_title = QLabel("")
        self._lbl_preview_title.setStyleSheet(
            "color: #aaaaaa; font-size: 11px; font-weight: bold;"
        )
        _pt_layout.addWidget(self._lbl_preview_title)
        _pt_layout.addStretch()
        self._btn_toggle_training = QPushButton("Show Training Graph")
        self._btn_toggle_training.setStyleSheet(
            "QPushButton { background-color: #2979ff; color: #ffffff; border: none; "
            "border-radius: 3px; padding: 2px 8px; font-size: 10px; }"
            "QPushButton:hover { background-color: #448aff; }"
        )
        self._btn_toggle_training.setVisible(False)
        self._btn_toggle_training.clicked.connect(self._toggle_cls_training_viz)
        _pt_layout.addWidget(self._btn_toggle_training)
        self._preview_title_row.setVisible(False)
        right_layout.addWidget(self._preview_title_row)

        self.preview = AnnotationPreviewWidget()
        self.preview.before_finish = self._pick_class_for_pending
        self.preview.annotation_accepted.connect(self._on_annotation_accepted)
        self.preview.ai_prediction_requested.connect(self._request_ai_prediction)
        self.preview.zoom_changed.connect(
            lambda z: self.lbl_zoom_info.setText(f"{int(z * 100)}%")
        )
        self.preview.mode_changed.connect(self._on_mode_changed)
        self.preview.advance_frame_requested.connect(self._on_advance_frame)
        self.preview.timeline_advance_requested.connect(self._on_timeline_advance)
        self.preview.empty_frame_requested.connect(self._toggle_empty_frame)
        self.preview.sam_toggle_requested.connect(lambda: self.btn_sam_toggle.toggle())
        self.preview.e_key_requested.connect(self._on_e_key)
        self.preview.queue_step_requested.connect(self._step_queue)
        self.preview.skip_requested.connect(self._skip_frame)
        self.preview.tool_requested.connect(self._on_tool_key)
        self.preview.brush_radius_changed.connect(self._on_brush_radius_changed)
        self.preview.edit_as_pending_requested.connect(self._edit_as_pending)
        self.preview.review_requested.connect(self._on_review)
        self.preview.prediction_selected.connect(self._update_review_label)
        self.preview.replace_prediction_requested.connect(self._replace_prediction)
        self.preview.edit_cancelled_restore.connect(self._restore_edited)
        self.btn_view_masks.clicked.connect(
            lambda _=False: self.preview.set_show_masks(not self.preview.show_masks))
        self.preview.masks_view_changed.connect(
            lambda on: self.btn_view_masks.setText("Frame + Masks (V)" if on else "Frame Only (V)"))
        self.preview.flat_toggle_requested.connect(
            lambda: self._set_flat_view(not self._flat_view))
        self.preview.auto_levels_requested.connect(
            lambda: self._set_auto_levels(not self.btn_auto_levels.isChecked()))
        self.preview.sam_pending_changed.connect(lambda: self._show_sam_pending_status())
        self.preview.annotation_edited.connect(self._on_annotation_edited)
        self.preview.delete_annotation_requested.connect(self._on_delete_annotation_by_index)
        self.preview.approve_annotation_requested.connect(self._on_approve_annotation_by_index)
        self.preview.edit_mode_blocked.connect(self._on_edit_mode_blocked)
        self.preview.edit_cancelled.connect(self._on_edit_cancelled)
        self.preview.category_hotkey.connect(self._on_category_hotkey)
        self.preview.reassign_annotation_requested.connect(self._on_reassign_annotation)
        right_layout.addWidget(self.preview, 1)

        # Tiles for "Several videos at once": in the preview's place while it runs.
        self._infer_grid = InferenceGrid()
        self._infer_grid.setVisible(False)
        self._infer_grid_on = False
        right_layout.addWidget(self._infer_grid, 1)

        # Source-video timeline directly under the preview (Mask tab only).
        self._scrubber_row = QWidget()
        scrub_layout = QHBoxLayout(self._scrubber_row)
        scrub_layout.setContentsMargins(5, 0, 5, 0)
        scrub_layout.setSpacing(8)
        # Which video the timeline is: a focus session's queue jumps between
        # clips (each frame was cut from its own), so the clip is named here.
        self._lbl_scrub_video = QLabel("")
        self._lbl_scrub_video.setStyleSheet("color: #bbbbbb; font-size: 10px;")
        self._lbl_scrub_video.setMaximumWidth(330)
        scrub_layout.addWidget(self._lbl_scrub_video)
        self._scrubber = FrameScrubber()
        self._scrubber.seek_requested.connect(self._on_scrubber_seek)
        scrub_layout.addWidget(self._scrubber, 1)
        self._lbl_scrub_time = QLabel("")
        self._lbl_scrub_time.setStyleSheet("color: #999999; font-size: 10px;")
        # Reserve room for the widest value at the label's own 10px size so
        # the timeline does not jitter as the frame number grows.
        small_font = QFont(self.font())
        small_font.setPixelSize(10)
        self._lbl_scrub_time.setMinimumWidth(
            QFontMetrics(small_font).horizontalAdvance("frame 0,000,000 · 0:00:00")
        )
        scrub_layout.addWidget(self._lbl_scrub_time)
        self._lbl_scrub_legend = QLabel(
            '<span style="color:#cccccc">&#9632;</span> queued&nbsp;&nbsp;'
            '<span style="color:#e6c830">&#9632;</span> predicted&nbsp;&nbsp;'
            '<span style="color:#4fc456">&#9632;</span> labeled'
        )
        self._lbl_scrub_legend.setStyleSheet("color: #999999; font-size: 9px;")
        self._lbl_scrub_legend.setToolTip(
            "Timeline of the source video. Each tick is a Training Frames\n"
            "Queue entry cut from this video:\n"
            "  grey = queued, no masks yet\n"
            "  yellow = model prediction awaiting review\n"
            "  green = has an accepted mask\n\n"
            "Click or drag to seek. Arrow keys step (Shift ±10, Ctrl ±100).\n"
            "Space opens the next tick's frame, Shift+Space the previous.\n"
            "Enter still walks the queue to the next unlabeled frame."
        )
        scrub_layout.addWidget(self._lbl_scrub_legend)
        right_layout.addWidget(self._scrubber_row)

        # Info row below preview
        self._info_row = QWidget()
        info_row = self._info_row
        info_layout = QHBoxLayout(info_row)
        info_layout.setContentsMargins(5, 2, 5, 2)
        info_layout.setSpacing(8)

        self.lbl_mode = QLabel("Navigate")
        self.lbl_mode.setStyleSheet(
            "color: #2979ff; font-weight: bold; font-size: 11px; padding: 2px 8px;"
        )
        self.lbl_mode.setToolTip(
            "What a click does right now.\n"
            "Navigate: drag pans, scroll zooms.\n"
            "Manual Mask: click places polygon vertices, Enter accepts.\n"
            "AI-Assisted Mask: double-click adds a SAM point, right-click excludes.\n"
            "Editing Mask: drag vertices of one mask; Enter commits, Esc cancels."
        )
        info_layout.addWidget(self.lbl_mode)

        self.lbl_frame_info = QLabel("Frame: — / —")
        self.lbl_frame_info.setStyleSheet("color: #999999;")
        self.lbl_frame_info.setToolTip(
            "Position in the source video, or the extracted frame being labeled."
        )
        info_layout.addWidget(self.lbl_frame_info)

        self.lbl_ann_stats = QLabel("")
        self.lbl_ann_stats.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_ann_stats.setToolTip(
            "Masks on this frame, and the project-wide labeled-frame total."
        )
        info_layout.addWidget(self.lbl_ann_stats)

        info_layout.addStretch()

        self.lbl_active_class = QLabel("Class:")
        _tip_active_class = (
            "Class assigned to each new mask you accept with Enter — no dialog per mask.\n"
            "A number key (1–9, 0) saves the pending mask as that class instead;\n"
            "right-click a mask for Change Class if you picked the wrong one."
        )
        self.lbl_active_class.setToolTip(_tip_active_class)
        self._tools_class_row.addWidget(self.lbl_active_class)
        self.combo_active_class = QComboBox()
        self.combo_active_class.setToolTip(_tip_active_class)
        self.combo_active_class.setMinimumWidth(90)
        self._tools_class_row.addWidget(self.combo_active_class, 1)

        self.btn_sam_toggle = QPushButton("SAM (M)")
        self.btn_sam_toggle.setCheckable(True)
        self.btn_sam_toggle.setChecked(False)
        self.btn_sam_toggle.setToolTip(
            "SAM2-assisted labeling, as in MAD (shortcut M).\n\n"
            "Click each mouse. A click on or near a pending mouse adds to it\n"
            "(a foot or tail SAM missed); elsewhere it starts a new mouse.\n"
            "Shift+click starts a new mouse even where two touch. Right-click\n"
            "inside a mouse excludes that spot (e.g. the other of two mice);\n"
            "Shift+right-click drops the mouse. Enter saves each mouse as its\n"
            "own mask (mouse_1, mouse_2, ...).\n"
            "U undoes, Esc clears; Enter saves and turns SAM off. Drag pans;\n"
            "right-click a saved mask to edit it."
        )
        self._sam_toggle_off_style = (
            "QPushButton { background-color: #424242; color: #cccccc; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #616161; }"
        )
        self._sam_toggle_on_style = (
            "QPushButton { background-color: #2e7d32; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; border: 2px solid #66bb6a; }"
            "QPushButton:hover { background-color: #388e3c; }"
        )
        self.btn_sam_toggle.setStyleSheet(self._sam_toggle_off_style)
        self.btn_sam_toggle.toggled.connect(self._on_sam_toggle)
        self._tools_row.addWidget(self.btn_sam_toggle)

        self.btn_sam_model = QPushButton("...")
        self.btn_sam_model.setFixedWidth(28)
        self.btn_sam_model.setToolTip("Change the SAM2 model used for AI labeling.")
        self.btn_sam_model.setStyleSheet(self._sam_toggle_off_style)
        self.btn_sam_model.clicked.connect(self._choose_sam2_model)
        self._tools_row.addWidget(self.btn_sam_model)

        self.btn_paint = QPushButton("Paint (P)")
        self.btn_paint.setCheckable(True)
        self.btn_paint.setToolTip(
            "Paint pixels into a pending object (left-drag; starts a new object\n"
            "off any object; Ctrl+drag adds a separate piece to the object being\n"
            "edited, e.g. a tail on the far side of a plank). Right-drag erases. Wheel = brush size, Ctrl+wheel\n"
            "zooms. Enter saves each object as its own mask. Shortcut: P")
        self.btn_paint.setStyleSheet(self._sam_toggle_off_style)
        self.btn_paint.clicked.connect(
            lambda checked: self._set_object_tool("paint" if checked else None))
        self._tools_row.addWidget(self.btn_paint)

        self.btn_erase = QPushButton("Eraser (X)")
        self.btn_erase.setCheckable(True)
        self.btn_erase.setToolTip(
            "Erase pixels from pending objects (left-drag). Wheel = brush\n"
            "size, Ctrl+wheel zooms. Shortcut: X")
        self.btn_erase.setStyleSheet(self._sam_toggle_off_style)
        self.btn_erase.clicked.connect(
            lambda checked: self._set_object_tool("erase" if checked else None))
        self._tools_row.addWidget(self.btn_erase)
        for btn in (self.btn_sam_toggle, self.btn_paint, self.btn_erase):
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.btn_clear_objects = QPushButton("Clear (Esc)")
        self.btn_clear_objects.setToolTip(
            "Drop the pending (unsaved) objects on this frame; the tool stays on.")
        self.btn_clear_objects.clicked.connect(self._clear_pending_objects)
        self._tools_edit_row.addWidget(self.btn_clear_objects)
        self.btn_undo_tool = QPushButton("Undo (U)")
        self.btn_undo_tool.setToolTip(
            "Undo the last SAM click or Paint / Eraser stroke. Shortcut: U\n"
            "(Ctrl+Z undoes saved masks.)")
        self.btn_undo_tool.clicked.connect(self._undo_tool_step)
        self._tools_edit_row.addWidget(self.btn_undo_tool)
        for btn in (self.btn_clear_objects, self.btn_undo_tool):
            btn.setStyleSheet(self._sam_toggle_off_style)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.btn_skip_frame = QPushButton("Skip (S)")
        self.btn_skip_frame.setToolTip(
            "Leave this frame as it is and go to the next frame still to\n"
            "label (no decision recorded; unsaved SAM objects are dropped).\n"
            "Past the last one it starts again at the first. Shortcut: S"
        )
        self.btn_skip_frame.setStyleSheet(
            "QPushButton { background-color: #5a5a5a; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #6a6a6a; }"
        )
        self.btn_skip_frame.clicked.connect(lambda _=False: self._skip_frame())
        self._queue_review_row.addWidget(self.btn_skip_frame)

        self.btn_empty_frame = QPushButton("Mark as Empty Frame (E)")
        self.btn_empty_frame.setCheckable(True)
        self.btn_empty_frame.setToolTip(
            "Mark this frame as holding no object (E).\n\n"
            "An empty frame counts as reviewed: it trains as a background\n"
            "image (negative example), Enter skips it, and post-training\n"
            "inference leaves it alone. Marking drops the frame's pending\n"
            "masks; a frame with an accepted mask cannot be marked. Click\n"
            "again (or N) to unmark."
        )
        # Yellow to mark; red once the frame is marked empty.
        self._empty_off_style = (
            "QPushButton { background-color: #fbc02d; color: #1a1a1a; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #fdd835; }"
        )
        self._empty_on_style = (
            "QPushButton { background-color: #c62828; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; border: 2px solid #ef5350; }"
            "QPushButton:hover { background-color: #d32f2f; }"
        )
        self.btn_empty_frame.setStyleSheet(self._empty_off_style)
        self.btn_empty_frame.clicked.connect(lambda _=False: self._toggle_empty_frame())
        self._queue_review_row.addWidget(self.btn_empty_frame)
        for btn in (self.btn_skip_frame, self.btn_empty_frame):
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.btn_edit_classes = QPushButton("Edit Classes")
        self.btn_edit_classes.setStyleSheet(
            "QPushButton { background-color: #2979ff; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #448aff; }"
        )
        self.btn_edit_classes.setToolTip(
            "Add, rename, or remove the object classes you draw masks for\n"
            "(e.g. 'mouse'). These become the segmentation model's classes."
        )
        self.btn_edit_classes.clicked.connect(self._edit_classes)
        self._tools_class_row.addWidget(self.btn_edit_classes)

        # Zoom by click: - 100% + Fit (a trackpad pinch or the wheel is fiddly).
        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_fit = QPushButton("Fit")
        for b, tip, slot, width in (
                (self.btn_zoom_out, "Zoom out (also - key, scroll)",
                 lambda _=False: self.preview.zoom_by(1 / 1.25), 26),
                (self.btn_zoom_in, "Zoom in on the middle of the view (also + key, scroll)",
                 lambda _=False: self.preview.zoom_by(1.25), 26),
                (self.btn_zoom_fit, "Fit the whole frame to the view (100%)",
                 lambda _=False: self.preview.fit_view(), 40)):
            b.setFocusPolicy(Qt.NoFocus)        # the preview keeps the keys
            b.setFixedSize(width, 22)
            if b is not self.btn_zoom_fit:      # the app's button font makes +/- specks
                b.setStyleSheet("QPushButton { font-size: 16px; font-weight: bold; padding: 0px; }")
            b.setToolTip(tip)
            b.clicked.connect(slot)
        self.lbl_zoom_info = QLabel("100%")
        self.lbl_zoom_info.setStyleSheet("color: #999999;")
        self.lbl_zoom_info.setMinimumWidth(38)
        self.lbl_zoom_info.setAlignment(Qt.AlignCenter)
        self.lbl_zoom_info.setToolTip("Current zoom (100% = the whole frame fitted). "
                                      "Scroll, +/- or the buttons zoom; Fit returns to 100%.")
        info_layout.addWidget(self.btn_zoom_out)
        info_layout.addWidget(self.lbl_zoom_info)
        info_layout.addWidget(self.btn_zoom_in)
        info_layout.addWidget(self.btn_zoom_fit)
        right_layout.addWidget(info_row)

        # Store annotation-specific widgets for show/hide on tab switch
        self._annotation_bar_widgets = [
            self.lbl_mode, self.lbl_frame_info, self.lbl_ann_stats, self.lbl_zoom_info,
            self.btn_zoom_out, self.btn_zoom_in, self.btn_zoom_fit,
        ]
        # Classifier info label (hidden by default, shown on Classifier tab)
        self.lbl_classifier_info = QLabel("")
        self.lbl_classifier_info.setStyleSheet("color: #999999; font-size: 11px;")
        self.lbl_classifier_info.setVisible(False)
        info_layout.addWidget(self.lbl_classifier_info)

        # Edit Behavior Classes button (hidden by default, shown on Classifier tab)
        self.btn_edit_behaviors = QPushButton("Edit Behavior Classes")
        self.btn_edit_behaviors.setStyleSheet(
            "QPushButton { background-color: #7b1fa2; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #9c27b0; }"
        )
        self.btn_edit_behaviors.setToolTip(
            "Add, edit, or remove behavior categories for classification."
        )
        self.btn_edit_behaviors.clicked.connect(self._show_behavior_categories_popup)
        self.btn_edit_behaviors.setVisible(False)
        info_layout.addWidget(self.btn_edit_behaviors)

        # Tracking info label (hidden by default, shown on Tracking tab)
        self.lbl_tracking_info = QLabel("")
        self.lbl_tracking_info.setStyleSheet("color: #999999; font-size: 11px;")
        self.lbl_tracking_info.setVisible(False)
        info_layout.addWidget(self.lbl_tracking_info)

        # Classifier frame slider (hidden by default, shown on Classifier tab)
        self._cls_nav_bar = QWidget()
        cls_nav_layout = QHBoxLayout(self._cls_nav_bar)
        cls_nav_layout.setContentsMargins(5, 2, 5, 2)
        cls_nav_layout.setSpacing(5)
        self._cls_frame_slider = QSlider(Qt.Horizontal)
        self._cls_frame_slider.setMinimum(0)
        self._cls_frame_slider.setMaximum(0)
        self._cls_frame_slider.valueChanged.connect(self._on_cls_slider_changed)
        self._cls_frame_slider.sliderPressed.connect(self._on_cls_slider_pressed)
        self._cls_frame_slider.setToolTip("Scrub through the loaded video or clip.")
        self._cls_frame_slider.setStyleSheet(
            "QSlider::groove:horizontal { background: #3c3c3c; height: 6px; "
            "border-radius: 3px; }"
            "QSlider::handle:horizontal { background: #2979ff; width: 12px; "
            "margin: -4px 0; border-radius: 6px; }"
            "QSlider::sub-page:horizontal { background: #2979ff; border-radius: 3px; }"
        )
        self.lbl_cls_frame_num = QLabel("0 / 0")
        self.lbl_cls_frame_num.setStyleSheet("color: #cccccc; font-size: 10px;")
        self.lbl_cls_frame_num.setMinimumWidth(80)
        cls_nav_layout.addWidget(self._cls_frame_slider, 1)
        cls_nav_layout.addWidget(self.lbl_cls_frame_num)

        playback_btn_style = (
            "QPushButton { background-color: #3c3c3c; color: #cccccc; "
            "border: 1px solid #555; border-radius: 3px; padding: 2px 8px; "
            "font-size: 12px; min-width: 24px; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
            "QPushButton:checked { background-color: #2979ff; color: white; }"
        )
        self._btn_cls_play_pause = QPushButton("▶")
        self._btn_cls_play_pause.setToolTip("Play / Pause (Space)")
        self._btn_cls_play_pause.setStyleSheet(playback_btn_style)
        self._btn_cls_play_pause.clicked.connect(self._cls_toggle_playback)
        cls_nav_layout.addWidget(self._btn_cls_play_pause)

        self._combo_cls_speed = QComboBox()
        self._combo_cls_speed.setToolTip("Playback speed")
        self._combo_cls_speed.addItems(
            ["0.25x", "0.5x", "1x", "1.25x", "1.5x", "2x", "3x", "4x", "8x"]
        )
        self._combo_cls_speed.setCurrentIndex(2)  # default 1x
        self._combo_cls_speed.setStyleSheet(
            "QComboBox { background-color: #3c3c3c; color: #cccccc; "
            "border: 1px solid #555; border-radius: 3px; padding: 2px 6px; "
            "font-size: 11px; min-width: 44px; }"
            "QComboBox QAbstractItemView { background-color: #3c3c3c; "
            "color: #cccccc; selection-background-color: #2979ff; }"
        )
        self._combo_cls_speed.currentIndexChanged.connect(self._on_cls_speed_changed)
        self._cls_speed_multiplier = 1.0
        cls_nav_layout.addWidget(self._combo_cls_speed)

        self._cls_nav_bar.setVisible(False)
        right_layout.addWidget(self._cls_nav_bar)

        # Training visualization panel (hidden by default, shown on Training tab)
        self._training_viz_panel = QWidget()
        training_viz_layout = QVBoxLayout(self._training_viz_panel)
        training_viz_layout.setContentsMargins(4, 4, 4, 4)
        training_viz_layout.setSpacing(4)

        self._loss_plot = LiveLossPlot(parent=self._training_viz_panel)
        training_viz_layout.addWidget(self._loss_plot, 3)

        self._seg_log_text = QTextEdit()
        self._seg_log_text.setReadOnly(True)
        self._seg_log_text.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #b0b0b0; "
            "font-family: monospace; font-size: 10px; border: 1px solid #333; }"
        )
        self._seg_log_text.setLineWrapMode(QTextEdit.NoWrap)
        training_viz_layout.addWidget(self._seg_log_text, 1)

        btn_copy_seg_log = QPushButton("Copy Training Logs to Clipboard")
        btn_copy_seg_log.setStyleSheet(
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 4px 10px; color: #cccccc; font-size: 10px; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
        )
        btn_copy_seg_log.setToolTip("Copy the full training log above to the clipboard.")
        btn_copy_seg_log.clicked.connect(self._copy_seg_train_log)
        training_viz_layout.addWidget(btn_copy_seg_log)

        self._seg_preview_panel = SegPreviewPanel()
        self._seg_train_window = SegTrainingWindow(
            self, self._training_viz_panel, self._seg_preview_panel)

        # Classifier training visualization panel (hidden by default)
        self._cls_training_viz_panel = QWidget()
        cls_train_viz_layout = QVBoxLayout(self._cls_training_viz_panel)
        cls_train_viz_layout.setContentsMargins(4, 4, 4, 4)
        cls_train_viz_layout.setSpacing(4)
        self._cls_loss_plot = ClassifierLossPlot(parent=self._cls_training_viz_panel)
        cls_train_viz_layout.addWidget(self._cls_loss_plot, 3)

        # Training log text box
        self._cls_log_text = QTextEdit()
        self._cls_log_text.setReadOnly(True)
        self._cls_log_text.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #b0b0b0; "
            "font-family: monospace; font-size: 10px; border: 1px solid #333; }"
        )
        self._cls_log_text.setLineWrapMode(QTextEdit.NoWrap)
        cls_train_viz_layout.addWidget(self._cls_log_text, 1)

        btn_copy_log = QPushButton("Copy Training Logs to Clipboard")
        btn_copy_log.setStyleSheet(
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 4px 10px; color: #cccccc; font-size: 10px; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
        )
        btn_copy_log.setToolTip("Copy the full classifier training log to the clipboard.")
        btn_copy_log.clicked.connect(self._copy_cls_train_log)
        cls_train_viz_layout.addWidget(btn_copy_log)

        self._cls_training_viz_panel.setVisible(False)
        right_layout.addWidget(self._cls_training_viz_panel, 1)

        # Inference log panel (hidden by default, shown during inference)
        self._infer_log_panel = QWidget()
        infer_log_layout = QVBoxLayout(self._infer_log_panel)
        infer_log_layout.setContentsMargins(4, 4, 4, 4)
        infer_log_layout.setSpacing(4)

        self._infer_log_text = QTextEdit()
        self._infer_log_text.setReadOnly(True)
        self._infer_log_text.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #b0b0b0; "
            "font-family: monospace; font-size: 10px; border: 1px solid #333; }"
        )
        self._infer_log_text.setLineWrapMode(QTextEdit.NoWrap)
        infer_log_layout.addWidget(self._infer_log_text, 1)

        btn_copy_infer_log = QPushButton("Copy Inference Logs to Clipboard")
        btn_copy_infer_log.setStyleSheet(
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 4px 10px; color: #cccccc; font-size: 10px; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
        )
        btn_copy_infer_log.setToolTip("Copy the full inference log to the clipboard.")
        btn_copy_infer_log.clicked.connect(self._copy_infer_log)
        infer_log_layout.addWidget(btn_copy_infer_log)

        self._infer_log_panel.setVisible(False)
        right_layout.addWidget(self._infer_log_panel, 0)

        splitter.addWidget(self.tab_widget)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        max_left = max(520, fm.averageCharWidth() * 80 + 40)
        # Open a little wider than the minimum: at the minimum the queue's
        # Frame column truncates every long video stem. An offset above
        # min_w (not a second character count) so it still widens when the
        # 300 px floor is what set min_w.
        # On a wide window give the panel about a quarter of it, so the queue
        # shows whole frame names (camera, date and frame number).
        init_left = min(max_left, max(min_w + max(70, fm.averageCharWidth() * 10),
                                      int(self.width() * 0.27)))
        splitter.setSizes([init_left, 800])
        right_panel.setMinimumWidth(300)
        self.tab_widget.setMaximumWidth(max_left)
        main_layout.addWidget(splitter)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("File > New Project to begin, or load videos directly")

        self._propagate_row_tooltips()

    def _propagate_row_tooltips(self):
        """Give bare row labels the tooltip of the control they describe.

        Users hover "Confidence:" as readily as the spin box beside it. Any
        horizontal row carrying exactly one distinct tooltip shares it with the
        row's untooltipped labels; ambiguous rows are left alone.
        """
        for row in self.findChildren(QHBoxLayout):
            widgets = [row.itemAt(i).widget() for i in range(row.count())]
            widgets = [w for w in widgets if w is not None]
            tips = {w.toolTip() for w in widgets if w.toolTip()}
            if len(tips) != 1:
                continue
            tip = tips.pop()
            for w in widgets:
                if isinstance(w, QLabel) and not w.toolTip():
                    w.setToolTip(tip)

    def _build_annotator_tab(self):
        # Blue arrow buttons for spin boxes — generate tiny arrow PNGs
        # at runtime for cross-platform consistency.  Defined early so all
        # sections (extraction, training, classifier, inference) can use it.
        if not hasattr(self, "_spin_style"):
            import tempfile
            arrow_dir = tempfile.mkdtemp(prefix="fnt_arrows_")
            for name, points in [("up", [(0,5),(4,0),(8,5)]), ("dn", [(0,0),(4,5),(8,0)])]:
                img = QImage(8, 6, QImage.Format_ARGB32)
                img.fill(QColor(0, 0, 0, 0))
                p = QPainter(img)
                p.setRenderHint(QPainter.Antialiasing)
                p.setBrush(QBrush(QColor(255, 255, 255)))
                p.setPen(Qt.NoPen)
                poly = QPolygonF([QPointF(x, y) for x, y in points])
                p.drawPolygon(poly)
                p.end()
                img.save(os.path.join(arrow_dir, f"{name}.png"))
            _up_path = os.path.join(arrow_dir, "up.png").replace("\\", "/")
            _dn_path = os.path.join(arrow_dir, "dn.png").replace("\\", "/")
            self._spin_style = (
                "QSpinBox, QDoubleSpinBox {"
                "  background-color: #2b2b2b; color: #cccccc; border: 1px solid #555;"
                "}"
                "QSpinBox::up-button, QDoubleSpinBox::up-button,"
                "QSpinBox::down-button, QDoubleSpinBox::down-button {"
                "  background-color: #2979ff; border: none; width: 16px;"
                "}"
                "QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,"
                "QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {"
                "  background-color: #448aff;"
                "}"
                f"QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{"
                f"  image: url({_up_path}); width: 8px; height: 6px;"
                f"}}"
                f"QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{"
                f"  image: url({_dn_path}); width: 8px; height: 6px;"
                f"}}"
            )

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)

        self._create_videos_section(layout)
        self._create_extraction_section(layout)
        self._create_frames_section(layout)
        self._create_review_section(layout)
        self._create_labeling_tools_section(layout)

        # Help text
        info = QLabel(
            "Right-click preview to add Manual Mask or Edit/Delete masks.\n"
            "Manual: click to place vertices, Enter to accept.\n"
            "SAM (M): click each mouse; a click on or near a pending one adds to\n"
            "  it (Shift+click = new one), right-click excludes; Enter saves each as\n"
            "  its own mask. Paint (P) / Eraser (X): drag, wheel = brush size; a\n"
            "  stroke away from the mask being edited starts a new one (Shift: always;\n"
            "  Ctrl: a separate piece of the mask being edited, e.g. a tail past a plank).\n"
            "  U undoes a click or stroke; Shift+right-click drops an object.\n"
            "Edit Mask (right-click a saved mask), or Paint / Eraser on it, brings\n"
            "  it back (dashed) to reshape; Enter saves and turns the tool off.\n"
            "Left-click + drag to pan. Scroll (or − / + / Fit, bottom right) to zoom. "
            "Enter = next unlabeled frame.\n"
            "Space = next frame in the queue, via this video's timeline (Shift+Space = back).\n"
            "N / B = next / back in the queue. E = mark the frame empty (trains as a background).\n"
            "Review: A accepts the bold prediction (click one to pick it), R rejects\n"
            "  it, Shift+A accepts all on the frame. A SAM click on a prediction\n"
            "  replaces it with SAM's mask.\n"
            "S = skip: leave this frame and go to the next one still to label.\n"
            "Arrow keys scrub the source video (Shift ±10, Ctrl ±100); click the\n"
            "  timeline under the preview to seek.\n"
            "1-9, 0 = class: with a mask pending, save it as that class; else switch the active class.\n"
            "Ctrl+Z / Ctrl+Shift+Z = undo / redo.\n"
            "V = show / hide the masks. F = flat-field on / off; L = auto brightness / contrast\n"
            "  (display only: SAM, training and tracking see the flat-fielded frame).\n"
            "In a source video (arrow keys), E extracts the frame to the queue."
        )
        info.setStyleSheet("color: #888888; font-size: 9px;")
        info.setWordWrap(True)
        layout.addWidget(info)

        # --- Training section (appended to annotator tab) ---
        self._build_training_section(layout)

        layout.addStretch()
        scroll.setWidget(widget)
        self.tab_widget.addTab(scroll, "Mask")

    def _build_training_section(self, layout):
        """Build the model training UI section (appended to the Annotate tab)."""
        spin_style = self._spin_style

        # Training section
        train_group = QGroupBox("Train Model")
        train_vbox = QVBoxLayout()
        train_vbox.setSpacing(4)

        # Training data summary (inline at top)
        self.lbl_train_annotations = QLabel("Total annotations: —")
        self.lbl_train_classes = QLabel("Classes: —")
        # Wraps: with ten object classes one line was ~1,900 px and widened the panel.
        self.lbl_train_classes.setWordWrap(True)
        for lbl in (self.lbl_train_annotations, self.lbl_train_classes):
            lbl.setStyleSheet("color: #cccccc; font-size: 11px;")
            train_vbox.addWidget(lbl)

        # Hardware info (inline)
        self.lbl_hw_info = QLabel("Detecting hardware...")
        self.lbl_hw_info.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_hw_info.setWordWrap(True)
        train_vbox.addWidget(self.lbl_hw_info)
        self._populate_hw_info()

        # Separator before controls
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #3f3f3f;")
        train_vbox.addWidget(sep)

        tip_arch = (
            "Detection and segmentation architecture.\n\n"
            "YOLOv11-nano-seg: smallest and fastest (2.8M params,\n"
            "  ~6 MB). Coarser masks but very fast. Best when speed\n"
            "  matters more than mask precision.\n\n"
            "YOLOv11-small-seg (recommended): good balance of speed\n"
            "  and accuracy (9.4M params, ~12 MB). High-quality\n"
            "  instance masks with tight contour boundaries.\n\n"
            "YOLOv11-medium-seg: more capacity (22M params, ~44 MB).\n"
            "  Better accuracy, moderate training time. Good for\n"
            "  larger datasets or complex scenes.\n\n"
            "YOLOv11-large-seg: high accuracy (27M params, ~54 MB).\n"
            "  Best results with large datasets. Slower training.\n\n"
            "Mask R-CNN (MobileNetV3): two-stage detector. Accurate\n"
            "  with small datasets but slower (~3-10 fps on CPU).\n"
            "  Use as fallback if YOLO doesn't train well."
        )
        row = QHBoxLayout()
        lbl = QLabel("Architecture:")
        lbl.setToolTip(tip_arch)
        row.addWidget(lbl)
        self.combo_architecture = QComboBox()
        self.combo_architecture.addItems([
            "YOLOv11-nano-seg",
            "YOLOv11-small-seg",
            "YOLOv11-medium-seg",
            "YOLOv11-large-seg",
            "Mask R-CNN",
        ])
        self.combo_architecture.setToolTip(tip_arch)
        self.combo_architecture.currentIndexChanged.connect(self._on_architecture_changed)
        row.addWidget(self.combo_architecture)
        train_vbox.addLayout(row)

        tip_device = (
            "Hardware accelerator for training.\n\n"
            "Auto (recommended): selects best available GPU automatically.\n"
            "  Priority: NVIDIA CUDA > Apple MPS > CPU.\n"
            "CUDA: NVIDIA GPU — fastest, requires NVIDIA hardware.\n"
            "MPS: Apple Silicon GPU via Metal Performance Shaders.\n"
            "  Uses unified memory shared with CPU. First iteration\n"
            "  is slow (~10-30s) due to Metal kernel compilation.\n"
            "CPU: always available but significantly slower."
        )
        row = QHBoxLayout()
        lbl = QLabel("Device:")
        lbl.setToolTip(tip_device)
        row.addWidget(lbl)
        self.combo_device = QComboBox()
        self.combo_device.addItems(["Auto", "CPU", "CUDA (NVIDIA)", "MPS (Apple Silicon)"])
        self.combo_device.setToolTip(tip_device)
        row.addWidget(self.combo_device)
        train_vbox.addLayout(row)

        tip_backbone = (
            "CNN backbone network that extracts visual features from images.\n"
            "All use FPN (Feature Pyramid Network) for multi-scale detection.\n\n"
            "MobileNetV3-Large FPN (~22M params): recommended default.\n"
            "  Uses depthwise separable convolutions — much faster than\n"
            "  ResNet with good accuracy. Best speed/accuracy tradeoff.\n"
            "MobileNetV3-Small FPN (~19M params): lightest and fastest.\n"
            "  Best for quick experiments or very limited GPU memory.\n"
            "  Slightly lower accuracy on complex scenes.\n"
            "ResNet-50 FPN (~44M params): heaviest, highest accuracy.\n"
            "  Uses standard convolutions stacked 50 layers deep.\n"
            "  Best for final production models when accuracy matters most."
        )
        self._maskrcnn_widgets = []
        row = QHBoxLayout()
        self._lbl_backbone = QLabel("Backbone:")
        self._lbl_backbone.setToolTip(tip_backbone)
        row.addWidget(self._lbl_backbone)
        self.combo_backbone = QComboBox()
        self.combo_backbone.addItems([
            "MobileNetV3-Large FPN",
            "MobileNetV3-Small FPN",
            "ResNet-50 FPN",
        ])
        self.combo_backbone.setToolTip(tip_backbone)
        row.addWidget(self.combo_backbone)
        self._maskrcnn_widgets.extend([self._lbl_backbone, self.combo_backbone])
        train_vbox.addLayout(row)

        tip_freeze = (
            "Freeze pretrained backbone weights (default: on).\n\n"
            "ON (recommended for <100 annotated images): the backbone\n"
            "  was pretrained on ImageNet (1M+ images) and already knows\n"
            "  how to extract edges, textures, and shapes. Only the\n"
            "  detection/mask heads are trained to recognize your objects.\n"
            "  Much faster, uses less memory, and avoids overfitting.\n"
            "OFF: fine-tunes the entire network end-to-end. Use only\n"
            "  with large annotation sets (100+) where you want the\n"
            "  backbone to adapt to domain-specific features (e.g.,\n"
            "  infrared or unusual imaging modalities)."
        )
        self.chk_freeze_backbone = QCheckBox("Freeze backbone (train heads only)")
        # Off: with the backbone frozen, the 8x8 zone model (37 frames) found
        # a mouse in a third of the frames; trained whole, nearly all.
        self.chk_freeze_backbone.setChecked(False)
        self.chk_freeze_backbone.setToolTip(tip_freeze)
        train_vbox.addWidget(self.chk_freeze_backbone)

        tip_optimizer = (
            "Algorithm that updates model weights during training.\n\n"
            "AdamW (recommended): maintains adaptive learning rates for\n"
            "  each parameter independently. Converges faster, especially\n"
            "  on small datasets (<100 images). Less sensitive to the\n"
            "  learning rate setting. Uses slightly more GPU memory.\n"
            "SGD: classical stochastic gradient descent with momentum.\n"
            "  Requires more careful learning rate tuning and more\n"
            "  iterations, but can generalize better on large datasets.\n"
            "  Standard choice in academic benchmarks."
        )
        row = QHBoxLayout()
        lbl = QLabel("Optimizer:")
        lbl.setToolTip(tip_optimizer)
        row.addWidget(lbl)
        self.combo_optimizer = QComboBox()
        self.combo_optimizer.addItems(["AdamW", "SGD"])
        self.combo_optimizer.setToolTip(tip_optimizer)
        self.combo_optimizer.currentTextChanged.connect(
            lambda name: self.spin_lr.setValue(0.002 if name == "AdamW" else 0.01)
            if hasattr(self, "spin_lr") else None)
        row.addWidget(self.combo_optimizer)
        train_vbox.addLayout(row)

        tip_iterations = (
            "Maximum training epochs (YOLO) or iterations (Mask R-CNN).\n\n"
            "YOLO: each epoch processes all images once. 100-1000 epochs\n"
            "  is typical. At ~1-2s/epoch, 1000 epochs takes ~20-30 min.\n"
            "Mask R-CNN: each iteration processes one batch. 200-2000\n"
            "  iterations is typical.\n\n"
            "Early stopping will stop training automatically when loss\n"
            "plateaus (see patience setting below), so it is safe to\n"
            "set this higher than needed. The best model weights are\n"
            "always saved regardless of when training stops."
        )
        row = QHBoxLayout()
        lbl = QLabel("Training Iterations:")
        lbl.setToolTip(tip_iterations)
        row.addWidget(lbl)
        self.spin_iterations = QSpinBox()
        self.spin_iterations.setRange(10, 100000)
        self.spin_iterations.setValue(1000)
        self.spin_iterations.setSingleStep(100)
        self.spin_iterations.setToolTip(tip_iterations)
        self.spin_iterations.setStyleSheet(spin_style)
        row.addWidget(self.spin_iterations)
        train_vbox.addLayout(row)

        tip_patience = (
            "Early stopping patience (number of epochs/iterations).\n\n"
            "Training stops automatically if the loss does not improve\n"
            "for this many consecutive epochs. The best model weights\n"
            "(lowest loss) are always saved regardless.\n\n"
            "Lower patience (10-30): stops sooner, faster iteration.\n"
            "Higher patience (50-200): allows the model more time to\n"
            "  recover from temporary loss plateaus.\n\n"
            "Default: 50. Set higher for larger datasets or if you\n"
            "see training stopped too early."
        )
        row = QHBoxLayout()
        lbl = QLabel("Early Stop Patience:")
        lbl.setToolTip(tip_patience)
        row.addWidget(lbl)
        self.spin_patience = QSpinBox()
        self.spin_patience.setRange(5, 1000)
        self.spin_patience.setValue(50)
        self.spin_patience.setSingleStep(10)
        self.spin_patience.setToolTip(tip_patience)
        self.spin_patience.setStyleSheet(spin_style)
        row.addWidget(self.spin_patience)
        train_vbox.addLayout(row)

        tip_lr = (
            "Controls how much weights change per iteration.\n\n"
            "Higher = faster convergence but risk of instability\n"
            "  (loss may spike or diverge).\n"
            "Lower = more stable but slower convergence.\n\n"
            "Recommended: 0.001-0.01 for AdamW, 0.005-0.02 for SGD.\n"
            "A warmup phase gradually ramps the LR from near-zero\n"
            "to this value over the first ~10% of iterations,\n"
            "preventing early instability."
        )
        row = QHBoxLayout()
        lbl = QLabel("Learning rate:")
        lbl.setToolTip(tip_lr)
        row.addWidget(lbl)
        self.spin_lr = QDoubleSpinBox()
        self.spin_lr.setRange(0.0001, 0.1)
        self.spin_lr.setValue(0.005)
        self.spin_lr.setSingleStep(0.001)
        self.spin_lr.setDecimals(4)
        self.spin_lr.setToolTip(tip_lr)
        self.spin_lr.setStyleSheet(spin_style)
        row.addWidget(self.spin_lr)
        train_vbox.addLayout(row)

        tip_batch = (
            "Number of images processed per iteration (default: 2).\n\n"
            "Larger batches give smoother, more stable gradient\n"
            "estimates but use proportionally more GPU memory.\n"
            "Batch 2: good default for most setups.\n"
            "Batch 1: use if you hit out-of-memory errors.\n"
            "Batch 4+: use with small images or large GPU memory.\n"
            "Note: with very small datasets, larger batches can\n"
            "mean fewer unique images seen per epoch."
        )
        row = QHBoxLayout()
        lbl = QLabel("Batch size:")
        lbl.setToolTip(tip_batch)
        row.addWidget(lbl)
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 16)
        self.spin_batch.setValue(2)
        self.spin_batch.setToolTip(tip_batch)
        self.spin_batch.setStyleSheet(spin_style)
        row.addWidget(self.spin_batch)
        train_vbox.addLayout(row)

        tip_val = (
            "Fraction of annotated images held out for validation.\n\n"
            "These images are NOT used for training. After each epoch,\n"
            "validation loss is checked to detect overfitting (model\n"
            "memorizes training images but fails on new ones).\n"
            "0.20 (20%): good default — e.g., 14 images → 11 train, 3 val.\n"
            "0.10: use with very small datasets (<10 images) to keep\n"
            "  more images for training.\n"
            "0.00: train on all images. Not recommended — no way to\n"
            "  detect overfitting."
        )
        row = QHBoxLayout()
        lbl = QLabel("Validation split:")
        lbl.setToolTip(tip_val)
        row.addWidget(lbl)
        self.spin_val_frac = QDoubleSpinBox()
        self.spin_val_frac.setRange(0.0, 0.5)
        self.spin_val_frac.setValue(0.2)
        self.spin_val_frac.setSingleStep(0.05)
        self.spin_val_frac.setDecimals(2)
        self.spin_val_frac.setToolTip(tip_val)
        self.spin_val_frac.setStyleSheet(spin_style)
        row.addWidget(self.spin_val_frac)
        train_vbox.addLayout(row)

        tip_min_size = (
            "Image shortest edge is resized to this many pixels.\n\n"
            "Auto-detected from your annotations to keep the smallest\n"
            "labeled object at ≥24px after resize. Directly controls\n"
            "training speed and GPU memory usage:\n"
            "  256px: fastest, lowest memory, coarsest detail.\n"
            "  384px: good balance for most animal tracking.\n"
            "  512px+: preserves fine detail for small objects.\n\n"
            "Images are also pre-resized on CPU before GPU transfer\n"
            "to avoid memory pressure. Reduce this value if training\n"
            "is slow or you hit out-of-memory errors."
        )
        row = QHBoxLayout()
        self._lbl_min_size = QLabel("Image min size:")
        self._lbl_min_size.setToolTip(tip_min_size)
        row.addWidget(self._lbl_min_size)
        self.spin_min_size = QSpinBox()
        self.spin_min_size.setRange(256, 2048)
        self.spin_min_size.setValue(480)
        self.spin_min_size.setSingleStep(64)
        self.spin_min_size.setToolTip(tip_min_size)
        self.spin_min_size.setStyleSheet(spin_style)
        row.addWidget(self.spin_min_size)
        self._maskrcnn_widgets.extend([self._lbl_min_size, self.spin_min_size])
        train_vbox.addLayout(row)

        self.chk_augment = QCheckBox("Data augmentation")
        self.chk_augment.setChecked(False)
        self.chk_augment.setToolTip(
            "Apply random transforms to training images each epoch.\n"
            "Expands the effective dataset, reducing overfitting\n"
            "when you have few annotated images."
        )
        train_vbox.addWidget(self.chk_augment)

        self._aug_options_frame = QFrame()
        aug_vbox = QVBoxLayout(self._aug_options_frame)
        aug_vbox.setContentsMargins(16, 4, 4, 4)
        aug_vbox.setSpacing(4)

        aug_lbl_style = "color: #cccccc; font-size: 11px;"
        aug_spin_style = spin_style

        def _aug_row(label_text, tooltip=""):
            row = QHBoxLayout()
            row.setSpacing(4)
            lbl = QLabel(label_text)
            lbl.setStyleSheet(aug_lbl_style)
            if tooltip:
                lbl.setToolTip(tooltip)
            row.addWidget(lbl)
            return row, lbl

        # --- Rotation ---
        rot_row, _ = _aug_row("Rotation:",
            "Random continuous rotation applied each batch.\n"
            "±180° for top-down views (animal faces any direction).\n"
            "±15° for side views (animal is roughly horizontal).\n"
            "Select 'None' to disable rotation augmentation.")
        self.combo_aug_rotation = QComboBox()
        self.combo_aug_rotation.addItems(["None", "±15°", "±180°"])
        self.combo_aug_rotation.setCurrentIndex(0)
        self.combo_aug_rotation.setMinimumWidth(80)
        self.combo_aug_rotation.setStyleSheet(spin_style)
        self.combo_aug_rotation.setToolTip(
            "±180° — top-down recordings\n"
            "±15° — side-view recordings\n"
            "None — no rotation augmentation"
        )
        rot_row.addWidget(self.combo_aug_rotation)
        rot_row.addStretch()
        aug_vbox.addLayout(rot_row)

        # --- Scale ---
        self.chk_aug_scale = QCheckBox("Scale")
        self.chk_aug_scale.setChecked(False)
        self.chk_aug_scale.setStyleSheet(aug_lbl_style)
        self.chk_aug_scale.setToolTip(
            "Random zoom in/out around the image center.\n"
            "Helps the model handle animals at varying distances."
        )
        scale_row = QHBoxLayout()
        scale_row.setSpacing(4)
        scale_row.addWidget(self.chk_aug_scale)
        lbl_smin = QLabel("min:")
        lbl_smin.setStyleSheet(aug_lbl_style)
        self.spin_aug_scale_min = QDoubleSpinBox()
        self.spin_aug_scale_min.setRange(0.50, 0.99)
        self.spin_aug_scale_min.setValue(0.80)
        self.spin_aug_scale_min.setSingleStep(0.05)
        self.spin_aug_scale_min.setDecimals(2)
        self.spin_aug_scale_min.setStyleSheet(aug_spin_style)
        self.spin_aug_scale_min.setToolTip(
            "Smallest zoom factor applied. 0.80 shrinks the frame to 80%."
        )
        lbl_smax = QLabel("max:")
        lbl_smax.setStyleSheet(aug_lbl_style)
        self.spin_aug_scale_max = QDoubleSpinBox()
        self.spin_aug_scale_max.setRange(1.01, 2.00)
        self.spin_aug_scale_max.setValue(1.20)
        self.spin_aug_scale_max.setSingleStep(0.05)
        self.spin_aug_scale_max.setDecimals(2)
        self.spin_aug_scale_max.setStyleSheet(aug_spin_style)
        self.spin_aug_scale_max.setToolTip(
            "Largest zoom factor applied. 1.20 enlarges the frame to 120%."
        )
        scale_row.addWidget(lbl_smin)
        scale_row.addWidget(self.spin_aug_scale_min)
        scale_row.addWidget(lbl_smax)
        scale_row.addWidget(self.spin_aug_scale_max)
        scale_row.addStretch()
        self._scale_min_max = [lbl_smin, self.spin_aug_scale_min,
                               lbl_smax, self.spin_aug_scale_max]
        for w in self._scale_min_max:
            w.setVisible(False)
        self.chk_aug_scale.toggled.connect(
            lambda on: [w.setVisible(on) for w in self._scale_min_max]
        )
        aug_vbox.addLayout(scale_row)

        # --- Brightness ---
        self.chk_aug_brightness = QCheckBox("Brightness")
        self.chk_aug_brightness.setChecked(False)
        self.chk_aug_brightness.setStyleSheet(aug_lbl_style)
        self.chk_aug_brightness.setToolTip(
            "Randomly brighten or darken training images.\n"
            "Helps with lighting that drifts across sessions or time of day."
        )
        bright_row = QHBoxLayout()
        bright_row.setSpacing(4)
        bright_row.addWidget(self.chk_aug_brightness)
        lbl_bmin = QLabel("min:")
        lbl_bmin.setStyleSheet(aug_lbl_style)
        self.spin_aug_bright_min = QSpinBox()
        self.spin_aug_bright_min.setRange(-100, -1)
        self.spin_aug_bright_min.setValue(-10)
        self.spin_aug_bright_min.setSuffix("%")
        self.spin_aug_bright_min.setStyleSheet(aug_spin_style)
        self.spin_aug_bright_min.setToolTip("Darkest shift applied, as % of original brightness.")
        lbl_bmax = QLabel("max:")
        lbl_bmax.setStyleSheet(aug_lbl_style)
        self.spin_aug_bright_max = QSpinBox()
        self.spin_aug_bright_max.setRange(1, 100)
        self.spin_aug_bright_max.setValue(10)
        self.spin_aug_bright_max.setSuffix("%")
        self.spin_aug_bright_max.setStyleSheet(aug_spin_style)
        self.spin_aug_bright_max.setToolTip("Brightest shift applied, as % of original brightness.")
        bright_row.addWidget(lbl_bmin)
        bright_row.addWidget(self.spin_aug_bright_min)
        bright_row.addWidget(lbl_bmax)
        bright_row.addWidget(self.spin_aug_bright_max)
        bright_row.addStretch()
        self._bright_min_max = [lbl_bmin, self.spin_aug_bright_min,
                                lbl_bmax, self.spin_aug_bright_max]
        for w in self._bright_min_max:
            w.setVisible(False)
        self.chk_aug_brightness.toggled.connect(
            lambda on: [w.setVisible(on) for w in self._bright_min_max]
        )
        aug_vbox.addLayout(bright_row)

        # --- Contrast ---
        self.chk_aug_contrast = QCheckBox("Contrast")
        self.chk_aug_contrast.setChecked(False)
        self.chk_aug_contrast.setStyleSheet(aug_lbl_style)
        self.chk_aug_contrast.setToolTip(
            "Randomly adjust image contrast.\n"
            "Helps with varying lighting conditions between sessions."
        )
        contrast_row = QHBoxLayout()
        contrast_row.setSpacing(4)
        contrast_row.addWidget(self.chk_aug_contrast)
        lbl_cmin = QLabel("min:")
        lbl_cmin.setStyleSheet(aug_lbl_style)
        self.spin_aug_contrast_min = QSpinBox()
        self.spin_aug_contrast_min.setRange(-100, -1)
        self.spin_aug_contrast_min.setValue(-10)
        self.spin_aug_contrast_min.setSuffix("%")
        self.spin_aug_contrast_min.setStyleSheet(aug_spin_style)
        self.spin_aug_contrast_min.setToolTip("Lowest contrast shift applied, as % of original.")
        lbl_cmax = QLabel("max:")
        lbl_cmax.setStyleSheet(aug_lbl_style)
        self.spin_aug_contrast_max = QSpinBox()
        self.spin_aug_contrast_max.setRange(1, 100)
        self.spin_aug_contrast_max.setValue(10)
        self.spin_aug_contrast_max.setSuffix("%")
        self.spin_aug_contrast_max.setStyleSheet(aug_spin_style)
        self.spin_aug_contrast_max.setToolTip("Highest contrast shift applied, as % of original.")
        contrast_row.addWidget(lbl_cmin)
        contrast_row.addWidget(self.spin_aug_contrast_min)
        contrast_row.addWidget(lbl_cmax)
        contrast_row.addWidget(self.spin_aug_contrast_max)
        contrast_row.addStretch()
        self._contrast_min_max = [lbl_cmin, self.spin_aug_contrast_min,
                                  lbl_cmax, self.spin_aug_contrast_max]
        for w in self._contrast_min_max:
            w.setVisible(False)
        self.chk_aug_contrast.toggled.connect(
            lambda on: [w.setVisible(on) for w in self._contrast_min_max]
        )
        aug_vbox.addLayout(contrast_row)

        self._aug_expansion_label = QLabel("")
        self._aug_expansion_label.setStyleSheet("color: #999999; font-size: 10px;")
        aug_vbox.addWidget(self._aug_expansion_label)

        # Connect all aug widgets to update summary label
        self._aug_update_widgets = [
            self.combo_aug_rotation, self.chk_aug_scale,
            self.chk_aug_brightness, self.chk_aug_contrast,
        ]
        self.combo_aug_rotation.currentIndexChanged.connect(
            lambda _: self._update_aug_expansion_label()
        )
        for chk in [self.chk_aug_scale, self.chk_aug_brightness, self.chk_aug_contrast]:
            chk.toggled.connect(self._update_aug_expansion_label)

        self._aug_options_frame.setVisible(False)
        train_vbox.addWidget(self._aug_options_frame)

        def _toggle_aug_opts(checked):
            self._aug_options_frame.setVisible(checked)
            if checked:
                self._update_aug_expansion_label()
        self.chk_augment.toggled.connect(_toggle_aug_opts)

        # --- Post-training inference (active learning) ---
        self.chk_post_infer = QCheckBox("Run inference on unlabeled frames after training")
        self.chk_post_infer.setChecked(False)
        self.chk_post_infer.setToolTip(
            "After training completes, automatically run the new model\n"
            "on all extracted frames that don't have manual annotations.\n\n"
            "Inferred masks appear in yellow on the Annotator tab.\n"
            "Right-click → 'Approve Mask' to accept them, or delete\n"
            "and re-annotate. Approved masks are included in the next\n"
            "training round, rapidly expanding your dataset.\n\n"
            "This is an active learning loop:\n"
            "  Annotate → Train → Auto-infer → Review → Retrain"
        )
        train_vbox.addWidget(self.chk_post_infer)

        post_infer_row = QHBoxLayout()
        self.lbl_post_infer_max = QLabel("  Max objects per frame:")
        self.lbl_post_infer_max.setToolTip(
            "Maximum number of objects to detect per frame during\n"
            "post-training inference. Set to the expected number of\n"
            "animals/objects in each frame."
        )
        post_infer_row.addWidget(self.lbl_post_infer_max)
        self.spin_post_infer_max = QSpinBox()
        self.spin_post_infer_max.setRange(0, 100)
        self.spin_post_infer_max.setValue(0)
        self.spin_post_infer_max.setSpecialValueText("Unlimited")
        self.spin_post_infer_max.setStyleSheet(spin_style)
        self.spin_post_infer_max.setToolTip(
            "Maximum number of objects to detect per frame during\n"
            "post-training inference. 'Unlimited' detects all objects\n"
            "above the confidence threshold."
        )
        post_infer_row.addWidget(self.spin_post_infer_max)
        train_vbox.addLayout(post_infer_row)

        post_conf_row = QHBoxLayout()
        self.lbl_post_infer_conf = QLabel("  Confidence threshold:")
        self.lbl_post_infer_conf.setToolTip(
            "Minimum confidence score for a detection to be kept.\n"
            "Lower values detect more objects but may include false\n"
            "positives. Higher values are more selective.\n\n"
            "Default 0.30 is appropriate for early training rounds\n"
            "with limited data. Increase to 0.5+ once the model\n"
            "has been trained on more annotated images."
        )
        post_conf_row.addWidget(self.lbl_post_infer_conf)
        self.spin_post_infer_conf = QDoubleSpinBox()
        self.spin_post_infer_conf.setRange(0.05, 0.95)
        self.spin_post_infer_conf.setValue(0.30)
        self.spin_post_infer_conf.setSingleStep(0.05)
        self.spin_post_infer_conf.setDecimals(2)
        self.spin_post_infer_conf.setStyleSheet(spin_style)
        self.spin_post_infer_conf.setToolTip(
            "Minimum confidence score (0.05–0.95).\n"
            "Default 0.30 works well for early active learning rounds."
        )
        post_conf_row.addWidget(self.spin_post_infer_conf)
        train_vbox.addLayout(post_conf_row)

        # Show/hide post-infer options based on checkbox
        def _toggle_post_infer_opts(checked):
            self.lbl_post_infer_max.setVisible(checked)
            self.spin_post_infer_max.setVisible(checked)
            self.lbl_post_infer_conf.setVisible(checked)
            self.spin_post_infer_conf.setVisible(checked)
        self.chk_post_infer.toggled.connect(_toggle_post_infer_opts)
        self.lbl_post_infer_max.setVisible(False)
        self.spin_post_infer_max.setVisible(False)
        self.lbl_post_infer_conf.setVisible(False)
        self.spin_post_infer_conf.setVisible(False)

        self._on_architecture_changed(0)

        self.btn_train = QPushButton("Train Model")
        self.btn_train.setStyleSheet(
            "QPushButton { background-color: #2979ff; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #448aff; }"
            "QPushButton:disabled { background-color: #333333; color: #666666; }"
        )
        self.btn_train.setToolTip(
            "Train a segmentation model on every accepted mask in this project.\n"
            "Inferred masks must be approved first — they are not used as ground truth.\n"
            "The result lands in <project>/models/ and appears in the Inference tab."
        )
        self.btn_train.clicked.connect(self._start_training)
        train_vbox.addWidget(self.btn_train)

        self.btn_show_train_window = QPushButton("Show Training Window")
        self.btn_show_train_window.setToolTip(
            "Bring back the training window: loss and mAP graph, log, and the\n"
            "per-epoch prediction previews with Dice.")
        self.btn_show_train_window.setEnabled(False)
        self.btn_show_train_window.clicked.connect(lambda _=False: self._show_seg_train_window())
        train_vbox.addWidget(self.btn_show_train_window)

        self.train_progress = QProgressBar()
        self.train_progress.setToolTip("Training progress across the configured iterations.")
        self.train_progress.setVisible(False)
        train_vbox.addWidget(self.train_progress)

        self.lbl_train_status = QLabel("")
        self.lbl_train_status.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_train_status.setWordWrap(True)
        train_vbox.addWidget(self.lbl_train_status)

        btn_row = QHBoxLayout()
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setStyleSheet(
            "QPushButton { background-color: #f57c00; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #fb8c00; }"
        )
        self.btn_pause.setToolTip("Suspend training between iterations; resume where it left off.")
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_pause.setVisible(False)
        btn_row.addWidget(self.btn_pause)

        self.btn_stop = QPushButton("Stop Training")
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #c62828; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #e53935; }"
        )
        self.btn_stop.setToolTip("End training early and keep the best checkpoint so far.")
        self.btn_stop.clicked.connect(self._stop_training)
        self.btn_stop.setVisible(False)
        btn_row.addWidget(self.btn_stop)
        train_vbox.addLayout(btn_row)

        train_group.setLayout(train_vbox)
        layout.addWidget(train_group)

    # ==================================================================
    # Classifier tab
    # ==================================================================
    def _build_classifier_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)

        spin_style = getattr(self, "_spin_style", "")

        # Classifier state
        self._cls_video_cap = None
        self._cls_frame_idx = 0
        self._cls_total_frames = 0
        self._cls_fps = 30.0
        self._cls_video_path = None
        self._cls_clip_masks = {}    # obj_id -> list of {mask, bbox, centroid, label}
        self._cls_clip_start = 0
        self._cls_mask_categories = {}  # {int_label: str_name} from model's training_config
        self._cls_model_loaded = None
        self._cls_annotations = []   # list of annotation dicts
        self._batch_clips = []       # batch extraction clip queue
        self._cls_in_queue_mode = False
        self._cls_pending_clip_mode = False
        self._cls_playback_offset = 0
        self._cls_playback_clip_idx = -1
        self._cls_speed_multiplier = 1.0
        self._cls_playback_was_playing = False
        self._pending_frames = []
        self._queue_frames = []

        # --- Load Videos ---
        vid_group = QGroupBox("Load Videos")
        vid_vbox = QVBoxLayout()
        vid_vbox.setSpacing(4)

        vid_btn_row = QHBoxLayout()
        btn_add_cls_vids = QPushButton("Add Videos")
        btn_add_cls_vids.setToolTip("Add videos for behavioral annotation.")
        btn_add_cls_vids.clicked.connect(self._add_classifier_videos)
        vid_btn_row.addWidget(btn_add_cls_vids)
        btn_clear_cls_vids = QPushButton("Clear")
        btn_clear_cls_vids.setToolTip("Remove all annotation videos.")
        btn_clear_cls_vids.clicked.connect(self._clear_classifier_videos)
        vid_btn_row.addWidget(btn_clear_cls_vids)
        vid_vbox.addLayout(vid_btn_row)

        self.list_cls_videos = QListWidget()
        self.list_cls_videos.setMaximumHeight(80)
        self.list_cls_videos.currentItemChanged.connect(self._on_cls_video_selected)
        vid_vbox.addWidget(self.list_cls_videos)

        vid_group.setLayout(vid_vbox)
        layout.addWidget(vid_group)

        # --- Mask Model ---
        model_group = QGroupBox("Mask Model")
        model_vbox = QVBoxLayout()
        model_vbox.setSpacing(4)

        model_row = QHBoxLayout()
        self.combo_cls_model = QComboBox()
        self.combo_cls_model.setToolTip(
            "Select a trained mask model for silhouette extraction.\n"
            "Defaults to the most recently trained model."
        )
        model_row.addWidget(self.combo_cls_model, 1)
        btn_refresh_cls = QPushButton("Refresh")
        btn_refresh_cls.setToolTip("Rescan the models/ directory.")
        btn_refresh_cls.clicked.connect(self._refresh_classifier_models)
        model_row.addWidget(btn_refresh_cls)
        model_vbox.addLayout(model_row)

        self.lbl_cls_model_info = QLabel("No model selected")
        self.lbl_cls_model_info.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_cls_model_info.setWordWrap(True)
        model_vbox.addWidget(self.lbl_cls_model_info)

        model_group.setLayout(model_vbox)
        layout.addWidget(model_group)

        # Behavior categories list (managed via popup, not shown in left panel)
        self.list_cls_categories = QListWidget()
        self.list_cls_categories.setVisible(False)

        # --- Clip Extraction ---
        clip_group = QGroupBox("Clip Extraction")
        clip_vbox = QVBoxLayout()
        clip_vbox.setSpacing(4)

        row_clip = QHBoxLayout()
        row_clip.addWidget(QLabel("Clip length:"))
        self.spin_cls_clip_length = QSpinBox()
        self.spin_cls_clip_length.setRange(5, 60)
        self.spin_cls_clip_length.setValue(15)
        self.spin_cls_clip_length.setStyleSheet(spin_style)
        self.spin_cls_clip_length.setToolTip(
            "Number of frames per clip (5-60).\n"
            "Default 15 frames = ~0.5s at 30fps.\n"
            "Shorter = fast behaviors (grooming).\n"
            "Longer = slow behaviors (exploration).\n\n"
            "Applies to both batch extraction (Extract Clips)\n"
            "and manual single-clip extraction (press E)."
        )
        row_clip.addWidget(self.spin_cls_clip_length)
        row_clip.addWidget(QLabel("frames"))
        clip_vbox.addLayout(row_clip)

        manual_note = QLabel(
            "Tip: press E to manually extract a single clip at the current frame."
        )
        manual_note.setStyleSheet("color: #888888; font-size: 9px;")
        manual_note.setWordWrap(True)
        clip_vbox.addWidget(manual_note)

        row_conf = QHBoxLayout()
        row_conf.addWidget(QLabel("Confidence:"))
        self.spin_cls_confidence = QDoubleSpinBox()
        self.spin_cls_confidence.setRange(0.05, 0.99)
        self.spin_cls_confidence.setValue(0.5)
        self.spin_cls_confidence.setSingleStep(0.05)
        self.spin_cls_confidence.setStyleSheet(spin_style)
        self.spin_cls_confidence.setToolTip(
            "Minimum detection confidence for mask extraction."
        )
        row_conf.addWidget(self.spin_cls_confidence)
        clip_vbox.addLayout(row_conf)

        row_max = QHBoxLayout()
        row_max.addWidget(QLabel("Max objects:"))
        self.spin_cls_max_det = QSpinBox()
        self.spin_cls_max_det.setRange(0, 100)
        self.spin_cls_max_det.setValue(0)
        self.spin_cls_max_det.setSpecialValueText("Unlimited")
        self.spin_cls_max_det.setStyleSheet(spin_style)
        self.spin_cls_max_det.setToolTip(
            "Maximum objects to detect per frame.\n"
            "'Unlimited' detects all objects above the confidence threshold."
        )
        row_max.addWidget(self.spin_cls_max_det)
        clip_vbox.addLayout(row_max)

        row_method = QHBoxLayout()
        row_method.addWidget(QLabel("Method:"))
        self.combo_batch_method = QComboBox()
        self.combo_batch_method.addItems([
            "Uniform sample", "Random sample", "Every Nth frame",
        ])
        self.combo_batch_method.setToolTip(
            "How to select clip start positions across the video.\n"
            "Uniform: evenly spaced across the video.\n"
            "Random: randomly sampled positions.\n"
            "Every Nth: one clip every N frames."
        )
        row_method.addWidget(self.combo_batch_method, 1)
        clip_vbox.addLayout(row_method)

        row_nclips = QHBoxLayout()
        self.lbl_batch_count = QLabel("Clips per video:")
        row_nclips.addWidget(self.lbl_batch_count)
        self.spin_batch_count = QSpinBox()
        self.spin_batch_count.setRange(1, 500)
        self.spin_batch_count.setValue(20)
        self.spin_batch_count.setStyleSheet(spin_style)
        self.spin_batch_count.setToolTip(
            "Number of clips to extract per video.\n"
            "For 'Every Nth frame', this is the stride in frames."
        )
        row_nclips.addWidget(self.spin_batch_count)
        clip_vbox.addLayout(row_nclips)

        self.combo_batch_method.currentIndexChanged.connect(
            lambda idx: self.lbl_batch_count.setText(
                "Stride (frames):" if idx == 2 else "Clips per video:"
            )
        )

        self.btn_batch_extract = QPushButton("Extract Clips")
        self.btn_batch_extract.setStyleSheet(
            "QPushButton { background-color: #2979ff; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #448aff; }"
            "QPushButton:disabled { background-color: #333333; color: #666666; }"
        )
        self.btn_batch_extract.setToolTip(
            "Extract clips from all loaded videos in the background.\n"
            "You can start labeling as clips finish extracting."
        )
        self.btn_batch_extract.clicked.connect(self._start_batch_extraction)
        clip_vbox.addWidget(self.btn_batch_extract)

        self.lbl_cls_extract_status = QLabel(
            "Scrub to a behavior, press E to extract clip"
        )
        self.lbl_cls_extract_status.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_cls_extract_status.setWordWrap(True)
        clip_vbox.addWidget(self.lbl_cls_extract_status)

        clip_group.setLayout(clip_vbox)
        layout.addWidget(clip_group)

        # --- Clip Queue ---
        queue_group = QGroupBox("Clip Queue")
        queue_vbox = QVBoxLayout()
        queue_vbox.setSpacing(4)

        self.list_clip_queue = QTreeWidget()
        self.list_clip_queue.setMaximumHeight(160)
        self.list_clip_queue.setColumnCount(3)
        self.list_clip_queue.setHeaderLabels(["Clip", "Frames", "Action"])
        cq_header = self.list_clip_queue.header()
        cq_header.setStretchLastSection(False)
        cq_header.setSectionResizeMode(0, QHeaderView.Stretch)
        cq_header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        cq_header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        cq_header.setSortIndicatorShown(True)
        cq_header.setSectionsClickable(True)
        self.list_clip_queue.setRootIsDecorated(False)
        self.list_clip_queue.setSortingEnabled(True)
        self.list_clip_queue.sortByColumn(0, Qt.AscendingOrder)
        self.list_clip_queue.setToolTip(
            "Extracted clips. Yellow = pending, Green = labeled.\n"
            "Click a clip or press Up/Down to navigate.\n"
            "Selected clip auto-plays in the preview."
        )
        self.list_clip_queue.currentItemChanged.connect(self._on_clip_queue_selected)
        queue_vbox.addWidget(self.list_clip_queue)

        self.lbl_cls_annotation_stats = QLabel("No clips yet")
        self.lbl_cls_annotation_stats.setStyleSheet("color: #cccccc; font-size: 10px;")
        self.lbl_cls_annotation_stats.setWordWrap(True)
        queue_vbox.addWidget(self.lbl_cls_annotation_stats)

        del_btn_row = QHBoxLayout()
        self.btn_clear_all_labels = QPushButton("Clear Labels")
        self.btn_clear_all_labels.setStyleSheet(
            "QPushButton { background-color: #f9a825; color: #1a1a1a; font-weight: bold; "
            "padding: 4px 8px; border-radius: 3px; font-size: 10px; }"
            "QPushButton:hover { background-color: #fdd835; }"
        )
        self.btn_clear_all_labels.setToolTip("Reset all clips to pending (remove behavior assignments).")
        self.btn_clear_all_labels.clicked.connect(self._clear_all_clip_labels)
        del_btn_row.addWidget(self.btn_clear_all_labels)

        self.btn_delete_selected_clip = QPushButton("Delete Selected")
        self.btn_delete_selected_clip.setStyleSheet(
            "QPushButton { background-color: #c62828; color: white; font-weight: bold; "
            "padding: 4px 8px; border-radius: 3px; font-size: 10px; }"
            "QPushButton:hover { background-color: #e53935; }"
        )
        self.btn_delete_selected_clip.setToolTip("Delete the selected clip from disk.")
        self.btn_delete_selected_clip.clicked.connect(self._delete_selected_clips)
        del_btn_row.addWidget(self.btn_delete_selected_clip)

        self.btn_delete_all_clips = QPushButton("Delete All")
        self.btn_delete_all_clips.setStyleSheet(
            "QPushButton { background-color: #c62828; color: white; font-weight: bold; "
            "padding: 4px 8px; border-radius: 3px; font-size: 10px; }"
            "QPushButton:hover { background-color: #e53935; }"
        )
        self.btn_delete_all_clips.setToolTip("Delete all clips from disk.")
        self.btn_delete_all_clips.clicked.connect(self._delete_all_clips)
        del_btn_row.addWidget(self.btn_delete_all_clips)
        queue_vbox.addLayout(del_btn_row)

        self.btn_reextract_clips = QPushButton("Re-extract Clips")
        self.btn_reextract_clips.setStyleSheet(
            "QPushButton { background-color: #1565c0; color: white; font-weight: bold; "
            "padding: 5px 10px; border-radius: 3px; font-size: 10px; }"
            "QPushButton:hover { background-color: #1976d2; }"
        )
        self.btn_reextract_clips.setToolTip(
            "Re-run the currently selected mask model on all existing clips.\n"
            "Use after training a new mask model to update silhouette masks\n"
            "without losing your behavioral annotations."
        )
        self.btn_reextract_clips.clicked.connect(self._reextract_clips)
        queue_vbox.addWidget(self.btn_reextract_clips)

        # Enable multi-selection in clip queue
        self.list_clip_queue.setSelectionMode(QTreeWidget.ExtendedSelection)

        queue_group.setLayout(queue_vbox)
        layout.addWidget(queue_group)

        # --- Train Classifier ---
        cls_train_group = QGroupBox("Train Classifier")
        cls_train_vbox = QVBoxLayout()
        cls_train_vbox.setSpacing(4)
        spin_style = self._spin_style

        cls_train_info = QLabel(
            "Train a CNN on time-colored silhouette contour composites\n"
            "from your annotated clips."
        )
        cls_train_info.setStyleSheet("color: #888888; font-size: 9px;")
        cls_train_info.setWordWrap(True)
        cls_train_vbox.addWidget(cls_train_info)

        # Training data summary
        self.lbl_cls_train_data = QLabel("Training data: —")
        self.lbl_cls_train_data.setStyleSheet("color: #cccccc; font-size: 10px;")
        self.lbl_cls_train_data.setWordWrap(True)
        cls_train_vbox.addWidget(self.lbl_cls_train_data)

        # System info
        self.lbl_cls_system_info = QLabel("System: detecting...")
        self.lbl_cls_system_info.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_cls_system_info.setWordWrap(True)
        cls_train_vbox.addWidget(self.lbl_cls_system_info)
        self._populate_cls_system_info()

        self.lbl_cls_train_reqs = QLabel("")
        self.lbl_cls_train_reqs.setStyleSheet(
            "color: #ff9800; font-size: 9px; padding: 2px 0px;"
        )
        self.lbl_cls_train_reqs.setWordWrap(True)
        cls_train_vbox.addWidget(self.lbl_cls_train_reqs)

        # -- Backbone --
        tip_backbone = (
            "CNN architecture used as the image classifier.\n\n"
            "ResNet-18: lightweight, fast to train, good for small datasets\n"
            "  (20-200 composites). Recommended starting point.\n"
            "ResNet-34: deeper network with more capacity. Better for\n"
            "  larger datasets (200+) or when behaviors are visually\n"
            "  similar and harder to distinguish.\n"
            "MobileNetV3: very small and fast. Good for quick experiments\n"
            "  or when you plan to run inference on CPU. Slightly less\n"
            "  accurate than ResNet-18 on small datasets."
        )
        row = QHBoxLayout()
        lbl = QLabel("Backbone:")
        lbl.setToolTip(tip_backbone)
        row.addWidget(lbl)
        self.combo_cls_backbone = QComboBox()
        self.combo_cls_backbone.addItems(["ResNet-18", "ResNet-34", "MobileNetV3"])
        self.combo_cls_backbone.setToolTip(tip_backbone)
        row.addWidget(self.combo_cls_backbone)
        cls_train_vbox.addLayout(row)

        self.chk_cls_freeze = QCheckBox("Freeze backbone (recommended for <100 clips)")
        self.chk_cls_freeze.setChecked(True)
        self.chk_cls_freeze.setToolTip(
            "Freeze the pretrained CNN backbone and only train\n"
            "the final classification layer.\n\n"
            "ON (default): uses ImageNet features as-is and only\n"
            "  learns behavior → class mapping. Much less prone to\n"
            "  overfitting with small datasets (<100 composites).\n"
            "OFF: fine-tunes the entire network. Better when you\n"
            "  have 100+ composites per class, but risks overfitting\n"
            "  on small datasets."
        )
        cls_train_vbox.addWidget(self.chk_cls_freeze)

        # -- Training Iterations --
        tip_iters = (
            "Number of full passes (epochs) through the training data.\n\n"
            "Each iteration processes every composite image once. More\n"
            "iterations give the model more chances to learn, but too\n"
            "many can cause overfitting.\n\n"
            "If early stop patience is set, training will stop\n"
            "automatically when validation loss plateaus.\n\n"
            "50: good default for most datasets.\n"
            "100-200: use with larger or more complex datasets."
        )
        row = QHBoxLayout()
        lbl = QLabel("Training Iterations:")
        lbl.setToolTip(tip_iters)
        row.addWidget(lbl)
        self.spin_cls_epochs = QSpinBox()
        self.spin_cls_epochs.setRange(100, 5000)
        self.spin_cls_epochs.setValue(500)
        self.spin_cls_epochs.setSingleStep(100)
        self.spin_cls_epochs.setToolTip(tip_iters)
        self.spin_cls_epochs.setStyleSheet(spin_style)
        row.addWidget(self.spin_cls_epochs)
        cls_train_vbox.addLayout(row)

        # -- Early Stop Patience --
        tip_patience = (
            "Stop training if validation loss does not improve\n"
            "for this many consecutive epochs.\n\n"
            "50: good default — gives the model enough time to\n"
            "  recover from temporary plateaus.\n"
            "Lower values stop sooner but risk cutting off learning.\n"
            "Set equal to Training Iterations to disable early stopping."
        )
        row = QHBoxLayout()
        lbl = QLabel("Early Stop Patience:")
        lbl.setToolTip(tip_patience)
        row.addWidget(lbl)
        self.spin_cls_patience = QSpinBox()
        self.spin_cls_patience.setRange(5, 500)
        self.spin_cls_patience.setValue(50)
        self.spin_cls_patience.setSingleStep(10)
        self.spin_cls_patience.setToolTip(tip_patience)
        self.spin_cls_patience.setStyleSheet(spin_style)
        row.addWidget(self.spin_cls_patience)
        cls_train_vbox.addLayout(row)

        # -- Learning Rate --
        tip_cls_lr = (
            "Controls how much model weights change per training step.\n\n"
            "Higher = faster learning but risk of instability (loss\n"
            "  spikes or model fails to converge).\n"
            "Lower = more stable but slower training.\n\n"
            "0.001: recommended default for AdamW optimizer.\n"
            "0.0001: use if training loss is unstable or spiky.\n"
            "0.01: use if training is very slow to converge.\n\n"
            "A cosine annealing schedule gradually reduces the LR\n"
            "toward zero over the course of training."
        )
        row = QHBoxLayout()
        lbl = QLabel("Learning rate:")
        lbl.setToolTip(tip_cls_lr)
        row.addWidget(lbl)
        self.spin_cls_lr = QDoubleSpinBox()
        self.spin_cls_lr.setRange(0.0001, 0.01)
        self.spin_cls_lr.setValue(0.001)
        self.spin_cls_lr.setSingleStep(0.0001)
        self.spin_cls_lr.setDecimals(4)
        self.spin_cls_lr.setToolTip(tip_cls_lr)
        self.spin_cls_lr.setStyleSheet(spin_style)
        row.addWidget(self.spin_cls_lr)
        cls_train_vbox.addLayout(row)

        # -- Batch Size --
        tip_cls_batch = (
            "Number of composite images processed per training step.\n\n"
            "Larger batches give more stable gradient estimates and\n"
            "faster training, but use more GPU memory.\n\n"
            "16: good default for 128x128 composites (very small images).\n"
            "8: use if you have very few training examples (<20).\n"
            "32: use with larger datasets (100+) for faster training."
        )
        row = QHBoxLayout()
        lbl = QLabel("Batch size:")
        lbl.setToolTip(tip_cls_batch)
        row.addWidget(lbl)
        self.spin_cls_batch = QSpinBox()
        self.spin_cls_batch.setRange(4, 64)
        self.spin_cls_batch.setValue(16)
        self.spin_cls_batch.setToolTip(tip_cls_batch)
        self.spin_cls_batch.setStyleSheet(spin_style)
        row.addWidget(self.spin_cls_batch)
        cls_train_vbox.addLayout(row)

        # -- Validation Split --
        tip_cls_val = (
            "Fraction of composites held out for validation.\n\n"
            "These images are NOT used for training. After each epoch,\n"
            "validation loss is computed to detect overfitting and\n"
            "trigger early stopping.\n\n"
            "0.20 (20%%): good default. E.g., 50 clips → 40 train, 10 val.\n"
            "0.10: use with very small datasets (<20 clips).\n"
            "0.00: train on all clips. Not recommended — early stopping\n"
            "  won't work and overfitting can't be detected."
        )
        row = QHBoxLayout()
        lbl = QLabel("Validation split:")
        lbl.setToolTip(tip_cls_val)
        row.addWidget(lbl)
        self.spin_cls_val = QDoubleSpinBox()
        self.spin_cls_val.setRange(0.0, 0.5)
        self.spin_cls_val.setValue(0.20)
        self.spin_cls_val.setSingleStep(0.05)
        self.spin_cls_val.setDecimals(2)
        self.spin_cls_val.setToolTip(tip_cls_val)
        self.spin_cls_val.setStyleSheet(spin_style)
        row.addWidget(self.spin_cls_val)
        cls_train_vbox.addLayout(row)

        # -- Data Augmentation --
        aug_group = QGroupBox("Data augmentation")
        aug_vbox = QVBoxLayout()
        aug_vbox.setSpacing(4)

        rot_tip = (
            "Random continuous rotation applied each batch.\n"
            "±180° for top-down views (animal faces any direction).\n"
            "±15° for side views (animal is roughly horizontal).\n"
            "Select 'None' to disable rotation augmentation.\n\n"
            "Silhouette composites have black backgrounds,\n"
            "so rotation is the most useful augmentation."
        )
        rot_row = QHBoxLayout()
        rot_row.addWidget(QLabel("Rotation:"))
        self.combo_cls_aug_rotation = QComboBox()
        self.combo_cls_aug_rotation.addItems(["None", "±15°", "±180°"])
        self.combo_cls_aug_rotation.setCurrentIndex(0)
        self.combo_cls_aug_rotation.setMinimumWidth(80)
        self.combo_cls_aug_rotation.setToolTip(rot_tip)
        self.combo_cls_aug_rotation.setStyleSheet(spin_style)
        rot_row.addWidget(self.combo_cls_aug_rotation)
        aug_vbox.addLayout(rot_row)

        aug_group.setLayout(aug_vbox)
        cls_train_vbox.addWidget(aug_group)

        self.btn_train_classifier = QPushButton("Train Action Classifier")
        self.btn_train_classifier.setStyleSheet(
            "QPushButton { background-color: #7b1fa2; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #9c27b0; }"
            "QPushButton:disabled { background-color: #333333; color: #666666; }"
        )
        self.btn_train_classifier.setToolTip(
            "Train a behavior classifier on the annotated clips.\n"
            "Requires at least 2 behavior categories with labeled clips."
        )
        self.btn_train_classifier.clicked.connect(self._start_classifier_training)
        self.btn_train_classifier.setEnabled(False)
        cls_train_vbox.addWidget(self.btn_train_classifier)

        self.cls_train_progress = QProgressBar()
        self.cls_train_progress.setVisible(False)
        cls_train_vbox.addWidget(self.cls_train_progress)

        cls_train_btn_row = QHBoxLayout()
        cls_train_btn_row.setSpacing(6)
        self.btn_cls_stop = QPushButton("Stop Training")
        self.btn_cls_stop.setStyleSheet(
            "QPushButton { background-color: #c62828; border: none; border-radius: 3px; "
            "padding: 4px 12px; color: #ffffff; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: #e53935; }"
        )
        self.btn_cls_stop.setToolTip("End classifier training early and keep the best epoch so far.")
        self.btn_cls_stop.clicked.connect(self._stop_cls_training)
        self.btn_cls_stop.setVisible(False)
        cls_train_btn_row.addWidget(self.btn_cls_stop)
        cls_train_btn_row.addStretch()
        cls_train_vbox.addLayout(cls_train_btn_row)

        self.lbl_cls_train_status = QLabel("")
        self.lbl_cls_train_status.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_cls_train_status.setWordWrap(True)
        cls_train_vbox.addWidget(self.lbl_cls_train_status)

        cls_train_group.setLayout(cls_train_vbox)
        layout.addWidget(cls_train_group)

        layout.addStretch()
        scroll.setWidget(widget)
        self.tab_widget.addTab(scroll, "Behavior")

    def _build_tracking_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)

        # --- Video Queue (top) ---
        video_group = QGroupBox("Video Queue")
        video_vbox = QVBoxLayout()
        video_vbox.setSpacing(4)

        vid_btn_row = QHBoxLayout()
        btn_add_vids = QPushButton("Add Videos")
        btn_add_vids.setToolTip("Add individual video files to the inference queue.")
        btn_add_vids.clicked.connect(self._add_tracking_videos)
        vid_btn_row.addWidget(btn_add_vids)
        btn_add_vid_folder = QPushButton("Add Folder")
        btn_add_vid_folder.setToolTip(
            "Add all video files from a folder to the inference queue."
        )
        btn_add_vid_folder.clicked.connect(self._add_tracking_folder)
        vid_btn_row.addWidget(btn_add_vid_folder)
        btn_clear_vids = QPushButton("Clear")
        btn_clear_vids.setToolTip("Remove all videos from the queue.")
        btn_clear_vids.clicked.connect(self._clear_tracking_videos)
        vid_btn_row.addWidget(btn_clear_vids)
        btn_exits = QPushButton("Exits...")
        btn_exits.setToolTip(
            "Draw each camera's exits (the openings in the wall where animals come\n"
            "and go) for the queued videos' folders; saved as exits.json beside the\n"
            "videos. Animal counts use them: an animal that vanishes at an exit has\n"
            "left, one that vanishes anywhere else is hiding and stays counted.")
        btn_exits.clicked.connect(self._open_exits)
        vid_btn_row.addWidget(btn_exits)
        video_vbox.addLayout(vid_btn_row)

        self.list_track_videos = QListWidget()
        self.list_track_videos.setMaximumHeight(120)
        self.list_track_videos.setToolTip("Videos queued for inference. All will be processed sequentially.")
        self.list_track_videos.currentItemChanged.connect(self._on_tracking_video_selected)
        video_vbox.addWidget(self.list_track_videos)

        video_group.setLayout(video_vbox)
        layout.addWidget(video_group)

        # --- Tracking Settings (model + inference params) ---
        settings_group = QGroupBox("Tracking Settings")
        settings_vbox = QVBoxLayout()
        settings_vbox.setSpacing(4)

        model_row = QHBoxLayout()
        lbl_model = QLabel("Tracking model:")
        model_row.addWidget(lbl_model)
        self.combo_track_model = QComboBox()
        self.combo_track_model.setToolTip(
            "Select a trained detection/segmentation model.\n"
            "Models from this project's models/ directory are listed\n"
            "automatically; 'Browse…' points at a model trained in another\n"
            "project — models are standalone, so any run folder works."
        )
        self.combo_track_model.currentIndexChanged.connect(self._on_track_model_changed)
        model_row.addWidget(self.combo_track_model, 1)
        btn_refresh_models = QPushButton("Refresh")
        btn_refresh_models.setToolTip("Rescan the models/ directory for trained models.")
        btn_refresh_models.clicked.connect(self._refresh_model_list)
        model_row.addWidget(btn_refresh_models)
        settings_vbox.addLayout(model_row)

        self.lbl_track_model_info = PathLabel("No model selected")
        self.lbl_track_model_info.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_track_model_info.setWordWrap(True)
        settings_vbox.addWidget(self.lbl_track_model_info)

        self.lbl_track_system_info = QLabel("")
        self.lbl_track_system_info.setStyleSheet("color: #888888; font-size: 10px;")
        self.lbl_track_system_info.setWordWrap(True)
        settings_vbox.addWidget(self.lbl_track_system_info)

        row0 = QHBoxLayout()
        row0.addWidget(QLabel("Max objects:"))
        self.spin_track_max_det = QSpinBox()
        self.spin_track_max_det.setRange(0, 100)
        self.spin_track_max_det.setValue(0)
        self.spin_track_max_det.setSpecialValueText("Unlimited")
        self.spin_track_max_det.setStyleSheet(self._spin_style)
        self.spin_track_max_det.setToolTip(
            "Maximum number of objects/masks to detect per frame.\n"
            "'Unlimited' detects all objects above the confidence\n"
            "threshold. Set a number to keep only the top-N highest-\n"
            "confidence detections each frame."
        )
        row0.addWidget(self.spin_track_max_det)
        settings_vbox.addLayout(row0)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Confidence:"))
        self.spin_track_confidence = QDoubleSpinBox()
        self.spin_track_confidence.setRange(0.05, 0.99)
        self.spin_track_confidence.setValue(0.5)
        self.spin_track_confidence.setSingleStep(0.05)
        self.spin_track_confidence.setStyleSheet(self._spin_style)
        self.spin_track_confidence.setToolTip(
            "Minimum detection confidence score (0.05–0.99).\n"
            "Higher = fewer but more reliable detections.\n"
            "Lower = more detections but more false positives.\n"
            "Default 0.5 is a good starting point."
        )
        row1.addWidget(self.spin_track_confidence)
        settings_vbox.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Max disappear:"))
        self.combo_track_disappear = QComboBox()
        self.combo_track_disappear.addItems(["Auto", "Never", "6", "30", "60", "90", "150", "300"])
        self.combo_track_disappear.setToolTip(
            "Max analysed frames an object can vanish before its track ends.\n"
            "Auto (recommended): ByteTrack linker 6 (a short gap; the names step\n"
            "joins the pieces), never with Max objects 1; Centroid linker never.\n"
            "Never: tracks persist for the entire video."
        )
        row2.addWidget(self.combo_track_disappear)
        row2.addWidget(QLabel("frames"))
        settings_vbox.addLayout(row2)

        row_step = QHBoxLayout()
        row_step.addWidget(QLabel("Analyse every:"))
        self.spin_track_step = QSpinBox()
        self.spin_track_step.setRange(1, 300)
        self.spin_track_step.setValue(1)
        self.spin_track_step.setStyleSheet(self._spin_style)
        self.spin_track_step.setToolTip(
            "Detect and track every Nth frame only (1 = every frame).\n"
            "3 on a 30 fps video = 10 positions per second, about 3x faster.\n"
            "Frame numbers and times in the trajectories stay the video's;\n"
            "the tracked video shows the analysed frames at fps / N.\n"
            "Max disappear then counts analysed frames."
        )
        row_step.addWidget(self.spin_track_step)
        row_step.addWidget(QLabel("frame(s)"))
        settings_vbox.addLayout(row_step)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("IoU threshold:"))
        self.spin_track_iou = QDoubleSpinBox()
        self.spin_track_iou.setRange(0.05, 0.95)
        self.spin_track_iou.setValue(0.3)
        self.spin_track_iou.setSingleStep(0.05)
        self.spin_track_iou.setStyleSheet(self._spin_style)
        self.spin_track_iou.setToolTip(
            "Minimum mask IoU to match a detection to an existing track (0.05–0.95).\n"
            "Higher = stricter matching (fewer identity swaps, but more track breaks).\n"
            "Lower = more lenient (tracks persist longer, but may swap IDs).\n"
            "Default 0.3 works well for most scenarios."
        )
        row3.addWidget(self.spin_track_iou)
        settings_vbox.addLayout(row3)

        row_match = QHBoxLayout()
        row_match.addWidget(QLabel("Matching:"))
        self.combo_track_matching = QComboBox()
        self.combo_track_matching.addItems(["Hungarian (optimal)", "Greedy (fast)"])
        self.combo_track_matching.setToolTip(
            "Algorithm for matching detections to existing tracks.\n"
            "Hungarian: globally optimal assignment via linear sum assignment.\n"
            "  Best accuracy, slightly slower. Recommended default.\n"
            "Greedy: assigns nearest centroid pairs in order of distance.\n"
            "  Faster, but can make suboptimal assignments with many objects."
        )
        row_match.addWidget(self.combo_track_matching)
        settings_vbox.addLayout(row_match)

        row_link = QHBoxLayout()
        row_link.addWidget(QLabel("Linker:"))
        self.combo_track_linker = QComboBox()
        self.combo_track_linker.addItems(["ByteTrack (overlap + motion)", "Centroid (before Nov 2026)"])
        self.combo_track_linker.setToolTip(
            "How each frame's detections join tracks.\n"
            "ByteTrack (default): centroid distance plus mask overlap, confident\n"
            "  detections first (low-confidence ones only continue a track),\n"
            "  and a motion prediction. Far fewer swaps and broken tracks where\n"
            "  animals crowd together.\n"
            "Centroid: the linker before November 2026 (nearest centroid; with\n"
            "  Matching above). Use it to repeat an older run."
        )
        row_link.addWidget(self.combo_track_linker)
        settings_vbox.addLayout(row_link)
        # linker settings without a widget (gate, two-pass split, ...), from the
        # command line or --settings-from; passed on to the run as given
        self._track_linker_extra: Dict = {}

        row_res = QHBoxLayout()
        row_res.addWidget(QLabel("Resolution:"))
        self.combo_track_resolution = QComboBox()
        self.combo_track_resolution.addItems([
            "Trained (default)", "256px", "384px", "512px", "640px", "800px",
        ])
        self.combo_track_resolution.setToolTip(
            "Max image dimension sent to the model for inference.\n"
            "Trained: uses the resolution the model was trained at.\n"
            "Lower = faster inference but less accurate on small objects.\n"
            "For large objects relative to the frame, 384–512px is usually sufficient."
        )
        row_res.addWidget(self.combo_track_resolution)
        settings_vbox.addLayout(row_res)

        settings_group.setLayout(settings_vbox)
        layout.addWidget(settings_group)

        # --- Behavior Classification ---
        cls_group = QGroupBox("Behavior Classification")
        cls_vbox = QVBoxLayout()
        cls_vbox.setSpacing(4)

        self.chk_behavior_cls = QCheckBox("Enable behavior classification")
        self.chk_behavior_cls.setChecked(False)
        self.chk_behavior_cls.setToolTip(
            "Run a trained behavior classifier on tracked objects.\n\n"
            "When enabled, each tracked object accumulates mask data\n"
            "over a sliding window, generates a silhouette composite,\n"
            "and classifies the behavior using the selected model.\n\n"
            "Requires a trained classifier model from the Behavior tab."
        )
        self.chk_behavior_cls.toggled.connect(self._on_behavior_cls_toggled)
        cls_vbox.addWidget(self.chk_behavior_cls)

        self._behavior_cls_container = QWidget()
        cls_opts = QVBoxLayout()
        cls_opts.setContentsMargins(0, 0, 0, 0)
        cls_opts.setSpacing(4)

        row_bcm = QHBoxLayout()
        lbl_bcm = QLabel("Classifier model:")
        row_bcm.addWidget(lbl_bcm)
        self.combo_behavior_model = QComboBox()
        self.combo_behavior_model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_behavior_model.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.combo_behavior_model.setToolTip(
            "Select a trained behavior classifier model.\n"
            "Models are saved in action_classifier/model/ after training.\n"
            "'Browse…' points at a classifier trained in another project."
        )
        self.combo_behavior_model.currentIndexChanged.connect(
            self._on_behavior_model_changed
        )
        row_bcm.addWidget(self.combo_behavior_model, 1)
        btn_refresh_cls = QPushButton("Refresh")
        btn_refresh_cls.setToolTip("Rescan for trained classifier models.")
        btn_refresh_cls.clicked.connect(self._refresh_classifier_model_list)
        row_bcm.addWidget(btn_refresh_cls)
        cls_opts.addLayout(row_bcm)

        self.lbl_behavior_model_info = PathLabel("No classifier model found")
        self.lbl_behavior_model_info.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_behavior_model_info.setWordWrap(True)
        cls_opts.addWidget(self.lbl_behavior_model_info)

        row_nc = QHBoxLayout()
        lbl_nc = QLabel("NC threshold:")
        lbl_nc.setToolTip(
            "Confidence threshold for classification.\n"
            "Predictions below this confidence are labeled NC (not classified)."
        )
        row_nc.addWidget(lbl_nc)
        self.spin_nc_threshold = QDoubleSpinBox()
        self.spin_nc_threshold.setRange(0.10, 0.95)
        self.spin_nc_threshold.setValue(0.50)
        self.spin_nc_threshold.setSingleStep(0.05)
        self.spin_nc_threshold.setDecimals(2)
        self.spin_nc_threshold.setStyleSheet(self._spin_style)
        self.spin_nc_threshold.setToolTip(
            "Minimum softmax confidence to assign a behavior label.\n\n"
            "0.50 (default): predictions must be >50% confident.\n"
            "Lower: more predictions, but more noise.\n"
            "Higher: fewer predictions, but more reliable."
        )
        row_nc.addWidget(self.spin_nc_threshold)
        cls_opts.addLayout(row_nc)

        row_win = QHBoxLayout()
        lbl_win = QLabel("Window size:")
        lbl_win.setToolTip("Number of frames used to generate each behavior composite.")
        row_win.addWidget(lbl_win)
        self.spin_cls_window = QSpinBox()
        self.spin_cls_window.setRange(5, 60)
        self.spin_cls_window.setValue(15)
        self.spin_cls_window.setSingleStep(5)
        self.spin_cls_window.setStyleSheet(self._spin_style)
        self.spin_cls_window.setToolTip(
            "Number of consecutive frames used to build a silhouette\n"
            "composite for behavior classification.\n\n"
            "15 (default): ~0.5s at 30fps. Good for quick behaviors.\n"
            "30: ~1s. Better for slower behaviors like grooming.\n"
            "Should roughly match the clip length used during training."
        )
        row_win.addWidget(self.spin_cls_window)
        row_win.addWidget(QLabel("frames"))
        cls_opts.addLayout(row_win)

        row_bout = QHBoxLayout()
        lbl_bout = QLabel("Min bout length:")
        lbl_bout.setToolTip(
            "Minimum consecutive frames for a behavior label to be kept.\n"
            "Shorter bouts are relabeled NC to suppress flickering."
        )
        row_bout.addWidget(lbl_bout)
        self.spin_min_bout = QSpinBox()
        self.spin_min_bout.setRange(1, 30)
        self.spin_min_bout.setValue(5)
        self.spin_min_bout.setStyleSheet(self._spin_style)
        self.spin_min_bout.setToolTip(
            "Behavior bouts shorter than this many frames\n"
            "are replaced with NC (not classified).\n\n"
            "5 (default): suppresses brief flickering between classes.\n"
            "1: no filtering — keep every per-frame prediction.\n"
            "10-15: aggressive smoothing for noisy predictions."
        )
        row_bout.addWidget(self.spin_min_bout)
        row_bout.addWidget(QLabel("frames"))
        cls_opts.addLayout(row_bout)

        row_gap = QHBoxLayout()
        lbl_gap = QLabel("Uncertainty gap:")
        lbl_gap.setToolTip(
            "Minimum gap between top-2 class probabilities.\n"
            "If the gap is smaller, the prediction is labeled NC."
        )
        row_gap.addWidget(lbl_gap)
        self.spin_uncertain_gap = QDoubleSpinBox()
        self.spin_uncertain_gap.setRange(0.0, 0.50)
        self.spin_uncertain_gap.setValue(0.10)
        self.spin_uncertain_gap.setSingleStep(0.05)
        self.spin_uncertain_gap.setDecimals(2)
        self.spin_uncertain_gap.setStyleSheet(self._spin_style)
        self.spin_uncertain_gap.setToolTip(
            "If the difference between the top prediction's confidence\n"
            "and the second-best is below this threshold, the frame\n"
            "is labeled NC (ambiguous prediction).\n\n"
            "0.10 (default): top class must be ≥10%% more confident\n"
            "  than the runner-up.\n"
            "0.00: disable this check (rely on NC threshold only).\n"
            "0.20: stricter — requires a clear winner."
        )
        row_gap.addWidget(self.spin_uncertain_gap)
        cls_opts.addLayout(row_gap)

        self._behavior_cls_container.setLayout(cls_opts)
        cls_vbox.addWidget(self._behavior_cls_container)

        cls_group.setLayout(cls_vbox)
        layout.addWidget(cls_group)

        self._behavior_cls_container.setVisible(False)

        # --- Run Inference ---
        ctrl_group = QGroupBox("Run Inference")
        ctrl_vbox = QVBoxLayout()
        ctrl_vbox.setSpacing(4)

        row_device = QHBoxLayout()
        row_device.addWidget(QLabel("Device:"))
        self.combo_track_device = QComboBox()
        self.combo_track_device.addItems(["CPU", "Auto", "CUDA (GPU)", "MPS (Apple Silicon)"])
        self.combo_track_device.setToolTip(
            "Hardware device for inference.\n"
            "CPU: recommended for Apple Silicon Macs (~5x faster than MPS for detection).\n"
            "Auto: uses CUDA if available, otherwise CPU.\n"
            "CUDA: NVIDIA GPU (fastest when available).\n"
            "MPS: Apple Silicon GPU via Metal (slower than CPU for detection models)."
        )
        row_device.addWidget(self.combo_track_device)
        ctrl_vbox.addLayout(row_device)

        self.chk_track_masks = QCheckBox("Generate mask overlays (slower)")
        self.chk_track_masks.setChecked(False)
        self.chk_track_masks.setToolTip(
            "Controls whether the model predicts pixel-level masks.\n\n"
            "ON: the model generates a silhouette mask for each detection.\n"
            "  • Centroids are computed from mask pixels (more accurate).\n"
            "  • Contour outlines are drawn on the tracked video.\n"
            "  • mask_area in the CSV reflects actual pixel area.\n"
            "  • ~2x slower for Mask R-CNN models.\n\n"
            "OFF: only bounding boxes are used.\n"
            "  • Centroids are computed from box centers.\n"
            "  • Rectangles are drawn on the tracked video.\n"
            "  • mask_area in the CSV reflects box area.\n"
            "  • Faster inference."
        )
        ctrl_vbox.addWidget(self.chk_track_masks)

        self.chk_create_tracked_video = QCheckBox("Create tracked video")
        self.chk_create_tracked_video.setChecked(True)
        self.chk_create_tracked_video.setToolTip(
            "Save an annotated video with tracking overlays.\n\n"
            "ON: write an annotated .mp4 with bounding boxes / masks.\n"
            "OFF: skip video output for faster processing (CSV only)."
        )
        ctrl_vbox.addWidget(self.chk_create_tracked_video)

        self.chk_save_masks = QCheckBox("Save masks for proofreading")
        self.chk_save_masks.setChecked(True)
        self.chk_save_masks.setToolTip(
            "Write every frame's silhouettes to <video>_MaskTracker/\n"
            "<video>_tracks.h5 alongside the CSV.\n\n"
            "ON: track proofreading, re-running behavior classification, and\n"
            "  posture metrics all become offline passes over this file.\n"
            "  ~0.3 KB per detection (about 30 MB for a 30-min two-animal\n"
            "  1080p run) and under 1% added to inference time.\n"
            "OFF: masks are computed and discarded, so any of the above needs\n"
            "  a full re-run of detection over the video."
        )
        ctrl_vbox.addWidget(self.chk_save_masks)

        self.chk_inference_preview = QCheckBox("Show inference preview")
        self.chk_inference_preview.setChecked(True)
        self.chk_inference_preview.setToolTip(
            "Display annotated frames in the preview window during inference.\n\n"
            "ON: see live tracking + behavior overlays as videos are processed.\n"
            "OFF: skip rendering to the preview window for faster processing."
        )
        ctrl_vbox.addWidget(self.chk_inference_preview)

        row_par = QHBoxLayout()
        self.chk_parallel_videos = QCheckBox("Several videos at once")
        self.chk_parallel_videos.setChecked(False)
        self.chk_parallel_videos.setToolTip(
            "Track several queued videos at the same time, one worker process\n"
            "per video. One video at a time leaves the GPU mostly idle: the\n"
            "work around the model (reading, tracking, drawing, writing) runs\n"
            "on the CPU one step after another, and separate workers overlap it.\n\n"
            "The preview pane shows a small tile per running video. Each video's\n"
            "outputs are the same as when it runs alone."
        )
        row_par.addWidget(self.chk_parallel_videos)
        row_par.addStretch()
        lbl_par = QLabel("At once:")
        row_par.addWidget(lbl_par)
        self.spin_parallel_videos = QSpinBox()
        self.spin_parallel_videos.setRange(0, 16)
        self.spin_parallel_videos.setSpecialValueText("Auto")
        self.spin_parallel_videos.setValue(0)
        self.spin_parallel_videos.setStyleSheet(self._spin_style)
        self.spin_parallel_videos.setToolTip(
            "How many videos run at once.\n\n"
            "Auto: as many as this machine can take, the smallest of physical\n"
            "CPU cores / 3, free GPU memory / 1.5 GB, available RAM / 3 GB,\n"
            "8, and the number of queued videos.\n"
            "A number: that many (never more than the queue)."
        )
        lbl_par.setToolTip(self.spin_parallel_videos.toolTip())
        row_par.addWidget(self.spin_parallel_videos)
        ctrl_vbox.addLayout(row_par)

        btn_row = QHBoxLayout()
        self.btn_start_tracking = QPushButton("Run Inference")
        self.btn_start_tracking.setStyleSheet(
            "QPushButton { background-color: #2979ff; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #448aff; }"
            "QPushButton:disabled { background-color: #333333; color: #666666; }"
        )
        self.btn_start_tracking.setToolTip("Run inference on all queued videos.")
        self.btn_start_tracking.clicked.connect(self._start_tracking)
        self.btn_start_tracking.setEnabled(False)
        btn_row.addWidget(self.btn_start_tracking)

        self.btn_track_pause = QPushButton("Pause")
        self.btn_track_pause.setStyleSheet(
            "QPushButton { background-color: #f57c00; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #ff9800; }"
        )
        self.btn_track_pause.setToolTip("Suspend inference between frames; resume where it left off.")
        self.btn_track_pause.clicked.connect(self._toggle_tracking_pause)
        self.btn_track_pause.setVisible(False)
        btn_row.addWidget(self.btn_track_pause)

        self.btn_track_stop = QPushButton("Stop")
        self.btn_track_stop.setStyleSheet(
            "QPushButton { background-color: #c62828; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #e53935; }"
        )
        self.btn_track_stop.setToolTip("Abort the run. Videos already finished keep their output.")
        self.btn_track_stop.clicked.connect(self._stop_tracking)
        self.btn_track_stop.setVisible(False)
        btn_row.addWidget(self.btn_track_stop)
        ctrl_vbox.addLayout(btn_row)

        self.lbl_track_status = QLabel("Ready")
        self.lbl_track_status.setStyleSheet("color: #999999;")
        ctrl_vbox.addWidget(self.lbl_track_status)

        self.track_progress = QProgressBar()
        self.track_progress.setVisible(False)
        ctrl_vbox.addWidget(self.track_progress)

        self.track_queue_progress = QProgressBar()
        self.track_queue_progress.setStyleSheet(
            "QProgressBar { border: 1px solid #555; border-radius: 3px; "
            "background-color: #1a1a1a; height: 14px; text-align: center; "
            "color: #ffffff; font-size: 10px; }"
            "QProgressBar::chunk { background-color: #43a047; }"
        )
        self.track_queue_progress.setFormat("Queue: %v / %m videos")
        self.track_queue_progress.setVisible(False)
        ctrl_vbox.addWidget(self.track_queue_progress)

        ctrl_group.setLayout(ctrl_vbox)
        layout.addWidget(ctrl_group)

        # --- Results ---
        results_group = QGroupBox("Results")
        results_vbox = QVBoxLayout()
        self.list_track_results = QListWidget()
        self.list_track_results.setMaximumHeight(160)
        self.list_track_results.setToolTip(
            "Completed videos with track counts and CSV output paths.\n"
            "Double-click a [proofreadable] row to review and repair track\n"
            "identities. Right-click for the ethogram (when behavior\n"
            "classification ran) or the output folder."
        )
        self.list_track_results.itemDoubleClicked.connect(self._on_result_double_clicked)
        self.list_track_results.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_track_results.customContextMenuRequested.connect(
            self._on_track_results_menu
        )
        results_vbox.addWidget(self.list_track_results)
        results_group.setLayout(results_vbox)
        layout.addWidget(results_group)

        layout.addStretch()
        scroll.setWidget(widget)
        self.tab_widget.addTab(scroll, "Inference")
        self._apply_system_defaults()

    def _apply_system_defaults(self):
        """Auto-detect hardware and set optimal tracking defaults.

        Detection is slow (PowerShell + torch/CUDA), so it runs in a background
        thread. The window shows immediately; defaults are applied when ready.
        """
        self.lbl_track_system_info.setText("Detecting hardware…")
        self._sysprofile_worker = SystemProfileWorker(self)
        self._sysprofile_worker.finished.connect(self._on_system_profile_ready)
        self._sysprofile_worker.start()

    def _on_system_profile_ready(self, profile: dict):
        """Apply hardware-based defaults once background detection finishes."""
        dev = profile["recommended_device"]
        device_map = {"cpu": "CPU", "cuda": "CUDA (GPU)", "mps": "MPS (Apple Silicon)"}
        target_text = device_map.get(dev, "CPU")
        for i in range(self.combo_track_device.count()):
            if self.combo_track_device.itemText(i).startswith(target_text.split()[0]):
                self.combo_track_device.setCurrentIndex(i)
                break

        res = profile["recommended_resolution"]
        if res > 0:
            target = f"{res}px"
            for i in range(self.combo_track_resolution.count()):
                if self.combo_track_resolution.itemText(i).startswith(str(res)):
                    self.combo_track_resolution.setCurrentIndex(i)
                    break

        self.chk_track_masks.setChecked(profile["recommended_use_masks"])

        chip = profile.get("chip", "Unknown")
        ram = profile.get("ram_gb")
        ram_str = f", {ram}GB RAM" if ram else ""
        masks_str = "masks" if profile["recommended_use_masks"] else "boxes"
        res_str = f"{res}px" if res > 0 else "trained"
        self.lbl_track_system_info.setText(
            f"Detected: {chip}{ram_str} — defaults: {dev}, {res_str}, {masks_str}"
        )

        # A single detection feeds every hardware-info widget across the tabs.
        self._populate_hw_info(profile)
        self._populate_cls_system_info(profile)

    # ------------------------------------------------------------------
    # Annotator tab sections
    # ------------------------------------------------------------------
    def _create_videos_section(self, layout):
        group = QGroupBox("Source Videos")
        self._grp_videos = group
        vbox = QVBoxLayout()
        vbox.setSpacing(4)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.btn_add_folder = QPushButton("Add Folder(s)...")
        self.btn_add_folder.setToolTip(
            "Add every video in a folder to this project.\n"
            "Videos are referenced by path — nothing is copied."
        )
        self.btn_add_folder.clicked.connect(self._add_video_folder)
        btn_row.addWidget(self.btn_add_folder)
        self.btn_add_files = QPushButton("Add File(s)...")
        self.btn_add_files.setToolTip("Add individual video files to this project.")
        self.btn_add_files.clicked.connect(self._add_video_files)
        btn_row.addWidget(self.btn_add_files)
        vbox.addLayout(btn_row)

        self.video_list = QListWidget()
        self.video_list.setMaximumHeight(120)
        self.video_list.setToolTip(
            "Source videos for this project. Select one to scrub it in the\n"
            "preview; press E to pull the current frame into the queue."
        )
        self.video_list.currentRowChanged.connect(self._on_video_selected)
        vbox.addWidget(self.video_list)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(2)
        self.btn_prev_video = QPushButton("< Prev")
        self.btn_prev_video.setToolTip("Open the previous video in the list.")
        self.btn_prev_video.clicked.connect(self._prev_video)
        nav_row.addWidget(self.btn_prev_video)
        self.lbl_video_num = QLabel("0 / 0")
        self.lbl_video_num.setAlignment(Qt.AlignCenter)
        self.lbl_video_num.setToolTip("Position of the open video within the project list.")
        nav_row.addWidget(self.lbl_video_num, 1)
        self.btn_next_video = QPushButton("Next >")
        self.btn_next_video.setToolTip("Open the next video in the list.")
        self.btn_next_video.clicked.connect(self._next_video)
        nav_row.addWidget(self.btn_next_video)
        vbox.addLayout(nav_row)

        self.btn_remove_video = QPushButton("Remove Selected")
        self.btn_remove_video.setToolTip(
            "Drop this video from the project.\n"
            "The file on disk and any frames already extracted from it are kept."
        )
        self.btn_remove_video.clicked.connect(self._remove_selected_video)
        vbox.addWidget(self.btn_remove_video)

        group.setLayout(vbox)
        layout.addWidget(group)

    def _create_extraction_section(self, layout):
        group = QGroupBox("Frame Extraction")
        self._grp_extraction = group
        vbox = QVBoxLayout()
        vbox.setSpacing(4)

        tip_method = (
            "How frames are picked out of each video.\n"
            "Uniform sample: evenly spaced across the whole video.\n"
            "Random sample: random frames, so repeat runs give different frames.\n"
            "Every Nth frame: fixed stride; frame count depends on video length.\n"
            "Diverse sample: clusters candidate frames by appearance and keeps\n"
            "  one per cluster — best labeling value per frame on fixed-camera\n"
            "  recordings, at the cost of a slower scan."
        )
        row = QHBoxLayout()
        row.addWidget(_tipped_label("Method:", tip_method))
        self.combo_method = QComboBox()
        self.combo_method.addItems([
            "Uniform sample", "Random sample", "Every Nth frame",
            "Diverse sample (visual)",
        ])
        self.combo_method.setToolTip(tip_method)
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)
        row.addWidget(self.combo_method, 1)
        vbox.addLayout(row)

        tip_target = (
            "Which videos to extract from.\n"
            "All videos: every video in the project list.\n"
            "Current video: only the one selected above."
        )
        row = QHBoxLayout()
        row.addWidget(_tipped_label("Target:", tip_target))
        self.combo_target = QComboBox()
        self.combo_target.addItems(["All videos", "Current video"])
        self.combo_target.setToolTip(tip_target)
        row.addWidget(self.combo_target, 1)
        vbox.addLayout(row)

        self._tip_count_frames = (
            "How many frames to pull from each video.\n"
            "20–50 per video across several videos is usually enough to train\n"
            "a first model; add more where the model does badly."
        )
        self._tip_count_stride = (
            "Take one frame every N frames.\n"
            "At 30 fps, N=30 is one frame per second. Long videos will\n"
            "produce a lot of frames at small strides."
        )
        row = QHBoxLayout()
        self.lbl_count = QLabel("Frames per video:")
        self.lbl_count.setToolTip(self._tip_count_frames)
        row.addWidget(self.lbl_count)
        self.spin_count = QSpinBox()
        self.spin_count.setRange(1, 10000)
        self.spin_count.setValue(20)
        self.spin_count.setStyleSheet(self._spin_style)
        self.spin_count.setToolTip(self._tip_count_frames)
        row.addWidget(self.spin_count)
        vbox.addLayout(row)

        tip_output = (
            "Folder the extracted .png frames are written to.\n"
            "Defaults to <project>/training_frames, which is also the folder\n"
            "the Training Frames Queue reads and the trainer trains on.\n"
            "Only point this elsewhere if you want frames outside the project."
        )
        row = QHBoxLayout()
        row.addWidget(_tipped_label("Output:", tip_output))
        self.lbl_output_dir = PathLabel("(auto)")
        self.lbl_output_dir.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_output_dir.setWordWrap(True)
        self.lbl_output_dir.setToolTip(tip_output)
        row.addWidget(self.lbl_output_dir, 1)
        self.btn_browse_output = QPushButton("...")
        self.btn_browse_output.setFixedWidth(30)
        self.btn_browse_output.setToolTip("Choose a different folder for extracted frames.")
        self.btn_browse_output.clicked.connect(self._browse_output_dir)
        row.addWidget(self.btn_browse_output)
        vbox.addLayout(row)

        self.btn_generate = QPushButton("Generate Frames")
        self.btn_generate.setStyleSheet(
            "QPushButton { background-color: #2979ff; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #448aff; }"
            "QPushButton:disabled { background-color: #333333; color: #666666; }"
        )
        self.btn_generate.setToolTip(
            "Extract frames now using the settings above and add them to the\n"
            "Training Frames Queue. Frames already extracted are not duplicated."
        )
        self.btn_generate.clicked.connect(self._generate_frames)
        vbox.addWidget(self.btn_generate)

        self.extract_progress = QProgressBar()
        self.extract_progress.setVisible(False)
        self.extract_progress.setToolTip("Extraction progress across the targeted videos.")
        vbox.addWidget(self.extract_progress)

        group.setLayout(vbox)
        layout.addWidget(group)

    @staticmethod
    def _review_btn_qss(bg: str, hover: str) -> str:
        return (f"QPushButton {{ background-color: {bg}; color: white; font-weight: bold; "
                f"padding: 3px 6px; border-radius: 3px; }}"
                f"QPushButton:hover {{ background-color: {hover}; }}"
                "QPushButton:disabled { background-color: #3a3a3a; color: #777777; }")

    def _create_review_section(self, layout):
        """Reviewing the model's masks, as MAD reviews its detections: the
        prediction under review is drawn bold (click another to pick it); A
        accepts it, R rejects it (deletes it; Ctrl+Z restores), Shift+A
        accepts every prediction on the frame. Once a frame has none left the
        next frame with predictions opens (Auto-advance)."""
        group = QGroupBox("Review Predictions")
        vbox = QVBoxLayout()
        vbox.setSpacing(4)
        self.lbl_review = QLabel("No predictions to review")
        self.lbl_review.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_review.setWordWrap(True)
        vbox.addWidget(self.lbl_review)

        row1 = QHBoxLayout()
        row1.setSpacing(2)
        self.btn_accept_pred = QPushButton("Accept (A)")
        self.btn_accept_pred.setToolTip(
            "Accept the prediction under review (bold): it becomes a labeled\n"
            "mask and trains the next model. Shortcut: A")
        self.btn_accept_pred.setStyleSheet(self._review_btn_qss("#2d7a3a", "#379247"))
        self.btn_accept_pred.clicked.connect(lambda _=False: self._on_review("accept"))
        row1.addWidget(self.btn_accept_pred)
        self.btn_reject_pred = QPushButton("Reject (R)")
        self.btn_reject_pred.setToolTip(
            "Reject the prediction under review: it is deleted (Ctrl+Z\n"
            "restores it). To fix a nearly right mask instead, use Paint /\n"
            "Eraser on it or right-click > Edit Mask. Shortcut: R (or D, Delete)")
        self.btn_reject_pred.setStyleSheet(self._review_btn_qss("#8a2c2c", "#a83636"))
        self.btn_reject_pred.clicked.connect(lambda _=False: self._on_review("reject"))
        row1.addWidget(self.btn_reject_pred)
        vbox.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(2)
        self.btn_accept_all_pred = QPushButton("Accept All on Frame")
        self.btn_accept_all_pred.setToolTip(
            "Accept every prediction on this frame. Shortcut: Shift+A")
        self.btn_accept_all_pred.clicked.connect(lambda _=False: self._on_review("accept_all"))
        row2.addWidget(self.btn_accept_all_pred)
        self.btn_next_review = QPushButton("Next to Review")
        self.btn_next_review.setToolTip("Open the next frame that still has predictions.")
        self.btn_next_review.clicked.connect(lambda _=False: self._next_review_frame())
        row2.addWidget(self.btn_next_review)
        vbox.addLayout(row2)

        self.chk_review_auto = QCheckBox("Auto-advance after Accept/Reject")
        self.chk_review_auto.setChecked(True)
        self.chk_review_auto.setToolTip(
            "On: once a frame has no predictions left (and keeps at least one\n"
            "mask), the next frame with predictions opens.")
        vbox.addWidget(self.chk_review_auto)
        for w in (self.btn_accept_pred, self.btn_reject_pred, self.btn_accept_all_pred,
                  self.btn_next_review, self.chk_review_auto):
            w.setFocusPolicy(Qt.NoFocus)
            if isinstance(w, QPushButton):
                w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        group.setLayout(vbox)
        layout.addWidget(group)

    def _create_labeling_tools_section(self, layout):
        """The labeling tools, in the left column as in MAD: SAM, Paint and
        Eraser; Clear and Undo; the class new masks get. The bar under the
        preview kept only the mode, frame and zoom. _build_ui makes the
        buttons with the preview's other controls and places them here."""
        group = QGroupBox("Labeling Tools")
        vbox = QVBoxLayout()
        vbox.setSpacing(4)
        self._tools_row = QHBoxLayout()
        self._tools_row.setSpacing(2)
        self._tools_edit_row = QHBoxLayout()
        self._tools_edit_row.setSpacing(2)
        self._tools_class_row = QHBoxLayout()
        self._tools_class_row.setSpacing(4)
        self._tools_view_row = QHBoxLayout()
        self._tools_view_row.setSpacing(4)
        self._tools_view_row.addWidget(QLabel("View:"))
        self.btn_view_masks = QPushButton("Frame + Masks (V)")
        self.btn_view_masks.setToolTip(
            "Show or hide the masks over the frame, to see the animal underneath\n"
            "(as MAD's Spec + Mask / Spec only). Shortcut: V")
        self.btn_view_masks.setFocusPolicy(Qt.NoFocus)
        self._tools_view_row.addWidget(self.btn_view_masks)
        # The project's per-camera flat-field (mtt_flatfield), on or off on
        # screen. SAM, training and tracking always use the corrected frame.
        self.btn_flat = QPushButton("Flat-field (F)")
        self.btn_flat.setCheckable(True)
        self.btn_flat.setChecked(True)
        self.btn_flat.setFocusPolicy(Qt.NoFocus)
        self.btn_flat.setToolTip(
            "Show the frame with the camera's lighting evened out (on) or as recorded (off).\n"
            "Only what is shown changes: SAM, training and tracking always use the\n"
            "corrected frame. Shortcut: F")
        self.btn_flat.clicked.connect(lambda on: self._set_flat_view(on))
        self.btn_flat.setVisible(False)            # shown when the project has a flat-field
        self._tools_view_row.addWidget(self.btn_flat)
        self._tools_view_row.addStretch()
        # The project's labelling rules (LABELING_GUIDE.md): hover to read,
        # click to open or edit.
        from fnt.labeling_guide import GuideButton
        self.btn_guide = GuideButton()
        self._tools_view_row.addWidget(self.btn_guide)
        # The camera's region of interest: drawn once per project, applied
        # to training frames and to every prediction of models trained here.
        self.btn_roi = QPushButton("ROI")
        self.btn_roi.setFocusPolicy(Qt.NoFocus)
        self.btn_roi.clicked.connect(self._edit_roi)
        self._tools_view_row.addWidget(self.btn_roi)
        self.lbl_class_keys = QLabel("")
        self.lbl_class_keys.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.lbl_class_keys.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        self.lbl_class_keys.setToolTip(
            "Number keys: with a mask pending (SAM or Paint), save it as that class;\n"
            "otherwise make that class the active one. 0 is the tenth class.")
        for row in (self._tools_row, self._tools_edit_row, self._tools_class_row):
            vbox.addLayout(row)
        vbox.addWidget(self.lbl_class_keys)
        vbox.addLayout(self._tools_view_row)
        # Brightness / contrast of what is shown (display only), for dark frames.
        self._tools_levels_row = QHBoxLayout()
        self._tools_levels_row.setSpacing(4)
        self.sld_brightness = QSlider(Qt.Horizontal)
        self.sld_brightness.setRange(-100, 100)
        self.sld_contrast = QSlider(Qt.Horizontal)
        self.sld_contrast.setRange(50, 400)            # percent
        for sld, name in ((self.sld_brightness, "Bright"), (self.sld_contrast, "Contrast")):
            sld.setFocusPolicy(Qt.NoFocus)
            sld.setMinimumWidth(50)
            sld.setToolTip(f"{name} of the frame on screen only (SAM, training and tracking are "
                           "unaffected). Reset goes back.")
            sld.valueChanged.connect(lambda _=0: self._redraw_levels())
            self._tools_levels_row.addWidget(QLabel(name))
            self._tools_levels_row.addWidget(sld, 1)
        self.sld_contrast.setValue(100)
        self.btn_auto_levels = QPushButton("Auto (L)")
        self.btn_auto_levels.setCheckable(True)
        self.btn_auto_levels.setFocusPolicy(Qt.NoFocus)
        self.btn_auto_levels.setToolTip(
            "Stretch each frame between its own darkest 1% and brightest 0.5% (display only).\n"
            "Shortcut: L")
        self.btn_auto_levels.clicked.connect(lambda on: self._set_auto_levels(on))
        self._tools_levels_row.addWidget(self.btn_auto_levels)
        self.btn_levels_reset = QPushButton("Reset")
        self.btn_levels_reset.setFocusPolicy(Qt.NoFocus)
        self.btn_levels_reset.setToolTip("Brightness 0, contrast 100%, Auto off.")
        self.btn_levels_reset.clicked.connect(self._reset_levels)
        self._tools_levels_row.addWidget(self.btn_levels_reset)
        vbox.addLayout(self._tools_levels_row)
        group.setLayout(vbox)
        layout.addWidget(group)

    def _create_frames_section(self, layout):
        group = QGroupBox("Training Frames Queue")
        vbox = QVBoxLayout()
        vbox.setSpacing(4)

        self._frame_confidence: dict = {}
        self._shuffle_mode = False

        self.frame_list = QTreeWidget()
        self.frame_list.setMaximumHeight(320)
        # Shorten names in the middle: the frame number at the end is what
        # tells neighbouring rows apart, the shared video-stem prefix is not.
        self.frame_list.setTextElideMode(Qt.ElideMiddle)
        self.frame_list.setColumnCount(3)
        self.frame_list.setHeaderLabels(["Frame", "Annotations", "Conf"])
        self.frame_list.setToolTip(
            "Frames available for labeling and training.\n"
            "Green name = has accepted masks, yellow = inferred masks awaiting\n"
            "review, grey = unlabeled. Conf is the lowest model confidence on\n"
            "the frame — sort by it to find the frames the model struggles with.\n"
            "Italic = no source video linked; still trainable, but Show in\n"
            "Source Video needs the video added back to the project."
        )
        header = self.frame_list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSortIndicatorShown(True)
        header.setSectionsClickable(True)
        self.frame_list.setRootIsDecorated(False)
        self.frame_list.setSortingEnabled(True)
        self.frame_list.sortByColumn(0, Qt.AscendingOrder)
        self.frame_list.currentItemChanged.connect(self._on_frame_item_changed)
        self.frame_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.frame_list.customContextMenuRequested.connect(
            self._on_frame_list_context_menu
        )
        vbox.addWidget(self.frame_list)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(2)
        self.btn_prev_frame = QPushButton("< Prev")
        self.btn_prev_frame.setToolTip("Go to the previous frame in the queue.")
        self.btn_prev_frame.clicked.connect(self._prev_frame)
        nav_row.addWidget(self.btn_prev_frame)
        self.lbl_frame_num = QLabel("0 / 0")
        self.lbl_frame_num.setAlignment(Qt.AlignCenter)
        self.lbl_frame_num.setToolTip("Position of the open frame within the queue.")
        nav_row.addWidget(self.lbl_frame_num, 1)
        self.btn_next_frame = QPushButton("Next >")
        self.btn_next_frame.setToolTip(
            "Go to the next unlabeled frame in the queue (Enter).\n"
            "Space instead walks the source video's timeline, tick to tick."
        )
        self.btn_next_frame.clicked.connect(self._next_frame)
        nav_row.addWidget(self.btn_next_frame)

        self.btn_shuffle = QPushButton("Shuffle")
        self.btn_shuffle.setCheckable(True)
        self.btn_shuffle.setChecked(False)
        self.btn_shuffle.setStyleSheet(
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555555; "
            "border-radius: 3px; padding: 3px 8px; color: #cccccc; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
            "QPushButton:checked { background-color: #2979ff; color: white; }"
        )
        self.btn_shuffle.setToolTip(
            "When enabled, Enter / Next advances to a\n"
            "random unlabeled/inferred frame instead of\n"
            "the next one in list order."
        )
        self.btn_shuffle.toggled.connect(self._on_shuffle_toggled)
        nav_row.addWidget(self.btn_shuffle)
        vbox.addLayout(nav_row)

        # Skip (S) and Mark as Empty Frame (E) sit under the queue, as Skip
        # sits under MAD's detections list. _build_ui makes the buttons.
        self._queue_review_row = QHBoxLayout()
        self._queue_review_row.setSpacing(4)
        vbox.addLayout(self._queue_review_row)
        vbox.addSpacing(10)       # keep the delete buttons apart from Skip / Empty

        delete_row = QHBoxLayout()
        delete_row.setSpacing(4)
        self.btn_delete_unlabeled = QPushButton("Delete Unlabeled Frames")
        self.btn_delete_unlabeled.setStyleSheet(
            "QPushButton { background-color: #c62828; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #e53935; }"
        )
        self.btn_delete_unlabeled.setToolTip(
            "Remove all frames that have no annotations\n"
            "(no manual or inferred masks) from the project."
        )
        self.btn_delete_unlabeled.clicked.connect(self._delete_unlabeled_frames)
        delete_row.addWidget(self.btn_delete_unlabeled)

        self.btn_delete_frame = QPushButton("Delete Frame")
        self.btn_delete_frame.setStyleSheet(
            "QPushButton { background-color: #c62828; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #e53935; }"
        )
        self.btn_delete_frame.setToolTip(
            "Delete the current frame from the project.\n"
            "The image file and its annotations will be\n"
            "permanently removed."
        )
        self.btn_delete_frame.clicked.connect(self._delete_current_frame)
        delete_row.addWidget(self.btn_delete_frame)
        vbox.addLayout(delete_row)

        self.btn_clear_inferences = QPushButton("Clear Inferences")
        self.btn_clear_inferences.setStyleSheet(
            "QPushButton { background-color: #e65100; color: white; font-weight: bold; "
            "padding: 3px 6px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #f57c00; }"
        )
        self.btn_clear_inferences.setToolTip(
            "Remove all inferred (AI-generated) annotations.\n"
            "Manually approved annotations are kept."
        )
        self.btn_clear_inferences.clicked.connect(self._clear_all_inferences)
        vbox.addWidget(self.btn_clear_inferences)

        group.setLayout(vbox)
        layout.addWidget(group)

    # ==================================================================
    # Project management
    # ==================================================================
    def _new_project(self):
        location = QFileDialog.getExistingDirectory(self, "Select Project Folder Location")
        if not location:
            return
        name, ok = QInputDialog.getText(
            self, "Name Project Folder", "Project folder name:"
        )
        if not ok:
            return
        name = name.strip()
        if not name:
            QMessageBox.warning(self, "Invalid Name", "Project folder name cannot be empty.")
            return
        d = os.path.join(location, name)
        if os.path.exists(d):
            QMessageBox.warning(
                self, "Folder Exists",
                f"A folder named '{name}' already exists in this location.\n"
                "Please choose a different name."
            )
            return
        os.makedirs(d, exist_ok=True)
        self._project_dir = d
        if hasattr(self, "btn_guide"):
            self.btn_guide.set_project(d)
        self._project_config = {}
        self._project_config_saved = None
        self._refresh_roi()
        self._sync_flat_button()
        self._cls_data_loaded = False
        os.makedirs(os.path.join(d, "training_frames"), exist_ok=True)
        os.makedirs(os.path.join(d, "annotations"), exist_ok=True)
        os.makedirs(os.path.join(d, "models"), exist_ok=True)
        self._output_dir = os.path.join(d, "training_frames")
        self.lbl_output_dir.setText(self._output_dir)
        self.lbl_output_dir.setStyleSheet("color: #cccccc; font-size: 10px;")
        self.video_paths = []
        self._source_videos = []
        self._project_config = {
            "project_dir": d,
            "video_paths": [],
            "source_videos": [],
            "categories": [],
            "sam2_model_path": None,
        }
        self._coco.auto_save_path = os.path.join(d, "annotations", "annotations.json")
        self._save_project_config()
        self._add_recent_project(os.path.join(d, "project_config.json"))
        self.setWindowTitle(f"{self.BASE_TITLE} — {os.path.basename(d)}")
        self.status_bar.showMessage(f"Created project: {d}")

    def _open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project Config", "",
            "JSON Files (project_config.json);;All Files (*)"
        )
        if not path:
            return
        self._load_project(path)

    # ------------------------------------------------------------------
    # Recent projects
    # ------------------------------------------------------------------
    _RECENT_MAX = 10

    @staticmethod
    def _settings() -> QSettings:
        return QSettings("FNT", "MaskTrackerTool")

    def _add_recent_project(self, config_path: str):
        config_path = os.path.abspath(config_path)
        s = self._settings()
        recent = s.value("recent_projects", [], type=list) or []
        recent = [p for p in recent if p != config_path]
        recent.insert(0, config_path)
        s.setValue("recent_projects", recent[: self._RECENT_MAX])

    def _populate_recent_menu(self):
        self._recent_menu.clear()
        recent = self._settings().value("recent_projects", [], type=list) or []
        recent = [p for p in recent if isinstance(p, str)]
        if not recent:
            empty = self._recent_menu.addAction("(no recent projects)")
            empty.setEnabled(False)
            return
        for path in recent:
            name = os.path.basename(os.path.dirname(path)) or path
            act = self._recent_menu.addAction(name)
            act.setToolTip(path)
            if os.path.exists(path):
                act.triggered.connect(
                    lambda _=False, p=path: self._load_project(p)
                )
            else:
                act.setText(f"{name}  (missing)")
                act.setEnabled(False)
        self._recent_menu.addSeparator()
        act_clear = self._recent_menu.addAction("Clear Menu")
        act_clear.triggered.connect(
            lambda: self._settings().setValue("recent_projects", [])
        )

    # ------------------------------------------------------------------
    # Missing-video relink
    # ------------------------------------------------------------------
    def _prompt_missing_videos(self, missing: List[str]):
        names = "\n".join(f"  • {os.path.basename(p)}" for p in missing[:10])
        if len(missing) > 10:
            names += f"\n  … and {len(missing) - 10} more"
        reply = QMessageBox.question(
            self, "Missing Videos",
            f"{len(missing)} project video(s) were not found on disk:\n\n"
            f"{names}\n\n"
            "If the files moved, you can point at the folder that now\n"
            "contains them (searched recursively, matched by filename).",
            QMessageBox.Open | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Open:
            self._locate_missing_videos()

    def _locate_missing_videos(self):
        """Repair every reference to a video that moved.

        Covers the Mask tab's list, the project registry and each behavior
        clip's recorded source in one pass, because they are all describing
        the same files and repairing only one of them leaves the project
        half-linked.
        """
        missing_idx = [
            i for i, p in enumerate(self.video_paths) if not os.path.exists(p)
        ]
        missing_reg = [
            i for i, p in enumerate(self._source_videos) if not os.path.exists(p)
        ]
        clips = self._scan_clips_from_disk()
        missing_clips = [
            (d, m) for d, m in clips
            if m.get("source_video") and not os.path.exists(m["source_video"])
        ]
        if not missing_idx and not missing_reg and not missing_clips:
            QMessageBox.information(
                self, "No Missing Videos",
                "Every video this project references was found on disk."
            )
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Folder Containing the Moved Videos"
        )
        if not folder:
            return
        by_name = {}
        for root, _dirs, files in os.walk(folder):
            for f in files:
                if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
                    by_name.setdefault(f, os.path.join(root, f))

        relinked = 0
        for i in missing_idx:
            hit = by_name.get(os.path.basename(self.video_paths[i]))
            if hit:
                self.video_paths[i] = hit
                relinked += 1

        reg_fixed = 0
        for i in missing_reg:
            hit = by_name.get(os.path.basename(self._source_videos[i]))
            if hit:
                self._source_videos[i] = hit
                reg_fixed += 1
        seen = set()
        self._source_videos = [
            p for p in self._source_videos if not (p in seen or seen.add(p))
        ]

        clips_fixed = 0
        for clip_dir, meta in missing_clips:
            hit = by_name.get(os.path.basename(meta["source_video"]))
            if not hit:
                continue
            meta["source_video"] = hit
            try:
                with open(os.path.join(clip_dir, "meta.json"), "w") as f:
                    json.dump(meta, f, indent=2)
                clips_fixed += 1
            except OSError:
                pass

        self._register_source_videos(
            [self.video_paths[i] for i in missing_idx if os.path.exists(self.video_paths[i])]
        )
        self._refresh_video_list()
        self._relink_frame_provenance()
        self._autosave_project_config()
        self._refresh_frame_list()
        self._sync_scrubber()
        if clips_fixed:
            self._cls_data_loaded = False

        parts = []
        if relinked:
            parts.append(f"{relinked} in the video list")
        if reg_fixed:
            parts.append(f"{reg_fixed} in the project registry")
        if clips_fixed:
            parts.append(f"{clips_fixed} behavior clip source(s)")
        msg = ("Relinked " + ", ".join(parts) + ".") if parts else "Nothing matched."
        still = (len(missing_idx) - relinked) + (len(missing_clips) - clips_fixed)
        if still:
            msg += (f" {still} reference(s) still unresolved — try "
                    f"File > Rebuild Source Video Links for frames whose video "
                    f"the project never recorded.")
        self.status_bar.showMessage(msg, 8000)

    def _migrate_classifier_dir(self):
        old = os.path.join(self._project_dir, "behavior_classifier")
        new = os.path.join(self._project_dir, "action_classifier")
        if not os.path.isdir(old):
            return
        import shutil
        if os.path.isdir(new):
            for item in os.listdir(old):
                src = os.path.join(old, item)
                dst = os.path.join(new, item)
                if not os.path.exists(dst):
                    shutil.move(src, dst)
                elif os.path.isdir(src):
                    for sub in os.listdir(src):
                        s2 = os.path.join(src, sub)
                        d2 = os.path.join(dst, sub)
                        if not os.path.exists(d2):
                            shutil.move(s2, d2)
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.rename(old, new)
        print(f"[MTT] Migrated behavior_classifier -> action_classifier")

    def _migrate_model_folder_names(self):
        """Check for YOLO model folders using old generic naming and offer to rename."""
        models_root = os.path.join(self._project_dir, "models")
        if not os.path.isdir(models_root):
            return

        to_rename = []
        for entry in os.listdir(models_root):
            if "_yolo_n=" not in entry:
                continue
            run_dir = os.path.join(models_root, entry)
            config_path = os.path.join(run_dir, "training_config.json")
            if not os.path.isfile(config_path):
                continue
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                variant = cfg.get("model_variant", "")
                if not variant or variant in entry:
                    continue
                new_name = entry.replace("_yolo_n=", f"_{variant}_n=")
                new_path = os.path.join(models_root, new_name)
                if not os.path.exists(new_path):
                    to_rename.append((run_dir, new_path, entry, new_name))
            except Exception:
                continue

        if not to_rename:
            return
        if self._launched:
            # Renaming is optional housekeeping; never ask (or rename) on a
            # command-line open. The next interactive open still offers it.
            print(f"[MTT] {len(to_rename)} model folder(s) use the old naming "
                  f"scheme; open the project interactively to rename them.")
            return

        names = "\n".join(f"  • {old} → {new}" for _, _, old, new in to_rename)
        reply = QMessageBox.question(
            self,
            "Update Model Folder Names",
            f"The following model folder(s) use the old naming scheme "
            f"and can be updated to include the model variant:\n\n"
            f"{names}\n\n"
            f"Update folder names?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            for old_path, new_path, old_name, new_name in to_rename:
                try:
                    os.rename(old_path, new_path)
                    print(f"[MTT] Renamed model folder: {old_name} -> {new_name}")
                except Exception as e:
                    print(f"[MTT] Failed to rename {old_name}: {e}")

    def _load_project(self, config_path: str):
        with open(config_path) as f:
            cfg = json.load(f)
        self._project_dir = os.path.dirname(config_path)
        if hasattr(self, "btn_guide"):
            self.btn_guide.set_project(self._project_dir)
        self._migrate_classifier_dir()
        self._migrate_model_folder_names()
        self._cls_data_loaded = False
        self._project_config = cfg
        self._project_config_saved = copy.deepcopy(cfg)     # what is on disk (see _save_project_config)
        self._refresh_roi()
        self._sync_flat_button()

        # Keep missing videos in the list (shown in red) instead of silently
        # dropping them — the user can relink after moving data or drives.
        saved_paths = cfg.get("video_paths", [])
        self.video_paths = list(saved_paths)
        _seen: set = set()
        self._source_videos = [
            p for p in cfg.get("source_videos", [])
            if p and not (p in _seen or _seen.add(p))
        ]
        missing = [p for p in saved_paths if not os.path.exists(p)]
        self._refresh_video_list(
            auto_select=any(os.path.exists(p) for p in self.video_paths)
        )

        for cat in cfg.get("categories", []):
            if cat not in self._categories:
                self._coco.add_category(cat)
                self._categories.append(cat)

        self._output_dir = os.path.join(self._project_dir, "training_frames")
        self.lbl_output_dir.setText(self._output_dir)
        self.lbl_output_dir.setStyleSheet("color: #cccccc; font-size: 10px;")

        if os.path.isdir(self._output_dir):
            self._scan_frames_dir(self._output_dir)
            if self._extracted_frames:
                self._select_frame_row(0)

        # Projects built before the registry existed recover what they can
        # from frame names and clip metadata, so provenance starts working on
        # the next open rather than only for newly extracted material.
        n_backfilled = self._backfill_source_registry()
        if n_backfilled:
            self._scan_frames_dir(self._output_dir) if os.path.isdir(
                self._output_dir) else None
            self.status_bar.showMessage(
                f"Recovered {n_backfilled} source video link(s) for this project.",
                5000,
            )

        ann_path = os.path.join(self._project_dir, "annotations", "annotations.json")
        if os.path.exists(ann_path):
            self._coco.load(ann_path)
            self._categories = [c["name"] for c in self._coco.categories]
        self._coco.auto_save_path = ann_path
        self._refresh_active_class_combo()
        self._undo_stack.clear()
        self._redo_stack.clear()

        self._rebuild_frame_confidence()
        self._refresh_frame_list()

        self._set_project_title()
        self.status_bar.showMessage(f"Opened project: {self._project_dir}")
        self._update_ann_stats()
        self._add_recent_project(config_path)
        if missing and self._launched:
            self.status_bar.showMessage(
                f"{len(missing)} project video(s) not found on disk — "
                f"File > Locate Missing Videos... relinks them.", 10000)
        elif missing:
            self._prompt_missing_videos(missing)

        # Refresh whichever tab is currently visible
        current_tab_idx = self.tab_widget.currentIndex()
        if current_tab_idx == 0:  # Annotate (includes training section)
            self._refresh_training_summary()
            self._refresh_device_label()
        elif current_tab_idx == 1:  # Classify
            self._refresh_classifier_models()
        elif current_tab_idx == 2:  # Infer
            self._refresh_model_list()
            self._refresh_classifier_model_list()

    def _save_project(self):
        if self._project_dir is None:
            self._new_project()
            if self._project_dir is None:
                return
        self._project_config["video_paths"] = list(self.video_paths)
        self._project_config["source_videos"] = list(self._source_videos)
        self._project_config["categories"] = list(self._categories)
        self._save_project_config()
        ann_dir = os.path.join(self._project_dir, "annotations")
        os.makedirs(ann_dir, exist_ok=True)
        ann_path = os.path.join(ann_dir, "annotations.json")
        if self._coco.annotations:
            self._coco.export(ann_path)
        self.status_bar.showMessage(f"Project saved: {self._project_dir}")

    def _refresh_roi(self):
        """Show the project's ROI on the preview (the current frame's trial's own,
        when it has one) and the ROI button."""
        from .mtt_roi import ROI
        roi = ROI.from_dict(self._project_config.get("roi"))
        shown = roi.for_source(self._roi_source()) if roi is not None else None
        self.preview.roi = shown
        self.preview.update()
        if hasattr(self, "btn_roi"):
            self.btn_roi.setText("ROI" if roi is not None else "ROI (none)")
            self.btn_roi.setToolTip(
                "Region of interest: the area the model sees, and holes in it it ignores.\n"
                + (f"This project: {roi.describe()}" + (
                    f" (drawn on {roi.frame_size[0]}x{roi.frame_size[1]} frames)"
                    if roi.frame_size else "") if roi is not None else "This project has none.")
                + "\nApplied to training frames and to every prediction of models trained\n"
                "with it; models trained before it was drawn are unaffected.\n"
                "Click to draw it on the frame on screen.")

    def _roi_source(self) -> Optional[str]:
        """The source video of the frame on screen, for per-trial ROIs."""
        try:
            src = self._scrubber_source()
        except Exception:
            src = None
        return src[0] if src else None

    def _edit_roi(self):
        if self._project_dir is None:
            QMessageBox.information(self, "Region of interest", "Open a project first.")
            return
        frame = self.preview._image_rgb
        if frame is None:
            QMessageBox.information(self, "Region of interest",
                                    "Show a frame first: the ROI is drawn on it.")
            return
        from .mtt_roi import ROI, trial_key
        from .mtt_roi_editor import ROIEditorDialog
        whole = ROI.from_dict(self._project_config.get("roi"))
        src = self._roi_source()
        trial = trial_key(src) if src else None
        own = bool(whole is not None and trial and trial in whole.by_folder)
        start = whole.for_source(src) if whole is not None else None
        dlg = ROIEditorDialog(frame, start, self, trial=trial, own=own)
        if dlg.exec_() != QDialog.Accepted:
            return
        roi = dlg.roi()
        by = dict(whole.by_folder) if whole is not None else {}
        if dlg.for_trial():
            if roi is None:
                by.pop(trial, None)
            else:
                by[trial] = roi
            base = whole.base() if whole is not None and not whole.is_empty() else ROI()
            base.by_folder = by
            roi = None if base.is_empty() and not by else base
        elif roi is not None:
            roi.by_folder = by
        elif by:
            roi = ROI(by_folder=by)
        if roi is None:
            self._project_config.pop("roi", None)
        else:
            self._project_config["roi"] = roi.to_dict()
        self._save_project_config()
        self._refresh_roi()
        self.status_bar.showMessage(
            f"ROI saved: {roi.describe()}. Models trained from now on use it."
            if roi is not None else "ROI removed: models trained from now on see whole frames.")

    def _save_project_config(self):
        if self._project_dir is None:
            return
        path = os.path.join(self._project_dir, "project_config.json")
        # Another window or a script may have changed the file since this one
        # read it (an ROI drawn elsewhere, per-trial outlines): keep their
        # value of every setting this window has not changed itself.
        base = getattr(self, "_project_config_saved", None)
        if base is not None and os.path.exists(path):
            try:
                with open(path) as f:
                    disk = json.load(f)
            except (OSError, ValueError):
                disk = None
            if isinstance(disk, dict):
                missing = object()
                for k, v in disk.items():
                    if (base.get(k, missing) != v
                            and self._project_config.get(k, missing) == base.get(k, missing)):
                        self._project_config[k] = v
        with open(path, "w") as f:
            json.dump(self._project_config, f, indent=2)
        self._project_config_saved = copy.deepcopy(self._project_config)

    def _autosave_project_config(self):
        """Persist video list + classes immediately, like annotations already do.

        Ctrl+S-only saving quietly lost added videos and class edits whenever
        the app was closed without an explicit save.
        """
        if self._project_dir is None:
            return
        self._project_config["video_paths"] = list(self.video_paths)
        self._project_config["source_videos"] = list(self._source_videos)
        self._project_config["categories"] = list(self._categories)
        self._save_project_config()

    # ------------------------------------------------------------------
    # Source video registry
    # ------------------------------------------------------------------
    def _register_source_videos(self, paths) -> int:
        """Record videos as sources this project was built from.

        Called wherever a frame or a clip is created, never by the user.
        Registering a path costs nothing; reconstructing provenance after the
        fact is impossible, which is how projects end up with hundreds of
        frames whose origin nobody can name.
        """
        # Dedupe within the incoming batch as well as against what is already
        # registered. Backfill passes the same path once per frame it explains,
        # so checking only against the existing list would add a video as many
        # times as it has frames, on every open.
        seen = set(self._source_videos)
        added = []
        for p in paths:
            if p and p not in seen:
                seen.add(p)
                added.append(p)
        if not added:
            return 0
        self._source_videos.extend(added)
        self._autosave_project_config()
        return len(added)

    def _known_videos(self) -> Dict[str, str]:
        """Stem to path for every video this project can resolve right now.

        The registry is the authority and the working set is folded in, so a
        video added but not yet extracted from still links its frames.
        """
        out: Dict[str, str] = {}
        for p in list(self._source_videos) + list(self.video_paths):
            if p and os.path.exists(p):
                out.setdefault(Path(p).stem, p)
        return out

    def _clip_source_videos(self) -> List[str]:
        """Source video of every behavior clip saved in this project."""
        out = []
        for clip_dir, meta in self._scan_clips_from_disk():
            src = meta.get("source_video")
            if src:
                out.append(src)
        return out

    def _backfill_source_registry(self):
        """Reconstruct the registry for projects that predate it.

        Extracted frames are named ``{stem}_frame_{idx:06d}``, and every clip
        records its source in meta.json, so a project built before the
        registry existed can recover most of what it should have been storing
        all along. Paths that no longer resolve are still registered: knowing
        a frame came from a video that has since been deleted is strictly
        better than not knowing where it came from.
        """
        if self._project_dir is None:
            return 0
        candidates = list(self.video_paths)
        candidates.extend(self._clip_source_videos())

        # Frames only carry a stem, so they can only be backfilled against
        # videos some other part of the project still names.
        by_stem = {}
        for p in candidates + list(self._source_videos):
            if p:
                by_stem.setdefault(Path(p).stem, p)
        pat = re.compile(r"^(?P<stem>.+)_frame_(?P<idx>\d+)$")
        for _vpath, _fidx, png in self._extracted_frames:
            m = pat.match(Path(png).stem)
            if m and m.group("stem") in by_stem:
                candidates.append(by_stem[m.group("stem")])

        return self._register_source_videos(candidates)

    def _unresolved_frame_stems(self) -> Dict[str, int]:
        """Frame-name stems with no video behind them, and how many frames each."""
        known = set(self._known_videos())
        pat = re.compile(r"^(?P<stem>.+)_frame_(?P<idx>\d+)$")
        out: Dict[str, int] = {}
        for vpath, _fidx, png in self._extracted_frames:
            if vpath and os.path.exists(vpath):
                continue
            m = pat.match(Path(png).stem)
            if m and m.group("stem") not in known:
                stem = m.group("stem")
                out[stem] = out.get(stem, 0) + 1
        return out

    def _rebuild_source_links(self):
        """Search a folder for the videos this project's frames and clips came from.

        Locate Missing Videos repairs entries the project already names. This
        is for the harder case: a project whose registry is empty or partial,
        where the only surviving evidence of a frame's origin is its filename.
        """
        if self._project_dir is None:
            QMessageBox.information(self, "No Project", "Open a project first.")
            return

        unresolved = self._unresolved_frame_stems()
        missing_clips = [p for p in self._clip_source_videos() if not os.path.exists(p)]
        missing_reg = [p for p in self._source_videos if not os.path.exists(p)]
        if not unresolved and not missing_clips and not missing_reg:
            QMessageBox.information(
                self, "Nothing to Rebuild",
                "Every extracted frame and behavior clip already resolves to a "
                "video on disk.",
            )
            return

        folder = QFileDialog.getExistingDirectory(
            self, "Folder to Search for the Source Videos"
        )
        if not folder:
            return

        by_stem: Dict[str, str] = {}
        by_name: Dict[str, str] = {}
        for root, _dirs, files in os.walk(folder):
            for f in files:
                if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
                    full = os.path.join(root, f)
                    by_stem.setdefault(Path(f).stem, full)
                    by_name.setdefault(f, full)

        found = [by_stem[s] for s in unresolved if s in by_stem]
        n_frames = sum(n for s, n in unresolved.items() if s in by_stem)
        for p in missing_clips + missing_reg:
            hit = by_name.get(os.path.basename(p))
            if hit:
                found.append(hit)
        self._register_source_videos(found)

        # Repair the registry in place too, so entries that merely moved stop
        # reporting as missing.
        for i, p in enumerate(self._source_videos):
            if not os.path.exists(p):
                hit = by_name.get(os.path.basename(p))
                if hit:
                    self._source_videos[i] = hit
        seen = set()
        self._source_videos = [
            p for p in self._source_videos if not (p in seen or seen.add(p))
        ]

        self._relink_frame_provenance()
        self._autosave_project_config()
        self._refresh_frame_list()
        self._sync_scrubber()

        still = {s: n for s, n in unresolved.items() if s not in by_stem}
        msg = (f"Linked {n_frames} frame(s) to {len(set(found))} video(s) "
               f"found in that folder.")
        if still:
            msg += (f"\n\n{sum(still.values())} frame(s) from "
                    f"{len(still)} video(s) are still unresolved:\n"
                    + "\n".join(f"  • {s}" for s in sorted(still)[:10]))
            if len(still) > 10:
                msg += f"\n  … and {len(still) - 10} more"
            msg += ("\n\nThose files are not under the folder you chose. "
                    "The frames remain fully usable for training either way.")
        QMessageBox.information(self, "Rebuild Source Links", msg)
        self.status_bar.showMessage(
            f"Rebuilt source links for {n_frames} frame(s).", 6000
        )

    def _relink_frame_provenance(self):
        """Re-match queue frames to source videos after the video list changes.

        In-place update of (video, frame_idx) on each queue entry so "Show in
        Source Video" starts working as soon as the videos are (re)added —
        no project reload needed.
        """
        stem_map = self._known_videos()
        pat = re.compile(r"^(?P<stem>.+)_frame_(?P<idx>\d+)$")
        changed = 0
        for i, (vpath, fidx, png) in enumerate(self._extracted_frames):
            if vpath and os.path.exists(vpath):
                continue
            m = pat.match(Path(png).stem)
            if m and m.group("stem") in stem_map:
                self._extracted_frames[i] = (
                    stem_map[m.group("stem")], int(m.group("idx")), png
                )
                changed += 1
        if changed:
            # Rows carry the italic "no source" marker, so redraw them.
            for row in range(len(self._extracted_frames)):
                self._update_frame_list_item(row)
            self.status_bar.showMessage(
                f"Linked {changed} queue frame(s) to their source video.", 4000
            )

    # ==================================================================
    # Videos logic
    # ==================================================================
    def _add_video_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Video Folder")
        if not folder:
            return
        added = 0
        for f in sorted(os.listdir(folder)):
            if Path(f).suffix.lower() in VIDEO_EXTENSIONS:
                full = os.path.join(folder, f)
                if full not in self.video_paths:
                    self.video_paths.append(full)
                    added += 1
        if added == 0:
            QMessageBox.information(self, "No Videos", "No video files found in selected folder.")
            return
        self._refresh_video_list()
        self._relink_frame_provenance()
        self._autosave_project_config()
        self.status_bar.showMessage(f"Added {added} video(s) from {os.path.basename(folder)}")

    def _add_video_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Video Files", "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm);;All Files (*)"
        )
        if not files:
            return
        added = 0
        for f in files:
            if f not in self.video_paths:
                self.video_paths.append(f)
                added += 1
        self._refresh_video_list()
        self._relink_frame_provenance()
        self._autosave_project_config()
        self.status_bar.showMessage(f"Added {added} video(s)")

    def _refresh_video_list(self, auto_select: bool = True):
        self.video_list.blockSignals(True)
        self.video_list.clear()
        for vp in self.video_paths:
            if os.path.exists(vp):
                item = QListWidgetItem(os.path.basename(vp))
                item.setToolTip(vp)
            else:
                item = QListWidgetItem(f"{os.path.basename(vp)}  (missing)")
                item.setForeground(QColor("#e05252"))
                item.setToolTip(
                    f"{vp}\n\nFile not found. Use File > Locate Missing "
                    "Videos... after moving data."
                )
            self.video_list.addItem(item)
        self.video_list.blockSignals(False)
        if auto_select and self.video_paths and self.current_video_idx < 0:
            first_ok = next(
                (i for i, p in enumerate(self.video_paths) if os.path.exists(p)), None
            )
            if first_ok is not None:
                self.video_list.setCurrentRow(first_ok)
        self._update_nav_state()

    def _remove_selected_video(self):
        row = self.video_list.currentRow()
        if row < 0:
            return
        self.video_paths.pop(row)
        self._close_video()
        self.current_video_idx = -1
        self._refresh_video_list()
        # Frames extracted from it keep their source link: the video stays in
        # the project's registry even though it has left this list. Repaint
        # anyway, since the row's selection state changed.
        for frame_row in range(len(self._extracted_frames)):
            self._update_frame_list_item(frame_row)
        self._autosave_project_config()
        if self.video_paths:
            self.video_list.setCurrentRow(min(row, len(self.video_paths) - 1))

    def _on_video_selected(self, row: int):
        if row < 0 or row >= len(self.video_paths):
            return
        if not os.path.exists(self.video_paths[row]):
            self.status_bar.showMessage(
                "Video file is missing — File > Locate Missing Videos... to relink.",
                5000,
            )
            return
        self.current_video_idx = row
        self._annot_in_video_mode = True

        # Deselect extracted frames — video and frame preview are mutually exclusive
        self.frame_list.blockSignals(True)
        self.frame_list.clearSelection()
        self._select_frame_row(-1)
        self.frame_list.blockSignals(False)

        self.preview.annotations.clear()
        self._load_video(self.video_paths[row])
        self._update_nav_state()

    def _prev_video(self):
        if self.current_video_idx > 0:
            self.video_list.setCurrentRow(self.current_video_idx - 1)

    def _next_video(self):
        if self.current_video_idx < len(self.video_paths) - 1:
            self.video_list.setCurrentRow(self.current_video_idx + 1)

    def _ensure_source_video_open(self, path: str) -> bool:
        """Make ``_video_cap`` hold ``path`` without displaying anything.

        The timeline under the preview needs the source video's frame count
        even while a queue frame (a .png) is on screen, and the arrow keys
        step from that frame into the video, so the capture is opened as soon
        as a frame with a linked source is selected. Reopening is skipped when
        the capture already holds this file.
        """
        if self._video_cap is not None and self._video_cap_path == path:
            return True
        self._close_video()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return False
        self._video_cap = cap
        self._video_cap_path = path
        self._video_cap_pos = 0
        self._video_frame_cache.clear()
        self._video_frame_idx = 0
        self._video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if path in self.video_paths:
            self.current_video_idx = self.video_paths.index(path)
        return True

    def _load_video(self, path: str):
        already_open = self._video_cap is not None and self._video_cap_path == path
        if not self._ensure_source_video_open(path):
            QMessageBox.warning(self, "Error", f"Could not open video:\n{path}")
            return
        # Re-selecting the video whose frame was just being labeled resumes
        # where the timeline is, instead of dropping back to frame 0.
        self._show_video_frame(self._video_frame_idx if already_open else 0)
        self.status_bar.showMessage(
            f"Loaded: {os.path.basename(path)} "
            f"({self._video_frame_count} frames, {self._video_fps:.1f} fps)"
        )

    def _close_video(self):
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
        self._video_cap_path = None
        self._video_cap_pos = -1
        self._video_frame_cache.clear()
        self._video_frame_count = 0
        self._video_frame_idx = 0

    VIDEO_CACHE_BYTES = 512 * 1024 * 1024

    def _read_video_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """Frame ``frame_idx`` of the open video (BGR), or None.

        Stepping to the very next frame skips the seek: one decode per arrow
        press. Stepping back used to seek every press, and a seek decodes
        forward from the previous keyframe (~1 s per press over the network),
        so holding Left crawled while Right flew. Decoded frames are now kept
        (up to VIDEO_CACHE_BYTES), and stepping back past them fetches the
        block that ends at the target with one seek.
        """
        cache = self._video_frame_cache
        if frame_idx in cache:
            cache.move_to_end(frame_idx)
            return cache[frame_idx]
        cap = self._video_cap
        start = frame_idx
        if self._video_cap_pos != frame_idx:
            if cache:
                max_frames = max(1, self.VIDEO_CACHE_BYTES // next(iter(cache.values())).nbytes)
                block = max(1, max_frames // 2)
                if any(frame_idx < k <= frame_idx + block for k in cache):  # stepping back
                    start = max(0, frame_idx - block + 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frame = None
        for i in range(start, frame_idx + 1):
            ret, frame = cap.read()
            if not ret:
                self._video_cap_pos = -1
                return None
            cache[i] = frame
            cache.move_to_end(i)
        self._video_cap_pos = frame_idx + 1
        max_frames = max(1, self.VIDEO_CACHE_BYTES // frame.nbytes)
        while len(cache) > max_frames:
            cache.popitem(last=False)
        return frame

    def _show_video_frame(self, frame_idx: int):
        if self._video_cap is None:
            return
        frame_idx = max(0, min(frame_idx, self._video_frame_count - 1))
        self._video_frame_idx = frame_idx
        frame = self._read_video_frame(frame_idx)
        if frame is not None:
            if self.preview.annotations:
                self.preview.annotations.clear()
            self._shown_raw = (frame, self._video_cap_path)
            self.preview.set_frame(cv2.cvtColor(self._shown_frame(frame, self._video_cap_path),
                                                cv2.COLOR_BGR2RGB))
            self.lbl_frame_info.setText(
                f"Frame: {frame_idx + 1} / {self._video_frame_count}"
            )
        self._sync_scrubber()

    def _enter_video_mode_at(self, vpath: str, fidx: int) -> bool:
        """Show the source video ``vpath`` at ``fidx`` in the preview.

        Used by Show in Source Video, the timeline, and the arrow keys when
        stepping out of a queue frame. Selects the video in the list without
        firing its handler, which would reload from frame 0.
        """
        if not os.path.exists(vpath) or not self._ensure_source_video_open(vpath):
            return False
        if vpath not in self.video_paths:
            # A registry video the working set has dropped. Asking to see it
            # is a good enough reason to put it back in the list.
            self.video_paths.append(vpath)
            self._refresh_video_list(auto_select=False)
            self._autosave_project_config()
        vrow = self.video_paths.index(vpath)
        self._annot_in_video_mode = True
        self.frame_list.blockSignals(True)
        self.frame_list.clearSelection()
        self._select_frame_row(-1)
        self.frame_list.blockSignals(False)
        if self.video_list.currentRow() != vrow:
            self.video_list.blockSignals(True)
            self.video_list.setCurrentRow(vrow)
            self.video_list.blockSignals(False)
        self.preview.annotations.clear()
        self._show_video_frame(fidx)
        self._update_nav_state()
        return True

    # ------------------------------------------------------------------
    # Source-video timeline (scrubber under the preview)
    # ------------------------------------------------------------------
    def _scrubber_source(self) -> Optional[Tuple[str, int]]:
        """(video path, frame index) the timeline should show, else None.

        Video mode shows the open video at its playhead. Frame mode shows the
        queue frame's position in the video it was cut from, so the same
        timeline sits under the preview however the frame was reached.
        """
        if self._annot_in_video_mode:
            if self._video_cap_path is not None:
                return self._video_cap_path, self._video_frame_idx
            return None
        if 0 <= self.current_frame_idx < len(self._extracted_frames):
            vpath, fidx, _ = self._extracted_frames[self.current_frame_idx]
            if self._frame_source_available(vpath):
                return vpath, fidx
        return None

    def _sync_scrubber(self):
        """Point the timeline at the current source video and frame."""
        src = self._scrubber_source()
        if src is not None and not self._ensure_source_video_open(src[0]):
            src = None
        if src is None:
            self._scrubber_vpath = None
            self._scrubber_rows = {}
            self._scrubber.set_marks({})
            self._scrubber.set_range(0)
            showing_frame = (
                not self._annot_in_video_mode
                and 0 <= self.current_frame_idx < len(self._extracted_frames)
            )
            self._scrubber.set_empty_text(
                "No source video linked to this frame" if showing_frame else ""
            )
            self._lbl_scrub_time.setText("")
            self._lbl_scrub_video.setText("")
            self._lbl_scrub_video.setToolTip("")
            return
        vpath, pos = src
        if getattr(self, "_project_config", None) and self._project_config.get("roi", {}).get("by_folder"):
            self._refresh_roi()             # per-trial ROI: this frame's trial's
        # Keep the video playhead on the frame being labeled, so selecting
        # this video in the list opens here rather than at frame 0.
        self._video_frame_idx = pos
        if vpath != self._scrubber_vpath:
            self._scrubber_vpath = vpath
            self._rebuild_scrubber_marks()
        self._scrubber.set_range(self._video_frame_count, self._video_fps)
        self._scrubber.set_position(pos)
        self._lbl_scrub_time.setText(
            f"frame {pos:,} · {FrameScrubber.format_timecode(pos, self._video_fps)}"
        )
        n_here = len(self._scrubber_rows)
        name = f"{os.path.basename(os.path.dirname(vpath))}/{os.path.splitext(os.path.basename(vpath))[0]}"
        text = f"{name} · {n_here} in queue"
        fm = QFontMetrics(self._lbl_scrub_video.font())
        self._lbl_scrub_video.setText(fm.elidedText(text, Qt.ElideMiddle, 330))
        self._lbl_scrub_video.setToolTip(
            f"Timeline: {vpath}\n{n_here} frame(s) of the queue were cut from this video "
            f"(the ticks). A focus session's queue moves between videos, so the timeline "
            f"follows the frame on screen.")

    def _rebuild_scrubber_marks(self):
        """Recompute the tick for every queue frame cut from the timeline's video."""
        vpath = self._scrubber_vpath
        if vpath is None:
            return
        # One pass over the annotations rather than a scan per queue frame.
        id_to_name = {img["id"]: img["file_name"] for img in self._coco.images}
        counts: Dict[str, Tuple[int, int]] = {}
        for ann in self._coco.annotations:
            name = id_to_name.get(ann["image_id"])
            if name is None:
                continue
            total, inferred = counts.get(name, (0, 0))
            counts[name] = (total + 1, inferred + (1 if ann.get("inferred", False) else 0))

        marks: Dict[int, str] = {}
        rows: Dict[int, int] = {}
        rank = FrameScrubber.STATE_RANK
        for row, (v, fidx, png) in enumerate(self._extracted_frames):
            if v != vpath:
                continue
            total, inferred = counts.get(os.path.basename(png), (0, 0))
            if total > inferred:
                state = "labeled"
            elif total:
                state = "predicted"
            else:
                state = "queued"
            if fidx in marks and rank[marks[fidx]] >= rank[state]:
                continue
            marks[fidx] = state
            rows[fidx] = row
        self._scrubber_rows = rows
        self._scrubber.set_marks(marks)

    def _schedule_scrubber_refresh(self):
        """Rebuild ticks once the current batch of list updates has landed."""
        if self._scrubber_refresh_pending:
            return
        self._scrubber_refresh_pending = True
        QTimer.singleShot(0, self._refresh_scrubber)

    def _refresh_scrubber(self):
        self._scrubber_refresh_pending = False
        self._scrubber_vpath = None  # force the ticks to be recomputed
        self._sync_scrubber()

    def _queue_row_at(self, vpath: str, fidx: int) -> Optional[int]:
        """The queue row of frame ``fidx`` of ``vpath``, if that frame is in
        the Training Frames Queue."""
        if vpath == self._scrubber_vpath and fidx in self._scrubber_rows:
            return self._scrubber_rows[fidx]
        for row, (v, f, _) in enumerate(self._extracted_frames):
            if v == vpath and f == fidx:
                return row
        return None

    def _go_to_source_frame(self, vpath: str, fidx: int):
        """Show frame ``fidx`` of the source video: a frame that is in the queue
        opens as the queue frame, with its masks and predictions (stepping onto
        a labeled frame with the arrows used to show it bare); any other frame
        opens in video mode."""
        row = self._queue_row_at(vpath, fidx)
        if row is not None:
            cur = self.frame_list.currentItem()
            if cur is not None and cur.data(0, Qt.UserRole) == row:
                # Still the list's current item after a trip into the video:
                # selecting it again would not signal, so load it directly.
                self._on_frame_item_changed(cur, None)
            else:
                self._select_frame_row(row)
        elif self._annot_in_video_mode and vpath == self._video_cap_path:
            self._show_video_frame(fidx)
        else:
            # From a queue frame, the arrows step out into the video it was
            # cut from.
            self._enter_video_mode_at(vpath, fidx)

    def _on_scrubber_seek(self, frame_idx: int):
        src = self._scrubber_source()
        if src is None:
            return
        self._go_to_source_frame(src[0], frame_idx)
        self.preview.setFocus()

    def _on_timeline_advance(self, direction: int):
        """Space: open the next (Shift+Space: previous) tick's queue frame."""
        src = self._scrubber_source()
        target = None
        if src is not None:
            pos = src[1]
            if direction < 0:
                target = self._scrubber.prev_mark(pos)
            else:
                target = self._scrubber.next_mark(pos)
        if target is None:
            # No timeline, or nothing queued from this video: behave like
            # Enter and walk the queue instead.
            self._on_advance_frame()
            return
        row = self._scrubber_rows.get(target)
        if row is None:
            self._enter_video_mode_at(src[0], target)
            return
        wrapped = (target <= pos) if direction >= 0 else (target >= pos)
        if wrapped:
            # Past this video's last (first) queued frame: carry on through the
            # queue instead of wrapping back within the video, which made Space
            # bounce between the two frames of a two-frame clip.
            self._step_queue(direction)
            return
        self._select_frame_row(row)

    def _step_queue(self, direction: int):
        """Select the next (direction > 0) or previous queue row, in the order
        the list shows; wraps at the ends with a status message."""
        n = self.frame_list.topLevelItemCount()
        if n == 0:
            return
        pos = next((i for i in range(n)
                    if self.frame_list.topLevelItem(i).data(0, Qt.UserRole)
                    == self.current_frame_idx), -1)
        nxt = pos + (1 if direction >= 0 else -1)
        if nxt >= n or nxt < 0:
            nxt = 0 if direction >= 0 else n - 1
            self.status_bar.showMessage(
                "Wrapped to the start of the queue" if direction >= 0
                else "Wrapped to the end of the queue", 2500)
        row = self.frame_list.topLevelItem(nxt).data(0, Qt.UserRole)
        if row is not None:
            self._select_frame_row(row)

    def _skip_frame(self):
        """S / Skip: leave this frame undecided and go to the next frame still
        to label, as Skip does in MAD. Unsaved SAM objects are dropped. The skip
        is recorded on the frame (shown in the queue): skipped frames are the
        ones the model got too wrong to fix by hand."""
        self.preview._clear_drawing()
        before = self.current_frame_idx
        done = ""
        if not self._annot_in_video_mode and 0 <= before < len(self._extracted_frames):
            fp = self._extracted_frames[before][2]
            filename = os.path.basename(fp)
            n_total, n_inferred = self._count_annotations_for_file(filename)
            if self._coco.is_image_empty(filename):
                done = "empty"          # e.g. every prediction rejected: finished, not skipped
            elif n_total > n_inferred:
                done = "labelled"
            else:
                w = h = 0
                if filename not in self._coco._image_id_map:
                    img = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
                    h, w = (img.shape[:2] if img is not None else (0, 0))
                self._coco.mark_skipped(filename, w, h)
            self._update_frame_list_item(before)
        self._next_frame()
        if self.current_frame_idx == before:
            self.status_bar.showMessage("Nothing else left to label in the queue", 4000)
        elif done:
            self.status_bar.showMessage(f"That frame is done ({done}), not skipped", 2500)
        else:
            self.status_bar.showMessage("Skipped: nothing changed on that frame", 2500)

    def _toggle_empty_frame(self):
        """Mark (or unmark) the current queue frame as empty: reviewed, holding
        no object, so it trains as a background image."""
        if self._annot_in_video_mode or not (
                0 <= self.current_frame_idx < len(self._extracted_frames)):
            self.status_bar.showMessage(
                "Empty Frame applies to a frame in the Training Frames Queue.", 4000)
            self._sync_empty_button()
            return
        _, _, fp = self._extracted_frames[self.current_frame_idx]
        filename = os.path.basename(fp)
        advance = False
        if self._coco.is_image_empty(filename):
            self._coco.set_image_empty(filename, 0, 0, empty=False)
            self.status_bar.showMessage(f"{filename}: no longer marked empty", 4000)
        else:
            img = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
            h, w = (img.shape[:2] if img is not None else (0, 0))
            if self._coco.set_image_empty(filename, w, h, empty=True) < 0:
                self.status_bar.showMessage(
                    "This frame has accepted masks; delete them to mark it empty.", 5000)
                self._sync_empty_button()
                return
            self.status_bar.showMessage(f"{filename}: marked empty", 3000)
            advance = True
        self._frame_confidence.pop(filename, None)
        self._load_frame_annotations(fp)
        self._update_frame_list_item(self.current_frame_idx)
        self._update_ann_stats()
        self._sync_empty_button()
        if advance:
            self._next_frame()

    def _sync_empty_button(self):
        """The Empty Frame button shows the current frame's state."""
        btn = getattr(self, "btn_empty_frame", None)
        if btn is None:
            return
        empty = False
        if not self._annot_in_video_mode and 0 <= self.current_frame_idx < len(self._extracted_frames):
            empty = self._coco.is_image_empty(
                os.path.basename(self._extracted_frames[self.current_frame_idx][2]))
        btn.blockSignals(True)
        btn.setChecked(empty)
        btn.blockSignals(False)
        btn.setStyleSheet(self._empty_on_style if empty else self._empty_off_style)
        btn.setText("Marked Empty ✓ (E)" if empty else "Mark as Empty Frame (E)")

    def _extract_frame_from_video(self):
        if self._video_cap is None or self.current_video_idx < 0:
            return
        if self._project_dir is None:
            QMessageBox.information(
                self, "Save Project First",
                "Please save a project before extracting frames.",
            )
            self._new_project()
            if self._project_dir is None:
                return
        if self._output_dir is None:
            self._output_dir = os.path.join(self._project_dir, "training_frames")
            self.lbl_output_dir.setText(self._output_dir)
            self.lbl_output_dir.setStyleSheet("color: #cccccc; font-size: 10px;")
        os.makedirs(self._output_dir, exist_ok=True)

        vpath = self.video_paths[self.current_video_idx]
        fidx = self._video_frame_idx
        stem = Path(vpath).stem
        fname = f"{stem}_frame_{fidx:06d}.png"
        out_path = os.path.join(self._output_dir, fname)

        if os.path.exists(out_path):
            self.status_bar.showMessage(f"Frame already extracted: {fname}", 3000)
        else:
            frame = self._read_video_frame(fidx)
            if frame is None:
                self.status_bar.showMessage("Failed to read frame from video", 3000)
                return
            cv2.imwrite(out_path, frame)

        self._register_source_videos([vpath])
        existing_paths = {fp for _, _, fp in self._extracted_frames}
        if out_path not in existing_paths:
            self._extracted_frames.append((vpath, fidx, out_path))
            self._extracted_frames.sort(key=lambda x: os.path.basename(x[2]))
            self._refresh_frame_list()

        # Select the extracted frame, switching to frame mode
        for i, (_, _, fp) in enumerate(self._extracted_frames):
            if fp == out_path:
                self._select_frame_row(i)
                break

        self.status_bar.showMessage(f"Extracted frame: {fname}", 3000)

    # ==================================================================
    # Frame extraction
    # ==================================================================
    def _on_method_changed(self, idx):
        if idx == 2:
            self.lbl_count.setText("Stride (N):")
            self.spin_count.setValue(30)
            tip = self._tip_count_stride
        else:
            self.lbl_count.setText("Frames per video:")
            self.spin_count.setValue(20)
            tip = self._tip_count_frames
        self.lbl_count.setToolTip(tip)
        self.spin_count.setToolTip(tip)

    def _browse_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if d:
            self._output_dir = d
            self.lbl_output_dir.setText(d)
            self.lbl_output_dir.setStyleSheet("color: #cccccc; font-size: 10px;")

    def _generate_frames(self):
        if not self.video_paths:
            QMessageBox.warning(self, "No Videos", "Load videos first.")
            return
        target = self.combo_target.currentIndex()
        if target == 1:
            if self.current_video_idx < 0:
                QMessageBox.warning(self, "No Video", "Select a video first.")
                return
            vids = [self.video_paths[self.current_video_idx]]
        else:
            vids = list(self.video_paths)

        if self._project_dir is None:
            QMessageBox.information(
                self, "Save Project First",
                "Please save a project before generating frames.",
            )
            self._new_project()
            if self._project_dir is None:
                return

        if self._output_dir is None:
            self._output_dir = os.path.join(self._project_dir, "training_frames")
            self.lbl_output_dir.setText(self._output_dir)
            self.lbl_output_dir.setStyleSheet("color: #cccccc; font-size: 10px;")

        # Frame counting + extraction all happen inside the worker thread so
        # the UI never blocks (opening hundreds of videos on the main thread
        # was what froze the tool). Progress is reported per video.
        method = self.combo_method.currentIndex()
        count = self.spin_count.value()

        self.extract_progress.setMaximum(len(vids))
        self.extract_progress.setValue(0)
        self.extract_progress.setVisible(True)
        self.btn_generate.setEnabled(False)

        self._extract_worker = FrameExtractWorker(
            vids, self._output_dir, method, count
        )
        self._extract_worker.progress.connect(lambda d, t: self.extract_progress.setValue(d))
        self._extract_worker.finished.connect(self._on_extract_finished)
        self._extract_worker.error.connect(self._on_extract_error)
        self._extract_worker.start()

    def _on_extract_finished(self, results: list):
        self.extract_progress.setVisible(False)
        self.btn_generate.setEnabled(True)

        # Every video that contributed a frame becomes a project source, so
        # the queue can still name each frame's origin long after the Mask
        # tab's list has moved on.
        self._register_source_videos([item[0] for item in results if item[0]])

        # Merge new frames with existing ones (append, don't replace)
        existing_paths = {fp for _, _, fp in self._extracted_frames}
        new_count = 0
        for item in results:
            if item[2] not in existing_paths:
                self._extracted_frames.append(item)
                new_count += 1

        # Sort by filename for consistent ordering
        self._extracted_frames.sort(key=lambda x: os.path.basename(x[2]))
        self._refresh_frame_list()
        total = len(self._extracted_frames)
        self.status_bar.showMessage(
            f"Added {new_count} new frames ({total} total) in {self._output_dir}"
        )
        if self._extracted_frames and self.current_frame_idx < 0:
            self._select_frame_row(0)

        QMessageBox.information(
            self, "Frames Ready",
            f"{new_count} frames extracted ({total} total).\n\n"
            f"Right-click the preview to start labeling objects.\n"
            f"AI-assisted labeling is recommended — left-click to "
            f"include regions, right-click to exclude, Enter to accept.",
        )

    def _on_extract_error(self, msg: str):
        self.extract_progress.setVisible(False)
        self.btn_generate.setEnabled(True)
        QMessageBox.critical(self, "Extraction Error", msg)

    # ==================================================================
    # Extracted frames
    # ==================================================================
    class _NumericTreeItem(QTreeWidgetItem):
        """QTreeWidgetItem that sorts the Annotations/Conf columns numerically."""
        def __lt__(self, other):
            col = self.treeWidget().sortColumn() if self.treeWidget() else 0
            if col in (1, 2):
                a = self.data(col, Qt.UserRole)
                b = other.data(col, Qt.UserRole)
                if a is None:
                    a = -1.0
                if b is None:
                    b = -1.0
                return a < b
            return super().__lt__(other)

    def _render_frame_item(self, item, idx: int):
        """Populate one frame row: name color + Annotations count + Conf.

        Shared by the full rebuild (_refresh_frame_list) and the live
        single-row update (_update_frame_list_item) so both stay in sync.
        Frame name is green if it has any accepted mask, yellow if it only
        has pending (inferred) masks, grey if none. The Annotations column
        breaks the mask count down by state. Frames whose source video is
        unlinked are italicised — they stay fully usable for training, which
        reads the .png and annotations only.
        """
        vpath, _, fp = self._extracted_frames[idx]
        filename = os.path.basename(fp)
        has_source = self._frame_source_available(vpath)
        n_total, n_inferred = self._count_annotations_for_file(filename)
        n_approved = n_total - n_inferred
        is_empty = self._coco.is_image_empty(filename)
        n_skipped = self._coco.skip_count(filename)
        n_rejected = self._coco.rejected_count(filename)

        if n_approved > 0 or is_empty:
            name_color = QColor("#4fc456")   # green: has accepted mask(s)
        elif n_total > 0:
            name_color = QColor("#e6c830")   # yellow: pending only
        else:
            name_color = QColor("#cccccc")   # grey: unlabeled

        item.setText(0, filename)
        item.setData(0, Qt.UserRole, idx)
        item.setForeground(0, name_color)

        # "No source" marker. Italic rather than appended text: the Frame
        # column truncates in a narrow panel, so a suffix would be invisible
        # exactly when the panel is small, and colour is already spoken for
        # by the annotation state above.
        name_font = item.font(0)
        name_font.setItalic(not has_source)
        item.setFont(0, name_font)
        if has_source:
            item.setToolTip(
                0, f"{filename}\nSource: {os.path.basename(vpath)}"
            )
        else:
            item.setToolTip(
                0,
                f"{filename}\n\nNo source video linked (shown in italic).\n"
                "The frame is still fully usable for training — training reads\n"
                "the .png and its annotations, not the video. Add or relink the\n"
                "video to re-enable Show in Source Video."
            )

        # Annotations column: number of masks, broken down by state.
        if is_empty:
            ann_text = "empty ✓"
        elif n_approved and n_inferred:
            ann_text = f"{n_approved} ✓ · {n_inferred} pending"
        elif n_approved:
            ann_text = f"{n_approved} ✓"
        elif n_inferred:
            ann_text = f"{n_inferred} pending"
        else:
            ann_text = ""
        if n_rejected:
            ann_text = f"{ann_text} · {n_rejected} ✗" if ann_text else f"{n_rejected} ✗"
        if n_skipped:
            ann_text = f"{ann_text} · skipped" if ann_text else "skipped"
        item.setText(1, ann_text)
        item.setData(1, Qt.UserRole, float(n_total))  # numeric sort key
        item.setForeground(1, name_color)
        tip = ("Empty: no object; trains as a background image" if is_empty
               else f"{n_approved} accepted, {n_inferred} pending ({n_total} total)"
               if n_total else "No annotations yet")
        if n_rejected:
            tip += f"\n{n_rejected} prediction(s) rejected"
            if is_empty and not n_total:
                tip += " and nothing labelled, so the frame counts as empty (E unmarks it)"
        if n_skipped:
            tip += f"\nSkipped {n_skipped} time(s) (S)"
        item.setToolTip(1, tip)

        # Confidence column.
        conf = self._frame_confidence.get(filename)
        item.setText(2, f"{conf:.2f}" if conf is not None else "")
        item.setData(2, Qt.UserRole, conf if conf is not None else -1.0)
        if conf is not None:
            if conf < 0.3:
                item.setForeground(2, QColor("#e53935"))
            elif conf < 0.6:
                item.setForeground(2, QColor("#e6c830"))
            else:
                item.setForeground(2, QColor("#4fc456"))
        else:
            item.setForeground(2, QColor("#cccccc"))

    def _refresh_frame_list(self):
        self.frame_list.blockSignals(True)
        self.frame_list.setSortingEnabled(False)
        self.frame_list.clear()
        for idx in range(len(self._extracted_frames)):
            item = self._NumericTreeItem(["", "", ""])
            self._render_frame_item(item, idx)
            self.frame_list.addTopLevelItem(item)
        # A focus session shows its list's order (the queue's), not the names'.
        self.frame_list.setSortingEnabled(self._focus_names is None)
        self.frame_list.blockSignals(False)
        self._update_nav_state()
        self._schedule_scrubber_refresh()

    def _recalc_current_frame_confidence(self):
        """Recalculate confidence for the current frame after approval/deletion."""
        if self.current_frame_idx < 0:
            return
        _, _, fp = self._extracted_frames[self.current_frame_idx]
        filename = os.path.basename(fp)
        if filename not in self._coco._image_id_map:
            self._frame_confidence.pop(filename, None)
            self._update_frame_list_item(self.current_frame_idx)
            return
        img_id = self._coco._image_id_map[filename]
        max_score = 0.0
        has_inferred = False
        for ann in self._coco.get_annotations_for_image(img_id):
            if ann.get("inferred", False) and not ann.get("rejected"):
                s = ann.get("score", 0.0)
                if s > max_score:
                    max_score = s
                has_inferred = True
        if has_inferred:
            self._frame_confidence[filename] = max_score
        else:
            self._frame_confidence.pop(filename, None)
        self._update_frame_list_item(self.current_frame_idx)

    def _rebuild_frame_confidence(self):
        """Rebuild _frame_confidence dict from stored annotation scores."""
        self._frame_confidence.clear()
        img_id_to_name = {img["id"]: img["file_name"] for img in self._coco.images}
        for ann in self._coco.annotations:
            if not ann.get("inferred", False):
                continue
            score = ann.get("score")
            if score is None:
                continue
            fname = img_id_to_name.get(ann["image_id"], "")
            if fname:
                cur = self._frame_confidence.get(fname, 0.0)
                if score > cur:
                    self._frame_confidence[fname] = score

    def _count_annotations_for_file(self, filename: str) -> Tuple[int, int]:
        """Return (total_annotations, inferred_count) for a file."""
        if filename not in self._coco._image_id_map:
            return (0, 0)
        img_id = self._coco._image_id_map[filename]
        # Rejected predictions are a record, not a mask: they count as nothing.
        anns = [a for a in self._coco.get_annotations_for_image(img_id) if not a.get("rejected")]
        total = len(anns)
        n_inferred = sum(1 for a in anns if a.get("inferred", False))
        return (total, n_inferred)

    def _scan_frames_dir(self, folder: str):
        """Rebuild the frame queue, recovering each frame's source video.

        Extracted frames are named ``{video_stem}_frame_{idx:06d}``; parsing
        that back (against the project's video list) restores provenance after
        a reload, so "Show in Source Video" keeps working across sessions.
        """
        stem_map = self._known_videos()
        pat = re.compile(r"^(?P<stem>.+)_frame_(?P<idx>\d+)$")
        frames = []
        for f in sorted(os.listdir(folder)):
            if Path(f).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            full = os.path.join(folder, f)
            m = pat.match(Path(f).stem)
            if self._focus_names is not None and f not in self._focus_names:
                continue
            if m and m.group("stem") in stem_map:
                frames.append(
                    (stem_map[m.group("stem")], int(m.group("idx")), full)
                )
            else:
                frames.append(("", 0, full))
        if self._focus_names is not None:
            # The list's own order: it is chosen (hard frames between easy
            # ones, not one clip's frames in a block); the name sort is not.
            rank = getattr(self, "_focus_rank", {})
            frames.sort(key=lambda fr: rank.get(os.path.basename(fr[2]), len(rank)))
        self._extracted_frames = frames
        self._refresh_frame_list()

    def focus_frames(self, items) -> Tuple[int, List[str]]:
        """Limit the frame queue to these frames (``--focus``).

        ``items`` are frame filenames or paths and/or .txt files listing them
        one per line. The rest of training_frames/ is untouched and File >
        Show All Frames brings it back. Post-training inference runs on the
        queue, so it covers only the focused frames too. Returns
        (frames shown, names not found in training_frames/).
        """
        names = expand_focus_items(items, self._project_dir)
        self._focus_names = set(names)
        self._focus_rank = {n: i for i, n in enumerate(names)}
        # The session's name in the title: the list file's (focus_zone_round6), so
        # which round is open is never a guess.
        lists = [Path(str(i)).stem for i in items or ()
                 if str(i).lower().endswith(".txt")]
        self._focus_label = ", ".join(lists) or "focus"
        self.current_frame_idx = -1
        if self._output_dir and os.path.isdir(self._output_dir):
            self._scan_frames_dir(self._output_dir)
        shown = {os.path.basename(fp) for _, _, fp in self._extracted_frames}
        missing = [n for n in names if n not in shown]
        self.act_show_all_frames.setEnabled(True)
        # A focus session labels a fixed list: the sections that add videos
        # and extract frames make room for the queue and the labeling tools.
        self._grp_videos.setVisible(False)
        self._grp_extraction.setVisible(False)
        self._set_project_title()
        if self._extracted_frames:
            self._select_frame_row(0)
        self.status_bar.showMessage(
            f"Focus: {len(shown)} frame(s)"
            + (f", {len(missing)} not found" if missing else ""), 8000)
        return len(shown), missing

    def show_all_frames(self):
        """Leave the focus list: every frame in training_frames/ again."""
        self._focus_names = None
        self.current_frame_idx = -1
        if self._output_dir and os.path.isdir(self._output_dir):
            self._scan_frames_dir(self._output_dir)
            if self._extracted_frames:
                self._select_frame_row(0)
        self.act_show_all_frames.setEnabled(False)
        self._grp_videos.setVisible(True)
        self._grp_extraction.setVisible(True)
        self._set_project_title()

    def _set_project_title(self):
        title = self.BASE_TITLE
        if self._project_dir:
            title += f" — {os.path.basename(self._project_dir)}"
        if self._focus_names is not None:
            label = getattr(self, "_focus_label", "focus")
            title += f" ({label}: {len(self._extracted_frames)} frames)"
        self.setWindowTitle(title)

    def _load_existing_frames(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Frames Folder")
        if not folder:
            return
        self._output_dir = folder
        self.lbl_output_dir.setText(folder)
        self.lbl_output_dir.setStyleSheet("color: #cccccc; font-size: 10px;")
        self._scan_frames_dir(folder)
        if self._extracted_frames:
            self._select_frame_row(0)
        self.status_bar.showMessage(f"Loaded {len(self._extracted_frames)} frames from {folder}")

    def _on_frame_item_changed(self, current, _previous):
        """Handle QTreeWidget currentItemChanged signal."""
        if current is None:
            return
        row = current.data(0, Qt.UserRole)
        if row is None or row < 0 or row >= len(self._extracted_frames):
            return
        self._dismiss_training_viz()
        self.current_frame_idx = row
        self._annot_in_video_mode = False

        self.video_list.blockSignals(True)
        self.video_list.clearSelection()
        self.video_list.setCurrentRow(-1)
        self.video_list.blockSignals(False)

        _, _, img_path = self._extracted_frames[row]
        self._load_annotation_frame(img_path)
        # Before the nav labels: opening the source video moves the video
        # counter to the frame's origin.
        self._sync_scrubber()
        self._update_nav_state()

    def _frame_source_available(self, vpath: str) -> bool:
        """Can this queue frame be traced back to a playable source video?

        Membership is tested against the registry rather than the Mask tab's
        working set, so dropping a video from the list you are browsing does
        not orphan the frames already cut from it. Show in Source Video puts
        it back in the list on demand.
        """
        if not vpath or not os.path.exists(vpath):
            return False
        return vpath in self._source_videos or vpath in self.video_paths

    def _on_frame_list_context_menu(self, pos):
        item = self.frame_list.itemAt(pos)
        if item is None:
            return
        row = item.data(0, Qt.UserRole)
        if row is None or not (0 <= row < len(self._extracted_frames)):
            return
        vpath, fidx, _path = self._extracted_frames[row]
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #2b2b2b; color: #cccccc; border: 1px solid #555; }"
            "QMenu::item:selected { background-color: #2979ff; }"
            "QMenu::item:disabled { color: #666666; }"
        )
        act_show = menu.addAction("Show in Source Video")
        if not self._frame_source_available(vpath):
            act_show.setEnabled(False)
            act_show.setText("Show in Source Video (no source linked)")
        act_delete = menu.addAction("Delete Frame")
        action = menu.exec_(self.frame_list.viewport().mapToGlobal(pos))
        if action == act_show:
            self._jump_to_source_frame(vpath, fidx)
        elif action == act_delete:
            self._select_frame_row(row)
            self._delete_current_frame()

    def _jump_to_source_frame(self, vpath: str, fidx: int):
        """Open the source video at the frame an extracted png came from."""
        if not self._enter_video_mode_at(vpath, fidx):
            return
        self.status_bar.showMessage(
            f"{os.path.basename(vpath)} @ frame {fidx}", 4000
        )

    def _select_frame_row(self, row: int):
        """Select the QTreeWidget item whose stored frame index == row."""
        if row < 0:
            self.frame_list.setCurrentItem(None)
            return
        for i in range(self.frame_list.topLevelItemCount()):
            item = self.frame_list.topLevelItem(i)
            if item.data(0, Qt.UserRole) == row:
                self.frame_list.setCurrentItem(item)
                return

    def _on_shuffle_toggled(self, checked: bool):
        self._shuffle_mode = checked

    def _prev_frame(self):
        if self.current_frame_idx > 0:
            self._select_frame_row(self.current_frame_idx - 1)

    def _on_advance_frame(self):
        if self._annot_in_video_mode and self._video_cap is not None:
            new_idx = self._video_frame_idx + 1
            if new_idx < self._video_frame_count:
                self._show_video_frame(new_idx)
        else:
            self._next_frame()

    def _next_frame(self):
        import random
        n = len(self._extracted_frames)
        if n == 0:
            return

        # Collect all frames that need review: unlabeled or inferred-only
        candidates = []
        for i in range(n):
            if i == self.current_frame_idx:
                continue
            _, _, fp = self._extracted_frames[i]
            filename = os.path.basename(fp)
            if self._coco.is_image_empty(filename):
                continue          # reviewed: holds no object
            total, n_inferred = self._count_annotations_for_file(filename)
            if total == 0 or n_inferred > 0:      # unlabeled, or predictions to review
                candidates.append(i)

        if not candidates:
            if self.current_frame_idx < n - 1:
                self._select_frame_row(self.current_frame_idx + 1)
            return

        if self._shuffle_mode:
            self._select_frame_row(random.choice(candidates))
        else:
            forward = [i for i in candidates if i > self.current_frame_idx]
            if forward:
                self._select_frame_row(forward[0])
            else:
                self._select_frame_row(candidates[0])

    def _delete_current_frame(self):
        if self.current_frame_idx < 0 or self.current_frame_idx >= len(self._extracted_frames):
            return
        _, _, fp = self._extracted_frames[self.current_frame_idx]
        filename = os.path.basename(fp)

        if not self._skip_delete_frame_warning:
            # Check if frame has annotations
            n_total, _ = self._count_annotations_for_file(filename)
            msg = f"Delete training frame '{filename}' from project folder?"
            if n_total > 0:
                msg += f"\n\nThis frame has {n_total} annotation(s) that will also be removed."
            msg += "\n\nThis cannot be undone."

            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Delete Training Frame")
            box.setText(msg)
            box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            box.setDefaultButton(QMessageBox.No)
            skip_cb = QCheckBox("Do not show this message again")
            box.setCheckBox(skip_cb)
            if box.exec_() != QMessageBox.Yes:
                return
            if skip_cb.isChecked():
                self._skip_delete_frame_warning = True

        # Remove annotations and image record for this frame
        if filename in self._coco._image_id_map:
            img_id = self._coco._image_id_map[filename]
            anns = self._coco.get_annotations_for_image(img_id)
            for ann in anns:
                self._coco.remove_annotation(ann["id"])
            self._coco.images = [
                img for img in self._coco.images if img["id"] != img_id
            ]
            del self._coco._image_id_map[filename]
            self._coco._auto_save()

        # Delete file from disk
        try:
            if os.path.exists(fp):
                os.remove(fp)
        except OSError as e:
            QMessageBox.warning(self, "Error", f"Could not delete file:\n{e}")

        # Remove from extracted frames list
        self._extracted_frames.pop(self.current_frame_idx)

        # Adjust current index
        if len(self._extracted_frames) == 0:
            self.current_frame_idx = -1
            self.preview.clear()
        elif self.current_frame_idx >= len(self._extracted_frames):
            self.current_frame_idx = len(self._extracted_frames) - 1

        self._refresh_frame_list()
        if self.current_frame_idx >= 0:
            self._select_frame_row(self.current_frame_idx)
        self._update_ann_stats()
        self.status_bar.showMessage(f"Deleted frame: {filename}")

    def _delete_unlabeled_frames(self):
        """Delete all frames that have no annotations (manual or inferred)."""
        to_delete = []
        for idx, (_, _, fp) in enumerate(self._extracted_frames):
            filename = os.path.basename(fp)
            total, _ = self._count_annotations_for_file(filename)
            if total == 0:
                to_delete.append((idx, fp, filename))

        if not to_delete:
            QMessageBox.information(
                self, "No Unlabeled Frames",
                "All frames in the queue have at least one annotation.",
            )
            return

        reply = QMessageBox.warning(
            self, "Delete Unlabeled Frames",
            f"Delete {len(to_delete)} unlabeled frame(s) from the project folder?\n\n"
            "This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        for _, fp, filename in to_delete:
            if filename in self._coco._image_id_map:
                img_id = self._coco._image_id_map[filename]
                self._coco.images = [
                    img for img in self._coco.images if img["id"] != img_id
                ]
                del self._coco._image_id_map[filename]
            try:
                if os.path.exists(fp):
                    os.remove(fp)
            except OSError:
                pass

        deleted_indices = {idx for idx, _, _ in to_delete}
        self._extracted_frames = [
            f for i, f in enumerate(self._extracted_frames)
            if i not in deleted_indices
        ]
        self._coco._auto_save()

        if len(self._extracted_frames) == 0:
            self.current_frame_idx = -1
            self.preview.clear()
        elif self.current_frame_idx >= len(self._extracted_frames):
            self.current_frame_idx = len(self._extracted_frames) - 1

        self._refresh_frame_list()
        if self.current_frame_idx >= 0:
            self._select_frame_row(self.current_frame_idx)
        self._update_ann_stats()
        self.status_bar.showMessage(
            f"Deleted {len(to_delete)} unlabeled frame(s)."
        )

    def _clear_all_inferences(self):
        """Remove all inferred annotations across all frames."""
        # Rejected masks are the reviewer's decisions, not predictions: they stay.
        inferred_anns = [a for a in self._coco.annotations
                         if a.get("inferred", False) and not a.get("rejected")]
        if not inferred_anns:
            QMessageBox.information(
                self, "No Inferences",
                "There are no inferred annotations to remove.",
            )
            return

        inferred_image_ids = set(a["image_id"] for a in inferred_anns)
        n_frames = len(inferred_image_ids)

        reply = QMessageBox.warning(
            self, "Clear Inferences",
            f"Remove {len(inferred_anns)} inferred annotation(s) "
            f"from {n_frames} frame(s)?\n\n"
            "Manually approved annotations will not be affected.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        ids_to_remove = [a["id"] for a in inferred_anns]
        for ann_id in ids_to_remove:
            self._coco.remove_annotation(ann_id)

        self._frame_confidence.clear()

        self._refresh_frame_list()
        if self.current_frame_idx >= 0:
            _, _, path = self._extracted_frames[self.current_frame_idx]
            self._load_frame_annotations(path)
        self._update_ann_stats()
        self.status_bar.showMessage(
            f"Cleared {len(ids_to_remove)} inferred annotation(s) from {n_frames} frame(s)."
        )

    def _flat_correct(self, img: np.ndarray, path: Optional[str]) -> np.ndarray:
        """``img`` with its camera's lighting evened out, when the project has a flat-field
        (mtt_flatfield); ``path``: the video it comes from, or a training frame cut from one.
        Training frames stay as cut; only what is shown (and SAM's input) is corrected."""
        d = (getattr(self, "_project_config", None) or {}).get("flatfield")
        if not d or img is None:
            return img
        from .mtt_flatfield import FlatField, VIDEO_EXT, project_sources
        from .mtt_roi import frame_source
        srcs = project_sources(self._project_config)
        cache = getattr(self, "_flat_cache", None)
        if cache is None or cache[0] is not d or cache[1] != len(srcs):
            by_stem = {}
            for p in srcs:
                by_stem.setdefault(os.path.splitext(os.path.basename(p))[0], p)
            cache = self._flat_cache = (d, len(srcs), FlatField.from_dict(d), by_stem)
        ff, by_stem = cache[2], cache[3]
        if ff is None:
            return img
        src = path if str(path or "").lower().endswith(VIDEO_EXT) else frame_source(path or "", by_stem)
        cam = ff.for_source(src)
        return img if cam is None else cam.apply(img)

    #: Flat-field shown on screen (F / the View row's Flat-field button).
    _flat_view = True
    _shown_raw = None           # (BGR frame as read, its path): what F redraws
    _shown_base = None          # that frame flat-fielded (or not), before brightness / contrast

    def _shown_frame(self, img: np.ndarray, path: Optional[str]) -> np.ndarray:
        """``img`` as the preview shows it: corrected unless the flat-field is toggled off,
        then the brightness / contrast of the View row."""
        self._shown_base = self._flat_correct(img, path) if self._flat_view else img
        return self._levels(self._shown_base)

    def _levels(self, img: np.ndarray) -> np.ndarray:
        """Brightness / contrast for display. Auto: each frame stretched between its own 1st and
        99.5th percentiles; else out = (in - 128) * contrast + 128 + brightness."""
        if img is None or not hasattr(self, "sld_contrast"):
            return img
        b, c = self.sld_brightness.value() * 1.28, self.sld_contrast.value() / 100
        if self.btn_auto_levels.isChecked():
            lo, hi = np.percentile(img[::4, ::4], [1, 99.5])
            if hi - lo < 1:
                return img
            lut = (np.arange(256, dtype=np.float32) - lo) * (255 / (hi - lo)) + b
        elif b == 0 and c == 1:
            return img
        else:
            lut = (np.arange(256, dtype=np.float32) - 128) * c + 128 + b
        return cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))

    def _redraw_levels(self):
        """Redraw the frame on screen after a View-row change, keeping masks, zoom and anything pending."""
        if self._shown_base is not None and self.preview._pixmap is not None:
            self.preview.set_frame(cv2.cvtColor(self._levels(self._shown_base), cv2.COLOR_BGR2RGB))

    def _set_auto_levels(self, on: bool):
        self.btn_auto_levels.setChecked(bool(on))
        self.sld_contrast.setEnabled(not on)
        self._redraw_levels()
        self.status_bar.showMessage("Auto brightness / contrast on: each frame stretched to its own "
                                    "levels (display only)." if on else "Auto brightness / contrast off.")

    def _reset_levels(self):
        for w, v in ((self.sld_brightness, 0), (self.sld_contrast, 100)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._set_auto_levels(False)

    def _sync_flat_button(self):
        """The Flat-field button: shown only when the project has a flat-field."""
        if hasattr(self, "btn_flat"):
            self.btn_flat.setVisible(bool((self._project_config or {}).get("flatfield")))
            self.btn_flat.setChecked(self._flat_view)
            self.btn_flat.setText("Flat-field (F)" if self._flat_view else "Raw frame (F)")

    def _set_flat_view(self, on: bool):
        """Show the frame corrected (on) or as recorded (off), keeping masks, zoom and
        anything pending. Display only."""
        if not (self._project_config or {}).get("flatfield"):
            self.status_bar.showMessage("This project has no flat-field.")
            return
        self._flat_view = bool(on)
        self._sync_flat_button()
        if self._shown_raw is not None and self.preview._pixmap is not None:
            img, path = self._shown_raw
            self.preview.set_frame(cv2.cvtColor(self._shown_frame(img, path), cv2.COLOR_BGR2RGB))
        self.status_bar.showMessage(
            "Flat-field on: the camera's lighting is evened out." if self._flat_view else
            "Flat-field off: the frame as recorded (SAM, training and tracking still use the "
            "corrected frame).")

    def _load_annotation_frame(self, path: str):
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "Error", f"Could not read image:\n{path}")
            return
        self._shown_raw = (img, path)
        corrected = self._flat_correct(img, path)
        img_rgb = cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)        # SAM's input
        self._shown_base = corrected if self._flat_view else img
        self._wait_for_prediction()
        self.preview.clear()
        self.preview.set_frame(cv2.cvtColor(self._levels(self._shown_base), cv2.COLOR_BGR2RGB))
        self._image_set = False
        if self._segmenter is not None and self._segmenter.predictor is not None:
            self._segmenter.set_image(img_rgb)
            self._image_set = True
        self._load_frame_annotations(path)
        self._update_info_labels()

    def _load_frame_annotations(self, path: str):
        filename = os.path.basename(path)
        self.preview.annotations.clear()

        if filename not in self._coco._image_id_map:
            self._update_ann_stats()
            self._sync_empty_button()
            self._update_review_label()
            return

        img_id = self._coco._image_id_map[filename]
        anns = self._coco.get_annotations_for_image(img_id)
        dims = self._coco.image_dims(img_id) or (0, 0)

        from .mask_tracker_annotator import segmentation_to_polygons

        for ann in anns:
            cat_name = self._coco.get_category_name(ann["category_id"])
            points = []
            # Ground truth is a pixel mask; the editable outline is traced from
            # it for display. Edits are only written back when the user actually
            # moves a vertex (see _on_annotation_edited), so simply opening a
            # frame never rasterises the outline over the stored mask.
            polys = segmentation_to_polygons(
                ann["segmentation"], dims[0], dims[1]
            )
            extra = []
            if polys:
                # The largest piece carries the vertices and the label; the
                # others (a tail coming out past another mouse) are drawn too.
                polys = sorted(polys, key=lambda q: cv2.contourArea(
                    np.asarray(q, np.float32).reshape(-1, 2)), reverse=True)
                seg = polys[0]
                for i in range(0, len(seg), 2):
                    points.append((float(seg[i]), float(seg[i + 1])))
                extra = [[(float(q[i]), float(q[i + 1])) for i in range(0, len(q), 2)]
                         for q in polys[1:] if len(q) >= 6]
            is_inferred = ann.get("inferred", False)
            ann_obj = AnnotationObject(
                points, cat_name, ann_id=ann["id"], inferred=is_inferred,
                score=ann.get("score") if is_inferred else None,
                rejected=bool(ann.get("rejected")),
            )
            ann_obj.extra = extra
            self.preview.annotations.append(ann_obj)

        self.preview.review_idx = None
        self.preview.update()
        self._update_ann_stats()
        self._sync_empty_button()
        self._update_review_label()

    # ==================================================================
    # Mode changes
    # ==================================================================
    def _on_mode_changed(self, mode_name: str):
        if mode_name == "AI-Assisted Mask":
            self.lbl_mode.setText("AI Mask — Enter=accept, Esc=reject")
        else:
            self.lbl_mode.setText(mode_name)
        if self.preview.drawing_mode == "ai":
            self._ai_enabled = True
            self._ensure_sam2_loaded()
            # Sync toggle button without retriggering
            self.btn_sam_toggle.blockSignals(True)
            self.btn_sam_toggle.setChecked(True)
            self.btn_sam_toggle.setStyleSheet(self._sam_toggle_on_style)
            self.btn_sam_toggle.blockSignals(False)
        else:
            self._ai_enabled = self.preview.drawing_mode == "ai"
            self.btn_sam_toggle.blockSignals(True)
            self.btn_sam_toggle.setChecked(False)
            self.btn_sam_toggle.setStyleSheet(self._sam_toggle_off_style)
            self.btn_sam_toggle.blockSignals(False)
        self._sync_tool_buttons()       # Paint / Eraser too (Esc, Enter)

    def _on_sam_toggle(self, checked: bool):
        """Toggle SAM2 AI labeling mode on/off via the button."""
        if checked:
            # Straight to the model picker on first use (no instructions box;
            # the button's tooltip and the help text hold them).
            self.preview.drawing_mode = "ai"
            self._sync_tool_buttons()
            self.preview.mode_changed.emit("AI-Assisted Mask")
        else:
            # Cancel any in-progress AI drawing
            self.preview._clear_drawing()
            self.preview.drawing_mode = "navigate"
            self.lbl_mode.setText("Navigate")
            self._ai_enabled = False
            self.btn_sam_toggle.setStyleSheet(self._sam_toggle_off_style)

    def _ensure_sam2_loaded(self):
        if self._segmenter is not None and self._segmenter.predictor is not None:
            return
        from .sam2_checkpoint_manager import SAM2_CHECKPOINTS, LOCAL_MODELS_DIR, _LEGACY_DIRS, _find_existing_checkpoints

        search_dirs = [LOCAL_MODELS_DIR] + list(_LEGACY_DIRS)
        custom_path = self._project_config.get("sam2_model_path")
        if custom_path and os.path.isdir(custom_path):
            search_dirs.insert(0, Path(custom_path))
        found = _find_existing_checkpoints(*search_dirs)

        if found:
            names = list(found.keys())
            descriptions = [f"{n} ({SAM2_CHECKPOINTS.get(n, {}).get('size_mb', '?')} MB)" for n in names]
            descriptions.append("Download additional model...")
            choice, ok = QInputDialog.getItem(
                self, "Select SAM2 Model", "Found existing SAM2 model(s). Select one:",
                descriptions, 0, False,
            )
            if ok:
                if choice == "Download additional model...":
                    self._show_sam2_download_dialog()
                else:
                    idx = descriptions.index(choice)
                    self._load_sam2_model(str(found[names[idx]]), SAM2_CHECKPOINTS[names[idx]]["config"])
            else:
                self.preview.drawing_mode = "navigate"
                self.lbl_mode.setText("Navigate")
                self._ai_enabled = False
        else:
            reply = QMessageBox.question(
                self, "SAM2 Model Required",
                "No SAM2 model found. Would you like to download one?\n\n"
                "(Requires the sam2 Python package:\n"
                "  pip install git+https://github.com/facebookresearch/sam2.git)",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self._show_sam2_download_dialog()
            else:
                self.preview.drawing_mode = "navigate"
                self.lbl_mode.setText("Navigate")
                self._ai_enabled = False

    def _choose_sam2_model(self):
        """Pick or replace the SAM2 model (invoked by the '...' button).

        Unlike _ensure_sam2_loaded, this can swap out an already-loaded model
        and does not fall back to Navigate mode when the user cancels — the
        current model (if any) simply stays in use.
        """
        from .sam2_checkpoint_manager import (
            SAM2_CHECKPOINTS, LOCAL_MODELS_DIR, _LEGACY_DIRS,
            _find_existing_checkpoints,
        )
        search_dirs = [LOCAL_MODELS_DIR] + list(_LEGACY_DIRS)
        custom_path = self._project_config.get("sam2_model_path")
        if custom_path and os.path.isdir(custom_path):
            search_dirs.insert(0, Path(custom_path))
        found = _find_existing_checkpoints(*search_dirs)

        if not found:
            # Nothing installed yet — offer to download one.
            self._show_sam2_download_dialog()
            return

        names = list(found.keys())
        descriptions = [
            f"{n} ({SAM2_CHECKPOINTS.get(n, {}).get('size_mb', '?')} MB)"
            for n in names
        ]
        descriptions.append("Download additional model...")
        choice, ok = QInputDialog.getItem(
            self, "Select SAM2 Model", "Select the SAM2 model to use:",
            descriptions, 0, False,
        )
        if not ok:
            return
        if choice == "Download additional model...":
            self._show_sam2_download_dialog()
        else:
            idx = descriptions.index(choice)
            self._load_sam2_model(
                str(found[names[idx]]), SAM2_CHECKPOINTS[names[idx]]["config"]
            )

    def _show_sam2_download_dialog(self):
        try:
            from .sam2_checkpoint_manager import SAM2CheckpointDialog
            dialog = SAM2CheckpointDialog(parent=self)
            if dialog.exec_() == QDialog.Accepted:
                ckpt = dialog.get_checkpoint_path()
                config = dialog.get_config_name()
                if ckpt:
                    self._load_sam2_model(str(ckpt), config)
                    return
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        self.preview.drawing_mode = "navigate"
        self.lbl_mode.setText("Navigate")
        self._ai_enabled = False

    def _load_sam2_model(self, checkpoint_path: str, config_name: str):
        try:
            from .mask_tracker_annotator import SAM2ImageSegmenter
        except ImportError as e:
            QMessageBox.critical(
                self, "Missing Package",
                f"SAM2 package not installed.\n\n"
                f"Install with:\n  pip install git+https://github.com/facebookresearch/sam2.git\n\n"
                f"Error: {e}"
            )
            self.preview.drawing_mode = "navigate"
            self.lbl_mode.setText("Navigate")
            self._ai_enabled = False
            return
        if self._sam2_worker is not None and self._sam2_worker.isRunning():
            # Replacing a loader that is still running would destroy a running
            # QThread, which aborts the process.
            self.status_bar.showMessage("A SAM2 model is still loading; try again when it is ready.", 5000)
            return
        self._wait_for_prediction()
        self._segmenter = SAM2ImageSegmenter(checkpoint_path, config_name)
        # Force the (possibly new) segmenter to receive the current frame once
        # loaded — important when swapping models mid-session.
        self._image_set = False
        name = os.path.basename(checkpoint_path)
        self.status_bar.showMessage(f"Loading SAM2 ({name})...")
        self.preview.set_busy(f"Loading SAM model ({name})…\nclicks resume when it is ready")
        self._sam2_worker = SAM2LoadWorker(self._segmenter)
        self._sam2_worker.finished.connect(self._on_sam2_loaded)
        self._sam2_worker.error.connect(self._on_sam2_error)
        self._sam2_worker.start()
        self._project_config["sam2_model_path"] = os.path.dirname(checkpoint_path)

    def _on_sam2_loaded(self):
        self.status_bar.showMessage(f"SAM2 loaded ({self._segmenter.device})")
        self.preview.set_busy(None)
        if self.current_frame_idx >= 0 and not self._image_set:
            _, _, path = self._extracted_frames[self.current_frame_idx]
            img = cv2.imread(path)
            if img is not None:
                img = self._flat_correct(img, path)
                self._segmenter.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                self._image_set = True
        # Points clicked while the model was loading get their mask now.
        if self.preview.has_ai_jobs():
            self._request_ai_prediction()

    def _on_sam2_error(self, msg: str):
        self.status_bar.showMessage(f"SAM2 error: {msg}")
        self.preview.set_busy(None)
        QMessageBox.critical(self, "SAM2 Error", msg)
        self.preview.drawing_mode = "navigate"
        self.lbl_mode.setText("Navigate")
        self._ai_enabled = False

    # ==================================================================
    # AI prediction
    # ==================================================================
    def _request_ai_prediction(self):
        """Predict the next pending object that needs it, one run at a time.

        Every click used to start a new worker and drop the reference to the
        one still running; Qt aborts the whole process when a running QThread
        is destroyed ("QThread: Destroyed while thread is still running",
        0xC0000409 in Qt5Core.dll) -- quick clicks crashed the window. Objects
        whose points changed wait in the preview's queue; each is predicted from
        all of its own points when the thread is free.
        """
        if self._segmenter is None or self._segmenter.predictor is None:
            if self.preview.has_ai_jobs():
                self.status_bar.showMessage(
                    "SAM2 is still loading; the mask follows when it is ready.", 4000)
            return
        if not self._image_set:
            return
        if self._predict_worker is not None and self._predict_worker.isRunning():
            return        # the next object runs when this thread stops
        job = self.preview.next_ai_job()
        if job is None:
            return
        obj_id, version, pos, neg = job
        worker = SAM2PredictWorker(self._segmenter, pos, neg or None)
        worker.job = (obj_id, version)
        worker.predicted.connect(self._on_prediction_done)
        worker.error.connect(self._on_prediction_error)
        worker.finished.connect(self._on_predict_thread_finished)
        self._predict_worker = worker
        worker.start()

    def _on_predict_thread_finished(self):
        """The prediction thread has stopped: predict the next waiting object."""
        if self.preview.has_ai_jobs():
            self._request_ai_prediction()

    def _wait_for_prediction(self):
        """Let a running prediction finish before the predictor's image changes
        (or the window closes): SAM2 must not be fed a new image mid-predict."""
        w = self._predict_worker
        if w is not None and w.isRunning():
            w.wait(10000)

    def _on_prediction_done(self, masks: np.ndarray, scores: np.ndarray):
        job = getattr(self._predict_worker, "job", None)
        score = None
        if job is not None and self.preview.set_object_mask(job[0], job[1], masks, scores):
            obj = self.preview._object(job[0])
            score = None if obj is None else obj.get("score")
        self._show_sam_pending_status(score)

    def _on_prediction_error(self, msg: str):
        self.status_bar.showMessage(f"Prediction error: {msg}")

    def _show_sam_pending_status(self, score: Optional[float] = None):
        n = len(self.preview.pending_components())
        waiting = len(self.preview._ai_queue)
        msg = f"{n} object(s) pending"
        if score is not None:
            msg += f" (SAM score {score:.2f})"
        if waiting:
            msg += f", {waiting} waiting for SAM"
        msg += (" — Enter saves each as its own mask; a click on or near a mouse adds to it, "
                "Shift+click = new mouse, right-click excludes, U undoes, Esc clears")
        self.status_bar.showMessage(msg)

    # -- Paint / Eraser tools -------------------------------------------
    def _set_object_tool(self, tool: Optional[str]):
        """Switch between SAM ("ai"), Paint ("paint"), Eraser ("erase") or none.
        Pending objects stay; the buttons show which tool is on."""
        if tool == "ai":
            if not self.btn_sam_toggle.isChecked():
                self.btn_sam_toggle.setChecked(True)      # runs _on_sam_toggle
            return
        if tool in ("paint", "erase"):
            if self.btn_sam_toggle.isChecked():
                self.btn_sam_toggle.blockSignals(True)
                self.btn_sam_toggle.setChecked(False)
                self.btn_sam_toggle.setStyleSheet(self._sam_toggle_off_style)
                self.btn_sam_toggle.blockSignals(False)
            self.preview.drawing_mode = tool
            self.lbl_mode.setText(self.preview.mode_name()
                                  + f" — brush {self.preview.brush_radius}px (wheel resizes)")
        else:
            self.preview.drawing_mode = "navigate"
            self.lbl_mode.setText("Navigate")
        self._sync_tool_buttons()
        self.preview.update()

    def _sync_tool_buttons(self):
        if not hasattr(self, "btn_erase"):
            return                      # mode changes while the window is built
        mode = self.preview.drawing_mode
        for btn, name in ((self.btn_paint, "paint"), (self.btn_erase, "erase")):
            btn.blockSignals(True)
            btn.setChecked(mode == name)
            btn.setStyleSheet(self._sam_toggle_on_style if mode == name else self._sam_toggle_off_style)
            btn.blockSignals(False)

    def _clear_pending_objects(self):
        """Clear: drop the pending objects (Esc with a tool on); an edited
        saved mask goes back as it was."""
        self.preview.cancel_pending()

    def _restore_edited(self, restore: list):
        """Esc on an Edit Mask: the saved mask goes back minus what was erased
        (paint not yet accepted with Enter is dropped)."""
        from .mask_tracker_annotator import mask_bbox, mask_to_rle, segmentation_to_mask
        h, w = self.preview._img_h, self.preview._img_w
        for ann, erased in restore:
            ann = copy.deepcopy(ann)
            if erased is not None and erased.any():
                m = segmentation_to_mask(ann["segmentation"], h, w).astype(bool) & ~erased
                if not m.any():
                    continue                       # erased away entirely
                ann["segmentation"] = mask_to_rle(m)
                ann["bbox"] = list(mask_bbox(m))
                ann["area"] = int(m.sum())
            self._coco.restore_annotation(ann)
        path = self._current_frame_path()
        if path:
            self._load_frame_annotations(path)
        self._recalc_current_frame_confidence()
        self.status_bar.showMessage(
            "Edit ended: the mask is saved with your erasures; unaccepted paint dropped.", 4000)

    def _undo_tool_step(self):
        """Undo: the last SAM click or Paint / Eraser stroke (U)."""
        if self.preview.undo_ai_click():
            self._show_sam_pending_status()

    def _on_tool_key(self, tool: str):
        """P / X: Paint / Eraser on; the same key again turns it off."""
        self._set_object_tool(None if self.preview.drawing_mode == tool else tool)

    def _on_brush_radius_changed(self, r: int):
        self.lbl_mode.setText(self.preview.mode_name() + f" — brush {r}px (wheel resizes)")

    def _edit_as_pending(self, obj_idx: int):
        """Bring a saved mask back as a pending object (deleted from the
        project, Ctrl+Z restores it) to reshape it with SAM, Paint or Eraser;
        Enter saves it again."""
        if not (0 <= obj_idx < len(self.preview.annotations)):
            return
        ann = self.preview.annotations[obj_idx]
        stored = self._coco.get_annotation(ann.ann_id) if ann.ann_id >= 0 else None
        if stored is None:
            return
        from .mask_tracker_annotator import segmentation_to_mask
        h, w = self.preview._img_h, self.preview._img_w
        mask = segmentation_to_mask(stored["segmentation"], h, w)
        origin = copy.deepcopy(stored)
        self._on_delete_annotation_by_index(obj_idx)
        if self.preview.drawing_mode not in self.preview.OBJECT_TOOLS:
            self._set_object_tool("paint")
        self.preview.add_pending_mask(mask, origin=origin)
        self._show_sam_pending_status()

    # ==================================================================
    # Class management, active class, undo/redo
    # ==================================================================
    def _refresh_active_class_combo(self):
        """Sync the info-row class selector (and preview menu) with _categories."""
        current = self.combo_active_class.currentText()
        self.combo_active_class.blockSignals(True)
        self.combo_active_class.clear()
        self.combo_active_class.addItems(self._categories)
        if current in self._categories:
            self.combo_active_class.setCurrentText(current)
        elif self._last_used_category in self._categories:
            self.combo_active_class.setCurrentText(self._last_used_category)
        self.combo_active_class.blockSignals(False)
        self.preview.available_categories = list(self._categories)
        # Several classes: the tool stays on between masks (labelling a frame's objects
        # one after another), and Enter asks the class.
        self.preview.keep_tool_after_save = len(self._categories) > 1
        if hasattr(self, "lbl_class_keys"):
            keys = [str((i + 1) % 10) for i in range(min(10, len(self._categories)))]
            items = [f"{k}  {c}" for k, c in zip(keys, self._categories)]
            # Two per line: one long line widened the whole left panel.
            self.lbl_class_keys.setText("\n".join("      ".join(items[i:i + 2]) for i in range(0, len(items), 2)))

    def _pick_class_for_pending(self) -> bool:
        """Before Enter saves pending masks: with several classes, ask which (the keypad;
        Enter keeps the active class). False leaves the masks pending."""
        if len(self._categories) <= 1:
            return True
        dlg = ClassPickerDialog(self._categories, self._active_category() or "", parent=self)
        if dlg.exec_() != QDialog.Accepted or not dlg.selected:
            return False
        self.combo_active_class.setCurrentText(dlg.selected)
        return True

    def _active_category(self) -> Optional[str]:
        cat = self.combo_active_class.currentText().strip()
        return cat if cat else None

    def _on_category_hotkey(self, idx: int):
        """1-9, 0: with a mask pending, save it as that class (click an object, press
        its number); otherwise make that class the active one."""
        if not 0 <= idx < self.combo_active_class.count():
            return
        self.combo_active_class.setCurrentIndex(idx)
        pv = self.preview
        if (pv.drawing_mode in pv.OBJECT_TOOLS and pv._drawing_active and pv.has_ai_pending()
                and pv._editing_obj_idx is None):
            pv._finish_annotation()
            self.status_bar.showMessage(f"Saved as {self.combo_active_class.currentText()}", 2500)
        else:
            self.status_bar.showMessage(
                f"Active class: {self.combo_active_class.currentText()}", 2000
            )

    def _on_reassign_annotation(self, obj_idx: int, cat_name: str):
        if obj_idx < 0 or obj_idx >= len(self.preview.annotations):
            return
        ann = self.preview.annotations[obj_idx]
        if ann.category == cat_name or ann.ann_id < 0:
            return
        if cat_name not in self._coco._category_name_map:
            return
        ann_dict = self._coco.get_annotation(ann.ann_id)
        if ann_dict is None:
            return
        before = ann_dict["category_id"]
        after = self._coco._category_name_map[cat_name]
        self._coco.update_annotation_category(ann.ann_id, after)
        ann.category = cat_name
        self.preview.update()
        self._push_undo({
            "type": "reclass", "path": self._current_frame_path(),
            "ann_id": ann.ann_id, "before": before, "after": after,
            "label": f"class change to {cat_name}",
        })
        self._update_ann_stats()
        self.status_bar.showMessage(f"Annotation {ann.ann_id} → {cat_name}")

    def _current_frame_path(self) -> str:
        if 0 <= self.current_frame_idx < len(self._extracted_frames):
            return self._extracted_frames[self.current_frame_idx][2]
        return ""

    def _push_undo(self, op: Dict):
        self._undo_stack.append(op)
        if len(self._undo_stack) > 200:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _apply_op(self, op: Dict, reverse: bool):
        t = op["type"]
        if t == "add":
            if reverse:
                self._coco.remove_annotation(op["ann"]["id"])
            else:
                self._coco.restore_annotation(copy.deepcopy(op["ann"]))
        elif t == "delete":
            if reverse:
                self._coco.restore_annotation(copy.deepcopy(op["ann"]))
            else:
                self._coco.remove_annotation(op["ann"]["id"])
        elif t == "edit":
            fields = op["before"] if reverse else op["after"]
            if set(fields) == {"rejected"}:
                self._coco.reject_annotation(op["ann_id"], bool(fields["rejected"]))
            else:
                self._coco.apply_annotation_fields(op["ann_id"], copy.deepcopy(fields))
        elif t == "approve":
            if reverse:
                self._coco.set_inferred(op["ann_id"], True, op.get("score"))
            else:
                self._coco.set_inferred(op["ann_id"], False)
        elif t == "reclass":
            cat_id = op["before"] if reverse else op["after"]
            self._coco.update_annotation_category(op["ann_id"], cat_id)

    def _after_undo_redo(self, op: Dict):
        """Show the affected frame and refresh every dependent view."""
        path = op.get("path", "")
        row = next(
            (i for i, (_, _, p) in enumerate(self._extracted_frames) if p == path),
            None,
        )
        if row is not None and row != self.current_frame_idx:
            self._select_frame_row(row)
        elif row is not None:
            self._load_frame_annotations(path)
            self.preview.update()
        self._rebuild_frame_confidence()
        if row is not None:
            self._update_frame_list_item(row)
        self._update_ann_stats()

    def _undo(self):
        if self.tab_widget.currentIndex() != 0:
            self.status_bar.showMessage("Undo applies to the Mask tab.", 2000)
            return
        if not self._undo_stack:
            self.status_bar.showMessage("Nothing to undo.", 2000)
            return
        op = self._undo_stack.pop()
        self._apply_op(op, reverse=True)
        self._redo_stack.append(op)
        self._after_undo_redo(op)
        self.status_bar.showMessage(f"Undid {op.get('label', op['type'])}", 3000)

    def _redo(self):
        if self.tab_widget.currentIndex() != 0:
            self.status_bar.showMessage("Redo applies to the Mask tab.", 2000)
            return
        if not self._redo_stack:
            self.status_bar.showMessage("Nothing to redo.", 2000)
            return
        op = self._redo_stack.pop()
        self._apply_op(op, reverse=False)
        self._undo_stack.append(op)
        self._after_undo_redo(op)
        self.status_bar.showMessage(f"Redid {op.get('label', op['type'])}", 3000)

    def _edit_classes(self):
        dialog = EditClassesDialog(list(self._categories), parent=self)
        if dialog.exec_() == QDialog.Accepted:
            for removed in dialog.get_removed():
                if removed in self._categories:
                    self._coco.remove_category(removed)
                    self._categories.remove(removed)
            new_cats = dialog.get_categories()
            for cat in new_cats:
                if cat not in self._categories:
                    self._categories.append(cat)
                    self._coco.add_category(cat)
            if self.current_frame_idx >= 0:
                _, _, path = self._extracted_frames[self.current_frame_idx]
                self._load_frame_annotations(path)
            self._refresh_active_class_combo()
            self._autosave_project_config()
            self._update_ann_stats()

    # ==================================================================
    # Annotation logic
    # ==================================================================
    def _on_annotation_accepted(self):
        # The active class assigns silently — one dialog per mask killed the
        # labeling rhythm. The dialogs only remain as the first-run fallback.
        cat = self._active_category()
        if cat is None:
            if self._categories:
                dialog = CategorySelectDialog(
                    self._categories, self._last_used_category, parent=self
                )
                if dialog.exec_() != QDialog.Accepted:
                    self.preview._clear_drawing()
                    return
                cat = dialog.selected_category()
                if not cat:
                    self.preview._clear_drawing()
                    return
            else:
                cat, ok = QInputDialog.getText(
                    self, "Assign Category", "Type category name (e.g. 'vole'):"
                )
                if not ok or not cat.strip():
                    self.preview._clear_drawing()
                    return
                cat = cat.strip()

        if cat not in self._categories:
            self._categories.append(cat)
            self._coco.add_category(cat)
            self._autosave_project_config()

        self._last_used_category = cat
        self._refresh_active_class_combo()
        self.combo_active_class.setCurrentText(cat)

        if self.current_frame_idx < 0:
            return

        _, _, path = self._extracted_frames[self.current_frame_idx]
        filename = os.path.basename(path)
        img = cv2.imread(path)
        h, w = img.shape[:2]
        img_id = self._coco.get_or_add_image(filename, w, h)
        cat_id = self._coco._category_name_map[cat]

        pending_mask = self.preview.get_pending_ai_mask()
        if pending_mask is not None:
            mask = pending_mask
        else:
            points = self.preview.get_pending_points()
            if not points or len(points) < 3:
                self.preview._clear_drawing()
                return
            mask = np.zeros((h, w), dtype=np.uint8)
            pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 1)
            mask = mask.astype(bool)

        ann_id = self._coco.add_annotation(img_id, cat_id, mask)
        if ann_id < 0:
            QMessageBox.warning(self, "Error", "Annotation too small.")
            self.preview._clear_drawing()
            return

        self.preview.accept_annotation(cat, ann_id=ann_id)
        snapshot = self._coco.get_annotation(ann_id)
        if snapshot is not None:
            self._push_undo({
                "type": "add", "path": path,
                "ann": copy.deepcopy(snapshot),
                "label": f"add {cat} mask",
            })
        self._update_ann_stats()
        self.status_bar.showMessage(f"Annotation saved: {cat} (id={ann_id})")

    def _on_edit_mode_blocked(self):
        self.status_bar.showMessage(
            "Editing a mask — press Enter to finish or Esc to cancel "
            "before drawing a new one.", 3000
        )

    def _on_annotation_edited(self, obj_idx: int):
        if obj_idx < 0 or obj_idx >= len(self.preview.annotations):
            return
        ann = self.preview.annotations[obj_idx]
        if ann.ann_id >= 0:
            before_dict = self._coco.get_annotation(ann.ann_id)
            if before_dict is None:
                return

            # Committing an unchanged outline would rasterise the traced
            # polygon over a pixel-exact stored mask, quietly coarsening it.
            # Only write when a vertex actually moved.
            if not self._annotation_shape_changed(before_dict, ann.points):
                self.status_bar.showMessage(
                    f"Annotation {ann.ann_id} unchanged", 2000
                )
                return

            before = {k: copy.deepcopy(before_dict[k])
                      for k in ("segmentation", "bbox", "area")
                      if k in before_dict}
            self._coco.update_annotation_polygon(ann.ann_id, ann.points, ann.extra)
            after_dict = self._coco.get_annotation(ann.ann_id)
            if after_dict is not None:
                after = {k: copy.deepcopy(after_dict[k])
                         for k in ("segmentation", "bbox", "area")
                         if k in after_dict}
                self._push_undo({
                    "type": "edit", "path": self._current_frame_path(),
                    "ann_id": ann.ann_id, "before": before, "after": after,
                    "label": "mask edit",
                })
            self.status_bar.showMessage(f"Annotation {ann.ann_id} updated")

    def _annotation_shape_changed(self, ann_dict: Dict, points: list) -> bool:
        """Did the user actually move a vertex of this annotation's outline?"""
        from .mask_tracker_annotator import segmentation_to_polygons
        dims = self._coco.image_dims(ann_dict["image_id"])
        if dims is None:
            return True
        polys = segmentation_to_polygons(ann_dict["segmentation"], dims[0], dims[1])
        if not polys:
            return True
        original = [
            (float(polys[0][i]), float(polys[0][i + 1]))
            for i in range(0, len(polys[0]), 2)
        ]
        if len(original) != len(points):
            return True
        return any(
            abs(ox - px) > 1e-6 or abs(oy - py) > 1e-6
            for (ox, oy), (px, py) in zip(original, points)
        )

    def _on_edit_cancelled(self):
        """Escape during editing: drop uncommitted vertex drags.

        The preview points may have been dragged, but COCO was never updated —
        reload from COCO so the display matches what's stored.
        """
        path = self._current_frame_path()
        if path:
            self._load_frame_annotations(path)
            self.preview.update()

    # -- review of the model's masks (as in MAD) --------------------------
    def _on_review(self, action: str):
        """A / R / Shift+A (and the Review buttons): accept or reject the
        prediction under review, or accept every prediction on the frame."""
        pv = self.preview
        if action == "accept_all":
            idxs = [i for i, a in enumerate(pv.annotations) if a.inferred and not a.rejected]
            if not idxs:
                self.status_bar.showMessage("No predictions on this frame.", 3000)
                return
            for i in reversed(idxs):
                self._on_approve_annotation_by_index(i)
        else:
            i = pv.current_prediction()
            if i is None:
                self.status_bar.showMessage("No predictions on this frame.", 3000)
                return
            if action == "accept":
                self._on_approve_annotation_by_index(i)
            else:
                self._reject_prediction(i)
        pv.review_idx = None
        self._after_review_step()

    def _replace_prediction(self, idx: int):
        """A SAM click landed on a prediction: drop it (Ctrl+Z restores it);
        the SAM mask from the click takes its place when Enter saves it."""
        self._on_delete_annotation_by_index(idx)
        self.preview.review_idx = None
        self._recalc_current_frame_confidence()
        self._update_review_label()
        self.status_bar.showMessage(
            "Prediction replaced by a SAM mask: Enter saves it (Ctrl+Z brings the prediction back).",
            6000)

    def _reject_prediction(self, idx: int):
        """R / D / Delete: keep the prediction, marked rejected (Ctrl+Z
        restores it to pending)."""
        ann = self.preview.annotations[idx]
        if ann.ann_id < 0:
            return
        self._coco.reject_annotation(ann.ann_id)
        self._push_undo({
            "type": "edit", "path": self._current_frame_path(), "ann_id": ann.ann_id,
            "before": {"rejected": False}, "after": {"rejected": True},
            "label": "rejection",
        })
        ann.rejected = True
        self.status_bar.showMessage("Prediction rejected (kept, red) — Ctrl+Z to undo", 3000)

    def _after_review_step(self):
        pv = self.preview
        self._recalc_current_frame_confidence()
        pv.update()
        if pv.current_prediction() is None:
            path = self._current_frame_path()
            if not any(not a.inferred for a in pv.annotations):
                if path and self._coco.is_image_empty(os.path.basename(path)):
                    self._update_ann_stats()
                    self.status_bar.showMessage(
                        "Every prediction rejected: the frame counts as empty. Draw any mice it "
                        "does hold, or press E to unmark it.", 6000)
                    if self.chk_review_auto.isChecked():
                        self._next_review_frame()
                else:
                    self.status_bar.showMessage(
                        "No accepted masks on this frame: draw the mice, or press E if it holds "
                        "none (rejected masks are kept as a record).")
            elif self.chk_review_auto.isChecked():
                self._next_review_frame()
        self._update_review_label()

    def _frames_to_review(self) -> List[int]:
        """Queue rows whose frame still has predictions."""
        ids = {a["image_id"] for a in self._coco.annotations
               if a.get("inferred", False) and not a.get("rejected")}
        names = {img["file_name"] for img in self._coco.images if img["id"] in ids}
        return [i for i, (_, _, fp) in enumerate(self._extracted_frames)
                if os.path.basename(fp) in names]

    def _next_review_frame(self):
        rows = [r for r in self._frames_to_review() if r != self.current_frame_idx]
        if not rows:
            self.status_bar.showMessage("All predictions reviewed.", 5000)
            self._update_review_label()
            return
        later = [r for r in rows if r > self.current_frame_idx]
        self._select_frame_row(later[0] if later else rows[0])

    def _update_review_label(self):
        if not hasattr(self, "lbl_review"):
            return
        pv = self.preview
        preds = [i for i, a in enumerate(pv.annotations) if a.inferred and not a.rejected]
        n_frames = len(self._frames_to_review())
        if preds:
            cur = pv.current_prediction()
            stored = self._coco.get_annotation(pv.annotations[cur].ann_id) or {}
            score = stored.get("score")
            text = (f"Prediction {preds.index(cur) + 1} of {len(preds)} on this frame"
                    + (f" (score {score:.2f})" if score is not None else "")
                    + f" · {n_frames} frame(s) to review")
            self.lbl_review.setStyleSheet("color: #e6c830; font-size: 10px;")
        else:
            text = (f"No predictions on this frame · {n_frames} frame(s) to review"
                    if n_frames else "No predictions to review")
            self.lbl_review.setStyleSheet("color: #999999; font-size: 10px;")
        self.lbl_review.setText(text)
        for b in (self.btn_accept_pred, self.btn_reject_pred, self.btn_accept_all_pred):
            b.setEnabled(bool(preds))
        self.btn_next_review.setEnabled(bool(n_frames))

    def _on_approve_annotation_by_index(self, obj_idx: int):
        if obj_idx < 0 or obj_idx >= len(self.preview.annotations):
            return
        ann = self.preview.annotations[obj_idx]
        if ann.ann_id >= 0 and ann.inferred:
            ann_dict = self._coco.get_annotation(ann.ann_id)
            score = ann_dict.get("score") if ann_dict else None
            self._coco.approve_annotation(ann.ann_id)
            self._push_undo({
                "type": "approve", "path": self._current_frame_path(),
                "ann_id": ann.ann_id, "score": score,
                "label": "mask approval",
            })
            ann.inferred = False
            self.preview.update()
            self._recalc_current_frame_confidence()
            self._update_ann_stats()
            self.status_bar.showMessage(f"Annotation {ann.ann_id} approved")

    def _on_delete_annotation_by_index(self, obj_idx: int):
        if obj_idx < 0 or obj_idx >= len(self.preview.annotations):
            return
        ann = self.preview.annotations[obj_idx]
        ann_id = ann.ann_id
        if ann_id >= 0:
            snapshot = self._coco.get_annotation(ann_id)
            if snapshot is not None:
                self._push_undo({
                    "type": "delete", "path": self._current_frame_path(),
                    "ann": copy.deepcopy(snapshot),
                    "label": f"delete of {ann.category} mask",
                })
            self._coco.remove_annotation(ann_id)
        self.preview.annotations.pop(obj_idx)
        self.preview.update()
        self._update_ann_stats()
        self.status_bar.showMessage(
            f"Annotation {ann_id} deleted — Ctrl+Z to undo"
        )

    # ==================================================================
    # Export / Import (kept in File menu)
    # ==================================================================
    def _export_coco(self):
        stats = self._coco.get_stats()
        if stats["num_annotations"] == 0:
            QMessageBox.warning(self, "No Annotations", "Create some annotations first.")
            return
        default_path = ""
        if self._project_dir:
            default_path = os.path.join(self._project_dir, "annotations", "annotations.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export COCO JSON", default_path, "JSON Files (*.json)"
        )
        if not path:
            return
        self._coco.export(path)
        self.status_bar.showMessage(f"Exported {stats['num_annotations']} annotations to {path}")

    def _import_coco(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import COCO JSON", "", "JSON Files (*.json);;All Files (*)"
        )
        if not path:
            return
        self._coco.load(path)
        self._categories = [c["name"] for c in self._coco.categories]
        self._refresh_active_class_combo()
        self._undo_stack.clear()
        self._redo_stack.clear()
        if self.current_frame_idx >= 0:
            _, _, img_path = self._extracted_frames[self.current_frame_idx]
            self._load_frame_annotations(img_path)
        self._update_ann_stats()
        self.status_bar.showMessage(f"Imported annotations from {path}")

    # ==================================================================
    # Training
    # ==================================================================
    def _populate_hw_info(self, profile: dict = None):
        # At build time no profile is available yet — detection runs in the
        # background (see SystemProfileWorker) and calls back here. Just show
        # a placeholder so startup isn't blocked.
        if profile is None:
            self.lbl_hw_info.setText("Detecting hardware…")
            return
        try:
            p = profile
            lines = []
            lines.append(f"Chip: {p.get('chip', 'Unknown')}")
            lines.append(f"CPU cores: {p.get('cpu_cores', '?')}  |  RAM: {p.get('ram_gb', '?')} GB")
            gpu_parts = []
            if p.get("has_cuda"):
                gpu_parts.append(f"CUDA ({p.get('cuda_name', 'Unknown')})")
            if p.get("has_mps"):
                gpu_parts.append("MPS (Apple Metal)")
            if not gpu_parts:
                if p.get("gpu_physical"):
                    gpu_parts.append(f"{p['gpu_physical']} (not enabled)")
                else:
                    gpu_parts.append("None (CPU only)")
            lines.append(f"GPU: {', '.join(gpu_parts)}")
            lines.append(f"Recommended: {p['recommended_device'].upper()}, "
                         f"{p['recommended_resolution']}px, "
                         f"{'masks' if p['recommended_use_masks'] else 'boxes'}")
            hint = p.get("gpu_hint")
            if hint:
                lines.append(f"⚠ {hint}")
            self.lbl_hw_info.setText("\n".join(lines))
            # Amber the whole block when there's an unusable GPU to draw the eye.
            self.lbl_hw_info.setStyleSheet(
                "color: #e6c830; font-size: 10px;" if hint
                else "color: #999999; font-size: 10px;"
            )
            self.lbl_hw_info.setToolTip(hint or "")
        except Exception as e:
            self.lbl_hw_info.setText(f"Hardware detection failed: {e}")

    def _populate_cls_system_info(self, profile: dict = None):
        if profile is None:
            self.lbl_cls_system_info.setText("System: detecting…")
            return
        try:
            p = profile
            parts = [p.get("chip", "Unknown")]
            if p.get("has_cuda"):
                parts.append(f"CUDA ({p.get('cuda_name', '?')})")
            elif p.get("has_mps"):
                parts.append("MPS (Apple Metal)")
            else:
                parts.append("CPU only")
            parts.append(f"{p.get('ram_gb', '?')} GB RAM")
            self.lbl_cls_system_info.setText(f"System: {' · '.join(parts)}")
        except Exception:
            self.lbl_cls_system_info.setText("System: detection failed")

    def _on_architecture_changed(self, index: int):
        arch_text = self.combo_architecture.currentText()
        is_maskrcnn = arch_text.startswith("Mask R-CNN")
        for w in self._maskrcnn_widgets:
            w.setVisible(is_maskrcnn)
        if not is_maskrcnn:
            is_small = "small" in arch_text.lower()
            self.spin_batch.setValue(2 if is_small else 8)
            # AdamW wants ~0.002; 0.01 (SGD's rate) trained the first 8x8 zone
            # model badly.
            self.spin_lr.setValue(0.002 if self.combo_optimizer.currentText() == "AdamW" else 0.01)
        else:
            self.spin_batch.setValue(2)
            self.spin_lr.setValue(0.005)
            self.combo_device.setToolTip(
                "Hardware device for training.\n"
                "Auto: uses CUDA if available, otherwise best available.\n"
                "CPU: slower but always works.\n"
                "CUDA: NVIDIA GPU — fastest.\n"
                "MPS: Apple Silicon — fast for Mask R-CNN."
            )
        if self.chk_augment.isChecked():
            self._update_aug_expansion_label()

    def _update_aug_expansion_label(self):
        parts = []
        rot_idx = self.combo_aug_rotation.currentIndex()
        if rot_idx == 1:
            parts.append("rot ±15°")
        elif rot_idx == 2:
            parts.append("rot ±180°")
        if self.chk_aug_scale.isChecked():
            lo = self.spin_aug_scale_min.value()
            hi = self.spin_aug_scale_max.value()
            parts.append(f"scale {lo:.2f}–{hi:.2f}×")
        if self.chk_aug_brightness.isChecked():
            parts.append("brightness")
        if self.chk_aug_contrast.isChecked():
            parts.append("contrast")
        if parts:
            self._aug_expansion_label.setText(
                f"  Online: {', '.join(parts)} (applied per batch)"
            )
        else:
            self._aug_expansion_label.setText("  No augmentations selected")

    def _build_aug_config(self):
        from .mask_tracker_augmentation import AugmentationConfig
        cfg = AugmentationConfig()
        rot_idx = self.combo_aug_rotation.currentIndex()
        if rot_idx == 0:
            cfg.horizontal_flip = False
            cfg.vertical_flip = False
            cfg.rotate_90 = False
            cfg.rotate_180 = False
            cfg.rotate_270 = False
            cfg.continuous_rotation = False
        elif rot_idx == 1:
            cfg.horizontal_flip = True
            cfg.vertical_flip = False
            cfg.rotate_90 = False
            cfg.rotate_180 = False
            cfg.rotate_270 = False
            cfg.continuous_rotation = True
            cfg.rotation_max_angle = 15.0
        else:
            cfg.horizontal_flip = True
            cfg.vertical_flip = True
            cfg.rotate_90 = True
            cfg.rotate_180 = True
            cfg.rotate_270 = True
            cfg.continuous_rotation = True
            cfg.rotation_max_angle = 180.0
        cfg.random_scale = self.chk_aug_scale.isChecked()
        cfg.scale_range = (
            self.spin_aug_scale_min.value(),
            self.spin_aug_scale_max.value(),
        )
        cfg.brightness = self.chk_aug_brightness.isChecked()
        cfg.contrast = self.chk_aug_contrast.isChecked()
        cfg.gaussian_noise = False
        cfg.gaussian_blur = False
        return cfg

    def _start_training(self):
        stats = self._coco.get_stats()
        if stats["num_annotations"] == 0:
            QMessageBox.warning(self, "No Annotations", "Annotate some frames first.")
            return
        if not self._project_dir:
            QMessageBox.warning(self, "No Project", "Save a project first.")
            return

        # Export training annotations, excluding inferred (unapproved) masks
        ann_path = os.path.join(self._project_dir, "annotations", "annotations_train.json")
        only = getattr(self, "_train_only", None)
        self._coco.export(ann_path, exclude_inferred=True, only=only)
        if only is not None:
            print(f"[MTT] training on the {len(only)} frame(s) of --train-only", flush=True)

        # Check that we have actual training data after excluding inferred
        n_approved = sum(
            1 for a in self._coco.annotations if not a.get("inferred", False)
        )
        if n_approved == 0:
            QMessageBox.warning(
                self, "No Approved Annotations",
                "All annotations are inferred (pending review).\n"
                "Approve some annotations first, then retrain.",
            )
            return

        images_dir = self._output_dir or os.path.join(self._project_dir, "training_frames")

        n_train_images = len(set(
            a["image_id"] for a in self._coco.annotations
            if not a.get("inferred", False)
        )) + self._coco.count_empty_images()

        arch_text = self.combo_architecture.currentText()
        is_yolo = arch_text.startswith("YOLO")
        use_aug = self.chk_augment.isChecked()

        if use_aug and not is_yolo:
            # Mask R-CNN: offline augmentation (write augmented images to disk)
            self.btn_train.setEnabled(False)
            self.lbl_train_status.setText("Augmenting dataset...")
            self.status_bar.showMessage("Running data augmentation...")
            aug_dir = os.path.join(os.path.dirname(images_dir), "augmented")
            self._pending_train_config = {
                "images_dir": images_dir,
                "ann_path": ann_path,
                "aug_dir": aug_dir,
                "n_train_images": n_train_images,
            }
            aug_config = self._build_aug_config()
            self._augment_worker = AugmentWorker(ann_path, images_dir, aug_dir, aug_config)
            self._augment_worker.progress.connect(
                lambda c, t: self.lbl_train_status.setText(f"Augmenting... {c}/{t} images")
            )
            self._augment_worker.finished.connect(self._on_augment_then_train)
            self._augment_worker.error.connect(self._on_train_error)
            self._augment_worker.start()
        else:
            # YOLO: augmentation is applied online (no disk writes)
            self._launch_training(ann_path, images_dir, n_train_images)

    def _on_augment_then_train(self, aug_output_path: str):
        aug_dir = self._pending_train_config["aug_dir"]
        aug_json = os.path.join(aug_dir, "annotations.json")
        n_img = self._pending_train_config.get("n_train_images", 0)
        if os.path.exists(aug_json):
            self._launch_training(aug_json, aug_dir, n_img)
        else:
            self._launch_training(
                self._pending_train_config["ann_path"],
                self._pending_train_config["images_dir"],
                n_img,
            )

    def _launch_training(self, coco_json: str, images_dir: str,
                          n_train_images: int = 0):
        combo_text = self.combo_device.currentText()
        if combo_text.startswith("Auto"):
            device_choice = "auto"
        elif combo_text == "CPU":
            device_choice = "cpu"
        elif combo_text.startswith("CUDA"):
            device_choice = "cuda"
        elif combo_text.startswith("MPS"):
            device_choice = "mps"
        else:
            device_choice = "auto"

        arch_text = self.combo_architecture.currentText()
        is_yolo = arch_text.startswith("YOLO")

        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if is_yolo:
            arch_lower = arch_text.lower()
            if "large" in arch_lower:
                model_variant = "yolo11l-seg"
            elif "medium" in arch_lower:
                model_variant = "yolo11m-seg"
            elif "small" in arch_lower:
                model_variant = "yolo11s-seg"
            else:
                model_variant = "yolo11n-seg"
            optimizer = self.combo_optimizer.currentText()
            run_name = f"{timestamp}_{model_variant}_n={n_train_images}"

            # Map augmentation config to Ultralytics online params
            aug_fliplr = 0.0
            aug_flipud = 0.0
            aug_degrees = 0.0
            aug_scale = 0.0
            aug_hsv_v = 0.0
            aug_hsv_s = 0.0
            if self.chk_augment.isChecked():
                rot_idx = self.combo_aug_rotation.currentIndex()
                if rot_idx == 1:
                    aug_fliplr = 0.5
                    aug_degrees = 15.0
                elif rot_idx == 2:
                    aug_fliplr = 0.5
                    aug_flipud = 0.5
                    aug_degrees = 180.0
                if self.chk_aug_scale.isChecked():
                    s_lo = self.spin_aug_scale_min.value()
                    s_hi = self.spin_aug_scale_max.value()
                    aug_scale = max(1.0 - s_lo, s_hi - 1.0)
                if self.chk_aug_brightness.isChecked():
                    b_pct = max(abs(self.spin_aug_bright_min.value()),
                                abs(self.spin_aug_bright_max.value()))
                    aug_hsv_v = b_pct / 100.0
                if self.chk_aug_contrast.isChecked():
                    c_pct = max(abs(self.spin_aug_contrast_min.value()),
                                abs(self.spin_aug_contrast_max.value()))
                    aug_hsv_s = c_pct / 100.0

            config_dict = {
                "coco_json_path": coco_json,
                "images_dir": images_dir,
                "output_dir": os.path.join(self._project_dir, "models"),
                "run_name": run_name,
                "num_iterations": self.spin_iterations.value(),
                "learning_rate": self.spin_lr.value(),
                "batch_size": self.spin_batch.value(),
                "val_fraction": self.spin_val_frac.value(),
                "device": device_choice,
                "model_variant": model_variant,
                "imgsz": self._imgsz_override or 640,
                # Mosaic and copy-paste on by default: with few labeled frames
                # they made the difference (8x8 zone model, 2026-10-15).
                "aug_mosaic": (1.0 if self._mosaic_override is None
                               else self._mosaic_override),
                "aug_copy_paste": (0.3 if self._copy_paste_override is None
                                   else self._copy_paste_override),
                "early_stop_patience": self.spin_patience.value(),
                "freeze_backbone": self.chk_freeze_backbone.isChecked(),
                "optimizer": optimizer,
                "aug_fliplr": aug_fliplr,
                "aug_flipud": aug_flipud,
                "aug_degrees": aug_degrees,
                "aug_scale": aug_scale,
                "aug_hsv_v": aug_hsv_v,
                "aug_hsv_s": aug_hsv_s,
                # The project's ROI travels with the model (mtt_roi).
                "roi": self._project_config.get("roi") or None,
                # So does its per-camera flat-field (mtt_flatfield).
                "flatfield": self._project_config.get("flatfield") or None,
                "_architecture": "yolo",
            }
        else:
            backbone_text = self.combo_backbone.currentText()
            if "Small" in backbone_text:
                backbone = "mobilenet_v3_small"
            elif "Large" in backbone_text:
                backbone = "mobilenet_v3_large"
            else:
                backbone = "resnet50"
            optimizer = "adamw" if self.combo_optimizer.currentText() == "AdamW" else "sgd"
            run_name = f"{timestamp}_maskrcnn_n={n_train_images}"

            config_dict = {
                "coco_json_path": coco_json,
                "images_dir": images_dir,
                "output_dir": os.path.join(self._project_dir, "models"),
                "run_name": run_name,
                "num_iterations": self.spin_iterations.value(),
                "learning_rate": self.spin_lr.value(),
                "batch_size": self.spin_batch.value(),
                "val_fraction": self.spin_val_frac.value(),
                "min_size": self.spin_min_size.value(),
                "device": device_choice,
                "backbone": backbone,
                "freeze_backbone": self.chk_freeze_backbone.isChecked(),
                "optimizer": optimizer,
                "early_stop_patience": self.spin_patience.value(),
                "_architecture": "maskrcnn",
            }

        self.btn_train.setEnabled(False)
        total = self.spin_iterations.value()
        self.train_progress.setMaximum(total)
        self.train_progress.setValue(0)
        self.train_progress.setVisible(True)
        self.btn_pause.setVisible(True)
        self.btn_pause.setText("Pause")
        self.btn_stop.setVisible(True)
        self.lbl_train_status.setText("Starting training...")

        # Reset embedded loss plot and log for new run
        self._loss_plot.reset(total)
        self._seg_log_text.clear()

        arch = config_dict.get("_architecture", "?")
        variant = config_dict.get("model_variant", config_dict.get("backbone", "?"))

        import platform as _plat
        self._seg_log_text.append(
            f"[System] Python {_plat.python_version()}  |  "
            f"OS: {_plat.system()} {_plat.release()}"
        )
        try:
            import torch as _torch
            self._seg_log_text.append(f"[System] PyTorch {_torch.__version__}")
            if _torch.cuda.is_available():
                gpu = _torch.cuda.get_device_name(0)
                mem = _torch.cuda.get_device_properties(0).total_memory / 1024**3
                self._seg_log_text.append(
                    f"[System] GPU: {gpu} ({mem:.1f} GB)  |  "
                    f"CUDA: {_torch.version.cuda or 'N/A'}"
                )
            elif hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
                self._seg_log_text.append("[System] Apple MPS available")
            else:
                self._seg_log_text.append("[System] No GPU detected — training on CPU")
        except ImportError:
            pass
        try:
            import ultralytics as _ul
            self._seg_log_text.append(f"[System] Ultralytics {_ul.__version__}")
        except Exception:
            pass

        # Resolve actual training device for display
        requested_device = config_dict.get("device", "auto")
        actual_device = requested_device
        try:
            import torch as _torch
            if requested_device == "auto":
                if _torch.cuda.is_available():
                    actual_device = "cuda"
                elif hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
                    actual_device = "mps"
                else:
                    actual_device = "cpu"
        except ImportError:
            pass

        self._seg_log_text.append("")
        self._seg_log_text.append(f"[Segmentation] Architecture: {arch} ({variant})")
        self._seg_log_text.append(
            f"[Segmentation] epochs={total}, lr={config_dict.get('learning_rate', 0):.4f}, "
            f"batch={config_dict.get('batch_size', 0)}, "
            f"device={actual_device}, "
            f"val_split={config_dict.get('val_fraction', 0)}"
        )
        self._seg_log_text.append(
            f"[Segmentation] freeze_backbone={config_dict.get('freeze_backbone', False)}, "
            f"optimizer={config_dict.get('optimizer', '?')}, "
            f"patience={config_dict.get('early_stop_patience', '?')}"
        )
        self._seg_log_text.append(
            f"[Segmentation] Training images: {n_train_images} (approved)"
        )

        # Log augmentation settings
        if arch == "yolo":
            aug_parts = []
            if config_dict.get("aug_fliplr", 0) > 0:
                aug_parts.append(f"fliplr={config_dict['aug_fliplr']}")
            if config_dict.get("aug_flipud", 0) > 0:
                aug_parts.append(f"flipud={config_dict['aug_flipud']}")
            if config_dict.get("aug_degrees", 0) > 0:
                aug_parts.append(f"degrees=±{config_dict['aug_degrees']:.0f}°")
            if config_dict.get("aug_scale", 0) > 0:
                aug_parts.append(f"scale=±{config_dict['aug_scale']:.2f}")
            if config_dict.get("aug_hsv_v", 0) > 0:
                aug_parts.append(f"hsv_v={config_dict['aug_hsv_v']:.1f}")
            if config_dict.get("aug_hsv_s", 0) > 0:
                aug_parts.append(f"hsv_s={config_dict['aug_hsv_s']:.1f}")
            if aug_parts:
                self._seg_log_text.append(
                    f"[Segmentation] Online augmentation: {', '.join(aug_parts)}"
                )
            else:
                self._seg_log_text.append("[Segmentation] Augmentation: disabled")
            from .mtt_roi import ROI
            roi = ROI.from_dict(config_dict.get("roi"))
            self._seg_log_text.append(
                f"[Segmentation] ROI: {roi.describe() if roi is not None else 'none (whole frames)'}")

        self._seg_log_text.append("")

        self._train_worker = TrainWorker(config_dict)
        self._train_worker.progress.connect(self._on_train_progress)
        self._train_worker.finished.connect(self._on_train_finished)
        self._train_worker.error.connect(self._on_train_error)
        self._train_worker.start()

        self._seg_preview_panel.clear()
        title = "Segmentation Training"
        if self._project_dir:
            title += f" — {os.path.basename(self._project_dir)}"
        self._seg_train_window.setWindowTitle(title)
        self._show_seg_train_window()
        self.btn_show_train_window.setEnabled(True)

    def _show_seg_train_window(self):
        self._seg_train_window.show()
        self._seg_train_window.raise_()
        self._seg_train_window.activateWindow()

    def _toggle_pause(self):
        if not hasattr(self, "_train_worker") or not self._train_worker.isRunning():
            return
        if self._train_worker._pause_flag:
            self._train_worker.request_resume()
            self.btn_pause.setText("Pause")
            self.btn_pause.setStyleSheet(
                "QPushButton { background-color: #f57c00; color: white; font-weight: bold; }"
                "QPushButton:hover { background-color: #fb8c00; }"
            )
            self.lbl_train_status.setText("Resumed training...")
        else:
            self._train_worker.request_pause()
            self.btn_pause.setText("Resume")
            self.btn_pause.setStyleSheet(
                "QPushButton { background-color: #2e7d32; color: white; font-weight: bold; }"
                "QPushButton:hover { background-color: #43a047; }"
            )
            self.lbl_train_status.setText("Training paused")

    def _run_active(self) -> bool:
        """A training run or its post-training inference is still going."""
        return any(getattr(self, w, None) is not None and getattr(self, w).isRunning()
                   for w in ("_train_worker", "_post_infer_worker"))

    def _window_only_may_close(self) -> bool:
        """Closing the only window (--training-window-only): fine once the run is
        over; mid-run, only after the user agrees to stop it (Mask Tracker then
        quits once the run has wound down and saved)."""
        if not self._run_active():
            return True
        ans = QMessageBox.question(
            self._seg_train_window, "Training in progress",
            "Training is still running.\nStop it and close Mask Tracker?",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if ans != QMessageBox.Yes:
            return False
        self._quit_when_idle = True
        self._stop_training()
        w = getattr(self, "_post_infer_worker", None)
        if w is not None and w.isRunning():
            w.request_stop()
        return False            # stays open until the run has stopped, then quits

    def _quit_if_asked(self, run_over: bool = True) -> bool:
        """After a run: quit if the user stopped it to close the window, or, with
        --training-window-only, once the whole run (training and any post-training
        inference) is over: the model, training_log.csv and training_summary.json
        are already in the run folder. An error keeps the window up (not called)."""
        if getattr(self, "_quit_when_idle", False) or (run_over and getattr(self, "_window_only", False)):
            QTimer.singleShot(0, QApplication.instance().quit)
            return True
        return False

    def _stop_training(self):
        if hasattr(self, "_train_worker") and self._train_worker.isRunning():
            self._train_worker.request_stop()
            self.lbl_train_status.setText("Stopping training...")

    def _on_train_progress(self, iteration: int, total: int, metrics: dict):
        if metrics.get("status") == "epoch_preview":
            self._seg_preview_panel.add_page(
                metrics.get("epoch", iteration), metrics.get("val_dice"), metrics["tiles"])
            return
        self.train_progress.setValue(iteration)
        loss = metrics.get("loss", 0.0)
        self.lbl_train_status.setText(f"Iteration {iteration}/{total}  —  loss: {loss:.4f}")
        self._loss_plot.add_point(iteration, loss, metrics)

        lr = metrics.get("lr", 0)
        best = metrics.get("best_loss", 0)
        parts = [f"Epoch {iteration}/{total}",
                 f"loss={loss:.4f}",
                 f"best={best:.4f}",
                 f"lr={lr:.6f}"]
        for key in ("box_loss", "seg_loss", "cls_loss", "dfl_loss"):
            if key in metrics:
                parts.append(f"{key}={metrics[key]:.4f}")
        for key in ("mAP50(M)", "mAP50(B)", "mAP50-95(M)", "mAP50-95(B)"):
            if key in metrics:
                parts.append(f"{key}={metrics[key]:.4f}")
        if "epoch_time" in metrics:
            parts.append(f"{metrics['epoch_time']:.1f}s/epoch")
        self._seg_log_text.append("  ".join(parts))

    def _dismiss_training_viz(self):
        """The training graph lives in its own window now; the main window's
        preview stays up throughout, so there is nothing to swap back."""

    def _on_train_finished(self, summary: dict):
        self.btn_pause.setVisible(False)
        self.btn_stop.setVisible(False)

        model_path = summary.get("model_path", "")
        run_dir = summary.get("run_dir", "")
        early = summary.get("early_stopped", False)
        iters = summary.get("iterations_completed", "?")
        best = summary.get("best_loss")
        best_str = f"{best:.4f}" if best is not None else "N/A"
        stopped_by_user = hasattr(self, "_train_worker") and self._train_worker._stop_flag

        if stopped_by_user and not early:
            status = f"Training stopped by user at iteration {iters}. Best loss: {best_str}"
        elif early:
            status = f"Training stopped early (plateau) at iteration {iters}. Best loss: {best_str}"
        else:
            status = f"Training complete ({iters} iterations). Best loss: {best_str}"

        self._seg_log_text.append("")
        self._seg_log_text.append(f"[Segmentation] {status}")
        self._seg_log_text.append(f"[Segmentation] Model saved to: {run_dir}")

        # Store summary for the combined dialog after inference
        self._last_train_summary = {
            "status": status,
            "run_dir": run_dir,
            "model_path": model_path,
            "early": early,
            "stopped_by_user": stopped_by_user,
            "iters": iters,
            "best_str": best_str,
        }

        post_infer = bool(self.chk_post_infer.isChecked() and run_dir)
        if self._quit_if_asked(run_over=not post_infer):
            return
        # Trigger post-training inference if enabled, otherwise show dialog now
        if post_infer:
            self.lbl_train_status.setText("Training done — running inference on unlabeled frames...")
            self._seg_log_text.append("")
            self._run_post_train_inference(run_dir)
        else:
            self.train_progress.setVisible(False)
            self.btn_train.setEnabled(True)
            self.lbl_train_status.setText(status)
            self.status_bar.showMessage(f"Training complete: {model_path}")
            self._show_train_complete_dialog()

    def _predict_queue_with_model(self, model_dir: Optional[str] = None):
        """Predict the unreviewed queue frames with a trained model (File menu,
        or --predict): the post-training inference, for any model."""
        if model_dir is None:
            start = os.path.join(self._project_dir, "models") if self._project_dir else ""
            model_dir = QFileDialog.getExistingDirectory(self, "Model folder", start)
            if not model_dir:
                return
        if not any(os.path.exists(os.path.join(model_dir, n))
                   for n in ("weights_best.pt", "weights.pt", "model_final.pth")):
            QMessageBox.warning(self, "No model", f"No trained weights in\n{model_dir}")
            return
        self.lbl_train_status.setText(f"Predicting with {os.path.basename(model_dir)}…")
        self._run_post_train_inference(model_dir)

    def _run_post_train_inference(self, model_dir: str):
        """Run the trained model on unlabeled extracted frames."""
        if not self._extracted_frames:
            self.lbl_train_status.setText("No extracted frames for post-training inference.")
            return

        # Frames not yet reviewed (no accepted mask, not marked empty); their
        # earlier predictions are replaced.
        from .mtt_predict import clear_predictions, unreviewed_frames
        paths = {os.path.basename(fp): fp for _, _, fp in self._extracted_frames}
        todo = unreviewed_frames(self._coco, list(paths))
        unlabeled_paths = [paths[n] for n in todo]

        if not unlabeled_paths:
            self.lbl_train_status.setText(
                "All frames already have annotations — no inference needed."
            )
            return
        clear_predictions(self._coco, todo)

        max_det = self.spin_post_infer_max.value() or 100

        self.btn_train.setEnabled(False)
        self.train_progress.setMaximum(len(unlabeled_paths))
        self.train_progress.setValue(0)
        self.train_progress.setVisible(True)
        confidence = self.spin_post_infer_conf.value()
        self.lbl_train_status.setText(
            f"Running inference on {len(unlabeled_paths)} unlabeled frames..."
        )
        self._seg_log_text.append(
            f"[Inference] {len(unlabeled_paths)} unlabeled frames, "
            f"confidence>={confidence:.2f}, max_det={max_det}"
        )

        self._post_infer_n_unlabeled = len(unlabeled_paths)
        self._post_infer_worker = PostTrainInferenceWorker(
            model_dir=model_dir,
            frame_paths=unlabeled_paths,
            max_det=max_det,
            confidence=confidence,
        )
        self._post_infer_worker.progress.connect(self._on_post_infer_progress)
        self._post_infer_worker.frame_result.connect(self._on_post_infer_frame)
        self._post_infer_worker.finished.connect(self._on_post_infer_finished)
        self._post_infer_worker.error.connect(self._on_post_infer_error)
        self._post_infer_worker.start()

    def _on_post_infer_progress(self, current: int, total: int):
        self.train_progress.setValue(current)
        self.lbl_train_status.setText(
            f"Auto-inferring frame {current}/{total}..."
        )

    def _on_post_infer_frame(self, filename: str, detections: list):
        """Add inferred annotations for a single frame."""
        frame_path = None
        for _, _, fp in self._extracted_frames:
            if os.path.basename(fp) == filename:
                frame_path = fp
                break
        if frame_path is None:
            return

        img = cv2.imread(frame_path)
        if img is None:
            return
        h, w = img.shape[:2]
        from .mtt_predict import add_predictions
        self._frame_confidence[filename] = add_predictions(self._coco, filename, w, h, detections)

    def _on_post_infer_finished(self, count: int):
        self.train_progress.setVisible(False)
        self.btn_train.setEnabled(True)

        # Count how many of the unlabeled frames got inferred annotations
        n_inferred_frames = 0
        for _, _, fp in self._extracted_frames:
            fn = os.path.basename(fp)
            if fn in self._coco._image_id_map:
                img_id = self._coco._image_id_map[fn]
                for ann in self._coco.get_annotations_for_image(img_id):
                    if ann.get("inferred", False):
                        n_inferred_frames += 1
                        break

        available = getattr(self, "_post_infer_n_unlabeled", len(self._extracted_frames))
        infer_status = (
            f"Post-training inference: {count} masks inferred "
            f"across {n_inferred_frames}/{available} frames"
        )
        self.lbl_train_status.setText(f"{infer_status}. Review inferred masks.")
        self._update_review_label()

        # Log inference results
        self._seg_log_text.append(f"[Inference] {infer_status}")
        if count == 0:
            self._seg_log_text.append(
                "[Inference] No detections — model may need more training data "
                "or a lower confidence threshold."
            )

        self._refresh_frame_list()
        if self.current_frame_idx >= 0:
            _, _, path = self._extracted_frames[self.current_frame_idx]
            self._load_frame_annotations(path)

        model_path = getattr(self, "_last_train_summary", {}).get("model_path", "")
        self.status_bar.showMessage(f"Training + inference complete: {model_path}")
        if self._quit_if_asked():
            return
        self._show_train_complete_dialog(infer_status)

    def _on_post_infer_error(self, msg: str):
        self.train_progress.setVisible(False)
        self.btn_train.setEnabled(True)
        self.lbl_train_status.setText(f"Post-inference error: {msg}")
        self._seg_log_text.append(f"[Inference] ERROR: {msg}")
        self._show_train_complete_dialog(f"Post-inference error: {msg}")

    def _show_train_complete_dialog(self, infer_info: str = None):
        s = getattr(self, "_last_train_summary", {})
        run_dir = s.get("run_dir", "")
        iters = s.get("iters", "?")
        best_str = s.get("best_str", "N/A")

        if s.get("stopped_by_user"):
            title = "Training Stopped"
        elif s.get("early"):
            title = "Training Complete (Early Stop)"
        else:
            title = "Training Complete"

        lines = [s.get("status", "Training finished.")]
        if infer_info:
            lines.append("")
            lines.append(infer_info)
        lines.append("")
        lines.append(f"Model saved to:\n{run_dir}")

        if getattr(self, "_window_only", False):
            # No pop-up over the only window: the summary goes in its log and title.
            self._seg_log_text.append("")
            self._seg_log_text.append(f"[{title}] " + " ".join(l for l in lines if l))
            self._seg_train_window.setWindowTitle(
                f"{self._seg_train_window.windowTitle()} \u2014 {title.lower()}")
            return
        QMessageBox.information(self, title, "\n".join(lines))

    def _on_train_error(self, msg: str):
        self.train_progress.setVisible(False)
        self.btn_train.setEnabled(True)
        self.btn_pause.setVisible(False)
        self.btn_stop.setVisible(False)
        self._dismiss_training_viz()
        self.lbl_train_status.setText(f"Error: {msg}")
        QMessageBox.critical(self._seg_train_window if getattr(self, "_window_only", False) else self,
                             "Training Error", msg)

    def _show_training_samples(self, model_dir: str):
        """Run the trained model on a few random frames and show predictions."""
        if not self._extracted_frames:
            return

        # Pick up to 4 random frames
        sample_paths = []
        indices = list(range(len(self._extracted_frames)))
        random.shuffle(indices)
        for i in indices[:4]:
            _, _, fp = self._extracted_frames[i]
            sample_paths.append(fp)

        if not sample_paths:
            return

        try:
            import json as _json
            config_path = os.path.join(model_dir, "training_config.json")
            arch = "maskrcnn"
            if os.path.exists(config_path):
                with open(config_path) as f:
                    cfg = _json.load(f)
                arch = cfg.get("architecture", "maskrcnn")

            if arch == "yolov11-seg":
                from .yolo_inference import YOLOInference
                engine = YOLOInference(model_dir, device="auto", use_masks=True)
            else:
                from .mask_tracker_inference import MaskRCNNInference
                engine = MaskRCNNInference(model_dir, device="auto")
            engine.load_model()
            from .mtt_roi import frame_source, frame_sources
            pdir = getattr(self, "_project_dir", None)
            srcs = frame_sources(pdir) if pdir and hasattr(engine, "use_source") else {}

            annotated_images = []
            labels = []
            for fp in sample_paths:
                img = cv2.imread(fp)
                if img is None:
                    continue
                if srcs:        # its camera's flat-field / trial's ROI
                    engine.use_source(frame_source(fp, srcs) or "")
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                result = engine.predict(img_rgb, confidence_threshold=0.3)

                # Draw detections on image
                overlay = img_rgb.copy()
                n = len(result.get("scores", []))
                for j in range(n):
                    score = float(result["scores"][j])
                    box = result["boxes"][j]
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    color = (41, 121, 255)  # blue

                    # Draw mask contour if available
                    if result.get("masks") is not None and j < len(result["masks"]):
                        mask_u8 = result["masks"][j].astype(np.uint8) * 255
                        contours, _ = cv2.findContours(
                            mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                        )
                        cv2.drawContours(overlay, contours, -1, color, 2)
                    else:
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

                    # Score label
                    cv2.putText(
                        overlay, f"{score:.2f}", (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    )

                annotated_images.append(overlay)
                labels.append(
                    f"{os.path.basename(fp)} — {n} det"
                )

            if annotated_images:
                self._training_sample_preview.set_images(annotated_images, labels)

        except Exception as e:
            print(f"[MTT] Sample preview error: {e}")

    # ==================================================================
    # Classifier
    # ==================================================================
    def _refresh_classifier_models(self):
        self.combo_cls_model.clear()
        self._cls_model_dirs = []
        if not self._project_dir:
            self.lbl_cls_model_info.setText("No project open")
            return
        models_dir = os.path.join(self._project_dir, "models")
        if not os.path.isdir(models_dir):
            self.lbl_cls_model_info.setText("No models found")
            return
        for entry in sorted(os.listdir(models_dir)):
            entry_path = os.path.join(models_dir, entry)
            config_path = os.path.join(entry_path, "training_config.json")
            if os.path.isdir(entry_path) and os.path.exists(config_path):
                self._cls_model_dirs.append(entry_path)
                label = entry
                try:
                    with open(config_path) as f:
                        cfg = json.load(f)
                    arch = cfg.get("architecture", "maskrcnn")
                    cats = cfg.get("categories", {})
                    cat_str = ", ".join(cats.values()) if cats else "unknown"
                    label = f"{entry}  [{arch}: {cat_str}]"
                except Exception:
                    pass
                self.combo_cls_model.addItem(label)
        if not self._cls_model_dirs:
            self.lbl_cls_model_info.setText("No trained models found — train one first")
        else:
            last_idx = len(self._cls_model_dirs) - 1
            self.combo_cls_model.setCurrentIndex(last_idx)
            self.lbl_cls_model_info.setText(
                f"{len(self._cls_model_dirs)} model(s) — using latest"
            )
        self._update_classifier_state()

    def _update_classifier_state(self):
        has_model = len(getattr(self, "_cls_model_dirs", [])) > 0
        has_video = getattr(self, "_cls_video_cap", None) is not None
        self.btn_batch_extract.setEnabled(has_model and has_video)
        self.btn_train_classifier.setEnabled(False)

    def _show_behavior_categories_popup(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Edit Behavior Categories")
        dlg.setMinimumWidth(320)
        dlg.setStyleSheet(
            "QDialog { background-color: #2b2b2b; color: #cccccc; }"
            "QListWidget { background-color: #1e1e1e; border: 1px solid #444; color: #cccccc; }"
            "QListWidget::item:selected { background-color: #7b1fa2; color: white; }"
            "QLineEdit { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 4px; color: #cccccc; }"
            "QPushButton { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 5px 10px; color: #cccccc; }"
            "QPushButton:hover { background-color: #4a4a4a; }"
        )
        layout = QVBoxLayout(dlg)

        info = QLabel(
            "Define behaviors to classify. Right-click a mask\n"
            "in the preview to assign a behavior."
        )
        info.setStyleSheet("color: #888888; font-size: 9px;")
        info.setWordWrap(True)
        layout.addWidget(info)

        # Preset loadouts
        preset_row = QHBoxLayout()
        lbl_preset = QLabel("Presets:")
        lbl_preset.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        preset_row.addWidget(lbl_preset)
        combo_preset = QComboBox()
        combo_preset.addItems(list(BEHAVIOR_PRESETS.keys()))
        combo_preset.setStyleSheet(
            "QComboBox { background-color: #3c3c3c; border: 1px solid #555; "
            "border-radius: 3px; padding: 3px; color: #cccccc; }"
        )
        combo_preset.setToolTip(
            "Load a preset set of behavior categories.\n"
            "This will replace any existing categories."
        )
        preset_row.addWidget(combo_preset, 1)
        btn_load_preset = QPushButton("Load")
        btn_load_preset.setToolTip("Replace current categories with the selected preset.")
        preset_row.addWidget(btn_load_preset)
        layout.addLayout(preset_row)

        cat_list = QListWidget()
        for i in range(self.list_cls_categories.count()):
            src = self.list_cls_categories.item(i)
            item = QListWidgetItem(src.text())
            item.setForeground(src.foreground())
            item.setData(Qt.UserRole, src.data(Qt.UserRole))
            cat_list.addItem(item)
        layout.addWidget(cat_list)

        add_row = QHBoxLayout()
        txt_new = QLineEdit()
        txt_new.setPlaceholderText("New behavior name...")
        add_row.addWidget(txt_new, 1)
        btn_add = QPushButton("Add")
        add_row.addWidget(btn_add)
        layout.addLayout(add_row)

        colors = list(BEHAVIOR_COLORS)

        def _add():
            name = txt_new.text().strip()
            if not name:
                return
            for j in range(cat_list.count()):
                if cat_list.item(j).data(Qt.UserRole)["name"] == name:
                    return
            color = colors[cat_list.count() % len(colors)]
            item = QListWidgetItem(f"● {name}")
            item.setForeground(QColor(color))
            item.setData(Qt.UserRole, {"name": name, "color": color})
            cat_list.addItem(item)
            txt_new.clear()

        btn_add.clicked.connect(_add)
        txt_new.returnPressed.connect(_add)

        def _load_preset():
            preset_name = combo_preset.currentText()
            behaviors = BEHAVIOR_PRESETS.get(preset_name, [])
            if not behaviors:
                return
            if cat_list.count() > 0:
                reply = QMessageBox.question(
                    dlg, "Replace Categories?",
                    f"Replace current categories with '{preset_name}' preset?\n\n"
                    f"Behaviors: {', '.join(behaviors)}",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
                )
                if reply != QMessageBox.Yes:
                    return
            cat_list.clear()
            for i, name in enumerate(behaviors):
                color = colors[i % len(colors)]
                item = QListWidgetItem(f"● {name}")
                item.setForeground(QColor(color))
                item.setData(Qt.UserRole, {"name": name, "color": color})
                cat_list.addItem(item)

        btn_load_preset.clicked.connect(_load_preset)

        btn_row = QHBoxLayout()
        btn_edit = QPushButton("Edit")
        btn_remove = QPushButton("Remove")
        btn_row.addWidget(btn_edit)
        btn_row.addWidget(btn_remove)
        layout.addLayout(btn_row)

        def _edit():
            item = cat_list.currentItem()
            if not item:
                return
            data = item.data(Qt.UserRole)
            name, ok = QInputDialog.getText(
                dlg, "Edit Category", "Behavior name:", text=data["name"]
            )
            if ok and name.strip():
                data["name"] = name.strip()
                item.setText(f"● {name.strip()}")
                item.setData(Qt.UserRole, data)

        def _remove():
            row = cat_list.currentRow()
            if row >= 0:
                cat_list.takeItem(row)

        btn_edit.clicked.connect(_edit)
        btn_remove.clicked.connect(_remove)

        btn_done = QPushButton("Done")
        btn_done.setStyleSheet(
            "QPushButton { background-color: #7b1fa2; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #9c27b0; }"
        )
        btn_done.clicked.connect(dlg.accept)
        layout.addWidget(btn_done)

        if dlg.exec_() == QDialog.Accepted:
            new_names = set()
            for i in range(cat_list.count()):
                d = cat_list.item(i).data(Qt.UserRole)
                if d:
                    new_names.add(d["name"])

            if not self._check_and_reset_clips_for_removed_behaviors(new_names):
                return

            self.list_cls_categories.clear()
            for i in range(cat_list.count()):
                src = cat_list.item(i)
                item = QListWidgetItem(src.text())
                item.setForeground(src.foreground())
                item.setData(Qt.UserRole, src.data(Qt.UserRole))
                self.list_cls_categories.addItem(item)

    def _add_behavior_category(self):
        name, ok = QInputDialog.getText(
            self, "Add Behavior Category",
            "Behavior name (e.g. grooming, rearing, locomotion):"
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        colors = list(BEHAVIOR_COLORS)
        color = colors[self.list_cls_categories.count() % len(colors)]
        item = QListWidgetItem(f"● {name}")
        item.setForeground(QColor(color))
        item.setData(Qt.UserRole, {"name": name, "color": color})
        self.list_cls_categories.addItem(item)

    def _edit_behavior_category(self):
        item = self.list_cls_categories.currentItem()
        if not item:
            return
        data = item.data(Qt.UserRole)
        name, ok = QInputDialog.getText(
            self, "Edit Category", "Behavior name:", text=data["name"]
        )
        if not ok or not name.strip():
            return
        data["name"] = name.strip()
        item.setText(f"● {name.strip()}")
        item.setData(Qt.UserRole, data)

    def _remove_behavior_category(self):
        row = self.list_cls_categories.currentRow()
        if row >= 0:
            self.list_cls_categories.takeItem(row)

    def _add_classifier_videos(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Videos for Annotation", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm)"
        )
        for f in files:
            if not any(
                self.list_cls_videos.item(i).data(Qt.UserRole) == f
                for i in range(self.list_cls_videos.count())
            ):
                item = QListWidgetItem(os.path.basename(f))
                item.setData(Qt.UserRole, f)
                self.list_cls_videos.addItem(item)
        if files:
            self.list_cls_videos.setCurrentRow(self.list_cls_videos.count() - 1)

    def _clear_classifier_videos(self):
        self.list_cls_videos.clear()
        self._release_cls_video()
        self.preview.clear()
        self.preview.update()
        self._update_classifier_state()

    def _release_cls_video(self):
        if self._cls_video_cap is not None:
            self._cls_video_cap.release()
            self._cls_video_cap = None
        self._cls_video_path = None
        self._cls_total_frames = 0
        self._cls_frame_idx = 0
        self._cls_clip_masks = {}

    def _dismiss_cls_training_viz(self):
        if self._cls_training_viz_panel.isVisible():
            self._cls_training_viz_panel.setVisible(False)
            self.preview.setVisible(True)
            self._info_row.setVisible(True)
            self._cls_nav_bar.setVisible(True)
            self._btn_toggle_training.setText("Show Training Graph")
            self._btn_toggle_training.setVisible(True)

    def _toggle_cls_training_viz(self):
        showing_graph = self._cls_training_viz_panel.isVisible()
        if showing_graph:
            self._cls_training_viz_panel.setVisible(False)
            self.preview.setVisible(True)
            self._info_row.setVisible(True)
            self._cls_nav_bar.setVisible(True)
            self._btn_toggle_training.setText("Show Training Graph")
            self._lbl_preview_title.setText("Clip Preview — Right-click mask to label")
        else:
            self.preview.setVisible(False)
            self._info_row.setVisible(False)
            self._cls_nav_bar.setVisible(False)
            self._cls_training_viz_panel.setVisible(True)
            self._btn_toggle_training.setText("Show Clip Preview")
            cls_active = (
                hasattr(self, "_cls_train_worker")
                and self._cls_train_worker is not None
                and self._cls_train_worker.isRunning()
            )
            self._lbl_preview_title.setText(
                "Training Preview" if cls_active else "Training Complete"
            )

    def _on_cls_video_selected(self, current, previous):
        if current is None:
            return
        video_path = current.data(Qt.UserRole)
        if not video_path or not os.path.exists(video_path):
            return

        self._dismiss_cls_training_viz()

        # Deselect clip queue — video and queue are mutually exclusive
        self._exit_queue_mode()
        self.list_clip_queue.blockSignals(True)
        self.list_clip_queue.clearSelection()
        self.list_clip_queue.setCurrentItem(None)
        self.list_clip_queue.blockSignals(False)

        if video_path == self._cls_video_path:
            return

        self._release_cls_video()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.lbl_classifier_info.setText(f"Cannot open: {os.path.basename(video_path)}")
            return

        self._cls_video_cap = cap
        self._cls_video_path = video_path
        self._cls_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._cls_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._cls_frame_idx = 0

        self._cls_frame_slider.blockSignals(True)
        self._cls_frame_slider.setMaximum(max(self._cls_total_frames - 1, 0))
        self._cls_frame_slider.setValue(0)
        self._cls_frame_slider.blockSignals(False)

        self._show_cls_frame(0)
        self._update_classifier_state()
        self.setFocus()

    def _show_cls_frame(self, frame_idx: int):
        if self._cls_video_cap is None:
            return
        if self.preview.annotations:
            self.preview.annotations.clear()
        self._lbl_preview_title.setText("Video Preview")
        frame_idx = max(0, min(frame_idx, self._cls_total_frames - 1))
        self._cls_video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self._cls_video_cap.read()
        if not ret:
            return

        self._cls_frame_idx = frame_idx
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Overlay extracted clip masks if we have them
        if self._cls_clip_masks and self._cls_clip_start <= frame_idx:
            clip_offset = frame_idx - self._cls_clip_start
            frame_rgb = self._overlay_clip_masks(frame_rgb, clip_offset)

        self.preview.set_frame(frame_rgb)

        w = int(self._cls_video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cls_video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        t = frame_idx / self._cls_fps if self._cls_fps > 0 else 0
        vname = os.path.basename(self._cls_video_path or "")

        self.lbl_classifier_info.setText(
            f"{vname}  —  {w}x{h}  frame {frame_idx}/{self._cls_total_frames}  "
            f"({t:.1f}s)  [Left/Right: navigate, E: extract clip]"
        )
        self.lbl_cls_frame_num.setText(
            f"{frame_idx} / {self._cls_total_frames}"
        )

        self._cls_frame_slider.blockSignals(True)
        self._cls_frame_slider.setValue(frame_idx)
        self._cls_frame_slider.blockSignals(False)

    def _overlay_clip_masks(self, frame_rgb: np.ndarray, clip_offset: int) -> np.ndarray:
        overlay = frame_rgb.copy()
        colors = [
            (233, 57, 53), (67, 160, 71), (30, 136, 229),
            (251, 140, 0), (142, 36, 170), (0, 172, 193),
        ]
        for i, (obj_id, frames_data) in enumerate(self._cls_clip_masks.items()):
            if clip_offset >= len(frames_data):
                continue
            det = frames_data[clip_offset]
            if det is None:
                continue
            mask = det.get("mask")
            if mask is None:
                continue

            color = colors[i % len(colors)]
            mask_u8 = mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(
                mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(overlay, contours, -1, color, 2, cv2.LINE_AA)

            bbox = det["bbox"]
            x1, y1 = int(bbox[0]), int(bbox[1])

            # Build label: "ClassName: obj_id" (e.g. "Vole: 1")
            cat_label = det.get("label")
            cats = getattr(self, "_cls_mask_categories", {})
            if cat_label is not None and cats:
                class_name = cats.get(cat_label, f"class{cat_label}")
            elif cats:
                # Disk-loaded masks lack a label field; use first category
                class_name = next(iter(cats.values()))
            else:
                class_name = None
            if class_name:
                label_text = f"{class_name.capitalize()}: {obj_id}"
            else:
                label_text = f"ID {obj_id}"
            clip_idx = getattr(self, "_cls_playback_clip_idx", -1)
            if 0 <= clip_idx < len(self._batch_clips):
                obj_info = self._batch_clips[clip_idx].get("objects", {}).get(str(obj_id), {})
                beh = obj_info.get("behavior")
                if beh:
                    label_text += f": {beh}"

            text_org = (x1, max(y1 - 5, 12))
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
            tx, ty = text_org
            cv2.rectangle(
                overlay,
                (tx - 1, ty - th - 2),
                (tx + tw + 1, ty + baseline + 1),
                (0, 0, 0), cv2.FILLED,
            )
            cv2.putText(
                overlay, label_text, text_org,
                font, font_scale, color, thickness, cv2.LINE_AA,
            )
        return overlay

    def _on_cls_slider_pressed(self):
        self._stop_clip_playback()

    def _on_cls_slider_changed(self, value: int):
        self._stop_clip_playback()
        if self._cls_in_queue_mode:
            self._cls_playback_offset = value
            self._show_queue_frame(value)
        elif self._cls_pending_clip_mode:
            self._cls_playback_offset = value
            self._show_pending_frame(value)
        else:
            self._show_cls_frame(value)

    def _cls_navigate(self, delta: int):
        if self._cls_in_queue_mode:
            frames = getattr(self, "_queue_frames", [])
            if frames:
                new_off = max(0, min(
                    self._cls_playback_offset + delta, len(frames) - 1
                ))
                self._cls_playback_offset = new_off
                self._show_queue_frame(new_off)
        elif self._cls_pending_clip_mode:
            frames = getattr(self, "_pending_frames", [])
            if frames:
                new_off = max(0, min(self._cls_playback_offset + delta, len(frames) - 1))
                self._cls_playback_offset = new_off
                self._show_pending_frame(new_off)
        else:
            new_idx = self._cls_frame_idx + delta
            if 0 <= new_idx < self._cls_total_frames:
                self._show_cls_frame(new_idx)

    def keyPressEvent(self, event):
        if self.tab_widget.currentIndex() == 0:  # Annotation tab
            key = event.key()
            if key in (Qt.Key_Left, Qt.Key_Right):
                src = self._scrubber_source()
                if src is not None:
                    mod = event.modifiers()
                    if mod & Qt.ControlModifier:
                        step = 100
                    elif mod & Qt.ShiftModifier:
                        step = 10
                    else:
                        step = 1
                    if key == Qt.Key_Left:
                        step = -step
                    vpath, pos = src
                    self._go_to_source_frame(vpath, pos + step)
                    return
            elif key == Qt.Key_E:
                if self._annot_in_video_mode and self._video_cap is not None:
                    self._extract_frame_from_video()
                    return
        elif self.tab_widget.currentIndex() == 1:  # Classify tab
            if event.key() == Qt.Key_Escape:
                if self._cls_pending_clip_mode:
                    self._exit_pending_clip_mode()
                elif self._cls_in_queue_mode:
                    self._exit_queue_mode()
                return
            elif event.key() == Qt.Key_Left:
                self._stop_clip_playback()
                mod = event.modifiers()
                if mod & Qt.ShiftModifier:
                    self._cls_navigate(-10)
                elif mod & Qt.ControlModifier:
                    self._cls_navigate(-100)
                else:
                    self._cls_navigate(-1)
                return
            elif event.key() == Qt.Key_Right:
                self._stop_clip_playback()
                mod = event.modifiers()
                if mod & Qt.ShiftModifier:
                    self._cls_navigate(10)
                elif mod & Qt.ControlModifier:
                    self._cls_navigate(100)
                else:
                    self._cls_navigate(1)
                return
            elif event.key() in (Qt.Key_Up, Qt.Key_Down):
                if self._cls_in_queue_mode or self._cls_pending_clip_mode:
                    was_playing = hasattr(self, "_clip_play_timer") and self._clip_play_timer.isActive()
                    self._cls_playback_was_playing = was_playing
                    self._stop_clip_playback()
                    cur_item = self.list_clip_queue.currentItem()
                    cur = self.list_clip_queue.indexOfTopLevelItem(cur_item) if cur_item else -1
                    total = self.list_clip_queue.topLevelItemCount()
                    if total > 0:
                        if event.key() == Qt.Key_Up:
                            nxt = max(0, cur - 1)
                        else:
                            nxt = min(total - 1, cur + 1)
                        if nxt != cur:
                            self.list_clip_queue.setCurrentItem(self.list_clip_queue.topLevelItem(nxt))
                    return
            elif event.key() == Qt.Key_E:
                if self._cls_pending_clip_mode:
                    return
                self._exit_queue_mode()
                self._extract_clip_at_current_frame()
                return
            elif event.key() == Qt.Key_D:
                if self._cls_in_queue_mode:
                    self._delete_current_clip()
                    return
            elif event.key() == Qt.Key_S:
                if self._cls_in_queue_mode:
                    self._advance_to_next_unlabeled_clip()
                    return
            elif event.key() == Qt.Key_Space:
                if hasattr(self, "_clip_play_timer") and self._clip_play_timer.isActive():
                    self._stop_clip_playback()
                    self._cls_playback_was_playing = False
                elif (self._cls_in_queue_mode
                      or self._cls_pending_clip_mode
                      or self._cls_video_cap is not None):
                    self._cls_play_resume()
                    self._cls_playback_was_playing = True
                return
        super().keyPressEvent(event)

    class _ClipQueueTreeItem(QTreeWidgetItem):
        """Tree item that sorts Frames numerically and Clip ignoring the status prefix."""
        def __lt__(self, other):
            col = self.treeWidget().sortColumn() if self.treeWidget() else 0
            if col == 1:
                try:
                    return float(self.text(1)) < float(other.text(1))
                except ValueError:
                    return self.text(1) < other.text(1)
            if col == 0:
                return self.text(0).lstrip("✔● ") < other.text(0).lstrip("✔● ")
            return super().__lt__(other)

    def _clip_queue_item_by_idx(self, idx: int):
        """Find the clip queue tree item whose stored clip index matches idx.

        Items move when the user sorts columns, so visual row order cannot be
        used to map back to self._batch_clips indices.
        """
        for i in range(self.list_clip_queue.topLevelItemCount()):
            item = self.list_clip_queue.topLevelItem(i)
            if item.data(0, Qt.UserRole) == idx:
                return item
        return None

    def _make_clip_queue_item(self, clip: dict, idx: int) -> 'QTreeWidgetItem':
        """Build a QTreeWidgetItem for the clip queue table."""
        vname = os.path.basename(clip.get("source_video", ""))
        frames = str(clip.get("clip_length", "?"))
        status = clip.get("status", "pending")
        objects = clip.get("objects", {})

        behaviors = list(dict.fromkeys(
            v["behavior"] for v in objects.values()
            if v.get("behavior")
        ))
        if status == "labeled" and behaviors:
            if len(behaviors) > 1:
                action_text = f"multi ({', '.join(behaviors)})"
            else:
                action_text = behaviors[0]
            color = QColor("#4fc456")
            prefix = "✔ "
        else:
            action_text = ""
            color = QColor("#e6c830")
            prefix = "● "

        item = self._ClipQueueTreeItem([prefix + vname, frames, action_text])
        for col in range(3):
            item.setForeground(col, color)
        item.setData(0, Qt.UserRole, idx)
        return item

    def _update_clip_queue_item(self, item: 'QTreeWidgetItem', clip: dict):
        """Update an existing clip queue tree item in-place."""
        vname = os.path.basename(clip.get("source_video", ""))
        frames = str(clip.get("clip_length", "?"))
        status = clip.get("status", "pending")
        objects = clip.get("objects", {})

        behaviors = list(dict.fromkeys(
            v["behavior"] for v in objects.values()
            if v.get("behavior")
        ))
        if status == "labeled" and behaviors:
            if len(behaviors) > 1:
                action_text = f"multi ({', '.join(behaviors)})"
            else:
                action_text = behaviors[0]
            color = QColor("#4fc456")
            prefix = "✔ "
        else:
            action_text = ""
            color = QColor("#e6c830")
            prefix = "● "

        item.setText(0, prefix + vname)
        item.setText(1, frames)
        item.setText(2, action_text)
        for col in range(3):
            item.setForeground(col, color)

    def _load_mask_categories(self, model_dir: str):
        """Load category map from a mask model's training_config.json."""
        self._cls_mask_categories = {}
        try:
            config_path = os.path.join(model_dir, "training_config.json")
            if os.path.exists(config_path):
                with open(config_path) as f:
                    cfg = json.load(f)
                cats = cfg.get("categories", {})
                self._cls_mask_categories = {int(k): v for k, v in cats.items()}
        except Exception:
            pass

    def _extract_clip_at_current_frame(self):
        if self._cls_video_cap is None:
            QMessageBox.warning(self, "No Video", "Load a video first.")
            return
        model_idx = self.combo_cls_model.currentIndex()
        if model_idx < 0 or model_idx >= len(getattr(self, "_cls_model_dirs", [])):
            QMessageBox.warning(self, "No Model", "Select a mask model first.")
            return

        model_dir = self._cls_model_dirs[model_idx]
        clip_length = self.spin_cls_clip_length.value()
        confidence = self.spin_cls_confidence.value()
        max_det = self.spin_cls_max_det.value() or 100
        start_frame = self._cls_frame_idx

        self._cls_clip_masks = {}
        self._cls_clip_start = start_frame
        self._load_mask_categories(model_dir)
        self.lbl_cls_extract_status.setText("Extracting clip masks...")
        self.btn_batch_extract.setEnabled(False)

        self._clip_extract_worker = _ClipExtractWorker(
            model_dir, self._cls_video_path,
            start_frame, clip_length, confidence, max_det,
        )
        self._clip_extract_worker.finished_ok.connect(self._on_clip_extract_done)
        self._clip_extract_worker.error.connect(self._on_clip_extract_error)
        self._clip_extract_worker.start()

    def _on_clip_extract_done(self, clip_data: dict):
        self._cls_clip_masks = clip_data
        self.btn_batch_extract.setEnabled(True)
        n_obj = len(clip_data)
        clip_len = self.spin_cls_clip_length.value()

        if n_obj == 0:
            self.lbl_cls_extract_status.setText("No objects detected.")
            self._show_cls_frame(self._cls_clip_start)
            QMessageBox.warning(
                self, "No Detections",
                "No objects detected in this clip.\n\n"
                "Possible causes:\n"
                "• The selected model may be undertrained (stopped early)\n"
                "• Confidence threshold may be too high\n"
                "• No recognizable objects at this position\n\n"
                "Try a different frame, lower the confidence, or select "
                "a different model.",
            )
            return

        has_any_mask = any(
            det is not None and det.get("mask") is not None
            for frames in clip_data.values()
            for det in frames
        )
        if not has_any_mask:
            self.lbl_cls_extract_status.setText("No masks in detections.")
            self._show_cls_frame(self._cls_clip_start)
            QMessageBox.warning(
                self, "No Masks",
                "Objects were detected but none had masks.\n\n"
                "The model may not support instance segmentation, "
                "or it may be undertrained. Try a different model.",
            )
            return

        self._enter_pending_clip_mode(n_obj, clip_len)

    def _on_clip_extract_error(self, msg: str):
        self.btn_batch_extract.setEnabled(True)
        self.lbl_cls_extract_status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Extraction Error", msg)

    def _enter_pending_clip_mode(self, n_obj: int, clip_len: int):
        self._cls_pending_clip_mode = True
        self._cls_playback_offset = 0

        # Pre-read clip frames into memory to avoid repeated VideoCapture seeks
        self._pending_frames = []
        if self._cls_video_cap is not None:
            self._cls_video_cap.set(cv2.CAP_PROP_POS_FRAMES, self._cls_clip_start)
            for _ in range(clip_len):
                ret, frame = self._cls_video_cap.read()
                if not ret:
                    break
                self._pending_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        self._cls_frame_slider.blockSignals(True)
        self._cls_frame_slider.setMinimum(0)
        self._cls_frame_slider.setMaximum(max(len(self._pending_frames) - 1, 0))
        self._cls_frame_slider.setValue(0)
        self._cls_frame_slider.blockSignals(False)

        self.lbl_cls_extract_status.setText(
            f"Pending clip — {n_obj} object(s), {len(self._pending_frames)} frames. "
            f"Right-click mask to label, Escape to cancel."
        )
        self.preview._cls_mask_handler = self._on_cls_mask_right_click

        self._show_pending_frame(0)
        self._cls_play_resume()

    def _show_pending_frame(self, offset: int):
        frames = getattr(self, "_pending_frames", [])
        if not frames:
            return
        self._lbl_preview_title.setText("Clip Preview — Right-click mask to label · Esc to exit")
        offset = max(0, min(offset, len(frames) - 1))
        frame_rgb = frames[offset].copy()

        if self._cls_clip_masks:
            frame_rgb = self._overlay_clip_masks(frame_rgb, offset)

        self.preview.set_frame(frame_rgb)
        self._cls_frame_idx = self._cls_clip_start + offset

        clip_len = len(frames)
        self.lbl_classifier_info.setText(
            f"PENDING CLIP  —  frame {offset + 1}/{clip_len}  "
            f"[Right-click mask to label, Esc to cancel]"
        )
        self.lbl_cls_frame_num.setText(f"{offset} / {clip_len}")

        self._cls_frame_slider.blockSignals(True)
        self._cls_frame_slider.setValue(offset)
        self._cls_frame_slider.blockSignals(False)

    def _exit_pending_clip_mode(self):
        self._stop_clip_playback()
        self._cls_pending_clip_mode = False
        self._cls_clip_masks = {}
        self._pending_frames = []
        if self._cls_video_cap is not None:
            self._cls_frame_slider.blockSignals(True)
            self._cls_frame_slider.setMinimum(0)
            self._cls_frame_slider.setMaximum(
                max(self._cls_total_frames - 1, 0)
            )
            self._cls_frame_slider.setValue(self._cls_frame_idx)
            self._cls_frame_slider.blockSignals(False)
            self._show_cls_frame(self._cls_frame_idx)
        self.lbl_cls_extract_status.setText("")

    def _on_cls_mask_right_click(self, img_x: int, img_y: int, global_pos):
        if not self._cls_clip_masks:
            return False

        if self._cls_in_queue_mode or self._cls_pending_clip_mode:
            clip_offset = getattr(self, "_cls_playback_offset", 0)
        else:
            clip_offset = self._cls_frame_idx - self._cls_clip_start
        if clip_offset < 0:
            return False

        hit_obj_id = None
        for obj_id, frames_data in self._cls_clip_masks.items():
            if clip_offset >= len(frames_data):
                continue
            det = frames_data[clip_offset]
            if det is None:
                continue
            mask = det.get("mask")
            if mask is None:
                continue
            if 0 <= img_y < mask.shape[0] and 0 <= img_x < mask.shape[1]:
                if mask[img_y, img_x]:
                    hit_obj_id = obj_id
                    break

        if hit_obj_id is None:
            return False

        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #2b2b2b; color: #cccccc; border: 1px solid #555; }"
            "QMenu::item:selected { background-color: #2979ff; }"
        )
        current_behavior = None
        clip_idx = getattr(self, "_cls_playback_clip_idx", -1)
        if 0 <= clip_idx < len(self._batch_clips):
            obj_info = self._batch_clips[clip_idx].get("objects", {}).get(str(hit_obj_id), {})
            current_behavior = obj_info.get("behavior")

        cats = getattr(self, "_cls_mask_categories", {})
        if cats:
            _cls_name = next(iter(cats.values()), "Object")
            _obj_label = f"{_cls_name.capitalize()} {hit_obj_id}"
        else:
            _obj_label = f"Object {hit_obj_id}"
        menu.addAction(f"{_obj_label} — Assign behavior:").setEnabled(False)
        menu.addSeparator()
        for i in range(self.list_cls_categories.count()):
            cat_item = self.list_cls_categories.item(i)
            data = cat_item.data(Qt.UserRole)
            label = f"● {data['name']}"
            if current_behavior and data["name"] == current_behavior:
                label += "  [selected]"
            act = menu.addAction(label)
            act.setData({"obj_id": hit_obj_id, "behavior": data["name"], "color": data["color"]})

        menu.addSeparator()
        add_new_act = menu.addAction("+ Add new behavior...")

        # Preset loadouts submenu
        preset_menu = menu.addMenu("Load preset...")
        preset_menu.setStyleSheet(
            "QMenu { background-color: #2b2b2b; color: #cccccc; border: 1px solid #555; }"
            "QMenu::item:selected { background-color: #2979ff; }"
        )
        preset_actions = {}
        for preset_name, behaviors in BEHAVIOR_PRESETS.items():
            act = preset_menu.addAction(f"{preset_name}  ({', '.join(behaviors)})")
            preset_actions[id(act)] = (preset_name, behaviors)

        chosen = menu.exec_(global_pos)
        if not chosen:
            return True

        if id(chosen) in preset_actions:
            _, behaviors = preset_actions[id(chosen)]
            new_names = set(behaviors)
            if not self._check_and_reset_clips_for_removed_behaviors(new_names):
                return True
            colors = list(BEHAVIOR_COLORS)
            self.list_cls_categories.clear()
            for i, name in enumerate(behaviors):
                color = colors[i % len(colors)]
                item = QListWidgetItem(f"● {name}")
                item.setForeground(QColor(color))
                item.setData(Qt.UserRole, {"name": name, "color": color})
                self.list_cls_categories.addItem(item)
            self.status_bar.showMessage(
                f"Loaded preset: {', '.join(behaviors)}", 3000
            )
            return True

        if chosen is add_new_act:
            name, ok = QInputDialog.getText(
                self, "New Behavior", "Behavior name:"
            )
            if not ok or not name.strip():
                return True
            name = name.strip()
            colors = list(BEHAVIOR_COLORS)
            color = colors[self.list_cls_categories.count() % len(colors)]
            item = QListWidgetItem(f"● {name}")
            item.setForeground(QColor(color))
            item.setData(Qt.UserRole, {"name": name, "color": color})
            self.list_cls_categories.addItem(item)
            label_data = {"obj_id": hit_obj_id, "behavior": name, "color": color}
        elif chosen.data():
            label_data = chosen.data()
        else:
            return True

        if self._cls_in_queue_mode:
            self._label_batch_clip(label_data)
        else:
            self._export_manual_clip(label_data)
        return True

    # ==================================================================
    # Clip storage helpers (disk-backed clips)
    # ==================================================================
    def _clips_base_dir(self) -> str:
        return os.path.join(self._project_dir, "action_classifier", "clips")

    def _next_clip_id(self) -> str:
        base = self._clips_base_dir()
        if not os.path.isdir(base):
            return "clip_0001"
        existing = [
            d for d in os.listdir(base)
            if d.startswith("clip_") and os.path.isdir(os.path.join(base, d))
        ]
        if not existing:
            return "clip_0001"
        nums = []
        for d in existing:
            try:
                nums.append(int(d.split("_")[1]))
            except (IndexError, ValueError):
                pass
        return f"clip_{max(nums) + 1:04d}" if nums else "clip_0001"

    def _save_clip_to_disk(self, video_path, start_frame, clip_length,
                           fps, masks_dict, status="pending"):
        clip_id = self._next_clip_id()
        clip_dir = os.path.join(self._clips_base_dir(), clip_id)
        os.makedirs(clip_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            os.path.join(clip_dir, "frames.mp4"),
            fourcc, fps, (frame_w, frame_h),
        )
        actual_frames = 0
        for _ in range(clip_length):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
            actual_frames += 1
        writer.release()
        cap.release()

        mask_arrays = {}
        for obj_id, frames_data in masks_dict.items():
            per_frame = []
            for det in frames_data:
                if det is not None and det.get("mask") is not None:
                    per_frame.append(det["mask"].astype(bool))
                else:
                    per_frame.append(np.zeros((frame_h, frame_w), dtype=bool))
            mask_arrays[f"obj_{obj_id}"] = np.stack(per_frame, axis=0)
        np.savez_compressed(os.path.join(clip_dir, "masks.npz"), **mask_arrays)

        objects = {}
        for obj_id in masks_dict:
            objects[str(obj_id)] = {"behavior": None, "color": None}

        meta = {
            "clip_id": clip_id,
            "source_video": video_path,
            "start_frame": start_frame,
            "clip_length": actual_frames,
            "fps": fps,
            "frame_width": frame_w,
            "frame_height": frame_h,
            "num_objects": len(masks_dict),
            "status": status,
            "objects": objects,
        }
        with open(os.path.join(clip_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        # Behavior clips are provenance-bearing too. Registering here is what
        # lets Locate Missing Videos repair a clip's source, which it could
        # not do while clip sources lived only inside each clip's meta.json.
        self._register_source_videos([video_path])
        return clip_dir

    def _load_clip_frames(self, clip_dir):
        mp4_path = os.path.join(clip_dir, "frames.mp4")
        if not os.path.exists(mp4_path):
            return []
        cap = cv2.VideoCapture(mp4_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames

    def _load_clip_masks(self, clip_dir):
        # Shared with the training worker, which builds scene composites from
        # the same file and must see identical geometry.
        from .silhouette_extractor import load_clip_masks_npz
        return load_clip_masks_npz(clip_dir)

    def _save_clip_label(self, clip_dir, obj_id, behavior, color):
        meta_path = os.path.join(clip_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["objects"][str(obj_id)] = {"behavior": behavior, "color": color}
        any_labeled = any(
            v["behavior"] is not None for v in meta["objects"].values()
        )
        meta["status"] = "labeled" if any_labeled else "pending"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        masks_dict = self._load_clip_masks(clip_dir)
        if obj_id in masks_dict:
            # The thumbnail shows what the classifier reads: the focal animal
            # in its blue-to-red time ramp, plus any neighbour in grey.
            # Reviewing a lone silhouette while the model sees company would
            # hide exactly the information a social label rests on.
            from .silhouette_extractor import (
                scene_composite_preview, scene_sample_from_clip,
            )
            scene, _ = scene_sample_from_clip(
                masks_dict, obj_id, fps=float(meta.get("fps", 30.0)),
            )
            preview = scene_composite_preview(scene)
            comp_path = os.path.join(clip_dir, f"composite_obj{obj_id}.png")
            cv2.imwrite(comp_path, cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))

    def _delete_clip_from_disk(self, clip_dir):
        if os.path.isdir(clip_dir):
            shutil.rmtree(clip_dir)

    def _scan_clips_from_disk(self):
        base = self._clips_base_dir()
        if not os.path.isdir(base):
            return []
        results = []
        for d in sorted(os.listdir(base)):
            clip_dir = os.path.join(base, d)
            meta_path = os.path.join(clip_dir, "meta.json")
            if not os.path.isfile(meta_path):
                continue
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                results.append((clip_dir, meta))
            except Exception:
                continue
        return results

    def _export_manual_clip(self, label_data: dict):
        if not self._project_dir:
            QMessageBox.warning(self, "No Project", "Open a project first.")
            return
        if not self._cls_clip_masks:
            return

        reply = QMessageBox.question(
            self, "Export Clip",
            f"Export clip as '{label_data['behavior']}'?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        clip_dir = self._save_clip_to_disk(
            self._cls_video_path,
            self._cls_clip_start,
            self.spin_cls_clip_length.value(),
            self._cls_fps,
            self._cls_clip_masks,
            status="labeled",
        )

        self._save_clip_label(
            clip_dir, label_data["obj_id"],
            label_data["behavior"], label_data["color"],
        )

        meta_path = os.path.join(clip_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)

        idx = len(self._batch_clips)
        self._batch_clips.append({
            "clip_dir": clip_dir,
            "clip_id": meta["clip_id"],
            "source_video": self._cls_video_path,
            "start_frame": self._cls_clip_start,
            "clip_length": meta["clip_length"],
            "status": "labeled",
            "objects": meta.get("objects", {}),
        })

        item = self._make_clip_queue_item(self._batch_clips[idx], idx)
        self.list_clip_queue.blockSignals(True)
        self.list_clip_queue.addTopLevelItem(item)
        self.list_clip_queue.clearSelection()
        self.list_clip_queue.setCurrentItem(None)
        self.list_clip_queue.blockSignals(False)

        self._stop_clip_playback()
        self._cls_pending_clip_mode = False
        self._cls_clip_masks = {}
        self._pending_frames = []

        if self._cls_video_cap is not None:
            self._cls_frame_slider.blockSignals(True)
            self._cls_frame_slider.setMinimum(0)
            self._cls_frame_slider.setMaximum(
                max(self._cls_total_frames - 1, 0)
            )
            self._cls_frame_slider.setValue(self._cls_frame_idx)
            self._cls_frame_slider.blockSignals(False)

        self._show_cls_frame(self._cls_frame_idx)
        self.setFocus()
        self._refresh_cls_annotation_stats()
        self.lbl_cls_extract_status.setText(
            f"Clip exported as '{label_data['behavior']}'. "
            f"Continue scrubbing or press E for another clip."
        )

    def _load_classifier_data_from_disk(self):
        if not self._project_dir:
            return

        saved_clips = self._scan_clips_from_disk()
        if not saved_clips:
            return

        self._batch_clips = []
        self.list_clip_queue.setSortingEnabled(False)
        self.list_clip_queue.clear()

        colors_default = list(BEHAVIOR_COLORS)
        seen_behaviors = {}

        for idx, (clip_dir, meta) in enumerate(saved_clips):
            clip_id = meta.get("clip_id", "?")
            source = meta.get("source_video", "")
            start = meta.get("start_frame", 0)
            status = meta.get("status", "pending")
            objects = meta.get("objects", {})

            clip_data = {
                "clip_dir": clip_dir,
                "clip_id": clip_id,
                "source_video": source,
                "start_frame": start,
                "clip_length": meta.get("clip_length", 15),
                "status": status,
                "objects": objects,
            }
            self._batch_clips.append(clip_data)

            item = self._make_clip_queue_item(clip_data, idx)
            self.list_clip_queue.addTopLevelItem(item)

            for v in objects.values():
                beh = v.get("behavior")
                clr = v.get("color")
                if beh and beh not in seen_behaviors:
                    seen_behaviors[beh] = clr or colors_default[
                        len(seen_behaviors) % len(colors_default)
                    ]

        self.list_clip_queue.setSortingEnabled(True)

        if seen_behaviors and self.list_cls_categories.count() == 0:
            for beh, clr in seen_behaviors.items():
                item = QListWidgetItem(f"● {beh}")
                item.setForeground(QColor(clr))
                item.setData(Qt.UserRole, {"name": beh, "color": clr})
                self.list_cls_categories.addItem(item)

        self._cls_data_loaded = True

    def _refresh_cls_annotation_stats(self):
        if not self._batch_clips:
            self.lbl_cls_annotation_stats.setText("No clips yet")
            self.lbl_cls_train_data.setText("Training data: —")
            self.lbl_cls_train_reqs.setText(
                "⚠ Requires at least 2 behavior categories with labeled clips to train."
            )
            self.btn_train_classifier.setEnabled(False)
            return
        from collections import Counter
        counts = Counter()
        n_composites = 0
        for clip in self._batch_clips:
            for obj_id_str, v in clip.get("objects", {}).items():
                beh = v.get("behavior")
                if beh:
                    counts[beh] += 1
                    # Gate readiness on masks.npz, which training actually
                    # reads. The composite PNG beside it is only a thumbnail
                    # now, so counting those would call a perfectly trainable
                    # clip unusable whenever a thumbnail failed to render.
                    if clip.get("clip_dir") and os.path.isfile(
                        os.path.join(clip["clip_dir"], "masks.npz")
                    ):
                        n_composites += 1
        if not counts:
            total_clips = len(self._batch_clips)
            labeled = sum(1 for c in self._batch_clips if c["status"] == "labeled")
            self.lbl_cls_annotation_stats.setText(
                f"{total_clips} clips ({labeled} labeled)"
            )
            self.lbl_cls_train_data.setText("Training data: no labeled clips yet")
            self.lbl_cls_train_reqs.setText(
                "⚠ Requires at least 2 behavior categories with labeled clips to train."
            )
            self.btn_train_classifier.setEnabled(False)
            return
        labeled_clips = sum(1 for c in self._batch_clips if c["status"] == "labeled")
        total_clips = len(self._batch_clips)
        parts = [f"{name}: {n}" for name, n in counts.most_common()]
        self.lbl_cls_annotation_stats.setText(
            f"{labeled_clips}/{total_clips} clips labeled — " + ", ".join(parts)
        )

        n_categories = len(counts)
        total_labels = sum(counts.values())
        data_lines = [
            f"Trainable animals: {n_composites}  |  Classes: {n_categories}",
            "  ".join(f"{name}: {n}" for name, n in counts.most_common()),
        ]
        self.lbl_cls_train_data.setText("\n".join(data_lines))

        can_train = n_categories >= 2
        self.btn_train_classifier.setEnabled(can_train)
        if can_train:
            self.lbl_cls_train_reqs.setText("")
        else:
            self.lbl_cls_train_reqs.setText(
                f"⚠ Need at least 2 behavior categories (have {n_categories}). "
                f"Label clips with different behaviors to enable training."
            )

    def _get_current_category_names(self) -> set:
        names = set()
        for i in range(self.list_cls_categories.count()):
            data = self.list_cls_categories.item(i).data(Qt.UserRole)
            if data:
                names.add(data["name"])
        return names

    def _check_and_reset_clips_for_removed_behaviors(
        self, new_names: set, parent=None,
    ) -> bool:
        """Check if switching to *new_names* would orphan any labeled clips.

        If so, show a confirmation dialog with a breakdown.  On confirm (or if
        nothing is affected), reset the orphaned clips and return True.
        On cancel, return False.
        """
        if parent is None:
            parent = self
        affected: dict[str, int] = {}
        for clip in self._batch_clips:
            if clip["status"] != "labeled":
                continue
            for v in clip.get("objects", {}).values():
                beh = v.get("behavior")
                if beh and beh not in new_names:
                    affected[beh] = affected.get(beh, 0) + 1

        if not affected:
            return True

        total = sum(affected.values())
        breakdown = "\n".join(f"  • {name}: {n} clip(s)" for name, n in sorted(affected.items()))
        reply = QMessageBox.warning(
            parent, "Reset Labeled Clips?",
            f"This will reset {total} labeled clip(s) back to pending:\n\n"
            f"{breakdown}\n\n"
            f"Affected clips will need to be re-labeled.\n"
            f"Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return False

        removed_names = set(affected.keys())
        for idx, clip in enumerate(self._batch_clips):
            if clip["status"] != "labeled":
                continue
            needs_reset = False
            for v in clip.get("objects", {}).values():
                beh = v.get("behavior")
                if beh and beh in removed_names:
                    needs_reset = True
                    break
            if not needs_reset:
                continue

            for v in clip.get("objects", {}).values():
                if v.get("behavior") and v["behavior"] in removed_names:
                    v["behavior"] = None
                    v["color"] = None

            any_labeled = any(
                v.get("behavior") is not None for v in clip.get("objects", {}).values()
            )
            clip["status"] = "labeled" if any_labeled else "pending"

            if clip.get("clip_dir"):
                meta_path = os.path.join(clip["clip_dir"], "meta.json")
                if os.path.isfile(meta_path):
                    with open(meta_path) as f:
                        meta = json.load(f)
                    for k, v in meta.get("objects", {}).items():
                        if v.get("behavior") and v["behavior"] in removed_names:
                            v["behavior"] = None
                            v["color"] = None
                    any_labeled_disk = any(
                        v.get("behavior") is not None
                        for v in meta.get("objects", {}).values()
                    )
                    meta["status"] = "labeled" if any_labeled_disk else "pending"
                    with open(meta_path, "w") as f:
                        json.dump(meta, f, indent=2)

            item = self._clip_queue_item_by_idx(idx)
            if item:
                self._update_clip_queue_item(item, clip)

        self._refresh_cls_annotation_stats()
        return True

    # --- Batch extraction ---
    def _start_batch_extraction(self):
        model_idx = self.combo_cls_model.currentIndex()
        if model_idx < 0 or model_idx >= len(getattr(self, "_cls_model_dirs", [])):
            QMessageBox.warning(self, "No Model", "Select a mask model first.")
            return
        if self.list_cls_videos.count() == 0:
            QMessageBox.warning(self, "No Videos", "Add annotation videos first.")
            return
        if not self._project_dir:
            QMessageBox.warning(self, "No Project", "Open a project first.")
            return

        model_dir = self._cls_model_dirs[model_idx]
        self._load_mask_categories(model_dir)
        clip_length = self.spin_cls_clip_length.value()
        confidence = self.spin_cls_confidence.value()
        max_det = self.spin_cls_max_det.value() or 100
        method = self.combo_batch_method.currentIndex()
        n_clips = self.spin_batch_count.value()

        clip_positions = []
        video_fps = {}
        for i in range(self.list_cls_videos.count()):
            vpath = self.list_cls_videos.item(i).data(Qt.UserRole)
            cap = cv2.VideoCapture(vpath)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_val = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            video_fps[vpath] = fps_val
            if total <= clip_length:
                continue

            max_start = total - clip_length
            if method == 0:  # Uniform
                starts = [int(j * max_start / max(n_clips - 1, 1))
                          for j in range(n_clips)]
            elif method == 1:  # Random
                starts = sorted(random.sample(
                    range(max_start), min(n_clips, max_start)
                ))
            else:  # Every Nth frame
                stride = n_clips
                starts = list(range(0, max_start, stride))

            for s in starts:
                clip_positions.append((vpath, s))

        if not clip_positions:
            QMessageBox.warning(self, "No Clips", "Videos too short for clip extraction.")
            return

        clips_base = self._clips_base_dir()
        os.makedirs(clips_base, exist_ok=True)

        # Determine starting clip number
        existing = self._scan_clips_from_disk()
        if existing:
            last_num = max(
                int(m["clip_id"].split("_")[1])
                for _, m in existing
            )
            start_num = last_num + 1
        else:
            start_num = 1

        # Add placeholder items to queue
        queue_start_idx = len(self._batch_clips)
        self.list_clip_queue.setSortingEnabled(False)
        for idx, (vpath, start) in enumerate(clip_positions):
            clip_data = {
                "clip_dir": None,
                "clip_id": None,
                "source_video": vpath,
                "start_frame": start,
                "clip_length": clip_length,
                "status": "extracting",
                "objects": {},
            }
            self._batch_clips.append(clip_data)
            item = self._make_clip_queue_item(clip_data, queue_start_idx + idx)
            self.list_clip_queue.addTopLevelItem(item)
        self.list_clip_queue.setSortingEnabled(True)

        self.btn_batch_extract.setEnabled(False)
        self.btn_reextract_clips.setEnabled(False)
        self.lbl_cls_annotation_stats.setText(
            f"Extracting {len(clip_positions)} clips..."
        )

        self._batch_queue_offset = queue_start_idx
        self._batch_worker = _BatchClipExtractWorker(
            model_dir, clip_positions, clip_length, confidence, max_det,
            clips_base, start_num,
        )
        self._batch_worker.clip_ready.connect(self._on_batch_clip_ready)
        self._batch_worker.all_done.connect(self._on_batch_done)
        self._batch_worker.error.connect(self._on_batch_error)
        self._batch_worker.start()

    def _on_batch_clip_ready(self, clip_idx, clip_dir):
        real_idx = getattr(self, "_batch_queue_offset", 0) + clip_idx
        if real_idx >= len(self._batch_clips):
            return
        meta_path = os.path.join(clip_dir, "meta.json")
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except Exception:
            return

        self._batch_clips[real_idx].update({
            "clip_dir": clip_dir,
            "clip_id": meta["clip_id"],
            "status": "pending",
            "objects": meta.get("objects", {}),
            "clip_length": meta.get("clip_length", 15),
        })
        # Batch extraction writes clips from a worker thread, so registration
        # happens here rather than in _save_clip_to_disk.
        if meta.get("source_video"):
            self._register_source_videos([meta["source_video"]])

        item = self._clip_queue_item_by_idx(real_idx)
        if item:
            self._update_clip_queue_item(item, self._batch_clips[real_idx])

        done = sum(1 for c in self._batch_clips if c["clip_dir"] is not None)
        total = len(self._batch_clips)
        self.lbl_cls_annotation_stats.setText(
            f"Extracted {done}/{total} clips"
        )

    def _on_batch_done(self):
        self.btn_batch_extract.setEnabled(True)
        self.btn_reextract_clips.setEnabled(True)
        self._refresh_cls_annotation_stats()

    def _on_batch_error(self, msg):
        self.btn_batch_extract.setEnabled(True)
        self.btn_reextract_clips.setEnabled(True)
        QMessageBox.critical(self, "Batch Extraction Error", msg)

    def _on_clip_queue_selected(self, current, previous):
        if current is None:
            self._stop_clip_playback()
            if self._cls_in_queue_mode:
                self._cls_in_queue_mode = False
                self._cls_clip_masks = {}
                self._queue_frames = []
                self._lbl_preview_title.setText("")
                self.preview.set_frame(np.zeros((100, 100, 3), dtype=np.uint8))
            return
        idx = current.data(0, Qt.UserRole)
        if idx is None or idx >= len(getattr(self, "_batch_clips", [])):
            return

        self._dismiss_cls_training_viz()

        # Deselect video list — video and queue are mutually exclusive
        self.list_cls_videos.blockSignals(True)
        self.list_cls_videos.clearSelection()
        self.list_cls_videos.setCurrentItem(None)
        self.list_cls_videos.blockSignals(False)

        clip = self._batch_clips[idx]

        if clip["clip_dir"] is None:
            self.lbl_cls_extract_status.setText("Clip still extracting...")
            return

        self._cls_playback_clip_idx = idx
        self._cls_playback_offset = 0
        self._cls_in_queue_mode = True
        self._cls_pending_clip_mode = False

        # Ensure mask categories are loaded from the selected model
        if not getattr(self, "_cls_mask_categories", {}):
            model_idx = self.combo_cls_model.currentIndex()
            if 0 <= model_idx < len(getattr(self, "_cls_model_dirs", [])):
                self._load_mask_categories(self._cls_model_dirs[model_idx])

        # Load frames and masks from disk
        self._queue_frames = self._load_clip_frames(clip["clip_dir"])
        self._cls_clip_masks = self._load_clip_masks(clip["clip_dir"])
        self._cls_clip_start = 0  # queue frames are 0-indexed

        clip_length = len(self._queue_frames)
        if clip_length == 0:
            self.lbl_cls_extract_status.setText("Clip has no frames.")
            return

        # Set slider range for clip playback
        self._cls_frame_slider.blockSignals(True)
        self._cls_frame_slider.setMinimum(0)
        self._cls_frame_slider.setMaximum(clip_length - 1)
        self._cls_frame_slider.setValue(0)
        self._cls_frame_slider.blockSignals(False)

        # Determine fps from meta
        meta_path = os.path.join(clip["clip_dir"], "meta.json")
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            self._cls_fps = meta.get("fps", 30.0)
        except Exception:
            self._cls_fps = 30.0

        self._show_queue_frame(0)
        if self._cls_playback_was_playing:
            self._cls_play_resume()
        n_obj = len(self._cls_clip_masks)
        status = clip.get("status", "pending")
        if status == "labeled":
            behaviors = [
                v["behavior"] for v in clip.get("objects", {}).values()
                if v.get("behavior")
            ]
            self.lbl_cls_extract_status.setText(
                f"Labeled: {', '.join(behaviors)}. Right-click to re-label."
            )
        else:
            self.lbl_cls_extract_status.setText(
                f"Playing clip — {n_obj} object(s). Right-click mask to label."
            )

    def _show_queue_frame(self, offset):
        if not hasattr(self, "_queue_frames") or not self._queue_frames:
            return
        self._lbl_preview_title.setText("Clip Preview — Right-click mask to label")
        offset = max(0, min(offset, len(self._queue_frames) - 1))
        frame_rgb = self._queue_frames[offset].copy()

        if self._cls_clip_masks:
            frame_rgb = self._overlay_clip_masks(frame_rgb, offset)

        self.preview.set_frame(frame_rgb)
        self._cls_frame_idx = offset

        clip_idx = getattr(self, "_cls_playback_clip_idx", -1)
        clip = self._batch_clips[clip_idx] if 0 <= clip_idx < len(self._batch_clips) else {}
        clip_id = clip.get("clip_id", "?")
        total = len(self._queue_frames)
        self.lbl_classifier_info.setText(
            f"{clip_id}  —  frame {offset + 1}/{total}"
        )
        self.lbl_cls_frame_num.setText(f"{offset} / {total}")

        self._cls_frame_slider.blockSignals(True)
        self._cls_frame_slider.setValue(offset)
        self._cls_frame_slider.blockSignals(False)

    def _advance_clip_playback(self):
        if self._cls_in_queue_mode:
            frames = getattr(self, "_queue_frames", [])
            if not frames:
                return
            self._cls_playback_offset = (self._cls_playback_offset + 1) % len(frames)
            self._show_queue_frame(self._cls_playback_offset)
        elif self._cls_pending_clip_mode:
            frames = getattr(self, "_pending_frames", [])
            if not frames:
                return
            self._cls_playback_offset = (self._cls_playback_offset + 1) % len(frames)
            self._show_pending_frame(self._cls_playback_offset)
        elif self._cls_video_cap is not None:
            new_idx = self._cls_frame_idx + 1
            if new_idx >= self._cls_total_frames:
                self._stop_clip_playback()
                return
            self._show_cls_frame(new_idx)

    def _stop_clip_playback(self):
        if hasattr(self, "_clip_play_timer") and self._clip_play_timer.isActive():
            self._clip_play_timer.stop()
        if hasattr(self, "_btn_cls_play_pause"):
            self._btn_cls_play_pause.setText("▶")

    def _cls_play_resume(self):
        if not hasattr(self, "_clip_play_timer"):
            self._clip_play_timer = QTimer(self)
            self._clip_play_timer.timeout.connect(self._advance_clip_playback)
        if self._clip_play_timer.isActive():
            return
        fps = self._cls_fps if self._cls_fps > 0 else 30.0
        interval = max(1, int(1000 / (fps * self._cls_speed_multiplier)))
        self._clip_play_timer.start(interval)
        self._btn_cls_play_pause.setText("⏸")

    def _cls_toggle_playback(self):
        if hasattr(self, "_clip_play_timer") and self._clip_play_timer.isActive():
            self._stop_clip_playback()
            self._cls_playback_was_playing = False
        elif (self._cls_in_queue_mode
              or self._cls_pending_clip_mode
              or self._cls_video_cap is not None):
            self._cls_play_resume()
            self._cls_playback_was_playing = True
        self.setFocus()

    def _on_cls_speed_changed(self, idx):
        speed_map = [0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0]
        self._cls_speed_multiplier = speed_map[idx] if idx < len(speed_map) else 1.0
        if hasattr(self, "_clip_play_timer") and self._clip_play_timer.isActive():
            fps = self._cls_fps if self._cls_fps > 0 else 30.0
            interval = max(1, int(1000 / (fps * self._cls_speed_multiplier)))
            self._clip_play_timer.setInterval(interval)

    def _exit_queue_mode(self):
        self._stop_clip_playback()
        self._cls_in_queue_mode = False
        self._cls_pending_clip_mode = False
        self._cls_clip_masks = {}
        self._queue_frames = []
        # Restore slider to full video range
        if self._cls_video_cap is not None:
            self._cls_frame_slider.blockSignals(True)
            self._cls_frame_slider.setMinimum(0)
            self._cls_frame_slider.setMaximum(
                max(self._cls_total_frames - 1, 0)
            )
            self._cls_frame_slider.setValue(self._cls_frame_idx)
            self._cls_frame_slider.blockSignals(False)
            self._show_cls_frame(self._cls_frame_idx)
        self.lbl_cls_extract_status.setText("")

    def _advance_to_next_unlabeled_clip(self):
        was_playing = hasattr(self, "_clip_play_timer") and self._clip_play_timer.isActive()
        self._cls_playback_was_playing = was_playing
        self._stop_clip_playback()
        if not self._batch_clips:
            return
        cur_item = self.list_clip_queue.currentItem()
        current = self.list_clip_queue.indexOfTopLevelItem(cur_item) if cur_item else -1
        n = len(self._batch_clips)
        for offset in range(1, n + 1):
            idx = (current + offset) % n
            clip = self._batch_clips[idx]
            if clip["status"] == "pending" and clip["clip_dir"] is not None:
                target = self._clip_queue_item_by_idx(idx)
                if target is not None:
                    self.list_clip_queue.setCurrentItem(target)
                return
        self.lbl_cls_extract_status.setText("All clips labeled!")
        n_labeled = sum(1 for c in self._batch_clips if c["status"] == "labeled")
        QMessageBox.information(
            self, "All Clips Labeled",
            f"All {n_labeled} clip(s) have been labeled.\n\n"
            f"You can now train the classifier, or add more videos\n"
            f"and extract additional clips.",
        )

    def _delete_current_clip(self):
        idx = getattr(self, "_cls_playback_clip_idx", -1)
        if idx < 0 or idx >= len(self._batch_clips):
            return

        reply = QMessageBox.question(
            self, "Delete Clip",
            "Delete this clip from disk?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        was_playing = hasattr(self, "_clip_play_timer") and self._clip_play_timer.isActive()
        self._cls_playback_was_playing = was_playing
        self._stop_clip_playback()

        clip = self._batch_clips[idx]
        if clip.get("clip_dir"):
            self._delete_clip_from_disk(clip["clip_dir"])
        self._batch_clips.pop(idx)

        self._cls_in_queue_mode = False
        self._cls_clip_masks = {}
        self._queue_frames = []

        self.list_clip_queue.setSortingEnabled(False)
        self.list_clip_queue.clear()
        for i, c in enumerate(self._batch_clips):
            item = self._make_clip_queue_item(c, i)
            self.list_clip_queue.addTopLevelItem(item)
        self.list_clip_queue.setSortingEnabled(True)

        self._refresh_cls_annotation_stats()

        if self._batch_clips:
            self._advance_to_next_unlabeled_clip()
        else:
            self._lbl_preview_title.setText("")
            self.preview.set_frame(np.zeros((100, 100, 3), dtype=np.uint8))

    def _label_batch_clip(self, label_data: dict):
        idx = getattr(self, "_cls_playback_clip_idx", -1)
        if idx < 0 or idx >= len(self._batch_clips):
            return

        clip = self._batch_clips[idx]
        if not clip["clip_dir"]:
            return

        self._save_clip_label(
            clip["clip_dir"], label_data["obj_id"],
            label_data["behavior"], label_data.get("color", "#cccccc"),
        )

        clip["status"] = "labeled"
        clip["objects"][str(label_data["obj_id"])] = {
            "behavior": label_data["behavior"],
            "color": label_data.get("color", "#cccccc"),
        }

        item = self._clip_queue_item_by_idx(idx)
        if item:
            self._update_clip_queue_item(item, clip)

        self._refresh_cls_annotation_stats()
        self._advance_to_next_unlabeled_clip()

    def _delete_selected_clips(self):
        selected = self.list_clip_queue.selectedItems()
        if not selected:
            return
        reply = QMessageBox.question(
            self, "Delete Clips",
            f"Delete {len(selected)} clip(s) from disk?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self._stop_clip_playback()
        self._cls_in_queue_mode = False
        self._cls_pending_clip_mode = False

        indices = sorted(
            [item.data(0, Qt.UserRole) for item in selected if item.data(0, Qt.UserRole) is not None],
            reverse=True,
        )
        next_row = min(indices) if indices else 0
        for idx in indices:
            if 0 <= idx < len(self._batch_clips):
                clip = self._batch_clips[idx]
                if clip.get("clip_dir"):
                    self._delete_clip_from_disk(clip["clip_dir"])
                self._batch_clips.pop(idx)

        # Rebuild queue list
        self.list_clip_queue.setSortingEnabled(False)
        self.list_clip_queue.clear()
        for idx, clip in enumerate(self._batch_clips):
            item = self._make_clip_queue_item(clip, idx)
            self.list_clip_queue.addTopLevelItem(item)
        self.list_clip_queue.setSortingEnabled(True)

        if self.list_clip_queue.topLevelItemCount() > 0:
            select_idx = min(next_row, self.list_clip_queue.topLevelItemCount() - 1)
            target = self._clip_queue_item_by_idx(select_idx)
            if target is not None:
                self.list_clip_queue.setCurrentItem(target)
        else:
            self.preview.setPixmap(QPixmap())

        self._refresh_cls_annotation_stats()

    def _delete_all_clips(self):
        if not self._batch_clips:
            return
        reply = QMessageBox.question(
            self, "Delete All Clips",
            f"Delete all {len(self._batch_clips)} clips from disk?\n"
            "This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self._stop_clip_playback()
        self._cls_in_queue_mode = False
        self._cls_pending_clip_mode = False

        for clip in self._batch_clips:
            if clip.get("clip_dir"):
                self._delete_clip_from_disk(clip["clip_dir"])

        self._batch_clips = []
        self.list_clip_queue.clear()
        self._refresh_cls_annotation_stats()

    def _clear_all_clip_labels(self):
        labeled = [c for c in self._batch_clips if c["status"] == "labeled"]
        if not labeled:
            return
        n_annotations = sum(
            1 for c in labeled
            for v in c.get("objects", {}).values()
            if v.get("behavior")
        )
        reply = QMessageBox.warning(
            self, "Clear All Labels",
            f"Are you sure you want to clear {n_annotations} annotation(s) "
            f"from {len(labeled)} clip(s)?\n\n"
            f"All behavior assignments will be removed.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        for idx, clip in enumerate(self._batch_clips):
            if clip["status"] != "labeled":
                continue
            for v in clip.get("objects", {}).values():
                v["behavior"] = None
                v["color"] = None
            clip["status"] = "pending"

            if clip.get("clip_dir"):
                meta_path = os.path.join(clip["clip_dir"], "meta.json")
                if os.path.isfile(meta_path):
                    with open(meta_path) as f:
                        meta = json.load(f)
                    for v in meta.get("objects", {}).values():
                        v["behavior"] = None
                        v["color"] = None
                    meta["status"] = "pending"
                    with open(meta_path, "w") as f:
                        json.dump(meta, f, indent=2)

                import glob
                for comp in glob.glob(os.path.join(clip["clip_dir"], "composite_obj*.png")):
                    os.remove(comp)

            item = self._clip_queue_item_by_idx(idx)
            if item:
                self._update_clip_queue_item(item, clip)

        self._refresh_cls_annotation_stats()
        self.status_bar.showMessage(
            f"Cleared labels from {len(labeled)} clip(s).", 3000
        )

    def _reextract_clips(self):
        """Re-run the selected mask model on all existing clip positions."""
        model_idx = self.combo_cls_model.currentIndex()
        if model_idx < 0 or model_idx >= len(getattr(self, "_cls_model_dirs", [])):
            QMessageBox.warning(self, "No Model", "Select a mask model first.")
            return
        existing = [c for c in self._batch_clips if c.get("clip_dir")]
        if not existing:
            QMessageBox.warning(
                self, "No Clips",
                "No clips to re-extract. Extract clips first.",
            )
            return

        # Count labeled clips for the prompt
        n_labeled = sum(1 for c in existing if c.get("status") == "labeled")
        n_total = len(existing)

        # Prompt: keep labels or reset?
        msg = QMessageBox(self)
        msg.setWindowTitle("Re-extract Clips")
        msg.setIcon(QMessageBox.Question)
        if n_labeled > 0:
            msg.setText(
                f"Re-run the mask model on {n_total} clip(s) "
                f"({n_labeled} labeled).\n\n"
                "This will regenerate all silhouette masks using the "
                "currently selected model.\n\n"
                "How should existing behavior labels be handled?"
            )
            btn_keep = msg.addButton("Keep Labels", QMessageBox.AcceptRole)
            btn_reset = msg.addButton("Reset to Pending", QMessageBox.DestructiveRole)
        else:
            msg.setText(
                f"Re-run the mask model on {n_total} clip(s)?\n\n"
                "This will regenerate all silhouette masks using the "
                "currently selected model."
            )
            btn_keep = None
            btn_reset = msg.addButton("Re-extract", QMessageBox.AcceptRole)
        btn_cancel = msg.addButton(QMessageBox.Cancel)
        msg.exec_()

        if msg.clickedButton() == btn_cancel:
            return
        keep_labels = btn_keep is not None and msg.clickedButton() == btn_keep

        # Collect positions and old labels from existing clips
        positions = []
        old_labels = []
        for clip in existing:
            source = clip.get("source_video")
            start = clip.get("start_frame")
            if source and start is not None:
                positions.append((source, start))
                if keep_labels and clip.get("status") == "labeled":
                    old_labels.append(clip.get("objects", {}))
                else:
                    old_labels.append({})

        if not positions:
            return

        # Delete old clip directories
        import shutil
        for clip in existing:
            clip_dir = clip.get("clip_dir")
            if clip_dir and os.path.isdir(clip_dir):
                shutil.rmtree(clip_dir)

        # Clear queue
        self._batch_clips.clear()
        self.list_clip_queue.clear()

        # Store re-extraction state for applying labels after
        self._reextract_old_labels = old_labels
        self._reextract_keep_labels = keep_labels

        # Build placeholder items
        model_dir = self._cls_model_dirs[model_idx]
        clips_base = self._clips_base_dir()
        os.makedirs(clips_base, exist_ok=True)
        clip_length = self.spin_cls_clip_length.value()
        confidence = self.spin_cls_confidence.value()
        max_det = self.spin_cls_max_det.value() or 100

        self.list_clip_queue.setSortingEnabled(False)
        for idx, (vpath, start) in enumerate(positions):
            clip_data = {
                "clip_dir": None,
                "clip_id": None,
                "source_video": vpath,
                "start_frame": start,
                "clip_length": clip_length,
                "status": "extracting",
                "objects": {},
            }
            self._batch_clips.append(clip_data)
            item = self._make_clip_queue_item(clip_data, idx)
            self.list_clip_queue.addTopLevelItem(item)
        self.list_clip_queue.setSortingEnabled(True)

        self.btn_batch_extract.setEnabled(False)
        self.btn_reextract_clips.setEnabled(False)
        self.lbl_cls_annotation_stats.setText(
            f"Re-extracting {len(positions)} clips..."
        )

        self._batch_queue_offset = 0
        self._batch_worker = _BatchClipExtractWorker(
            model_dir, positions, clip_length, confidence, max_det,
            clips_base, 1,  # restart numbering from 1
        )
        self._batch_worker.clip_ready.connect(self._on_batch_clip_ready)
        self._batch_worker.all_done.connect(self._on_reextract_done)
        self._batch_worker.error.connect(self._on_batch_error)
        self._batch_worker.start()

    def _on_reextract_done(self):
        """Called when re-extraction finishes — re-apply labels if requested."""
        self.btn_batch_extract.setEnabled(True)
        self.btn_reextract_clips.setEnabled(True)

        old_labels = getattr(self, "_reextract_old_labels", [])
        keep = getattr(self, "_reextract_keep_labels", False)

        if keep and old_labels:
            applied = 0
            for idx, clip in enumerate(self._batch_clips):
                if idx >= len(old_labels):
                    break
                saved_objs = old_labels[idx]
                if not saved_objs:
                    continue
                clip_dir = clip.get("clip_dir")
                if not clip_dir:
                    continue

                new_objects = clip.get("objects", {})
                # Map old labels to new objects by position
                old_items = [
                    (k, v) for k, v in saved_objs.items()
                    if v.get("behavior")
                ]
                new_keys = list(new_objects.keys())
                for i, (old_key, old_val) in enumerate(old_items):
                    if i < len(new_keys):
                        target_key = new_keys[i]
                        behavior = old_val["behavior"]
                        color = old_val.get("color")
                        self._save_clip_label(
                            clip_dir, target_key, behavior, color,
                        )
                        clip["objects"][target_key] = {
                            "behavior": behavior, "color": color,
                        }
                        clip["status"] = "labeled"
                        applied += 1

                # Update queue item display
                item = self._clip_queue_item_by_idx(idx)
                if item:
                    self._update_clip_queue_item(item, clip)

            self.status_bar.showMessage(
                f"Re-extraction complete. Restored {applied} label(s).", 5000
            )
        else:
            self.status_bar.showMessage(
                f"Re-extraction complete. {len(self._batch_clips)} clips ready for labeling.",
                5000,
            )

        self._reextract_old_labels = []
        self._reextract_keep_labels = False
        self._refresh_cls_annotation_stats()

    def _start_classifier_training(self):
        # Samples reference the clip on disk rather than a rendered composite.
        # The scene image is derived from masks.npz at training time, so the
        # representation can change without re-extracting or re-labeling
        # anything, and clips recorded before it existed still train.
        samples = []
        labels = []
        class_name_set = set()

        for clip in self._batch_clips:
            if clip["status"] != "labeled" or clip["clip_dir"] is None:
                continue
            if not os.path.isfile(os.path.join(clip["clip_dir"], "masks.npz")):
                continue
            for obj_id_str, obj_info in clip.get("objects", {}).items():
                beh = obj_info.get("behavior")
                if not beh:
                    continue
                samples.append({
                    "clip_dir": clip["clip_dir"],
                    "obj_id": int(obj_id_str),
                    "fps": float(clip.get("fps", 30.0)),
                    # The validation split holds out whole source videos.
                    "video": clip.get("source_video") or "",
                })
                class_name_set.add(beh)
                labels.append(beh)

        class_names = sorted(class_name_set)
        if len(class_names) < 2:
            QMessageBox.warning(
                self, "Insufficient Data",
                "Need at least 2 behavior categories among the labeled clips.\n"
                "Label more clips, and check that each clip folder still "
                "contains its masks.npz."
            )
            return

        label_indices = [class_names.index(l) for l in labels]

        from datetime import datetime
        backbone_tag = self.combo_cls_backbone.currentText().replace("-", "").replace(" ", "")
        n_clips = len(samples)
        run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{backbone_tag}_n={n_clips}"
        output_dir = os.path.join(
            self._project_dir, "action_classifier", "model", run_name
        )

        rot_idx = self.combo_cls_aug_rotation.currentIndex()
        aug_rotation = {0: 0, 1: 15, 2: 180}.get(rot_idx, 0)

        patience_val = self.spin_cls_patience.value()
        early_stop = patience_val < self.spin_cls_epochs.value()

        config = {
            "samples": samples,
            "labels": label_indices,
            "class_names": class_names,
            "epochs": self.spin_cls_epochs.value(),
            "lr": self.spin_cls_lr.value(),
            "batch_size": self.spin_cls_batch.value(),
            "val_split": self.spin_cls_val.value(),
            "augment": aug_rotation > 0,
            "aug_rotation": aug_rotation,
            "freeze_backbone": self.chk_cls_freeze.isChecked(),
            "early_stopping": early_stop,
            "patience": patience_val,
            "backbone": self.combo_cls_backbone.currentText(),
            "output_dir": output_dir,
        }

        self.btn_train_classifier.setEnabled(False)
        self.cls_train_progress.setMaximum(config["epochs"])
        self.cls_train_progress.setValue(0)
        self.cls_train_progress.setVisible(True)
        self.btn_cls_stop.setVisible(True)
        self.btn_cls_stop.setEnabled(True)
        self.lbl_cls_train_status.setText("Starting classifier training...")

        # Show loss plot in preview area
        self.preview.setVisible(False)
        self._info_row.setVisible(False)
        self._cls_nav_bar.setVisible(False)
        self._lbl_preview_title.setText("Training Preview")
        self._preview_title_row.setVisible(True)
        self._btn_toggle_training.setVisible(False)
        self._cls_training_viz_panel.setVisible(True)
        self._cls_loss_plot.reset(config["epochs"])
        self._cls_log_text.clear()

        self._cls_train_worker = _ClassifierTrainWorker(config)
        self._cls_train_worker.epoch_done.connect(self._on_cls_train_epoch)
        self._cls_train_worker.log_message.connect(self._on_cls_train_log)
        self._cls_train_worker.finished.connect(self._on_cls_train_finished)
        self._cls_train_worker.error.connect(self._on_cls_train_error)
        self._cls_train_worker.start()

    def _on_cls_train_log(self, msg):
        print(msg)
        self._cls_log_text.append(msg)
        self._cls_log_text.verticalScrollBar().setValue(
            self._cls_log_text.verticalScrollBar().maximum()
        )
        self.lbl_cls_train_status.setText(msg.replace("[Classifier] ", ""))

    def _copy_seg_train_log(self):
        from PyQt5.QtWidgets import QApplication
        text = self._seg_log_text.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.status_bar.showMessage("Training logs copied to clipboard.", 3000)

    def _copy_cls_train_log(self):
        from PyQt5.QtWidgets import QApplication
        text = self._cls_log_text.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.status_bar.showMessage("Training logs copied to clipboard.", 3000)

    def _copy_infer_log(self):
        from PyQt5.QtWidgets import QApplication
        text = self._infer_log_text.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.status_bar.showMessage("Inference logs copied to clipboard.", 3000)

    def _on_infer_log(self, line: str):
        self._infer_log_text.append(line)
        sb = self._infer_log_text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _stop_cls_training(self):
        if hasattr(self, "_cls_train_worker") and self._cls_train_worker is not None and self._cls_train_worker.isRunning():
            self._cls_train_worker.request_stop()
            self.btn_cls_stop.setEnabled(False)
            self.lbl_cls_train_status.setText("Stopping training after current epoch...")

    def _on_cls_train_epoch(self, epoch, train_loss, val_loss, val_acc):
        self.cls_train_progress.setValue(epoch)
        self._cls_loss_plot.add_point(epoch, train_loss, val_loss, val_acc)
        parts = [f"Epoch {epoch}/{self.spin_cls_epochs.value()}",
                 f"train loss: {train_loss:.4f}"]
        if val_loss > 0:
            parts.append(f"val loss: {val_loss:.4f}")
        if val_acc > 0:
            parts.append(f"val acc: {val_acc:.1%}")
        self.lbl_cls_train_status.setText("  —  ".join(parts))

    def _on_cls_train_finished(self, summary):
        self.cls_train_progress.setVisible(False)
        self.btn_cls_stop.setVisible(False)
        self.btn_train_classifier.setEnabled(True)

        n_epochs = summary.get("epochs_trained", 0)
        best_loss = summary.get("best_val_loss")
        classes = summary.get("class_names", [])
        msg = f"Training complete — {n_epochs} epochs, {len(classes)} classes"
        if best_loss is not None:
            msg += f", best val loss: {best_loss:.4f}"
        self.lbl_cls_train_status.setText(msg)

        output_dir = summary.get("output_dir", "")
        self.status_bar.showMessage(
            f"Classifier saved to {output_dir}", 10000
        )

        # Restore preview area (keep loss plot visible until user navigates away)
        self._lbl_preview_title.setText("Training Complete")
        self._cls_train_worker = None

    def _on_cls_train_error(self, msg):
        self.cls_train_progress.setVisible(False)
        self.btn_cls_stop.setVisible(False)
        self.btn_train_classifier.setEnabled(True)
        self.lbl_cls_train_status.setText(f"Training error: {msg}")

        # Restore preview
        self._cls_training_viz_panel.setVisible(False)
        self._btn_toggle_training.setVisible(False)
        self.preview.setVisible(True)
        self._cls_nav_bar.setVisible(True)

        QMessageBox.critical(self, "Classifier Training Error", msg)

    # ==================================================================
    # Tracking
    # ==================================================================
    # -- Model discovery: project models + external (browsed) models --------
    #
    # Models are standalone artifacts: everything inference needs lives in the
    # run folder (weights + training_config.json with categories). The combos
    # therefore also list models browsed from *other* projects, persisted
    # globally in QSettings, so a trained model can be pointed at novel data.

    _EXT_TRACK_KEY = "external_track_models"
    _EXT_BEHAVIOR_KEY = "external_behavior_models"
    _BROWSE_LABEL = "Browse for model folder…"

    @staticmethod
    def _is_track_model_dir(d: str) -> bool:
        return os.path.isdir(d) and (
            os.path.exists(os.path.join(d, "weights_best.pt"))
            or os.path.exists(os.path.join(d, "weights.pt"))
        )

    @staticmethod
    def _is_behavior_model_dir(d: str) -> bool:
        return (
            os.path.isfile(os.path.join(d, "classifier_config.json"))
            and os.path.isfile(os.path.join(d, "best_classifier.pth"))
        )

    def _external_models(self, key: str, validator) -> List[str]:
        stored = self._settings().value(key, [], type=list) or []
        return [p for p in stored if isinstance(p, str) and validator(p)]

    def _remember_external_model(self, key: str, path: str):
        s = self._settings()
        stored = s.value(key, [], type=list) or []
        stored = [p for p in stored if p != path]
        stored.insert(0, path)
        s.setValue(key, stored[:20])

    @staticmethod
    def _track_model_label(run_dir: str, external: bool = False) -> str:
        entry = os.path.basename(run_dir)
        label = entry
        config_path = os.path.join(run_dir, "training_config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                arch = cfg.get("architecture", "maskrcnn")
                cats = cfg.get("categories", {})
                cat_names = list(cats.values()) if isinstance(cats, dict) else cats
                cat_str = ", ".join(str(c) for c in cat_names) if cat_names else "?"
                if arch == "yolov11-seg":
                    variant = cfg.get("model_variant", "yolo11n-seg")
                    label = f"{entry}  [YOLO {variant}: {cat_str}]"
                else:
                    backbone = cfg.get("backbone", "?")
                    label = f"{entry}  [{backbone}: {cat_str}]"
            except Exception:
                pass
        if external:
            label += "  (external)"
        return label

    def _refresh_model_list(self):
        self.combo_track_model.blockSignals(True)
        self.combo_track_model.clear()
        self._track_model_dirs = []

        n_project = 0
        if self._project_dir:
            models_root = os.path.join(self._project_dir, "models")
            if os.path.isdir(models_root):
                for entry in sorted(os.listdir(models_root)):
                    run_dir = os.path.join(models_root, entry)
                    if not self._is_track_model_dir(run_dir):
                        continue
                    self.combo_track_model.addItem(self._track_model_label(run_dir))
                    self._track_model_dirs.append(run_dir)
                    n_project += 1

        for run_dir in self._external_models(
            self._EXT_TRACK_KEY, self._is_track_model_dir
        ):
            if run_dir in self._track_model_dirs:
                continue
            self.combo_track_model.addItem(
                self._track_model_label(run_dir, external=True)
            )
            self._track_model_dirs.append(run_dir)

        # Browse entry is always last; None marks it in the parallel dir list.
        self.combo_track_model.addItem(self._BROWSE_LABEL)
        self._track_model_dirs.append(None)

        real = [d for d in self._track_model_dirs if d is not None]
        if not real:
            self.combo_track_model.setCurrentIndex(-1)
            self.lbl_track_model_info.setText(
                "No trained models — train one, or Browse for a model "
                "folder from another project."
            )
        else:
            # Default to the newest project model, else the first external.
            sel = n_project - 1 if n_project else 0
            self.combo_track_model.setCurrentIndex(sel)
        self.combo_track_model.blockSignals(False)
        if real:
            self._on_track_model_changed(self.combo_track_model.currentIndex())
        self._fit_combo_popup(self.combo_track_model)
        self._update_tracking_button_state()

    def _browse_external_track_model(self):
        prev = getattr(self, "_prev_track_model_idx", -1)
        d = QFileDialog.getExistingDirectory(self, "Select Model Folder")
        if d and self._is_track_model_dir(d):
            self._remember_external_model(self._EXT_TRACK_KEY, d)
            self._refresh_model_list()
            if d in self._track_model_dirs:
                self.combo_track_model.setCurrentIndex(
                    self._track_model_dirs.index(d)
                )
            return
        if d:
            QMessageBox.warning(
                self, "Not a Model Folder",
                "That folder has no weights_best.pt / weights.pt.\n"
                "Select a training run folder (e.g. <project>/models/<run>)."
            )
        # Cancelled or invalid: restore the previous selection.
        self.combo_track_model.blockSignals(True)
        self.combo_track_model.setCurrentIndex(prev)
        self.combo_track_model.blockSignals(False)
        self._update_tracking_button_state()

    @staticmethod
    def _fit_combo_popup(combo: QComboBox):
        fm = combo.fontMetrics()
        max_w = 0
        for i in range(combo.count()):
            w = fm.horizontalAdvance(combo.itemText(i))
            if w > max_w:
                max_w = w
        combo.view().setMinimumWidth(max_w + 30)

    def _on_track_model_changed(self, index: int):
        if index < 0 or index >= len(getattr(self, "_track_model_dirs", [])):
            self.lbl_track_model_info.setText("No model selected")
            return
        run_dir = self._track_model_dirs[index]
        if run_dir is None:  # "Browse…" sentinel
            self._browse_external_track_model()
            return
        self._prev_track_model_idx = index
        config_path = os.path.join(run_dir, "training_config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                cats = cfg.get("categories", {})
                cat_names = list(cats.values()) if isinstance(cats, dict) else cats
                arch = cfg.get("architecture", "maskrcnn")
                if arch == "yolov11-seg":
                    variant = cfg.get("model_variant", "yolo11n-seg")
                    imgsz = cfg.get("imgsz", 640)
                    self.lbl_track_model_info.setText(
                        f"Path: {run_dir}\n"
                        f"Architecture: YOLO ({variant})  |  "
                        f"Classes: {', '.join(str(c) for c in cat_names) if cat_names else '?'}  |  "
                        f"Image size: {imgsz}px"
                    )
                    self.combo_track_resolution.setItemText(0, f"Trained ({imgsz}px)")
                    # YOLO should default to its trained resolution for best accuracy
                    self.combo_track_resolution.setCurrentIndex(0)
                    # YOLO produces masks at negligible cost — always enable
                    self.chk_track_masks.setChecked(True)
                    self.chk_track_masks.setEnabled(False)
                    self.chk_track_masks.setToolTip(
                        "Masks are always enabled for YOLO models (no speed penalty).\n\n"
                        "Centroids are computed from mask pixels, contour outlines\n"
                        "are drawn on the tracked video, and mask_area in the CSV\n"
                        "reflects actual pixel area."
                    )
                else:
                    max_sz = cfg.get("max_size", 800)
                    self.lbl_track_model_info.setText(
                        f"Path: {run_dir}\n"
                        f"Architecture: Mask R-CNN ({cfg.get('backbone', '?')})  |  "
                        f"Classes: {', '.join(str(c) for c in cat_names) if cat_names else '?'}  |  "
                        f"Min size: {cfg.get('min_size', '?')}"
                    )
                    self.combo_track_resolution.setItemText(0, f"Trained ({max_sz}px)")
                    # Mask R-CNN: user can choose (masks add ~48% cost)
                    self.chk_track_masks.setEnabled(True)
                    self.chk_track_masks.setToolTip(
                        "Controls whether the model predicts pixel-level masks.\n\n"
                        "ON: the model generates a silhouette mask for each detection.\n"
                        "  • Centroids are computed from mask pixels (more accurate).\n"
                        "  • Contour outlines are drawn on the tracked video.\n"
                        "  • mask_area in the CSV reflects actual pixel area.\n"
                        "  • ~2x slower for Mask R-CNN models.\n\n"
                        "OFF: only bounding boxes are used.\n"
                        "  • Centroids are computed from box centers.\n"
                        "  • Rectangles are drawn on the tracked video.\n"
                        "  • mask_area in the CSV reflects box area.\n"
                        "  • Faster inference."
                    )
            except Exception:
                self.lbl_track_model_info.setText(f"Path: {run_dir}")
                self.combo_track_resolution.setItemText(0, "Trained (default)")
        else:
            self.lbl_track_model_info.setText(f"Path: {run_dir}")
            self.combo_track_resolution.setItemText(0, "Trained (default)")
        self._update_tracking_button_state()

    # -- Behavior Classification helpers --

    def _on_behavior_cls_toggled(self, enabled: bool):
        self._behavior_cls_container.setVisible(enabled)

    @staticmethod
    def _behavior_model_label(run_dir: str, external: bool = False) -> str:
        entry = os.path.basename(run_dir)
        label = entry
        try:
            with open(os.path.join(run_dir, "classifier_config.json")) as f:
                cfg = json.load(f)
            classes = cfg.get("class_names", [])
            backbone = cfg.get("backbone", "?")
            n_cls = cfg.get("n_classes", len(classes))
            cls_str = ", ".join(classes) if classes else "?"
            label = f"{entry}  [{backbone}: {n_cls} classes — {cls_str}]"
        except Exception:
            pass
        if external:
            label += "  (external)"
        return label

    def _refresh_classifier_model_list(self):
        # NOTE: uses _behavior_model_dirs, NOT _cls_model_dirs — the Behavior
        # tab's segmentation-model combo owns that list; sharing it meant the
        # two tabs could silently swap each other's model paths.
        self.combo_behavior_model.blockSignals(True)
        self.combo_behavior_model.clear()
        self._behavior_model_dirs = []

        n_project = 0
        if self._project_dir:
            cls_root = os.path.join(self._project_dir, "action_classifier", "model")
            if os.path.isdir(cls_root):
                for entry in sorted(os.listdir(cls_root)):
                    run_dir = os.path.join(cls_root, entry)
                    if not self._is_behavior_model_dir(run_dir):
                        continue
                    self.combo_behavior_model.addItem(
                        self._behavior_model_label(run_dir)
                    )
                    self._behavior_model_dirs.append(run_dir)
                    n_project += 1

        for run_dir in self._external_models(
            self._EXT_BEHAVIOR_KEY, self._is_behavior_model_dir
        ):
            if run_dir in self._behavior_model_dirs:
                continue
            self.combo_behavior_model.addItem(
                self._behavior_model_label(run_dir, external=True)
            )
            self._behavior_model_dirs.append(run_dir)

        self.combo_behavior_model.addItem(self._BROWSE_LABEL)
        self._behavior_model_dirs.append(None)

        real = [d for d in self._behavior_model_dirs if d is not None]
        if not real:
            self.combo_behavior_model.setCurrentIndex(-1)
            self.lbl_behavior_model_info.setText(
                "No classifier models — train one in the Behavior tab, "
                "or Browse for one from another project."
            )
            self.chk_behavior_cls.setChecked(False)
            self.chk_behavior_cls.setEnabled(False)
        else:
            self.chk_behavior_cls.setEnabled(True)
            sel = n_project - 1 if n_project else 0
            self.combo_behavior_model.setCurrentIndex(sel)
        self.combo_behavior_model.blockSignals(False)
        if real:
            self._on_behavior_model_changed(
                self.combo_behavior_model.currentIndex()
            )
            self._on_behavior_cls_toggled(self.chk_behavior_cls.isChecked())
        self._fit_combo_popup(self.combo_behavior_model)

    def _on_behavior_model_changed(self, index: int):
        dirs = getattr(self, "_behavior_model_dirs", [])
        if index < 0 or index >= len(dirs):
            return
        run_dir = dirs[index]
        if run_dir is None:  # "Browse…" sentinel
            self._browse_external_behavior_model()
            return
        self._prev_behavior_model_idx = index
        try:
            with open(os.path.join(run_dir, "classifier_config.json")) as f:
                cfg = json.load(f)
            classes = cfg.get("class_names", [])
            self.lbl_behavior_model_info.setText(
                f"Classes: {', '.join(classes)}  |  "
                f"Backbone: {cfg.get('backbone', '?')}"
            )
        except Exception:
            self.lbl_behavior_model_info.setText(f"Path: {run_dir}")

    def _browse_external_behavior_model(self):
        prev = getattr(self, "_prev_behavior_model_idx", -1)
        d = QFileDialog.getExistingDirectory(self, "Select Classifier Model Folder")
        if d and self._is_behavior_model_dir(d):
            self._remember_external_model(self._EXT_BEHAVIOR_KEY, d)
            self._refresh_classifier_model_list()
            if d in self._behavior_model_dirs:
                self.combo_behavior_model.setCurrentIndex(
                    self._behavior_model_dirs.index(d)
                )
            return
        if d:
            QMessageBox.warning(
                self, "Not a Classifier Folder",
                "That folder has no classifier_config.json / best_classifier.pth.\n"
                "Select a run folder (e.g. <project>/action_classifier/model/<run>)."
            )
        self.combo_behavior_model.blockSignals(True)
        self.combo_behavior_model.setCurrentIndex(prev)
        self.combo_behavior_model.blockSignals(False)

    def _add_tracking_videos(self):
        had_none = self.list_track_videos.count() == 0
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Videos", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm);;All Files (*)",
        )
        for f in files:
            self.list_track_videos.addItem(os.path.basename(f))
            self.list_track_videos.item(
                self.list_track_videos.count() - 1
            ).setData(Qt.UserRole, f)
        self._update_tracking_button_state()
        if had_none and self.list_track_videos.count() > 0:
            self.list_track_videos.setCurrentRow(0)

    def _add_tracking_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Video Folder")
        if not folder:
            return
        had_none = self.list_track_videos.count() == 0
        for fname in sorted(os.listdir(folder)):
            if Path(fname).suffix.lower() in VIDEO_EXTENSIONS:
                full = os.path.join(folder, fname)
                self.list_track_videos.addItem(fname)
                self.list_track_videos.item(
                    self.list_track_videos.count() - 1
                ).setData(Qt.UserRole, full)
        self._update_tracking_button_state()
        if had_none and self.list_track_videos.count() > 0:
            self.list_track_videos.setCurrentRow(0)

    def _clear_tracking_videos(self):
        self.list_track_videos.clear()
        self._update_tracking_button_state()

    def _open_exits(self):
        """The Exits window on the cameras of the queued videos (or of a folder chosen now)."""
        from .mtt_exits import cameras_in
        from .mtt_exits_editor import ExitsWindow
        videos = [self.list_track_videos.item(i).data(Qt.UserRole)
                  for i in range(self.list_track_videos.count())]
        videos = [v for v in videos if v]
        if not videos:
            folder = QFileDialog.getExistingDirectory(self, "Video folder(s) to draw exits for")
            if not folder:
                return
            videos = [folder]
        cams = cameras_in(videos)
        if not cams:
            QMessageBox.information(self, "Exits", "No videos found.")
            return
        w = getattr(self, "_exits_window", None)
        if w is not None and w.isVisible():
            w.close()
        self._exits_window = ExitsWindow(cams)
        self._exits_window.show()
        self._exits_window.raise_()

    def _update_tracking_button_state(self):
        idx = self.combo_track_model.currentIndex()
        dirs = getattr(self, "_track_model_dirs", [])
        has_model = 0 <= idx < len(dirs) and dirs[idx] is not None
        has_videos = self.list_track_videos.count() > 0
        self.btn_start_tracking.setEnabled(has_model and has_videos)

    def _start_tracking(self):
        model_idx = self.combo_track_model.currentIndex()
        if (model_idx < 0 or model_idx >= len(self._track_model_dirs)
                or self._track_model_dirs[model_idx] is None):
            QMessageBox.warning(self, "No Model", "Select a trained model first.")
            return
        if self.list_track_videos.count() == 0:
            QMessageBox.warning(self, "No Videos", "Add videos to the queue first.")
            return

        model_dir = self._track_model_dirs[model_idx]
        video_paths = []
        for i in range(self.list_track_videos.count()):
            video_paths.append(self.list_track_videos.item(i).data(Qt.UserRole))

        # A folder holding only the ROI Tool's drawing is not a track: it is kept and tracked into without asking.
        from .mtt_runs import has_tracking_output, move_tracking_aside
        existing = [os.path.basename(vp) for vp in video_paths if has_tracking_output(vp)]

        if existing:
            names = "\n".join(f"  • {n}" for n in existing)
            reply = QMessageBox.question(
                self,
                "Existing Results Found",
                f"The following video(s) already have MaskTracker output:\n\n"
                f"{names}\n\n"
                f"Re-tracking moves the old tracking files to _TO_DELETE_tracking/ "
                f"beside each video; the MaskTracker folder and its ROI drawing stay.\n\n"
                f"Re-track these videos?",
                QMessageBox.Yes | QMessageBox.Cancel,
            )
            if reply != QMessageBox.Yes:
                return

            for vp in video_paths:
                move_tracking_aside(vp)

            roi_existing = []
            for vp in video_paths:
                stem = Path(vp).stem
                parent = Path(vp).parent
                for suffix in (f"{stem}_roiAnalysis", f"{stem}_roiAnalysis_SLEAP"):
                    roi_dir = parent / suffix
                    if roi_dir.is_dir() and any(roi_dir.iterdir()):
                        roi_existing.append(os.path.basename(vp))
                        break
            if roi_existing:
                roi_names = "\n".join(f"  • {n}" for n in roi_existing)
                roi_reply = QMessageBox.question(
                    self,
                    "ROI Analysis Found",
                    f"The following video(s) also have ROI analysis in a "
                    f"separate folder based on the previous tracking data:\n\n"
                    f"{roi_names}\n\n"
                    f"Clear the previous ROI analysis?\n"
                    f"(It will be invalid after re-tracking.)",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if roi_reply == QMessageBox.Yes:  # moved aside, not deleted
                    for vp in video_paths:
                        stem = Path(vp).stem
                        parent = Path(vp).parent
                        for suffix in (f"{stem}_roiAnalysis", f"{stem}_roiAnalysis_SLEAP"):
                            roi_dir = parent / suffix
                            if roi_dir.is_dir():
                                from datetime import datetime
                                aside = parent / "_TO_DELETE_tracking" / suffix
                                if aside.exists():
                                    aside = aside.with_name(
                                        f"{suffix}_{datetime.now():%Y%m%d_%H%M%S}")
                                aside.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(roi_dir), str(aside))

        combo_text = self.combo_track_device.currentText()
        if combo_text.startswith("Auto"):
            device = "auto"
        elif combo_text == "CPU":
            device = "cpu"
        elif combo_text.startswith("CUDA"):
            device = "cuda"
        elif combo_text.startswith("MPS"):
            device = "mps"
        else:
            device = "auto"

        disappear_text = self.combo_track_disappear.currentText()
        max_disappear = (0 if disappear_text == "Never" else
                         -1 if disappear_text == "Auto" else int(disappear_text))

        match_text = self.combo_track_matching.currentText()
        matching_algo = "greedy" if match_text.startswith("Greedy") else "hungarian"

        res_text = self.combo_track_resolution.currentText()
        inference_size = 0 if res_text.startswith("Trained") else int(res_text.replace("px", ""))

        config_dict = {
            "confidence_threshold": self.spin_track_confidence.value(),
            "max_detections": self.spin_track_max_det.value() or 100,
            "max_disappeared_frames": max_disappear,
            "iou_match_threshold": self.spin_track_iou.value(),
            "matching_algorithm": matching_algo,
            "inference_size": inference_size,
            "use_masks": self.chk_track_masks.isChecked(),
            "device": device,
            "save_masks": self.chk_save_masks.isChecked(),
            "frame_step": self.spin_track_step.value(),
            "linker": ("centroid" if self.combo_track_linker.currentText().startswith("Centroid")
                       else "bytetrack"),
        }
        config_dict.update(getattr(self, "_track_linker_extra", {}) or {})

        if self.chk_behavior_cls.isChecked():
            config_dict["use_masks"] = True

        self._track_video_paths = video_paths
        self._track_videos_done = 0
        self._track_total_videos = len(video_paths)
        self.list_track_results.clear()

        self.btn_start_tracking.setEnabled(False)
        self.btn_track_pause.setVisible(True)
        self.btn_track_pause.setText("Pause")
        self.btn_track_stop.setVisible(True)
        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.track_queue_progress.setMaximum(self._track_total_videos)
        self.track_queue_progress.setValue(0)
        self.track_queue_progress.setVisible(self._track_total_videos > 1)
        self.lbl_track_status.setText(
            f"Processing video 1 of {self._track_total_videos}: "
            f"{os.path.basename(video_paths[0])}"
        )

        self.preview.setEnabled(False)

        classifier_dir = None
        if self.chk_behavior_cls.isChecked():
            cls_idx = self.combo_behavior_model.currentIndex()
            dirs = getattr(self, "_behavior_model_dirs", [])
            if 0 <= cls_idx < len(dirs) and dirs[cls_idx] is not None:
                classifier_dir = dirs[cls_idx]
            else:
                QMessageBox.warning(
                    self, "No Classifier Model",
                    "Behavior classification is enabled but no classifier model\n"
                    "is selected. Train a model in the Behavior tab first,\n"
                    "or uncheck 'Enable behavior classification'."
                )
                return

        if self.chk_parallel_videos.isChecked() and len(video_paths) > 1:
            self._start_parallel_tracking(video_paths, model_dir, config_dict,
                                          classifier_dir)
            return
        self._track_parallel = False

        self._inference_worker = InferenceWorker(
            video_paths, model_dir, config_dict,
            classifier_dir=classifier_dir,
            nc_threshold=self.spin_nc_threshold.value(),
            cls_window=self.spin_cls_window.value(),
            show_preview=self.chk_inference_preview.isChecked(),
            min_bout=self.spin_min_bout.value(),
            uncertain_gap=self.spin_uncertain_gap.value(),
            create_tracked_video=self.chk_create_tracked_video.isChecked(),
        )
        self._inference_worker.progress.connect(self._on_tracking_progress)
        self._inference_worker.frame_ready.connect(self._on_tracking_frame)
        self._inference_worker.video_finished.connect(self._on_video_finished)
        self._inference_worker.all_done.connect(self._on_all_tracking_done)
        self._inference_worker.error.connect(self._on_tracking_error)
        self._inference_worker.log.connect(self._on_infer_log)

        self._infer_log_text.clear()
        self._infer_log_panel.setVisible(True)
        self._inference_worker.start()

    def _launch_inference(self, args, _waited: float = 0.0):
        """--infer: fill the Inference tab from the command line and run it.

        Waits for the hardware probe first, since it sets the device and mask
        defaults; never stops at a dialog (videos with output are left out).
        """
        probe = getattr(self, "_sysprofile_worker", None)
        if probe is not None and probe.isRunning() and _waited < 30:
            QTimer.singleShot(250, lambda: self._launch_inference(args, _waited + 0.25))
            return
        # The tab fills its model list when shown.
        self.tab_widget.setCurrentIndex(self._inference_tab_idx)
        self._refresh_model_list()
        settings = inference_settings(args)
        model = args.infer_model or settings.get("model_dir")
        if model:
            if not self._select_track_model(model):
                print(f"[MTT] --infer-model is not a trained model folder: {model}", flush=True)
                return
        from .mtt_runs import find_track_videos
        videos = []
        for item in args.infer:
            if os.path.exists(item):
                videos += find_track_videos([item])
            else:
                print(f"[MTT] --infer: no such video or folder: {item}", flush=True)
        from .mtt_runs import has_tracking_output
        todo = [v for v in videos if not has_tracking_output(v)]
        if len(todo) < len(videos):
            print(f"[MTT] --infer: {len(videos) - len(todo)} video(s) already have "
                  f"output, left out", flush=True)
        if not todo:
            print("[MTT] --infer: nothing to track", flush=True)
            return
        self.list_track_videos.clear()
        for v in todo:
            self.list_track_videos.addItem(os.path.basename(v))
            self.list_track_videos.item(self.list_track_videos.count() - 1).setData(
                Qt.UserRole, v)
        applied = self._apply_inference_settings(settings)
        if applied:
            print(f"[MTT] inference settings: {', '.join(applied)}", flush=True)
        self._quit_when_done = bool(getattr(args, "quit_when_done", False))
        self.tab_widget.setCurrentIndex(self._inference_tab_idx)
        self._update_tracking_button_state()
        print(f"[MTT] --infer: {len(todo)} video(s)", flush=True)
        self._start_tracking()

    def _select_track_model(self, model_dir: str) -> bool:
        """Pick this model in the Inference tab, adding it for this session if
        it is not one of the project's (nothing is saved)."""
        want = os.path.normcase(os.path.normpath(model_dir))
        hits = [k for k, d in enumerate(self._track_model_dirs)
                if d and os.path.normcase(os.path.normpath(d)) == want]
        if not hits:
            if not self._is_track_model_dir(model_dir):
                return False
            k = max(0, len(self._track_model_dirs) - 1)      # before the Browse entry
            self.combo_track_model.insertItem(k, self._track_model_label(model_dir, external=True))
            self._track_model_dirs.insert(k, model_dir)
            hits = [k]
        self.combo_track_model.setCurrentIndex(hits[0])
        return True

    def _apply_inference_settings(self, d: dict) -> List[str]:
        """Put settings (mask_tracker_cli.inference_settings) into the Inference
        tab, so the tab shows what the run uses. Returns what was set."""
        applied = []

        def note(k):
            applied.append(f"{k}={d[k]}")

        if "max_detections" in d:
            self.spin_track_max_det.setValue(int(d["max_detections"]))
            note("max_detections")
        if "confidence_threshold" in d:
            self.spin_track_confidence.setValue(float(d["confidence_threshold"]))
            note("confidence_threshold")
        if "max_disappeared_frames" in d:
            md = int(d["max_disappeared_frames"])
            text = "Never" if md == 0 else ("Auto" if md < 0 else str(md))
            if self.combo_track_disappear.findText(text) < 0:
                self.combo_track_disappear.addItem(text)
            self.combo_track_disappear.setCurrentText(text)
            note("max_disappeared_frames")
        if "iou_match_threshold" in d:
            self.spin_track_iou.setValue(float(d["iou_match_threshold"]))
            note("iou_match_threshold")
        if "frame_step" in d:
            self.spin_track_step.setValue(max(1, int(d["frame_step"] or 1)))
            note("frame_step")
        if "matching_algorithm" in d:
            for i in range(self.combo_track_matching.count()):
                if self.combo_track_matching.itemText(i).lower().startswith(d["matching_algorithm"]):
                    self.combo_track_matching.setCurrentIndex(i)
            note("matching_algorithm")
        if "linker" in d:
            self.combo_track_linker.setCurrentIndex(1 if str(d["linker"]).lower() == "centroid" else 0)
            note("linker")
        # Not on the tab: kept for the run (activity_gate: see MaskInferenceConfig).
        for key in ("gate_px", "two_pass_conf", "iou_weight", "motion", "takeover", "activity_gate"):
            if key in d:
                self._track_linker_extra[key] = d[key]
                note(key)
        if "inference_size" in d:
            size = int(d["inference_size"] or 0)
            text = None
            for i in range(self.combo_track_resolution.count()):
                t = self.combo_track_resolution.itemText(i)
                if (size == 0 and t.startswith("Trained")) or t == f"{size}px":
                    text = t
            if text is None:
                text = f"{size}px"
                self.combo_track_resolution.addItem(text)
            self.combo_track_resolution.setCurrentText(text)
            note("inference_size")
        if "device" in d:
            names = {"auto": "Auto", "cpu": "CPU", "cuda": "CUDA", "mps": "MPS"}
            want = names.get(str(d["device"]).lower(), "Auto")
            for i in range(self.combo_track_device.count()):
                if self.combo_track_device.itemText(i).startswith(want):
                    self.combo_track_device.setCurrentIndex(i)
            note("device")
        for key, box in (("use_masks", self.chk_track_masks),
                         ("save_masks", self.chk_save_masks),
                         ("create_tracked_video", self.chk_create_tracked_video),
                         ("show_preview", self.chk_inference_preview)):
            if key in d:
                box.setChecked(bool(d[key]))
                note(key)
        if "classifier_dir" in d:
            cdir = d["classifier_dir"]
            if not cdir:
                self.chk_behavior_cls.setChecked(False)
            else:
                self._refresh_classifier_model_list()
                want = os.path.normcase(os.path.normpath(cdir))
                hits = [k for k, x in enumerate(self._behavior_model_dirs)
                        if x and os.path.normcase(os.path.normpath(x)) == want]
                if not hits and self._is_behavior_model_dir(cdir):
                    k = max(0, len(self._behavior_model_dirs) - 1)
                    self.combo_behavior_model.insertItem(k, os.path.basename(os.path.normpath(cdir)))
                    self._behavior_model_dirs.insert(k, cdir)
                    hits = [k]
                if hits:
                    self.chk_behavior_cls.setChecked(True)
                    self.combo_behavior_model.setCurrentIndex(hits[0])
                else:
                    print(f"[MTT] not a behavior classifier folder: {cdir}", flush=True)
            note("classifier_dir")
        for key, spin in (("nc_threshold", self.spin_nc_threshold),
                          ("cls_window", self.spin_cls_window),
                          ("min_bout", self.spin_min_bout),
                          ("uncertain_gap", self.spin_uncertain_gap)):
            if key in d:
                spin.setValue(type(spin.value())(d[key]))
                note(key)
        if "parallel" in d:
            self.chk_parallel_videos.setChecked(True)
            self.spin_parallel_videos.setValue(0 if d["parallel"] == "auto" else int(d["parallel"]))
            note("parallel")
        return applied

    def _start_parallel_tracking(self, video_paths, model_dir, config_dict,
                                 classifier_dir):
        """Track the queue several videos at a time (mask_tracker_parallel),
        with a tile per running video in the preview pane."""
        import time as _time
        from .mask_tracker_parallel import auto_worker_count
        n = self.spin_parallel_videos.value()
        if n == 0:
            n, why = auto_worker_count(len(video_paths), config_dict.get("device", "auto"))
        else:
            n = min(n, len(video_paths))
            why = f"{n} at once (set by hand)"
        opts = {
            "classifier_dir": classifier_dir,
            "nc_threshold": self.spin_nc_threshold.value(),
            "cls_window": self.spin_cls_window.value(),
            "min_bout": self.spin_min_bout.value(),
            "uncertain_gap": self.spin_uncertain_gap.value(),
            "create_tracked_video": self.chk_create_tracked_video.isChecked(),
            "show_preview": self.chk_inference_preview.isChecked(),
            "auto_reason": why,
        }
        self._track_parallel = True
        self._track_parallel_t0 = _time.time()
        self._track_parallel_frames = 0
        self._track_parallel_failed = 0
        w = ParallelInferenceWorker(video_paths, model_dir, config_dict, n, opts)
        self._inference_worker = w
        self._infer_grid.set_slots(w.n_workers)
        self._infer_grid.lbl_summary.setText(f"Tracking {len(video_paths)} videos, {why}")
        w.video_started.connect(self._infer_grid.video_started)
        w.video_progress.connect(self._infer_grid.video_progress)
        w.video_progress.connect(self._on_parallel_progress)
        w.video_frame.connect(self._on_parallel_frame)
        w.video_failed.connect(self._on_parallel_failed)
        w.worker_exited.connect(self._infer_grid.worker_exited)
        w.video_finished.connect(self._on_video_finished)
        w.all_done.connect(self._on_all_tracking_done)
        w.error.connect(self._on_tracking_error)
        w.log.connect(self._on_infer_log)

        self.track_progress.setVisible(False)
        self.track_queue_progress.setVisible(True)
        self.lbl_track_status.setText(f"Tracking {len(video_paths)} videos, {why}")
        self._show_infer_grid(True)
        self._infer_log_text.clear()
        self._infer_log_panel.setVisible(True)
        print(f"[MTT Parallel] {why}", flush=True)
        w.start()

    def _show_infer_grid(self, on: bool):
        """The tile grid in the preview's place (on the Inference tab) or not."""
        self._infer_grid_on = on
        here = self.tab_widget.currentIndex() == self._inference_tab_idx
        self._infer_grid.setVisible(on and here)
        if here:
            self.preview.setVisible(not on)

    def _on_parallel_progress(self, slot: int, frame: int, total: int, fps: float):
        w = self._inference_worker
        running = len(w.fps) if hasattr(w, "fps") else 0
        all_fps = w.total_fps() if hasattr(w, "total_fps") else 0.0
        failed = getattr(self, "_track_parallel_failed", 0)
        text = (f"{self._track_videos_done} of {self._track_total_videos} done · "
                f"{running} running · {all_fps:.0f} fps in all")
        if failed:
            text += f" · {failed} failed"
        self.lbl_track_status.setText(text)
        self.lbl_tracking_info.setText(text)

    def _on_parallel_frame(self, slot: int, rgb, frame: int):
        if self.tab_widget.currentIndex() == self._inference_tab_idx:
            self._infer_grid.video_frame(slot, rgb, frame)

    def _on_parallel_failed(self, slot: int, msg: str):
        self._track_parallel_failed = getattr(self, "_track_parallel_failed", 0) + 1
        self._infer_grid.video_failed(slot, msg)
        item = QListWidgetItem(f"FAILED {msg}")
        item.setForeground(QColor("#ef5350"))
        self.list_track_results.addItem(item)

    def _on_tracking_frame(self, frame_rgb, frame_idx: int):
        """Display an annotated frame in the preview during live inference."""
        if frame_rgb is not None and self.tab_widget.currentIndex() == self._inference_tab_idx:
            self.preview.set_frame(frame_rgb)

    def _on_tracking_video_selected(self, current, previous):
        """Load first frame of selected video into preview."""
        if current is None:
            return
        video_path = current.data(Qt.UserRole)
        if not video_path or not os.path.exists(video_path):
            return
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ret, frame = cap.read()
        cap.release()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.preview.set_frame(frame_rgb)
            duration = total / fps if fps > 0 else 0
            self.lbl_tracking_info.setText(
                f"{os.path.basename(video_path)}  —  "
                f"{w}x{h}, {total} frames, {fps:.0f}fps, {duration:.1f}s"
            )

    def _on_tracking_progress(self, frame_idx: int, total_frames: int):
        self.track_progress.setMaximum(total_frames)
        self.track_progress.setValue(frame_idx)
        vid_num = self._track_videos_done + 1
        vid_name = os.path.basename(self._track_video_paths[self._track_videos_done])
        status_text = (
            f"Processing video {vid_num} of {self._track_total_videos}: {vid_name}\n"
            f"Frame {frame_idx}/{total_frames}"
        )
        self.lbl_track_status.setText(status_text)
        self.lbl_tracking_info.setText(
            f"Frame {frame_idx}/{total_frames}  —  {vid_name}"
        )

    def _on_video_finished(self, result: dict):
        self._track_videos_done += 1
        self.track_queue_progress.setValue(self._track_videos_done)
        video_name = os.path.basename(result.get("video_path", ""))
        n_tracks = result.get("num_tracks", 0)
        output_dir = result.get("output_dir", "")
        total_frames = result.get("total_frames", 0)

        summary = f"{video_name}: {n_tracks} tracks, {total_frames} frames"
        if n_tracks == 0:
            summary += " ⚠ No detections — try lowering confidence threshold"
        if result.get("behavior_csv"):
            summary += " + behavior"
        summary += f" → {os.path.basename(output_dir)}/"

        tracks_h5 = result.get("tracks_h5")
        if tracks_h5 and os.path.exists(tracks_h5):
            summary += "  [proofreadable]"

        item = QListWidgetItem(summary)
        item.setData(Qt.UserRole, output_dir)
        item.setData(Qt.UserRole + 1, tracks_h5 or "")
        item.setForeground(QColor("#4fc456"))
        self.list_track_results.addItem(item)

        if getattr(self, "_track_parallel", False):
            self._track_parallel_frames += total_frames
            if "worker" in result:
                self._infer_grid.video_done(result["worker"], f"finished: {n_tracks} tracks")
        elif self._track_videos_done < self._track_total_videos:
            next_name = os.path.basename(
                self._track_video_paths[self._track_videos_done]
            )
            self.lbl_track_status.setText(
                f"Processing video {self._track_videos_done + 1} of "
                f"{self._track_total_videos}: {next_name}"
            )
            self.track_progress.setValue(0)

    def _on_all_tracking_done(self):
        self.track_progress.setVisible(False)
        self.track_queue_progress.setVisible(False)
        self.btn_start_tracking.setEnabled(True)
        self.btn_track_pause.setVisible(False)
        self.btn_track_stop.setVisible(False)
        self.preview.setEnabled(True)
        self.lbl_track_status.setText(
            f"Done — {self._track_videos_done} video(s) processed"
        )
        if getattr(self, "_track_parallel", False):
            import time as _time
            dt = max(1e-6, _time.time() - self._track_parallel_t0)
            line = (f"[MTT Parallel] Done: {self._track_videos_done} video(s), "
                    f"{self._track_parallel_frames} frames in {dt / 60:.1f} min "
                    f"({self._track_parallel_frames / dt:.1f} fps in all)")
            if self._track_parallel_failed:
                line += f", {self._track_parallel_failed} failed"
            self._on_infer_log(line)
            print(line, flush=True)
            self.lbl_track_status.setText(line.replace("[MTT Parallel] ", ""))
            self._track_parallel = False
            self._show_infer_grid(False)
        self.lbl_tracking_info.setText(
            f"Inference complete — {self._track_videos_done} video(s) processed"
        )
        self.status_bar.showMessage(
            f"Inference complete: {self._track_videos_done} video(s)"
        )
        if getattr(self, "_quit_when_done", False):
            QTimer.singleShot(1500, self.close)

    def _toggle_tracking_pause(self):
        if not hasattr(self, "_inference_worker") or not self._inference_worker.isRunning():
            return
        if self._inference_worker._pause_flag:
            self._inference_worker.request_resume()
            self.btn_track_pause.setText("Pause")
            self.btn_track_pause.setStyleSheet(
                "QPushButton { background-color: #f57c00; color: white; font-weight: bold; "
                "padding: 8px; border-radius: 3px; }"
                "QPushButton:hover { background-color: #ff9800; }"
            )
            self.lbl_track_status.setText("Resumed tracking...")
        else:
            self._inference_worker.request_pause()
            self.btn_track_pause.setText("Resume")
            self.btn_track_pause.setStyleSheet(
                "QPushButton { background-color: #2e7d32; color: white; font-weight: bold; "
                "padding: 8px; border-radius: 3px; }"
                "QPushButton:hover { background-color: #43a047; }"
            )
            self.lbl_track_status.setText("Tracking paused")

    def _stop_tracking(self):
        if hasattr(self, "_inference_worker") and self._inference_worker.isRunning():
            self._inference_worker.request_stop()
            self.lbl_track_status.setText("Stopping tracking...")

    def _on_tracking_error(self, msg: str):
        if getattr(self, "_infer_grid_on", False):
            self._track_parallel = False
            self._show_infer_grid(False)
        self.track_progress.setVisible(False)
        self.track_queue_progress.setVisible(False)
        self.btn_start_tracking.setEnabled(True)
        self.btn_track_pause.setVisible(False)
        self.btn_track_stop.setVisible(False)
        self.preview.setEnabled(True)
        self.lbl_track_status.setText(f"Error: {msg}")
        print(f"[MTT] tracking error: {msg}", flush=True)
        if getattr(self, "_quit_when_done", False):
            QTimer.singleShot(1500, self.close)
            return
        QMessageBox.critical(self, "Tracking Error", msg)

    def _on_result_double_clicked(self, item):
        """Proofread if masks were saved, else fall back to opening the folder."""
        h5 = self._tracks_h5_for_result(item)
        if h5:
            self._open_proofreader(h5)
        else:
            self._open_tracking_result(item)

    def _tracks_h5_for_result(self, item) -> Optional[str]:
        """Track store for a results row, whether from this run or an old one."""
        stored = item.data(Qt.UserRole + 1)
        if stored and os.path.exists(stored):
            return stored
        output_dir = item.data(Qt.UserRole)
        if output_dir and os.path.isdir(output_dir):
            for f in os.listdir(output_dir):
                if f.endswith("_tracks.h5"):
                    return os.path.join(output_dir, f)
        return None

    def _on_track_results_menu(self, pos):
        item = self.list_track_results.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #2b2b2b; color: #cccccc; border: 1px solid #555; }"
            "QMenu::item:selected { background-color: #2979ff; }"
            "QMenu::item:disabled { color: #666666; }"
        )
        act_proof = menu.addAction("Proofread Tracks…")
        h5 = self._tracks_h5_for_result(item)
        if not h5:
            act_proof.setEnabled(False)
            act_proof.setText("Proofread Tracks (no saved masks)")

        act_etho = menu.addAction("Open Ethogram…")
        beh_csv = self._behavior_csv_for_result(item)
        if not beh_csv:
            act_etho.setEnabled(False)
            act_etho.setText("Open Ethogram (no behavior predictions)")

        menu.addSeparator()
        act_open = menu.addAction("Open Output Folder")
        action = menu.exec_(self.list_track_results.viewport().mapToGlobal(pos))
        if action == act_proof and h5:
            self._open_proofreader(h5)
        elif action == act_etho and beh_csv:
            self._open_ethogram(beh_csv, h5)
        elif action == act_open:
            self._open_tracking_result(item)

    def _behavior_csv_for_result(self, item) -> Optional[str]:
        output_dir = item.data(Qt.UserRole)
        if output_dir and os.path.isdir(output_dir):
            p = os.path.join(output_dir, "behavior_predictions.csv")
            if os.path.exists(p):
                return p
        return None

    def _open_ethogram(self, behavior_csv: str, tracks_h5: Optional[str] = None):
        try:
            from .ethogram import EthogramDialog
        except Exception as e:
            QMessageBox.critical(
                self, "Ethogram Unavailable",
                f"Could not load the ethogram view:\n\n{e}"
            )
            return
        try:
            dlg = EthogramDialog(behavior_csv, tracks_h5, parent=self)
        except Exception as e:
            QMessageBox.critical(
                self, "Could Not Open Ethogram", f"{behavior_csv}\n\n{e}"
            )
            return
        dlg.exec_()

    def _open_proofreader(self, tracks_h5: str):
        try:
            from .track_proofreader import TrackProofreaderDialog
        except Exception as e:
            QMessageBox.critical(
                self, "Proofreader Unavailable",
                f"Could not load the track proofreader:\n\n{e}"
            )
            return
        try:
            dlg = TrackProofreaderDialog(tracks_h5, parent=self)
        except Exception as e:
            QMessageBox.critical(
                self, "Could Not Open Track Store",
                f"{tracks_h5}\n\n{e}"
            )
            return
        dlg.exec_()

    def _open_tracking_result(self, item):
        output_dir = item.data(Qt.UserRole)
        if output_dir and os.path.isdir(output_dir):
            import subprocess, platform
            if platform.system() == "Darwin":
                subprocess.Popen(["open", output_dir])
            elif platform.system() == "Windows":
                subprocess.Popen(["explorer", output_dir])
            else:
                subprocess.Popen(["xdg-open", output_dir])

    def _on_tab_changed(self, index: int):
        # Tab indices: 0=Annotate, 1=Classify, 2=Infer
        is_annotation = index == 0
        is_classifier = index == 1
        is_tracking = index == 2

        self.preview.annotation_keys_enabled = is_annotation
        if not is_annotation:
            self.preview._clear_drawing()
            self.preview.drawing_mode = "navigate"
            self.preview._editing_obj_idx = None

        # Annotation bar: only on Annotate tab
        for w in self._annotation_bar_widgets:
            w.setVisible(is_annotation)
        # Classifier info + Edit Behaviors button: only on Classify tab
        self.lbl_classifier_info.setVisible(is_classifier)
        self.btn_edit_behaviors.setVisible(is_classifier)
        # Tracking info label: only on Infer tab
        self.lbl_tracking_info.setVisible(is_tracking)
        # Classifier: stop playback and clear mask handler when leaving tab
        if not is_classifier:
            self.preview._cls_mask_handler = None
            self._stop_clip_playback()

        # Check if classifier training is in progress
        cls_training_active = (
            hasattr(self, "_cls_train_worker")
            and self._cls_train_worker is not None
            and self._cls_train_worker.isRunning()
        )
        cls_show_loss = is_classifier and cls_training_active
        cls_graph_visible = is_classifier and self._cls_training_viz_panel.isVisible()

        # Frame slider + preview title: only on Classify tab
        self._cls_nav_bar.setVisible(
            is_classifier and not cls_training_active and not cls_graph_visible
        )
        self._preview_title_row.setVisible(is_classifier)
        # Check if mask model training is in progress
        # Classifier training loss panel
        self._cls_training_viz_panel.setVisible(cls_show_loss or cls_graph_visible)
        # (Mask training has its own window.) Preview + info row: hidden while
        # the classifier graph is up.
        show_preview = not cls_show_loss and not cls_graph_visible
        grid_on = is_tracking and getattr(self, "_infer_grid_on", False)
        self.preview.setVisible(show_preview and not grid_on)
        if hasattr(self, "_infer_grid"):
            self._infer_grid.setVisible(grid_on)
        self._scrubber_row.setVisible(is_annotation and show_preview)
        self._info_row.setVisible(show_preview)

        if is_annotation:
            self._refresh_training_summary()
            self._refresh_device_label()
            if self._annot_in_video_mode and self._video_cap is not None:
                # Coming back to the tab restores the video playhead rather
                # than a stale queue frame the arrow keys would then ignore.
                self._show_video_frame(self._video_frame_idx)
            elif self.current_frame_idx >= 0 and self.current_frame_idx < len(self._extracted_frames):
                _, _, path = self._extracted_frames[self.current_frame_idx]
                self._load_annotation_frame(path)
            self._sync_scrubber()
        elif is_classifier:
            self.preview.annotations.clear()
            self.preview._cls_mask_handler = self._on_cls_mask_right_click
            self._refresh_classifier_models()
            if not getattr(self, "_cls_data_loaded", False):
                self._load_classifier_data_from_disk()
            self._refresh_cls_annotation_stats()
            current = self.list_cls_videos.currentItem()
            if current:
                self._on_cls_video_selected(current, None)
            else:
                self.preview.clear()
                self.preview.update()
                self.lbl_classifier_info.setText(
                    "Add videos to begin annotating behaviors"
                )
            self.setFocus()
        elif is_tracking:
            if self._project_dir is None:
                reply = QMessageBox.question(
                    self, "No Project Loaded",
                    "No project is loaded. Tracking requires a project with "
                    "trained models.\n\nWould you like to open an existing project?",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if reply == QMessageBox.Yes:
                    self._open_project()
            self._refresh_model_list()
            self._refresh_classifier_model_list()
            # Show first frame of selected video, or clear
            current = self.list_track_videos.currentItem()
            if current:
                self._on_tracking_video_selected(current, None)
            else:
                self.preview.clear()
                self.preview.update()
                self.lbl_tracking_info.setText("Add videos to begin inference")

    def _refresh_device_label(self):
        if self.combo_device.currentIndex() == 0:
            try:
                from .mask_tracker_training import _resolve_device, get_device_description
                dev = _resolve_device("auto")
                desc = get_device_description(dev)
                self.combo_device.setItemText(0, f"Auto ({desc})")
            except Exception:
                self.combo_device.setItemText(0, "Auto")

    def _refresh_training_summary(self):
        stats = self._coco.get_stats()
        n_ann = stats["num_annotations"]
        n_inferred = sum(
            1 for a in self._coco.annotations if a.get("inferred", False)
        )
        n_approved = n_ann - n_inferred
        cats = stats["categories"]
        if n_inferred > 0:
            self.lbl_train_annotations.setText(
                f"Total annotations: {n_ann}  ({n_approved} approved, {n_inferred} inferred)"
            )
        else:
            self.lbl_train_annotations.setText(f"Total annotations: {n_ann}")
        if cats:
            self.lbl_train_classes.setText(f"Classes ({len(cats)}): {', '.join(cats)}")
        else:
            self.lbl_train_classes.setText("Classes: —")

        suggested, details = self._coco.suggest_min_size()
        if suggested is not None:
            self.spin_min_size.setValue(suggested)
            self.spin_min_size.setToolTip(
                f"Auto-detected: {suggested}px\n"
                f"Smallest mask edge: {details['smallest_mask_dim']:.0f}px, "
                f"image shortest edge: {details['shortest_edge']}px\n"
                f"Keeps smallest object ≥24px after resize.\n"
                "Smaller = faster training, larger = finer detail."
            )
            print(f"[MTT] Auto min_size={suggested}px "
                  f"(smallest mask={details['smallest_mask_dim']:.0f}px, "
                  f"image edge={details['shortest_edge']}px)")

    # ==================================================================
    # Helpers
    # ==================================================================
    def _update_nav_state(self):
        n_vids = len(self.video_paths)
        self.btn_prev_video.setEnabled(self.current_video_idx > 0)
        self.btn_next_video.setEnabled(self.current_video_idx < n_vids - 1)
        self.btn_remove_video.setEnabled(self.current_video_idx >= 0)
        self.lbl_video_num.setText(
            f"{self.current_video_idx + 1} / {n_vids}" if n_vids else "0 / 0"
        )
        n_frames = len(self._extracted_frames)
        self.btn_prev_frame.setEnabled(self.current_frame_idx > 0)
        self.btn_next_frame.setEnabled(self.current_frame_idx < n_frames - 1)
        self.lbl_frame_num.setText(
            f"{self.current_frame_idx + 1} / {n_frames}" if n_frames else "0 / 0"
        )

    def _update_info_labels(self):
        n_frames = len(self._extracted_frames)
        self.lbl_frame_info.setText(
            f"Frame: {self.current_frame_idx + 1} of {n_frames}" if n_frames else "Frame: — / —"
        )
        self.lbl_zoom_info.setText(f"{int(self.preview._zoom * 100)}%")

    def _update_ann_stats(self):
        self._refresh_training_summary()
        stats = self._coco.get_stats()
        n_this_frame = len(self.preview.annotations)
        n_inferred_frame = sum(1 for a in self.preview.annotations if a.inferred)
        n_empty = self._coco.count_empty_images()
        frame_empty = (not self._annot_in_video_mode
                       and 0 <= self.current_frame_idx < len(self._extracted_frames)
                       and self._coco.is_image_empty(os.path.basename(
                           self._extracted_frames[self.current_frame_idx][2])))
        if stats["num_annotations"] == 0 and n_empty == 0:
            self.lbl_ann_stats.setText("")
        else:
            n_total_inferred = sum(
                1 for a in self._coco.annotations if a.get("inferred", False)
            )
            frame_str = "empty frame" if frame_empty else f"{n_this_frame} on frame"
            if n_inferred_frame > 0:
                frame_str += f" ({n_inferred_frame} inferred)"
            total_str = f"{stats['num_annotations']} total across {stats['images_with_annotations']} images"
            if n_total_inferred > 0:
                total_str += f" ({n_total_inferred} inferred)"
            if n_empty:
                total_str += f", {n_empty} empty"
            self.lbl_ann_stats.setText(f"{frame_str}  |  {total_str}")
            if n_inferred_frame > 0:
                self.lbl_ann_stats.setStyleSheet("color: #e6c830; font-size: 10px;")
            else:
                self.lbl_ann_stats.setStyleSheet("color: #4caf50; font-size: 10px;")
        self._update_frame_list_item(self.current_frame_idx)
        self._sync_empty_button()

    def _update_frame_list_item(self, row: int):
        if row < 0 or row >= len(self._extracted_frames):
            return
        # Find the tree item with this frame index
        item = None
        for i in range(self.frame_list.topLevelItemCount()):
            candidate = self.frame_list.topLevelItem(i)
            if candidate.data(0, Qt.UserRole) == row:
                item = candidate
                break
        if item is None:
            return
        self._render_frame_item(item, row)
        self._schedule_scrubber_refresh()

    def closeEvent(self, event):
        self._close_video()
        win = getattr(self, "_seg_train_window", None)
        if win is not None and not getattr(self, "_window_only", False):
            win.hide()          # unowned, so it would otherwise outlive the main window
        # Annotations and the project config are auto-saved on every action.
        self._autosave_project_config()
        self._tab_anim_timer.stop()
        # Join the background hardware probe so Qt doesn't tear the QThread
        # down mid-run ("QThread: Destroyed while thread is still running").
        worker = getattr(self, "_sysprofile_worker", None)
        if worker is not None and worker.isRunning():
            worker.wait(2000)
        self._wait_for_prediction()
        w = getattr(self, "_inference_worker", None)
        if isinstance(w, ParallelInferenceWorker) and w.isRunning():
            w.shutdown()
        event.accept()


# ======================================================================
# Command-line launch
# ======================================================================
#: --arch value -> Architecture combo text.
ARCH_CHOICES = {
    "yolo11n-seg": "YOLOv11-nano-seg",
    "yolo11s-seg": "YOLOv11-small-seg",
    "yolo11m-seg": "YOLOv11-medium-seg",
    "yolo11l-seg": "YOLOv11-large-seg",
    "maskrcnn": "Mask R-CNN",
}
#: --device value -> Device combo text.
DEVICE_CHOICES = {
    "auto": "Auto",
    "cpu": "CPU",
    "cuda": "CUDA (NVIDIA)",
    "mps": "MPS (Apple Silicon)",
}


def expand_focus_items(items, project_dir: Optional[str] = None) -> List[str]:
    """Frame filenames from --focus items, in order, without duplicates.

    An item is a frame filename or path, or a .txt file listing them one per
    line (blank lines and lines starting with # are skipped). Names without an
    image extension are taken as .png, the extension extraction writes. A list
    given by name only (focus_round6.txt) is looked up in the project's focus/
    folder when it is not a file from the current folder; a .txt that is found
    nowhere raises FileNotFoundError instead of becoming a frame name that
    matches nothing (a silent 0-frame session).
    """
    names: List[str] = []
    seen = set()

    def _add(raw: str):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            return
        name = re.split(r"[\\/]", raw)[-1]
        if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            name += ".png"
        if name not in seen:
            seen.add(name)
            names.append(name)

    for item in items or ():
        item = str(item)
        if item.lower().endswith(".txt"):
            if not os.path.isfile(item) and project_dir:
                cand = os.path.join(project_dir, "focus", item)
                if os.path.isfile(cand):
                    item = cand
            if not os.path.isfile(item):
                raise FileNotFoundError(f"focus list not found: {item}")
            with open(item, encoding="utf-8-sig") as fh:
                for line in fh:
                    _add(line)
        else:
            _add(item)
    return names


from .mask_tracker_cli import (  # noqa: E402
    add_inference_settings, inference_settings, project_of_model, resolve_project_config,
)


def apply_training_args(win: "MaskTrackerWindow", args) -> List[str]:
    """Put the training flags that were given into the Train panel.

    Flags left out keep the panel's value, so the window always shows what the
    run trains with and the next press of Train uses the panel alone. Returns
    the settings applied, for the log.
    """
    applied = []
    if getattr(args, "arch", None):
        win.combo_architecture.setCurrentText(ARCH_CHOICES[args.arch])
        applied.append(f"arch={args.arch}")
    if getattr(args, "device", None):
        win.combo_device.setCurrentText(DEVICE_CHOICES[args.device])
        applied.append(f"device={args.device}")
    if getattr(args, "optimizer", None):
        # Before --lr: switching the optimizer resets the learning rate to its
        # default, so "--optimizer SGD --lr 0.002" trained at 0.01.
        win.combo_optimizer.setCurrentText(args.optimizer)
        applied.append(f"optimizer={args.optimizer}")
    for flag, widget in (("epochs", win.spin_iterations), ("batch", win.spin_batch),
                         ("lr", win.spin_lr), ("patience", win.spin_patience),
                         ("val_frac", win.spin_val_frac),
                         ("post_infer_conf", win.spin_post_infer_conf),
                         ("post_infer_max", win.spin_post_infer_max)):
        value = getattr(args, flag, None)
        if value is not None:
            widget.setValue(value)
            applied.append(f"{flag}={value}")
    for flag, widget in (("augment", win.chk_augment), ("post_infer", win.chk_post_infer)):
        value = getattr(args, flag, None)
        if value is not None:
            widget.setChecked(bool(value))
            applied.append(f"{flag}={bool(value)}")
    if getattr(args, "augment", None):
        # The checkbox alone augments nothing: each transform has its own
        # control, all off by default, so "--augment" trained with none. It
        # turns them on: flips + rotation (+-180 deg unless --aug-rotation
        # says otherwise: top-down views), scale 0.8-1.2, brightness and
        # contrast +-10%.
        rot = getattr(args, "aug_rotation", None) or "180"
        win.combo_aug_rotation.setCurrentIndex({"none": 0, "15": 1, "180": 2}[rot])
        for chk in (win.chk_aug_scale, win.chk_aug_brightness, win.chk_aug_contrast):
            chk.setChecked(True)
        applied.append(f"aug_rotation={rot}")
    if getattr(args, "freeze", None) is not None:
        win.chk_freeze_backbone.setChecked(bool(args.freeze))
        applied.append(f"freeze_backbone={bool(args.freeze)}")
    if getattr(args, "mosaic", None) is not None:
        win._mosaic_override = float(args.mosaic)
        applied.append(f"mosaic={args.mosaic}")
    if getattr(args, "copy_paste", None) is not None:
        win._copy_paste_override = float(args.copy_paste)
        applied.append(f"copy_paste={args.copy_paste}")
    if getattr(args, "imgsz", None):
        win._imgsz_override = int(args.imgsz)
        applied.append(f"imgsz={args.imgsz}")
    return applied


def _launch_parser():
    """Command line of ``python -m fnt.videoTracking.mask_tracker_gui``.

    Opens the Mask Tracker on a project and, with ``--focus``, shows only the
    listed frames for review; with ``--train`` it starts a segmentation run
    exactly as the Train button would, with the loss plot and log on screen.
    """
    import argparse
    p = argparse.ArgumentParser(
        prog="mask-tracker", description="FNT Mask Tracker (GUI).")
    p.add_argument("--project", default="",
                   help="Open this project (its folder or project_config.json).")
    p.add_argument("--focus", nargs="+", default=None, metavar="ITEM",
                   help="Show only these frames in the frame list: frame "
                        "filenames or paths, and/or .txt files listing them one "
                        "per line. File > Show All Frames returns.")
    p.add_argument("--train", action="store_true",
                   help="Start a segmentation training run once the project is "
                        "open, as the Train button would.")
    p.add_argument("--train-only", dest="train_only", nargs="+", default=None, metavar="ITEM",
                   help="With --train: train on these frames only (names, and/or .txt files "
                        "listing them) -- e.g. while new classes are labelled on a subset, so "
                        "the other frames don't teach the new objects as background.")
    p.add_argument("--training-window-only", dest="training_window_only", action="store_true",
                   help="With --train: show only the Segmentation Training window "
                        "(the main window stays hidden; closing the training window "
                        "quits), like MAD's --training-window-only.")
    g = p.add_argument_group(
        "training settings",
        "Set in the Train panel before the run; any not given keep the "
        "panel's value.")
    g.add_argument("--arch", choices=sorted(ARCH_CHOICES))
    g.add_argument("--epochs", type=int)
    g.add_argument("--batch", type=int)
    g.add_argument("--lr", type=float)
    g.add_argument("--patience", type=int)
    g.add_argument("--val-frac", dest="val_frac", type=float)
    g.add_argument("--imgsz", type=int,
                   help="YOLO input size in pixels (default 640).")
    g.add_argument("--device", choices=sorted(DEVICE_CHOICES))
    g.add_argument("--augment", dest="augment", action="store_true", default=None,
                   help="Augment while training: flips, rotation, scale 0.8-1.2, "
                        "brightness and contrast +-10%%.")
    g.add_argument("--freeze", dest="freeze", action="store_true", default=None,
                   help="Freeze the backbone (train the heads only).")
    g.add_argument("--no-freeze", dest="freeze", action="store_false",
                   help="Train the whole network (the default).")
    g.add_argument("--mosaic", type=float,
                   help="YOLO mosaic augmentation probability (0-1; default 1).")
    g.add_argument("--copy-paste", dest="copy_paste", type=float,
                   help="YOLO copy-paste augmentation probability (0-1; default 0.3): "
                        "animals pasted between training images by their masks.")
    g.add_argument("--optimizer", choices=["AdamW", "SGD"],
                   help="Optimizer (AdamW wants a learning rate near 0.001-0.002; "
                        "SGD near 0.01).")
    g.add_argument("--aug-rotation", dest="aug_rotation", choices=["none", "15", "180"],
                   help="Rotation with --augment: 180 (default; top-down views), "
                        "15 (side views) or none.")
    g.add_argument("--no-augment", dest="augment", action="store_false")
    g.add_argument("--post-infer", dest="post_infer", action="store_true",
                   default=None,
                   help="After training, add the model's masks to the frames in "
                        "the queue that have no approved mask, for review.")
    g.add_argument("--no-post-infer", dest="post_infer", action="store_false")
    g.add_argument("--post-infer-conf", dest="post_infer_conf", type=float)
    g.add_argument("--post-infer-max", dest="post_infer_max", type=int)
    p.add_argument("--predict", metavar="MODEL_DIR", default=None,
                   help="Once the project is open, predict the queue's unreviewed frames "
                        "with this trained model (as File > Predict Unreviewed Frames).")
    i = p.add_argument_group(
        "inference",
        "Run the Inference tab on videos once the project is open, as Run "
        "Inference would. Settings not given keep the tab's value.")
    i.add_argument("--infer", nargs="+", default=None, metavar="VIDEO",
                   help="Videos, folders (searched recursively) and/or .txt lists to track. "
                        "Any that already have a <name>_MaskTracker folder are left out "
                        "(never cleared).")
    i.add_argument("--infer-model", dest="infer_model", default=None, metavar="MODEL_DIR",
                   help="The trained model run folder; default: --settings-from's, else the "
                        "one the tab selects.")
    add_inference_settings(i)
    return p


def track_main(args) -> int:
    """``mask_tracker_cli track``: open the project in the window and track the
    videos from the Inference tab (see ``main``'s ``--infer``)."""
    from .mask_tracker_cli import settings_argv
    from .mtt_runs import find_track_videos
    model = args.model
    if not model and args.settings_from:
        model = inference_settings(args).get("model_dir")
    if not model:
        print("track: give --model (or --settings-from a run that names one)", file=sys.stderr)
        return 2
    project = args.project or project_of_model(model)
    if not project:
        print(f"track: {model} is not inside a project's models/ folder; give --project",
              file=sys.stderr)
        return 2
    videos = find_track_videos(args.videos)
    if not videos:
        print("track: no videos found", file=sys.stderr)
        return 1
    if args.redo:
        from .mtt_runs import move_tracking_aside
        for v in videos:
            dest = move_tracking_aside(v)
            if dest:
                print(f"[MTT] moved the old tracking files to {dest} (the folder and its ROI files stay)",
                      flush=True)
    argv = (["--project", project, "--infer", *videos, "--infer-model", model]
            + settings_argv(args))
    return main(argv)


def read_frame_names(items) -> set:
    """Frame file names from names, paths and .txt lists (one per line)."""
    out = set()
    for it in items:
        if it.lower().endswith(".txt") and os.path.isfile(it):
            with open(it, encoding="utf-8") as fh:
                out |= {os.path.basename(l.strip()) for l in fh if l.strip() and not l.startswith("#")}
        else:
            out.add(os.path.basename(it))
    return out


def _host_like_startup():
    """The crash log, slot exception hook and HiDPI setup that the FNT
    launcher's tool host gives a tool; a command-line start gets none of them
    otherwise. Never blocks startup."""
    try:
        from fnt import tool_host as th
        th.install_faulthandler("Mask Tracker (command line)")
        th.install_slot_excepthook()
        th.install_qt_message_handler()
        if QApplication.instance() is None:
            th._prepare_windows_taskbar()
            th._enable_hidpi()
        th._suppress_child_consoles()
    except Exception:
        pass


def main(argv=None) -> int:
    parser = _launch_parser()
    # parse_known_args: Qt has command-line options of its own.
    args, qt_args = parser.parse_known_args(
        sys.argv[1:] if argv is None else argv)
    if (args.train or args.focus or args.predict or args.infer) and not args.project:
        parser.error("--train, --focus, --predict and --infer need --project")
    try:
        inference_settings(args)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if args.training_window_only and not args.train:
        parser.error("--training-window-only needs --train")
    if args.train_only and not args.train:
        parser.error("--train-only needs --train")
    config = None
    if args.project:
        try:
            config = resolve_project_config(args.project)
        except FileNotFoundError as e:
            parser.error(str(e))
    _host_like_startup()
    app = QApplication.instance() or QApplication([sys.argv[0]] + qt_args)
    win = MaskTrackerWindow()
    win._launched = True
    win._window_only = bool(args.training_window_only)
    if win._window_only:
        app.setQuitOnLastWindowClosed(False)    # it quits when its training window closes
    else:
        win.show()
    if config:
        win._load_project(config)
        if args.focus:
            try:
                shown, missing = win.focus_frames(args.focus)
            except FileNotFoundError as e:       # shown, not lost to a pythonw launch
                print(f"[MTT] {e}", flush=True)
                QMessageBox.warning(None if win._window_only else win, "Focus list", str(e))
                shown, missing = 0, []
            note = ""
            if missing:
                note = f"; not in training_frames/: {', '.join(missing[:5])}"
                if len(missing) > 5:
                    note += " ..."
            print(f"[MTT] focus: {shown} frame(s){note}", flush=True)
        if args.train_only:
            win._train_only = read_frame_names(args.train_only)
        applied = apply_training_args(win, args)
        if applied:
            print(f"[MTT] training settings: {', '.join(applied)}", flush=True)
        if args.train:
            QTimer.singleShot(500, win._start_training)
        elif args.predict:
            QTimer.singleShot(500, lambda: win._predict_queue_with_model(args.predict))
        elif args.infer:
            QTimer.singleShot(500, lambda: win._launch_inference(args))
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
