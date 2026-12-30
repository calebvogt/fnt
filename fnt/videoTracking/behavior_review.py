"""Behaviour review: a focus session over candidate bouts, one key per decision.

Behavioural classification in Mask Tracker proposes bouts (candidate rules now, a
classifier later); a trained observer confirms or corrects them here, and those decisions
are the labels the classifier learns from. The window stands alone -- like MAD's
inference and training windows -- so a review session can be handed over without the mask
labelling GUI.

Most behaviours belong to one animal or pass between two, so every bout has an **actor**
(the focal animal) and, for social behaviours, a **recipient**. Each is drawn in its own
colour -- mask, spine, nose (dot) and tail base (ring) -- with its role's label floating
beside it: "anogenital investigation ->" on the investigator, "<- receives anogenital
investigation" on the other. Both labels are saved, so the classifier learns each side.
Mutual behaviours (facial investigation, huddle, fight / tumble) carry the same label on
both animals, without arrows.

A bout can hold more than one behaviour -- a facial investigation that turns into an
anogenital one -- so it is labelled in **segments**: split it at a frame (X) and give each
part its own label. The timeline under the video shows the parts, their labels and the
playhead. Bouts the rules already split (a ``segments`` column, ``frame:kind;...``) open
pre-split, so the reviewer only confirms or moves the split.

Input is a bouts CSV with at least ``video``, ``frame0``, ``frame1`` and ``kind`` (the
proposed behaviour). Optional columns: ``focal`` and ``other`` (track ids: actor and
recipient), ``tracks_csv`` (per-frame ``frame``, ``track``, ``cx``, ``cy``, ``nose_x``,
``nose_y``, ``tb_x``, ``tb_y``) for keypoints and to centre the view, ``tracks_h5`` (a
Mask Tracker track store) for the masks and spines, ``segments`` and ``bout_id``. Tracks
with positions only (``cx``, ``cy``: motion-particle tracks, see :mod:`trail_chase`) show
each of the two animals as a ring in its role's colour.

Animals with names (say, from UWB tags): a ``name`` column in ``tracks_csv`` puts the name of
the animal on each track, frame by frame, before its label ("M9384 chase ->"; "?" where the
name is not sure) and a thin grey ring and name on the others. The optional ``tags_csv``
(``frame``, ``name``, ``cx``, ``cy`` in video pixels) draws the tags' own fixes as small
diamonds, so the reviewer sees what a name rests on (U hides them). For such bouts a second
question follows the first one, "Are the names right?": A yes, W swapped, R wrong, S can't
tell; the answer is saved as ``names_ok``, with the names shown in ``names`` (actor>recipient).

Groups (a huddle: ``social-contacts`` writes ``huddle_bouts.csv``): a ``group`` column,
``frame:names@x,y;frame:names@x,y``, says who is in the pile from that frame on and where it lies. The
whole pile gets one outline (no fill, from the masks in ``tracks_h5``) with its members' names above it
("M9384 + F9402"; "?" after a name that is only possible); every other animal gets a thin grey outline. A
long huddle is shown as a time lapse, from before it forms to after it ends. The second question is then
whether the members are right.

File paths may be relative to the bouts CSV, so a folder holding the list and its clips can
be copied to another computer and reviewed there.

Decisions go to ``<bouts>_review.csv`` beside it after every decision, one row per
segment (write-then-rename), so a session can stop at any point and pick up where it
left off.

Keys: A accept (every segment, with its label), R reject the bout, S skip, 1-9 / 0 label
from the ethogram (a single-segment bout: relabel and move on; several segments: label
the one under the playhead), X split at the playhead, M merge the segment under the
playhead into the one before, W swap actor and recipient, F head and tail are swapped on
the actor (accept and note it), Z undo the last decision, Space play/pause, Down / Up slower and faster
(real time at most; it stays for the next bouts and the picture says so), comma / period step a frame, N / Right
next bout, B / Left back.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from fnt.cli_run import plain_errors

# The ethogram, in key order (KEYS). Follow vs chase, look around, flank investigation and
# social contact come from the user's narration of review round 2 (2026-10-17).
ETHOGRAM = [
    "immobile", "locomotion", "look around", "self-groom", "wheel running",
    "facial investigation", "anogenital investigation", "flank investigation", "follow",
    "chase", "fight / tumble", "social contact", "huddle", "other",
]
KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-", "=", "H", "O"]
_QT_KEYS = {Qt.Key_1: "1", Qt.Key_2: "2", Qt.Key_3: "3", Qt.Key_4: "4", Qt.Key_5: "5",
            Qt.Key_6: "6", Qt.Key_7: "7", Qt.Key_8: "8", Qt.Key_9: "9", Qt.Key_0: "0",
            Qt.Key_Minus: "-", Qt.Key_Equal: "=", Qt.Key_H: "H", Qt.Key_O: "O"}
# What the recipient is doing when the actor does a social behaviour. Behaviours not
# listed belong to the actor alone. Mutual ones (both animals doing the same) carry the same
# label on both: in facial investigation, two heads together, who investigates whom can't
# be told apart even by a trained observer.
RECIPROCAL = {
    "facial investigation": "facial investigation",
    "anogenital investigation": "receives anogenital investigation",
    "flank investigation": "receives flank investigation",
    "follow": "followed",
    "chase": "flees",
    "fight / tumble": "fight / tumble",
    "social contact": "social contact",
    "huddle": "huddle",
}
MUTUAL = {"facial investigation", "fight / tumble", "social contact", "huddle"}
# Candidate-rule names -> ethogram entries.
KIND_TO_LABEL = {
    "immobile": "immobile", "huddle": "huddle", "nose_nose": "facial investigation",
    "anogenital": "anogenital investigation", "flank": "flank investigation",
    "follow": "follow", "chase": "chase", "head_only": "look around", "look_around": "look around",
    "wheel": "wheel running", "fight": "fight / tumble", "investigation": "facial investigation",
    "locomotion": "locomotion", "contact": "social contact",
}
BACKGROUND = True      # load a bout's frames in a worker thread (tests load in line)
MAX_FRAMES = 240       # longer bouts show every k-th frame, each k times as long: always real time
SEEK_FROM = 60         # shown every this many frames or more: jump from one to the next
LAPSE_FRAMES = 80      # ... and show fewer of them: each jump takes a while on a network drive
GROUP_HOLD_S = 60      # a pile's last masks stand for this long (the activity gate skips still stretches)
# Okabe-Ito, as BGR: actor orange, recipient sky blue, anyone else grey.
ROLE_COLOURS = {"actor": (0, 159, 230), "recipient": (233, 180, 86), "other": (150, 150, 150)}
# Timeline colours per ethogram entry (BGR).
LABEL_COLOURS = [(0, 159, 230), (233, 180, 86), (115, 158, 0), (66, 228, 240), (178, 114, 0),
                 (0, 94, 213), (167, 121, 204), (60, 60, 200), (40, 40, 140), (200, 200, 90),
                 (90, 60, 160), (120, 200, 200), (60, 130, 60), (140, 140, 140)]
SPEED_BAR = 110        # height of the speed trace under the clip (tracks with a speed column)
SLOWER = (1, 2, 4, 8)    # Down / Up: real time, then a half, a quarter, an eighth of it
PAD_S = 0.5            # context shown before and after each bout
VIEW = 640             # side of the square view, px (--view-size)
BAR = 34               # timeline height, px
REVIEW_FIELDS = ["bout_id", "seg", "frame0", "frame1", "kind", "decision", "label", "actor",
                 "recipient", "actor_label", "recipient_label", "flipped", "reviewed_at", "names", "names_ok"]
#: The second question of a bout whose tracks carry names (key, answer saved in ``names_ok``, button text).
NAME_ANSWERS = [("A", "yes", "A  yes"), ("W", "swapped", "W  the two are swapped"),
                ("R", "wrong", "R  wrong (another animal)"), ("S", "unsure", "S  can't tell")]


def review_path(bouts_csv: str) -> str:
    return os.path.splitext(bouts_csv)[0] + "_review.csv"


def recipient_label(actor_label: str, recipient) -> str:
    """The recipient's side of the actor's behaviour; empty for a solo behaviour or no
    recipient."""
    if recipient in (None, ""):
        return ""
    return RECIPROCAL.get(actor_label, "")


def parse_segments(text: str, frame0: int, frame1: int) -> List[Dict]:
    """``"f:kind;f:kind"`` (each segment's first frame and proposed kind) -> segments
    covering frame0..frame1. Empty or unreadable text gives one segment, no label."""
    starts = []
    for part in (text or "").split(";"):
        if ":" in part:
            f, kind = part.split(":", 1)
            try:
                starts.append((int(float(f)), KIND_TO_LABEL.get(kind.strip(), kind.strip())))
            except ValueError:
                pass
    starts = sorted((max(frame0, f), k) for f, k in starts if f <= frame1)
    if not starts or starts[0][0] != frame0:
        starts.insert(0, (frame0, starts[0][1] if starts else None))
    segs = []
    for i, (f, k) in enumerate(starts):
        end = starts[i + 1][0] - 1 if i + 1 < len(starts) else frame1
        if end >= f:
            segs.append({"start": f, "end": end, "label": k, "proposed": k})
    return segs


def parse_group(text: str) -> List[Tuple[int, str, Optional[Tuple[float, float]]]]:
    """``"frame:names@x,y;..."`` -> [(first frame, names, where the pile lies or None)], in time order."""
    out = []
    for part in (text or "").split(";"):
        f, _, rest = part.partition(":")
        names, _, at = rest.partition("@")
        try:
            xy = tuple(float(v) for v in at.split(",")) if at else None
            out.append((int(float(f)), names.strip(), xy if xy is None or len(xy) == 2 else None))
        except ValueError:
            continue
    return sorted(out, key=lambda e: e[0])


def pile_outline(masks: List[np.ndarray], at: Optional[Tuple[float, float]]):
    """The outline of the pile nearest ``at`` (the largest one without it), and which of ``masks`` are in it.
    Masks that touch, or nearly (a tenth of an animal's length), are one pile. (contours, member numbers)"""
    masks = [m.astype(np.uint8) for m in masks]
    if not masks:
        return [], []
    gap = max(3, int(round(0.15 * np.sqrt(np.median([m.sum() for m in masks]))))) | 1
    on = np.any(masks, axis=0)
    ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    if not len(ys):
        return [], []
    y0, x0 = max(0, ys[0] - gap), max(0, xs[0] - gap)
    win = np.s_[y0:ys[-1] + gap + 1, x0:xs[-1] + gap + 1]
    joined = cv2.morphologyEx(np.pad(on[win].astype(np.uint8), gap), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))[gap:-gap, gap:-gap]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    if at is None:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    else:                                        # the pile the point is on, else the nearest one
        best = []
        for i in range(1, n):
            yy, xx = np.nonzero(lab == i)
            best.append(float(np.hypot(xx + x0 - at[0], yy + y0 - at[1]).min()))
        k = 1 + int(np.argmin(best))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [q + np.array([[x0, y0]]) for q in cnts], [i for i, m in enumerate(masks) if (lab[m[win] > 0] == k).any()]


def load_bouts(path: str) -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for i, r in enumerate(rows):
        if not r.get("bout_id"):
            r["bout_id"] = str(i)
        for k in ("video", "frame0", "frame1", "kind"):
            if not r.get(k):
                raise ValueError(f"{path} row {i + 1}: no '{k}'")
        for k in ("video", "tracks_csv", "tracks_h5", "tags_csv"):       # beside the list: a session folder can move
            beside = os.path.join(os.path.dirname(os.path.abspath(path)), r.get(k) or "")
            if r.get(k) and not os.path.isabs(r[k]) and os.path.exists(beside):
                r[k] = beside
    return rows


def load_review(path: str) -> Dict[str, List[Dict]]:
    """Saved decisions by bout id, each a list of segment rows in order."""
    if not os.path.exists(path):
        return {}
    out: Dict[str, List[Dict]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["bout_id"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: int(r.get("seg") or 0))
    return out


def matched_review(bouts: List[Dict], decisions: Dict[str, List[Dict]]) -> Tuple[Dict[str, List[Dict]], int]:
    """The decisions that belong to these bouts, and how many don't. A bout list rebuilt with
    other rules numbers its bouts anew: a decision goes to the bout with its frames and kind,
    not to the one that now has its number."""
    def span(rows):
        got = [(r.get("frame0"), r.get("frame1")) for r in rows]
        if any(a in (None, "") or b in (None, "") for a, b in got):
            return None
        return min(int(float(a)) for a, _ in got), max(int(float(b)) for _, b in got), rows[0].get("kind", "")

    def of(b):
        return int(float(b["frame0"])), int(float(b["frame1"])), b["kind"]

    by_id = {b["bout_id"]: b for b in bouts}
    by_span: Dict[tuple, List[str]] = {}
    for b in bouts:
        by_span.setdefault(of(b), []).append(b["bout_id"])
    out: Dict[str, List[Dict]] = {}
    moved = []
    for bid, rows in decisions.items():
        s = span(rows)
        if s is None or (bid in by_id and of(by_id[bid]) == s):
            if bid in by_id:
                out[bid] = rows
            continue
        moved.append((s, rows))
    left = 0
    for s, rows in moved:
        ids = [i for i in by_span.get(s, []) if i not in out]
        if len(ids) == 1:                                  # several videos can share a span: don't guess
            out[ids[0]] = [dict(r, bout_id=ids[0]) for r in rows]
        else:
            left += 1
    return out, left


def save_review(path: str, decisions: Dict[str, List[Dict]]):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, REVIEW_FIELDS, extrasaction="ignore")
        w.writeheader()
        for bid in sorted(decisions, key=lambda b: (len(b), b)):
            for row in decisions[bid]:
                w.writerow(row)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:          # a reader (Excel, a sync client) holds it briefly
            time.sleep(0.2 * (attempt + 1))
    os.replace(tmp, path)


class _Keypoints:
    """Per-frame nose / tail base / centroid by track, from a tracks CSV."""

    def __init__(self, path: str):
        self.rows: Dict[tuple, Dict] = {}
        self.named = False                       # a ``name`` column that names at least one animal
        self.tracks: Dict[int, List[int]] = {}   # the tracks of each frame
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    key = (int(float(r["frame"])), int(float(r["track"])))
                except (KeyError, ValueError):
                    continue
                self.rows[key] = r
                self.tracks.setdefault(key[0], []).append(key[1])
                self.named = self.named or bool(r.get("name"))

    def get(self, frame: int, track) -> Optional[Dict]:
        try:
            return self.rows.get((int(frame), int(float(track))))
        except (TypeError, ValueError):
            return None


class _TagFixes:
    """Position fixes of the animals' tags (``frame``, ``name``, ``cx``, ``cy`` in video pixels), to
    show beside the tracks what the names rest on."""
    KEEP = 12                                    # frames a fix stays on screen

    def __init__(self, path: str):
        self.by_frame: Dict[int, List[tuple]] = {}
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    self.by_frame.setdefault(int(float(r["frame"])), []).append((r["name"], float(r["cx"]), float(r["cy"])))
                except (KeyError, ValueError):
                    continue

    def recent(self, frame: int) -> List[tuple]:
        """(name, x, y, age in frames) of the last fixes, oldest first."""
        return [(n, x, y, a) for a in range(self.KEEP - 1, -1, -1) for n, x, y in self.by_frame.get(frame - a, ())]


def _num(r: Optional[Dict], k: str) -> Optional[float]:
    try:
        v = float(r[k]) if r else None
    except (KeyError, TypeError, ValueError):
        return None
    return None if v is None or np.isnan(v) else v


def _same(a, b) -> bool:
    try:
        return a not in (None, "") and b not in (None, "") and int(float(a)) == int(float(b))
    except ValueError:
        return False


#: How dark the plate behind a label is (0: none, 1: solid).
TAG_PLATE = 0.4


def draw_tag(img, text: str, anchor, colour, scale: float = 1.0):
    """A label on a see-through dark plate, above ``anchor`` (x, y), kept inside the image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    th = max(1, int(round(2 * scale)))
    (tw, tht), base = cv2.getTextSize(text, font, 0.6 * scale, th)
    x = int(np.clip(anchor[0] - tw / 2, 2, img.shape[1] - tw - 2))
    y = int(np.clip(anchor[1], tht + 6, img.shape[0] - 4))
    x0, y0, x1, y1 = max(0, x - 4), max(0, y - tht - 6), min(img.shape[1], x + tw + 4), min(img.shape[0], y + base)
    if x1 > x0 and y1 > y0:               # a see-through plate: an animal passing behind the label stays visible
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - TAG_PLATE)).astype(np.uint8) + int(25 * TAG_PLATE)
    cv2.putText(img, text, (x, y - 2), font, 0.6 * scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y - 2), font, 0.6 * scale, colour, th, cv2.LINE_AA)


class _View(QLabel):
    """The video view; a click or drag on the timeline strip seeks."""

    def __init__(self, on_seek):
        super().__init__()
        self._on_seek = on_seek

    def _emit(self, e):
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return
        x0 = (self.width() - pm.width()) / 2
        y0 = (self.height() - pm.height()) / 2
        x, y = e.x() - x0, e.y() - y0
        if 0 <= x < pm.width() and pm.height() - BAR <= y < pm.height():
            self._on_seek(x / max(1, pm.width() - 1))

    def mousePressEvent(self, e):
        self._emit(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._emit(e)


class _Loader(QThread):
    """Renders a bout's frames off the GUI thread and hands them over one by one."""
    frame = pyqtSignal(int, object)
    done = pyqtSignal(int)

    def __init__(self, gen, frames_iter):
        super().__init__()
        self.gen = gen
        self._it = frames_iter
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        for item in self._it:
            if self._stop:
                break
            self.frame.emit(self.gen, item)
        self._it.close()                         # stopped half way: lets go of the video
        self.done.emit(self.gen)


class BehaviorReviewWindow(QWidget):
    def __init__(self, bouts_csv: str, ethogram: Optional[List[str]] = None):
        super().__init__()
        from fnt.theme import apply_dark_theme
        apply_dark_theme()
        self.bouts_csv = bouts_csv
        self.bouts = load_bouts(bouts_csv)
        self.ethogram = list(ethogram or ETHOGRAM)[:len(KEYS)]
        self.out_path = review_path(bouts_csv)
        self.decisions, self.unmatched = matched_review(self.bouts, load_review(self.out_path))
        if self.unmatched:                    # the bout list was rebuilt: keep every decision made on the old one
            stem, ext = os.path.splitext(self.out_path)
            kept = f"{stem}_before_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
            shutil.copy2(self.out_path, kept)
            print(f"[review] {self.unmatched} earlier decision(s) are on bouts no longer in the list; "
                  f"they are kept in {kept}", flush=True)
        self._kp_cache: Dict[str, _Keypoints] = {}
        self._h5_cache: Dict[str, object] = {}
        self._frames: List[np.ndarray] = []
        self._frame_ids: List[int] = []
        self._tags: List[list] = []
        self._pos = 0
        self._playing = True
        self.idx = 0
        self._undo: List[tuple] = []             # (bout, what was decided on it before)
        self.actor = self.recipient = ""
        self.segments: List[Dict] = []
        self.flipped = False
        self._gen = 0
        self._loader = None
        self._loading = False
        self._step_k = 1
        self.slow = 1                  # one of SLOWER; never faster than real time
        self.show_speed = False        # the speed trace under the clip (T)
        self.show_tags = True          # the tags' own fixes (U), for bouts with a tags_csv
        self._tag_cache: Dict[str, _TagFixes] = {}
        self._asking = False           # the second question (are the names right?) is on screen
        self.setWindowTitle(f"Behavior Focus Session — {os.path.basename(bouts_csv)} ({len(self.bouts)} bouts)")
        self._build()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        first = next((i for i, b in enumerate(self.bouts) if b["bout_id"] not in self.decisions), 0)
        self.show_bout(first)

    # ---------------------------------------------------------------- layout
    def _build(self):
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.table = QTableWidget(len(self.bouts), 4)
        self.table.setHorizontalHeaderLabels(["#", "Proposed", "s", "Decision"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        for col in (0, 2, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setFocusPolicy(Qt.NoFocus)
        for i, b in enumerate(self.bouts):
            dur = (int(b["frame1"]) - int(b["frame0"]) + 1)
            secs = _num(b, "dur_s")
            who = f"  {b.get('focal', '')}→{b['other']}" if b.get("other") else ""
            segs = parse_segments(b.get("segments", ""), int(b["frame0"]), int(b["frame1"]))
            name = " → ".join(s["label"] or KIND_TO_LABEL.get(b["kind"], b["kind"]) for s in segs)
            self.table.setItem(i, 0, QTableWidgetItem(b["bout_id"]))
            self.table.setItem(i, 1, QTableWidgetItem(name + who))
            self.table.setItem(i, 2, QTableWidgetItem(f"{secs:.1f} s" if secs else f"{dur} fr"))
            self.table.setItem(i, 3, QTableWidgetItem("        "))
            self._show_decision(i)
        self.table.cellClicked.connect(lambda r, _c: self.show_bout(r))
        left.addWidget(self.table, 1)
        left.addWidget(QLabel("Label the actor (key or click):"))
        grid = QGridLayout()
        grid.setSpacing(2)
        for i, name in enumerate(self.ethogram):
            btn = QPushButton(f"{KEYS[i]}  {name}")
            btn.setFocusPolicy(Qt.NoFocus)
            btn.setStyleSheet("text-align: left; padding: 2px 6px;")
            btn.clicked.connect(lambda _c, k=i: self.relabel(k))
            grid.addWidget(btn, i // 2, i % 2)
        left.addLayout(grid)
        self.lbl_keys = QLabel(
            "X  split at the playhead · M  merge with the part before\n"
            ", / .  step a frame · click the timeline to jump · W  swap actor and recipient"
            + ("\nU  show or hide the tags' own positions (diamonds)" if any(b.get("tags_csv") for b in self.bouts) else ""))
        self.lbl_keys.setStyleSheet("color: #a2a7ad; font-size: 11px;")
        self.lbl_keys.setWordWrap(True)
        left.addWidget(self.lbl_keys)
        self.lbl_progress = QLabel("")
        left.addWidget(self.lbl_progress)
        lw = QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(400)
        root.addWidget(lw)

        right = QVBoxLayout()
        self.lbl_info = QLabel("")
        self.lbl_info.setStyleSheet("font-size: 14px; font-weight: bold;")
        top = QHBoxLayout()
        top.addWidget(self.lbl_info, 1)
        self.btn_slower, self.btn_faster = QPushButton("Slower (↓)"), QPushButton("Faster (↑)")
        for btn, by in ((self.btn_slower, 1), (self.btn_faster, -1)):
            btn.setFocusPolicy(Qt.NoFocus)
            btn.clicked.connect(lambda _=False, by=by: self.change_speed(by))
            top.addWidget(btn)
        self.btn_faster.setEnabled(False)        # real time is the fastest
        right.addLayout(top)
        self.ask_bar = QWidget()                 # the second question, for bouts with names
        ask = QHBoxLayout(self.ask_bar)
        ask.setContentsMargins(0, 0, 0, 0)
        q = self.ask_label = QLabel("Are the names right?")
        q.setStyleSheet("font-size: 15px; font-weight: bold; color: #f0e442;")
        ask.addWidget(q)
        for _k, answer, text in NAME_ANSWERS:
            btn = QPushButton(text)
            btn.setFocusPolicy(Qt.NoFocus)
            btn.clicked.connect(lambda _=False, a=answer: self.answer_names(a))
            ask.addWidget(btn)
            if answer == "swapped":
                self.swap_btn = btn
        ask.addStretch(1)
        self.ask_bar.setVisible(False)
        right.addWidget(self.ask_bar)
        self.view = _View(self.seek)
        self.view.setMinimumSize(VIEW, VIEW + BAR)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right.addWidget(self.view, 1)
        legend = QLabel(
            "<span style='color:#e69f00'>■ actor (focal animal)</span> &nbsp; "
            "<span style='color:#56b4e9'>■ recipient</span> &nbsp; "
            "<span style='color:#969696'>■ others</span> &nbsp; · &nbsp; "
            "● nose &nbsp; ○ tail base &nbsp; — spine &nbsp; · &nbsp; "
            f"yellow border = the bout, grey = {PAD_S:g} s either side; timeline: the bout's parts")
        legend.setStyleSheet("color: #a2a7ad; font-size: 11px;")
        legend.setWordWrap(True)
        right.addWidget(legend)
        rows = QGridLayout()            # two rows: one row of all the buttons is wider than a laptop screen
        rows.setSpacing(4)
        for i, (text, slot) in enumerate((("< Back (B)", self.prev_bout), ("Accept (A)", self.accept),
                           ("Reject (R)", self.reject), ("⚑ Needs review (V)", self.flag), ("Split (X)", self.split),
                           ("Merge (M)", self.merge), ("Swap roles (W)", self.swap_roles),
                           ("Head/tail swapped (F)", self.flip), ("Skip (S)", self.skip), ("Undo (Z)", self.undo),
                           ("Play/Pause (Space)", self.toggle_play), ("Save clip (C)", self.save_clip),
                           ("Speed trace (T)", self.toggle_speed),
                           ("Next (N) >", self.next_bout))):
            btn = QPushButton(text)
            btn.setFocusPolicy(Qt.NoFocus)
            btn.clicked.connect(lambda _=False, s=slot: s())
            rows.addWidget(btn, i // 7, i % 7)
        right.addLayout(rows)
        self.clip_note = QLabel("")
        self.clip_note.setStyleSheet("color: #a2a7ad; font-size: 11px;")
        self.clip_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.clip_note)
        root.addLayout(right, 1)
        self._fit_screen()

    def _fit_screen(self):
        """Open at 1400 x 980, or as large as the screen allows, centred."""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1400, 980)
            return
        free = screen.availableGeometry()
        w, h = min(1400, free.width() - 20), min(980, free.height() - 40)     # 40: the title bar
        self.resize(w, h)
        self.move(free.x() + (free.width() - w) // 2, free.y() + (free.height() - h - 30) // 2)

    def _proposed(self, b: Optional[Dict] = None) -> str:
        b = b or self.bouts[self.idx]
        return KIND_TO_LABEL.get(b["kind"], b["kind"])

    def _show_decision(self, i: int):
        rows = self.decisions.get(self.bouts[i]["bout_id"])
        item = self.table.item(i, 3)
        if not rows:
            item.setText("")
            return
        d = rows[0]
        if d["decision"] == "reject":
            text = "✗"
        elif d["decision"] == "flag":
            text = "⚑ needs review"
        elif d["decision"] == "skip":
            text = "skipped"
        elif len(rows) == 1 and d.get("label") == self._proposed(self.bouts[i]):
            text = "✓"
        else:
            text = "→ " + " | ".join(r.get("label", "") for r in rows)
        b = self.bouts[i]
        if d.get("actor") and not _same(d.get("actor"), b.get("focal")):
            text += " (roles swapped)"
        if d.get("flipped") == "1":
            text += " (head/tail)"
        if d.get("names_ok"):
            text += f" · names: {d['names_ok']}"
        item.setText(text)

    # ---------------------------------------------------------------- playback
    def _keypoints(self, b: Dict) -> Optional[_Keypoints]:
        p = b.get("tracks_csv") or ""
        if not p or not os.path.exists(p):
            return None
        if p not in self._kp_cache:
            self._kp_cache[p] = _Keypoints(p)
        return self._kp_cache[p]

    def _tag_fixes(self, b: Dict) -> Optional[_TagFixes]:
        p = b.get("tags_csv") or ""
        if not p or not os.path.exists(p):
            return None
        if p not in self._tag_cache:
            self._tag_cache[p] = _TagFixes(p)
        return self._tag_cache[p]

    def _name(self, track, frame: Optional[int] = None) -> str:
        """The animal's name on ``track`` at ``frame`` ("?" when the track has none there), from the
        tracks file's ``name`` column; empty for bouts without names."""
        kp = self._keypoints(self.bouts[self.idx])
        if kp is None or not kp.named or track in (None, ""):
            return ""
        r = kp.get(frame, track)
        return (r.get("name") if r else "") or "?"

    def bout_names(self) -> str:
        """The names shown on the bout's actor and recipient, as ``actor>recipient`` (empty without names).
        A bout of several pairs has one entry each, a group one for each change of its members."""
        b = self.bouts[self.idx]
        if b.get("group"):
            return ";".join(dict.fromkeys(names for _, names, _ in parse_group(b["group"]) if names))
        kp = self._keypoints(b)
        if kp is None or not kp.named:
            return ""
        out: List[str] = []
        for f in range(int(b["frame0"]), int(b["frame1"]) + 1):
            who = [self._name(t, f) if kp.get(f, t) else None for t in self._marked(f)]
            text = ">".join(who) if None not in who else ""
            if text and text not in out:
                out.append(text)
        return ";".join(out)

    def _track_store(self, b: Dict):
        from .track_store import TrackMaskReader, store_exists
        p = b.get("tracks_h5") or ""
        if not p or not store_exists(p):         # finds paths too long for Windows, which os.path.exists does not
            return None
        if p not in self._h5_cache:
            self._h5_cache[p] = TrackMaskReader(p)
        return self._h5_cache[p]

    def _role(self, track) -> str:
        if _same(track, self.actor):
            return "actor"
        if _same(track, self.recipient):
            return "recipient"
        return "other"

    def _pair_at(self, frame: int):
        """The (leader, follower) of the bout's episode at ``frame`` -- the one under way,
        else the nearest in time -- for bouts that list their ``pairs`` (a chase is often
        several pairs of tracks in turn). None when the bout lists none."""
        b = self.bouts[self.idx]
        if getattr(self, "_pairs_key", None) != b["bout_id"]:
            from .trail_chase import parse_pairs
            self._pairs_key, self._pairs = b["bout_id"], parse_pairs(b.get("pairs") or "")
        if not self._pairs:
            return None
        le, fo, _, _ = min(self._pairs, key=lambda p: 0 if p[2] <= frame <= p[3] else min(abs(frame - p[2]), abs(frame - p[3])))
        return le, fo

    def _marked(self, frame: int):
        pair = self._pair_at(frame)
        if pair is None:
            return (self.actor, self.recipient)
        swapped = not _same(self.actor, self.bouts[self.idx].get("focal"))
        return (pair[0], pair[1]) if swapped else (pair[1], pair[0])

    def _role_at(self, track, frame: int) -> str:
        pair = self._pair_at(frame)
        if pair is None:
            return self._role(track)
        actor, recipient = self._marked(frame)
        return "actor" if _same(track, actor) else "recipient" if _same(track, recipient) else "other"

    def _draw_animals(self, img, frame: int, kp, store, scale: float) -> list:
        """Masks, spines, noses and tail bases in role colours. Returns where the role
        labels go (role, x, y in frame pixels); they are drawn at playback, so a relabelled
        segment shows its new label at once."""
        from .mask_pose import mask_geometry
        if self.bouts[self.idx].get("group"):
            return self._draw_group(img, frame, store, scale)
        dets = store.detections_for_frame(frame) if store is not None else []
        overlay = img.copy()
        for d in dets:
            m = d["mask"]
            if m is None:
                continue
            overlay[m.astype(bool)] = ROLE_COLOURS[self._role(d["object_id"])]
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, dst=img)
        lw = max(1, int(round(2 * scale)))
        tags = []
        for d in dets:
            role = self._role(d["object_id"])
            col = ROLE_COLOURS[role]
            m = d["mask"]
            if m is None:
                continue
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, col, lw)
            if role != "other":
                x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                g = mask_geometry(m[y1:y2 + 1, x1:x2 + 1], (x1, y1))
                if g is not None:
                    cv2.polylines(img, [g["spine"].astype(np.int32)], False, col, lw)
                tags.append((role, (d["bbox"][0] + d["bbox"][2]) / 2, d["bbox"][1] - 8 * scale))
        for track in self._marked(frame):
            r = kp.get(frame, track) if kp else None
            if _num(r, "nose_x") is None:
                # Tracks with a position only (motion particles): a ring round the animal.
                if _num(r, "cx") is not None and store is None:
                    c = (int(_num(r, "cx")), int(_num(r, "cy")))
                    cv2.circle(img, c, int(22 * scale), (20, 20, 20), lw + 2)
                    role = self._role_at(track, frame)
                    cv2.circle(img, c, int(22 * scale), ROLE_COLOURS[role], lw)
                    tags.append((role, c[0], c[1] - 34 * scale, self._name(track, frame)))
                continue
            col = ROLE_COLOURS[self._role(track)]
            nose = (int(_num(r, "nose_x")), int(_num(r, "nose_y")))
            tb = (int(_num(r, "tb_x")), int(_num(r, "tb_y")))
            cv2.circle(img, nose, int(7 * scale), (20, 20, 20), -1)
            cv2.circle(img, nose, int(5 * scale), col, -1)
            cv2.circle(img, tb, int(7 * scale), (20, 20, 20), lw + 2)
            cv2.circle(img, tb, int(7 * scale), col, lw)
            if store is None:
                tags.append((self._role(track), nose[0], nose[1] - 28 * scale))
        if kp is not None and kp.named and store is None:
            for track in kp.tracks.get(frame, ()):              # the other animals: a thin ring and the name
                r = kp.get(frame, track)
                if self._role_at(track, frame) == "other" and r.get("name") and _num(r, "cx") is not None:
                    c = (int(_num(r, "cx")), int(_num(r, "cy")))
                    cv2.circle(img, c, int(20 * scale), ROLE_COLOURS["other"], max(1, lw // 2))
                    tags.append(("other", c[0], c[1] - 32 * scale, r["name"]))
        return tags

    def _group_at(self, frame: int):
        """(names, where) of the bout's group at ``frame``: its last entry so far, the first one before it forms."""
        g = parse_group(self.bouts[self.idx].get("group") or "")
        if not g:
            return "", None
        return max((e for e in g if e[0] <= frame), key=lambda e: e[0], default=g[0])[1:]

    def _draw_group(self, img, frame: int, store, scale: float) -> list:
        """The pile's outline and its members' names; a thin grey outline on everyone else. Outlines only: what
        shows who somebody is (a head cap, a shaved patch) stays readable."""
        names, at = self._group_at(frame)
        if store is None:
            return [("group", at[0], at[1] - 60 * scale, names)] if at and names else []
        rows = store.rows_for_frame(frame)
        if not rows:                             # tracked every few frames, or held while nothing moved: the last masks
            seen = store.frames_present()
            i = int(np.searchsorted(seen, frame, side="right")) - 1
            if i < 0 or frame - seen[i] > GROUP_HOLD_S * store.fps:
                return []
            frame = seen[i]
        masks = [d["mask"] for d in store.detections_for_frame(frame) if d["mask"] is not None and d["mask"].any()]
        cnts, inside = pile_outline(masks, at)
        for i, m in enumerate(masks):
            if i not in inside:
                other, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, other, -1, ROLE_COLOURS["other"], max(1, int(round(1.5 * scale))), cv2.LINE_AA)
        if not cnts:
            return []
        cv2.drawContours(img, cnts, -1, (20, 20, 20), max(2, int(round(6 * scale))), cv2.LINE_AA)
        cv2.drawContours(img, cnts, -1, ROLE_COLOURS["actor"], max(1, int(round(4 * scale))), cv2.LINE_AA)
        p = np.concatenate(cnts)[:, 0]
        return [("group", float(p[:, 0].min() + p[:, 0].max()) / 2, float(p[:, 1].min()) - 10 * scale, names)] if names else []

    def _bout_fps(self, b: Dict) -> float:
        cap = cv2.VideoCapture(b["video"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        cap.release()
        return fps

    def _render(self, b: Dict, fps: float, k: int):
        """Yield (frame image, video frame number, label anchors) for the bout and its
        padding, every k-th frame."""
        cap = cv2.VideoCapture(b["video"])
        try:
            yield from self._read(cap, b, fps, k)
        finally:
            cap.release()

    def _read(self, cap, b: Dict, fps: float, k: int):
        f0, f1 = int(b["frame0"]), int(b["frame1"])
        pad = int(round(PAD_S * fps))
        start = max(0, f0 - pad)
        kp = self._keypoints(b)
        store = self._track_store(b)
        ids = [x for x in (self.actor, self.recipient) if x not in (None, "")]
        pts = []
        if kp:
            for f in range(f0, f1 + 1):
                for i in ids:
                    r = kp.get(f, i)
                    if _num(r, "cx") is not None:
                        pts.append((_num(r, "cx"), _num(r, "cy")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        centre, side = None, None
        for f in range(start, f1 + pad + 1):
            if (f - start) % k:
                if k < SEEK_FROM and not cap.grab():
                    break
                continue
            if k >= SEEK_FROM:                   # a long bout: jumping is quicker than reading what is not shown
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            if centre is None:
                if pts:
                    centre = np.mean(pts, axis=0)
                    side = int(min(h, w, max(360, 2.6 * np.ptp(np.array(pts), axis=0).max() + 300)))
                elif b.get("group"):                       # who comes and goes matters: the whole picture
                    centre, side = np.array([w / 2, h / 2]), None
                elif b.get("cx"):
                    centre, side = np.array([float(b["cx"]), float(b["cy"])]), min(h, w, 720)
                else:
                    centre, side = np.array([w / 2, h / 2]), None
            scale = (side or max(h, w)) / VIEW          # drawing sizes in view pixels
            tags = self._draw_animals(img, f, kp, store, scale) if (kp or store is not None) else []
            fixes = self._tag_fixes(b)
            tags += [("fix", x, y, n, a) for n, x, y, a in fixes.recent(f)] if fixes else []
            x0 = y0 = 0
            if side:
                x0 = int(np.clip(centre[0] - side / 2, 0, w - side))
                y0 = int(np.clip(centre[1] - side / 2, 0, h - side))
                img = img[y0:y0 + side, x0:x0 + side]
            z = VIEW / max(img.shape[:2])
            img = cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
            yield img, f, [(t[0], (t[1] - x0) * z, (t[2] - y0) * z) + tuple(t[3:]) for t in tags]

    def _start_loading(self, b: Dict, fps: float):
        if self._loader is not None:
            # Not waited for (a network drive can hold it for seconds), but kept until it ends:
            # a running thread that is thrown away takes the program with it.
            old = self._loader
            old.stop()
            self._old_loaders = [x for x in getattr(self, "_old_loaders", []) if x.isRunning()] + [old]
            self._loader = None
        self._gen += 1
        n = int(b["frame1"]) - int(b["frame0"]) + 1 + 2 * int(round(PAD_S * fps))
        self._step_k = max(1, -(-n // MAX_FRAMES))
        if self._step_k >= SEEK_FROM:
            self._step_k = max(self._step_k, -(-n // LAPSE_FRAMES))
        self._frames, self._frame_ids, self._tags = [], [], []
        it = self._render(b, fps, self._step_k)
        if not BACKGROUND:
            for item in it:
                self._add_frame(self._gen, item)
            self._loading = False
            return
        self._loading = True
        self._loader = _Loader(self._gen, it)
        self._loader.frame.connect(self._add_frame)
        self._loader.done.connect(self._loaded)
        self._loader.start()

    def _add_frame(self, gen: int, item):
        if gen != self._gen:
            return
        img, f, tags = item
        self._frames.append(img)
        self._frame_ids.append(f)
        self._tags.append(tags)

    def _loaded(self, gen: int):
        if gen == self._gen:
            self._loading = False
            self._update_info()

    def wait_loaded(self, timeout_s: float = 30.0):
        """Process events until the bout's frames are in (tests, scripts)."""
        t0 = time.time()
        while self._loading and time.time() - t0 < timeout_s:
            QApplication.processEvents()
            time.sleep(0.01)

    def seek(self, frac: float):
        """Jump to a point of the timeline (0-1) and pause."""
        if not self._frame_ids:
            return
        b = self.bouts[self.idx]
        a = int(b["frame0"]) - int(round(PAD_S * getattr(self, "_fps", 15.0)))
        z = int(b["frame1"]) + int(round(PAD_S * getattr(self, "_fps", 15.0)))
        target = a + frac * (z - a)
        self._pos = int(np.argmin(np.abs(np.array(self._frame_ids) - target)))
        self._playing = False
        self._tick()

    def show_bout(self, i: int, keep_roles: bool = False):
        if not self.bouts:
            return
        self.idx = max(0, min(i, len(self.bouts) - 1))
        self._ask(False)
        b = self.bouts[self.idx]
        f0, f1 = int(b["frame0"]), int(b["frame1"])
        saved = self.decisions.get(b["bout_id"])
        if not keep_roles:
            self.actor, self.recipient = b.get("focal", ""), b.get("other", "")
            self.flipped = False
            if saved and saved[0]["decision"] not in ("reject", "skip", "flag") and saved[0].get("frame0"):
                self.actor, self.recipient = saved[0].get("actor", ""), saved[0].get("recipient", "")
                self.segments = [{"start": int(r["frame0"]), "end": int(r["frame1"]), "label": r.get("label") or None,
                                  "proposed": r.get("label") or None} for r in saved]
            else:
                self.segments = parse_segments(b.get("segments", ""), f0, f1)
        fps = self._bout_fps(b)
        self._fps = fps
        self._pos = 0
        self._playing = True
        self._start_loading(b, fps)
        self._set_pace()
        self.table.selectRow(self.idx)
        self._update_info()
        self._update_progress()
        self._tick()

    def _update_info(self):
        b = self.bouts[self.idx]
        dur = (int(b["frame1"]) - int(b["frame0"]) + 1) / getattr(self, "_fps", 15.0)
        parts = " → ".join(self._seg_label(s) for s in self.segments)
        who = f"  actor: track {self.actor}" if not b.get("group") else "  one group"
        if self.recipient:
            who += f" → recipient: track {self.recipient}"
        speed = f"  (real time, 1 frame in {self._step_k})" if self._step_k > 1 else ""
        loading = "  loading..." if self._loading else ""
        self.lbl_info.setText(f"#{b['bout_id']}  {parts}  {dur:.1f} s{speed}{who}   "
                              f"{os.path.basename(b['video'])} frames {b['frame0']}-{b['frame1']}{loading}")

    def _seg_label(self, seg: Dict) -> str:
        return seg["label"] or self._proposed()

    def _seg_at(self, frame: int) -> int:
        """Index of the segment holding ``frame`` (padding counts to the nearest)."""
        for i, s in enumerate(self.segments):
            if frame <= s["end"]:
                return i
        return len(self.segments) - 1

    def _timeline(self, width: int) -> np.ndarray:
        bar = np.full((BAR, width, 3), 35, np.uint8)
        if not self._frame_ids:
            return bar
        b = self.bouts[self.idx]
        pad = int(round(PAD_S * getattr(self, "_fps", 15.0)))
        a, z = int(b["frame0"]) - pad, int(b["frame1"]) + pad
        span = max(1, z - a + 1)

        def x(f):
            return int(round((f - a) / span * (width - 1)))

        cur = self._seg_at(self._frame_ids[self._pos])
        for i, s in enumerate(self.segments):
            lab = self._seg_label(s)
            col = LABEL_COLOURS[self.ethogram.index(lab) % len(LABEL_COLOURS)] if lab in self.ethogram else (120, 120, 120)
            x1, x2 = x(s["start"]), x(s["end"] + 1)
            cv2.rectangle(bar, (x1, 4), (max(x1 + 1, x2 - 1), BAR - 5), col, -1)
            if i == cur:
                cv2.rectangle(bar, (x1, 2), (max(x1 + 1, x2 - 1), BAR - 3), (255, 255, 255), 2)
            (tw, _), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            if tw < x2 - x1 - 6:
                cv2.putText(bar, lab, (x1 + 4, BAR // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1,
                            cv2.LINE_AA)
            if i > 0:
                cv2.line(bar, (x1, 0), (x1, BAR - 1), (255, 255, 255), 2)
        px = x(self._frame_ids[self._pos])
        cv2.line(bar, (px, 0), (px, BAR - 1), (255, 255, 255), 1)
        return bar

    def _tick(self):
        if not self._frames:
            if not self._loading:
                self.view.setText("Could not read this bout's frames.")
            return
        self._pos = min(self._pos, len(self._frames) - 1)
        img = self._compose(self._pos)
        if self.slow > 1:                                    # always said in the picture: speed decides what looks like a chase
            draw_tag(img, f"1/{self.slow} SPEED", (70, 34), (0, 200, 255))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888)
        self.view.setPixmap(QPixmap.fromImage(qimg.copy()))
        if self._playing:
            nxt = self._pos + 1
            if nxt >= len(self._frames):
                nxt = self._pos if self._loading else 0      # wait for frames still loading
            self._pos = nxt

    def _compose(self, pos: int, caption: str = "") -> np.ndarray:
        """Frame ``pos`` of the bout as shown: border, labels, timeline (BGR)."""
        img = self._frames[pos].copy()
        b = self.bouts[self.idx]
        f = self._frame_ids[pos]
        inb = int(b["frame0"]) <= f <= int(b["frame1"])
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 200, 255) if inb else (90, 90, 90), 6)
        actor_label = self._seg_label(self.segments[self._seg_at(f)])
        rec_label = recipient_label(actor_label, self.recipient)
        if self.show_tags:
            self._draw_fixes(img, [t for t in self._tags[pos] if t[0] == "fix"], f)
        for role, x, y, *more in self._tags[pos]:
            name = more[0] if more else ""
            if role == "fix":
                continue
            if role in ("other", "group"):
                draw_tag(img, name, (x, y), ROLE_COLOURS["actor" if role == "group" else role], 0.75)
                continue
            text = actor_label if role == "actor" else rec_label
            if text and actor_label not in MUTUAL:
                text = (text + " →") if (role == "actor" and rec_label) else ("← " + text if role == "recipient" else text)
            text = f"{name} {text}".strip()
            if text:
                draw_tag(img, text, (x, y), ROLE_COLOURS[role])
        if caption:
            cv2.putText(img, caption, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, caption, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        keep, self._pos = self._pos, pos                     # the timeline marks the frame being drawn
        bar = self._timeline(img.shape[1])
        self._pos = keep
        strip = self._speed_strip(img.shape[1], f)
        return np.vstack([img] + ([strip] if strip is not None else []) + [bar])

    def _draw_fixes(self, img, fixes: list, frame: int):
        """The tags' own fixes: a small diamond each, fading over half a second, in the colour of the
        animal the name is on (actor, recipient, anyone else). The newest one is larger, and named
        unless its colour says whose it is."""
        if not fixes:
            return
        actor, recipient = (self._name(t, frame) for t in self._marked(frame))
        newest = {n: a for _r, _x, _y, n, a in fixes}
        for _r, x, y, name, age in fixes:
            if not (-20 < x < img.shape[1] + 20 and -20 < y < img.shape[0] + 20):
                continue
            col = ROLE_COLOURS["actor" if name == actor else "recipient" if name == recipient else "other"]
            col = tuple(int(c * (1 - 0.6 * age / _TagFixes.KEEP)) for c in col)
            last = newest.get(name) == age
            q = 5 if last else 3
            cv2.polylines(img, [np.array([(x, y - q), (x + q, y), (x, y + q), (x - q, y)], np.int32)], True, col, 1, cv2.LINE_AA)
            if last and name not in (actor, recipient):
                newest.pop(name)                                 # two fixes in one frame: one name
                cv2.putText(img, name, (int(x) + 8, int(y) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img, name, (int(x) + 8, int(y) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    def _speeds(self, b: Dict):
        """The actor's and the recipient's speed over the bout and its padding, when the
        tracks file has a ``speed`` column (body lengths a second): [(frames, speeds,
        colour, name)]."""
        key = (b["bout_id"], str(self.actor), str(self.recipient))
        if getattr(self, "_speed_key", None) != key:
            kp = self._keypoints(b)
            pad = int(round(PAD_S * getattr(self, "_fps", 15.0)))
            a, z = int(b["frame0"]) - pad, int(b["frame1"]) + pad
            out = []
            for who, role in ((self.actor, "actor"), (self.recipient, "recipient")):
                if kp is None or who in (None, ""):
                    continue
                pts = [(f, _num(kp.get(f, who), "speed")) for f in range(a, z + 1)]
                pts = [(f, v) for f, v in pts if v is not None]
                if len(pts) > 1:
                    out.append((np.array([p[0] for p in pts]), np.array([p[1] for p in pts]),
                                ROLE_COLOURS[role], f"{role} (track {who})"))
            self._speed_key, self._speed_series, self._speed_span = key, out, (a, z)
        return self._speed_series, self._speed_span

    def _speed_strip(self, width: int, frame: int) -> Optional[np.ndarray]:
        if not self.show_speed:
            return None
        b = self.bouts[self.idx]
        series, (a, z) = self._speeds(b)
        if not series:
            return None
        from .chase_clips import speed_strip
        return speed_strip(width, SPEED_BAR, a, z, series, frame, (int(b["frame0"]), int(b["frame1"])))

    def clip_path(self, b: Optional[Dict] = None) -> str:
        b = b or self.bouts[self.idx]
        stem = os.path.splitext(os.path.basename(self.bouts_csv))[0]
        return os.path.join(os.path.dirname(os.path.abspath(self.bouts_csv)), "clips",
                            f"{stem}_bout{b['bout_id']}_{self._proposed(b) or 'bout'}.mp4")

    def save_clip(self, path: Optional[str] = None) -> Optional[str]:
        """Write the bout as it is shown (labels, border, timeline) to an MP4 in a
        ``clips`` folder beside the bouts file. Returns the file, or None when the
        bout's frames are not in yet."""
        from .chase_clips import Writer
        if not self._frames or self._loading:
            self.clip_note.setText("Still loading this bout: try again in a moment.")
            return None
        b = self.bouts[self.idx]
        path = path or self.clip_path(b)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        name = os.path.splitext(os.path.basename(str(b.get("video", ""))))[0]
        caption = f"{name}  frame {b['frame0']}  bout {b['bout_id']}"
        first = self._compose(0, caption)
        W = Writer(path, first.shape[1], first.shape[0], getattr(self, "_fps", 15.0) / max(1, self._step_k))
        W.write(first)
        for i in range(1, len(self._frames)):
            W.write(self._compose(i, caption))
        W.close()
        self.clip_note.setText(f"Saved {path}")
        return path

    def toggle_play(self):
        self._playing = not self._playing

    def _set_pace(self):
        """Real time (also when frames are left out), or as much slower as was asked for."""
        self._timer.start(int(1000 * self._step_k * self.slow / self._fps))

    def change_speed(self, by: int):
        """Slower (1) or faster (-1), between real time and the slowest."""
        k = min(max(SLOWER.index(self.slow) + by, 0), len(SLOWER) - 1)
        if SLOWER[k] == self.slow:
            return
        self.slow = SLOWER[k]
        self.btn_faster.setEnabled(k > 0)
        self.btn_slower.setEnabled(k < len(SLOWER) - 1)
        self._set_pace()
        playing, self._playing = self._playing, False        # (the note in the picture, without moving on)
        self._tick()
        self._playing = playing

    def step(self, n: int):
        self._playing = False
        if self._frames:
            self._pos = (self._pos + n) % len(self._frames)
            self._tick()

    def _update_progress(self):
        n = sum(1 for b in self.bouts if b["bout_id"] in self.decisions)
        self.lbl_progress.setText(f"{n} of {len(self.bouts)} reviewed")

    # ---------------------------------------------------------------- segments
    def split(self):
        """Split the segment under the playhead at the current frame (a frame of the bout,
        not a segment's first)."""
        if not self._frames:
            return
        f = self._frame_ids[self._pos]
        b = self.bouts[self.idx]
        if not (int(b["frame0"]) < f <= int(b["frame1"])):
            return
        i = self._seg_at(f)
        s = self.segments[i]
        if f <= s["start"]:
            return
        self.segments[i:i + 1] = [dict(s, end=f - 1), dict(s, start=f)]
        self._playing = False
        self._update_info()
        self._tick()

    def merge(self):
        """Merge the segment under the playhead into the one before it (the first into the
        next); the earlier segment's label is kept."""
        if len(self.segments) < 2 or not self._frames:
            return
        i = self._seg_at(self._frame_ids[self._pos])
        j = i - 1 if i > 0 else 0
        a, b = self.segments[j], self.segments[j + 1]
        self.segments[j:j + 2] = [dict(a, end=b["end"])]
        self._update_info()
        self._tick()

    # ---------------------------------------------------------------- decisions
    def _decide(self, decision: str):
        b = self.bouts[self.idx]
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        if decision in ("reject", "skip", "flag"):
            rows = [{"bout_id": b["bout_id"], "seg": 0, "frame0": b["frame0"], "frame1": b["frame1"],
                     "kind": b["kind"], "decision": decision, "label": "", "actor": self.actor,
                     "recipient": self.recipient, "actor_label": "", "recipient_label": "",
                     "flipped": "0", "reviewed_at": now}]
        else:
            rows = []
            for i, s in enumerate(self.segments):
                lab = self._seg_label(s)
                proposed = s.get("proposed") or self._proposed()
                rows.append({"bout_id": b["bout_id"], "seg": i, "frame0": s["start"], "frame1": s["end"],
                             "kind": b["kind"], "decision": "accept" if lab == proposed else "relabel",
                             "label": lab, "actor": self.actor, "recipient": self.recipient,
                             "actor_label": lab, "recipient_label": recipient_label(lab, self.recipient),
                             "flipped": "1" if self.flipped else "0", "reviewed_at": now})
        names = self.bout_names()
        for r in rows:
            r["names"] = names
        self._undo.append((self.idx, self.decisions.get(b["bout_id"])))
        self.decisions[b["bout_id"]] = rows
        save_review(self.out_path, self.decisions)
        self._show_decision(self.idx)
        self._update_progress()
        if decision not in ("reject", "skip") and names.replace("?", "").strip(">;"):
            self._ask(True)                      # what it is has been saved; now the names
        else:
            self.next_bout()

    def _ask(self, on: bool):
        self._asking = on
        group = bool(self.bouts and self.bouts[self.idx].get("group"))
        self.ask_label.setText("Are the group's members right?" if group else "Are the names right?")
        self.swap_btn.setVisible(not group)      # nobody to swap in a group
        self.ask_bar.setVisible(on)

    def answer_names(self, answer: str):
        """The second question's answer (yes, swapped, wrong, unsure), saved with the bout."""
        if not self._asking or (answer == "swapped" and self.bouts[self.idx].get("group")):
            return
        for r in self.decisions[self.bouts[self.idx]["bout_id"]]:
            r["names_ok"] = answer
        save_review(self.out_path, self.decisions)
        self._show_decision(self.idx)
        self._ask(False)
        self.next_bout()

    def undo(self):
        """Take back the last decision (as many times as there are) and show that bout."""
        if not self._undo:
            return
        idx, before = self._undo.pop()
        bid = self.bouts[idx]["bout_id"]
        if before is None:
            self.decisions.pop(bid, None)
        else:
            self.decisions[bid] = before
        save_review(self.out_path, self.decisions)
        self._show_decision(idx)
        self._update_progress()
        self.show_bout(idx)

    def accept(self):
        self._decide("accept")

    def reject(self):
        self._decide("reject")

    def skip(self):
        self._decide("skip")

    def toggle_speed(self):
        """Show or hide the two animals' speed against time under the clip (tracks with a
        ``speed`` column only)."""
        self.show_speed = not self.show_speed
        if not self._playing:
            self._tick()

    def toggle_tags(self):
        """Show or hide the tags' own fixes (bouts with a ``tags_csv``)."""
        self.show_tags = not self.show_tags
        if not self._playing:
            self._tick()

    def flag(self):
        """Needs a closer look: neither right nor wrong as it stands (the wrong animal
        marked, too many animals to tell). Listed as ``flag`` in the review file."""
        self._decide("flag")

    def flip(self):
        """The behaviour is right but head and tail were swapped on the actor."""
        self.flipped = True
        self._decide("accept")

    def relabel(self, k: int):
        """One segment: relabel the bout and move on. Several: label the segment under the
        playhead and stay, so the others can be labelled before accepting."""
        if not 0 <= k < len(self.ethogram):
            return
        if len(self.segments) == 1:
            self.segments[0]["label"] = self.ethogram[k]
            self._decide("accept")
            return
        f = self._frame_ids[self._pos] if self._frames else int(self.bouts[self.idx]["frame0"])
        self.segments[self._seg_at(f)]["label"] = self.ethogram[k]
        self._update_info()
        self._tick()

    def swap_roles(self):
        """The other animal is the one doing it: exchange actor and recipient and replay."""
        if self.recipient in (None, ""):
            return
        self.actor, self.recipient = self.recipient, self.actor
        self.show_bout(self.idx, keep_roles=True)

    def next_bout(self):
        if self.idx < len(self.bouts) - 1:
            self.show_bout(self.idx + 1)

    def prev_bout(self):
        if self.idx > 0:
            self.show_bout(self.idx - 1)

    def keyPressEvent(self, e):
        k = e.key()
        if self._asking:                         # the names question takes its four keys first
            for key, answer, _text in NAME_ANSWERS:
                if k == getattr(Qt, f"Key_{key}"):
                    self.answer_names(answer)
                    return
            if k in _QT_KEYS or k in (Qt.Key_F, Qt.Key_V, Qt.Key_X, Qt.Key_M):
                return                           # one answer to the first question is in already
        actions = {Qt.Key_U: self.toggle_tags, Qt.Key_A: self.accept, Qt.Key_R: self.reject, Qt.Key_F: self.flip,
                   Qt.Key_W: self.swap_roles, Qt.Key_S: self.skip, Qt.Key_Space: self.toggle_play,
                   Qt.Key_X: self.split, Qt.Key_M: self.merge, Qt.Key_C: self.save_clip, Qt.Key_V: self.flag, Qt.Key_T: self.toggle_speed,
                   Qt.Key_Comma: lambda: self.step(-1), Qt.Key_Period: lambda: self.step(1),
                   Qt.Key_Z: self.undo,
                   Qt.Key_Down: lambda: self.change_speed(1), Qt.Key_Up: lambda: self.change_speed(-1),
                   Qt.Key_N: self.next_bout, Qt.Key_Right: self.next_bout,
                   Qt.Key_B: self.prev_bout, Qt.Key_Left: self.prev_bout}
        if k in actions:
            actions[k]()
        elif k in _QT_KEYS and KEYS.index(_QT_KEYS[k]) < len(self.ethogram):
            self.relabel(KEYS.index(_QT_KEYS[k]))
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        self._timer.stop()
        # every loader still at work, the ones of bouts already left too: a mask file closed under one of them, or a
        # running thread thrown away, takes the program down. One jump on a network drive can take several seconds.
        busy = [x for x in [self._loader, *getattr(self, "_old_loaders", [])] if x is not None]
        for x in busy:
            x.stop()
        for x in busy:
            x.wait(30000)
        for store in self._h5_cache.values() if not any(x.isRunning() for x in busy) else ():
            try:
                store.close()
            except Exception:
                pass
        super().closeEvent(e)


def _view_room() -> int:
    """Largest view side this screen can show with the text and buttons around it."""
    screen = QApplication.primaryScreen()
    return screen.availableGeometry().height() - BAR - 220 if screen is not None else 4000


@plain_errors
def main(argv=None):
    p = argparse.ArgumentParser(prog="behavior-review",
                                description="Behavior Focus Session: review candidate behaviour bouts, "
                                            "one key per decision.")
    p.add_argument("--bouts", required=True, help="Bouts CSV (video, frame0, frame1, kind, ...).")
    p.add_argument("--ethogram", default="",
                   help="Comma-separated behaviours for keys 1-9, 0, -, =, H, O (default: the rodent set).")
    p.add_argument("--view-size", type=int, default=VIEW, metavar="PX",
                   help="Side of the video view in screen pixels (default: %(default)s). Larger helps when a "
                        "bout shows a whole room and the animals are small. Reduced if the screen is too small.")
    p.add_argument("--pad", type=float, default=PAD_S, metavar="S",
                   help="Seconds shown before and after each bout (default: %(default)s).")
    args = p.parse_args(argv)
    if not 0 <= args.pad <= 60:
        p.error("--pad must be between 0 and 60")
    globals()["PAD_S"] = args.pad
    if not 200 <= args.view_size <= 4000:
        p.error("--view-size must be between 200 and 4000")
    globals()["VIEW"] = args.view_size
    try:
        from .mask_tracker_gui import _host_like_startup
        _host_like_startup()
    except Exception:
        pass
    app = QApplication.instance() or QApplication(sys.argv[:1])
    globals()["VIEW"] = max(200, min(VIEW, _view_room()))
    eth = [s.strip() for s in args.ethogram.split(",") if s.strip()] or None
    win = BehaviorReviewWindow(args.bouts, eth)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    raise SystemExit(main())
