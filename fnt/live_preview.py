"""A live preview window for command-line runs.

A run started from the command line has no window of its own, so nothing on
screen says what it is doing. Every FNT command that does real work takes

    --live-preview on|off        (default: on)

and, when on, opens this window: the picture the algorithm is working on with
what it has found drawn on it, a headline, a few lines of detail, a progress
bar and how fast it runs. The window only watches. Closing it turns the preview
off and the run carries on; nothing is written by it.

For a command::

    from fnt import live_preview
    live_preview.add_argument(parser)                       # --live-preview on|off
    pv = live_preview.open(args.live_preview, "Motion chases")
    ...
    if pv.due():                                            # a few times a second, whatever the work's speed
        pv.show(picture_bgr)                                # draw on a copy of the frame first
    pv.status("Stretch 2 of 4", ["3 chases so far", ...])
    pv.progress(done, total)
    pv.close()

``open`` always returns something with these methods: with the preview off, or
on a machine with no screen, it is a stand-in that does nothing, so the work's
own code does not have to ask. ``due()`` is cheap and is False for the stand-in,
so drawing the picture can be skipped when nobody will see it.

The default can be set for a whole session with the environment variable
``FNT_LIVE_PREVIEW=off`` (tests, a machine reached without a screen).
"""
from __future__ import annotations

import os
import sys
import time
from typing import Optional, Sequence

#: The picture is redrawn at most this often (times a second), however fast the work runs.
MAX_FPS = 10.0
#: ... and drawing takes at most this share of the run's time: on a busy machine the picture changes less often.
MAX_SHARE = 0.05


def default() -> str:
    """"on" unless ``FNT_LIVE_PREVIEW`` says off."""
    return "off" if os.environ.get("FNT_LIVE_PREVIEW", "").strip().lower() in ("off", "0", "no", "false") else "on"


def add_argument(parser) -> None:
    """Give a command ``--live-preview on|off``."""
    parser.add_argument("--live-preview", dest="live_preview", choices=["on", "off"], default=default(),
                        help="Show a window with what the run is doing as it goes: the picture being worked on, "
                             "what was found, progress (default: on). Closing the window does not stop the run.")


class NoPreview:
    """The stand-in when the preview is off: the same calls, doing nothing."""

    on = False

    def due(self) -> bool:
        return False

    def show(self, image=None, force: bool = False) -> bool:
        return False

    def status(self, headline: Optional[str] = None, lines: Optional[Sequence[str]] = None) -> None:
        pass

    def progress(self, done: float, total: float, note: str = "") -> None:
        pass

    def pump(self) -> None:
        pass

    def close(self) -> None:
        pass


def _no_screen() -> bool:
    return os.environ.get("QT_QPA_PLATFORM", "").split(":")[0] in ("offscreen", "minimal") and \
        not os.environ.get("FNT_LIVE_PREVIEW_FORCE")


def open(state: str = "on", title: str = "FNT", log=None):  # noqa: A001 (the module is the namespace)
    """The preview window for a run, or the stand-in when ``state`` is "off", there is
    no screen, or the window cannot be made (the run must never fail for want of it)."""
    say = log or (lambda m: print(m, file=sys.stderr, flush=True))
    if str(state).lower() != "on":
        return NoPreview()
    if _no_screen():
        return NoPreview()
    try:
        return LivePreview(title, say)
    except Exception as e:                                   # no PyQt5, no display, ...
        say(f"live preview not available ({type(e).__name__}: {e}); the run goes on without it")
        return NoPreview()


class LivePreview:
    """The window. Made by :func:`open`; see the module's notes for the calls."""

    on = True

    def __init__(self, title: str = "FNT", log=None):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QApplication, QLabel, QProgressBar, QSizePolicy, QVBoxLayout

        self._log = log or (lambda m: None)
        self._app = QApplication.instance() or QApplication(sys.argv[:1])
        try:
            from .theme import apply_dark_theme
            apply_dark_theme(self._app)
        except Exception:
            pass
        self._Qt = Qt
        self._t_show = 0.0
        self._t_pump = 0.0
        self._t_due = None                                   # when the caller was last told to draw
        self._cost = 0.0                                     # seconds one picture takes, the caller's drawing included
        self._t0 = time.time()
        self._closed = False
        self._pix = None

        w = self._win = _Window(self)
        w.setWindowTitle(f"{title} \u2014 live preview")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)
        self._head = QLabel(title)
        self._head.setStyleSheet("font-size: 15px; font-weight: 600;")
        self._img = QLabel("Waiting for the first picture\u2026")
        self._img.setAlignment(Qt.AlignCenter)
        self._img.setMinimumSize(480, 270)
        self._img.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)   # the window sets its size, not the picture
        self._img.setStyleSheet("background: #111; color: #a2a7ad; border: 1px solid #383b3f;")
        self._lines = QLabel("")
        self._lines.setStyleSheet("font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 12px;")
        self._lines.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._bar = QProgressBar()
        self._bar.setRange(0, 1000)
        self._bar.setTextVisible(True)
        self._bar.setFormat("")
        foot = QLabel("This window only watches. Closing it turns the preview off; the run carries on.")
        foot.setStyleSheet("color: #a2a7ad; font-size: 11px;")
        for x in (self._head, self._img, self._lines, self._bar, foot):
            lay.addWidget(x, 1 if x is self._img else 0)
        w.resize(1100, 780)
        w.show()
        self.pump(force=True)

    # ------------------------------------------------------------ what the work calls
    def due(self) -> bool:
        """True when it is time for another picture (and the window is still open)."""
        if self._closed:
            return False
        now = time.time()
        if now - self._t_pump > 0.25:                        # keep the window answering between pictures
            self.pump(force=True)
        if now - self._t_show < self._wait():
            return False
        self._t_due = time.time()
        return True

    def _wait(self) -> float:
        """Seconds from one picture to the next."""
        return max(1.0 / MAX_FPS, self._cost / MAX_SHARE)

    def show(self, image=None, force: bool = False) -> bool:
        """Put a picture up (BGR or grey ``numpy`` array, as OpenCV has it). Returns
        whether it was drawn: it is not when one was drawn a moment ago, unless ``force``."""
        if self._closed or image is None:
            return False
        now = time.time()
        if not force and now - self._t_show < self._wait():
            return False
        start, self._t_due = (self._t_due if self._t_due is not None else now), None
        try:
            self._pix = self._pixmap(image)
            self._fit()
        except Exception as e:                               # a bad picture must not stop the run
            self._log(f"live preview: could not draw a picture ({type(e).__name__}: {e})")
        self.pump(force=True)
        self._t_show = time.time()
        cost = min(1.0, self._t_show - start)                # one slow picture must not stop the preview for minutes
        self._cost = cost if not self._cost else 0.7 * self._cost + 0.3 * cost
        return True

    def status(self, headline: Optional[str] = None, lines: Optional[Sequence[str]] = None) -> None:
        if self._closed:
            return
        if headline is not None:
            self._head.setText(str(headline))
        if lines is not None:
            self._lines.setText("\n".join(str(x) for x in lines))
        self.pump()

    def progress(self, done: float, total: float, note: str = "") -> None:
        if self._closed:
            return
        frac = 0.0 if not total else max(0.0, min(1.0, float(done) / float(total)))
        self._bar.setValue(int(round(frac * 1000)))
        el = time.time() - self._t0
        left = f" \u00b7 about {_hms(el * (1 - frac) / frac)} left" if 0.02 < frac < 1 else ""
        self._bar.setFormat(f"{frac * 100:.0f}%  \u00b7  {_hms(el)} so far{left}" + (f"  \u00b7  {note}" if note else ""))
        self.pump()

    def pump(self, force: bool = False) -> None:
        """Let the window draw and answer the mouse. Called by the other calls; call it
        yourself only in a long stretch of work that shows nothing."""
        if self._closed:
            return
        now = time.time()
        if force or now - self._t_pump > 0.05:
            self._t_pump = now
            self._app.processEvents()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._win.close()
            self._app.processEvents()

    # ------------------------------------------------------------ inside
    def _pixmap(self, image):
        import numpy as np
        from PyQt5.QtGui import QImage, QPixmap

        a = np.asarray(image)
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        k = min(self._img.width() / a.shape[1], self._img.height() / a.shape[0]) * self._img.devicePixelRatioF()
        if 0 < k < 0.8:                                      # shrink first: converting a full frame costs far more
            import cv2
            a = cv2.resize(a, (max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
        a = np.ascontiguousarray(a)
        h, w = a.shape[:2]
        if a.ndim == 2:
            q = QImage(a.data, w, h, w, QImage.Format_Grayscale8)
        else:
            a = np.ascontiguousarray(a[:, :, 2::-1])         # BGR(A) -> RGB
            q = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888)
        return QPixmap.fromImage(q.copy())

    def _fit(self) -> None:
        if self._pix is not None:
            self._img.setPixmap(self._pix.scaled(self._img.size(), self._Qt.KeepAspectRatio,
                                                 self._Qt.SmoothTransformation))

    def _user_closed(self) -> None:
        if not self._closed:
            self._closed = True
            self._log("live preview closed; the run carries on")


def _hms(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _Window(owner):
    from PyQt5.QtWidgets import QWidget

    class Window(QWidget):
        def closeEvent(self, ev):
            owner._user_closed()
            ev.accept()

        def resizeEvent(self, ev):
            super().resizeEvent(ev)
            owner._fit() if getattr(owner, "_img", None) is not None else None

    return Window()
