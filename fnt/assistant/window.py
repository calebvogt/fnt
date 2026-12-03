"""The FNT-AI tab of the FNT launcher: set-up (engine, model download) at the top, then a chat.

Set-up says what this computer can run and offers the next step: install the engine (pip, shown as it runs),
download the model picked for this computer (a progress bar; it resumes if interrupted), choose another model or
the working folder. Then ask in plain words. FNT-AI's tool calls show in the chat as they happen; a command that
writes or runs long stops at a bar with Allow / Skip, and nothing runs until you choose. Stop ends a request.

The tab is cheap to create: nothing is checked until it is first shown, and the model loads with the first question.
"""
from __future__ import annotations

import html
import os
import re
import threading

from PyQt5.QtCore import QProcess, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QKeySequence
from PyQt5.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                             QProgressBar, QPushButton, QShortcut, QSizePolicy, QTextBrowser, QVBoxLayout, QWidget)

from fnt.theme import BLUE_BUTTON_STYLE

_GREY = "#9a9a9a"
_ORANGE = "#e0a040"
_BLUE = "#4aa3ff"
_GREEN = "#6cc070"


class _Setup(QThread):
    """What this computer has: hardware, engine, models, the pick (slow-ish: nvidia-smi, PowerShell)."""
    done = pyqtSignal(dict)

    def run(self):
        info = {}
        try:
            from fnt.assistant import catalog, hardware, load_settings
            from fnt.assistant.backend import engine_ready, make_backend
            from fnt.assistant.engine import gpu_offload
            hw = hardware.detect()
            gpu = gpu_offload()
            info.update(hw=hw.describe(), pick=catalog.recommend(hw, gpu).name, gpu_engine=gpu,
                        catalog=[(m.name, m.size_gb, m.note) for m in catalog.load()])
            ready, why = engine_ready()
            info.update(ready=ready, why=why)
            if ready:
                b = make_backend(load_settings())
                info.update(version=b.version(), have=b.models())
        except Exception as e:  # noqa: BLE001 — shown in the tab
            info["error"] = f"{type(e).__name__}: {e}"
        self.done.emit(info)


class _Pull(QThread):
    progress = pyqtSignal(float, float)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, name):
        super().__init__()
        self.name = name

    def run(self):
        try:
            from fnt.assistant.backend import make_backend
            make_backend().pull(self.name, lambda status, done, total: self.progress.emit(done, total))
            self.finished_ok.emit(self.name)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class _Ask(QThread):
    """One request: loads what is needed (knowledge pack, model) the first time, then runs the agent."""
    event = pyqtSignal(str, object)
    need_ok = pyqtSignal(str, str)
    status = pyqtSignal(str)

    def __init__(self, panel, text):
        super().__init__()
        self.panel, self.text = panel, text
        self._answer, self._ok = threading.Event(), False

    def answer(self, ok):
        self._ok = bool(ok)
        self._answer.set()

    def approve(self, label, note):
        self._answer.clear()
        self.need_ok.emit(label, note)
        while not self._answer.wait(0.2):
            if self.panel.agent is not None and self.panel.agent.cancelled.is_set():
                return False
        return self._ok

    def run(self):
        p = self.panel
        try:
            if p.knowledge is None:
                from fnt.assistant.knowledge import Knowledge
                self.status.emit("Reading FNT's documentation and commands (first time: ~10 s)...")
                p.knowledge = Knowledge.load(log=lambda s: self.status.emit(s.replace("[FNT-AI] ", "")))
            if p.agent is None or p.agent.model != p.model:
                from fnt.assistant.agent import Agent
                from fnt.assistant.backend import make_backend
                if p.backend is None:
                    p.backend = make_backend()
                self.status.emit(f"Loading {p.model} (the first time can take a minute)...")
                p.backend.prepare(p.model)
                p.agent = Agent(p.backend, p.model, p.knowledge, approve=self.approve, folder=p.folder)
            p.agent.approve = self.approve
            p.agent.folder = p.folder
            self.status.emit("Thinking...")
            p.agent.ask(self.text, lambda kind, data: self.event.emit(kind, data))
        except Exception as e:  # noqa: BLE001
            self.event.emit("error", f"{type(e).__name__}: {e}")
        self.status.emit("")


def _fmt(text):
    """Plain text with `code` and **bold**, safe as HTML."""
    t = html.escape(text)
    t = re.sub(r"`([^`]+)`", r"<code style='background:#1e1e1e;color:#e6e6e6'>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    return t.replace("\n", "<br>")


class AssistantPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        from fnt.assistant import load_settings
        prefs = load_settings()
        self.folder = prefs.get("folder") or os.path.expanduser("~")
        self.model = prefs.get("model")
        self.backend = self.knowledge = self.agent = None
        self.worker = self._setup = self._pull = self._proc = None
        self.info = {}
        self.entries = []                 # (kind, text) shown in the chat
        self._render_timer = QTimer(self, singleShot=True, interval=80, timeout=self._render)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        setup = QFrame()
        setup.setStyleSheet("QFrame { background:#1e1e1e; border:1px solid #3f3f3f; }"
                            "QLabel { border:none; background:transparent; }")
        s = QVBoxLayout(setup)
        self.hw_label = QLabel("FNT-AI: an offline assistant that runs FNT for you. Checking this computer...")
        self.hw_label.setWordWrap(True)
        s.addWidget(self.hw_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("Model:"))
        self.model_box = QComboBox()
        self.model_box.setMinimumWidth(260)
        self.model_box.activated.connect(self._model_chosen)
        row.addWidget(self.model_box)
        self.setup_btn = QPushButton("Set up")
        self.setup_btn.setStyleSheet(BLUE_BUTTON_STYLE)
        self.setup_btn.clicked.connect(self._setup_step)
        self.setup_btn.hide()
        row.addWidget(self.setup_btn)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.hide()
        row.addWidget(self.progress)
        row.addStretch()
        row.addWidget(QLabel("Folder:"))
        self.folder_edit = QLineEdit(self.folder)
        self.folder_edit.setMinimumWidth(240)
        self.folder_edit.editingFinished.connect(lambda: self._set_folder(self.folder_edit.text()))
        row.addWidget(self.folder_edit)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        s.addLayout(row)
        lay.addWidget(setup)

        self.chat = QTextBrowser()
        self.chat.setOpenExternalLinks(False)
        self.chat.setFont(QFont("Segoe UI" if os.name == "nt" else "Helvetica", 10))
        self.chat.setStyleSheet("QTextBrowser { background:#1e1e1e; color:#dcdcdc; border:1px solid #3f3f3f; }")
        lay.addWidget(self.chat, 1)

        self.ok_bar = QFrame()
        self.ok_bar.setStyleSheet("QFrame { background:#3a3220; border:1px solid #806020; }"
                                  "QLabel { border:none; background:transparent; }")
        ob = QHBoxLayout(self.ok_bar)
        self.ok_label = QLabel()
        self.ok_label.setWordWrap(True)
        self.ok_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ob.addWidget(self.ok_label, 1)
        self.allow_btn = QPushButton("Allow")
        self.allow_btn.setStyleSheet(BLUE_BUTTON_STYLE)
        self.allow_btn.clicked.connect(lambda: self._decide(True))
        self.skip_btn = QPushButton("Skip")
        self.skip_btn.clicked.connect(lambda: self._decide(False))
        ob.addWidget(self.allow_btn)
        ob.addWidget(self.skip_btn)
        self.ok_bar.hide()
        lay.addWidget(self.ok_bar)

        srow = QHBoxLayout()
        self.status = QLabel("")
        self.status.setStyleSheet(f"color:{_GREY};")
        srow.addWidget(self.status, 1)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip("End this request (Esc). Background jobs keep running.")
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.setEnabled(False)
        new = QPushButton("New chat")
        new.clicked.connect(self.new_chat)
        srow.addWidget(self.stop_btn)
        srow.addWidget(new)
        lay.addLayout(srow)
        bottom = QHBoxLayout()
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Ask FNT-AI, e.g. \u201cdetect the calls in D:/recordings with my newest MAD "
                                      "model\u201d (Enter sends, Shift+Enter: new line)")
        self.input.setFixedHeight(58)
        self.input.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.input.installEventFilter(self)
        bottom.addWidget(self.input, 1)
        self.send_btn = QPushButton("Send")
        self.send_btn.setStyleSheet(BLUE_BUTTON_STYLE)
        self.send_btn.setFixedHeight(58)
        self.send_btn.clicked.connect(self.send)
        bottom.addWidget(self.send_btn)
        lay.addLayout(bottom)
        QShortcut(QKeySequence("Escape"), self, activated=self.stop)
        self._add("note", "FNT-AI runs a language model on this computer to turn plain requests into FNT commands. "
                          "Commands that only read run at once; anything that writes or runs long asks you first "
                          "and then runs in the background; nothing is ever deleted. Every step is logged in "
                          "~/.fnt/assistant/logs.")

    def eventFilter(self, obj, ev):
        if obj is self.input and ev.type() == ev.KeyPress and ev.key() in (Qt.Key_Return, Qt.Key_Enter) \
                and not ev.modifiers() & Qt.ShiftModifier:
            self.send()
            return True
        return super().eventFilter(obj, ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self.info and self._setup is None:
            self.refresh()

    # ------------------------------------------------------------------ set-up
    def refresh(self):
        self._setup = _Setup()
        self._setup.done.connect(self._on_setup)
        self._setup.start()

    def _on_setup(self, info):
        self.info, self._setup = info, None
        if info.get("error"):
            self.hw_label.setText(f"FNT-AI could not check this computer: {info['error']}")
            return
        have = info.get("have", [])
        if not self.model or self.model not in have:
            self.model = info["pick"] if info["pick"] in have else (have[0] if have else info["pick"])
        self.model_box.clear()
        for name, size, note in info["catalog"]:
            tag = "" if name in have else f"  (download {size:g} GB)"
            pick = "  - pick for this computer" if name == info["pick"] else ""
            self.model_box.addItem(f"{name}{tag}{pick}", name)
            self.model_box.setItemData(self.model_box.count() - 1, note, Qt.ToolTipRole)
        i = self.model_box.findData(self.model)
        self.model_box.setCurrentIndex(max(0, i))
        engine = info.get("version") or "not installed"
        self.hw_label.setText(f"This computer: {info['hw']}. Engine: {engine}"
                              + (" (GPU build)" if info.get("gpu_engine") else "") + ".")
        self._update_step()

    def _update_step(self):
        info = self.info
        if not info.get("ready"):
            self.setup_btn.setText("Install the engine")
            self.setup_btn.setToolTip("pip install llama-cpp-python (prebuilt; a few minutes)")
            self.setup_btn.show()
            self.send_btn.setEnabled(False)
        elif self.model not in info.get("have", []):
            size = next((s for n, s, _ in info["catalog"] if n == self.model), 0)
            self.setup_btn.setText(f"Download {self.model} ({size:g} GB)")
            self.setup_btn.show()
            self.send_btn.setEnabled(False)
        else:
            self.setup_btn.hide()
            self.send_btn.setEnabled(self.worker is None)

    def _setup_step(self):
        if not self.info.get("ready"):
            self._install()
        else:
            self._download(self.model)

    def _install(self):
        import sys
        if getattr(sys, "frozen", False):
            self._add("error", "This FNT app can't install the engine itself. Install FNT from source with "
                               "pip install \"fnt[assistant]\" (see the FNT-AI page of the docs).")
            return
        from fnt.assistant.cli import install_command
        cmd = install_command()
        self._add("call", "Installing the engine: " + " ".join(cmd[1:]))
        self.setup_btn.setEnabled(False)
        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(
            lambda: self.status.setText(bytes(self._proc.readAllStandardOutput()).decode(errors="replace")
                                        .strip().splitlines()[-1][:160] if self._proc else ""))
        self._proc.finished.connect(self._installed)
        self._proc.start(cmd[0], cmd[1:])

    def _installed(self, code, _status):
        self.setup_btn.setEnabled(True)
        self.status.setText("")
        self._add("result" if code == 0 else "error",
                  "Engine installed." if code == 0 else f"The install failed (exit code {code}).")
        self._proc = None
        self.refresh()

    def _download(self, name):
        self.setup_btn.setEnabled(False)
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.show()
        self._add("call", f"Downloading {name} from Hugging Face (it resumes if interrupted)...")
        self._pull = _Pull(name)
        self._pull.progress.connect(lambda d, t: (self.progress.setValue(int(1000 * d / t) if t else 0),
                                                  self.progress.setFormat(f"{d / 1e9:.2f} / {t / 1e9:.2f} GB")))
        self._pull.finished_ok.connect(self._downloaded)
        self._pull.failed.connect(lambda e: (self._add("error", f"The download stopped: {e}. Press Download again "
                                                                "to resume."), self._pull_done()))
        self._pull.start()

    def _pull_done(self):
        self.progress.hide()
        self.setup_btn.setEnabled(True)
        self._pull = None

    def _downloaded(self, name):
        from fnt.assistant import save_settings
        save_settings(model=name)
        self._add("result", f"{name} is downloaded; ask away.")
        self._pull_done()
        self.refresh()

    def _model_chosen(self, i):
        from fnt.assistant import save_settings
        self.model = self.model_box.itemData(i)
        if self.model in self.info.get("have", []):
            save_settings(model=self.model)
        self._update_step()

    def _set_folder(self, path):
        from fnt.assistant import save_settings
        path = path.strip().strip('"')
        if os.path.isdir(path):
            self.folder = path
            save_settings(folder=path)
        self.folder_edit.setText(self.folder)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Working folder", self.folder)
        if d:
            self._set_folder(d)

    # ------------------------------------------------------------------ chat
    def send(self):
        text = self.input.toPlainText().strip()
        if not text or self.worker is not None or not self.send_btn.isEnabled():
            return
        self.input.clear()
        self._add("user", text)
        self.worker = _Ask(self, text)
        self.worker.event.connect(self._on_event)
        self.worker.need_ok.connect(self._ask_ok)
        self.worker.status.connect(self.status.setText)
        self.worker.finished.connect(self._done)
        self.send_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.worker.start()

    def stop(self):
        if self.agent is not None and self.worker is not None:
            self.agent.cancel()
            if self.ok_bar.isVisible():
                self._decide(False)

    def new_chat(self):
        if self.worker is not None:
            return
        if self.agent is not None:
            self.agent.reset()
        self.entries = self.entries[:1]
        self._render()

    def _done(self):
        self.worker = None
        self.stop_btn.setEnabled(False)
        self.ok_bar.hide()
        self._update_step()

    def _ask_ok(self, label, note):
        self.ok_label.setText(f"<b>Run this?</b> <code>{html.escape(label)}</code>"
                              + (f"<br><span style='color:{_ORANGE}'>It {html.escape(note)}.</span>" if note else "")
                              + f"<br><span style='color:{_GREY}'>It runs in the background; you can keep "
                                "chatting.</span>")
        self.ok_bar.show()
        self.allow_btn.setFocus()

    def _decide(self, ok):
        self.ok_bar.hide()
        if self.worker is not None:
            self.worker.answer(ok)

    def _on_event(self, kind, data):
        if kind == "text":
            if not self.entries or self.entries[-1][0] != "answer":
                self.entries.append(("answer", ""))
            self.entries[-1] = ("answer", self.entries[-1][1] + data)
            self._render_timer.start()
            return
        if kind == "call":
            self._add("call", data["label"])
        elif kind == "result":
            self._add("result", data["output"])
        elif kind == "declined":
            self._add("note", f"Skipped: {data['label']}")
        elif kind == "refused":
            self._add("refused", f"{data['label']}: {data['why']}")
        elif kind == "error":
            self._add("error", str(data))
        elif kind == "done":
            if data and (not self.entries or self.entries[-1][0] != "answer"):
                self._add("answer", data)
            self.entries.append(("end", ""))
            self._render()

    def _add(self, kind, text):
        self.entries.append((kind, text))
        self._render()

    def _render(self):
        parts = []
        for kind, text in self.entries:
            if kind == "user":
                parts.append(f"<p style='color:{_BLUE}'><b>You:</b> {_fmt(text)}</p>")
            elif kind == "answer" and text.strip():
                parts.append(f"<p><b>FNT-AI:</b> {_fmt(text.strip())}</p>")
            elif kind == "call":
                parts.append(f"<p style='color:{_GREY};font-family:Consolas,Menlo,monospace'>&gt; "
                             f"{html.escape(text)}</p>")
            elif kind == "result":
                short = text if len(text) < 900 else text[:900] + " ..."
                parts.append(f"<p style='color:{_GREY};font-family:Consolas,Menlo,monospace;margin-left:18px'>"
                             f"{_fmt(short)}</p>")
            elif kind == "refused":
                parts.append(f"<p style='color:{_ORANGE}'>Not run: {_fmt(text)}</p>")
            elif kind == "error":
                parts.append(f"<p style='color:#ff6060'>{_fmt(text)}</p>")
            elif kind == "note":
                parts.append(f"<p style='color:{_GREY}'><i>{_fmt(text)}</i></p>")
        self.chat.setHtml("".join(parts))
        sb = self.chat.verticalScrollBar()
        sb.setValue(sb.maximum())

    def shutdown(self):
        """The launcher is closing: stop a request in progress (jobs keep running)."""
        if self.agent is not None:
            self.agent.cancel()
        if self.worker is not None:
            self.worker.answer(False)
            self.worker.wait(3000)
