#!/usr/bin/env python3
"""
FieldNeuroToolbox (FNT): the launcher.

Lists every tool by the kind of data it is for and opens each one in its own
process (fnt.tool_launcher), so a crash in one costs that window and no other.
The list is SECTIONS below. The look is shared by all tools (fnt.theme).
"""

import json
import os
import sys
import urllib.request
import webbrowser
from pathlib import Path

# Set platform-specific environment variables for better Linux/Wayland support
if sys.platform == "linux":
    # On GNOME/Wayland, Qt needs an explicit hint.
    # If the user hasn't forced X11, we try to use Wayland.
    if os.environ.get('XDG_SESSION_TYPE') == 'wayland' or os.environ.get('WAYLAND_DISPLAY'):
        if 'QT_QPA_PLATFORM' not in os.environ:
            # Set to 'wayland' explicitly to satisfy GNOME's warning.
            # If wayland fails, Qt will usually log an error and we can advise the user.
            os.environ['QT_QPA_PLATFORM'] = 'wayland'

from PyQt5.QtCore import QSize, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QIcon, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QShortcut, QSizePolicy, QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from fnt import theme
from fnt.tool_launcher import ToolProcessManager

DOCS_URL = "https://calebvogt.github.io/fnt/"
REPO_URL = "https://github.com/calebvogt/fnt"

# What the launcher shows: tab -> groups -> (title, one line, what it opens).
# The last item is a key of tool_launcher.TOOL_REGISTRY, or the name of a
# method of the window, written with "()".
SECTIONS = [
    ("Video", [
        ("Video processing", [
            ("Video PreProcessing", "Downsample, re-encode and convert videos",
             "video_processing"),
            ("Video Trim and Crop", "Cut clips with a preview", "video_trim"),
            ("Video Concatenation", "Join video files", "video_concatenate"),
            ("Camera Grid", "Several synchronized cameras in one video",
             "camera_grid"),
        ]),
        ("Tracking", [
            ("Mask Tracker", "Label, train and track animals by their outline",
             "mask_tracker"),
            ("Simple Tracker", "Fast tracking without a graphics card",
             "simple_tracker"),
            ("ROI Tool", "Zones, and the time spent in them", "roi_tool"),
        ]),
        ("SLEAP", [
            ("Run Inference", "Track videos with a SLEAP model",
             "sleap_inference"),
            ("Re-track SLP Files", "Redo the identities of existing predictions",
             "run_sleap_retrack()"),
            ("Create Tracked Videos", "Draw the poses of .slp files on the video",
             "sleap_render_videos"),
        ]),
        ("Behavior scoring", [
            ("Behavior Scoring Studio",
             "Score behavior by hand: ethogram, timeline and video",
             "behavior_scoring"),
        ]),
    ]),
    ("Audio", [
        ("Ultrasonic vocalizations", [
            ("Mask Audio Detector (MAD)",
             "Label calls, train a model and run it on recordings",
             "mask_audio_detector"),
            ("Classic Audio Detector (CAD)",
             "Detect calls with filters and thresholds, no model",
             "classic_audio_detector"),
        ]),
        ("Audio files", [
            ("Trim Audio File", "Cut a recording on its spectrogram",
             "audio_trim"),
            ("Compress Audio Files", "Make WAV files smaller for storage",
             "compress_wavs"),
            ("USV Heterodyne Processing", "Shift ultrasound down so it can be heard",
             "run_usv_heterodyne()"),
        ]),
    ]),
    ("UWB", [
        ("Ultra-wideband tracking", [
            ("UWB PreProcessing", "Clean, smooth and export UWB tracking data",
             "uwb_preprocessing"),
        ]),
    ]),
    ("RFID", [
        ("RFID tracking", [
            ("RFID PreProcessing",
             "Biomark downloads to reads, bouts, zone holders and co-occupancy",
             "rfid_preprocessing"),
        ]),
    ]),
    ("FED", [
        ("Feeding devices", [
            ("FED3", "Run FED3 experiments: protocols, devices, live data",
             "fed3"),
        ]),
    ]),
    ("Imaging", [
        ("Microscopy", [
            ("CZI Viewer", "View Zeiss images: channels, contrast, annotations",
             "run_czi_viewer()"),
            ("Image Quantification", "Count cells, colocalization, density by region",
             "run_image_quantification()"),
        ]),
    ]),
    ("Photometry", [
        ("Fiber photometry", [
            ("Fiber Photometry", "dF/F and z-scores in batches, aligned to video",
             "fiber_photometry"),
            ("Explore .doric Structure", "See what a Doric .doric file holds",
             "run_doric_explorer()"),
        ]),
    ]),
    ("Utilities", [
        ("Files", [
            ("Data Transfer", "Copy data files to a folder, large ones in parts",
             "github_csv_transfer"),
            ("File Splitter", "Split files that are too large for GitHub",
             "run_file_splitter()"),
            ("Generate Training Images", "Video frames for LabGym",
             "generate_training_images"),
        ]),
        ("FNT", [
            ("Open Documentation", "The user guide, in the browser",
             "open_documentation()"),
            ("Report Issue", "A fault, or something you miss", "report_issue()"),
            ("Open Log Folder", "Crash and error logs of the tools",
             "open_log_folder()"),
            ("Check Dependencies", "Is the required software installed?",
             "check_dependencies()"),
            ("About FNT", "Version, authors, license and how to cite",
             "show_about()"),
        ]),
    ]),
]


def resource_path(relative_path):
    """Get absolute path to resource, works for dev and for PyInstaller"""
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


class WorkerThread(QThread):
    """Worker thread for running functions without blocking the GUI"""
    finished = pyqtSignal(bool, str)  # success, message
    status_update = pyqtSignal(str)

    def __init__(self, func, func_name):
        super().__init__()
        self.func = func
        self.func_name = func_name

    def run(self):
        try:
            self.status_update.emit(f"Running {self.func_name}...")
            result = self.func()
            if isinstance(result, tuple) and len(result) == 2:
                self.finished.emit(result[0], result[1])
            else:
                self.finished.emit(True, f"{self.func_name} completed successfully")
        except Exception as e:
            self.finished.emit(False, f"{self.func_name} failed: {str(e)}")


class UpdateCheckerThread(QThread):
    """Asks GitHub for the newest release. Says nothing if it cannot."""
    update_available = pyqtSignal(str, str)     # version, url
    up_to_date = pyqtSignal()

    def __init__(self, current_version):
        super().__init__()
        self.current_version = current_version

    @staticmethod
    def parse_version(v):
        import re
        nums = [re.search(r"\d+", x) for x in str(v).lstrip("v").split(".")]
        return [int(m.group()) if m else 0 for m in nums]

    def run(self):
        try:
            import ssl
            try:                        # macOS Python has no certificates of its own
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = ssl.create_default_context()
            req = urllib.request.Request(
                "https://api.github.com/repos/calebvogt/fnt/releases/latest",
                headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5, context=ctx) as response:
                data = json.loads(response.read().decode())
            tag = data.get("tag_name", "")
            if not tag or self.current_version == "unknown":
                return
            if self.parse_version(tag) > self.parse_version(self.current_version):
                url = str(data.get("html_url", ""))
                if not url.startswith(REPO_URL):
                    url = REPO_URL + "/releases"
                self.update_available.emit(tag, url)
            else:
                self.up_to_date.emit()
        except Exception as e:
            print(f"Update check failed: {e}")


class ToolCard(QPushButton):
    """A tool: its name, one line about it, and a click to open it."""

    def __init__(self, title, text, on_open, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setAccessibleName(title)
        self.setAccessibleDescription(text)
        self.setToolTip(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.clicked.connect(on_open)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 9, 12, 10)
        words = QVBoxLayout()
        words.setSpacing(1)
        name = QLabel(title)
        name.setFont(theme.heading_font(14))
        about = QLabel(text)
        about.setObjectName("dim")
        about.setMinimumWidth(1)            # may be cut off, never widens the card
        words.addWidget(name)
        words.addWidget(about)
        row.addLayout(words, 1)
        arrow = QLabel("\u203a")
        arrow.setObjectName("arrow")
        row.addWidget(arrow)
        for w in (name, about, arrow):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)

    def sizeHint(self):
        return self.layout().sizeHint()

    def minimumSizeHint(self):
        return QSize(120, self.layout().sizeHint().height())


class FNTMainWindow(QMainWindow):
    """The launcher window."""

    STYLE = f"""
        #card {{ background-color: {theme.CARD}; border: 1px solid {theme.LINE};
                 border-radius: {theme.RADIUS}px; text-align: left; padding: 0; }}
        #card:hover {{ background-color: {theme.CARD_HOVER};
                       border-color: {theme.LINE_STRONG}; }}
        #card:pressed {{ background-color: {theme.PANEL}; }}
        #card:focus {{ border-color: {theme.ACCENT_HEX}; }}
        #card QLabel {{ background: transparent; }}
        #dim, #group {{ color: {theme.DIM}; }}
        #arrow {{ color: {theme.DIM}; font-size: 20px; }}
        #sections > QTabBar::tab {{ padding: 8px 12px 9px 12px; }}
        #sections::tab-bar {{ left: 20px; }}
        QStatusBar QLabel {{ color: {theme.DIM}; }}
    """

    def __init__(self, check_updates=True):
        super().__init__()
        self.current_worker = None
        # Every tool window runs in its own OS process, so a native crash in
        # one tool can't take down the others (see fnt.tool_host).
        self.tools = ToolProcessManager(self)
        self.version = self.find_version()
        self.init_ui()

        self.update_thread = UpdateCheckerThread(self.version)
        self.update_thread.update_available.connect(self.show_update_link)
        self.update_thread.up_to_date.connect(self.show_up_to_date)
        if check_updates:
            self.update_thread.start()

    @staticmethod
    def find_version():
        """From pyproject.toml when run from source, else the installed package."""
        try:
            import tomllib
            path = Path(__file__).resolve().parent.parent / "pyproject.toml"
            with open(path, "rb") as f:
                return tomllib.load(f)["project"]["version"]
        except Exception:
            pass
        try:
            from importlib.metadata import version
            return version("fnt")
        except Exception:
            return "unknown"

    # ------------------------------------------------------------- building
    def init_ui(self):
        theme.apply_dark_theme()
        self.setWindowTitle(f"FieldNeuroToolbox (FNT) v{self.version}")
        self.resize(1100, 780)
        self.setMinimumSize(760, 560)
        icon_path = resource_path(os.path.join("icons", "fnt_icon.ico"))
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.setStyleSheet(self.STYLE)

        body = QWidget()
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._make_header())

        self.tabs = QTabWidget()
        self.tabs.setObjectName("sections")
        font = self.tabs.tabBar().font()        # in the stylesheet, Qt would
        font.setPixelSize(14)                   # measure the tabs without it
        self.tabs.tabBar().setFont(font)
        for name, groups in SECTIONS:
            self.tabs.addTab(self._make_page(groups), name)
        self.create_assistant_tab()

        self.pages = QStackedWidget()           # the tabs, or what was found
        self.pages.addWidget(self.tabs)
        layout.addWidget(self.pages, 1)

        self.status_bar = self.statusBar()
        self.status_bar.setSizeGripEnabled(False)
        self.status_bar.setContentsMargins(14, 2, 14, 2)
        self.status_bar.addWidget(QLabel("Donaldson Lab, U. Colorado Boulder"))
        self.update_label = QLabel()
        self.update_label.setOpenExternalLinks(True)
        self.status_bar.addPermanentWidget(self.update_label)
        self.center_window()

    def _make_header(self):
        header = QWidget()
        row = QHBoxLayout(header)
        row.setContentsMargins(20, 12, 20, 6)
        row.setSpacing(12)
        mark = QPixmap(resource_path(os.path.join("icons", "fnt_mark.png")))
        if not mark.isNull():
            ratio = self.devicePixelRatioF()
            mark = mark.scaledToHeight(int(36 * ratio), Qt.SmoothTransformation)
            mark.setDevicePixelRatio(ratio)
            logo = QLabel()
            logo.setPixmap(mark)
            row.addWidget(logo)
        name = QLabel("FieldNeuroToolbox")
        name.setFont(theme.heading_font(19))
        row.addWidget(name)
        number = QLabel(self.version)
        number.setObjectName("dim")
        row.addWidget(number)
        row.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a tool")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(260)
        self.search.setMinimumHeight(30)
        self.search.setToolTip("Ctrl+F. Enter opens the first one found, "
                               "Esc goes back.")
        self.search.textChanged.connect(self._find)
        self.search.returnPressed.connect(self._open_first_found)
        row.addWidget(self.search)
        QShortcut(QKeySequence.Find, self, self._focus_search)
        QShortcut(QKeySequence(Qt.Key_Escape), self.search, self.search.clear,
                  context=Qt.WidgetShortcut)
        return header

    def _make_page(self, groups):
        """A scrolling page of cards in two columns under group headings."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(8)
        for i, (name, tools) in enumerate(groups):
            if i:
                layout.addSpacing(10)
            heading = QLabel(name)
            heading.setObjectName("group")
            heading.setFont(theme.heading_font(13))
            layout.addWidget(heading)
            grid = QGridLayout()
            grid.setSpacing(8)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            for k, (title, text, target) in enumerate(tools):
                grid.addWidget(ToolCard(title, text, self._opener(target)),
                               k // 2, k % 2)
            if len(tools) == 1:                 # or it is wider than the others
                grid.addWidget(QWidget(), 0, 1)
            layout.addLayout(grid)
        layout.addStretch()
        scroll.setWidget(page)
        return scroll

    def _opener(self, target):
        """What a card does when clicked."""
        def open_it(_checked=False):
            if target.endswith("()"):
                getattr(self, target[:-2])()
            else:
                self.tools.launch(target)
        return open_it

    def create_assistant_tab(self):
        """FNT-AI, the offline assistant (fnt/assistant): set-up and chat. Nothing is checked or loaded until the
        tab is first shown; without the optional engine the tab offers to install it."""
        self.assistant_panel = None
        try:
            from fnt.assistant.window import AssistantPanel
            self.assistant_panel = AssistantPanel(self)
            self.tabs.addTab(self.assistant_panel, "FNT-AI")
        except Exception as e:  # noqa: BLE001 - the launcher must open without it
            print(f"[FNT] FNT-AI tab not available: {e}")

    def center_window(self):
        area = QApplication.primaryScreen().availableGeometry()
        frame = self.frameGeometry()
        frame.moveCenter(area.center())
        self.move(max(area.left(), frame.left()), max(area.top(), frame.top()))

    def show_update_link(self, version, url):
        self.update_label.setText(
            f'<a href="{url}" style="color: {theme.WARNING}">'
            f"Version {version} is out: download</a>")

    def show_up_to_date(self):
        self.update_label.setText("Up to date")

    # -------------------------------------------------------------- finding
    def _focus_search(self):
        self.search.setFocus()
        self.search.selectAll()

    @staticmethod
    def find_tools(text):
        """Tools whose tab, group, name or line holds every word of ``text``;
        those with it in the name come first."""
        words = text.lower().split()
        found = []
        for tab, groups in SECTIONS:
            for group, tools in groups:
                for tool in tools:
                    title = tool[0].lower()
                    where = " ".join((tab, group, tool[0], tool[1])).lower()
                    if words and all(w in where for w in words):
                        found.append((not all(w in title for w in words), tool))
        return [tool for _rank, tool in sorted(found, key=lambda x: x[0])]

    def _find(self, text):
        while self.pages.count() > 1:
            old = self.pages.widget(1)
            self.pages.removeWidget(old)
            old.deleteLater()
        if not text.strip():
            self.pages.setCurrentIndex(0)
            return
        found = self.find_tools(text)
        name = (f"{len(found)} tool{'s' if len(found) != 1 else ''} found"
                if found else f"No tool found for \u201c{text.strip()}\u201d")
        self.pages.addWidget(self._make_page([(name, found)]))
        self.pages.setCurrentIndex(1)

    def _open_first_found(self):
        found = self.find_tools(self.search.text())
        if found:
            self._opener(found[0][2])()

    # ------------------------------------------ work outside this thread
    def run_function_safely(self, func, func_name):
        """Run a function in a thread, with its outcome in the status bar."""
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.information(
                self, "Please wait",
                "Another operation is still running. Please wait for it to finish.")
            return
        self.current_worker = WorkerThread(func, func_name)
        self.current_worker.status_update.connect(self.status_bar.showMessage)
        self.current_worker.finished.connect(self.on_function_finished)
        self.current_worker.start()

    def on_function_finished(self, success, message):
        self.status_bar.clearMessage()
        if success:
            self.status_bar.showMessage(message, 8000)
        else:
            QMessageBox.critical(self, "Error", message)

    def _in_console(self, args, name, stay=False):
        """Run a Python script in a console window of its own. The window
        stays when the script fails, or always with ``stay``."""
        import subprocess
        try:
            if os.name == "nt":
                exe = os.path.join(os.path.dirname(sys.executable), "python.exe")
                line = subprocess.list2cmdline([exe, *args])
                subprocess.Popen(
                    f'cmd /k "{line}"' if stay else f'cmd /c "{line} || pause"',
                    creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                subprocess.Popen([sys.executable, *args])
            self.status_bar.showMessage(f"{name} opened in its own window", 8000)
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Could not start {name}: {e}")

    def _run_tk_script(self, module, name):
        """Run a tool that is a script with Tk dialogs.

        Tk has to own the main thread of its process: from a thread of the
        launcher it crashes on macOS, and what it prints was seen by nobody.
        """
        if getattr(sys, "frozen", False):       # no Python to start it with
            import importlib
            self.run_function_safely(importlib.import_module(module).main, name)
        else:
            self._in_console(["-m", module], name)

    # ------------------------------------- tools that need more than a launch
    def run_sleap_retrack(self):
        self._run_tk_script("fnt.sleapProcessing.batch_slp_retrack",
                            "SLEAP re-tracking")

    def run_usv_heterodyne(self):
        self._run_tk_script("fnt.usv.usv_heterodyne", "USV heterodyne processing")

    def run_czi_viewer(self):
        if self._require_modules(
                ("aicspylibczi", "fsspec", "PIL"), "CZI Viewer",
                "pip install aicspylibczi fsspec Pillow"):
            self.tools.launch("czi_viewer")

    def run_image_quantification(self):
        if self._require_modules(
                ("aicspylibczi", "fsspec", "PIL", "skimage"), "Image Quantification",
                "pip install aicspylibczi fsspec Pillow scikit-image"):
            self.tools.launch("image_quantification")

    def _require_modules(self, modules, tool_name, install_hint):
        """True if every module is importable; otherwise warn and return False."""
        missing = [m for m in modules if not self._installed(m)]
        if missing:
            QMessageBox.warning(
                self, "Missing Dependencies",
                f"{tool_name} requires additional packages.\n\n"
                f"Missing: {', '.join(missing)}\n\n"
                f"Install with:\n{install_hint}")
            return False
        return True

    @staticmethod
    def _installed(module):
        """Without importing it: that would drag a heavy optional package into
        the launcher, and the tool imports it in its own process."""
        import importlib.util
        return importlib.util.find_spec(module) is not None

    def run_doric_explorer(self):
        """List what a .doric file holds, in a terminal window."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select .doric File", "",
            "Doric Files (*.doric);;All Files (*.*)")
        if file_path:
            script = (Path(__file__).parent / "fiberPhotometry"
                      / "explore_doric_structure.py")
            self._in_console([str(script), file_path], Path(file_path).name,
                             stay=True)

    def run_file_splitter(self):
        """Split files into parts small enough for GitHub."""
        from fnt.gitProcessing.split_files import existing_parts, split_file
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select files to split (Ctrl+click for several)", "",
            "All Files (*.*);;Tables (*.csv *.tsv)")
        if not files:
            return
        max_mb, ok = QInputDialog.getInt(
            self, "Largest part",
            "Largest size of a part, in MB.\nGitHub warns above 50 MB; "
            "45 is safe.", value=45, min=1, max=2000)
        if not ok:
            return
        limit = max_mb * 1024 * 1024
        todo = [f for f in files if os.path.getsize(f) > limit]
        again = [f for f in todo if existing_parts(f)]
        if again and QMessageBox.question(
                self, "Already split",
                "Parts of these files are there already:\n\n"
                + "\n".join(f"  \u2022 {os.path.basename(f)}" for f in again[:10])
                + "\n\nReplace them?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            todo = [f for f in todo if f not in again]

        def work():
            failed = []
            for f in todo:
                try:
                    split_file(f, limit, overwrite=True)
                except Exception as e:  # noqa: BLE001 - the others still get done
                    failed.append(f"{os.path.basename(f)}: {e}")
            done = (f"Split {len(todo) - len(failed)} file(s); "
                    f"{len(files) - len(todo)} left as they are")
            if failed:
                return False, done + ".\n\nFailed:\n" + "\n".join(failed)
            return True, done

        self.run_function_safely(work, "File Splitting")

    # ------------------------------------------------------------ about FNT
    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle("About FieldNeuroToolbox")
        box.setTextFormat(Qt.RichText)
        box.setText(
            f"<h2>FieldNeuroToolbox (FNT) {self.version}</h2>"
            "<p>Preprocessing and analysis of field and laboratory "
            "neurobehavioral data: video, audio, UWB, RFID, feeding devices, "
            "microscopy and fiber photometry.</p>"
            "<p>By Caleb C. Vogt, Samuel Garmany and contributors.<br>"
            "Free software under the GNU AGPL, version 3 or later.</p>"
            "<p>If FNT helped your work, please cite it: see CITATION.cff.</p>"
            f'<p><a href="{DOCS_URL}">Documentation</a> \u00b7 '
            f'<a href="{REPO_URL}">Source code</a></p>')
        box.exec_()

    def check_dependencies(self):
        """Is the software most tools count on installed?"""
        import shutil
        found = {"FFmpeg": shutil.which("ffmpeg") is not None}
        for name, module in (("OpenCV", "cv2"), ("NumPy", "numpy"),
                             ("Pandas", "pandas"), ("Matplotlib", "matplotlib"),
                             ("SciPy", "scipy"), ("PyTorch", "torch")):
            found[name] = self._installed(module)
        missing = [n for n, ok in found.items() if not ok]
        lines = "<br>".join(
            f"{n}: {'installed' if ok else '<b>missing</b>'}"
            for n, ok in found.items())
        box = QMessageBox(self)
        box.setWindowTitle("Dependencies")
        box.setTextFormat(Qt.RichText)
        box.setText((f"<h3>Missing: {', '.join(missing)}</h3>" if missing
                     else "<h3>Everything is installed</h3>")
                    + f"<p>{lines}</p>")
        box.exec_()

    def open_documentation(self):
        webbrowser.open(DOCS_URL)

    def report_issue(self):
        webbrowser.open(REPO_URL + "/issues")

    def open_log_folder(self):
        from PyQt5.QtCore import QUrl
        from PyQt5.QtGui import QDesktopServices

        from fnt.tool_host import crash_log_path
        folder = os.path.dirname(crash_log_path())
        os.makedirs(folder, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    # -------------------------------------------------------------- closing
    def _may_close(self):
        """Ask about what is still going on, before anything is stopped.

        Tool windows run in their own processes and are ended hard, with no
        chance to save. We can't see from here whether one is in the middle of
        something, so what is open is listed and the user decides.
        """
        open_tools = self.tools.running_tools()
        busy = self.current_worker is not None and self.current_worker.isRunning()
        if not open_tools and not busy:
            return True
        text = ""
        if open_tools:
            n = len(open_tools)
            listed = "\n".join(f"  \u2022 {t}" for t in sorted(set(open_tools)))
            text = (f"{n} FNT tool window{'s are' if n > 1 else ' is'} still open:"
                    f"\n\n{listed}\n\nQuitting FNT closes "
                    f"{'them' if n > 1 else 'it'} and cancels any processing "
                    "still in progress.\n\n")
        if busy:
            text += f"{self.current_worker.func_name} is still running.\n\n"
        return QMessageBox.question(
            self, "Close FNT", text + "Quit anyway?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No) == QMessageBox.Yes

    def closeEvent(self, event):
        if not self._may_close():
            event.ignore()
            return
        self.tools.terminate_all()
        if self.assistant_panel is not None:
            self.assistant_panel.shutdown()       # its background jobs keep running
        if self.current_worker and self.current_worker.isRunning():
            self.current_worker.terminate()
            self.current_worker.wait()
        self.update_thread.wait(6000)
        event.accept()


def command_line_help():
    """What `fnt` can be called with."""
    from fnt.assistant.clis import CLIS
    width = max(len(c.name) for c in CLIS)
    lines = ["usage: fnt                  open the FNT window",
             "       fnt <command> ...    run a command "
             "(fnt <command> --help: its options)",
             "       fnt assistant ...    FNT-AI, the offline assistant",
             "       fnt --version", "", "commands:"]
    lines += [f"  {c.name:<{width}}  {c.summary}" for c in CLIS]
    return "\n".join(lines) + f"\n\nDocumentation: {DOCS_URL}"


def _command_line(argv):
    """Handle `fnt <something>` from a terminal. Returns an exit code, or None
    to open the launcher."""
    if not argv:
        return None
    first = argv[0]
    if first in ("-h", "--help", "help"):
        print(command_line_help())
        return 0
    if first in ("-V", "--version"):
        print(f"fnt {FNTMainWindow.find_version()}")
        return 0
    if first == "assistant":
        from fnt.assistant.cli import main as assistant_main
        return assistant_main(argv[1:]) or 0
    if first.startswith("-"):           # Qt's own options
        return None
    from fnt.assistant.clis import BY_NAME, dispatch
    code = dispatch(argv)
    if code is None:
        import difflib
        near = difflib.get_close_matches(first, BY_NAME, n=1)
        print(f"fnt: no command called '{first}'."
              + (f" Did you mean '{near[0]}'?" if near else "")
              + " `fnt --help` lists them.", file=sys.stderr)
        code = 2
    return code


def main():
    """Main entry point for the FNT PyQt GUI application"""
    # `fnt assistant ...` (FNT-AI) and `fnt <command line> ...` (e.g. `fnt mad analyze ...`, the commands FNT-AI
    # writes) run from a terminal; plain `fnt` opens the launcher.
    code = _command_line(sys.argv[1:])
    if code is not None:
        sys.exit(code)

    # Dump a native-crash traceback to ~/.fnt/faulthandler_crash.log, as every
    # tool window does.
    try:
        from fnt.tool_host import install_faulthandler
        install_faulthandler("launcher")
    except Exception as _e:
        print(f"[FNT] faulthandler not installed: {_e}")

    # And the far more common failure: a Python exception inside a Qt slot,
    # which PyQt turns into qFatal() -> abort(). faulthandler cannot see that
    # one (see install_slot_excepthook), so the launcher would otherwise die
    # with exit 0xC0000409 and no traceback anywhere.
    try:
        from fnt.tool_host import install_slot_excepthook
        install_slot_excepthook()
    except Exception as _e:
        print(f"[FNT] slot excepthook not installed: {_e}")

    # Taskbar identity and HiDPI scaling, the same as every tool window; both
    # have to be set before QApplication is constructed.
    from fnt.tool_host import _enable_hidpi, _prepare_windows_taskbar
    _prepare_windows_taskbar()
    _enable_hidpi()

    app = QApplication(sys.argv)

    # Set application properties
    app.setApplicationName("FieldNeuroToolbox")
    app.setApplicationVersion(FNTMainWindow.find_version())
    app.setOrganizationName("FNT")

    # Set application icon
    icon_path = resource_path(os.path.join('icons', 'fnt_icon.ico'))
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    # Create and show main window
    window = FNTMainWindow()
    window.show()

    # Start the event loop
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
