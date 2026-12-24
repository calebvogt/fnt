"""The shared FNT look: "Quiet dark".

Every FNT tool runs in its own process (see :mod:`fnt.tool_host`), so a
stylesheet set on the launcher window reaches none of them: each tool calls
:func:`apply_dark_theme` for itself. Without that a tool inherits the native
platform theme, dark on macOS and light on Windows.

One definition for all of them. A tool takes its colours from the names here
and does not write its own; plain buttons are quiet, and only the one action a
window is for is blue (:func:`make_main`).

Colours carry no meaning by hue alone, for people who cannot tell red from
green: accepted is a solid blue line, still to review yellow, rejected a dashed
grey one, and the selected item white and thicker.
"""

import sys

from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtWidgets import QApplication

# ---- surfaces, darkest to lightest
BG = "#1c1d1f"              # window
PANEL = "#232527"           # side panels, text boxes, lists
CARD = "#2a2c2f"            # buttons, cards
CARD_HOVER = "#33363a"
LINE = "#383b3f"            # borders
LINE_STRONG = "#4b4f55"     # borders under the pointer, scroll bars
# ---- text
FG = "#e9eaec"
DIM = "#a2a7ad"             # descriptions, headings of groups
FAINT = "#6d7278"           # disabled
# ---- the one accent, and text on top of it
ACCENT_HEX = "#17a2e0"
ACCENT_HOVER = "#3cb4ea"
ACCENT_DOWN = "#1288bd"
ON_ACCENT = "#06202e"
# ---- messages
WARNING = "#ffd23f"
ERROR = "#ff8f6b"
# ---- what has been decided about a detection or a label
ACCEPTED = "#56b4e9"        # solid
TO_REVIEW = "#ffd23f"
REJECTED = "#c9ced3"        # dashed
SELECTED = "#ffffff"        # thicker
# ---- behind spectrograms and pictures
CANVAS = "#101113"

RADIUS = 6

# The same as QColor, for code that paints.
WINDOW_BG = QColor(BG)
INPUT_BG = QColor(PANEL)
BUTTON_BG = QColor(CARD)
TEXT = QColor(FG)
DISABLED_TEXT = QColor(FAINT)
ACCENT = QColor(ACCENT_HEX)

#: The main action of a window, for a widget with a stylesheet of its own.
#: Elsewhere use :func:`make_main`.
BLUE_BUTTON_STYLE = f"""
    QPushButton {{ background-color: {ACCENT_HEX}; color: {ON_ACCENT};
                   padding: 6px 14px; border: none; border-radius: {RADIUS}px;
                   font-weight: 600; }}
    QPushButton:hover {{ background-color: {ACCENT_HOVER}; }}
    QPushButton:pressed {{ background-color: {ACCENT_DOWN}; }}
    QPushButton:disabled {{ background-color: {CARD}; color: {FAINT};
                            padding: 6px 14px; }}
"""

#: Everything a palette cannot say. Combo and spin boxes, check boxes and
#: sliders are left to Qt's Fusion style, which draws them from the palette.
STYLESHEET = f"""
QPushButton {{ background-color: {CARD}; color: {FG}; border: 1px solid {LINE};
               border-radius: {RADIUS}px; padding: 5px 12px; }}
QPushButton:hover {{ background-color: {CARD_HOVER}; border-color: {LINE_STRONG}; }}
QPushButton:pressed {{ background-color: {PANEL}; }}
QPushButton:checked {{ background-color: {PANEL}; border-color: {ACCENT_HEX}; }}
QPushButton:focus {{ border-color: {ACCENT_HEX}; }}
QPushButton:disabled {{ background-color: {BG}; color: {FAINT};
                        border-color: {LINE}; }}
QPushButton[main="true"] {{ background-color: {ACCENT_HEX}; color: {ON_ACCENT};
                            border-color: {ACCENT_HEX}; font-weight: 600; }}
QPushButton[main="true"]:hover {{ background-color: {ACCENT_HOVER};
                                  border-color: {ACCENT_HOVER}; }}
QPushButton[main="true"]:pressed {{ background-color: {ACCENT_DOWN}; }}
QPushButton[main="true"]:focus {{ border-color: {FG}; }}
QPushButton[main="true"]:disabled {{ background-color: {CARD}; color: {FAINT};
                                     border-color: {LINE}; }}

QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser {{
    background-color: {PANEL}; color: {FG}; border: 1px solid {LINE};
    border-radius: {RADIUS}px; padding: 3px 6px;
    selection-background-color: {ACCENT_HEX}; selection-color: {ON_ACCENT}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {ACCENT_HEX}; }}
QLineEdit:disabled {{ color: {FAINT}; }}

QListView, QTreeView, QTableView {{ background-color: {PANEL};
    alternate-background-color: {BG}; border: 1px solid {LINE};
    gridline-color: {LINE}; outline: none; }}
QHeaderView::section {{ background-color: {PANEL}; color: {DIM}; border: none;
    border-bottom: 1px solid {LINE}; padding: 4px 6px; font-weight: 600; }}
QTableCornerButton::section {{ background-color: {PANEL}; border: none; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {LINE}; }}
QTabBar {{ qproperty-drawBase: 0; background: transparent; }}
QTabBar::tab {{ background: transparent; color: {DIM}; padding: 7px 12px;
                border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {FG}; }}
QTabBar::tab:selected {{ color: {FG}; border-bottom-color: {ACCENT_HEX}; }}
QTabBar::tab:disabled {{ color: {FAINT}; }}

QGroupBox {{ border: 1px solid {LINE}; border-radius: {RADIUS}px;
             margin-top: 9px; padding-top: 8px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 9px; padding: 0 4px;
                    color: {DIM}; }}

QMenuBar {{ background-color: {BG}; color: {FG}; }}
QMenuBar::item {{ background: transparent; padding: 5px 9px; }}
QMenuBar::item:selected {{ background-color: {CARD_HOVER}; }}
QMenu {{ background-color: {PANEL}; color: {FG}; border: 1px solid {LINE_STRONG};
         padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background-color: {ACCENT_HEX}; color: {ON_ACCENT}; }}
QMenu::item:disabled {{ color: {FAINT}; background: transparent; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}

QStatusBar {{ background-color: {BG}; color: {DIM}; border-top: 1px solid {LINE}; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background-color: {PANEL}; color: {FG}; border: 1px solid {LINE_STRONG};
            padding: 4px 6px; }}
QSplitter::handle {{ background-color: {LINE}; }}
QSplitter::handle:horizontal {{ width: 3px; }}
QSplitter::handle:vertical {{ height: 3px; }}
QSplitter::handle:hover {{ background-color: {ACCENT_HEX}; }}

QProgressBar {{ background-color: {PANEL}; color: {FG}; border: 1px solid {LINE};
                border-radius: 4px; text-align: center; }}
QProgressBar::chunk {{ background-color: {ACCENT_DOWN}; border-radius: 3px; }}

QScrollBar:vertical {{ background: transparent; width: 12px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 0; }}
QScrollBar::handle {{ background-color: {LINE_STRONG}; border-radius: 4px; margin: 2px; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::handle:hover {{ background-color: {FAINT}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
"""


def dark_palette():
    """The FNT palette."""
    p = QPalette()
    p.setColor(QPalette.Window, WINDOW_BG)
    p.setColor(QPalette.WindowText, TEXT)
    p.setColor(QPalette.Base, INPUT_BG)
    p.setColor(QPalette.AlternateBase, WINDOW_BG)
    p.setColor(QPalette.ToolTipBase, INPUT_BG)
    p.setColor(QPalette.ToolTipText, TEXT)
    p.setColor(QPalette.Text, TEXT)
    p.setColor(QPalette.Button, BUTTON_BG)
    p.setColor(QPalette.ButtonText, TEXT)
    p.setColor(QPalette.BrightText, QColor(ERROR))
    p.setColor(QPalette.Link, ACCENT)
    p.setColor(QPalette.Highlight, ACCENT)
    p.setColor(QPalette.HighlightedText, QColor(ON_ACCENT))
    p.setColor(QPalette.PlaceholderText, QColor(DIM))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, DISABLED_TEXT)
    p.setColor(QPalette.Disabled, QPalette.Highlight, QColor(LINE_STRONG))
    return p


def apply_dark_theme(app=None):
    """Give `app` (default: the running QApplication) the FNT look.

    Safe to call more than once and safe to call before any window exists.
    """
    app = app or QApplication.instance()
    if app is None:
        return
    try:
        app.setStyle("Fusion")
    except Exception:
        pass
    app.setPalette(dark_palette())
    if sys.platform == "win32":
        # Qt 5 on Windows still picks MS Shell Dlg, the font of Windows 2000.
        app.setFont(QFont("Segoe UI", 9))
    if app.styleSheet() != STYLESHEET:
        app.setStyleSheet(STYLESHEET)


def make_main(button):
    """Mark ``button`` as the window's main action: the blue one."""
    button.setProperty("main", True)
    button.style().unpolish(button)
    button.style().polish(button)
    return button


def heading_font(pixels):
    """The font of titles, at a size in pixels."""
    f = QFont(QApplication.font())
    if sys.platform == "win32":
        f.setFamily("Segoe UI Semibold")
    else:
        f.setWeight(QFont.DemiBold)
    f.setPixelSize(pixels)
    return f
