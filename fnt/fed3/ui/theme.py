"""Colours and the stylesheet for the FED3 window: FNT's shared look
(:mod:`fnt.theme`) plus the few widgets only this window has."""

from fnt import theme as shared

BACKGROUND = shared.BG
PANEL = shared.PANEL
BORDER = shared.LINE
TEXT = shared.FG
MUTED = shared.DIM
ACCENT = shared.ACCENT_HEX
ON_ACCENT = shared.ON_ACCENT
GOOD = shared.ACCEPTED
WARN = shared.WARNING
BAD = shared.ERROR
LOG_PHASE = "#4fc3f7"           # phase changes in the log
LOG_MANUAL = "#ce93d8"          # things a person did

# One colour per device in plots and cards, in binding order.
SERIES = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176",
          "#4db6ac", "#f06292"]

STYLESHEET = f"""
QWidget {{ background-color: {BACKGROUND}; color: {TEXT}; font-size: 10pt; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 4px; margin-top: 14px;
             padding: 8px; font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
QPushButton {{ background-color: {ACCENT}; color: {ON_ACCENT}; border: none;
               padding: 6px 14px; border-radius: 6px; font-weight: 600; }}
QPushButton:hover {{ background-color: {shared.ACCENT_HOVER}; }}
QPushButton:pressed {{ background-color: {shared.ACCENT_DOWN}; }}
QPushButton:disabled {{ background-color: {BORDER}; color: {MUTED}; padding: 6px 14px; }}
QPushButton[quiet="true"] {{ background-color: {PANEL}; color: {TEXT};
                             border: 1px solid {BORDER}; font-weight: normal; }}
QPushButton[quiet="true"]:hover {{ background-color: {BORDER}; }}
QPushButton[danger="true"] {{ background-color: {shared.CARD}; color: {BAD};
                              border: 1px solid {BAD}; }}
QPushButton::menu-indicator {{ image: none; width: 0; }}   /* the label carries its own ▾ */
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QListWidget, QTableWidget {{
    background-color: {PANEL}; border: 1px solid {BORDER}; border-radius: 3px; padding: 3px; }}
QPlainTextEdit {{ font-family: Consolas, "DejaVu Sans Mono", monospace; }}
QHeaderView::section {{ background-color: {PANEL}; border: none;
                        border-bottom: 1px solid {BORDER}; padding: 4px; }}
QFrame#card {{ background-color: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#card[problem="true"] {{ border: 2px solid {BAD}; }}
QFrame#card QLabel {{ background: transparent; }}
QWidget#cell {{ background: transparent; }}    /* a group of widgets in a table cell */
QLabel#title {{ font-size: 14pt; font-weight: bold; }}
QLabel#muted {{ color: {MUTED}; }}
QWidget#stagebar {{ background-color: {PANEL}; border-bottom: 1px solid {BORDER}; }}
QWidget#stagebar QLabel {{ background: transparent; }}
QWidget#logheader {{ background-color: {PANEL}; border-top: 1px solid {BORDER}; }}
QWidget#logheader QLabel {{ background: transparent; }}
QPushButton#disclosure {{ background: transparent; color: {TEXT}; padding: 3px 6px;
                          text-align: left; }}
QPushButton#disclosure:hover {{ background-color: {BORDER}; }}
QPlainTextEdit#log {{ border: none; border-radius: 0; }}
QPushButton[small="true"] {{ padding: 3px 9px; font-size: 9pt; }}
QPushButton[small="true"]:checked {{ background-color: {WARN}; color: black; border-color: {WARN}; }}
QSplitter::handle {{ background-color: {BORDER}; }}
QSplitter::handle:vertical {{ height: 3px; }}
QSplitter::handle:horizontal {{ width: 3px; }}
QToolTip {{ background-color: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; }}
"""


def quiet(button):
    """A secondary button: outlined instead of filled."""
    button.setProperty("quiet", True)
    return button


def danger(button):
    button.setProperty("danger", True)
    return button


def small(button):
    """A compact quiet button, for actions inside a card."""
    button.setProperty("quiet", True)
    button.setProperty("small", True)
    return button
