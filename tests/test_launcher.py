"""The launcher: every card opens something, the finder finds, closing asks
before it stops anything, and `fnt` answers from a terminal."""
import csv
import os
import re

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

import fnt.gui_pyqt as G  # noqa: E402
from fnt import theme  # noqa: E402
from fnt.gitProcessing.split_files import existing_parts, split_file  # noqa: E402
from fnt.tool_launcher import TOOL_REGISTRY  # noqa: E402


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    w = G.FNTMainWindow(check_updates=False)
    yield w
    w.tools.running_tools = lambda: []
    w.close()
    assert app is not None


def _tools():
    return [t for _tab, groups in G.SECTIONS for _g, tools in groups
            for t in tools]


def test_every_card_opens_something():
    for title, text, target in _tools():
        if target.endswith("()"):
            assert callable(getattr(G.FNTMainWindow, target[:-2])), title
        else:
            assert target in TOOL_REGISTRY, title
        assert 0 < len(text) <= 70, f"{title}: more than one line"


def test_every_registered_tool_has_a_card():
    shown = {t[2] for t in _tools()}
    opened_by_method = {"czi_viewer", "image_quantification"}
    assert set(TOOL_REGISTRY) - shown == opened_by_method


def test_a_card_launches_its_tool(win, monkeypatch):
    opened = []
    monkeypatch.setattr(win.tools, "launch", opened.append)
    cards = {c.accessibleName(): c for c in win.findChildren(G.ToolCard)}
    cards["Mask Tracker"].click()
    assert opened == ["mask_tracker"]


@pytest.mark.parametrize("typed,first", [
    ("grid", "Camera Grid"), ("MAD", "Mask Audio Detector (MAD)"),
    ("audio trim", "Trim Audio File"), ("tracker mask", "Mask Tracker")])
def test_the_finder(typed, first):
    assert G.FNTMainWindow.find_tools(typed)[0][0] == first


def test_finding_and_going_back(win, monkeypatch):
    opened = []
    monkeypatch.setattr(win.tools, "launch", opened.append)
    win.search.setText("camera grid")
    assert win.pages.currentIndex() == 1
    win.search.returnPressed.emit()
    assert opened == ["camera_grid"]
    win.search.setText("no such tool")
    assert not win.pages.currentWidget().findChildren(G.ToolCard)
    win.search.clear()
    assert win.pages.currentIndex() == 0


def test_closing_asks_before_it_stops_anything(win, monkeypatch):
    ended = []
    monkeypatch.setattr(win.tools, "running_tools", lambda: ["Mask Tracker"])
    monkeypatch.setattr(win.tools, "terminate_all", lambda: ended.append(1))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.No)
    assert win.close() is False
    assert ended == []


@pytest.mark.parametrize("a,b", [("v0.1.16", "0.1.15"), ("0.2", "0.1.99"),
                                 ("1.0.0", "0.9.9")])
def test_versions_are_compared_as_numbers(a, b):
    p = G.UpdateCheckerThread.parse_version
    assert p(a) > p(b)


# ------------------------------------------------------------ the command line
def test_help_lists_every_command(capsys):
    from fnt.assistant.clis import CLIS
    assert G._command_line(["--help"]) == 0
    out = capsys.readouterr().out
    assert all(c.name in out for c in CLIS)


def test_a_mistyped_command_is_an_error_not_a_window(capsys):
    assert G._command_line(["mask-traker"]) == 2
    assert "mask-tracker" in capsys.readouterr().err
    assert G._command_line([]) is None


# ------------------------------------------------------------------- the look
def _contrast(a, b):
    def lum(h):
        v = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4 for c in v]
        return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]
    x, y = sorted((lum(a), lum(b)), reverse=True)
    return (x + .05) / (y + .05)


def test_text_can_be_read_on_its_background():
    for back in (theme.BG, theme.PANEL, theme.CARD, theme.CARD_HOVER):
        assert _contrast(theme.FG, back) > 7
        assert _contrast(theme.DIM, back) > 4.5
    assert _contrast(theme.ON_ACCENT, theme.ACCENT_HEX) > 4.5


def test_the_stylesheet_uses_only_the_named_colours():
    named = {v for k, v in vars(theme).items()
             if isinstance(v, str) and re.fullmatch(r"#[0-9a-f]{6}", v)}
    used = set(re.findall(r"#[0-9a-fA-F]{6}",
                          theme.STYLESHEET + theme.BLUE_BUTTON_STYLE))
    assert used <= named


# ------------------------------------------------------------- the file splitter
def test_a_table_is_split_between_rows(tmp_path):
    p = tmp_path / "t.tsv"
    rows = [["id", "note"]] + [[str(i), "two\nlines" if i % 7 == 0 else "x" * 30]
                               for i in range(400)]
    with open(p, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter="\t").writerows(rows)
    parts = split_file(str(p), 3000, log=lambda s: None)
    assert len(parts) > 3
    back = []
    for part in parts:
        assert os.path.getsize(part) <= 3000
        with open(part, newline="", encoding="utf-8") as f:
            got = list(csv.reader(f, delimiter="\t"))
        assert got[0] == rows[0]
        back += got[1:]
    assert back == rows[1:]


def test_other_files_are_cut_and_can_be_joined(tmp_path):
    p = tmp_path / "v.bin"
    p.write_bytes(os.urandom(2500))
    parts = split_file(str(p), 1000, log=lambda s: None)
    assert [os.path.getsize(x) for x in parts] == [1000, 1000, 500]
    assert b"".join(open(x, "rb").read() for x in parts) == p.read_bytes()


def test_parts_from_before_are_not_replaced_unasked(tmp_path):
    p = tmp_path / "v.bin"
    p.write_bytes(b"x" * 2500)
    split_file(str(p), 500, log=lambda s: None)
    with pytest.raises(FileExistsError):
        split_file(str(p), 1000, log=lambda s: None)
    split_file(str(p), 1000, overwrite=True, log=lambda s: None)
    assert len(existing_parts(str(p))) == 3     # none left over from the first
