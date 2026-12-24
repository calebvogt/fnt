"""What FNT's command lines share: plain errors, exit codes, no ignored flags.

Exit codes: 0 all done, 1 something failed (the output says what), 2 the
command could not start (a wrong flag, a file that isn't there). A queue can
rely on them: ``fnt photometry process ... || pause``.
"""
from __future__ import annotations

import functools
import os
import sys
from typing import List, Sequence, Tuple

#: Qt reads these from a program's command line itself (value: whether an argument follows).
_QT_OPTIONS = {"platform": True, "platformpluginpath": True, "platformtheme": True, "plugin": True,
               "style": True, "stylesheet": True, "qwindowgeometry": True, "qwindowicon": True,
               "qwindowtitle": True, "geometry": True, "display": True, "fontengine": True,
               "reverse": False, "widgetcount": False, "nograb": False, "dograb": False}


def plain_errors(main):
    """For a command's ``main``: a missing or locked file is said in one line and ends with exit
    code 2. Set ``FNT_TRACEBACK=1`` to see where it happened. Any other error keeps its traceback."""
    @functools.wraps(main)
    def run(*args, **kwargs):
        try:
            return main(*args, **kwargs)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError) as e:
            if os.environ.get("FNT_TRACEBACK"):
                raise
            what = {FileNotFoundError: "not found", NotADirectoryError: "not a folder",
                    IsADirectoryError: "is a folder", PermissionError: "no access"}.get(type(e))
            name = getattr(e, "filename", None)
            print(f"error: {what}: {name}" if name else f"error: {e}", file=sys.stderr, flush=True)
            return 2
    return run


def parse_window_args(parser, argv: Sequence[str] = None) -> Tuple[object, List[str]]:
    """``parser``'s arguments and Qt's own (for QApplication). A flag that neither knows is an
    error; ``parse_known_args`` alone would leave a misspelt one unnoticed."""
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    qt, unknown, i = [], [], 0
    while i < len(rest):
        name, _, value = rest[i].lstrip("-").partition("=")
        if rest[i].startswith("-") and name in _QT_OPTIONS:
            qt.append(rest[i])
            if _QT_OPTIONS[name] and not value and i + 1 < len(rest):
                i += 1
                qt.append(rest[i])
        else:
            unknown.append(rest[i])
        i += 1
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    return args, qt
