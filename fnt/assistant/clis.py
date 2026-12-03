"""FNT's command lines, as FNT-AI sees them: a name for each, the module that runs it, and its argparse parser
read without running anything (so the command list always matches the installed FNT).

A command is written as FNT-AI renders it, `<cli> [<subcommand>] [arguments]`, e.g.

    mask-tracker flatfield-build --project D:/MTT/project

and runs as `python -m <module> [<subcommand>] [arguments]` (also `fnt <cli> ...` from a terminal: gui_pyqt.main
hands those to dispatch()).

The parser is caught as the CLI's main() is about to parse its arguments: ArgumentParser.parse_args raises with
the parser in hand, so nothing after it runs. A CLI whose module cannot be imported here (an optional extra not
installed) is left out and reported.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CLI:
    name: str               # what FNT-AI and `fnt <name>` call it
    module: str             # python -m <module>
    summary: str            # one line, for the command index
    parser: str = "main"    # main (caught as it parses), or the name of a function returning the parser


CLIS: List[CLI] = [
    CLI("mad", "fnt.usv.usv_detector.cli", "Mask Audio Detector: detect USVs in WAV files, train, export",
        "build_parser"),
    CLI("compress-wavs", "fnt.usv.compress_wavs_pyqt", "compress WAV recordings to FLAC"),
    CLI("mask-tracker", "fnt.videoTracking.mask_tracker_cli",
        "Mask Tracker: frames, prediction, tracking, flat-field, behaviour", "_parser"),
    CLI("mtt-counts", "fnt.videoTracking.mtt_counts", "after tracking: animal counts per zone over time"),
    CLI("mtt-identity", "fnt.videoTracking.mtt_identity", "after tracking: name tracks from RFID/UWB identities"),
    CLI("mtt-floor", "fnt.videoTracking.mtt_floor", "after tracking: fit a camera's floor plane"),
    CLI("mtt-midline", "fnt.videoTracking.mtt_midline", "after tracking: body midlines from saved masks"),
    CLI("behavior-review", "fnt.videoTracking.behavior_review", "review detected behaviour bouts"),
    CLI("fusion-view", "fnt.videoTracking.fusion_view", "cameras, RFID and UWB on one timeline"),
    CLI("video-preprocessing", "fnt.videoProcessing.videoProcessing", "re-encode, downsample and trim videos"),
    CLI("camera-grid", "fnt.videoProcessing.camera_grid_cli", "tile several cameras into one grid video"),
    CLI("camera-grid-progress", "fnt.videoProcessing.camera_grid_progress", "progress of camera-grid jobs"),
    CLI("tracked-grid", "fnt.videoProcessing.tracked_grid", "a camera grid with tracking drawn on it"),
    CLI("avi-recovery", "fnt.videoProcessing.avi_recovery", "recover broken AVI files"),
    CLI("sleap-roi", "fnt.sleapProcessing.roi_cli", "SLEAP tracks: time in regions of interest"),
    CLI("fed", "fnt.fed3.cli", "FED3 protocols: check, compile, preview"),
    CLI("photometry", "fnt.fiberPhotometry.cli", "fiber photometry: inspect and process recordings"),
    CLI("abma", "fnt.abma", "ABMA: run in silico experiments headless"),
    CLI("abma-learn", "fnt.abma.learn", "ABMA: train brains"),
]
BY_NAME: Dict[str, CLI] = {c.name: c for c in CLIS}


class _Caught(Exception):
    def __init__(self, parser):
        super().__init__("parser caught")
        self.parser = parser


@contextlib.contextmanager
def _catch_parse():
    real = argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args

    def caught(self, *a, **k):
        raise _Caught(self)
    argparse.ArgumentParser.parse_args = caught
    argparse.ArgumentParser.parse_known_args = caught
    try:
        yield
    finally:
        argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = real


def parser_of(cli: CLI) -> argparse.ArgumentParser:
    """The CLI's parser, without running it. ImportError if its module can't be loaded here."""
    mod = importlib.import_module(cli.module if cli.parser != "main" or not cli.module.endswith(("fnt.abma",
                                                                                                  "fnt.abma.learn"))
                                  else cli.module + (".run_headless" if cli.module == "fnt.abma" else ".__main__"))
    if cli.parser != "main":
        p = getattr(mod, cli.parser)()
    else:
        p = None
        with _catch_parse(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                mod.main([])
            except _Caught as c:
                p = c.parser
            except TypeError:                         # a main() that takes no argv: give it one through sys.argv
                old = sys.argv
                sys.argv = [cli.module]
                try:
                    mod.main()
                except _Caught as c:
                    p = c.parser
                finally:
                    sys.argv = old
        if p is None:
            raise RuntimeError(f"{cli.module}.main() did not parse its arguments")
    p.prog = cli.name
    return p


def _subparsers(p: argparse.ArgumentParser) -> Dict[str, argparse.ArgumentParser]:
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            return dict(a.choices)
    return {}


def _sub_help(p: argparse.ArgumentParser) -> Dict[str, str]:
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            return {c.dest: (c.help or "") for c in a._choices_actions}
    return {}


def _option(a: argparse.Action) -> Dict:
    d = {"flags": list(a.option_strings), "dest": a.dest, "help": (a.help or "") if a.help != argparse.SUPPRESS
         else "", "required": bool(getattr(a, "required", False))}
    if a.choices is not None:
        d["choices"] = [str(c) for c in a.choices]
    if a.default not in (None, argparse.SUPPRESS, False) and not isinstance(a, argparse._HelpAction):
        d["default"] = str(a.default)
    takes = not isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._CountAction,
                               argparse._HelpAction, argparse._VersionAction, argparse._StoreConstAction,
                               argparse._AppendConstAction))
    d["takes_value"] = takes
    if a.nargs not in (None,):
        d["nargs"] = str(a.nargs)
    if a.metavar:
        d["metavar"] = a.metavar if isinstance(a.metavar, str) else " ".join(a.metavar)
    return d


def _command(p: argparse.ArgumentParser, help_line: str = "") -> Dict:
    opts, pos = [], []
    for a in p._actions:
        if isinstance(a, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        (opts if a.option_strings else pos).append(_option(a))
    with contextlib.redirect_stdout(io.StringIO()):
        usage = p.format_usage().replace("usage: ", "").strip()
        full = p.format_help()
    return {"help": help_line or (p.description or "").strip().split("\n")[0], "usage": usage,
            "positionals": pos, "options": opts, "help_text": full}


def spec_of(cli: CLI) -> Dict:
    """{"name", "module", "summary", "help_text", "commands": {sub or "": command}}: what the parser accepts."""
    p = parser_of(cli)
    subs = _subparsers(p)
    out = {"name": cli.name, "module": cli.module, "summary": cli.summary, "help_text": p.format_help()}
    if subs:
        helps = _sub_help(p)
        root = _command(p)
        out["global_options"] = root["options"]
        for name, sp in subs.items():
            sp.prog = f"{cli.name} {name}"                # as FNT-AI writes it (it was the module's own prog)
        out["commands"] = {name: _command(sp, helps.get(name, "")) for name, sp in subs.items()}
    else:
        out["commands"] = {"": _command(p, cli.summary)}
    return out


def all_specs(log: Callable[[str], None] = lambda s: None) -> Tuple[Dict[str, Dict], Dict[str, str]]:
    """({cli name: spec}, {cli name: why it was left out})."""
    specs, missing = {}, {}
    for cli in CLIS:
        try:
            specs[cli.name] = spec_of(cli)
        except Exception as e:  # noqa: BLE001 — an optional extra missing, or a CLI that can't be read here
            missing[cli.name] = f"{type(e).__name__}: {e}"[:300]
            log(f"[FNT-AI] {cli.name}: left out ({missing[cli.name]})")
    return specs, missing


def module_argv(argv: List[str]) -> Optional[List[str]]:
    """`<cli> args...` -> ["-m", module, args...] (None for an unknown CLI)."""
    cli = BY_NAME.get(argv[0]) if argv else None
    return ["-m", cli.module, *argv[1:]] if cli else None


def dispatch(argv: List[str]) -> Optional[int]:
    """`fnt <cli> ...` from a terminal: run that CLI in this process and return its exit code (None: not a CLI)."""
    cli = BY_NAME.get(argv[0]) if argv else None
    if cli is None:
        return None
    import runpy
    sys.argv = [f"fnt {cli.name}", *argv[1:]]
    try:
        runpy.run_module(cli.module, run_name="__main__", alter_sys=True)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0
