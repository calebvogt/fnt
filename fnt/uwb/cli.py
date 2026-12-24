"""UWB from the command line: export databases with the settings saved beside them.

    fnt uwb export D:/VT/T001/T001.sqlite D:/VT/T002/T002.sqlite
    fnt uwb export T003.sqlite --settings T001_FNT_analysis/fnt_config.json
    fnt uwb export T001.sqlite --if-exists skip

Each database is exported by a process of its own, one after another, as the window's queue does.
A database's own ``fnt_config.json`` gives its settings: tags, identities, filters, smoothing, which
files to make. ``--settings`` takes how to analyse from another trial; what belongs to the trial itself
(tags, identities, arena, regions) still comes from its own file.

Exit codes: 0 all exported, 1 at least one failed, 2 nothing could start.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

from fnt import live_preview
from fnt.cli_run import plain_errors

#: --if-exists -> ExportConflictDialog's choice.
IF_EXISTS = {"skip": 1, "overwrite": 2, "new-folder": 3}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="uwb", description="FNT UWB: export databases with saved settings.")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="Smoothed positions, contacts, chases, regions, plots, videos")
    e.add_argument("databases", nargs="+", metavar="DATABASE", help=".sqlite file(s)")
    e.add_argument("--settings", metavar="JSON", help="Take how to analyse from this fnt_config.json")
    e.add_argument("--if-exists", choices=list(IF_EXISTS), default="overwrite",
                   help="Files already there: replace them (default; the old tables are kept in "
                        "_previous_export), leave them, or write to a new folder")
    live_preview.add_argument(e)
    return p


def own_config(database: str) -> str:
    """Where a database's settings are saved."""
    folder, name = os.path.split(os.path.abspath(database))
    stem = os.path.splitext(name)[0]
    return os.path.join(folder, f"{stem}_FNT_analysis", "fnt_config.json")


def settings_for(database: str, shared: dict = None) -> dict:
    """The settings one database is exported with. ValueError if it has none, or no identities."""
    path = own_config(database)
    own = None
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            own = json.load(f)
    if own is None:
        raise ValueError(f"no settings yet ({path}). Open it once in the UWB window, tick the tags and "
                         f"set identities; that saves them")
    if not own.get("selected_tags"):
        raise ValueError(f"no tags are ticked in {path}")
    if shared is None:
        return own
    from fnt.uwb.uwb_preprocessing_pyqt import UWBQuickVisualizationWindow as W
    of_trial = W._TRIAL_SPECIFIC_CONFIG_KEYS
    out = {k: v for k, v in shared.items() if k not in of_trial}
    out.update({k: v for k, v in own.items() if k in of_trial})
    if isinstance(shared.get("preview"), dict):
        of_trial = W._TRIAL_SPECIFIC_PREVIEW_KEYS
        own_view = own.get("preview") if isinstance(own.get("preview"), dict) else {}
        out["preview"] = {**{k: v for k, v in shared["preview"].items() if k not in of_trial},
                          **{k: v for k, v in own_view.items() if k in of_trial}}
    return out


@plain_errors
def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    shared = None
    if args.settings:
        with open(args.settings, encoding="utf-8") as f:
            shared = json.load(f)
    jobs = []
    for db in args.databases:
        if not os.path.isfile(db):
            print(f"error: not found: {db}", file=sys.stderr)
            return 2
        try:
            jobs.append((db, settings_for(db, shared)))
        except ValueError as e:
            print(f"error: {os.path.basename(db)}: {e}", file=sys.stderr)
            return 2
    show = args.live_preview == "on"
    failed = []
    for i, (db, config) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {db}", flush=True)
        with tempfile.TemporaryDirectory(prefix="fnt_uwb_") as tmp:
            job = os.path.join(tmp, "job.json")
            with open(job, "w", encoding="utf-8") as f:
                json.dump({"path": os.path.abspath(db), "table": config.get("table_name"), "config": config,
                           "phase": "full", "conflict_choice": IF_EXISTS[args.if_exists],
                           "show_window": show}, f)
            code = subprocess.call([sys.executable, "-m", "fnt.uwb.uwb_batch_worker", job])
        if code:
            failed.append(os.path.basename(db))
    if failed:
        print(f"{len(failed)} of {len(jobs)} FAILED: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
