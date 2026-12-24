"""RFID from the command line: process a dataset with saved settings.

    fnt rfid run D:/LID/analysis/fnt_config.json            # the settings of an earlier run, or a saved config
    fnt rfid run config.json --check                        # everything but writing
    fnt rfid run config.json --output D:/LID/analysis_2

The settings are made in the RFID window (Save config, or any run's ``fnt_config.json``).
Exit codes: 0 done, 1 the run failed, 2 the settings cannot be run.
"""
from __future__ import annotations

import argparse
import sys

from fnt import live_preview
from fnt.cli_run import plain_errors


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rfid", description="FNT RFID: process a dataset with saved settings.")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Read the downloads, clean, find bouts, write the tables")
    r.add_argument("config", help="fnt_config.json of an earlier run, or a config saved in the RFID window")
    r.add_argument("--check", action="store_true", help="Do everything but write: shows what would be dropped")
    r.add_argument("--output", metavar="DIR", help="Analysis folder (default: the one in the settings)")
    live_preview.add_argument(r)
    return p


@plain_errors
def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    from fnt.rfid.config.config_manager import ConfigManager
    from fnt.rfid.pipeline import run
    try:
        cfg = ConfigManager.load_from_file(args.config)
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        print(f"error: {args.config} is not an RFID config: {e}", file=sys.stderr)
        return 2
    if args.output:
        cfg.output_dir = args.output
    blocking, _ = cfg.problems()
    if blocking:
        print("error: " + "\n       ".join(blocking), file=sys.stderr)
        return 2
    pv = live_preview.open(args.live_preview, f"RFID: {cfg.name or args.config}")
    said = []

    def progress(percent, message):
        print(message, flush=True)
        said.append(message)
        pv.status(message, said[-8:-1])
        pv.progress(percent, 100)
    try:
        result = run(cfg, progress=progress, write=not args.check)
    finally:
        pv.close()
    for w in result.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
        return 1
    dropped = {k: v for k, v in (result.stats.get("dropped") or {}).items() if v}
    print("Left out: " + (", ".join(f"{v:,} {k}" for k, v in dropped.items()) or "nothing"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
