"""FNT's command lines: exit codes, plain errors, misspelt flags."""
import argparse
import subprocess
import sys

import pytest

from fnt import cli_run


def _run(*args):
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, timeout=120)


def test_a_missing_file_is_one_line(capsys, monkeypatch):
    @cli_run.plain_errors
    def main(argv=None):
        open("no_such_file.txt")
    monkeypatch.delenv("FNT_TRACEBACK", raising=False)
    assert main() == 2 and "not found: no_such_file.txt" in capsys.readouterr().err
    monkeypatch.setenv("FNT_TRACEBACK", "1")
    with pytest.raises(FileNotFoundError):
        main()


def test_other_errors_keep_their_traceback():
    @cli_run.plain_errors
    def main():
        raise ValueError("a bug")
    with pytest.raises(ValueError):
        main()


def test_a_misspelt_flag_is_an_error_and_qts_flags_pass():
    p = argparse.ArgumentParser(prog="x")
    p.add_argument("--start", action="store_true")
    args, qt = cli_run.parse_window_args(p, ["--start", "-platform", "offscreen", "-style=fusion"])
    assert args.start and qt == ["-platform", "offscreen", "-style=fusion"]
    with pytest.raises(SystemExit) as e:
        cli_run.parse_window_args(p, ["--strat"])
    assert e.value.code == 2


@pytest.mark.parametrize("args", [
    ("fnt.fiberPhotometry.cli", "process", "no_such_folder"),
    ("fnt.videoProcessing.avi_recovery", "no_such.avi"),
    ("fnt.videoProcessing.camera_grid_cli", "no_such_trial", "--name", "VC-T099", "--all-days"),
    ("fnt.videoTracking.mask_tracker_cli", "relink", "x", "--max-disappear", "abc"),
    ("fnt.videoTracking.mask_tracker_cli", "chase-clips", "x", "--tiles", "4by3"),
])
def test_wrong_input_ends_with_2_and_no_traceback(args, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = _run(*args)
    assert r.returncode == 2, r.stderr
    assert "Traceback" not in r.stderr and r.stderr.strip()
    assert not list(tmp_path.iterdir())                # nothing made for a mistyped name


def test_photometry_says_when_a_recording_failed(tmp_path, monkeypatch, capsys):
    from fnt.fiberPhotometry import batch, cli
    (tmp_path / "r").mkdir()
    monkeypatch.setattr(batch, "find_recordings", lambda p: [tmp_path / "r"])

    def bad(*a, **k):
        raise RuntimeError("no channels")
    monkeypatch.setattr(batch, "process_recording", bad)
    assert cli.main(["process", str(tmp_path / "r"), "--output", str(tmp_path / "out")]) == 1
    assert "FAILED: r" in capsys.readouterr().out
