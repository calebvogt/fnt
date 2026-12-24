"""RFID: what the December 2026 review found."""
import os

import pandas as pd
import pytest

from fnt.rfid import cli, pipeline
from fnt.rfid.config import ConfigManager
from fnt.rfid.core.file_readers import parse_scan_times
from fnt.rfid.core.metadata import combine_date_time
from test_rfid_gui_pipeline import dataset


def csvs(folder):
    return {f: open(os.path.join(folder, "csvs", f), encoding="utf-8").read()
            for f in os.listdir(os.path.join(folder, "csvs"))}


def test_a_typed_date_is_read_in_the_order_set_or_not_at_all():
    assert combine_date_time("06/05/2021", date_order="DMY") == pd.Timestamp("2021-05-06")
    assert combine_date_time("06/05/2021 14:30", date_order="DMY") == pd.Timestamp("2021-05-06 14:30")
    assert combine_date_time("06/05/2021") == pd.Timestamp("2021-06-05")
    assert pd.isna(combine_date_time("13/05/2021"))                    # not a month: not guessed
    assert combine_date_time("2021-05-13", "09:45") == pd.Timestamp("2021-05-13 09:45")
    t = parse_scan_times(pd.Series(["06/05/2021", "13/05/2021"]), pd.Series(["10:00:00", "10:00:00"]), "MDY")
    assert t[0] == pd.Timestamp("2021-06-05 10:00") and pd.isna(t[1])


def test_unreadable_times_do_not_stop_the_file():
    t = parse_scan_times(pd.Series(["05/08/2021"] * 2), pd.Series(["10:00:00", "21:"]))
    assert t[0] == pd.Timestamp("2021-05-08 10:00") and pd.isna(t[1])


def test_settings_for_an_unknown_animal_are_said(tmp_path):
    cfg = dataset(tmp_path)
    cfg.animals = {"T001 Mars": {"dead_mode": "last_entry"}}
    res = pipeline.run(cfg, write=False)
    assert res.error is None and any("NOT applied" in w and "T001 Mars" in w for w in res.warnings)


def test_a_table_open_elsewhere_changes_nothing(tmp_path, monkeypatch):
    cfg = dataset(tmp_path)
    first = pipeline.run(cfg)
    assert first.error is None
    before = csvs(first.output_dir)
    cfg.bout_gap_s = 1.0
    real = open

    def locked(path, mode="r", *a, **k):
        if mode == "r+b" and str(path).endswith("_animal_days.csv"):
            raise PermissionError("in use")
        return real(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", locked)
    res = pipeline.run(cfg)
    monkeypatch.undo()
    assert "animal_days.csv is open" in res.error
    assert csvs(first.output_dir) == before


def test_tables_of_the_last_run_do_not_stay_beside_the_new_ones(tmp_path):
    cfg = dataset(tmp_path)
    first = pipeline.run(cfg)
    assert "SYN_reads.csv" in csvs(first.output_dir)
    cfg.write_reads = False
    again = pipeline.run(cfg)
    assert again.error is None and "SYN_reads.csv" not in csvs(first.output_dir)
    assert os.path.isfile(os.path.join(first.output_dir, pipeline.PREVIOUS_DIR, "SYN_reads.csv"))


def test_run_from_the_command_line(tmp_path, capsys):
    cfg = dataset(tmp_path)
    path = str(tmp_path / "config.json")
    ConfigManager.save_to_file(cfg, path)
    out = str(tmp_path / "analysis")
    assert cli.main(["run", path, "--check", "--output", out, "--live-preview", "off"]) == 0
    assert not os.path.exists(os.path.join(out, "csvs"))
    assert cli.main(["run", path, "--output", out, "--live-preview", "off"]) == 0
    assert "SYN_bouts.csv" in csvs(out)
    assert "Left out: " in capsys.readouterr().out
    broken = str(tmp_path / "broken.json")
    cfg.download_dirs = [str(tmp_path / "gone")]
    ConfigManager.save_to_file(cfg, broken)
    assert cli.main(["run", broken, "--live-preview", "off"]) == 2
    assert cli.main(["run", str(tmp_path / "none.json")]) == 2


def test_the_animals_window_keeps_settings_it_cannot_show(tmp_path):
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication
    from fnt.rfid.core.metadata import load_animals
    from fnt.rfid.rfid_dialogs import IdentityDialog
    _app = QApplication.instance() or QApplication([])
    cfg = dataset(tmp_path)
    dlg = IdentityDialog(load_animals(cfg.metadata).animals, {"T009 Old": {"dead_mode": "last_entry"}})
    assert "T009 Old" in dlg.result_settings()
