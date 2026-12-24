"""A small database exported from the command line, start to finish: files, re-export, failure."""
import json
import os
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyQt5")
from fnt.uwb import cli                                               # noqa: E402
from fnt.uwb import uwb_preprocessing_pyqt as U                       # noqa: E402

TAGS = {0x101: ("M", "1"), 0x102: ("F", "2"), 0x103: ("M", "3")}


def database(folder, name="T900"):
    """Three animals read once a second for ten minutes; 101 and 102 sit together, 103 is far off."""
    path = os.path.join(folder, f"{name}.sqlite")
    t = 1_780_000_000_000 + np.arange(600) * 1000
    rows = []
    for i, tag in enumerate(TAGS):
        x = {0: 100.0, 1: 104.0, 2: 400.0}[i] + np.sin(np.arange(600) / 30.0)
        rows.append(pd.DataFrame({"shortid": tag, "timestamp": t + i, "location_x": x, "location_y": 100.0,
                                  "note": "a,b"}))
    con = sqlite3.connect(path)
    pd.concat(rows).to_sql("uwb", con, index=False)
    con.close()
    return path


def settings(path, **extra):
    cfg = {"table_name": "uwb", "timezone": "US/Mountain", "smoothing_method": "None",
           "selected_tags": [0x101, 0x102],
           "tag_identities": {str(t): {"sex": s, "identity": i} for t, (s, i) in TAGS.items()},
           "export_raw_csv": True, "proximity_detection": True, "export_behavior_events": True,
           "export_roi_bouts": False, "export_roi_daily": False, "export_weather": False,
           "save_plots": False, "save_animation": False}
    cfg.update(extra)
    out = cli.own_config(path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(cfg, f)
    return os.path.dirname(out)


def export(*args):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1", FNT_LIVE_PREVIEW="off")
    r = subprocess.run([sys.executable, "-m", "fnt.uwb.cli", "export", *args], capture_output=True, text=True,
                       encoding="utf-8", env=env, timeout=300)
    return r.returncode, r.stdout + r.stderr


def test_export_and_export_again(tmp_path):
    db = database(str(tmp_path))
    folder = settings(db)
    code, said = export(db)
    assert code == 0, said
    csvs = os.path.join(folder, "csvs")
    smoothed = pd.read_csv(os.path.join(csvs, "T900_smoothed.csv"))
    assert sorted(smoothed["shortid"].unique()) == [0x101, 0x102]      # the ticked tags
    raw = pd.read_csv(os.path.join(csvs, "T900_raw.csv"))
    assert len(raw) == 1800 and set(raw["note"]) == {"a,b"}            # every tag, every column
    contacts = os.path.join(csvs, "T900_SocialOverlapBouts.csv")
    assert len(pd.read_csv(contacts))
    record = json.load(open(os.path.join(folder, "fnt_config.json")))
    assert record["passes"][-1]["pass"] == "full"
    assert "259" in record["tag_identities"]                           # not ticked, still known

    os.remove(contacts)
    with open(contacts, "w") as f:
        f.write("old\n")
    code, said = export(db)                                            # the default replaces
    assert code == 0, said
    assert "old" not in open(contacts).readline()
    assert open(os.path.join(folder, U.PREVIOUS_DIR, "T900_SocialOverlapBouts.csv")).read() == "old\n"
    assert not [f for f in os.listdir(csvs) if f.endswith(".partial")]


def test_skip_is_refused_when_the_settings_have_changed(tmp_path):
    db = database(str(tmp_path))
    folder = settings(db)
    assert export(db)[0] == 0
    assert export(db, "--if-exists", "skip")[0] == 0                   # the same settings
    cfg = json.load(open(cli.own_config(db)))
    cfg["smoothing_method"], cfg["rolling_window"] = "Rolling Average", 10
    json.dump(U.live_config(json.load(open(cli.own_config(db))), {k: v for k, v in cfg.items() if k != "passes"}),
              open(cli.own_config(db), "w"))                           # changed in the window, not exported
    before = os.path.getmtime(os.path.join(folder, "csvs", "T900_smoothed.csv"))
    code, said = export(db, "--if-exists", "skip")
    assert code == 1 and "other settings" in said and "smoothing_method" in said
    assert os.path.getmtime(os.path.join(folder, "csvs", "T900_smoothed.csv")) == before
    assert export(db)[0] == 0                                          # Overwrite is the way


def test_a_new_folder_is_one_folder_for_every_pass():
    W, D = U.UWBQuickVisualizationWindow, U.ExportConflictDialog
    it = {"path": "x/T1.sqlite", "conflict_choice": D.NEW_FOLDER}
    first = W._job_output_dir(it)
    assert "T1_FNT_analysis_20" in first and W._job_output_dir(it) == first
    assert [W._phase_conflict_choice(None, it, p) for p in ("data", "plots", "animation")] == [D.OVERWRITE] * 3
    assert W._job_output_dir({"path": "x/T1.sqlite", "conflict_choice": D.SKIP}) is None


def test_what_cannot_start_is_said(tmp_path):
    db = database(str(tmp_path))
    code, said = export(db)
    assert code == 2 and "no settings yet" in said and "Traceback" not in said
    code, said = export(str(tmp_path / "none.sqlite"))
    assert code == 2 and "not found" in said


def test_settings_of_another_trial_leave_out_its_animals(tmp_path):
    a, b = database(str(tmp_path), "A"), database(str(tmp_path), "B")
    settings(a, smoothing_method="Rolling Average", rois=[{"name": "nest"}])
    settings(b, selected_tags=[0x103])
    shared = json.load(open(cli.own_config(a)))
    got = cli.settings_for(b, shared)
    assert got["smoothing_method"] == "Rolling Average" and got["selected_tags"] == [0x103]
    assert "rois" not in got


def test_a_database_that_is_not_there_is_not_made(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        U.connect_ro(str(tmp_path / "x.sqlite"))
    assert not list(tmp_path.iterdir())
    assert U._readonly_uri("//server/share/a b.sqlite").startswith("file:////server/share/a%20b.sqlite")


def test_a_stopped_raw_export_leaves_no_file(tmp_path):
    con = U.connect_ro(database(str(tmp_path)))
    out = str(tmp_path / "raw.csv")
    assert U.write_raw_table(con, "uwb", out, chunk=100, keep_going=lambda: False) is None
    assert not os.path.exists(out) and not os.path.exists(out + ".partial")
    con.close()


def test_a_live_save_keeps_the_record_of_the_last_export():
    old = {"smoothing_method": "None", "passes": [{"pass": "full"}], "filter_stats": {"n_raw": 5}}
    new = U.live_config(old, {"smoothing_method": "Rolling Average"})
    assert new["last_export"] == old and new["smoothing_method"] == "Rolling Average"
    again = U.live_config(new, {"smoothing_method": "EWMA"})
    assert again["last_export"] == old
