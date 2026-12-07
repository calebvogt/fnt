"""A queued UWB export runs as three passes (data, plots, animation); its
fnt_config.json and message log must describe the whole run, not its last pass.

Before 2026-12-07 every pass rewrote fnt_config.json whole, so a finished
three-pass run recorded contacts, chases and plots as off, no filter_stats, and
the animation pass's run time (2024_LID_MesoUWB trials, 2026-11-05).
"""

import json

import pytest

pytest.importorskip("PyQt5")
from fnt.uwb.uwb_preprocessing_pyqt import (  # noqa: E402
    ALL_PASS_PRODUCTS, PASS_PRODUCTS, merge_pass_config, write_message_log)
from fnt.uwb.uwb_batch_worker import job_phase, window_title  # noqa: E402

STATS = {"n_raw": 1000, "n_kept": 900}


def settings(phase, when, **extra):
    """What get_config_dict returns inside one pass: the captured settings with
    the other passes' products turned off (as _batch_step does)."""
    cfg = {"fnt_version": "1.0", "run_timestamp": when, "smoothing_method": "Savitzky-Golay",
           "export_raw_csv": True, "proximity_detection": True, "export_roi_bouts": True,
           "export_roi_daily": True, "export_behavior_events": True,
           "save_plots": True, "plot_types": {"heatmap": True},
           "save_animation": True, "social_animation": False,
           "filter_stats": None}
    for p, keys in PASS_PRODUCTS.items():
        if p != phase:
            for k in keys:
                cfg[k] = False
    cfg.update(extra)
    return cfg


def full_run():
    data = merge_pass_config(None, settings("data", "2026-11-05 20:00:00", filter_stats=STATS),
                             "data", started="2026-11-05 20:00:00")
    plots = merge_pass_config(json.loads(json.dumps(data)), settings("plots", "2026-11-05 21:00:00"),
                              "plots", started="2026-11-05 21:00:00", reused=True)
    anim = merge_pass_config(json.loads(json.dumps(plots)), settings("animation", "2026-11-05 22:00:00"),
                             "animation", started="2026-11-05 22:00:00", reused=True)
    return data, plots, anim


def test_a_three_pass_run_leaves_one_complete_record():
    _, _, rec = full_run()
    for key in ALL_PASS_PRODUCTS:
        assert rec[key] == (key != "social_animation"), key   # every product the run made is on
    assert rec["filter_stats"] == STATS                        # from the data pass
    assert rec["run_timestamp"] == "2026-11-05 20:00:00"       # when the data were made
    assert [p["pass"] for p in rec["passes"]] == ["data", "plots", "animation"]
    assert rec["passes"][0]["products"] == list(PASS_PRODUCTS["data"])
    assert rec["passes"][1]["products"] == ["save_plots"]
    assert rec["passes"][2]["products"] == ["save_animation"]
    assert rec["passes"][2]["run_timestamp"] == "2026-11-05 22:00:00"


def test_a_pass_takes_its_own_settings():
    data, _, _ = full_run()
    plots = merge_pass_config(data, settings("plots", "t2", plot_types={"heatmap": False}), "plots",
                              started="t2")
    assert plots["plot_types"] == {"heatmap": False}


def test_a_second_save_in_one_pass_makes_one_entry():
    data, plots, _ = full_run()
    again = merge_pass_config(plots, settings("plots", "2026-11-05 21:05:00"), "plots",
                              started="2026-11-05 21:00:00")
    assert [p["pass"] for p in again["passes"]] == ["data", "plots"]
    rerun = merge_pass_config(plots, settings("plots", "2026-11-06 09:00:00"), "plots",
                              started="2026-11-06 09:00:00")
    assert [p["pass"] for p in rerun["passes"]] == ["data", "plots", "plots"]


def test_the_data_pass_starts_a_new_record():
    _, _, old = full_run()
    new = merge_pass_config(old, settings("data", "2026-12-01 10:00:00", filter_stats={"n_kept": 5}),
                            "data", started="2026-12-01 10:00:00")
    assert [p["pass"] for p in new["passes"]] == ["data"]
    assert new["filter_stats"] == {"n_kept": 5}
    assert new["save_plots"] is False                          # not made by this run (yet)


def test_a_data_retry_that_reused_the_csv_keeps_the_filter_stats():
    data, _, _ = full_run()
    retry = merge_pass_config(data, settings("data", "t3"), "data", started="t3", reused=True)
    assert retry["filter_stats"] == STATS
    fresh = merge_pass_config(data, settings("data", "t3"), "data", started="t3")
    assert fresh["filter_stats"] is None


def test_an_ordinary_export_is_one_full_pass():
    cfg = settings("full", "t1", filter_stats=STATS)
    for key in ALL_PASS_PRODUCTS:
        cfg[key] = key != "social_animation"
    rec = merge_pass_config({"old": 1}, cfg, "full", started="t1")
    assert "old" not in rec
    assert rec["passes"] == [{"pass": "full", "run_timestamp": "t1", "started": "t1", "fnt_version": "1.0",
                              "products": [k for k in ALL_PASS_PRODUCTS if k != "social_animation"]}]


def test_a_config_from_before_passes_gets_an_entry():
    legacy = settings("data", "2026-11-05 20:00:00", filter_stats=STATS)   # no 'passes' key
    rec = merge_pass_config(legacy, settings("plots", "t2"), "plots", started="t2")
    assert [p["pass"] for p in rec["passes"]] == ["earlier export", "plots"]
    assert rec["passes"][0]["products"] == list(PASS_PRODUCTS["data"])
    assert rec["proximity_detection"] is True and rec["filter_stats"] == STATS


def test_plots_with_no_record_yet_start_one():
    rec = merge_pass_config(None, settings("plots", "t2"), "plots", started="t2")
    assert [p["pass"] for p in rec["passes"]] == ["plots"]


def test_the_message_log_covers_every_pass(tmp_path):
    log = tmp_path / "T001_messageLog.txt"
    write_message_log(str(log), "smoothed 4 tags", "data", when="20:00")
    write_message_log(str(log), "drew 12 plots", "plots", when="21:00")
    write_message_log(str(log), "rendered 3 videos", "animation", when="22:00")
    text = log.read_text(encoding="utf-8")
    assert text.index("===== data pass, 20:00 =====") < text.index("smoothed 4 tags") \
        < text.index("===== plots pass, 21:00 =====") < text.index("drew 12 plots") \
        < text.index("===== animation pass, 22:00 =====") < text.index("rendered 3 videos")
    write_message_log(str(log), "new run", "data", when="23:00")         # a new run starts the file
    assert log.read_text(encoding="utf-8") == "===== data pass, 23:00 =====\nnew run"


def test_an_ordinary_export_log_has_no_pass_header(tmp_path):
    log = tmp_path / "log.txt"
    write_message_log(str(log), "all done", "full")
    assert log.read_text(encoding="utf-8") == "all done"


def test_the_job_names_its_pass():
    assert job_phase({"phase": "plots", "reuse_smoothed": True}) == "plots"
    # job files from before 'phase' was recorded
    assert job_phase({"config": {"save_animation": True}, "reuse_smoothed": True}) == "animation"
    assert job_phase({"config": {}, "reuse_smoothed": True}) == "plots"
    assert job_phase({"config": {}}) == "data"
    assert window_title({"path": "C:/x/T007.sqlite", "phase": "animation"}) == \
        "UWB export: T007 (animation pass)"
