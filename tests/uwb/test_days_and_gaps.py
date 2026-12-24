"""Rules since 2026-12-24 (DATA_RULES 2): smoothing in reads starts again after a gap, Day is one count for every table and
survives a clock change, a day of 25 hours keeps all its time, and speed after a removed outlier uses the new time step."""
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyQt5")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(__file__))
from fnt.uwb import roi_bouts as RB                                    # noqa: E402
from fnt.uwb import smoothing as S                                     # noqa: E402
from fnt.uwb import uwb_preprocessing_pyqt as U                        # noqa: E402
from fnt.uwb import weather as W                                       # noqa: E402
from fnt.uwb.days import day_numbers                                   # noqa: E402
from fnt.uwb.proximity_detection import detect_proximity_bouts         # noqa: E402
from test_export_end_to_end import export, settings                    # noqa: E402

TZ = "US/Mountain"


def at(s):
    return pd.Timestamp(s, tz=TZ)


@pytest.mark.parametrize("method,window", [(S.SAVGOL_METHOD, 31), (S.EWMA_METHOD, 20), ("Rolling Average", 31),
                                           ("Rolling Median", 31)])
def test_reads_are_not_smoothed_across_a_gap(method, window):
    """Still at x = 0, six hours of silence, still at x = 10: every smoothed read stays where the animal was."""
    t = np.r_[np.arange(200), 21600 + np.arange(200)]
    df = pd.DataFrame({"shortid": 1, "Timestamp": pd.to_datetime(1_790_000_000 + t, unit="s", utc=True),
                       "location_x": np.r_[np.zeros(200), np.full(200, 10.0)], "location_y": 0.0})
    out = S.smooth_xy(df.copy(), method, window, S.SAMPLES)
    np.testing.assert_allclose(out.smoothed_x, df.location_x, atol=1e-9)
    old = S.smooth_xy(df.copy(), method, window, S.SAMPLES, gap_s=None)
    if method != "Rolling Median":
        assert np.abs(old.smoothed_x - df.location_x).max() > 4           # what it used to do
    # each side is smoothed as if it were alone, and the gap of one tag does not cut another
    rng = np.random.default_rng(0)
    df["location_x"] += rng.normal(size=400)
    two = pd.concat([df, df.assign(shortid=2, Timestamp=df.Timestamp.iloc[0] + pd.to_timedelta(np.arange(400), "s"))],
                    ignore_index=True)
    got = S.smooth_xy(two.copy(), method, window, S.SAMPLES).smoothed_x.to_numpy()
    for part in (slice(0, 200), slice(200, 400), slice(400, 800)):
        alone = S.smooth_xy(two.iloc[part].copy(), method, window, S.SAMPLES).smoothed_x.to_numpy()
        np.testing.assert_allclose(got[part], alone)


def test_day_goes_on_over_both_clock_changes():
    for first, want in (("2026-03-06 13:00", 6), ("2026-10-30 13:00", 6)):
        t = pd.Series(pd.date_range(at(first), periods=6, freq=pd.DateOffset(days=1)))
        assert day_numbers(t).tolist() == list(range(1, want + 1))
        rows = [{"SexID": "M1", "ROI": "nest", "bout_start": a, "bout_stop": a + pd.Timedelta(minutes=1),
                 "duration_s": 60.0, "n_reads": 9} for a in t]
        assert [r["Day"] for r in RB.daily_summary(rows)] == list(range(1, want + 1))
        fixes = pd.concat([pd.DataFrame({"shortid": s, "Timestamp": t, "smoothed_x": 0.0, "smoothed_y": 0.0})
                           for s in (1, 2)], ignore_index=True)
        _e, b = detect_proximity_bouts(fixes, threshold=0.5, gap_s=5)
        assert b["Day"].tolist() == list(range(1, want + 1))


@pytest.mark.parametrize("a,b,parts", [
    ("2026-10-31 23:50", "2026-11-01 00:20", [600, 1200]),      # into the 25-hour day: 1,200 s used to be lost
    ("2026-11-01 23:50", "2026-11-02 00:20", [600, 1200]),
    ("2026-10-31 12:00", "2026-11-02 12:00", [43200, 90000, 43200]),
    ("2026-03-07 12:00", "2026-03-09 12:00", [43200, 82800, 43200]),
    ("2026-06-01 23:50", "2026-06-02 00:20", [600, 1200])])
def test_a_visit_over_midnight_keeps_all_its_time(a, b, parts):
    a, b = at(a), at(b)
    got = list(RB.split_by_day(a, b, (b - a).total_seconds()))
    assert [s for _d, s in got] == parts and sum(parts) == (b - a).total_seconds()
    assert [d for d, _s in got][0] == a.normalize() and [d for d, _s in got][-1] == b.normalize()
    naive = list(RB.split_by_day(pd.Timestamp("2026-06-01 23:50"), pd.Timestamp("2026-06-02 00:20"), 1800.0))
    assert [s for _d, s in naive] == [600, 1200]


def test_the_daylight_table_can_count_from_the_first_fix():
    a, b = at("2026-06-05 09:00").value, at("2026-06-08 09:00").value
    assert W.daylight_table(40, -105, TZ, a, b)["Day"].tolist() == [1, 2, 3, 4]
    assert W.daylight_table(40, -105, TZ, a, b, day1=at("2026-06-06 13:00"))["Day"].tolist() == [0, 1, 2, 3]


def test_speed_after_a_removed_outlier_uses_the_new_time_step():
    """A read every 2 s at 0.75 m/s with one ghost: with the old step the good read after it seemed to go 1.5 m/s."""
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = U.UWBQuickVisualizationWindow()
    try:
        t = np.arange(60) * 2.0
        x = 0.75 * t
        y = np.zeros(60)
        y[30] = 40.0
        df = pd.DataFrame({"shortid": 1, "Timestamp": pd.to_datetime(1_790_000_000 + t, unit="s", utc=True),
                           "location_x": x, "location_y": y})
        out = w.apply_filters_to_data(df, collect_stats=False, velocity=True, velocity_thresh=1.0, jump=False, outlier=True,
                                      outlier_window=7, outlier_sigma=5, velocity_min_dt=0.0, adjacency=False)
        assert sorted(set(range(60)) - set(out.index)) == [30]
    finally:
        w.close()
        app.processEvents()


def test_every_table_of_an_export_counts_from_the_first_fix(tmp_path):
    """Two animals from 23:50 on 6 March to 00:20 on 9 March 2026 (clocks change on the 8th). They first meet, and first
    enter the region, on the second date: that is Day 2 in every table, and the 9th is Day 4."""
    t = np.arange(at("2026-03-06 23:50").value // 10**6, at("2026-03-09 00:20").value // 10**6, 4000)
    local = pd.to_datetime(t, unit="ms", utc=True).tz_convert(TZ)
    meet = ((local.strftime("%d %H") == "07 12") | (local.strftime("%d %H") == "08 12") | (local.strftime("%d") == "09"))
    rows = [pd.DataFrame({"shortid": s, "timestamp": t + k, "location_x": np.where(meet, 100.0 + 4 * k, 200.0 + 300 * k),
                          "location_y": 100.0}) for k, s in enumerate((0x101, 0x102))]
    db = str(tmp_path / "T901.sqlite")
    con = sqlite3.connect(db)
    pd.concat(rows).to_sql("uwb", con, index=False)
    con.close()
    box = [[2.0, 2.0], [3.2, 2.0], [3.2, 3.2], [2.0, 3.2]]
    folder = settings(db, export_roi_bouts=True, export_roi_daily=True, rois=[{"name": "nest", "points": box}],
                      velocity_filter=False, jump_filter=False, outlier_filter=False, adjacency_filter=False)
    code, said = export(db)
    assert code == 0, said
    assert "FAILED" not in said
    c = os.path.join(folder, "csvs", "T901_")
    contacts, visits, daily = (pd.read_csv(c + n) for n in ("SocialOverlapBouts.csv", "ROI_bout_occupancy.csv",
                                                            "ROI_DailySummary.csv"))
    assert sorted(set(contacts["Day"])) == [2, 3, 4]
    assert set(contacts["Date"][contacts["Day"] == 4]) == {"2026-03-09"}
    assert sorted(set(visits["Day"])) == [2, 3, 4] and sorted(set(daily["Day"])) == [2, 3, 4]
    record = json.load(open(os.path.join(folder, "fnt_config.json")))
    assert record["data_rules"] == U.DATA_RULES


def test_skip_is_refused_over_an_export_with_the_older_rules(tmp_path):
    old = {"passes": [{"pass": "full"}], "smoothing_method": "None"}
    (tmp_path / "fnt_config.json").write_text(json.dumps(old))
    now = {"smoothing_method": "None", "data_rules": U.DATA_RULES}
    assert U.changed_settings(str(tmp_path), now) == [("data_rules", 1, U.DATA_RULES)]
    (tmp_path / "fnt_config.json").write_text(json.dumps({**old, "data_rules": U.DATA_RULES}))
    assert U.changed_settings(str(tmp_path), now) == []
    # a plots pass over an older data pass does not claim the new rules for its tables
    assert "data_rules" not in U.merge_pass_config(old, now, "plots")
    assert U.merge_pass_config(old, now, "data")["data_rules"] == U.DATA_RULES


def test_chases_count_from_the_first_fix():
    from test_ms_precision import _events_frame
    t = pd.date_range(at("2026-03-06 23:59:50"), periods=30, freq="1s")
    d = pd.concat([pd.DataFrame({"shortid": s, "Timestamp": t, "smoothed_x": 0.0, "smoothed_y": 0.0}) for s in (1, 2)],
                  ignore_index=True)
    ev = _events_frame(d, [1, 2], [{"behavior": "chase", "actor": 0, "target": 1, "start_frame": 15, "stop_frame": 20}], 30)
    assert ev["Day"].tolist() == [2]
