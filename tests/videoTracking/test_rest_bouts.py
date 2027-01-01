"""Rest from masks (rest_bouts), on drawn animals whose rest is known."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fnt.videoTracking import rest_bouts as R  # noqa: E402


def vole(x, y, a=44, b=24, angle=0, shape=(300, 500)):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(round(x)), int(round(y))), (a, b), angle, 0, 360, 1, -1)
    return m > 0


def test_a_sleeper_rests_and_a_walker_does_not():
    rng = np.random.default_rng(0)
    frames = [(s, [vole(60 + (rng.random() < .2), 60), vole(200 + 80 * np.sin(s / 3), 200)]) for s in range(200)]
    T = R.mark_still(R.group_seconds(frames, 10))
    assert T.group.nunique() == 2
    B = R.bouts(T)
    assert list(B.kind) == ["rest"]
    assert B.seconds[0] >= 190 and abs(B.x[0] - 60 * R.SCALE) < 4 and B.masks[0] == 1


def test_a_stir_does_not_end_rest_but_leaving_does():
    x = np.full(300, 60.)
    x[100:102] = 80                                  # a two-second stir, and back
    x[200:] = 60 + 20 * np.arange(100) % 400          # off it goes
    T = R.mark_still(R.group_seconds([(s, [vole(v, 60)]) for s, v in enumerate(x)], 10))
    B = R.bouts(T)
    r = B[B.kind == "rest"]
    assert len(r) == 1 and 190 <= r.seconds.iloc[0] <= 210


def test_a_pile_is_one_group_and_curled_is_round():
    T = R.group_seconds([(s, [vole(100, 100, 32, 31), vole(158, 100, 32, 31)]) for s in range(5)], 10)
    assert T.group.nunique() == 1 and (T.masks == 2).all()
    curled = R.group_seconds([(0, [vole(100, 100, 32, 30)])], 10).roundness[0]
    stretched = R.group_seconds([(0, [vole(100, 100, 60, 18)])], 10).roundness[0]
    assert curled > .9 and stretched < .4


def test_short_stillness_is_quiet_not_rest():
    x = np.concatenate([60 + 20 * np.arange(20) % 380, np.full(25, 200.), 60 + 20 * np.arange(20) % 380])
    B = R.bouts(R.mark_still(R.group_seconds([(s, [vole(v, 60)]) for s, v in enumerate(x)], 10)))
    assert list(B.kind) == ["quiet"]


def test_rest_goes_to_the_animals_in_the_box():
    n = 300
    place = np.array([[1] * n, [1] * 150 + [0] * 150, [2] * n])
    margin = np.full((3, n), 99.)
    margin[1, :100] = 0                               # unsure of the second animal at first
    state = {1: np.r_[np.ones(200, int), np.zeros(50, int), np.full(50, -1)], 2: np.zeros(n, int)}
    B, tot = R.animal_bouts(place, margin, state, ["A", "B", "C"])
    assert list(B.animal) == ["A", "B"] and list(B.seconds) == [200, 150]
    assert list(B.sure_s) == [200, 50]
    t = tot.set_index("animal")
    assert abs(t.share_at_rest["A"] - 200 / 250) < 1e-3 and t.share_at_rest["C"] == 0
    assert abs(t.hours_rest_possible["B"] * 3600 - 100) < 1


def test_a_folder_without_a_track_is_named_and_left_out(tmp_path, monkeypatch):
    for n in ("a", "b", "c"):
        (tmp_path / f"{n}_MaskTracker").mkdir()
    (tmp_path / "b_MaskTracker" / "b_tracks.h5").write_bytes(b"")          # a killed run's

    def rest(d, still):
        if d.endswith("c_MaskTracker"):
            pd.DataFrame({"kind": ["rest"], "seconds": [60]}).to_csv(Path(d) / "rest_bouts.csv", index=False)
            return {"rest_bouts": str(Path(d) / "rest_bouts.csv")}
        return real(d, still)
    real = R.video_rest
    monkeypatch.setattr(R, "video_rest", rest)
    said = []
    out = R.run([str(tmp_path)], log=said.append)
    assert out["folders"].startswith("1,") and out["left out"].startswith("2 ")
    assert sum("left out" in s for s in said) == 2
    with pytest.raises(OSError):
        R.run([str(tmp_path / "a_MaskTracker")], log=said.append)           # asked for by name: an error


def test_masks_read_as_patches_are_the_same(tmp_path):
    from fnt.videoTracking.track_store import TrackMaskReader, TrackMaskWriter
    rng = np.random.default_rng(1)
    H, W = 61, 83
    given = []
    path = str(tmp_path / "v_tracks.h5")
    with TrackMaskWriter(path, fps=30, frame_count=60, width=W, height=H) as w:
        for f in range(60):
            m = np.zeros((H, W), bool)
            if f == 0:
                m[:] = True                           # the whole picture, a corner, two far pieces, nothing
            elif f == 1:
                m[H - 1, W - 1] = True
            elif f == 2:
                m[0, 0] = m[H - 1, W - 1] = True
            elif f > 3:
                y, x = rng.integers(0, H - 9), rng.integers(0, W - 9)
                m[y:y + 9, x:x + 9] = rng.random((9, 9)) < .5
            given.append(m)
            w.add_frame(f, {1: dict(mask=m, score=.9, bbox=[0, 0, 1, 1], centroid=(0, 0), area=int(m.sum()))})
    with TrackMaskReader(path) as r:
        for i, m in enumerate(given):
            got = np.zeros((H, W), bool)
            p = r.mask_patch(i)
            assert (p is None) == (not m.any())
            if p is not None:
                q, x, y = p
                got[y:y + q.shape[0], x:x + q.shape[1]] = q
            assert np.array_equal(got, m) and np.array_equal(r.mask_for_row(i), m)
    pictures = [(s, [vole(60 + 3 * s, 60), vole(300 - 2 * s, 200)]) for s in range(60)]
    pieces = [(s, [(m[20:, 5:], 5, 20) for m in ms]) for s, ms in pictures]
    pd.testing.assert_frame_equal(R.group_seconds(pictures, 10), R.group_seconds(pieces, 10))


def test_tables_made_since_the_track_can_be_kept(tmp_path, monkeypatch):
    import os
    d = tmp_path / "a_MaskTracker"
    d.mkdir()
    made = []

    def rest(folder, still):
        made.append(folder)
        for k in ("rest_seconds", "rest_bouts"):
            pd.DataFrame({"kind": ["rest"], "seconds": [60]}).to_csv(Path(folder) / f"{k}.csv", index=False)
        return {k: str(Path(folder) / f"{k}.csv") for k in ("rest_seconds", "rest_bouts")}
    monkeypatch.setattr(R, "video_rest", rest)
    (d / "a_tracks.h5").write_bytes(b"x")
    for n, reuse in ((1, True), (1, True), (2, False)):
        R.run([str(d)], log=lambda s: None, reuse=reuse)
        assert len(made) == n
    late = os.path.getmtime(d / "rest_bouts.csv") + 10
    os.utime(d / "a_tracks.h5", (late, late))                             # tracked again since
    R.run([str(d)], log=lambda s: None, reuse=True)
    assert len(made) == 3
