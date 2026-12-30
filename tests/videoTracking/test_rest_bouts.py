"""Rest from masks (rest_bouts), on drawn animals whose rest is known."""
import sys
from pathlib import Path

import cv2
import numpy as np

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
