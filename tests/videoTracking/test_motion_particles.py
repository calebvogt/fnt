"""Motion particles on a synthetic fixed-camera clip: no model, moving animals only.

The scene (480 x 360, 15 fps, 12 s): a textured floor; two mice running laps of a circle,
the second 0.6 s behind the first (a chase); a third mouse that never moves; and a block
that is pushed 8 px at 4 s and then stays where it is. The tests check that the runners
are tracked where they are, that the sitting mouse and the pushed block are not animals
on the move, that masks and coordinates come back in full-frame pixels at any working
size, and that the chase is counted once from the command-line runner's files.

Runs under pytest, or directly.
"""
import csv
import os

import cv2
import numpy as np
import pytest

from fnt.videoTracking import motion_particles as mop
from fnt.videoTracking import trail_chase as tc

FPS, N, W, H = 15, 180, 480, 360
BODY, WIDTH = 40, 15
CX, CY, R = 240, 180, 110
STEP = 8.0 * BODY / FPS / R            # radians a frame at 8 body lengths a second
SITTER = (60, 60)
BLOCK = (400, 300)


def runner(i, lag=0):
    """Centre and heading (degrees) of a runner on frame ``i``; ``lag`` frames behind."""
    a = STEP * (i - lag)
    return CX + R * np.cos(a), CY + R * np.sin(a), np.degrees(a) + 90


def draw(i, zoom=1):
    rng = np.random.default_rng(0)
    img = cv2.resize(rng.integers(170, 215, (H // 8, W // 8)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    bx = BLOCK[0] + (8 if i >= 62 else 4 if i >= 60 else 0)
    cv2.rectangle(img, (bx - 8, BLOCK[1] - 8), (bx + 8, BLOCK[1] + 8), 90, -1)
    cv2.ellipse(img, SITTER, (BODY // 2, WIDTH // 2), 30, 0, 360, 35, -1)
    for lag in (0, 9):
        x, y, ang = runner(i, lag)
        cv2.ellipse(img, (int(round(x)), int(round(y))), (BODY // 2, WIDTH // 2), ang, 0, 360, 35, -1)
    if zoom != 1:
        img = cv2.resize(img, (W * zoom, H * zoom), interpolation=cv2.INTER_LINEAR)
    return img


def make_video(path, zoom=1, n=N):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W * zoom, H * zoom))
    for i in range(n):
        w.write(cv2.cvtColor(draw(i, zoom), cv2.COLOR_GRAY2BGR))
    w.release()


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("particles") / "CAM1_clip.avi")
    make_video(path)
    return path


@pytest.fixture(scope="module")
def table(clip):
    T, read = mop.track_window(clip, 0, N, mop.Params(fps=FPS, body_px=BODY))
    assert read == N
    return T


def near(T, i, xy, px=12):
    d = T[T.frame == i]
    return bool(len(d)) and float(np.hypot(d.x - xy[0], d.y - xy[1]).min()) <= px


def test_the_runners_are_tracked_where_they_are(table):
    frames = range(10, N)
    for lag in (0, 9):
        hit = np.mean([near(table, i, runner(i, lag)[:2]) for i in frames])
        assert hit > 0.9, hit
    # Each runner is one long track, not a new one every few frames.
    assert table.groupby("track").size().max() > N // 2


def test_a_sitting_animal_is_not_a_particle(table):
    assert not (np.hypot(table.x - SITTER[0], table.y - SITTER[1]) < 30).any()


def test_a_pushed_object_is_not_a_moving_animal(table):
    at_block = table[np.hypot(table.x - BLOCK[0], table.y - BLOCK[1]) < 30]
    assert at_block.frame.nunique() < FPS                    # seen, if at all, only while it moved
    tracks = tc.prepare(table, BODY, FPS)
    ends = [(R_["x"].mean(), R_["y"].mean()) for R_ in tracks.values()]
    assert all(np.hypot(x - BLOCK[0], y - BLOCK[1]) > 60 for x, y in ends)


def test_excluded_boxes_and_rois_are_not_looked_at(clip):
    P = mop.Params(fps=FPS, body_px=BODY)
    T, _ = mop.track_window(clip, 0, 90, P, exclude=[(0, 0, W, CY)])          # the top half
    assert len(T) and T.y.min() > CY - BODY
    keep = np.zeros((H, W), bool)
    keep[:, :CX] = True                                                         # the left half, as a bool image
    T, _ = mop.track_window(clip, 0, 90, P, roi=keep)
    assert len(T) and T.x.max() < CX + BODY


def test_masks_are_full_frame_and_on_the_animal(clip):
    det = mop.ParticleDetector(mop.Params(fps=FPS, body_px=BODY))
    det.prime(clip, 0)
    cap = cv2.VideoCapture(clip)
    ious = []
    for i in range(40):
        ok, img = cap.read()
        found = det(img)
        if i < 5:
            continue
        truth = np.zeros((H, W), np.uint8)
        x, y, ang = runner(i)
        cv2.ellipse(truth, (int(round(x)), int(round(y))), (BODY // 2, WIDTH // 2), ang, 0, 360, 1, -1)
        truth = truth > 0
        assert all(m.shape == (H, W) and 0 < s <= 1 for m, s in found)
        ious.append(max([np.count_nonzero(m & truth) / np.count_nonzero(m | truth) for m, _ in found] or [0.0]))
    cap.release()
    assert np.median(ious) > 0.6, np.median(ious)


def test_a_close_camera_is_worked_at_a_smaller_size(tmp_path):
    path = str(tmp_path / "CAM2_big.avi")
    make_video(path, zoom=3, n=60)
    P = mop.Params(fps=FPS, body_px=BODY * 3)
    assert P.scale == pytest.approx(mop.WORK_BODY_PX / (BODY * 3))
    T, _ = mop.track_window(path, 0, 60, P)
    hit = np.mean([near(T, i, tuple(3 * v for v in runner(i)[:2]), px=36) for i in range(10, 60)])
    assert hit > 0.9, hit
    assert 0.5 * BODY * 3 < T.major.median() < 2.0 * BODY * 3              # sizes are full-frame pixels too


def test_the_body_length_is_guessed_from_the_video(clip):
    guess = mop.estimate_body_px(clip, 0, 120)
    assert guess is not None and 0.6 * BODY < guess < 1.5 * BODY, guess


def test_the_model_keeps_its_masks_and_gains_the_runners_it_missed(clip):
    sitter = np.zeros((H, W), bool)
    sitter[SITTER[1] - 12:SITTER[1] + 12, SITTER[0] - 20:SITTER[0] + 20] = True
    moving = mop.ParticleDetector(mop.Params(fps=FPS, body_px=BODY))
    moving.prime(clip, 0)
    both = mop.add_moving(lambda frame: [(sitter, 0.9)], moving)      # a model that only ever sees the sitter
    cap = cv2.VideoCapture(clip)
    counts = []
    for i in range(30):
        ok, img = cap.read()
        counts.append(len(both(img)))
    cap.release()
    assert np.median(counts[5:]) == 3


def test_chases_are_counted_from_the_video_and_a_stopped_run_resumes(clip, tmp_path):
    out = str(tmp_path / "out")
    windows = [{"video": clip, "start_s": 0, "dur_s": 12, "night": 1}]
    logs = []
    paths = tc.run(windows, out, body_px=BODY, log=logs.append)
    chases = list(csv.DictReader(open(paths["chases"])))
    assert len(chases) == 1 and chases[0]["night"] == "1"
    assert float(chases[0]["path_bl"]) > 40 and 6 < float(chases[0]["speed_bls"]) < 10
    win = list(csv.DictReader(open(paths["windows"])))
    assert win[0]["chases"] == "1" and float(win[0]["seconds_read"]) == pytest.approx(12, abs=0.2)
    # The follower is the mouse that started 9 frames behind: it trails the leader at frame0.
    rows = list(csv.DictReader(open(chases[0]["tracks_csv"])))
    at = {r["track"]: (float(r["cx"]), float(r["cy"])) for r in rows if r["frame"] == "60"}
    assert np.hypot(*np.subtract(at[chases[0]["follower"]], runner(60, 9)[:2])) < 12
    assert np.hypot(*np.subtract(at[chases[0]["leader"]], runner(60, 0)[:2])) < 12
    # The bouts file opens as a behaviour review session.
    from fnt.videoTracking.behavior_review import load_bouts
    bouts = load_bouts(paths["bouts"])
    assert len(bouts) == 1 and bouts[0]["kind"] == "chase" and os.path.exists(bouts[0]["tracks_csv"])
    n_logs = len(logs)
    tc.run(windows, out, body_px=BODY, log=logs.append)                 # nothing left to do
    assert len(logs) == n_logs and len(list(csv.DictReader(open(paths["chases"])))) == 1


def test_a_long_stretch_is_tracked_in_pieces_without_counting_twice(clip, monkeypatch):
    monkeypatch.setattr(tc, "PIECE_S", 4.0)
    monkeypatch.setattr(tc, "OVERLAP_S", 2.0)
    P = mop.Params(fps=FPS, body_px=BODY)
    rule = tc.Rule(join_s=0.5)
    monkeypatch.setattr(tc, "OPEN", rule)
    found, read = tc.count_window(clip, 0, 12, P)
    assert read == N
    spans = sorted((c["frame0"], c["frame1"]) for c in found)
    assert all(b[0] > a[1] for a, b in zip(spans, spans[1:]))            # none overlap
    assert sum(b - a + 1 for a, b in spans) <= N


def labelled(fg, amin, amax):
    """The patches the plain way: label and measure the whole picture."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(fg, connectivity=8)
    return [(lab[y:y + h, x:x + w] == i, x, y, w, h, a, *cen[i])
            for i, (x, y, w, h, a) in enumerate(st.tolist()) if i and amin <= a <= amax]


@pytest.mark.parametrize("seed", range(40))
def test_patches_are_those_of_the_whole_labelled_picture(seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(40, 140, 2)
    noise = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), rng.uniform(0.6, 4))
    fg = (noise > np.quantile(noise, rng.uniform(0.3, 0.95))).astype(np.uint8)     # specks to mazes, holes, islands in holes
    fg = np.ascontiguousarray(fg)
    want, got = labelled(fg, 5, 2000), mop._patches(fg, 5, 2000)
    assert len(want) == len(got)
    for a, b in zip(want, got):                                                     # in the same order too
        assert np.array_equal(a[0], b[0]) and tuple(a[1:6]) == tuple(b[1:6])
        assert np.float32(a[6]) == np.float32(b[6]) and np.float32(a[7]) == np.float32(b[7])


@pytest.mark.parametrize("n", [1, 2, 44, 45])
def test_the_background_is_the_same_on_the_graphics_card(n, monkeypatch):
    if mop._cuda() is None:
        pytest.skip("no CUDA card here")
    monkeypatch.setattr(mop, "GPU_AT_ONCE", 100_000)                                # in strips, the last one short
    stack = np.random.default_rng(n).integers(0, 256, (n, 90, 120)).astype(np.uint8)
    want = np.median(stack, axis=0).astype(np.uint8)
    assert np.array_equal(mop.median_image(stack, "cuda"), want)
    assert np.array_equal(mop.median_image(stack, "cpu"), want)


def test_a_full_graphics_card_does_not_stop_a_run(monkeypatch):
    class Full:
        @staticmethod
        def from_numpy(a):
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(mop, "_cuda", lambda: Full)
    monkeypatch.setattr(mop, "GPU_FROM", 0)
    monkeypatch.setattr(mop, "DEVICE", "auto")
    stack = np.random.default_rng(0).integers(0, 256, (5, 20, 30)).astype(np.uint8)
    assert np.array_equal(mop.median_image(stack), np.median(stack, axis=0).astype(np.uint8))
    assert mop.DEVICE == "cpu"                                                      # and it does not try again


def test_video_stored_in_grey_is_read_as_grey(tmp_path, clip, monkeypatch):
    path = str(tmp_path / "grey.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), FPS, (W, H), False)
    for i in range(60):
        w.write(draw(i))
    w.release()
    if not mop._is_grey(path):
        pytest.skip("this OpenCV does not write or read grey video as grey")
    assert not mop._is_grey(clip)                                                   # colour video is read as before
    P = mop.Params(fps=FPS, body_px=BODY)
    assert next(mop._frames(path, 0, 1))[1].ndim == 2
    grey, _ = mop.track_window(path, 0, 60, P)
    shapes = []
    same, _ = mop.track_window(path, 0, 60, P, on_frame=lambda fi, img, *a: shapes.append(img.shape))
    assert set(shapes) == {(H, W, 3)}                                               # callers that draw get BGR
    monkeypatch.setattr(mop, "_is_grey", lambda v: False)
    monkeypatch.setattr(mop, "READ_THREADS", 1)
    colour, _ = mop.track_window(path, 0, 60, P)
    assert len(grey) and grey.equals(colour) and same.equals(colour)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
