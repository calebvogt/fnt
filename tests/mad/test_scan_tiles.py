"""A recording is scanned in windows wider than the training tile
(``MADInferenceConfig.scan_frames``), so fewer calls sit at a window's edge."""
import numpy as np
import pytest

from fnt.usv.usv_detector import mad_inference as MI

CK = {"tile_time_frames": 256}


def cfg(**kw):
    return MI.MADInferenceConfig(model_path="", **kw)


def test_long_recordings_get_the_wide_window_at_the_same_memory():
    t, ov, n = MI.scan_tiles(cfg(), CK, 100_000)
    assert (t, ov, n) == (2048, 0.125, 1)
    assert MI.scan_tiles(cfg(batch_size=16), CK, 100_000)[2] == 2


def test_zero_goes_back_to_the_training_tile():
    assert MI.scan_tiles(cfg(scan_frames=0), CK, 100_000) == (256, 0.25, 8)


@pytest.mark.parametrize("w", [1, 100, 256, 257, 300, 1000, 2047, 2048, 2049])
def test_short_views_are_not_padded_out(w):
    t, ov, n = MI.scan_tiles(cfg(), CK, w)
    assert t % 32 == 0 and 256 <= t <= 2048 and n >= 1 and 0 < ov <= 0.5
    assert t >= min(w, 2048) and t < max(256, w) + 32


def test_a_model_trained_on_wider_tiles_is_never_scanned_narrower():
    assert MI.scan_tiles(cfg(), {"tile_time_frames": 4096}, 100_000)[0] == 4096


@pytest.mark.parametrize("w", [100, 300, 2048, 5000])
def test_every_column_is_scanned_and_in_place(w):
    torch = pytest.importorskip("torch")

    class Echo(torch.nn.Module):             # logit > 0 where the image is bright
        def forward(self, x):
            return (x - 0.5) * 40

    spec = np.zeros((513, w), np.float32)
    spec[100:110, ::7] = 1.0
    t, ov, n = MI.scan_tiles(cfg(), CK, w)
    p = MI.infer_probability_mask(Echo(), spec, 512, t, ov, "cpu", batch_size=n,
                                  out_dtype=np.float32)
    assert p.shape == spec.shape and ((p > 0.5) == (spec > 0.5)).all()
