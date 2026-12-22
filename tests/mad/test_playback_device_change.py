"""Playback after the sound output changed (2026-12-22): PortAudio reads its
device list once, so after headphones were reconnected or a laptop lid was
closed, playing failed until MAD was restarted. A fake sounddevice stands in,
so nothing is played."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

import fnt.usv.mad_pyqt as M  # noqa: E402


class FakeSD:
    def __init__(self, failures=0):
        self.failures, self.calls = failures, []

    def play(self, data, sr):
        self.calls.append("play")
        if self.failures:
            self.failures -= 1
            raise RuntimeError("Error opening OutputStream: Invalid device")

    def stop(self):
        self.calls.append("stop")

    def _terminate(self):
        self.calls.append("terminate")

    def _initialize(self):
        self.calls.append("initialize")


@pytest.fixture
def fake(monkeypatch):
    def use(failures=0, names=("speakers",)):
        sd, it = FakeSD(failures), iter(names)
        monkeypatch.setattr(M, "sd", sd, raising=False)
        monkeypatch.setattr(M, "_default_output_name", lambda: next(it))
        monkeypatch.setattr(M, "_SD_LAST_OUTPUT", [None])
        return sd
    return use


def test_the_same_output_is_left_alone(fake):
    sd = fake(names=("speakers", "speakers"))
    M._sd_play([0.0], 44100)
    M._sd_play([0.0], 44100)
    assert sd.calls == ["play", "play"]


def test_a_new_default_output_is_picked_up(fake):
    sd = fake(names=("headphones", "speakers"))
    M._sd_play([0.0], 44100)
    M._sd_play([0.0], 44100)
    assert sd.calls == ["play", "stop", "terminate", "initialize", "play"]


def test_a_failed_play_resets_and_tries_once_more(fake):
    sd = fake(failures=1)
    M._sd_play([0.0], 44100)
    assert sd.calls == ["play", "stop", "terminate", "initialize", "play"]


def test_a_lasting_failure_is_still_reported(fake):
    fake(failures=2)
    with pytest.raises(RuntimeError):
        M._sd_play([0.0], 44100)
