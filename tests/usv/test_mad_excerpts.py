"""Excerpt sessions (mad_excerpts): stretch picking and the project they make."""
import os
import shutil
import wave

import numpy as np
import pandas as pd
import pytest

from fnt.usv.usv_detector.mad_excerpts import (
    ExcerptPlan, build_session, pick_stretches, prepare_detections)


def _dets():
    rows = []
    for g in ('A', 'B'):
        for r in range(3):
            wav = f'{g}_rec{r}.wav'
            t = 1.0
            for k in range(12):
                # pairs 50 ms apart at the same pitch, then 0.5 s to the next pair
                rows.append(dict(trial=g, wav=wav, start_s=t, duration_ms=20,
                                 f_start_khz=60, f_end_khz=62))
                rows.append(dict(trial=g, wav=wav, start_s=t + 0.07,
                                 duration_ms=20, f_start_khz=63, f_end_khz=65))
                t += 0.6
    return pd.DataFrame(rows)


def test_gaps_and_pitch_step():
    d = prepare_detections(_dets())
    first = d[(d.wav == 'A_rec0.wav')].iloc[0]
    assert first.gap_ms == pytest.approx(50.0)
    assert first.df_khz == pytest.approx(1.0)


def test_pick_is_balanced_in_every_prefix():
    plan = ExcerptPlan(n_random=4, n_gap=4, seed=3)
    s = pick_stretches(_dets(), plan)
    assert len(s) == 16
    first4 = s.head(4)
    assert sorted(zip(first4.group, first4.arm)) == [
        ('A', 'gap'), ('A', 'random'), ('B', 'gap'), ('B', 'random')]
    gap = s[s.arm == 'gap']
    d = prepare_detections(_dets())
    assert (d.loc[gap.anchor, 'gap_ms'].between(10, 300)).all()


def test_pick_is_reproducible():
    plan = ExcerptPlan(n_random=3, n_gap=3, seed=11)
    a, b = pick_stretches(_dets(), plan), pick_stretches(_dets(), plan)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason="needs ffmpeg")
def test_build_session(tmp_path):
    audio = tmp_path / 'audio'
    audio.mkdir()
    sr = 50000
    for g in ('A', 'B'):
        for r in range(3):
            with wave.open(str(audio / f'{g}_rec{r}.wav'), 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes((np.random.default_rng(r).normal(0, 1000, sr * 9))
                              .astype(np.int16).tobytes())
    out = tmp_path / 'session'
    key = build_session(_dets(), str(out), [str(audio)],
                        ExcerptPlan(n_random=2, n_gap=2, window_s=1.0, seed=1),
                        model='M', infer_args=['--no-infer-merge'],
                        log=lambda m: None)
    assert len(key) == 8
    assert key.excerpt.iloc[0] == 's001.wav'   # blind by default
    for r in key.itertuples():
        p = out / 'excerpts' / r.excerpt
        with wave.open(str(p), 'rb') as w:
            assert w.getnframes() == pytest.approx(sr, abs=sr * 0.01)
        assert 0 <= r.start_s <= 8.0
    lines = [l for l in (out / 'session.txt').read_text().splitlines()
             if not l.startswith('#')]
    assert [os.path.basename(l) for l in lines] == list(key.excerpt)
    from fnt.usv.usv_detector.mad_project import MADProjectConfig
    cfg = MADProjectConfig.load(str(out))
    assert len(cfg.audio_files) == 8
    if os.name == 'nt':
        cmd = (out / 'run_inference.cmd').read_text()
        assert '--infer "M"' in cmd and '--no-infer-merge' in cmd
    with pytest.raises(FileExistsError):
        build_session(_dets(), str(out), [str(audio)], ExcerptPlan())
