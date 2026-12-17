"""Excerpt sessions: short stretches of a project's recordings, cut into their
own MAD project for a focused labelling session.

Each stretch is cut from its recording into a plain PCM wav in
``<out>/excerpts/``, registered in a new MAD project at ``<out>``, and listed
in ``session.txt``, the focus list the GUI opens (``mad_pyqt --project <out>
--focus <out>/session.txt``). Labels are painted in MAD as usual and live in
each excerpt's ``_FNT.mad``, so the main project's labels, training set and
test set are never touched. ``session_key.csv`` maps every excerpt back to its
recording and start time; it also records how the stretch was chosen, so keep
it closed while labelling.

Stretches are picked from a detections table (one row per detection: ``wav``,
``start_s``, ``duration_ms`` or ``end_s``, ``f_start_khz``, ``f_end_khz``),
within each group (``--group-col``, e.g. trial), in two arms:

* ``random``: centred near a detection drawn at random, so stretches follow
  where calling happens;
* ``gap``: centred on a gap of ``gap_ms`` between two consecutive detections
  of a recording whose pitch carries on across it (the later one starts
  within ``max_df_khz`` of where the earlier one ended), where a call may have
  been split by the detector.

The two arms are interleaved across groups, so a session stopped part way
through is still balanced.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

NO_WINDOW = ({"creationflags": subprocess.CREATE_NO_WINDOW}
             if os.name == 'nt' else {})

KEY_FILE = 'session_key.csv'
FOCUS_FILE = 'session.txt'
EXCERPT_DIR = 'excerpts'

WHOLE_CALL_GUIDE = """# Whole-call session

The model's detections are on screen. For each excerpt:

- **Accept** detections that are calls, **reject** the ones that are not.
- **A call the model split into pieces** (it faded and came back, and you
  judge it one call): Shift-click the pieces, right-click one, **Edit N
  shapes together**, paint the faint stretch that joins them, Enter. They
  become one accepted call. Pieces that already touch: **Merge N selected
  calls**.
- **A call cut short** (the model stopped where it got faint): right-click,
  **Edit shape**, paint the rest of it, Enter.
- **Missed calls**: paint them (strokes that touch are one call).
- Two voices overlapping are two calls.
- Mark the excerpt **Review complete**, then Next. An excerpt with no calls
  only needs Review complete.

Everything you decide is an ordinary MAD label in the excerpt's .mad, so it
can go into retraining.
"""

@dataclass
class ExcerptPlan:
    """How stretches are picked."""
    group_col: str = 'trial'
    n_random: int = 25            # per group
    n_gap: int = 25               # per group
    window_s: float = 2.0
    gap_ms: Tuple[float, float] = (10.0, 300.0)
    max_df_khz: float = 5.0
    random_jitter_s: float = 0.6  # centre offset from a random detection
    gap_jitter_s: float = 0.3     # centre offset from a gap's middle
    seed: int = 0


def prepare_detections(det: pd.DataFrame) -> pd.DataFrame:
    """Sorted detections with ``end_s`` and the gap and pitch step to the
    next detection of the same recording (``gap_ms``, ``df_khz``)."""
    d = det.copy()
    if 'end_s' not in d.columns:
        d['end_s'] = d['start_s'] + d['duration_ms'] / 1000.0
    d = d.sort_values(['wav', 'start_s']).reset_index(drop=True)
    nxt = d.groupby('wav')[['start_s', 'f_start_khz']].shift(-1)
    d['gap_ms'] = (nxt['start_s'] - d['end_s']) * 1000.0
    d['df_khz'] = (nxt['f_start_khz'] - d['f_end_khz']).abs()
    return d


def pick_stretches(det: pd.DataFrame, plan: ExcerptPlan) -> pd.DataFrame:
    """One row per stretch: group, arm, wav, centre_s, anchor (row of ``det``),
    in session order."""
    d = prepare_detections(det)
    rng = np.random.default_rng(plan.seed)
    lo, hi = plan.gap_ms
    rows = []
    for g, dg in d.groupby(plan.group_col, sort=True):
        gaps = dg[(dg.gap_ms > lo) & (dg.gap_ms <= hi)
                  & (dg.df_khz <= plan.max_df_khz)]
        for arm, pool, n in (('random', dg, plan.n_random),
                             ('gap', gaps, plan.n_gap)):
            n = min(n, len(pool))
            if n == 0:
                continue
            take = pool.loc[rng.choice(pool.index.to_numpy(), n, replace=False)]
            for k, (i, x) in enumerate(take.iterrows()):
                if arm == 'random':
                    c = (x.start_s + x.end_s) / 2 + rng.uniform(
                        -plan.random_jitter_s, plan.random_jitter_s)
                else:
                    c = x.end_s + x.gap_ms / 2000.0 + rng.uniform(
                        -plan.gap_jitter_s, plan.gap_jitter_s)
                rows.append(dict(group=g, arm=arm, wav=x.wav, centre_s=c,
                                 anchor=int(i), k=k))
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    # Round k holds one stretch of each group and arm, shuffled within the
    # round, so any prefix of the session is balanced.
    s['r'] = rng.random(len(s))
    s = s.sort_values(['k', 'r']).drop(columns=['k', 'r']).reset_index(drop=True)
    return s


def index_audio(roots: Iterable[str], names: Iterable[str]) -> Dict[str, str]:
    """Full path of every wanted wav filename found under ``roots``."""
    want = {n.lower() for n in names}
    found: Dict[str, str] = {}
    for root in roots:
        for dp, _, fs in os.walk(root):
            for f in fs:
                fl = f.lower()
                if fl in want and fl not in found:
                    found[fl] = os.path.join(dp, f)
    return found


def _wav_seconds(path: str) -> float:
    with wave.open(path, 'rb') as w:
        return w.getnframes() / float(w.getframerate())


def cut_excerpt(src: str, t0: float, dur: float, dst: str,
                ffmpeg: Optional[str] = None) -> float:
    """Cut ``dur`` s from ``src`` starting at ``t0`` into a 16-bit PCM wav at
    the source rate. ffmpeg decodes anything MAD reads (Avisoft's DVI ADPCM
    included). Near a recording's end the start moves back so the excerpt
    keeps its length. Returns the start actually used."""
    exe = ffmpeg or shutil.which('ffmpeg') or 'ffmpeg'

    def run(start):
        r = subprocess.run([exe, '-v', 'error', '-y', '-ss', f'{start:.4f}',
                            '-t', f'{dur:.4f}', '-i', src, '-c:a', 'pcm_s16le',
                            dst], capture_output=True, text=True, **NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {src}: {r.stderr[-300:]}")
    t0 = max(0.0, t0)
    run(t0)
    got = _wav_seconds(dst)
    if got < dur - 0.005:
        t0 = max(0.0, t0 - (dur - got) - 0.01)
        run(t0)
    return t0


def excerpt_name(wav: str, start_s: float, idx: int, blind: bool = True) -> str:
    """``s001.wav`` when ``blind`` (the default: nothing in the name tells the
    labeller where the stretch came from); otherwise
    ``s001_<recording>_x0123.456s.wav``. The session position comes first, so
    a folder listing is in session order."""
    if blind:
        return f"s{idx:03d}.wav"
    base = os.path.splitext(os.path.basename(wav))[0]
    return f"s{idx:03d}_{base}_x{start_s:08.3f}s.wav"


def build_session(det: pd.DataFrame, out_dir: str, audio_roots: Sequence[str],
                  plan: ExcerptPlan, template_project: Optional[str] = None,
                  guide: str = WHOLE_CALL_GUIDE, title: str = 'Excerpt session',
                  ffmpeg: Optional[str] = None, python_exe: Optional[str] = None,
                  blind: bool = True, model: Optional[str] = None,
                  infer_args: Sequence[str] = (), log=print) -> pd.DataFrame:
    """Pick stretches, cut them, and write the MAD project at ``out_dir``
    (config, ``excerpts/``, ``session.txt``, ``session_key.csv``,
    ``LABELING_GUIDE.md`` and ``open_session.cmd``). With ``model``, also
    ``run_inference.cmd``, which runs that model over the excerpts in MAD's
    inference window (with ``infer_args``, e.g. the production run's
    threshold and merge settings) so the session opens with predictions to
    accept or reject. Returns the key."""
    from .mad_project import MADProjectConfig, create_mad_project
    from .mad_registry import RegisteredFile

    if os.path.exists(os.path.join(out_dir, KEY_FILE)):
        raise FileExistsError(f"{out_dir} already holds a session; "
                              "choose a new folder")
    d = prepare_detections(det)
    stretches = pick_stretches(det, plan)
    if stretches.empty:
        raise ValueError("no stretches could be picked")
    paths = index_audio(audio_roots, stretches.wav.unique())
    missing = sorted(set(stretches.wav.str.lower()) - set(paths))
    if missing:
        raise FileNotFoundError(f"{len(missing)} recording(s) not found under "
                                f"{list(audio_roots)}, e.g. {missing[:3]}")
    ex_dir = os.path.join(out_dir, EXCERPT_DIR)
    os.makedirs(ex_dir, exist_ok=True)
    rows = []
    for i, s in enumerate(stretches.itertuples(), start=1):
        src = paths[s.wav.lower()]
        t0 = s.centre_s - plan.window_s / 2
        tmp = os.path.join(ex_dir, f'_cut_{i:03d}.wav')
        t0 = cut_excerpt(src, t0, plan.window_s, tmp, ffmpeg)
        name = excerpt_name(s.wav, t0, i, blind)
        os.replace(tmp, os.path.join(ex_dir, name))
        a = d.loc[s.anchor]
        rows.append(dict(excerpt=name, position=i, group=s.group, arm=s.arm,
                         recording=s.wav, source_path=src, start_s=round(t0, 6),
                         excerpt_s=plan.window_s, anchor_start_s=a.start_s,
                         anchor_end_s=a.end_s, anchor_gap_ms=a.gap_ms))
        if i % 25 == 0:
            log(f"cut {i}/{len(stretches)}")
    key = pd.DataFrame(rows)

    cfg = (MADProjectConfig.load(template_project) if template_project
           else MADProjectConfig())
    # Display and grid settings come from the template; nothing else does.
    cfg.source_folders, cfg.audio_files, cfg.models = [], [], []
    cfg.sample_history, cfg.tags, cfg.last_opened_file = [], [], None
    cfg = create_mad_project(out_dir, cfg, source_folders=[ex_dir])
    cfg.set_audio_entries([RegisteredFile.from_path(os.path.join(ex_dir, n))
                           for n in key.excerpt])
    cfg.save()

    key.to_csv(os.path.join(out_dir, KEY_FILE), index=False)
    with open(os.path.join(out_dir, FOCUS_FILE), 'w', encoding='utf-8') as f:
        f.write(f"# {title}\n")
        f.writelines(os.path.join(ex_dir, n) + "\n" for n in key.excerpt)
    with open(os.path.join(out_dir, 'LABELING_GUIDE.md'), 'w',
              encoding='utf-8') as f:
        f.write(guide)
    with open(os.path.join(out_dir, 'session_plan.json'), 'w',
              encoding='utf-8') as f:
        p = dict(vars(plan))
        p['gap_ms'] = list(plan.gap_ms)
        json.dump(dict(plan=p, n=len(key), blind=blind, model=model,
                       infer_args=list(infer_args), template=template_project,
                       audio_roots=list(audio_roots)), f, indent=2)
    if os.name == 'nt':
        py = python_exe or 'pythonw'
        with open(os.path.join(out_dir, 'open_session.cmd'), 'w') as f:
            f.write("@echo off\n"
                    f'start "" "{py}" -m fnt.usv.mad_pyqt --project "{out_dir}"'
                    f' --focus "{os.path.join(out_dir, FOCUS_FILE)}"\n')
        if model:
            extra = ' '.join(infer_args)
            with open(os.path.join(out_dir, 'run_inference.cmd'), 'w') as f:
                f.write("@echo off\n"
                        f'start "" "{py}" -m fnt.usv.mad_pyqt --project '
                        f'"{out_dir}" --infer "{model}" --inference-window-only'
                        f' {extra}\n')
    log(f"{len(key)} excerpts in {ex_dir}")
    return key


def map_to_source(key: pd.DataFrame, excerpt: str, t: float) -> Tuple[str, float]:
    """(recording, time in the recording) of time ``t`` in an excerpt."""
    r = key.loc[key.excerpt == excerpt].iloc[0]
    return r.recording, float(r.start_s) + t
