"""Where a recording's call table lives, and which pixels a label supervises.

A label is a mask of the painted pixels. The user paints calls only; the tool
infers where they have implicitly said "no call here": any time frame holding a
painted pixel counts as reviewed along the whole frequency axis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: The per-wav call table. Named "annotations" because that is what it holds:
#: hand-drawn labels and reviewed decisions sit in it alongside model output,
#: and a file called "predictions" misdescribes most of its rows.
ANNOT_SUFFIX = "_FNT_MAD_annotations.csv"
#: What the same file was called before. Still read, never written for a new
#: recording — see :func:`annotations_csv_sibling_path`.
LEGACY_PRED_SUFFIX = "_FNT_MAD_predictions.csv"


def annotations_csv_sibling_path(wav_path: str) -> str:
    """The per-wav annotations CSV for ``wav_path``.

    New recordings get ``_FNT_MAD_annotations.csv``. A recording that already
    has the old ``_FNT_MAD_predictions.csv`` beside it keeps using that file:
    projects made before the rename hold thousands of them, and silently
    starting a second table next to an existing one would split a recording's
    calls across two files with neither being complete. Renaming on disk is a
    separate, explicit step — not something a path lookup should do.
    """
    stem = Path(wav_path).stem
    current = Path(wav_path).with_name(stem + ANNOT_SUFFIX)
    if current.exists():
        return str(current)
    legacy = Path(wav_path).with_name(stem + LEGACY_PRED_SUFFIX)
    if legacy.exists():
        return str(legacy)
    return str(current)


#: Back-compat alias — the name most call sites still use.
pred_csv_sibling_path = annotations_csv_sibling_path


def committed_columns(mask: np.ndarray) -> np.ndarray:
    """Return a 1-D bool array marking time frames that are inside a
    committed band.

    A column is committed iff at least one positive (value 1) pixel lives
    in it. Contiguous True runs form committed bands. Overlapping blob
    x-ranges are trivially merged by the projection: this is equivalent
    to "find min/max time of each connected blob, merge overlapping
    x-intervals" since every painted pixel contributes.
    """
    return (mask == 1).any(axis=0)


def supervision_weight(mask: np.ndarray) -> np.ndarray:
    """Return a bool weight mask: True where the label has supervision.

    True for positives AND for pixels inside committed columns. False
    elsewhere. Used to zero out the loss outside labeled regions.
    """
    col = committed_columns(mask)
    return np.broadcast_to(col[np.newaxis, :], mask.shape).copy() | (mask == 1)


def positive_target(mask: np.ndarray) -> np.ndarray:
    """Return a float32 binary target: 1.0 where painted, 0.0 elsewhere."""
    return (mask == 1).astype(np.float32)
