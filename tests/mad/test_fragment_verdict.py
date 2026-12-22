"""Fragment (F): a real call whose mask covers only part of it.

It counts as accepted, is tagged ``#fragment`` in the .mad, survives a reopen,
and never trains: neither as an example of its own nor, as background, inside
another example's window.
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fnt.usv.usv_detector import fnt_mask_store as MS  # noqa: E402
from fnt.usv.usv_detector import mad_examples as EX  # noqa: E402
from test_call_queue import make, queue_file, selected, settle  # noqa: E402


_SEEN = [None]


@pytest.fixture(autouse=True)
def _keep_the_users_help_setting():
    """MAD's settings are the user's own, so the "seen the help" flag goes back
    to what it was."""
    from test_call_queue import _KEEP
    key, n = "mad/fragment_help_shown", len(_KEEP)
    yield
    if len(_KEEP) > n:
        _KEEP[-1][1]._settings.remove(key)
        if _SEEN[0] is not None:
            _KEEP[-1][1]._settings.setValue(key, _SEEN[0])


def metas(wav):
    return {str(m.get("blob_id")): m
            for m in MS.td_iter_meta(MS.masks_sibling_path(wav))}


def open_queue(rows):
    w, wavs, root = make()
    q = queue_file(root, wavs, rows)
    w._settings.remove(f"mad/call_queue_pos/{os.path.normcase(os.path.abspath(q))}")
    _SEEN[0] = w._settings.value("mad/fragment_help_shown")
    w._settings.setValue("mad/fragment_help_shown", True)
    w.focus_recordings([q])
    settle(w)
    w._auto_advance = True
    return w, wavs


def test_f_accepts_tags_and_moves_on_through_the_queue():
    w, wavs = open_queue([(0, 2, ""), (1, 1, "")])
    w._shortcut_review("fragment")
    settle(w)
    assert selected(w) == ("rec1.wav", "1")
    m = metas(wavs[0])["2"]
    assert MS.example_kind(m) == "label" and MS.is_fragment(m)


def test_a_fragment_is_still_one_after_reopening():
    w, wavs = open_queue([(0, 2, ""), (1, 1, "")])
    w._fragment_current_pred()
    settle(w)
    w._pred_prev()
    settle(w)
    assert selected(w) == ("rec0.wav", "2")
    ann = w.spectrogram.annotations[w.spectrogram._selected_ann_idx]
    assert MS.FRAGMENT_TAG in ann["tags"]
    assert "marked as a fragment" in w._queue_header_html()


def test_accept_on_a_fragment_makes_it_whole_and_f_on_an_accept_the_reverse():
    w, wavs = open_queue([(0, 2, "")])
    w._auto_advance = False
    w._fragment_current_pred()
    w._accept_current_pred()
    assert not MS.is_fragment(metas(wavs[0])["2"])
    w._fragment_current_pred()
    assert MS.is_fragment(metas(wavs[0])["2"])


def test_plain_accept_and_reject_are_not_fragments():
    w, wavs = open_queue([(0, 2, ""), (1, 1, "")])
    w._accept_current_pred()
    settle(w)
    w._reject_current_pred()
    settle(w)
    assert not MS.is_fragment(metas(wavs[0])["2"])
    assert not MS.is_fragment(metas(wavs[1])["1"])


def test_fragment_then_reject_then_accept_is_whole():
    w, wavs = open_queue([(0, 2, "")])
    w._auto_advance = False
    w._fragment_current_pred()
    w._reject_current_pred()
    assert not MS.is_fragment(metas(wavs[0])["2"])
    w._accept_current_pred()
    m = metas(wavs[0])["2"]
    assert MS.example_kind(m) == "label" and not MS.is_fragment(m)


def test_undo_takes_the_fragment_back():
    w, wavs = open_queue([(0, 2, "")])
    w._auto_advance = False
    w._fragment_current_pred()
    w._undo_review_action()
    assert "2" not in metas(wavs[0])


def test_the_help_window_opens_once_by_itself_and_does_not_block():
    w, _ = open_queue([(0, 2, ""), (1, 1, "")])
    w._settings.setValue("mad/fragment_help_shown", False)
    w._fragment_current_pred()
    settle(w)
    dlg = w._fragment_help_dlg
    assert dlg.isVisible() and not dlg.isModal()
    dlg.hide()
    w._fragment_current_pred()
    assert not dlg.isVisible()


def _select(w, *bids):
    w._box_sel_ids = {a["id"] for a in w.spectrogram.annotations
                      if str(a.get("blob_id")) in bids}
    assert len(w._box_sel_indices()) == len(bids)


def test_f_on_several_pieces_marks_them_as_one_call():
    w, wavs = open_queue([(0, 1, ""), (1, 1, "")])
    _select(w, "1", "2")
    w._shortcut_review("fragment")
    settle(w)
    m = metas(wavs[0])
    assert MS.is_fragment(m["1"]) and MS.is_fragment(m["2"]) and "3" not in m
    assert m["1"]["fragment_group"] == m["2"]["fragment_group"] == m["1"]["id"]
    assert selected(w) == ("rec1.wav", "1")               # the queue moves on


def test_after_several_pieces_review_goes_to_the_next_pending_call():
    w, wavs, root = make()
    settle(w)
    w._settings.setValue("mad/fragment_help_shown", True)
    w._auto_advance = True
    _select(w, "1", "2")
    w._shortcut_review("fragment")
    settle(w)
    assert selected(w)[1] == "3"


def test_one_undo_takes_back_every_piece():
    w, wavs = open_queue([(0, 1, "")])
    w._auto_advance = False
    _select(w, "1", "2")
    w._fragment_current_pred()
    w._undo_review_action()
    assert not metas(wavs[0])


def test_accepting_one_piece_as_whole_leaves_the_group():
    w, wavs = open_queue([(0, 1, "")])
    w._auto_advance = False
    _select(w, "1", "2")
    w._fragment_current_pred()
    w._on_annotation_clicked(next(
        i for i, a in enumerate(w.spectrogram.annotations)
        if str(a.get("blob_id")) == "2"))
    w._accept_current_pred()
    m = metas(wavs[0])
    assert not MS.is_fragment(m["2"]) and not m["2"]["fragment_group"]
    assert MS.is_fragment(m["1"])


def _example(eid, t_off, col, tags=(), kind=None):
    H, W = 513, 200
    spec = np.full((H, W), 0.2, np.float32)
    mask = np.zeros((H, W), np.float32)
    mask[250:270, col:col + 20] = 1
    meta = dict(id=eid, source_wav="a.wav", patch_t_off=t_off, patch_f_off=0,
                nperseg=512, noverlap=384, nfft=1024, sample_rate=250000,
                tags=list(tags))
    if kind:
        meta["kind"] = kind
    return dict(meta=meta, spec=spec, mask=mask, neighbors=None)


def _train(monkeypatch, exs):
    monkeypatch.setattr(EX, "iter_examples",
                        lambda d: iter([dict(e) for e in exs]))
    return EX.collect_training_examples("x", placements=1, return_groups=True)


def test_a_fragment_does_not_train_and_its_surroundings_are_not_scored(monkeypatch):
    whole = _example("w", 1000, 30)
    frag = _example("f", 1100, 60, [MS.FRAGMENT_TAG])       # frames 1160-1180
    _, y0, w0, _ = _train(monkeypatch, [whole])
    s, y, wt, g = _train(monkeypatch, [whole, frag])
    assert [e for _, e in g] == ["w"]
    assert (w0 == 1).all() and (wt == 0).any()
    assert y.sum() == 400 and (wt[y > 0] == 1).all()        # its own call trains
    assert (wt[0][:200] == 1).all()                         # far bands still do


def test_a_rejection_beside_a_fragment_keeps_its_own_shape(monkeypatch):
    rej = _example("r", 1000, 30, kind="negative")
    frag = _example("f", 1100, 60, [MS.FRAGMENT_TAG])
    z = EX.fragment_zones([rej, frag])
    assert z[1] is None and z[0].any()
    _, y, wt, g = _train(monkeypatch, [rej, frag])
    assert [e for _, e in g] == ["r"] and y.sum() == 0
    assert 0 < (wt == 0).sum() <= z[0].sum() - 0
