"""Behaviour review window: decisions per key, saved after every press, resumable; actor and
recipient roles with both animals' labels; masks drawn from a track store; bouts split into
segments with their own labels.

A synthetic video (two dark discs), tracks CSV and track store stand in for a real
session. Runs under pytest, or directly.
"""
import csv
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtCore import QEvent, Qt  # noqa: E402
from PyQt5.QtGui import QKeyEvent  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from fnt.videoTracking import behavior_review as br  # noqa: E402

app = QApplication.instance() or QApplication([])
br.BACKGROUND = False          # frames load in line here; one test checks the threaded path
W, H = 320, 240


def positions(i):
    """Track 1 moves right along y = 100; track 2 follows 40 px behind on y = 140."""
    return {1: (60 + 2 * i, 100), 2: (20 + 2 * i, 140)}


def make_session(tmp, n_bouts=4, with_store=False, other="", segments=""):
    video = os.path.join(tmp, "clip.avi")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
    for i in range(90):
        img = np.full((H, W, 3), 200, np.uint8)
        for (x, y) in positions(i).values():
            cv2.circle(img, (x, y), 12, (20, 20, 20), -1)
        w.write(img)
    w.release()
    tracks = os.path.join(tmp, "tracks.csv")
    with open(tracks, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "track", "cx", "cy", "nose_x", "nose_y", "tb_x", "tb_y"])
        for i in range(90):
            for k, (x, y) in positions(i).items():
                wr.writerow([i, k, x, y, x + 12, y, x - 12, y])
    store = ""
    if with_store:
        from fnt.videoTracking.track_store import TrackMaskWriter
        store = os.path.join(tmp, "tracks.h5")
        tw = TrackMaskWriter(store, video_path=video, fps=15, frame_count=90, width=W, height=H)
        for i in range(90):
            matched = {}
            for k, (x, y) in positions(i).items():
                m = np.zeros((H, W), np.uint8)
                cv2.ellipse(m, (x, y), (14, 8), 0, 0, 360, 1, -1)
                matched[k] = {"mask": m.astype(bool), "bbox": [x - 14, y - 8, x + 14, y + 8],
                              "centroid": (x, y), "score": 0.9, "area": int(m.sum())}
            tw.add_frame(i, matched)
        tw.close()
    bouts = os.path.join(tmp, "bouts.csv")
    kinds = ["nose_nose", "chase", "immobile", "head_only"]
    with open(bouts, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["video", "frame0", "frame1", "kind", "focal", "other", "tracks_csv", "tracks_h5",
                     "segments"])
        for k in range(n_bouts):
            wr.writerow([video, 10 + 15 * k, 20 + 15 * k, kinds[k % 4], 1, other, tracks, store,
                         segments if k == 0 else ""])
    return bouts


def press(win, key):
    win.keyPressEvent(QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))


def read_review(bouts):
    """Bout id -> its first segment row (segments: read_segments)."""
    return {k: v[0] for k, v in br.load_review(br.review_path(bouts)).items()}


def read_segments(bouts):
    return br.load_review(br.review_path(bouts))


def test_keys_record_decisions_and_save_each_time():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp)
        win = br.BehaviorReviewWindow(bouts)
        assert win._frames, "frames of the first bout were not read"
        press(win, Qt.Key_A)                       # bout 0 accepted as proposed
        assert read_review(bouts)["0"]["label"] == "facial investigation"
        press(win, Qt.Key_7)                       # bout 1 (chase) relabelled: key 7 = 7th behaviour
        press(win, Qt.Key_R)                       # bout 2 rejected
        press(win, Qt.Key_F)                       # bout 3: right behaviour, head/tail swapped
        r = read_review(bouts)
        assert r["1"]["decision"] == "relabel" and r["1"]["label"] == br.ETHOGRAM[6]
        assert r["2"]["decision"] == "reject" and r["2"]["label"] == ""
        assert r["3"]["decision"] == "accept" and r["3"]["flipped"] == "1"
        assert win.lbl_progress.text() == "4 of 4 reviewed"
        win.close()


def test_z_takes_back_the_last_decision():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp)
        win = br.BehaviorReviewWindow(bouts)
        press(win, Qt.Key_A)
        press(win, Qt.Key_R)
        assert len(read_review(bouts)) == 2 and win.idx == 2
        press(win, Qt.Key_Z)
        assert len(read_review(bouts)) == 1 and win.idx == 1
        press(win, Qt.Key_Z)
        press(win, Qt.Key_Z)                      # nothing left: nothing happens
        assert not read_review(bouts) and win.idx == 0
        win.close()


def test_a_reopened_session_resumes_at_the_first_unreviewed_bout():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp)
        win = br.BehaviorReviewWindow(bouts)
        press(win, Qt.Key_A)
        press(win, Qt.Key_S)
        win.close()
        again = br.BehaviorReviewWindow(bouts)
        assert again.idx == 2
        assert again.table.item(0, 3).text() == "✓"
        assert again.table.item(1, 3).text() == "skipped"
        again.close()


def test_both_animals_get_their_side_of_a_social_behaviour():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp, n_bouts=3, other=2)
        win = br.BehaviorReviewWindow(bouts)
        press(win, Qt.Key_A)                       # nose-nose: mutual
        press(win, Qt.Key_W)                       # chase, but track 2 is the chaser
        press(win, Qt.Key_A)
        press(win, Qt.Key_7)                       # relabel bout 2: anogenital investigation
        r = read_review(bouts)
        assert (r["0"]["actor"], r["0"]["recipient"]) == ("1", "2")
        assert r["0"]["recipient_label"] == "facial investigation"      # mutual
        assert (r["1"]["actor"], r["1"]["recipient"]) == ("2", "1")
        assert r["1"]["actor_label"] == "chase" and r["1"]["recipient_label"] == "flees"
        assert r["2"]["actor_label"] == "anogenital investigation"
        assert r["2"]["recipient_label"] == "receives anogenital investigation"
        win.close()


def test_a_solo_behaviour_has_no_recipient_label():
    assert br.recipient_label("self-groom", "2") == ""
    assert br.recipient_label("chase", "") == ""


def test_masks_are_drawn_in_role_colours():
    with tempfile.TemporaryDirectory() as tmp:
        plain = br.BehaviorReviewWindow(make_session(tmp, n_bouts=1, other=2))
        f_plain = plain._frames[8].astype(int)
        plain.close()
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(make_session(tmp, n_bouts=1, other=2, with_store=True))
        f_mask = win._frames[8].astype(int)
        win.close()
    diff = np.abs(f_mask - f_plain).sum(-1)
    assert (diff > 30).mean() > 0.005, "no mask overlay drawn"
    # The actor is tinted orange (red channel up relative to blue) somewhere.
    tinted = (f_mask[..., 2] - f_mask[..., 0]) > 40
    assert tinted.any()


def goto(win, frame):
    win._pos = win._frame_ids.index(frame)


def test_a_bout_splits_into_labelled_segments():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp, n_bouts=2, other=2)
        win = br.BehaviorReviewWindow(bouts)
        goto(win, 15)
        press(win, Qt.Key_X)                       # split bout 0 (frames 10-20) at 15
        press(win, Qt.Key_7)                       # 15-20: anogenital; stays on the bout
        assert win.idx == 0 and len(win.segments) == 2
        goto(win, 12)
        press(win, Qt.Key_6)                       # 10-14: facial
        press(win, Qt.Key_A)
        segs = read_segments(bouts)["0"]
        assert [(int(r["frame0"]), int(r["frame1"]), r["actor_label"], r["recipient_label"]) for r in segs] == [
            (10, 14, "facial investigation", "facial investigation"),
            (15, 20, "anogenital investigation", "receives anogenital investigation")]
        assert win.idx == 1
        win.close()
        again = br.BehaviorReviewWindow(bouts)     # reopened on bout 0, its segments are back
        again.show_bout(0)
        assert [(s["start"], s["label"]) for s in again.segments] == [
            (10, "facial investigation"), (15, "anogenital investigation")]
        again.close()


def test_merge_joins_a_segment_to_the_one_before():
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(make_session(tmp, n_bouts=1, other=2))
        goto(win, 13); press(win, Qt.Key_X)
        goto(win, 17); press(win, Qt.Key_X)
        assert [s["start"] for s in win.segments] == [10, 13, 17]
        press(win, Qt.Key_M)                       # playhead in 17-20: joins 13-16
        assert [(s["start"], s["end"]) for s in win.segments] == [(10, 12), (13, 20)]
        win.close()


def test_bouts_the_rules_split_open_pre_split():
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(make_session(tmp, n_bouts=1, other=2,
                                                   segments="10:nose_nose;16:anogenital"))
        assert [(s["start"], s["end"], s["label"]) for s in win.segments] == [
            (10, 15, "facial investigation"), (16, 20, "anogenital investigation")]
        assert "facial investigation → anogenital investigation" in win.table.item(0, 1).text()
        win.close()


def test_the_extra_keys_label_too():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp, n_bouts=4, other=2)
        win = br.BehaviorReviewWindow(bouts)
        for key in (Qt.Key_Minus, Qt.Key_Equal, Qt.Key_H, Qt.Key_O):
            press(win, key)
        r = read_review(bouts)
        assert [r[str(i)]["label"] for i in range(4)] == ["fight / tumble", "social contact", "huddle", "other"]
        assert r["2"]["recipient_label"] == "huddle"                   # mutual
        win.close()


def test_frames_load_in_the_background():
    br.BACKGROUND = True
    try:
        with tempfile.TemporaryDirectory() as tmp:
            win = br.BehaviorReviewWindow(make_session(tmp, n_bouts=1))
            win.wait_loaded()
            assert not win._loading and len(win._frames) == 11 + 2 * 8
            win.close()
    finally:
        br.BACKGROUND = False


def test_long_bouts_are_shown_every_kth_frame():
    old = br.MAX_FRAMES
    br.MAX_FRAMES = 10
    try:
        with tempfile.TemporaryDirectory() as tmp:
            win = br.BehaviorReviewWindow(make_session(tmp, n_bouts=1))
            assert win._step_k == 3 and len(win._frames) == 9          # 27 frames, every 3rd
            assert "real time, 1 frame in 3" in win.lbl_info.text()
            assert win._timer.interval() == int(3000 / win._fps)       # each one three times as long: a sped-up follow looks like a chase
            win.close()
    finally:
        br.MAX_FRAMES = old


def test_down_plays_slower_and_the_picture_says_so():
    from PyQt5.QtTest import QTest
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(make_session(tmp, n_bouts=2))
        real = win._timer.interval()
        win._playing = False
        win._tick()
        plain = win.view.pixmap().toImage()
        QTest.keyClick(win, br.Qt.Key_Up)                                 # never faster than real time
        assert win.slow == 1 and win._timer.interval() == real and not win.btn_faster.isEnabled()
        at = win._pos
        QTest.keyClick(win, br.Qt.Key_Down)
        assert win._timer.interval() == int(2000 / win._fps) and win._pos == at and not win._playing
        assert win.view.pixmap().toImage() != plain                       # "1/2 SPEED"
        for _ in range(5):
            QTest.keyClick(win, br.Qt.Key_Down)
        assert win.slow == 8 and not win.btn_slower.isEnabled()
        QTest.keyClick(win, br.Qt.Key_A)
        assert win.idx == 1 and win.slow == 8 and win._timer.interval() == int(8000 / win._fps)      # it stays for the next bout
        for _ in range(3):
            win.btn_faster.click()
        assert win.slow == 1 and win._timer.interval() == real
        win.close()


def test_clicking_the_timeline_seeks():
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(make_session(tmp, n_bouts=1))
        win.seek(0.0)
        assert win._frame_ids[win._pos] == 2 and not win._playing    # bout 10-20, 8 frames of padding
        win.seek(1.0)
        assert win._frame_ids[win._pos] == 28
        win.close()


def test_the_view_follows_the_animals():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp, n_bouts=1)
        win = br.BehaviorReviewWindow(bouts)
        # 0.5 s (8 frames at 15 fps) of context either side of an 11-frame bout.
        assert len(win._frames) == 11 + 2 * 8
        assert sum(10 <= f <= 20 for f in win._frame_ids) == 11
        win.close()


def test_bouts_need_the_core_columns():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "bad.csv")
        with open(p, "w", newline="") as fh:
            csv.writer(fh).writerows([["video", "frame0", "kind"], ["v.mp4", "1", "chase"]])
        with pytest.raises(ValueError):
            br.load_bouts(p)


def test_labels_sit_on_a_see_through_plate():
    img = np.full((120, 300, 3), 200, np.uint8)
    br.draw_tag(img, "chase", (150, 60), (0, 159, 230))
    plate = img[44, 124]                                   # inside the plate, beside the letters
    assert 60 < plate[0] < 200, "the plate darkens the frame but what is behind it still shows"


def test_save_clip_writes_the_bout_as_shown():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp, other="2")
        win = br.BehaviorReviewWindow(bouts)
        press(win, Qt.Key_C)
        path = win.clip_path()
        assert os.path.exists(path) and os.path.dirname(path) == os.path.join(tmp, "clips")
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert n == len(win._frames)
        assert "Saved" in win.clip_note.text()
        win.close()



def test_needs_review_flags_a_bout_and_moves_on():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp)
        win = br.BehaviorReviewWindow(bouts)
        press(win, Qt.Key_V)
        r = read_review(bouts)
        assert r["0"]["decision"] == "flag" and r["0"]["label"] == ""
        assert win.table.item(0, 3).text().startswith("\u2691") and win.idx == 1
        win.close()


def test_a_speed_trace_sits_under_the_clip_when_tracks_have_speeds():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp, other="2")
        win = br.BehaviorReviewWindow(bouts)
        plain = win._compose(0).shape[0]
        tracks = os.path.join(tmp, "tracks.csv")
        with open(tracks) as fh:
            rows = list(csv.reader(fh))
        with open(tracks, "w", newline="") as fh:
            csv.writer(fh).writerows([rows[0] + ["speed"]] + [r + [6.0 if r[1] == "1" else 2.0] for r in rows[1:]])
        win2 = br.BehaviorReviewWindow(bouts)
        assert win2._compose(0).shape[0] == plain, "off until asked for"
        press(win2, Qt.Key_T)
        assert win2._compose(0).shape[0] == plain + br.SPEED_BAR
        assert len(win2._speeds(win2.bouts[0])[0]) == 2
        win.close()
        win2.close()



def test_a_bout_of_several_pairs_marks_the_pair_under_way():
    with tempfile.TemporaryDirectory() as tmp:
        bouts = make_session(tmp, n_bouts=1, other="2")
        with open(bouts) as fh:
            rows = list(csv.reader(fh))
        rows[0].append("pairs")
        rows[1].append("2>1@10-14;4>3@16-20")              # tracks 3 and 4 take over half way
        with open(bouts, "w", newline="") as fh:
            csv.writer(fh).writerows(rows)
        win = br.BehaviorReviewWindow(bouts)
        assert win._marked(11) == ("1", "2") or tuple(int(x) for x in win._marked(11)) == (1, 2)
        assert tuple(int(x) for x in win._marked(19)) == (3, 4)
        assert win._role_at(3, 19) == "actor" and win._role_at(4, 19) == "recipient" and win._role_at(1, 19) == "other"
        win.close()


def test_paths_beside_the_list_are_found_wherever_the_folder_is(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as elsewhere:
        bouts = make_session(tmp)
        with open(bouts, newline="") as fh:
            text = fh.read().replace(tmp + os.sep, "")
        with open(bouts, "w", newline="") as fh:
            fh.write(text)
        monkeypatch.chdir(elsewhere)
        rows = br.load_bouts(bouts)
        assert rows[0]["video"] == os.path.join(tmp, "clip.avi") and os.path.exists(rows[0]["tracks_csv"])
        win = br.BehaviorReviewWindow(bouts)
        assert win._frames
        win.close()
        monkeypatch.undo()


def test_a_view_too_big_for_the_screen_is_reduced_and_the_window_fits(monkeypatch):
    monkeypatch.setattr(br, "VIEW", br.VIEW)              # put back afterwards
    monkeypatch.setattr(br, "_view_room", lambda: 300)
    monkeypatch.setattr(QApplication, "exec_", lambda *a: 0)
    seen = []
    monkeypatch.setattr(br.BehaviorReviewWindow, "show", lambda self: seen.append(self))
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(SystemExit):
            br.main(["--bouts", make_session(tmp), "--view-size", "860"])
        win = seen[0]
        assert win.view.minimumWidth() == 300
        wide = max(1.0, win.fontMetrics().averageCharWidth() / 7)      # Qt without fonts (offscreen on Windows) draws wide boxes
        assert win.minimumSizeHint().width() < 1500 * wide      # the buttons fit a laptop screen
        win.close()


def test_view_size_sets_the_side_of_the_video(monkeypatch):
    monkeypatch.setattr(br, "_view_room", lambda: 4000)
    monkeypatch.setattr(br, "VIEW", br.VIEW)              # put back afterwards
    monkeypatch.setattr(QApplication, "exec_", lambda *a: 0)
    seen = []
    monkeypatch.setattr(br.BehaviorReviewWindow, "show", lambda self: seen.append(self))
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(SystemExit) as e:
            br.main(["--bouts", make_session(tmp), "--view-size", "860"])
        assert e.value.code == 0
        assert seen[0]._frames[0].shape[1] == 860 and seen[0].view.minimumWidth() == 860
        seen[0].close()
        with pytest.raises(SystemExit) as e:
            br.main(["--bouts", make_session(tmp), "--view-size", "20"])
        assert e.value.code not in (0, None)


def _named_session(tmp, sure=True):
    """A session whose tracks carry names (track 1 loses its name half way) and whose tags have fixes."""
    path = make_session(tmp, n_bouts=3, other="2")
    tracks, tags = os.path.join(tmp, "named.csv"), os.path.join(tmp, "tags.csv")
    with open(tracks, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "track", "cx", "cy", "name"])
        for i in range(90):
            for k, (x, y) in positions(i).items():
                w.writerow([i, k, x, y, {1: "M1", 2: "F2"}[k] if sure else ""])
            w.writerow([i, 3, 200, 40, "F3" if sure else ""])
    with open(tags, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "name", "cx", "cy"])
        for i in range(0, 90, 3):
            for k, (x, y) in positions(i).items():
                w.writerow([i, {1: "M1", 2: "F2"}[k], x + 4, y + 3])
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r.update(tracks_csv=tracks, tracks_h5="", tags_csv="tags.csv", focal="1", other="2")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_names_are_shown_and_asked_about():
    with tempfile.TemporaryDirectory() as tmp:
        path = _named_session(tmp)
        win = br.BehaviorReviewWindow(path)
        tags = [t for t in win._tags[len(win._tags) // 2]]
        assert {(t[0], t[3]) for t in tags if t[0] != "fix"} == {("actor", "M1"), ("recipient", "F2"), ("other", "F3")}
        assert {t[3] for t in tags if t[0] == "fix"} == {"M1", "F2"}
        press(win, Qt.Key_A)                                  # what it is: saved at once, the window stays
        assert win.idx == 0 and win._asking
        saved = br.load_review(br.review_path(path))
        assert saved[win.bouts[0]["bout_id"]][0]["names"] == "M1>F2"
        press(win, Qt.Key_2)                                  # not an answer to this question
        assert win.idx == 0 and win._asking
        press(win, Qt.Key_W)                                  # the names are swapped; the roles stay
        assert win.idx == 1 and not win._asking
        row = br.load_review(br.review_path(path))[win.bouts[0]["bout_id"]][0]
        assert (row["decision"], row["names_ok"], row["actor"]) == ("accept", "swapped", "1")
        press(win, Qt.Key_W)                                  # roles swapped, then accepted: the names follow the roles
        press(win, Qt.Key_A)
        assert br.load_review(br.review_path(path))[win.bouts[1]["bout_id"]][0]["names"] == "F2>M1"
        press(win, Qt.Key_Z)                                  # undo takes the whole decision back
        assert win.idx == 1 and not win._asking and win.bouts[1]["bout_id"] not in win.decisions
        press(win, Qt.Key_R)                                  # a rejected bout has no names to judge
        assert win.idx == 2 and not win._asking
        assert win.show_tags
        press(win, Qt.Key_U)
        assert not win.show_tags
        win.close()


def test_unsure_names_are_not_asked_about():
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(_named_session(tmp, sure=False))
        press(win, Qt.Key_A)
        assert win.idx == 1 and not win._asking
        win.close()


def _group_session(tmp):
    """Two animals that touch, and a third one apart, as one group whose members change at frame 40."""
    from fnt.videoTracking.track_store import TrackMaskWriter
    video, store, bouts = (os.path.join(tmp, f) for f in ("pile.avi", "pile_tracks.h5", "huddle_bouts.csv"))
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
    tw = TrackMaskWriter(store, video_path=video, fps=15, frame_count=90, width=W, height=H)
    for i in range(90):
        w.write(np.full((H, W, 3), 200, np.uint8))
        if i % 3:                                # tracked every third frame
            continue
        got = {}
        for k, (x, y) in {1: (100, 100), 2: (118, 100), 3: (250, 180)}.items():
            m = np.zeros((H, W), np.uint8)
            cv2.circle(m, (x, y), 10, 1, -1)
            got[k] = {"mask": m.astype(bool), "bbox": [x - 10, y - 10, x + 10, y + 10], "centroid": (x, y), "score": .9, "area": int(m.sum())}
        tw.add_frame(i, got)
    w.release()
    tw.close()
    with open(bouts, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["video", "frame0", "frame1", "kind", "tracks_h5", "group"])
        for _ in range(2):
            wr.writerow([video, 20, 60, "huddle", store, "20:F1 + M1@109,100;40:F1 + M1 + M2?@109,100"])
    return bouts


def test_a_group_gets_one_outline_and_its_members_names():
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(_group_session(tmp))
        at = {f: tags for f, tags in zip(win._frame_ids, win._tags)}
        assert at[31][0][0] == "group" and at[31][0][3] == "F1 + M1" and at[50][0][3] == "F1 + M1 + M2?"      # 31, 50: no masks of their own
        img = win._frames[win._frame_ids.index(31)]
        z = img.shape[1] / W
        px = lambda x, y: img[int(y * z), int(x * z)].astype(int)       # noqa: E731
        assert np.abs(px(109, 100) - 200).max() < 12 and np.abs(px(100, 100) - 200).max() < 12                    # no fill, no line between the two
        assert (np.abs(img.astype(int) - br.ROLE_COLOURS["actor"]).max(2) < 60)[int(85 * z):int(115 * z), int(85 * z):int(95 * z)].any()
        assert not (np.abs(img.astype(int) - br.ROLE_COLOURS["actor"]).max(2) < 60)[:, int(200 * z):].any()       # the third is not in it
        press(win, Qt.Key_A)
        assert win._asking and "members" in win.ask_label.text() and win.swap_btn.isHidden()
        press(win, Qt.Key_W)                     # nobody to swap
        assert win._asking
        press(win, Qt.Key_A)
        with open(win.out_path, newline="") as fh:
            row = next(csv.DictReader(fh))
        assert (row["label"], row["names"], row["names_ok"]) == ("huddle", "F1 + M1;F1 + M1 + M2?", "yes")
        win.close()


def test_closing_waits_for_every_loader(monkeypatch):
    monkeypatch.setattr(br, "BACKGROUND", True)
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(_group_session(tmp))
        draw = win._draw_group
        monkeypatch.setattr(win, "_draw_group", lambda *a: (br.time.sleep(.3), draw(*a))[1])      # a slow drive
        win.show_bout(1)
        win.show_bout(0)                         # the first bout's loader is still at work
        loaders = [win._loader, *win._old_loaders]
        assert len(loaders) >= 2 and any(x.isRunning() for x in loaders)
        win.close()
        assert not any(x.isRunning() for x in loaders)


def test_a_long_bout_is_shown_as_a_time_lapse(monkeypatch):
    monkeypatch.setattr(br, "MAX_FRAMES", 6)
    monkeypatch.setattr(br, "SEEK_FROM", 5)
    with tempfile.TemporaryDirectory() as tmp:
        win = br.BehaviorReviewWindow(_group_session(tmp))
        assert win._step_k >= 5 and set(np.diff(win._frame_ids)) == {win._step_k} and win._frame_ids[-1] > 50
        win.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
