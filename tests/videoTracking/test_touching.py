"""Frames of touching animals for training, and the score that counts them
(mtt_touching), and how validation frames are drawn (yolo_training)."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fnt.videoTracking.mtt_touching import Cutout, huddle_frame, score_frame, summary, touches  # noqa: E402
from fnt.videoTracking.yolo_training import (add_touching_frames, camera_of_frame,  # noqa: E402
                                             convert_coco_to_yolo, validation_ids, video_of_frame)

H, W = 240, 320


def blob(cx, cy, a=30, b=16):
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (cx, cy), (a, b), 0, 0, 360, 1, -1)
    return m > 0


def frame(*masks, floor=150, coat=40):
    im = np.full((H, W, 3), floor, np.uint8)
    for m in masks:
        im[m] = coat
    return im


def test_touching_is_told_from_near():
    assert touches(blob(100, 100), blob(160, 100))
    assert touches(blob(160, 100), blob(100, 100))
    assert not touches(blob(100, 100), blob(175, 100))
    assert not touches(blob(100, 100), np.zeros((H, W), bool))


def test_one_mask_over_two_animals_is_counted():
    a, b = blob(100, 100), blob(158, 100)
    apart = summary(score_frame([a, b], [a, b]))
    assert (apart["touching_pairs"], apart["pairs_apart"], apart["pairs_merged"]) == (1, 1.0, 0.0)
    assert apart["count_right"] == 1.0 and apart["iou_touching"] == 1.0
    merged = summary(score_frame([a, b], [a | b]))
    assert (merged["pairs_apart"], merged["pairs_merged"], merged["count_right"]) == (0.0, 1.0, 0.0)
    missed = summary(score_frame([a, b], [a]))
    assert (missed["pairs_apart"], missed["pairs_merged"], missed["found"]) == (0.0, 0.0, 0.5)
    empty = summary(score_frame([], [a]))
    assert empty["extra_masks"] == 1 and empty["found"] is None


def test_a_huddle_frame_shows_what_its_labels_say():
    host, donor = blob(160, 120), blob(80, 60)
    im = frame(host)
    cut = Cutout(frame(donor, coat=60), donor, "cam1")
    rng = np.random.default_rng(1)
    made = 0
    for _ in range(20):
        got = huddle_frame(im, [host], [cut], rng, "cam1")
        if got is None:
            continue
        made += 1
        new, masks = got
        assert len(masks) >= 2 and not np.any(np.sum(masks, axis=0) > 1)      # each pixel has one owner
        assert any(touches(masks[0], m) for m in masks[1:])
        grey = new[..., 0].astype(int)
        inside = np.sum([cv2.erode(m.astype(np.uint8), np.ones((7, 7))) for m in masks], axis=0) > 0
        outside = cv2.dilate(np.any(masks, axis=0).astype(np.uint8), np.ones((9, 9))) == 0
        assert grey[inside].max() < 90 and (grey[outside] == 150).all()       # coat inside, floor outside
    assert made >= 15
    assert np.array_equal(im, frame(host))                                      # the original is untouched


def test_an_animal_cut_by_the_edge_or_by_another_is_not_copied():
    assert Cutout.usable(blob(100, 100), [blob(250, 100)])
    assert not Cutout.usable(blob(100, 100), [blob(158, 100)])
    assert not Cutout.usable(blob(10, 100), [])


def images(videos, each):
    return [{"id": 10 * v + k + 1, "file_name": f"Cam{v % 2}_2026010{v}_frame_{k}.png"}
            for v in range(videos) for k in range(each)]


def test_validation_holds_out_whole_videos():
    ims = images(8, 5)
    val = validation_ids(ims, 0.25)
    videos = {video_of_frame(i["file_name"]) for i in ims if i["id"] in val}
    rest = {video_of_frame(i["file_name"]) for i in ims if i["id"] not in val}
    assert len(val) == 10 and not videos & rest
    assert val == validation_ids(list(reversed(ims)), 0.25)                     # the same frames every time
    few = validation_ids(images(3, 10), 0.2)
    assert len(few) == 6                                                        # too few videos: frame by frame


def test_camera_names():
    assert camera_of_frame("VoleCosm_Camera1_{68E5-01}_20260207000000(005)_processed_frame_1.png") == "VoleCosm_Camera1"
    assert camera_of_frame("cage2_frame_000100.png") == "cage2"


@pytest.fixture
def coco(tmp_path):
    ims, anns = images(6, 4), []
    (tmp_path / "frames").mkdir()
    for im in ims:
        im.update(width=W, height=H)
        m = blob(120 + im["id"] % 50, 110)
        cv2.imwrite(str(tmp_path / "frames" / im["file_name"]), frame(m))
        ys, xs = np.nonzero(m)
        poly = cv2.findContours(m.astype(np.uint8), 0, 2)[0][0].reshape(-1).tolist()
        anns.append(dict(id=im["id"], image_id=im["id"], category_id=1, segmentation=[poly], iscrowd=0,
                         area=int(m.sum()), bbox=[int(xs.min()), int(ys.min()), int(np.ptp(xs)), int(np.ptp(ys))]))
    p = tmp_path / "train.json"
    p.write_text(json.dumps(dict(images=ims, annotations=anns, categories=[dict(id=1, name="vole")])))
    return p


def test_touching_frames_go_in_training_only(coco, tmp_path):
    out = tmp_path / "yolo"
    convert_coco_to_yolo(str(coco), str(tmp_path / "frames"), str(out), val_fraction=0.25)
    before = {s: len(os.listdir(out / "images" / s)) for s in ("train", "val")}
    n = add_touching_frames(str(out), 1.0)
    assert n == before["train"]
    assert len(os.listdir(out / "images" / "train")) == before["train"] + n
    assert len(os.listdir(out / "images" / "val")) == before["val"]
    for f in (out / "labels" / "train").glob("touching_*.txt"):
        assert len(f.read_text().splitlines()) >= 2


def test_two_curled_up_animals_are_not_one_duplicate():
    """Their boxes overlap by more than half, their masks hardly at all; a
    second mask on the same animal goes."""
    from fnt.videoTracking.yolo_inference import distinct
    yy, xx = np.mgrid[:200, :200]
    a = (np.abs(xx - yy - 22) < 20) & (xx + yy > 100) & (xx + yy < 300)
    b = (np.abs(xx - yy + 22) < 20) & (xx + yy > 100) & (xx + yy < 300)
    again = np.roll(a, 3, axis=0)
    masks = np.stack([a, b, again])
    assert distinct(masks, np.array([0.9, 0.4, 0.8])) == [0, 1]
    assert distinct(masks[:1], np.array([0.9])) == [0]
    assert distinct(masks[:0], np.zeros(0)) == []
    part = a & (yy < 100)                                   # a mask on one half of an animal
    assert distinct(np.stack([a, part]), np.array([0.5, 0.9])) == [1]
    torch = pytest.importorskip("torch")
    assert distinct(torch.from_numpy(masks), np.array([0.9, 0.4, 0.8])) == [0, 1]
