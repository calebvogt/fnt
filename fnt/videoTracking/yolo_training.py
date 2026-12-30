"""YOLOv11 instance segmentation training for the Mask Tracker Pipeline.

Converts COCO-format annotations to YOLO format and trains a YOLOv11n-seg
model using the Ultralytics library.  Heavy deps (ultralytics, torch) are
imported lazily inside functions.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .mask_tracker_annotator import (mask_to_coco_polygons, segmentation_to_mask,
                                     segmentation_to_polygons)


@dataclass
class YOLOTrainingConfig:
    coco_json_path: str = ""
    images_dir: str = ""
    output_dir: str = ""
    run_name: str = ""
    num_iterations: int = 100
    learning_rate: float = 0.002            # AdamW; SGD wants ~0.01
    batch_size: int = 8
    val_fraction: float = 0.2
    device: str = "auto"
    model_variant: str = "yolo11n-seg"
    imgsz: int = 640
    early_stop_patience: int = 50
    freeze_backbone: bool = False
    optimizer: str = "AdamW"
    # Online augmentation (mapped to Ultralytics params)
    aug_fliplr: float = 0.0
    aug_flipud: float = 0.0
    aug_degrees: float = 0.0
    aug_scale: float = 0.0
    aug_hsv_v: float = 0.0
    aug_hsv_s: float = 0.0
    aug_mosaic: float = 1.0
    # Copy-paste: animals cut from one training image pasted into another (by
    # their masks). Strong for instance segmentation with few labeled frames.
    aug_copy_paste: float = 0.3
    # Extra training frames in which labelled animals are laid against each
    # other (mtt_touching.huddle_frame), as a share of the training frames
    # with animals: 1.0 makes one for each.
    aug_touching: float = 0.0
    # "video": frames of one video are all in training or all in validation;
    # "frame": frames are drawn one by one, so validation frames have near
    # twins in training and the score comes out too good.
    val_split: str = "video"
    # Ultralytics' mask settings: True trains touching masks as one picture in
    # which each pixel has one owner; the ratio is how much coarser than the
    # input the masks are.
    overlap_mask: bool = True
    mask_ratio: int = 4
    # The project's region of interest (mtt_roi.ROI.to_dict()): frames are cut
    # to its crop and its excluded areas filled grey. Saved with the model, so
    # every prediction prepares frames the same way.
    roi: Optional[Dict] = None
    # The project's per-camera flat-field (mtt_flatfield.FlatField.to_dict()):
    # frames are exported with their camera's lighting evened out. Saved with
    # the model, so every prediction corrects frames the same way.
    flatfield: Optional[Dict] = None

    def resolve_run_dir(self) -> str:
        name = self.run_name or datetime.now().strftime("yolo_%Y%m%d_%H%M%S")
        return str(Path(self.output_dir) / name)


def join_pieces(polys: List[List[float]]) -> List[float]:
    """One outline from several polygons (x, y, x, y ...): each piece is spliced
    into the outline at its closest point, out along a zero-width bridge, round
    the piece and back -- one instance for YOLO, as Ultralytics joins
    multi-polygon COCO instances (done here so exporting needs no torch: torch
    loaded before Qt crashes the process on Windows)."""
    rings = [np.asarray(p, np.float64).reshape(-1, 2) for p in polys]
    out = rings[0]
    for ring in rings[1:]:
        d = np.linalg.norm(out[:, None, :] - ring[None, :, :], axis=2)
        a, b = np.unravel_index(int(np.argmin(d)), d.shape)
        piece = np.roll(ring, -b, axis=0)
        out = np.concatenate([out[:a + 1], piece, piece[:1], out[a:]])
    return out.reshape(-1).tolist()


def yolo_label_line(cls_idx: int, polys: List[List[float]], w: int, h: int) -> str:
    """One animal's outline(s) (x, y, x, y ... in pixels) as a YOLO label line;
    empty when there is nothing to write."""
    polys = [p for p in polys if len(p) >= 6]
    if len(polys) > 1:
        # Specks (< 3% of the mask) are dropped, not bridged to the
        # body: a stray sliver joined by a long thin line is no mouse.
        areas = [cv2.contourArea(np.asarray(p, np.float32).reshape(-1, 2)) for p in polys]
        polys = [p for p, a in zip(polys, areas) if a >= 0.03 * sum(areas)] or polys[:1]
    if len(polys) > 1:
        # One mask in pieces (a tail cut off by erasing, a tail loop)
        # is still one animal, but YOLO reads every line as its own
        # instance: tail fragments trained as extra mice. Join the
        # pieces into one outline with zero-width bridges, as
        # Ultralytics does for multi-polygon COCO instances.
        polys = [join_pieces(polys)]
    if not polys:
        return ""
    xy = np.asarray(polys[0], float).reshape(-1, 2) / (w, h)
    return f"{cls_idx} " + " ".join(f"{v:.6f}" for v in xy.reshape(-1))


def video_of_frame(name: str) -> str:
    """The video a training frame came from (``{video}_frame_{n}.png``)."""
    return re.sub(r"_frame_\d+$", "", Path(name).stem)


def validation_ids(images: List[dict], val_fraction: float, split: str = "video") -> set:
    """Ids of the validation frames: the same ones every time for the same frames.

    ``split`` "video" holds out whole videos, so no validation frame has a
    neighbour from the same minutes in training. With fewer than five videos
    that would leave one or two scenes to judge by, so frames are drawn one by
    one, as with "frame".
    """
    ids = sorted(im["id"] for im in images)
    want = max(1, int(len(ids) * val_fraction))
    rng = np.random.RandomState(42)
    by_video: Dict[str, list] = {}
    for im in sorted(images, key=lambda im: im["id"]):
        by_video.setdefault(video_of_frame(im["file_name"]), []).append(im["id"])
    if split != "video" or len(by_video) < 5:
        rng.shuffle(ids)
        return set(ids[:want])
    names = sorted(by_video)
    rng.shuffle(names)
    out: set = set()
    for name in names:
        if len(out) >= want:
            break
        if not out or len(out) + len(by_video[name]) <= want * 1.25:
            out.update(by_video[name])
    return out


def add_touching_frames(yolo_dir: str, share: float, seed: int = 42,
                        progress: Optional[Callable] = None) -> int:
    """Add ``share`` x (training frames with animals) composite frames of
    touching animals to the training part of a converted dataset. Validation
    frames are never used, as frames or as sources of animals. Returns how
    many were written."""
    from .mtt_touching import Cutout, huddle_frame
    img_dir, lbl_dir = (os.path.join(yolo_dir, d, "train") for d in ("images", "labels"))
    rng = np.random.default_rng(seed)

    def read(name):
        bgr = cv2.imdecode(np.fromfile(os.path.join(img_dir, name), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        masks, classes = [], []
        with open(os.path.join(lbl_dir, Path(name).stem + ".txt")) as f:
            for ln in f.read().splitlines():
                v = ln.split()
                if len(v) < 7:
                    continue
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, [np.round(np.array(v[1:], float).reshape(-1, 2) * (w, h)).astype(np.int32)], 1)
                if m.any():
                    masks.append(m > 0)
                    classes.append(int(v[0]))
        return bgr, masks, classes

    names, cutouts = [], {}
    for name in sorted(os.listdir(img_dir)):
        got = read(name)
        if got is None or not got[1]:
            continue
        names.append(name)
        bgr, masks, classes = got
        if len(set(classes)) > 1:
            continue
        for k, m in enumerate(masks):
            if Cutout.usable(m, masks[:k] + masks[k + 1:]):
                cutouts.setdefault(classes[k], []).append(Cutout(bgr, m, camera_of_frame(name)))
    want, made = int(round(share * len(names))), 0
    order = [names[i] for _ in range(int(np.ceil(share)) + 1) for i in rng.permutation(len(names))]
    for name in order:
        if made >= want:
            break
        bgr, masks, classes = read(name)
        if len(set(classes)) > 1 or not cutouts.get(classes[0]):
            continue
        got = huddle_frame(bgr, masks, cutouts[classes[0]], rng, camera_of_frame(name))
        if got is None:
            continue
        frame, out = got
        h, w = frame.shape[:2]
        lines = [ln for ln in (yolo_label_line(classes[0], mask_to_coco_polygons(m), w, h) for m in out) if ln]
        stem = f"touching_{made:05d}"
        cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(os.path.join(img_dir, stem + ".png"))
        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))
        made += 1
    print(f"[YOLO Convert] {made} frames of touching animals added "
          f"({sum(map(len, cutouts.values()))} animals to place)")
    return made


def camera_of_frame(name: str) -> str:
    """A name shared by the frames of one camera: the video's name up to its
    first bracket, date or long number."""
    return re.split(r"[_\-]?[\{\(]|[_\-]?\d{6,}", video_of_frame(name))[0]


def score_touching(weights: str, yolo_dir: str, imgsz: int, device: str, conf: float = 0.25) -> Dict:
    """How the model does on the validation frames, touching animals counted
    apart (mtt_touching.summary)."""
    from collections import Counter
    from ultralytics import YOLO
    from .mtt_touching import score_frame, summary
    from .yolo_inference import BOX_IOU_WITH_MASKS, distinct
    model, total = YOLO(str(weights)), Counter()
    img_dir, lbl_dir = (os.path.join(yolo_dir, d, "val") for d in ("images", "labels"))
    for name in sorted(os.listdir(img_dir)):
        bgr = cv2.imdecode(np.fromfile(os.path.join(img_dir, name), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        truth = []
        with open(os.path.join(lbl_dir, Path(name).stem + ".txt")) as f:
            for ln in f.read().splitlines():
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, [np.round(np.array(ln.split()[1:], float).reshape(-1, 2) * (w, h)).astype(np.int32)], 1)
                truth.append(m > 0)
        r = model.predict(bgr, imgsz=imgsz, conf=conf, iou=BOX_IOU_WITH_MASKS, device=device, retina_masks=True, verbose=False)[0]
        found = [] if r.masks is None else r.masks.data.bool().cpu().numpy()
        if len(found):
            found = [found[k] for k in distinct(found[:, ::4, ::4], r.boxes.conf.cpu().numpy())]
        total += score_frame(truth, found)
    return summary(total)


def convert_coco_to_yolo(
    coco_json: str,
    images_dir: str,
    output_dir: str,
    val_fraction: float = 0.2,
    roi: Optional[Dict] = None,
    flatfield: Optional[Dict] = None,
    val_split: str = "video",
) -> str:
    """Convert COCO JSON annotations to YOLO segmentation format.

    Creates the directory structure:
        output_dir/
            images/train/  images/val/
            labels/train/  labels/val/
            data.yaml

    ``val_split`` is how the validation frames are drawn (``validation_ids``).

    With a ``roi`` (mtt_roi.ROI.to_dict()), frames are written cut to its
    crop with its excluded areas grey, and labels are cut to match: a label
    centred in an excluded or cut-away area is dropped.

    With a ``flatfield`` (mtt_flatfield.FlatField.to_dict()), each frame is
    written with its source video's camera's lighting evened out first.

    Returns the path to data.yaml.
    """
    from .mtt_roi import ROI, frame_source, frame_sources
    from .mtt_flatfield import FlatField
    roi_all = ROI.from_dict(roi)
    ff = FlatField.from_dict(flatfield)
    # Per-trial outlines and per-camera flat-fields: each frame uses its source video's.
    sources = (frame_sources(str(Path(images_dir).parent))
               if (roi_all is not None and roi_all.by_folder) or ff is not None else {})
    n_flat = 0
    n_dropped = 0
    with open(coco_json) as f:
        coco = json.load(f)

    cat_id_to_idx: Dict[int, int] = {}
    cat_names: List[str] = []
    for i, cat in enumerate(coco.get("categories", [])):
        cat_id_to_idx[cat["id"]] = i
        cat_names.append(cat["name"])

    img_lookup = {img["id"]: img for img in coco["images"]}
    anns_by_image: Dict[int, list] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    image_ids = sorted(img_lookup.keys())
    val_ids = validation_ids(coco["images"], val_fraction, val_split)
    train_ids = set(image_ids) - val_ids

    for split in ("train", "val"):
        os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)

    for img_id in image_ids:
        img_info = img_lookup[img_id]
        split = "val" if img_id in val_ids else "train"
        fname = img_info["file_name"]
        w, h = img_info["width"], img_info["height"]

        src = os.path.join(images_dir, fname)
        dst = os.path.join(output_dir, "images", split, fname)
        origin, out_w, out_h = (0, 0), w, h
        roi_obj = (roi_all.for_source(frame_source(fname, sources))
                   if roi_all is not None else None)
        flat = ff.for_source(frame_source(fname, sources)) if ff is not None else None
        if roi_obj is not None or flat is not None:
            img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR) \
                if os.path.exists(src) else None
            if img is not None:
                h, w = img.shape[:2]
                if flat is not None:
                    img = flat.apply(img)
                    n_flat += 1
                cut, origin = roi_obj.apply(img) if roi_obj is not None else (img, (0, 0))
                out_h, out_w = cut.shape[:2]
                cv2.imencode(Path(fname).suffix or ".png", cut)[1].tofile(dst)
        elif os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

        label_name = Path(fname).stem + ".txt"
        label_path = os.path.join(output_dir, "labels", split, label_name)

        lines = []
        for ann in anns_by_image.get(img_id, []):
            cls_idx = cat_id_to_idx.get(ann["category_id"])
            if cls_idx is None:
                continue
            if roi_obj is not None:
                # The label as the cut frame shows it: off the excluded areas,
                # in the crop's coordinates.
                m = roi_obj.clip(segmentation_to_mask(ann["segmentation"], h, w))
                if m is None:
                    n_dropped += 1
                    continue
                x0, y0 = origin
                polys = [p for p in mask_to_coco_polygons(m[y0:y0 + out_h, x0:x0 + out_w])
                         if len(p) >= 6]
            else:
                # YOLO wants normalised polygons, so RLE ground truth is traced
                # back to outlines here. The stored mask stays lossless; only this
                # throwaway training copy is polygonised.
                polys = [p for p in segmentation_to_polygons(ann["segmentation"], h, w)
                         if len(p) >= 6]
            line = yolo_label_line(cls_idx, polys, out_w, out_h)
            if line:
                lines.append(line)

        with open(label_path, "w") as f:
            f.write("\n".join(lines))

    data_yaml_path = os.path.join(output_dir, "data.yaml")
    yaml_content = (
        f"path: {output_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"\n"
        f"nc: {len(cat_names)}\n"
        f"names: {cat_names}\n"
    )
    with open(data_yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"[YOLO Convert] {len(train_ids)} train, {len(val_ids)} val images")
    if ff is not None:
        print(f"[YOLO Convert] {ff.describe()}: {n_flat} of {len(image_ids)} frames corrected")
    if roi_all is not None:
        print(f"[YOLO Convert] ROI: {roi_all.describe()}; "
              f"{n_dropped} label(s) outside it dropped")
    print(f"[YOLO Convert] {len(cat_names)} classes: {cat_names}")
    print(f"[YOLO Convert] data.yaml: {data_yaml_path}")
    return data_yaml_path


#: Validation frames shown in the training window's live preview, at most.
PREVIEW_TILES = 6


def preview_set(yolo_dir: str, n: int = PREVIEW_TILES) -> List[dict]:
    """The validation frames shown in the training window, fixed for the run
    so their tiles can be compared epoch to epoch: frames with animals first,
    then one empty frame if there is room (or one in place of the last).
    Each holds the frame and its ground-truth mask, drawn from the YOLO
    labels."""
    img_dir = os.path.join(yolo_dir, "images", "val")
    lbl_dir = os.path.join(yolo_dir, "labels", "val")
    if not os.path.isdir(img_dir):
        return []
    with_animals, empty = [], []
    for name in sorted(os.listdir(img_dir)):
        lbl = os.path.join(lbl_dir, Path(name).stem + ".txt")
        lines = []
        if os.path.exists(lbl):
            with open(lbl) as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
        (with_animals if lines else empty).append((name, lines))
    chosen = with_animals[:n]
    if empty:
        chosen = (chosen[:n - 1] if len(chosen) >= n else chosen) + empty[:max(1, n - len(chosen))]
    out = []
    for name, lines in chosen:
        bgr = cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt = np.zeros((h, w), np.uint8)
        for ln in lines:
            xy = np.array(ln.split()[1:], float).reshape(-1, 2) * (w, h)
            cv2.fillPoly(gt, [np.round(xy).astype(np.int32)], 1)
        out.append({"name": name, "bgr": bgr, "gt": gt > 0, "n_gt": len(lines)})
    return out


def epoch_preview_tiles(weights, frames: List[dict], imgsz: int, device: str,
                        conf: float = 0.25, size: int = 192):
    """The model at ``weights`` on the preview frames: one tile per frame,
    cropped around the animals (true and predicted), with the frame (grey),
    the ground-truth mask, the predicted mask, Dice over the whole frame
    (None when the frame has no animal and none was predicted; 0 for a
    prediction on an empty frame) and the counts. Returns (tiles, mean Dice
    over the frames with animals)."""
    if not weights or not os.path.exists(str(weights)) or not frames:
        return [], None
    from ultralytics import YOLO
    model = YOLO(str(weights))
    results = model.predict([f["bgr"] for f in frames], imgsz=imgsz, conf=conf,
                            device=device, retina_masks=True, verbose=False)
    tiles, dices = [], []
    for f, r in zip(frames, results):
        gt = f["gt"]
        h, w = gt.shape
        pred = np.zeros((h, w), bool)
        n_pred = 0
        if r.masks is not None and len(r.masks):
            m = r.masks.data.cpu().numpy() > 0.5
            if m.shape[1:] != (h, w):
                m = np.stack([cv2.resize(x.astype(np.uint8), (w, h),
                                         interpolation=cv2.INTER_NEAREST) > 0 for x in m])
            pred = m.any(axis=0)
            n_pred = len(m)
        if gt.any():
            dice = float(2 * np.count_nonzero(gt & pred) / (gt.sum() + pred.sum()))
            dices.append(dice)
        else:
            dice = 0.0 if pred.any() else None
        ys, xs = np.nonzero(gt | pred)
        if ys.size:
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            pad = max(24, int(0.25 * max(x1 - x0, y1 - y0)))
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        scale = size / max(x1 - x0, y1 - y0)
        tw, th = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
        grey = cv2.cvtColor(f["bgr"][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        tiles.append({
            "name": f["name"],
            "img": cv2.resize(grey, (tw, th), interpolation=cv2.INTER_AREA),
            "gt": cv2.resize(gt[y0:y1, x0:x1].astype(np.uint8), (tw, th),
                             interpolation=cv2.INTER_NEAREST) > 0,
            "pred": cv2.resize(pred[y0:y1, x0:x1].astype(np.uint8), (tw, th),
                               interpolation=cv2.INTER_NEAREST) > 0,
            "dice": dice, "n_gt": f["n_gt"], "n_pred": n_pred,
        })
    return tiles, (float(np.mean(dices)) if dices else None)


def _resolve_device(pref: str) -> str:
    """Resolve training device preference to an available backend."""
    import torch
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    # "auto" — pick best available
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _named_losses(loss, names) -> dict:
    """{name: value} from a trainer's epoch loss.

    Older Ultralytics gives one tensor of the parts in ``loss_names`` order;
    8.4 gives a dict of named tensors (and adds ``sem_loss``), which
    ``float()`` choked on: the first epoch of every training run died with
    "float() argument must be ... not 'dict'" (lab PC, Ultralytics 8.4.115).
    """
    if loss is None:
        return {}
    if isinstance(loss, dict):
        return {str(k): float(v) for k, v in loss.items()}
    items = loss.detach().cpu().numpy() if hasattr(loss, "cpu") else loss
    try:
        items = list(items)
    except TypeError:                       # a single number
        return {"loss": float(items)}
    return {(names[i] if i < len(names) else f"loss_{i}"): float(v) for i, v in enumerate(items)}


def _paths_past_max_path(folder: str, limit: int = 260) -> List[str]:
    """Files in ``folder`` whose resolved path (the form Ultralytics opens) is
    too long for Windows without long-path support; empty elsewhere."""
    if os.name != "nt":
        return []
    root = str(Path(folder).resolve())
    paths = (os.path.join(root, os.path.relpath(os.path.join(d, f), folder))
             for d, _, files in os.walk(folder) for f in files)
    return [p for p in paths if len(p) >= limit]


def train_yolo_seg(
    cfg: YOLOTrainingConfig,
    progress: Optional[Callable] = None,
    should_stop: Optional[Callable] = None,
) -> Dict:
    """Train a YOLOv11 segmentation model on COCO annotations.

    Converts annotations to YOLO format, then runs Ultralytics training.
    Returns a summary dict compatible with the Mask R-CNN training output.
    """
    import logging
    import platform
    import time as _time

    import torch

    # Suppress Ultralytics' per-epoch tables and progress bars
    logging.getLogger("ultralytics").setLevel(logging.WARNING)

    run_dir = cfg.resolve_run_dir()
    os.makedirs(run_dir, exist_ok=True)

    print(f"[YOLO Train] Run directory: {run_dir}")
    print(f"[YOLO Train] Config: epochs={cfg.num_iterations}, lr={cfg.learning_rate}, "
          f"batch={cfg.batch_size}, imgsz={cfg.imgsz}, model={cfg.model_variant}")

    # The YOLO copy of the frames goes in a short local folder, not the run
    # folder: Ultralytics resolves a mapped drive to its network path (Z: ->
    # \\server\share), and past 260 characters Windows cannot open a label
    # file, which Ultralytics then reads as a frame with no animals. In
    # 2026-10 that silently trained 165 of 177 resource-zone frames as empty.
    yolo_data_dir = tempfile.mkdtemp(prefix="fnt_yolo_")
    data_yaml = convert_coco_to_yolo(
        cfg.coco_json_path, cfg.images_dir, yolo_data_dir, cfg.val_fraction, roi=cfg.roi,
        flatfield=cfg.flatfield, val_split=cfg.val_split,
    )
    if cfg.aug_touching > 0:
        add_touching_frames(yolo_data_dir, cfg.aug_touching)
    too_long = _paths_past_max_path(yolo_data_dir)
    if too_long:
        shutil.rmtree(yolo_data_dir, ignore_errors=True)
        raise RuntimeError(
            f"{len(too_long)} training file paths are too long for Windows "
            f"(260 characters), e.g. {too_long[0]}. Shorten the TEMP folder path "
            f"or the frame names.")

    device = _resolve_device(cfg.device)
    # The training window's live preview: fixed validation frames, re-predicted
    # by each epoch's weights (as MAD's training window does).
    preview_frames = preview_set(yolo_data_dir) if progress else []

    # --- Diagnostic info ---
    print(f"[YOLO Train] Python: {platform.python_version()}  |  "
          f"PyTorch: {torch.__version__}  |  OS: {platform.system()} {platform.release()}")
    if "cuda" in device and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        cuda_ver = torch.version.cuda or "N/A"
        print(f"[YOLO Train] GPU: {gpu_name} ({gpu_mem:.1f} GB)  |  CUDA: {cuda_ver}")
    elif device == "mps":
        print("[YOLO Train] Apple MPS (Metal Performance Shaders)")
    print(f"[YOLO Train] Device: {device}")

    if "cuda" in device:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    from ultralytics import YOLO
    try:
        import ultralytics
        print(f"[YOLO Train] Ultralytics: {ultralytics.__version__}")
    except Exception:
        pass

    from .sam2_checkpoint_manager import ensure_yolo_checkpoint
    pretrained_path = ensure_yolo_checkpoint(f"{cfg.model_variant}.pt")
    print(f"[YOLO Train] Pretrained weights: {pretrained_path}")
    model = YOLO(str(pretrained_path))

    total_params = sum(p.numel() for p in model.model.parameters())
    freeze_layers = 10 if cfg.freeze_backbone else 0
    print(f"[YOLO Train] Parameters: {total_params:,} total, "
          f"freeze={freeze_layers} layers")

    iteration_count = [0]
    best_loss = [float("inf")]
    last_loss = [0.0]
    training_log_rows = []

    epoch_t0 = [_time.time()]

    def on_train_epoch_end(trainer):
        """Capture training loss and sub-losses (available before validation)."""
        # Use tloss (epoch-averaged) instead of loss (last batch only).
        # With small batch sizes, last-batch loss is extremely noisy.
        names = getattr(trainer, "loss_names", None) or []
        sub = (_named_losses(getattr(trainer, "tloss", None), names)
               or _named_losses(getattr(trainer, "loss_items", None), names))
        if sub:
            loss_val = sum(sub.values()) / len(sub)     # the mean of the parts, as tloss.mean() was
        elif getattr(trainer, "loss", None) is not None:
            loss_val = float(trainer.loss.sum()) if hasattr(trainer.loss, "sum") else float(trainer.loss)
        else:
            loss_val = 0.0
        if loss_val < best_loss[0]:
            best_loss[0] = loss_val
        last_loss[0] = loss_val
        iteration_count[0] = trainer.epoch + 1
        _epoch_cache["loss"] = loss_val
        _epoch_cache["lr"] = trainer.optimizer.param_groups[0]["lr"]
        _epoch_cache["sub"] = sub

    def on_fit_epoch_end(trainer):
        """Fire after both training and validation — mAP is now available."""
        epoch = trainer.epoch + 1
        total = trainer.epochs
        loss_val = _epoch_cache.get("loss", 0.0)
        sub_losses = _epoch_cache.get("sub", {})
        lr = _epoch_cache.get("lr", 0.0)

        map_vals = {}
        if hasattr(trainer, "metrics") and trainer.metrics:
            m = trainer.metrics
            for key in ("metrics/mAP50(B)", "metrics/mAP50(M)",
                        "metrics/mAP50-95(B)", "metrics/mAP50-95(M)"):
                if key in m:
                    short = key.split("/")[-1]
                    map_vals[short] = float(m[key])

        epoch_sec = _time.time() - epoch_t0[0]
        epoch_t0[0] = _time.time()

        # Single updating line in terminal
        parts = [f"Epoch {epoch}/{total}"]
        parts.append(f"loss={loss_val:.3f}")
        for k in ("box_loss", "seg_loss", "cls_loss"):
            if k in sub_losses:
                short = k.replace("_loss", "")
                parts.append(f"{short}={sub_losses[k]:.3f}")
        if "mAP50(M)" in map_vals:
            parts.append(f"mAP50={map_vals['mAP50(M)']:.3f}")
        elif "mAP50(B)" in map_vals:
            parts.append(f"mAP50={map_vals['mAP50(B)']:.3f}")
        gpu_mem_str = ""
        if "cuda" in device and torch.cuda.is_available():
            gpu_mb = torch.cuda.max_memory_allocated() / 1024**2
            gpu_mem_str = f"  GPU mem: {gpu_mb:.0f}MB"
        elapsed = _time.time() - t0
        parts.append(f"{epoch_sec:.1f}s/epoch")
        parts.append(f"[{elapsed:.0f}s total]")
        print(f"\r[YOLO Train] {' | '.join(parts)}{gpu_mem_str}", end="", flush=True)

        log_row = {"epoch": epoch, "loss": loss_val, "lr": lr, **sub_losses, **map_vals}
        training_log_rows.append(log_row)

        if progress:
            metrics = {
                "loss": loss_val,
                "lr": lr,
                "best_loss": best_loss[0],
                "epoch_time": epoch_sec,
                **sub_losses,
                **map_vals,
            }
            progress(epoch, total, metrics)
            if preview_frames:
                try:
                    tiles, mean_dice = epoch_preview_tiles(
                        getattr(trainer, "last", None), preview_frames, cfg.imgsz, device)
                    if tiles:
                        progress(epoch, total, {"status": "epoch_preview", "epoch": epoch,
                                                "tiles": tiles, "val_dice": mean_dice})
                except Exception as exc:     # previews are best-effort; never break a run
                    print(f"\n[YOLO Train] preview skipped: {exc}")
        if should_stop and should_stop():
            trainer.stop = True

    _epoch_cache: dict = {}
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    aug_active = (cfg.aug_fliplr > 0 or cfg.aug_flipud > 0 or cfg.aug_degrees > 0
                  or cfg.aug_scale > 0 or cfg.aug_hsv_v > 0)
    if aug_active:
        parts = []
        if cfg.aug_fliplr > 0:
            parts.append(f"fliplr={cfg.aug_fliplr}")
        if cfg.aug_flipud > 0:
            parts.append(f"flipud={cfg.aug_flipud}")
        if cfg.aug_degrees > 0:
            parts.append(f"degrees=±{cfg.aug_degrees}°")
        if cfg.aug_scale > 0:
            parts.append(f"scale=±{cfg.aug_scale}")
        if cfg.aug_hsv_v > 0:
            parts.append(f"hsv_v={cfg.aug_hsv_v}")
        if cfg.aug_hsv_s > 0:
            parts.append(f"hsv_s={cfg.aug_hsv_s}")
        print(f"[YOLO Train] Online augmentation: {', '.join(parts)}")
    else:
        print("[YOLO Train] Augmentation: disabled")

    t0 = _time.time()
    touching = None
    try:
        model.train(
            data=data_yaml,
            epochs=cfg.num_iterations,
            imgsz=cfg.imgsz,
            batch=cfg.batch_size,
            lr0=cfg.learning_rate,
            patience=cfg.early_stop_patience,
            device=device,
            workers=0,
            cache="ram",       # decoded once, not every epoch (Ultralytics skips it when memory is short)
            project=run_dir,
            name="train",
            exist_ok=True,
            verbose=False,
            freeze=freeze_layers,
            optimizer=cfg.optimizer,
            plots=True,
            save=True,
            # Online augmentation
            fliplr=cfg.aug_fliplr,
            flipud=cfg.aug_flipud,
            degrees=cfg.aug_degrees,
            scale=cfg.aug_scale,
            hsv_v=cfg.aug_hsv_v,
            hsv_s=cfg.aug_hsv_s,
            mosaic=cfg.aug_mosaic,
            copy_paste=cfg.aug_copy_paste,
            overlap_mask=cfg.overlap_mask,
            mask_ratio=cfg.mask_ratio,
        )
        try:
            from .mtt_touching import describe
            touching = score_touching(os.path.join(run_dir, "train", "weights", "best.pt"),
                                      yolo_data_dir, cfg.imgsz, device)
            print(f"\n[YOLO Train] Validation frames, touching animals apart: {describe(touching)}")
        except Exception as exc:        # a score; never fail a finished run
            print(f"\n[YOLO Train] touching-animal score skipped: {exc}")
    finally:
        # Remove the temporary YOLO dataset conversion directory
        shutil.rmtree(yolo_data_dir, ignore_errors=True)
    elapsed = _time.time() - t0
    print()  # newline after the \r-updating status line

    train_out = os.path.join(run_dir, "train")
    best_pt = os.path.join(train_out, "weights", "best.pt")
    last_pt = os.path.join(train_out, "weights", "last.pt")

    dest_best = os.path.join(run_dir, "weights_best.pt")
    dest_last = os.path.join(run_dir, "weights.pt")
    if os.path.exists(best_pt):
        shutil.copy2(best_pt, dest_best)
    if os.path.exists(last_pt):
        shutil.copy2(last_pt, dest_last)

    with open(cfg.coco_json_path) as f:
        coco_data = json.load(f)
    # By place in the list, as the YOLO labels are numbered; the ids have holes
    # once a class has been removed from the project.
    cat_info = {str(i): cat["name"] for i, cat in enumerate(coco_data.get("categories", []), 1)}
    num_classes = len(cat_info) + 1

    training_config = {
        **asdict(cfg),
        "architecture": "yolov11-seg",
        "num_classes": num_classes,
        "categories": cat_info,
        "min_size": cfg.imgsz,
        "max_size": cfg.imgsz,
    }
    with open(os.path.join(run_dir, "training_config.json"), "w") as f:
        json.dump(training_config, f, indent=2)

    epochs_completed = iteration_count[0] or cfg.num_iterations
    early_stopped = epochs_completed < cfg.num_iterations

    # Save per-epoch training log
    if training_log_rows:
        import csv as _csv
        log_path = os.path.join(run_dir, "training_log.csv")
        all_keys = list(training_log_rows[0].keys())
        for row in training_log_rows[1:]:
            for k in row:
                if k not in all_keys:
                    all_keys.append(k)
        with open(log_path, "w", newline="") as lf:
            writer = _csv.DictWriter(lf, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(training_log_rows)

    print(f"[YOLO Train] Done: {epochs_completed} epochs in {elapsed:.1f}s")
    print(f"[YOLO Train] Best weights: {dest_best}")

    summary = {
        "model_path": dest_last if os.path.exists(dest_last) else dest_best,
        "best_model_path": dest_best,
        "run_dir": run_dir,
        "num_classes": num_classes,
        "iterations_completed": epochs_completed,
        "final_loss": last_loss[0],
        "best_loss": best_loss[0] if best_loss[0] < float("inf") else None,
        "device": device,
        "device_description": device,
        "backbone": cfg.model_variant,
        "early_stopped": early_stopped,
        "validation": touching,
    }
    with open(os.path.join(run_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary
