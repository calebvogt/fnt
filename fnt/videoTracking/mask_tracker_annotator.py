"""SAM2 image annotation backend for the Mask Tracker Pipeline.

Wraps SAM2ImagePredictor for interactive single-image segmentation and
manages COCO-format annotation export.

Heavy deps (torch, sam2) are imported lazily inside class methods so the
module is safe to import from the GUI even when those packages aren't installed.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _resolve_sam2_config(config_name: str) -> str:
    """Resolve a short config filename to the Hydra config name SAM2 expects.

    SAM2's __init__.py registers the sam2 package as a Hydra config module,
    so build_sam2() needs a path relative to that package root, e.g.
    "configs/sam2.1/sam2.1_hiera_t.yaml".
    """
    if config_name.startswith("configs/"):
        return config_name

    import sam2
    sam2_pkg_dir = Path(sam2.__file__).parent
    for subdir in ("sam2.1", "sam2"):
        candidate = sam2_pkg_dir / "configs" / subdir / config_name
        if candidate.exists():
            return f"configs/{subdir}/{config_name}"

    candidate = sam2_pkg_dir / "configs" / config_name
    if candidate.exists():
        return f"configs/{config_name}"

    raise FileNotFoundError(
        f"Could not find SAM2 config '{config_name}' in sam2 package configs."
    )


class SAM2ImageSegmenter:
    """Wraps SAM2ImagePredictor for interactive single-image segmentation."""

    def __init__(self, checkpoint_path: str, config_name: str, device: str = "auto"):
        self.checkpoint_path = checkpoint_path
        self.config_name = config_name
        self.device = device
        self.predictor = None

    def _resolve_device(self) -> str:
        import torch
        if self.device == "cpu":
            return "cpu"
        if self.device == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "mps":
            return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load_model(self):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        device = self._resolve_device()
        config_path = _resolve_sam2_config(self.config_name)
        sam2_model = build_sam2(config_path, self.checkpoint_path, device=device)
        self.predictor = SAM2ImagePredictor(sam2_model)
        self.device = device

    def set_image(self, image_rgb: np.ndarray):
        if self.predictor is None:
            self.load_model()
        self.predictor.set_image(image_rgb)

    def predict_mask(
        self,
        positive_points: List[Tuple[int, int]],
        negative_points: Optional[List[Tuple[int, int]]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Run SAM2 prediction from point prompts.

        Returns (best_mask, score) where best_mask is a boolean H×W array.
        """
        if self.predictor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")


        points = list(positive_points)
        labels = [1] * len(positive_points)
        if negative_points:
            points.extend(negative_points)
            labels.extend([0] * len(negative_points))

        point_coords = np.array(points, dtype=np.float32)
        point_labels = np.array(labels, dtype=np.int32)

        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )

        best_idx = int(np.argmax(scores))
        return masks[best_idx].astype(bool), float(scores[best_idx])

    def predict_candidates(
        self,
        positive_points: List[Tuple[int, int]],
        negative_points: Optional[List[Tuple[int, int]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """All of SAM2's candidate masks for these prompts (k x H x W boolean)
        and their scores. Its top score is not always the object clicked: a
        click on a blurry tail scored the whole dish highest, and a click with
        an exclusion still scored both overlapping mice highest. The Mask
        Tracker chooses among them (AnnotationPreviewWidget.choose_candidate).
        """
        if self.predictor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        points = list(positive_points) + list(negative_points or [])
        labels = [1] * len(positive_points) + [0] * len(negative_points or [])
        masks, scores, _ = self.predictor.predict(
            point_coords=np.array(points, dtype=np.float32),
            point_labels=np.array(labels, dtype=np.int32),
            multimask_output=True,
        )
        return np.asarray(masks) > 0, np.asarray(scores, dtype=float)


# Polygon simplification tolerance (pixels) for CONTOURS DERIVED FROM MASKS.
# Ground truth is stored as RLE (see mask_to_rle) and is pixel-exact; this
# tolerance only affects the editable outline drawn in the GUI and the polygon
# form exported for tools that cannot read RLE (e.g. YOLO).
MASK_SIMPLIFY_EPS = 0.6


# ---------------------------------------------------------------------------
# COCO RLE (run-length encoding)
#
# Masks are MTT's whole premise, so ground truth is stored losslessly rather
# than as a simplified polygon. This is COCO's *uncompressed* RLE — counts as
# a list of ints — deliberately, not the compressed-string variant: encoding
# and decoding it needs only numpy, so a project never becomes unreadable
# because the optional pycocotools extra isn't installed. It is still valid
# COCO; pycocotools reads it via frPyObjects.
#
# Runs are column-major (Fortran order) and always start with a background
# run, per the COCO spec — hence the leading 0 when a mask starts on a
# foreground pixel.
# ---------------------------------------------------------------------------

def mask_to_rle(mask: np.ndarray) -> Dict:
    """Encode a binary mask as COCO uncompressed RLE.

    Run boundaries come from an elementwise ``!=`` rather than ``np.diff``:
    it is about twice as fast on a 1080p mask (this runs once per detection
    per frame during inference) and does not depend on uint8 subtraction
    wrapping around to signal a 1→0 transition. Only the columns the mask is
    in are scanned; those on either side are background.
    """
    m = np.asarray(mask)
    if m.dtype != bool:
        m = m.astype(np.uint8)
    h, w = m.shape[:2]
    if m.size == 0:
        return {"counts": [], "size": [int(h), int(w)]}
    cols = np.flatnonzero(m[np.flatnonzero(m.any(axis=1))].any(axis=0))
    if not len(cols):
        return {"counts": [int(h) * int(w)], "size": [int(h), int(w)]}
    x0, x1 = int(cols[0]), int(cols[-1])
    flat = m[:, x0:x1 + 1].ravel(order="F")

    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change_idx, [flat.size]))
    counts = np.diff(bounds)
    if flat[0]:
        counts = np.concatenate(([0], counts))
    counts[0] += x0 * h
    after = (w - 1 - x1) * h
    if flat[-1]:
        if after:
            counts = np.concatenate((counts, [after]))
    else:
        counts[-1] += after
    return {"counts": counts.astype(np.int64).tolist(),
            "size": [int(h), int(w)]}


def rle_to_mask(rle: Dict) -> np.ndarray:
    """Decode COCO RLE (uncompressed list, or compressed if pycocotools is up)."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle["counts"]

    if isinstance(counts, (str, bytes)):
        # Compressed RLE only shows up in COCO files from other tools.
        from pycocotools import mask as mask_utils
        return mask_utils.decode(rle).astype(bool)

    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    value = 0
    for count in counts:
        count = int(count)
        if count < 0:
            break
        end = min(pos + count, flat.size)
        if value and end > pos:
            flat[pos:end] = 1
        pos = end
        value ^= 1
        if pos >= flat.size:
            break
    return flat.reshape((h, w), order="F").astype(bool)


def is_rle(segmentation) -> bool:
    """True if a COCO segmentation field holds RLE rather than polygons."""
    return isinstance(segmentation, dict) and "counts" in segmentation


def segmentation_to_mask(segmentation, height: int, width: int) -> np.ndarray:
    """Decode any COCO segmentation to a binary mask.

    Accepts RLE (current format) and polygon lists (projects annotated before
    RLE storage), so old and new annotations coexist without a migration.
    """
    if is_rle(segmentation):
        return rle_to_mask(segmentation)
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in segmentation or []:
        if len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def segmentation_to_polygons(
    segmentation, height: int, width: int,
    simplify_epsilon: float = MASK_SIMPLIFY_EPS,
) -> List[List[float]]:
    """Get polygon outlines for any COCO segmentation (display / YOLO export)."""
    if is_rle(segmentation):
        return mask_to_coco_polygons(rle_to_mask(segmentation), simplify_epsilon)
    return [list(p) for p in (segmentation or []) if len(p) >= 6]


def mask_to_coco_polygons(mask: np.ndarray, simplify_epsilon: float = MASK_SIMPLIFY_EPS) -> List[List[float]]:
    """Convert a binary mask to COCO polygon format.

    Returns a list of polygons, each a flat list [x1, y1, x2, y2, ...].
    Only returns polygons with >= 6 coordinates (3 points).
    """
    mask_uint8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for contour in contours:
        if len(contour) < 3:
            continue
        simplified = cv2.approxPolyDP(contour, simplify_epsilon, True)
        if len(simplified) < 3:
            continue
        poly = simplified.flatten().tolist()
        if len(poly) >= 6:
            polygons.append(poly)
    return polygons


def mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Compute COCO-format bbox [x, y, width, height] from a binary mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return (0, 0, 0, 0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return (int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1))


class COCOAnnotationManager:
    """Builds, loads, and saves COCO instance segmentation JSON."""

    def __init__(self):
        self.images: List[Dict] = []
        self.annotations: List[Dict] = []
        self.categories: List[Dict] = []
        self._next_ann_id = 1
        self._next_img_id = 1
        self._next_cat_id = 1
        self._image_id_map: Dict[str, int] = {}
        self._category_name_map: Dict[str, int] = {}
        self.auto_save_path: Optional[str] = None
        #: Called when annotations.json was changed by another program since this
        #: one read or wrote it. True: save over it. False: do not save (now).
        self.on_changed_on_disk = None
        self._on_disk: Optional[Tuple[str, Tuple[int, int], str]] = None   # path, (mtime, size), digest

    @contextlib.contextmanager
    def one_save(self):
        """Many changes, one save at the end (each save writes every label)."""
        self._hold = getattr(self, "_hold", 0) + 1
        try:
            yield
        finally:
            self._hold -= 1
            if not self._hold and getattr(self, "_held", False):
                self._held = False
                self._auto_save()

    def _auto_save(self):
        if not self.auto_save_path:
            return
        if getattr(self, "_hold", 0):
            self._held = True
            return
        if self._changed_on_disk():
            kept = self._keep_copy(self.auto_save_path)
            if self.on_changed_on_disk is not None:
                if not self.on_changed_on_disk():
                    return
            else:
                print(f"[MTT] {self.auto_save_path} was changed by another program; "
                      f"its version is kept as {kept}", flush=True)
        self.export(self.auto_save_path)

    @staticmethod
    def _keep_copy(path: str) -> str:
        stem, ext = os.path.splitext(path)
        kept = f"{stem}_before_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        shutil.copy2(path, kept)
        return kept

    def _remember(self, path: str):
        """``path`` on disk is what this object holds."""
        try:
            st = os.stat(path)
            with open(path, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()
            self._on_disk = (os.path.abspath(path), (st.st_mtime_ns, st.st_size), digest)
        except OSError:
            self._on_disk = None

    def _changed_on_disk(self) -> bool:
        """The file was written by something else since the last load or save here
        (an open window, predict-frames, unpack-session). A new time stamp with
        the same content, as network drives give, does not count."""
        if self._on_disk is None or self._on_disk[0] != os.path.abspath(self.auto_save_path):
            return False
        path, stamp, digest = self._on_disk
        try:
            st = os.stat(path)
            if (st.st_mtime_ns, st.st_size) == stamp:
                return False
            with open(path, "rb") as f:
                same = hashlib.md5(f.read()).hexdigest() == digest
        except OSError:
            return False
        if same:
            self._on_disk = (path, (st.st_mtime_ns, st.st_size), digest)
        return not same

    def reset(self):
        """Empty, as for a new project; nothing is saved."""
        self.auto_save_path = None
        self._on_disk = None
        self.images, self.annotations, self.categories = [], [], []
        self._image_id_map, self._category_name_map = {}, {}
        self._next_ann_id = self._next_img_id = self._next_cat_id = 1

    def category_count(self, name: str) -> int:
        """Masks labelled as class ``name``."""
        cid = self._category_name_map.get(name)
        return sum(1 for a in self.annotations if a["category_id"] == cid) if cid is not None else 0

    def rename_category(self, old: str, new: str) -> bool:
        """Give a class a new name; its masks stay. False when that name is taken."""
        if old not in self._category_name_map or new in self._category_name_map:
            return False
        cid = self._category_name_map.pop(old)
        self._category_name_map[new] = cid
        for c in self.categories:
            if c["id"] == cid:
                c["name"] = new
        self._auto_save()
        return True

    def frames_part_reviewed(self) -> int:
        """Frames with an accepted mask and predictions still to review: they
        train, and what is not accepted yet trains as background."""
        accepted, waiting = set(), set()
        for a in self.annotations:
            if a.get("rejected"):
                continue
            (waiting if a.get("inferred") else accepted).add(a["image_id"])
        return len(accepted & waiting)

    def add_category(self, name: str) -> int:
        if name in self._category_name_map:
            return self._category_name_map[name]
        cat_id = self._next_cat_id
        self._next_cat_id += 1
        self.categories.append({"id": cat_id, "name": name, "supercategory": ""})
        self._category_name_map[name] = cat_id
        return cat_id

    def remove_category(self, name: str):
        if name not in self._category_name_map:
            return
        cat_id = self._category_name_map.pop(name)
        self.categories = [c for c in self.categories if c["id"] != cat_id]
        self.annotations = [a for a in self.annotations if a["category_id"] != cat_id]
        self._auto_save()

    def get_or_add_image(self, filename: str, width: int, height: int) -> int:
        if filename in self._image_id_map:
            return self._image_id_map[filename]
        img_id = self._next_img_id
        self._next_img_id += 1
        self.images.append({
            "id": img_id,
            "file_name": filename,
            "width": width,
            "height": height,
        })
        self._image_id_map[filename] = img_id
        return img_id

    def add_annotation(
        self,
        image_id: int,
        category_id: int,
        mask: np.ndarray,
        inferred: bool = False,
    ) -> int:
        mask = np.asarray(mask).astype(bool)
        area = int(mask.sum())
        if area == 0:
            return -1
        # Reject masks too small to have a usable outline, matching the old
        # polygon-based guard, but store the mask itself losslessly.
        if not mask_to_coco_polygons(mask):
            return -1
        bbox = mask_bbox(mask)

        ann_id = self._next_ann_id
        self._next_ann_id += 1
        ann = {
            "id": ann_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": mask_to_rle(mask),
            "bbox": list(bbox),
            "area": area,
            "iscrowd": 0,
        }
        if inferred:
            ann["inferred"] = True
        self.annotations.append(ann)
        self._auto_save()
        return ann_id

    def add_annotation_from_segmentation(
        self,
        image_id: int,
        category_id: int,
        segmentation,
        bbox: List[float],
        area: int,
        inferred: bool = False,
        score: float = None,
    ) -> int:
        """Add an annotation from a pre-built segmentation (RLE or polygons)."""
        ann_id = self._next_ann_id
        self._next_ann_id += 1
        ann = {
            "id": ann_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": segmentation,
            "bbox": bbox,
            "area": area,
            "iscrowd": 0,
        }
        if inferred:
            ann["inferred"] = True
        if score is not None:
            ann["score"] = score
        self.annotations.append(ann)
        self._auto_save()
        return ann_id

    def add_annotation_from_mask(
        self,
        image_id: int,
        category_id: int,
        mask: np.ndarray,
        inferred: bool = False,
        score: float = None,
    ) -> int:
        """Add an annotation from a binary mask, stored losslessly as RLE."""
        mask = np.asarray(mask).astype(bool)
        if not mask.any():
            return -1
        ann_id = self._next_ann_id
        self._next_ann_id += 1
        ann = {
            "id": ann_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": mask_to_rle(mask),
            "bbox": list(mask_bbox(mask)),
            "area": int(mask.sum()),
            "iscrowd": 0,
        }
        if inferred:
            ann["inferred"] = True
        if score is not None:
            ann["score"] = score
        self.annotations.append(ann)
        self._auto_save()
        return ann_id

    def approve_annotation(self, ann_id: int):
        """Remove inferred flag and confidence score from an annotation (approve it)."""
        for ann in self.annotations:
            if ann["id"] == ann_id:
                ann.pop("inferred", None)
                ann.pop("score", None)
                self._auto_save()
                return

    def reject_annotation(self, ann_id: int, rejected: bool = True):
        """Mark a prediction rejected (or not). A rejected mask stays in the
        project as a record of what the model got wrong, as MAD keeps rejected
        detections: it is never a training label (it keeps its inferred flag),
        the frame's training image shows that spot as background once the
        frame is reviewed, and later predictions on the same spot are dropped.
        """
        for ann in self.annotations:
            if ann["id"] == ann_id:
                if rejected:
                    ann["rejected"] = True
                else:
                    ann.pop("rejected", None)
                self._auto_save()
                return

    def is_inferred(self, ann_id: int) -> bool:
        for ann in self.annotations:
            if ann["id"] == ann_id:
                return ann.get("inferred", False)
        return False

    def count_annotations_for_image(self, image_id: int, exclude_inferred: bool = False) -> int:
        count = 0
        for a in self.annotations:
            if a["image_id"] == image_id:
                if exclude_inferred and a.get("inferred", False):
                    continue
                count += 1
        return count

    def image_dims(self, image_id: int) -> Optional[Tuple[int, int]]:
        """(height, width) for an image id, or None if unknown."""
        for img in self.images:
            if img["id"] == image_id:
                return int(img["height"]), int(img["width"])
        return None

    def update_annotation_polygon(self, ann_id: int, points: list, extra: Optional[list] = None):
        """Replace an annotation's shape with a hand-edited polygon.

        The edited outline is rasterised and stored as RLE like every other
        mask, so the storage format stays uniform: readers never need to
        handle a mix of shapes within one project's new annotations. ``extra``
        holds the mask's other pieces (a tail past another mouse), kept as they
        were.
        """
        if len(points) < 3:
            return
        for ann in self.annotations:
            if ann["id"] != ann_id:
                continue
            dims = self.image_dims(ann["image_id"])
            if dims is None:
                return
            h, w = dims
            mask = np.zeros((h, w), dtype=np.uint8)
            pieces = [points] + [q for q in (extra or []) if len(q) >= 3]
            cv2.fillPoly(mask, [np.array(q, dtype=np.int32).reshape(-1, 1, 2) for q in pieces], 1)
            mask = mask.astype(bool)
            ann["segmentation"] = mask_to_rle(mask)
            ann["bbox"] = list(mask_bbox(mask))
            ann["area"] = int(mask.sum())
            self._auto_save()
            return

    def apply_annotation_fields(self, ann_id: int, fields: Dict):
        """Overwrite selected fields on an annotation (undo/redo support)."""
        for ann in self.annotations:
            if ann["id"] == ann_id:
                for k, v in fields.items():
                    ann[k] = v
                self._auto_save()
                return

    def update_annotation_category(self, ann_id: int, category_id: int):
        for ann in self.annotations:
            if ann["id"] == ann_id:
                ann["category_id"] = category_id
                self._auto_save()
                return

    def remove_annotation(self, ann_id: int):
        self.annotations = [a for a in self.annotations if a["id"] != ann_id]
        self._auto_save()

    def restore_annotation(self, ann_dict: Dict):
        """Re-insert a previously removed annotation (undo support).

        The original id is preserved; _next_ann_id is bumped if needed so
        future annotations never collide with restored ones.
        """
        if any(a["id"] == ann_dict["id"] for a in self.annotations):
            return
        self.annotations.append(ann_dict)
        self._next_ann_id = max(self._next_ann_id, ann_dict["id"] + 1)
        self._auto_save()

    def get_annotation(self, ann_id: int) -> Optional[Dict]:
        for a in self.annotations:
            if a["id"] == ann_id:
                return a
        return None

    def set_inferred(self, ann_id: int, inferred: bool, score: float = None):
        """Set or clear the inferred flag (undo support for approve)."""
        for ann in self.annotations:
            if ann["id"] == ann_id:
                if inferred:
                    ann["inferred"] = True
                    if score is not None:
                        ann["score"] = score
                else:
                    ann.pop("inferred", None)
                    ann.pop("score", None)
                self._auto_save()
                return

    def get_annotations_for_image(self, image_id: int) -> List[Dict]:
        return [a for a in self.annotations if a["image_id"] == image_id]

    def get_category_name(self, category_id: int) -> str:
        for c in self.categories:
            if c["id"] == category_id:
                return c["name"]
        return "unknown"

    # -- empty frames ----------------------------------------------------
    # A frame the reviewer marked as holding no object. It is stored as a flag
    # on the COCO image ("empty": true) and trains as a background image. The
    # flag only counts while the frame has no accepted mask, so a mask drawn
    # later wins without every entry point having to clear it. A frame whose
    # every prediction was rejected, with nothing accepted, is empty too: the
    # reviewer saw the model's guesses and found no animal. Unmarking such a
    # frame (E) stores "empty": false, which keeps it out of the empties.
    def _image_entry(self, image_id: int) -> Optional[Dict]:
        for img in self.images:
            if img["id"] == image_id:
                return img
        return None

    @staticmethod
    def _empty_rule(flag, anns: List[Dict]) -> bool:
        """Is a frame with this "empty" flag and these annotations empty?"""
        if flag is False or any(not a.get("inferred", False) for a in anns):
            return False
        return bool(flag) or (bool(anns) and all(a.get("rejected") for a in anns))

    def is_image_empty(self, filename: str) -> bool:
        img_id = self._image_id_map.get(filename)
        img = self._image_entry(img_id) if img_id is not None else None
        return bool(img) and self._empty_rule(img.get("empty"), self.get_annotations_for_image(img_id))

    def _empty_image_ids(self) -> set:
        """Ids of every empty frame, in one pass over the annotations."""
        by_image: Dict[int, List[Dict]] = {}
        for a in self.annotations:
            by_image.setdefault(a["image_id"], []).append(a)
        return {img["id"] for img in self.images
                if self._empty_rule(img.get("empty"), by_image.get(img["id"], []))}

    def rejected_count(self, filename: str) -> int:
        """Predictions rejected on the frame."""
        img_id = self._image_id_map.get(filename)
        return 0 if img_id is None else sum(
            1 for a in self.annotations if a["image_id"] == img_id and a.get("rejected"))

    def set_image_empty(self, filename: str, width: int, height: int, empty: bool = True) -> int:
        """Mark (or unmark) a frame as empty. Marking drops the frame's pending
        (inferred) masks; a frame with an accepted mask is refused (-1).
        Returns the image id."""
        img_id = self.get_or_add_image(filename, width, height)
        img = self._image_entry(img_id)
        if empty:
            if self.count_annotations_for_image(img_id, exclude_inferred=True):
                return -1
            # Pending predictions go; rejected ones stay (a record of the
            # model's mistakes on a frame now known to hold no animal).
            self.annotations = [a for a in self.annotations
                                if a["image_id"] != img_id or a.get("rejected")]
            img["empty"] = True
        elif img.get("empty"):
            img.pop("empty")
        elif self.is_image_empty(filename):
            img["empty"] = False        # every prediction rejected, yet not empty
        self._auto_save()
        return img_id

    def empty_state(self, filename: str) -> Dict:
        """What :meth:`set_image_empty` changes on a frame, to put back later (undo)."""
        img_id = self._image_id_map.get(filename)
        img = self._image_entry(img_id) if img_id is not None else None
        return {"flag": (img or {}).get("empty"),
                "anns": [copy.deepcopy(a) for a in self.annotations
                         if a["image_id"] == img_id and a.get("inferred") and not a.get("rejected")]}

    def restore_empty_state(self, filename: str, state: Dict):
        """Put a frame's empty mark and pending predictions back as ``state`` has them."""
        img_id = self._image_id_map.get(filename)
        if img_id is None:
            return
        img = self._image_entry(img_id)
        img.pop("empty", None)
        if state["flag"] is not None:
            img["empty"] = state["flag"]
        self.annotations = [a for a in self.annotations if a["image_id"] != img_id
                            or not a.get("inferred") or a.get("rejected")] + copy.deepcopy(state["anns"])
        self._auto_save()

    # -- skipped frames --------------------------------------------------
    # S / Skip on a queue frame is counted on the COCO image ("skipped": n).
    # A reviewer skips a frame mostly when the model's guess is too poor to fix
    # by hand, so the skipped frames are the hard cases to bring back once a
    # better model predicts them. A finished frame (an accepted mask, or marked
    # empty) no longer counts as skipped.
    def mark_skipped(self, filename: str, width: int, height: int) -> int:
        """Count one more skip of the frame; returns its skip count."""
        img = self._image_entry(self.get_or_add_image(filename, width, height))
        img["skipped"] = int(img.get("skipped", 0)) + 1
        self._auto_save()
        return img["skipped"]

    def skip_count(self, filename: str) -> int:
        """Times the frame was skipped, or 0 once it is finished."""
        img_id = self._image_id_map.get(filename)
        img = self._image_entry(img_id) if img_id is not None else None
        if not img or not img.get("skipped") or self.is_image_empty(filename) or any(
                a["image_id"] == img_id and not a.get("inferred") and not a.get("rejected")
                for a in self.annotations):
            return 0
        return int(img["skipped"])

    def skipped_images(self) -> List[str]:
        """File names of the frames skipped and still unfinished."""
        return [img["file_name"] for img in self.images if self.skip_count(img["file_name"])]

    def count_empty_images(self) -> int:
        return len(self._empty_image_ids())

    def export(self, output_path: str, exclude_inferred: bool = False,
               only: Optional[set] = None):
        """Write the COCO JSON.

        ``exclude_inferred=True`` is the training export: accepted masks only,
        and only the images a reviewer has finished with -- those with an
        accepted mask, or marked empty. An image whose masks are all still
        pending (or that only ever had predictions) is left out: every image in
        the file trains, and one with no annotation trains as "no object here",
        which would teach the model that the mice it could not yet see are
        background.

        ``only`` (frame file names) narrows the export further to those frames:
        when new classes are labelled on a subset, the other frames would teach
        the new objects as background.
        """
        images = self.images
        if exclude_inferred:
            anns = [a for a in self.annotations if not a.get("inferred", False)]
            keep = {a["image_id"] for a in anns}
            keep |= self._empty_image_ids()
            images = [img for img in self.images if img["id"] in keep]
        else:
            anns = self.annotations
        if only is not None:
            names = {os.path.basename(n) for n in only}
            images = [img for img in images if os.path.basename(img["file_name"]) in names]
            ids = {img["id"] for img in images}
            anns = [a for a in anns if a["image_id"] in ids]
        data = {
            "images": images,
            "annotations": anns,
            "categories": self.categories,
        }
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        # Write, then rename over the old file: the labels are saved on every
        # action, so a crash or a dropped network drive mid-write would
        # otherwise leave a truncated annotations.json.
        tmp = output_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        for attempt in range(10):
            try:
                os.replace(tmp, output_path)
                break
            except PermissionError:     # Windows: the file is open elsewhere
                if attempt == 9:
                    raise
                time.sleep(0.1)
        if self.auto_save_path and os.path.abspath(output_path) == os.path.abspath(self.auto_save_path):
            self._remember(output_path)

    def load(self, json_path: str):
        with open(json_path) as f:
            data = json.load(f)

        self.images = data.get("images", [])
        self.annotations = data.get("annotations", [])
        self.categories = data.get("categories", [])

        self._image_id_map = {img["file_name"]: img["id"] for img in self.images}
        self._category_name_map = {cat["name"]: cat["id"] for cat in self.categories}

        self._next_img_id = max((img["id"] for img in self.images), default=0) + 1
        self._next_ann_id = max((a["id"] for a in self.annotations), default=0) + 1
        self._next_cat_id = max((c["id"] for c in self.categories), default=0) + 1
        self._remember(json_path)

    def get_stats(self) -> Dict:
        return {
            "num_images": len(self.images),
            "num_annotations": len(self.annotations),
            "num_categories": len(self.categories),
            "categories": [c["name"] for c in self.categories],
            "images_with_annotations": len(set(a["image_id"] for a in self.annotations)),
        }

    def suggest_min_size(self, target_object_px: int = 24) -> Tuple[Optional[int], Dict]:
        """Suggest an optimal image min_size based on annotation and image sizes.

        Finds the smallest mask dimension across all annotations, then
        calculates the resize needed to keep that object at least
        ``target_object_px`` pixels after the shortest-edge resize.
        Returns (suggested_size, details_dict) or (None, {}).
        """
        if not self.annotations or not self.images:
            return None, {}

        img_dims = {img["id"]: (img["width"], img["height"]) for img in self.images}

        smallest_mask_dim = float("inf")
        shortest_edge = None

        for ann in self.annotations:
            _, _, bw, bh = ann["bbox"]
            if bw <= 0 or bh <= 0:
                continue
            smallest_mask_dim = min(smallest_mask_dim, bw, bh)

            img_id = ann["image_id"]
            if img_id in img_dims:
                w, h = img_dims[img_id]
                edge = min(w, h)
                if shortest_edge is None or edge < shortest_edge:
                    shortest_edge = edge

        if smallest_mask_dim == float("inf") or shortest_edge is None:
            return None, {}

        scale = target_object_px / smallest_mask_dim
        raw = shortest_edge * scale
        rounded = max(256, min(1024, int(round(raw / 32) * 32)))
        details = {
            "smallest_mask_dim": smallest_mask_dim,
            "shortest_edge": shortest_edge,
            "scale": scale,
            "raw": raw,
        }
        return rounded, details
