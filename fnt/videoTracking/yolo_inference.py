"""YOLOv11 inference backend for the Mask Tracker Pipeline.

Drop-in replacement for MaskRCNNInference — produces the same output dict
format so the tracker, video annotator, and CSV export work unchanged.

Heavy deps (ultralytics, torch) are imported lazily.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import cv2
import numpy as np


#: Two masks are one animal when they share more than this much of the smaller.
SAME_ANIMAL = 0.5
#: Boxes handed on for the masks to judge (Ultralytics' own duplicate removal).
BOX_IOU_WITH_MASKS = 0.9
#: ... and without masks, where the boxes decide.
BOX_IOU = 0.5


def distinct(masks, scores: np.ndarray, same: float = SAME_ANIMAL) -> List[int]:
    """Which of the masks (torch or numpy, bool, n x h x w) to keep, best score
    first: one is dropped as a duplicate when it shares more than ``same`` of
    the smaller mask with a better one. Boxes cannot tell: those of two animals
    curled up together overlap as much as two boxes on one animal do."""
    n = len(scores)
    order = [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]
    if n < 2:
        return order
    flat = masks.reshape(n, -1)
    if isinstance(flat, np.ndarray):
        flat = flat.astype(np.float32)
        shared = flat @ flat.T
    else:
        flat = flat.float()
        shared = (flat @ flat.T).cpu().numpy()
    area = np.maximum(np.diag(shared), 1)
    keep: List[int] = []
    for i in order:
        if all(shared[i, k] <= same * min(area[i], area[k]) for k in keep):
            keep.append(i)
    return keep


class YOLOInference:
    """Loads a trained YOLOv11-seg model and runs per-frame inference."""

    def __init__(self, model_dir: str, device: str = "auto",
                 inference_size: int = 0, use_masks: bool = True):
        self.model_dir = model_dir
        self.device = device
        self.model = None
        self.num_classes = 2
        self.categories: Dict = {}
        self._inference_size: int = inference_size
        self._use_masks: bool = use_masks
        self._frame_count: int = 0
        self._empty_count: int = 0
        self.roi = None          # the model's region of interest (mtt_roi), if trained with one
        self._ff_all = None      # the model's flat-field (mtt_flatfield), if trained with one
        self.flat = None         # ... for the camera of the frames now being predicted

    def load_model(self):
        from ultralytics import YOLO

        device = self._resolve_device()
        self.device = device

        config_path = os.path.join(self.model_dir, "training_config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config = json.load(f)
            self.num_classes = config.get("num_classes", 2)
            from .mtt_runs import model_classes
            self.categories = model_classes(config)
            if self._inference_size == 0:
                self._inference_size = config.get("imgsz", 640)
            from .mtt_roi import ROI
            self._roi_all = ROI.from_dict(config.get("roi"))
            self.roi = self._roi_all.for_source(None) if self._roi_all is not None else None
            from .mtt_flatfield import FlatField
            self._ff_all = FlatField.from_dict(config.get("flatfield"))
            if self._ff_all is not None:
                self.flat = self._ff_all.for_source(None)    # one camera: it, until use_source says

        weights_path = os.path.join(self.model_dir, "weights_best.pt")
        if not os.path.exists(weights_path):
            weights_path = os.path.join(self.model_dir, "weights.pt")

        self.model = YOLO(weights_path)

        imgsz = self._inference_size if self._inference_size > 0 else 640
        mask_str = "masks" if self._use_masks else "boxes-only"
        print(f"[YOLO Inference] Model loaded on {device}, "
              f"inference={imgsz}px, {mask_str}"
              + (f", ROI: {self.roi.describe()}" if self.roi is not None else "")
              + (f", {self._ff_all.describe()}" if self._ff_all is not None else ""))

    def use_source(self, path: str) -> None:
        """Prepare frames of the video (or training frame) at ``path`` with its
        trial folder's own ROI, when the model was trained with per-trial ones."""
        roi_all = getattr(self, "_roi_all", None)
        if roi_all is not None and roi_all.by_folder:
            self.roi = roi_all.for_source(path)
        ff_all = getattr(self, "_ff_all", None)
        if ff_all is not None:
            self.flat = ff_all.for_source(path)     # its camera's lighting correction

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
        return "cpu"

    def predict(
        self,
        frame_rgb: np.ndarray,
        confidence_threshold: float = 0.5,
        max_detections: int = 0,
    ) -> Dict:
        """Run inference on a single frame.

        Returns dict with keys: boxes, masks, scores, labels (numpy arrays).
        Same format as MaskRCNNInference.predict().
        """
        return self.predict_many([frame_rgb], confidence_threshold, max_detections)[0]

    def predict_many(
        self,
        frames_rgb: List[np.ndarray],
        confidence_threshold: float = 0.5,
        max_detections: int = 0,
    ) -> List[Dict]:
        """``predict`` on several frames of one video in one pass, which is
        faster on a GPU than one after another."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        if not frames_rgb:
            return []

        prepared, origins = [], []
        for frame_rgb in frames_rgb:
            origin = (0, 0)
            if getattr(self, "flat", None) is not None:     # its camera's lighting evened out, as trained
                frame_rgb = self.flat.apply(frame_rgb)
            if self.roi is not None:        # the frame as the model was trained on it
                frame_rgb, origin = self.roi.apply(frame_rgb)
            # Ultralytics expects BGR numpy arrays (OpenCV convention).
            # The pipeline passes RGB, so we flip channels before predict.
            prepared.append(cv2.cvtColor(np.ascontiguousarray(frame_rgb), cv2.COLOR_RGB2BGR))
            origins.append(origin)

        results = self.model.predict(
            prepared if len(prepared) > 1 else prepared[0],
            conf=confidence_threshold,
            max_det=max_detections if max_detections > 0 else 300,
            imgsz=self._inference_size if self._inference_size > 0 else 640,
            device=self.device,
            verbose=False,
            retina_masks=True,
            # One detection per animal: by the masks below, or by the boxes when there are none.
            iou=BOX_IOU_WITH_MASKS if self._use_masks else BOX_IOU,
        )
        results = list(results or [])
        return [self._read(results[i] if i < len(results) else None, f.shape[:2], p.shape[:2], o,
                           confidence_threshold)
                for i, (f, p, o) in enumerate(zip(frames_rgb, prepared, origins))]

    def _read(self, r, orig_hw, img_hw, origin, confidence_threshold: float) -> Dict:
        """One frame's Ultralytics result as ``predict`` returns it."""
        orig_h, orig_w = orig_hw
        img_h, img_w = img_hw
        if r is None:
            return {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "masks": None,
                "scores": np.zeros(0, dtype=np.float32),
                "labels": np.zeros(0, dtype=np.int32),
            }

        if self._use_masks and r.masks is not None and len(r.masks) > 1:
            # Judged on every 4th pixel each way: animals are far larger.
            r = r[distinct(r.masks.data[:, ::4, ::4] > 0.5, r.boxes.conf.cpu().numpy())]
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = r.boxes.conf.cpu().numpy().astype(np.float32)
        raw_cls = r.boxes.cls.cpu().numpy().astype(int)

        labels = np.array([c + 1 for c in raw_cls], dtype=np.int32)

        # Diagnostic logging
        self._frame_count += 1
        n = len(scores)
        if n == 0:
            self._empty_count += 1
            if self._empty_count == 1:
                print(f"[YOLO Inference] WARNING: 0 detections on frame {self._frame_count} "
                      f"(conf>={confidence_threshold}, imgsz={self._inference_size or 640})")
            elif self._empty_count == 10:
                print(f"[YOLO Inference] WARNING: 0 detections on 10 of first "
                      f"{self._frame_count} frames — check confidence threshold "
                      f"and resolution settings")
        elif self._frame_count == 1:
            top = float(scores[0]) if len(scores) > 0 else 0
            print(f"[YOLO Inference] First frame: {n} detections, "
                  f"top score={top:.3f}, classes={raw_cls.tolist()}")

        masks = None
        if self._use_masks and r.masks is not None:
            # To bool on the device first: a quarter of the bytes to copy back
            # than the float masks, for the same nonzero test as astype(bool).
            mask_data = r.masks.data.bool().cpu().numpy()
            n = mask_data.shape[0]
            if mask_data.shape[1] != img_h or mask_data.shape[2] != img_w:
                full_masks = np.zeros((n, img_h, img_w), dtype=bool)
                for i in range(n):
                    full_masks[i] = cv2.resize(
                        mask_data[i].astype(np.uint8), (img_w, img_h),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                masks = full_masks
            else:
                masks = mask_data

        if self.roi is not None:
            # Back on the full frame; detections centred outside the ROI dropped.
            boxes = boxes + np.array([*origin, *origin], np.float32)
            if masks is not None:
                masks, kept = self.roi.to_frame(masks, orig_h, orig_w)
                masks = masks[kept]
            else:
                kept = [i for i, b in enumerate(boxes)
                        if self.roi.allows((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, orig_h, orig_w)]
            boxes, scores, labels = boxes[kept], scores[kept], labels[kept]

        return {
            "boxes": boxes,
            "masks": masks,
            "scores": scores,
            "labels": labels,
        }
