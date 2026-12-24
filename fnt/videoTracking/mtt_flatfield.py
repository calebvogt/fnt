"""Flat-field correction for Mask Tracker: each camera's uneven lighting evened out before the
model (and the labeller) sees a frame.

A lamp over a box lights its centre and leaves its edges dark, and brightening the whole picture
blows the centre out. Each camera gets an illumination map: the median of frames sampled across
its videos, blurred until only the light's fall-off remains (the animals and the bedding move
between frames, the lamp does not). A frame is then multiplied by the map's mean over the map
(the gain) and stretched between a fixed black and white level (the 1st and 99.5th percentiles
of the corrected sample):

    out = clip((frame * gain - lo) / (hi - lo) * 255)

The gain, lo and hi are fixed per camera, so a video stays consistent from frame to frame.

A camera is the folder its videos are in (``A7_Ch1/clip.mp4`` -> ``A7_Ch1``). The maps are kept
small (the blur leaves nothing finer than ~1/16 of the frame) in ``project_config.json`` under
``"flatfield"`` and copied into each model's ``training_config.json``, like the ROI (mtt_roi):
the labelling window shows corrected frames, training exports corrected frames, and every way of
running the model corrects frames the same way. Training frames stay as they were cut from the
videos; the correction is applied when they are shown or used.

Greyscale (``"grey": true``): every frame is made grey before it is corrected. For infrared cameras
that switch to colour in daylight (a lid off, a bright afternoon), so the model never sees colour
that the night-time frames it learns from never have. Set with ``flatfield-build --grey``.

    python -m fnt.videoTracking.mask_tracker_cli flatfield-build --project <project> [--frames 40] [--grey]
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, Iterable, List, Optional

import cv2
import numpy as np

FLATFIELD_KEY = "flatfield"
GRID = (64, 36)                       # (w, h) of a stored gain map
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def camera_key(path: Optional[str]) -> str:
    """The camera a video (or a frame cut from it) belongs to: the folder it is in."""
    parts = [p for p in re.split(r"[\\/]", os.path.dirname(str(path or ""))) if p]
    return parts[-1] if parts else ""


@dataclass
class CameraFlat:
    gain: np.ndarray                  # float32 (GRID h, GRID w): mean(map) / map
    lo: float
    hi: float
    _cache: Dict = field(default_factory=dict, repr=False, compare=False)
    grey: bool = field(default=False, compare=False)   # set from the FlatField's "grey"

    def gain_at(self, h: int, w: int) -> np.ndarray:
        g = self._cache.get((h, w))
        if g is None:
            g = cv2.resize(self.gain.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            self._cache.clear()
            self._cache[(h, w)] = g
        return g

    def apply(self, img: np.ndarray) -> np.ndarray:
        """The corrected frame (uint8, same shape: grey, RGB or BGR); made grey first when the
        project's flat-field is greyscale."""
        if self.grey:
            img = to_grey(img)
        h, w = img.shape[:2]
        g = self.gain_at(h, w)
        if img.ndim == 3:
            g = g[:, :, None]
        scale = 255.0 / max(self.hi - self.lo, 1e-6)
        out = (img.astype(np.float32) * g - self.lo) * scale
        return np.clip(out, 0, 255).astype(np.uint8)

    def to_dict(self) -> Dict:
        return {"gain": np.round(self.gain, 4).tolist(), "lo": round(float(self.lo), 3),
                "hi": round(float(self.hi), 3)}

    @classmethod
    def from_dict(cls, d: Dict) -> "CameraFlat":
        return cls(gain=np.asarray(d["gain"], np.float32), lo=float(d["lo"]), hi=float(d["hi"]))


@dataclass
class FlatField:
    cameras: Dict[str, CameraFlat] = field(default_factory=dict)
    frames_per_camera: int = 0
    built: str = ""
    grey: bool = False                # every frame made grey first (IR cameras that turn colour by day)

    def __post_init__(self):
        self.set_grey(self.grey)

    def set_grey(self, on: bool) -> None:
        """Greyscale on or off, for every camera's correction (callers apply a camera's directly)."""
        self.grey = bool(on)
        for c in self.cameras.values():
            c.grey = self.grey

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> Optional["FlatField"]:
        if not d or not d.get("cameras"):
            return None
        return cls(cameras={str(k): CameraFlat.from_dict(v) for k, v in d["cameras"].items()},
                   frames_per_camera=int(d.get("frames_per_camera", 0)), built=str(d.get("built", "")),
                   grey=bool(d.get("grey", False)))

    def to_dict(self) -> Dict:
        d = {"cameras": {k: c.to_dict() for k, c in sorted(self.cameras.items())},
             "frames_per_camera": int(self.frames_per_camera), "built": self.built}
        if self.grey:
            d["grey"] = True
        return d

    def for_source(self, path: Optional[str]) -> Optional[CameraFlat]:
        """The correction for frames of the video at ``path``: its camera's map. When the source
        is unknown (no path) and there is only one camera, that one; else None (left as it is),
        or greyscale alone when the flat-field is grey."""
        key = camera_key(path)
        cam = self.cameras.get(key)
        if cam is None and not key and len(self.cameras) == 1:
            cam = next(iter(self.cameras.values()))
        if cam is None and self.grey:
            return GreyOnly()
        return cam

    def apply(self, img: np.ndarray, path: Optional[str]) -> np.ndarray:
        cam = self.for_source(path)
        if cam is None:
            return to_grey(img) if self.grey else img
        return cam.apply(img)

    def describe(self) -> str:
        return f"flat-field for {len(self.cameras)} camera(s)" + (", greyscale" if self.grey else "")


class GreyOnly(CameraFlat):
    """Greyscale and nothing else: a camera without a map in a grey flat-field."""

    def __init__(self):
        super().__init__(gain=np.ones((2, 2), np.float32), lo=0.0, hi=255.0, grey=True)

    def apply(self, img: np.ndarray) -> np.ndarray:
        return to_grey(img)


def to_grey(img: np.ndarray) -> np.ndarray:
    """A colour frame as grey, same shape (3 equal channels). The plain mean of the channels, so
    RGB and BGR frames give the same grey; a grey frame (equal channels) is unchanged."""
    if img.ndim != 3 or img.shape[2] < 3:
        return img
    c = img[:, :, :3]
    if (c[:, :, 0] == c[:, :, 1]).all() and (c[:, :, 1] == c[:, :, 2]).all():
        return img
    g = np.round(c.astype(np.float32).mean(axis=2)).astype(np.uint8)
    out = img.copy()
    out[:, :, 0] = out[:, :, 1] = out[:, :, 2] = g
    return out


# ----------------------------------------------------------------------- building
def build_camera(frames: Iterable[np.ndarray], sigma_frac: float = 1 / 16) -> CameraFlat:
    """A camera's correction from frames of it (grey or colour; ideally from many videos)."""
    grey = [f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    # A camera's folder can hold clips of another size (a recorder setting changed): the
    # map is made at the most common size; apply() scales it to any frame.
    sizes = [g.shape for g in grey]
    common = max(set(sizes), key=sizes.count)
    stack = np.stack([g for g in grey if g.shape == common]).astype(np.float32)
    h, w = stack.shape[1:]
    ill = cv2.GaussianBlur(np.median(stack, axis=0), (0, 0), max(1.0, w * sigma_frac))
    gain = float(ill.mean()) / np.maximum(ill, 1.0)
    lo, hi = np.percentile(stack * gain, [1, 99.5])
    return CameraFlat(gain=cv2.resize(gain, GRID, interpolation=cv2.INTER_AREA).astype(np.float32),
                      lo=float(lo), hi=float(hi))


def sample_frames(videos: List[str], n: int, seed: int = 0) -> List[np.ndarray]:
    """One grey frame from each of up to ``n`` of the videos (chosen at random, a random frame in
    the middle 80% of each)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(videos))[:n]
    out = []
    for i in order:
        cap = cv2.VideoCapture(videos[i])
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if count > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(rng.integers(count // 10, max(count // 10 + 1, count * 9 // 10))))
            ok, frame = cap.read()
        finally:
            cap.release()
        if ok and frame is not None:
            out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    return out


def camera_videos(source_videos: Iterable[str]) -> Dict[str, List[str]]:
    """{camera: every video in that camera's folder}, for the cameras of the given videos."""
    out: Dict[str, List[str]] = {}
    for v in source_videos:
        folder = os.path.dirname(str(v))
        cam = camera_key(v)
        if cam in out or not os.path.isdir(folder):
            continue
        out[cam] = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                          if f.lower().endswith(VIDEO_EXT))
    return out


def build(source_videos: Iterable[str], frames_per_camera: int = 40, seed: int = 0,
          log: Callable[[str], None] = print, preview=None) -> FlatField:
    """Maps for every camera the videos come from, each from frames across all its videos.
    ``preview``: a fnt.live_preview window shown each camera's middle frame before | after."""
    ff = FlatField(frames_per_camera=frames_per_camera, built=date.today().isoformat())
    cams = camera_videos(source_videos)
    for k, (cam, vids) in enumerate(cams.items()):
        if preview is not None:
            preview.status(f"Camera {k + 1} of {len(cams)}: {cam}", [f"reading frames from {len(vids)} video(s)"])
            preview.progress(k, len(cams), "cameras")
        frames = sample_frames(vids, frames_per_camera, seed)
        if len(frames) < 3:
            log(f"[flatfield] {cam}: only {len(frames)} readable frame(s); skipped")
            continue
        ff.cameras[cam] = c = build_camera(frames)
        if preview is not None:
            raw = frames[len(frames) // 2]
            preview.show(np.hstack([raw, c.apply(raw)]), force=True)
        centre, corner = c.gain[GRID[1] // 2, GRID[0] // 2], c.gain[1, 1]
        log(f"[flatfield] {cam}: {len(frames)} frames from {len(vids)} video(s); "
            f"centre {1 / centre:.2f}x / corner {1 / corner:.2f}x of the mean light")
    return ff


# ----------------------------------------------------------------------- files
def _config_path(project: str) -> str:
    return project if project.endswith(".json") else os.path.join(project, "project_config.json")


def project_sources(cfg: Dict) -> List[str]:
    """A project config's registered videos (source_videos, then video_paths)."""
    out = []
    for v in list(cfg.get("source_videos") or []) + list(cfg.get("video_paths") or []):
        p = v if isinstance(v, str) else (v or {}).get("path", "")
        if p:
            out.append(p)
    return list(dict.fromkeys(out))


def project_flatfield(project: str) -> Optional[FlatField]:
    try:
        with open(_config_path(project), encoding="utf-8") as fh:
            return FlatField.from_dict(json.load(fh).get(FLATFIELD_KEY))
    except (OSError, ValueError):
        return None


def save_project_flatfield(project: str, ff: Optional[FlatField]) -> None:
    """Write (or with None remove) the project's flat-field, keeping everything else in its config."""
    path = _config_path(project)
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    if ff is None:
        cfg.pop(FLATFIELD_KEY, None)
    else:
        cfg[FLATFIELD_KEY] = ff.to_dict()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    os.replace(tmp, path)


def model_flatfield(model: str) -> Optional[FlatField]:
    """The flat-field a model was trained with (``model``: its run folder or a weights file in it)."""
    d = model if os.path.isdir(model) else os.path.dirname(model)
    try:
        with open(os.path.join(d, "training_config.json"), encoding="utf-8") as fh:
            return FlatField.from_dict(json.load(fh).get(FLATFIELD_KEY))
    except (OSError, ValueError):
        return None
