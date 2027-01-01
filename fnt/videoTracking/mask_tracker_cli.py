"""Mask Tracker from the command line, without the GUI.

``python -m fnt.videoTracking.mask_tracker_cli extract-frames --project P --frames F.csv``
cuts the listed frames into the project's ``training_frames/`` under the names
the GUI gives them (``{video stem}_frame_{index:06d}.png``) and records each
video in the project's source registry, so the GUI links every frame back to
its video. ``--focus-out`` writes the frame names as a list for
``python -m fnt.videoTracking.mask_tracker_gui --project P --focus LIST``.

The CSV needs columns ``video`` (path) and ``frame`` (0-based index). Frames
already in ``training_frames/`` are kept, not rewritten. Run it while the
project is not open in the GUI: both write ``project_config.json``.

``track --videos V... --model M`` tracks every frame of whole videos in the
Mask Tracker window (the Inference tab, several videos at once with
``--parallel auto``), with every Inference setting as a flag;
``--settings-from`` repeats an earlier run's settings from its output folder.

``relink <output folders...>`` links finished runs again with the current
frame-to-frame linker from their saved detections, without re-detecting (see
:mod:`fnt.videoTracking.mtt_relink`).

``pack-session --project P --focus LIST --out DIR`` copies a focus list's frames
and labels into a portable session folder that opens as a project on any
machine with FNT; ``unpack-session --session S`` merges the labels made there
back into the project (see :mod:`fnt.videoTracking.mtt_portable`). Unpack while
the project is not open in the GUI: both write ``annotations.json``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from fnt import live_preview
from fnt.cli_run import plain_errors

#: Same as the GUI's extraction: lossless, fast to write.
PNG_LEVEL = 1


def resolve_project_config(project: str) -> str:
    """project_config.json for a project folder or the file itself."""
    path = project
    if os.path.isdir(path):
        path = os.path.join(path, "project_config.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no Mask Tracker project at {project}")
    return path


def project_of_model(model_dir: str) -> str:
    """The project a model run folder belongs to (``<project>/models/<run>``), or ""."""
    proj = os.path.dirname(os.path.dirname(os.path.normpath(model_dir)))
    return proj if os.path.isfile(os.path.join(proj, "project_config.json")) else ""


def _on_off(group, name: str, help_on: str, help_off: str) -> None:
    dest = name.replace("-", "_")
    group.add_argument(f"--{name}", dest=dest, action="store_true", default=None, help=help_on)
    group.add_argument(f"--no-{name}", dest=dest, action="store_false", help=help_off)


def _window_flag(parser, help_off: str) -> None:
    """``--no-window``, and ``--live-preview on|off`` for the same choice, as in the other commands."""
    parser.add_argument("--no-window", dest="no_window", action="store_true",
                        default=live_preview.default() == "off", help=help_off)
    parser.add_argument("--live-preview", dest="no_window", action=_OnOff, choices=["on", "off"],
                        help="off: the same as --no-window (default: on).")


class _OnOff(argparse.Action):
    def __call__(self, parser, ns, value, option=None):
        setattr(ns, self.dest, value == "off")


def add_inference_settings(g) -> None:
    """The Inference tab's settings as flags (shared by ``track`` and the
    window's ``--infer``). A flag not given keeps the tab's value, or the
    ``--settings-from`` run's."""
    g.add_argument("--settings-from", dest="settings_from", default=None, metavar="PATH",
                   help="Repeat an earlier run: a <video>_MaskTracker folder or its "
                        "run_settings.json (model and settings; flags given here win).")
    g.add_argument("--parallel", default=None, metavar="N",
                   help="Track several videos at once: N of them, or 'auto'.")
    g.add_argument("--max-objects", dest="max_objects", type=int, default=None,
                   help="Max objects per frame (0 = unlimited).")
    g.add_argument("--conf", type=float, default=None, help="Confidence threshold.")
    g.add_argument("--max-disappear", dest="max_disappear", default=None, metavar="N", type=_disappear,
                   help="Analysed frames a track may go undetected before it ends: 'auto' (bytetrack: 5, "
                        "never with --max-objects 1; centroid: never), 'never' or N.")
    g.add_argument("--frame-step", dest="frame_step", type=int, default=None, metavar="N",
                   help="Detect and track every Nth frame (1 = every frame). Frame numbers "
                        "and times stay the video's; e.g. 3 on 30 fps video = 10 per second.")
    _on_off(g, "activity-gate",
            "Run the model only where the video moves (read from the MP4's frame sizes): every "
            "analysed frame of busy seconds, a few a second of uncertain ones, the keyframes "
            "elsewhere; other analysed frames hold the last detections (trajectories: held = 1). "
            "With --frame-step 3 on 30 fps video, 10 per second where animals move.",
            "Run the model on every analysed frame.")
    g.add_argument("--activity-hi", dest="activity_hi", type=float, default=None, metavar="X",
                   help="Activity gate: a second is busy above X times its camera's still level "
                        "(default 2).")
    g.add_argument("--activity-lo", dest="activity_lo", type=float, default=None, metavar="X",
                   help="Activity gate: uncertain above X (default 1.3).")
    g.add_argument("--activity-low-fps", dest="activity_low_fps", type=float, default=None,
                   metavar="F", help="Activity gate: frames a second in uncertain seconds (default 2).")
    g.add_argument("--iou", type=float, default=None, help="IoU threshold for matching.")
    g.add_argument("--matching", choices=["hungarian", "greedy"], default=None,
                   help="Assignment for the centroid linker.")
    add_linker_settings(g)
    g.add_argument("--resolution", default=None, metavar="PX",
                   help="Inference size: 'trained' or 256/384/512/640/800.")
    g.add_argument("--infer-device", dest="infer_device", default=None,
                   choices=["auto", "cpu", "cuda", "mps"], help="Device for inference.")
    _on_off(g, "masks", "Predict masks (centroids from the mask).", "Boxes only.")
    _on_off(g, "tracked-video", "Write the annotated video.", "No annotated video.")
    _on_off(g, "save-masks", "Save every frame's masks for proofreading.", "Don't.")
    _on_off(g, "preview", "Show the tracking preview.", "No preview.")
    g.add_argument("--classifier", default=None, metavar="DIR",
                   help="Behavior classifier folder ('none' to turn classification off).")
    g.add_argument("--nc-threshold", dest="nc_threshold", type=float, default=None)
    g.add_argument("--cls-window", dest="cls_window", type=int, default=None)
    g.add_argument("--min-bout", dest="min_bout", type=int, default=None)
    g.add_argument("--uncertain-gap", dest="uncertain_gap", type=float, default=None)
    g.add_argument("--quit-when-done", dest="quit_when_done", action="store_true",
                   help="Close the window when the run ends.")


def add_linker_settings(g) -> None:
    """How each frame's detections join tracks (shared by ``track`` and ``relink``)."""
    g.add_argument("--linker", choices=["bytetrack", "centroid"], default=None,
                   help="bytetrack (default): centroid distance + mask overlap, two passes by "
                        "confidence, Kalman motion. centroid: the linker before 2026-11-20.")
    g.add_argument("--gate-px", dest="gate_px", type=float, default=None, metavar="PX",
                   help="bytetrack: farthest an animal moves per video frame, px (x frame step); "
                        "0 = auto (half the animal size, at least 1.2%% of the frame diagonal).")
    g.add_argument("--two-pass-conf", dest="two_pass_conf", type=float, default=None, metavar="C",
                   help="bytetrack: detections below C only continue tracks; 0 = auto, -1 = one pass.")
    g.add_argument("--iou-weight", dest="iou_weight", type=float, default=None, metavar="W",
                   help="bytetrack: weight of mask overlap in the cost (0 = distance only).")
    g.add_argument("--motion", choices=["kalman", "none"], default=None,
                   help="bytetrack: predict where each animal is next (kalman) or not.")
    _on_off(g, "takeover", "At the object limit an unmatched detection continues the nearest free "
                           "track (default for centroid and --max-objects 1).",
            "Never: an unmatched detection starts a track.")


#: (flag, dest) of add_inference_settings's value flags, for settings_argv.
_VALUE_FLAGS = [("--settings-from", "settings_from"), ("--parallel", "parallel"),
                ("--max-objects", "max_objects"), ("--conf", "conf"),
                ("--max-disappear", "max_disappear"), ("--frame-step", "frame_step"),
                ("--iou", "iou"),
                ("--matching", "matching"), ("--resolution", "resolution"),
                ("--infer-device", "infer_device"), ("--classifier", "classifier"),
                ("--nc-threshold", "nc_threshold"), ("--cls-window", "cls_window"),
                ("--min-bout", "min_bout"), ("--uncertain-gap", "uncertain_gap"),
                ("--linker", "linker"), ("--gate-px", "gate_px"), ("--two-pass-conf", "two_pass_conf"),
                ("--iou-weight", "iou_weight"), ("--motion", "motion"),
                ("--activity-hi", "activity_hi"), ("--activity-lo", "activity_lo"),
                ("--activity-low-fps", "activity_low_fps")]
_ON_OFF_FLAGS = [("masks", "masks"), ("tracked-video", "tracked_video"),
                 ("save-masks", "save_masks"), ("preview", "preview"), ("takeover", "takeover"),
                 ("activity-gate", "activity_gate")]
#: --activity-* flag dest -> frame_activity setting.
_ACTIVITY = {"activity_hi": "hi", "activity_lo": "lo", "activity_low_fps": "low_fps"}


def settings_argv(args) -> List[str]:
    """The inference settings given in ``args``, as flags again."""
    out: List[str] = []
    for flag, dest in _VALUE_FLAGS:
        v = getattr(args, dest, None)
        if v is not None:
            out += [flag, str(v)]
    for name, dest in _ON_OFF_FLAGS:
        v = getattr(args, dest, None)
        if v is not None:
            out.append(f"--{name}" if v else f"--no-{name}")
    if getattr(args, "quit_when_done", False):
        out.append("--quit-when-done")
    return out


def inference_settings(args) -> Dict:
    """The settings asked for: ``--settings-from``'s, then the flags given.

    Keys follow MaskInferenceConfig, plus create_tracked_video, show_preview,
    parallel, classifier_dir (None: off) and its four settings, and model_dir
    (from --settings-from). Only keys with a value are present.
    """
    out: Dict = {}
    if getattr(args, "settings_from", None):
        from .mtt_runs import read_run_settings
        rec = read_run_settings(args.settings_from)
        out.update(rec.get("settings", {}))
        out.pop("model_path", None)
        # Runs recorded before the linker setting existed used the centroid linker.
        out.setdefault("linker", "centroid")
        out["create_tracked_video"] = rec.get("create_tracked_video", True)
        out["classifier_dir"] = rec.get("classifier")
        out.update(rec.get("classifier_settings") or {})
        out["model_dir"] = rec.get("model_dir")
    flags = {
        "max_objects": "max_detections", "conf": "confidence_threshold",
        "iou": "iou_match_threshold", "matching": "matching_algorithm",
        "infer_device": "device", "masks": "use_masks", "tracked_video": "create_tracked_video",
        "save_masks": "save_masks", "preview": "show_preview", "nc_threshold": "nc_threshold",
        "cls_window": "cls_window", "min_bout": "min_bout", "uncertain_gap": "uncertain_gap",
        "frame_step": "frame_step", "linker": "linker", "gate_px": "gate_px",
        "two_pass_conf": "two_pass_conf", "iou_weight": "iou_weight", "motion": "motion",
        "takeover": "takeover",
    }
    for a, k in flags.items():
        v = getattr(args, a, None)
        if v is not None:
            out[k] = v
    on = getattr(args, "activity_gate", None)
    given = {k: getattr(args, a) for a, k in _ACTIVITY.items() if getattr(args, a, None) is not None}
    if on is False:
        out["activity_gate"] = None
    elif on or given:                   # an --activity-* value turns the gate on
        out["activity_gate"] = {**(out.get("activity_gate") or {}), **given}
    md = getattr(args, "max_disappear", None)
    if md is not None:
        m = str(md).lower()
        out["max_disappeared_frames"] = 0 if m == "never" else (-1 if m == "auto" else int(md))
    res = getattr(args, "resolution", None)
    if res is not None:
        out["inference_size"] = 0 if str(res).lower() == "trained" else int(str(res).rstrip("px"))
    cls = getattr(args, "classifier", None)
    if cls is not None:
        out["classifier_dir"] = None if cls.lower() == "none" else cls
    par = getattr(args, "parallel", None)
    if par is not None:
        if par != "auto" and not str(par).isdigit():
            raise ValueError("--parallel takes a number or 'auto'")
        out["parallel"] = par
    return out


def relink_folders(items: List[str]) -> List[str]:
    """``<video>_MaskTracker`` folders with a track, from folders (themselves or
    searched recursively, leaving out _TO_DELETE_tracking) and .txt lists."""
    out: List[str] = []

    def is_run(d):
        return os.path.isdir(d) and any(
            n.endswith("_tracks.h5") or n == "trajectories.csv" for n in os.listdir(d))

    def add(p):
        p = p.strip().strip('"')
        if not p:
            return
        p = os.path.normpath(p)
        if p.lower().endswith(".txt") and os.path.isfile(p):
            with open(p, encoding="utf-8-sig") as fh:
                for ln in fh:
                    if ln.strip() and not ln.strip().startswith("#"):
                        add(ln)
            return
        if p.endswith("_MaskTracker") and is_run(p):
            out.append(p)
            return
        if os.path.isdir(p):
            for root, dirs, _ in os.walk(p):
                dirs[:] = sorted(d for d in dirs if d != "_TO_DELETE_tracking")
                for d in list(dirs):
                    if d.endswith("_MaskTracker") and is_run(os.path.join(root, d)):
                        out.append(os.path.join(root, d))
                        dirs.remove(d)
    for it in items:
        add(it)
    return list(dict.fromkeys(out))


def frame_name(video: str, index: int, stem: Optional[str] = None) -> str:
    """The training-frame filename the GUI gives frame ``index`` of ``video``."""
    return f"{stem or Path(video).stem}_frame_{int(index):06d}.png"


def read_frame_list(path: str) -> List[Tuple[str, int]]:
    """(video, frame) pairs from a CSV with columns ``video`` and ``frame``."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if rows and not {"video", "frame"} <= set(rows[0]):
        raise ValueError(f"{path}: needs columns 'video' and 'frame'")
    return [(r["video"], int(float(r["frame"]))) for r in rows]


def _extract_video(video: str, indices: List[int], out_dir: str,
                   stem: Optional[str] = None, on_frame=None) -> Tuple[List[str], List[str]]:
    """Write the listed frames of one video; returns (frame names, problems).
    ``on_frame(name, picture)`` is called with each frame written."""
    import cv2
    names, problems = [], []
    todo = []
    for idx in sorted(set(indices)):
        name = frame_name(video, idx, stem)
        if os.path.exists(os.path.join(out_dir, name)):
            names.append(name)
        else:
            todo.append((idx, name))
    if not todo:
        return names, problems
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return names, problems + [f"cannot open {video}"]
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx, name in todo:
            if total and idx >= total:
                problems.append(f"{os.path.basename(video)}: frame {idx} beyond {total}")
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                problems.append(f"{os.path.basename(video)}: frame {idx} unreadable")
                continue
            cv2.imwrite(os.path.join(out_dir, name), frame,
                        [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])
            names.append(name)
            if on_frame is not None:
                on_frame(name, frame)
    finally:
        cap.release()
    return names, problems


def register_source_videos(config_path: str, videos: List[str]) -> int:
    """Append videos to the project's ``source_videos`` registry (no duplicates)."""
    with open(config_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    reg = list(cfg.get("source_videos", []))
    have = set(reg)
    added = [v for v in dict.fromkeys(videos) if v not in have]
    if added:
        cfg["source_videos"] = reg + added
        tmp = config_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2)
        os.replace(tmp, config_path)
    return len(added)


def extract_frames(project: str, pairs: List[Tuple[str, int]], workers: int = 4, preview=None) -> Dict:
    """Cut ``pairs`` into ``project``/training_frames; register their videos.

    Returns {"frames": names in input order, "problems": [...], "registered": n}.
    """
    config_path = resolve_project_config(project)
    out_dir = os.path.join(os.path.dirname(config_path), "training_frames")
    os.makedirs(out_dir, exist_ok=True)
    by_video: Dict[str, List[int]] = {}
    for video, idx in pairs:
        by_video.setdefault(video, []).append(idx)
    from .mtt_roi import frame_stem
    with open(config_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    known = [v for v in list(cfg.get("source_videos") or []) + list(cfg.get("video_paths") or [])
             if isinstance(v, str)] + list(by_video)
    stems = {v: frame_stem(v, known) for v in by_video}
    written, problems = set(), []
    last = []                                       # the newest frame, left here by the reading threads

    def on_frame(name, img):
        last[:] = [(name, img)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_extract_video, v, ix, out_dir, stems[v], on_frame if preview is not None else None)
                for v, ix in by_video.items()}
        n_videos = len(futs)
        while futs:
            done, futs = concurrent.futures.wait(futs, timeout=0.2 if preview is not None else None,
                                                 return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                names, probs = fut.result()
                written.update(names)
                problems.extend(probs)
            if preview is not None:
                if last and preview.due():
                    preview.show(last[0][1])
                    preview.status(last[0][0], [f"{len(written)} frames written, {len(problems)} problem(s)"])
                preview.progress(n_videos - len(futs), n_videos, "videos")
                preview.pump()
    ok_videos = [v for v in by_video
                 if any(frame_name(v, i, stems[v]) in written for i in by_video[v])]
    registered = register_source_videos(config_path, ok_videos)
    ordered = [n for n in (frame_name(v, i, stems[v]) for v, i in pairs) if n in written]
    return {"frames": list(dict.fromkeys(ordered)), "problems": problems,
            "registered": registered}


def _disappear(text: str) -> str:
    """auto, never or a number of frames."""
    if text.lower() in ("auto", "never") or text.isdigit():
        return text
    raise argparse.ArgumentTypeError(f"{text!r} is not 'auto', 'never' or a number of frames")


def _tiles(text: str):
    """COLSxROWS."""
    try:
        cols, rows = (int(v) for v in text.lower().split("x"))
        if cols > 0 and rows > 0:
            return cols, rows
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"{text!r} is not COLSxROWS, e.g. 4x3")


def _parser():
    p = argparse.ArgumentParser(prog="mask-tracker-cli",
                                description="FNT Mask Tracker without the GUI.")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract-frames",
                       help="Cut listed video frames into a project's training_frames/.")
    e.add_argument("--project", required=True,
                   help="Project folder or its project_config.json.")
    e.add_argument("--frames", required=True,
                   help="CSV with columns video (path) and frame (0-based index).")
    e.add_argument("--focus-out", default="",
                   help="Write the frame names here, one per line, for --focus.")
    e.add_argument("--workers", type=int, default=4,
                   help="Videos read in parallel (default 4).")
    live_preview.add_argument(e)
    b = sub.add_parser("infer-videos",
                       help="Segment every Nth frame of whole videos with a trained model; "
                            "one <video>_masks.h5 per video (resumes where it stopped).")
    b.add_argument("--model", required=True, help="Model run folder (or a .pt file).")
    b.add_argument("--videos", nargs="+", required=True,
                   help="Video files, folders (searched recursively) and/or .txt lists.")
    b.add_argument("--step", type=int, default=250,
                   help="Every Nth frame (default 250: one keyframe per 16.7 s at 15 fps).")
    b.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25).")
    b.add_argument("--imgsz", type=int, default=None,
                   help="Input size (default: the model's training size).")
    b.add_argument("--device", "--infer-device", default="", help="e.g. 0 or cpu (default: auto).")
    b.add_argument("--order", choices=["coarse", "name"], default="coarse",
                   help="coarse (default): spread over every folder and camera from the "
                        "start, so a stopped run is an even sample; name: alphabetical.")
    _window_flag(b, "Run without the progress window (log to the console).")
    b.add_argument("--gate", "--activity-gate", dest="gate", action="store_true",
                   help="Choose frames by activity instead of --step: every frame where something "
                        "moves, a few a second where it may, keyframes elsewhere (MP4/MOV; read "
                        "from each file's frame sizes, see frame_activity).")
    b.add_argument("--gate-hi", "--activity-hi", dest="gate_hi", type=float, default=None,
                   help="Moving: a second's frames this many times the camera's still level (default 2).")
    b.add_argument("--gate-lo", "--activity-lo", dest="gate_lo", type=float, default=None,
                   help="Uncertain above this ratio (default 1.3).")
    b.add_argument("--gate-pad", type=float, default=None,
                   help="Seconds added before and after each moving second (default 1).")
    b.add_argument("--gate-low-fps", "--activity-low-fps", dest="gate_low_fps", type=float, default=None,
                   help="Frames a second in uncertain seconds (default 2).")
    b.add_argument("--gate-busy-fps", type=float, default=None,
                   help="Frames a second in moving seconds (default: every frame).")
    q = sub.add_parser("predict-frames",
                       help="Predict a project's unreviewed frames with a trained model and save the "
                            "masks as pending predictions for review (the window's Predict, headless).")
    q.add_argument("--project", required=True, help="Project folder or its project_config.json.")
    q.add_argument("--model", required=True, help="Model run folder.")
    q.add_argument("--focus", default=None,
                   help="Only these frames (a focus list, one name per line); default all.")
    q.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25).")
    q.add_argument("--max-det", type=int, default=100, help="At most this many masks per frame.")
    q.add_argument("--device", default="auto",
                   help="auto (default), cpu (leaves the GPU to another job) or cuda.")
    live_preview.add_argument(q)
    f_ = sub.add_parser("flatfield-build",
                        help="Even out each camera's uneven lighting: build a flat-field map per camera "
                             "(the folder of the project's videos) and save it in the project; the "
                             "labelling window, training and every prediction then use it.")
    f_.add_argument("--project", required=True, help="Project folder or its project_config.json.")
    f_.add_argument("--frames", type=int, default=40,
                    help="Frames per camera, each from a different video (default 40).")
    f_.add_argument("--seed", type=int, default=0, help="Which videos and frames are sampled.")
    f_.add_argument("--clear", action="store_true", help="Remove the project's flat-field instead.")
    f_.add_argument("--grey", action="store_true",
                    help="Also make every frame grey first (IR cameras that turn colour by day).")
    live_preview.add_argument(f_)
    g_ = sub.add_parser("flatfield-grey",
                        help="Turn greyscale on (or with --off, off) for the project's existing flat-field: "
                             "every frame is made grey before it is corrected, in the labelling window, "
                             "training and every prediction. The maps are kept.")
    g_.add_argument("--project", required=True, help="Project folder or its project_config.json.")
    g_.add_argument("--off", action="store_true", help="Keep frames in colour again.")
    w = sub.add_parser("behavior-window",
                       help="Masks on every frame of a stretch of video, tracks, mask-first pose and "
                            "candidate behaviour bouts (tracks.h5, tracks/pairs/bouts CSVs).")
    w.add_argument("--model", default=None,
                   help="Model run folder (or a .pt file); not needed with --detector motion.")
    w.add_argument("--video", required=True)
    w.add_argument("--start", type=int, default=0, help="First frame (default 0).")
    w.add_argument("--seconds", type=float, default=60.0, help="Length (default 60 s).")
    w.add_argument("--out", required=True, help="Output folder.")
    w.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25).")
    w.add_argument("--imgsz", type=int, default=None,
                   help="Input size (default: the model's training size).")
    w.add_argument("--device", default="", help="e.g. 0 or cpu (default: auto).")
    w.add_argument("--crops", type=int, default=0,
                   help="Also save nose-up body crops of this size (px) for embeddings.")
    w.add_argument("--detector", choices=["model", "motion", "both"], default="model",
                   help="Where the animals come from: the mask model (default); motion particles (a fixed "
                        "camera, moving animals only, no model needed); or both, the model's masks plus the "
                        "moving animals it missed.")
    w.add_argument("--body-px", dest="body_px", type=float, default=None,
                   help="With --detector motion/both: body length in pixels (default: guessed from the video).")
    live_preview.add_argument(w)
    mc = sub.add_parser("motion-chases",
                        help="Count chases in fixed-camera video with no model: moving animals are found as "
                             "motion particles and a chase is one running the trail another just ran.")
    mc.add_argument("--videos", nargs="*", default=[], help="Video files (each from --start for --seconds).")
    mc.add_argument("--windows", default=None, metavar="CSV",
                    help="Stretches to count instead: columns video, start_s, dur_s; other columns "
                         "(trial, night, ...) are carried to the outputs.")
    mc.add_argument("--start", type=float, default=0.0, help="With --videos: start, seconds (default 0).")
    mc.add_argument("--seconds", type=float, default=None, help="With --videos: length (default: to the end).")
    mc.add_argument("--out", required=True, help="Output folder (chases.csv, windows.csv, bouts.csv, tracks).")
    mc.add_argument("--body-px", dest="body_px", type=float, default=None,
                    help="Body length, nose to tail base, in pixels (default: guessed from each camera).")
    mc.add_argument("--scene", choices=["open", "box"], default="open",
                    help="open: an arena, chases leave a trail (default). box: a small box with one way out, "
                         "two animals run and leave together.")
    mc.add_argument("--roi", default=None, metavar="PROJECT_OR_MODEL",
                    help="Look only inside this Mask Tracker project's (or model's) ROI.")
    mc.add_argument("--exclude", action="append", default=[], metavar="X0,Y0,X1,Y1",
                    help="A box to ignore, in pixels (a burned-in clock); may be given more than once.")
    mc.add_argument("--no-tracks", dest="no_tracks", action="store_true",
                    help="Do not write each window's tracks (the review window then shows the whole frame).")
    mc.add_argument("--clips", action="store_true",
                    help="Afterwards, write the films for checking the count by eye (see chase-clips).")
    mc.add_argument("--threads", type=int, default=None,
                    help="Processor threads for the picture work (default: all). Give 1 when several runs share the "
                         "machine: the tracks are the same and each run costs about a third less processor time.")
    mc.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="Where the background picture is worked out: auto (default) uses an NVIDIA graphics card "
                         "if there is one, cpu leaves the card to another job. The tracks are the same.")
    live_preview.add_argument(mc)
    rc = sub.add_parser("recount-chases",
                        help="Count a motion-chases folder again from its saved tracks, with the rules as they are "
                             "now (no video is read): for trying a change of rule on stretches already tracked.")
    rc.add_argument("--chases", required=True, help="The motion-chases output folder.")
    rc.add_argument("--out", required=True, help="Folder for the new chases.csv, windows.csv, bouts.csv.")
    nc = sub.add_parser("name-chases",
                        help="Name the animals in a motion-chases folder's chases from their UWB tags (see "
                             "chase_names.json in the Mask Tracker docs).")
    nc.add_argument("--config", required=True, metavar="JSON", help="chase_names.json: the chases, the UWB file, start points.")
    nc.add_argument("--sure", type=float, default=6.0, metavar="NATS",
                    help="Margin both names need for a chase to count as named (default 6).")
    nc.add_argument("--calibrate-only", dest="calibrate_only", action="store_true",
                    help="Fit the clocks and the floor map, then stop.")
    nc.add_argument("--recalibrate", action="store_true", help="Fit them again, even if calibration.json is there.")
    nc.add_argument("--sample", type=int, default=0, metavar="N", help="Name only N chases, drawn at random.")
    nc.add_argument("--shift", type=float, default=0.0, metavar="S",
                    help="A chance check: move the UWB clock by S seconds (420, say). Hardly any chase should be named then.")
    nc.add_argument("--parts", action="store_true",
                    help="Also write the names given by the pings before, after and during each chase alone.")
    nc.add_argument("--workers", type=int, default=None, help="Processes (default: half the cores, at most 6).")
    live_preview.add_argument(nc)
    ll = sub.add_parser("location-ledger",
                        help="Which animal is in which box, second by second, from UWB tags and the boxes' counted "
                             "videos together (see ledger.json in the Mask Tracker docs).")
    ll.add_argument("--config", required=True, metavar="JSON", help="ledger.json: the UWB file, the boxes, their videos.")
    ll.add_argument("--workers", type=int, default=None, help="Processes (default: half the cores, at most 4).")
    live_preview.add_argument(ll)
    so = sub.add_parser("social-contacts",
                        help="Who huddles with whom and for how long, from the boxes' contact groups and the location "
                             "ledger (run location-ledger first).")
    so.add_argument("--config", required=True, metavar="JSON", help="The ledger.json that location-ledger ran on.")
    live_preview.add_argument(so)
    rb = sub.add_parser("rest-bouts",
                        help="When animals, alone or piled up, lie still, how long and how curled up, from the saved masks. "
                             "With --config also by animal (run location-ledger first).")
    rb.add_argument("folders", nargs="*", metavar="FOLDER", help="_MaskTracker folders (tracked with --save-masks), or folders of them.")
    rb.add_argument("--config", default=None, metavar="JSON", help="The ledger.json that location-ledger ran on: does its cameras' "
                                                                  "folders and gives each animal its rest.")
    rb.add_argument("--still", type=float, default=None, metavar="SHARE",
                    help="An outline that changes by less than this share in a second lies still (default 0.05).")
    rb.add_argument("--reuse", action="store_true", help="Keep the tables of videos done since they were tracked (made with "
                                                         "the --still of that run): quick with --config after a run on the folders.")
    live_preview.add_argument(rb)
    lc = sub.add_parser("learn-caps",
                        help="Teach a small network to tell the animals by the mark they wear (an ID on a head cap, a bleached "
                             "pattern), from moments when the UWB tags put one animal alone in a box. No hand labels.")
    lc.add_argument("--config", required=True, metavar="JSON", help="caps.json: the UWB file, the boxes, their videos, a "
                                                                    "Mask Tracker model (see the Mask Tracker docs).")
    lc.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    live_preview.add_argument(lc)
    rd = sub.add_parser("read-caps", help="Read the marks of tracked animals with a reader made by learn-caps.")
    rd.add_argument("folders", nargs="+", metavar="FOLDER", help="_MaskTracker folders (tracked with --save-masks), or folders of them.")
    rd.add_argument("--reader", required=True, metavar="FOLDER", help="The out folder of learn-caps.")
    rd.add_argument("--every", type=float, default=2.0, metavar="S", help="Read each animal every S seconds (default 2).")
    rd.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    live_preview.add_argument(rd)
    cf = sub.add_parser("confirm-chases",
                        help="Look at each chase of a motion-chases folder with a mask model and keep those in which "
                             "two animals move (motion alone can take one animal for two).")
    cf.add_argument("--chases", required=True, metavar="FOLDER", help="A motion-chases output folder.")
    cf.add_argument("--model", required=True, metavar="FOLDER", help="A Mask Tracker model trained on these cameras.")
    cf.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    cf.add_argument("--conf", type=float, default=0.25, help="Confidence from which an outline counts (default 0.25).")
    cf.add_argument("--frames", type=int, default=45, help="Most frames looked at around a chase, ten a second (default 45).")
    cf.add_argument("--least", type=int, default=2, help="Frames that must show two moving animals (default 2).")
    fi = sub.add_parser("find-fights",
                        help="List the moments in a motion-chases folder that could be fights (two animals locked together "
                             "and moving hard), the most violent first, for checking by eye.")
    fi.add_argument("--chases", required=True, metavar="FOLDER", help="A motion-chases output folder (tracked since 2026-12-30).")
    fi.add_argument("--out", default=None, help="Output folder (default: the same folder).")
    fi.add_argument("--from", dest="since", default=None, metavar="TIME", help="Only stretches that start from this camera clock time ...")
    fi.add_argument("--to", dest="until", default=None, metavar="TIME", help="... to this one.")
    fi.add_argument("--top", type=int, default=0, metavar="N", help="Put only the N best in the review list (default: all).")
    live_preview.add_argument(fi)
    mb = sub.add_parser("motion-behaviors",
                        help="Basic behaviours from the tracks of a motion-chases folder: run, dart, walk, pause, "
                             "approach, leave, near, follow, chase. No model, no labels.")
    mb.add_argument("--tracks", required=True, metavar="FOLDER",
                    help="A motion-chases output folder (windows.csv and the tracks, beside it or one folder down).")
    mb.add_argument("--out", default=None, help="Output folder (default: the tracks folder).")
    mb.add_argument("--species", choices=["default", "vole", "mouse"], default="default",
                    help="Whose settings to use; written into the outputs (species column, behavior_settings.json).")
    mb.add_argument("--review", type=int, default=0, metavar="N",
                    help="Also write behavior_bouts.csv: N bouts of each kind, drawn at random, for the review window.")
    mb.add_argument("--review-kinds", dest="review_kinds", nargs="*", default=[],
                    help="Kinds to draw for --review (default: approach leave near follow chase).")
    mb.add_argument("--seed", type=int, default=0, help="Seed for the --review draw (default 0).")
    live_preview.add_argument(mb)

    cc = sub.add_parser("chase-clips",
                        help="Films of the chases motion-chases counted, for checking them by eye: a reel of "
                             "every chase with tracks drawn, the same as a wall of looping tiles, and "
                             "(--explain) a few chases in four panels showing how each was found.")
    cc.add_argument("--chases", required=True, help="A motion-chases output folder, or its chases.csv.")
    cc.add_argument("--out", default=None, help="Folder for the films (default: the chases' folder).")
    cc.add_argument("--pad", type=float, default=2.0, help="Seconds shown before and after a chase (default 2).")
    cc.add_argument("--tiles", type=_tiles, default="4x3", metavar="COLSxROWS", help="Tiles per screen (default 4x3).")
    cc.add_argument("--max", dest="limit", type=int, default=None, help="Only the first so many chases.")
    cc.add_argument("--add-pairs", dest="add_pairs", action="store_true",
                    help="First fill the pairs column of a folder counted before there was one (from its tracks), "
                         "so the review window marks the two animals of every part of a chase.")
    cc.add_argument("--speed", action="store_true",
                    help="Under each reel clip, the chaser's and the chased animal's speed against time.")
    cc.add_argument("--no-reel", dest="no_reel", action="store_true", help="Skip chase_reel.mp4.")
    cc.add_argument("--no-tiles", dest="no_tiles", action="store_true", help="Skip chase_tiles.mp4.")
    cc.add_argument("--explain", type=int, default=0, metavar="N",
                    help="Also write chase_explained.mp4 with this many chases in four panels.")
    cc.add_argument("--explain-ids", dest="explain_ids", type=int, nargs="*", default=[],
                    help="The chases to explain, by number (bout_id), instead of a spread of N.")
    cc.add_argument("--body-px", dest="body_px", type=float, default=None,
                    help="Body length in pixels (default: as counted, from windows.csv).")
    cc.add_argument("--roi", default=None, metavar="PROJECT_OR_MODEL",
                    help="With --explain: the ROI the chases were counted with.")
    cc.add_argument("--exclude", action="append", default=[], metavar="X0,Y0,X1,Y1",
                    help="With --explain: the boxes that were ignored.")
    live_preview.add_argument(cc)
    s_ = sub.add_parser("behavior-session",
                        help="Pool windows' candidate bouts into one behavior_review session CSV.")
    s_.add_argument("--bouts", nargs="+", required=True, help="*_bouts.csv files.")
    s_.add_argument("--out", required=True, help="Session CSV to write.")
    s_.add_argument("--per-kind", type=int, default=0,
                    help="Keep at most this many bouts of each kind, taken in turn from the windows.")
    r_ = sub.add_parser("behavior-rebout",
                        help="Rebuild windows' candidate bouts with the current rules from their saved "
                             "tracks and pairs CSVs (no detection).")
    r_.add_argument("--bouts", nargs="+", required=True, help="*_bouts.csv files to rewrite.")
    k_ = sub.add_parser("pack-session",
                        help="Copy a focus list's frames and labels into a portable session folder "
                             "(e.g. on OneDrive) that opens as a project on any machine with FNT.")
    k_.add_argument("--project", required=True, help="Project folder or its project_config.json.")
    k_.add_argument("--focus", required=True, help="Focus list: frame names, one per line.")
    k_.add_argument("--out", required=True, help="Folder the session folder goes into.")
    k_.add_argument("--name", default=None, help="Session folder name (default: project + time).")
    k_.add_argument("--note", default="", help="A line for the README (what to do).")
    u_ = sub.add_parser("unpack-session",
                        help="Merge a session's labels back into its project, frame by frame.")
    u_.add_argument("--session", required=True, help="The session folder.")
    u_.add_argument("--project", default=None,
                    help="Merge into this project instead of the one it was packed from.")
    u_.add_argument("--force", action="store_true",
                    help="Overwrite frames whose labels changed in the project since packing.")
    u_.add_argument("--dry-run", action="store_true", help="Report what would merge; write nothing.")
    t_ = sub.add_parser("track",
                        help="Track every frame of whole videos in the Mask Tracker window (the "
                             "Inference tab): trajectories, annotated video, masks; several at "
                             "once with --parallel auto.")
    t_.add_argument("--videos", nargs="+", required=True,
                    help="Video files, folders (searched recursively; output folders are "
                         "skipped) and/or .txt lists.")
    t_.add_argument("--model", default=None,
                    help="Model run folder (default: --settings-from's model).")
    t_.add_argument("--project", default=None,
                    help="Project to open (default: the one the model folder is in).")
    t_.add_argument("--redo", action="store_true",
                    help="Track videos that already have a track too: the files tracking wrote in each "
                         "<video>_MaskTracker folder are moved to _TO_DELETE_tracking/ first (not deleted); the "
                         "folder and other tools' files in it (the ROI Tool's drawing) stay.")
    add_inference_settings(t_.add_argument_group("settings"))
    l_ = sub.add_parser("relink",
                        help="Link finished runs again with the current linker, without re-detecting: "
                             "reads each <video>_MaskTracker folder's saved detections and writes its "
                             "trajectories and mask store anew (old outputs to _TO_DELETE_tracking/).")
    l_.add_argument("folders", nargs="+",
                    help="<video>_MaskTracker folders, folders holding them (searched recursively) "
                         "and/or .txt lists of them.")
    l_.add_argument("--tracked-video", dest="tracked_video", action="store_true",
                    help="Draw the tracked video again from the source video (slow); otherwise the old "
                         "one, showing the old ids, moves aside with the other outputs.")
    _window_flag(l_, "Print progress here instead of showing the progress window.")
    l_.add_argument("--max-disappear", dest="max_disappear", default=None, metavar="N", type=_disappear,
                    help="'auto' (default), 'never' or N analysed frames.")
    add_linker_settings(l_.add_argument_group("linker"))
    x_ = sub.add_parser("exits",
                        help="Draw each camera's exits (the openings in the wall where animals come and go) on its "
                             "median frame; saved as exits.json in each video folder.")
    x_.add_argument("--videos", nargs="+", required=True,
                    help="Video files and/or folders (searched recursively).")
    x_.add_argument("--focus", default=None,
                    help="Text file of folder/camera names (e.g. T001_PAH/CAM14), one per line, "
                         "shown first among the unchecked.")
    xs = sub.add_parser("exits-suggest",
                        help="Propose each camera's exits from where its tracks start and end (tracked videos "
                             "needed), optionally checked against UWB; confirm them with 'exits'.")
    xs.add_argument("--videos", nargs="+", required=True,
                    help="Tracked video files and/or folders (searched recursively).")
    xs.add_argument("--preview", default=None, metavar="DIR",
                    help="Write a picture per camera here: its median frame, the exits shaded, track starts "
                         "(green) and ends (magenta).")
    xs.add_argument("--write", action="store_true",
                    help="Save the proposals to exits.json (source 'auto'); exits a person checked are kept.")
    xs.add_argument("--force", action="store_true", help="With --write: replace checked exits too.")
    xs.add_argument("--uwb", default=None, metavar="CSV",
                    help="Position fixes (FNT UWB smoothed CSV) to check each start/end against: an exit is where "
                         "the animals in the box change.")
    xs.add_argument("--zones", default=None, metavar="CSV",
                    help="With --uwb: box corners (zone_name, x, y in metres).")
    xs.add_argument("--zone-of", dest="zone_of", nargs="+", default=[], metavar="CAMERA=ZONE",
                    help="With --uwb: the box each camera films, by folder or camera name (e.g. RZ1_Cam1=Z1).")
    xs.add_argument("--uwb-offset", dest="uwb_offset", type=float, default=0.0, metavar="S",
                    help="UWB second = video clock second + S (e.g. -9).")
    xs.add_argument("--uwb-columns", dest="uwb_columns", default=None, metavar="K=COL,...",
                    help="UWB column names (animal, time, x, y); default identity, Timestamp, smoothed_x, smoothed_y.")
    xs.add_argument("--uwb-margin", dest="uwb_margin", type=float, default=0.10, metavar="M",
                    help="Metres added round each box (default 0.10).")
    xs.add_argument("--min-agree", dest="min_agree", type=float, default=None,
                    help="With --uwb: an exit needs UWB to agree with this share of its starts/ends (default 0.4).")
    return p


def exits_suggest_main(args) -> int:
    import pandas as pd
    from .mtt_exits import cameras_in
    from . import mtt_exits_suggest as X
    cams = cameras_in(args.videos)
    if not cams:
        print("no videos found", file=sys.stderr)
        return 1
    cfg = X.SuggestSettings()
    if args.min_agree is not None:
        cfg.min_agree = args.min_agree
    boxes, u, cols = {}, None, {}
    if args.uwb:
        if not args.zones or not args.zone_of:
            print("--uwb needs --zones and --zone-of", file=sys.stderr)
            return 1
        if args.uwb_columns:
            cols = dict(kv.split("=", 1) for kv in args.uwb_columns.split(","))
        c = {"animal": "identity", "time": "Timestamp", "x": "smoothed_x", "y": "smoothed_y", **cols}
        u = pd.read_csv(args.uwb, usecols=list(c.values()))
        z = pd.read_csv(args.zones)
        zones = {k: (g.x.min(), g.x.max(), g.y.min(), g.y.max()) for k, g in z.groupby("zone_name")}
        for kv in args.zone_of:
            cam, zone = kv.split("=", 1)
            if zone not in zones:
                print(f"zone {zone} not in {args.zones}", file=sys.stderr)
                return 1
            boxes[cam] = zones[zone]
    fails = 0
    for (folder, cam), vids in cams.items():
        presence = None
        if u is not None:
            box = boxes.get(os.path.basename(folder)) or boxes.get(cam)
            if box is None:
                print(f"{os.path.basename(folder)}/{cam}: no --zone-of for it; not checked against UWB")
            else:
                presence = X.presence_per_second(u, box, args.uwb_margin, cols)
        r = X.suggest_camera(folder, cam, vids, cfg, write=args.write, force=args.force, preview_dir=args.preview,
                             presence=presence, offset_s=args.uwb_offset)
        fails += not r["exits"]
    return 1 if fails == len(cams) else 0


@plain_errors
def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.cmd == "track":
        from .mask_tracker_gui import track_main
        return track_main(args)
    if args.cmd == "relink":
        from .mtt_relink import run_relink
        folders = relink_folders(args.folders)
        if not folders:
            print("no Mask Tracker output folders found", file=sys.stderr)
            return 1
        overrides = {k: v for k, v in inference_settings(args).items()
                     if k in ("linker", "gate_px", "two_pass_conf", "iou_weight", "motion", "takeover",
                              "max_disappeared_frames")}
        return run_relink(folders, overrides, args.tracked_video, window=not args.no_window)
    if args.cmd == "extract-frames":
        pv = live_preview.open(args.live_preview, "Extract frames")
        try:
            res = extract_frames(args.project, read_frame_list(args.frames), args.workers, preview=pv)
        finally:
            pv.close()
        if args.focus_out:
            with open(args.focus_out, "w", encoding="utf-8") as fh:
                fh.write("\n".join(res["frames"]) + "\n")
        for msg in res["problems"]:
            print(f"  {msg}", file=sys.stderr)
        print(f"{len(res['frames'])} frame(s) in training_frames/, "
              f"{res['registered']} video(s) newly registered, "
              f"{len(res['problems'])} problem(s)", flush=True)
        return 1 if res["problems"] and not res["frames"] else 0
    if args.cmd == "infer-videos":
        from .mask_tracker_batch import find_videos, order_coarse_to_fine, run_batch
        videos = find_videos(args.videos)
        if args.order == "coarse":
            videos = order_coarse_to_fine(videos)
        if not videos:
            print("no videos found", file=sys.stderr)
            return 1
        gate = None
        if args.gate:
            gate = {k: v for k, v in (("hi", args.gate_hi), ("lo", args.gate_lo),
                                      ("pad_s", args.gate_pad), ("low_fps", args.gate_low_fps),
                                      ("busy_fps", args.gate_busy_fps)) if v is not None}
        if args.no_window:
            res = run_batch(args.model, videos, args.step, args.conf, args.imgsz, args.device,
                            gate=gate)
            return 0 if res["done"] == res["videos"] else 1
        from .mask_tracker_batch_window import run_with_window
        return run_with_window(args.model, videos, args.step, args.conf, args.imgsz, args.device,
                               gate)
    if args.cmd == "predict-frames":
        from .mtt_portable import read_focus
        from .mtt_predict import predict_frames
        if args.device == "cpu":
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        project = os.path.dirname(args.project) if args.project.endswith(".json") else args.project
        pv = live_preview.open(args.live_preview, "Predict frames")
        try:
            res = predict_frames(project, args.model, read_focus(args.focus) if args.focus else None,
                                 args.conf, args.max_det, args.device, preview=pv)
        finally:
            pv.close()
        return 1 if res.get("problem") else 0
    if args.cmd == "flatfield-build":
        import json as _json
        from .mtt_flatfield import build, project_sources, save_project_flatfield
        project = os.path.dirname(args.project) if args.project.endswith(".json") else args.project
        if args.clear:
            save_project_flatfield(project, None)
            print("flat-field removed")
            return 0
        with open(os.path.join(project, "project_config.json"), encoding="utf-8") as fh:
            videos = project_sources(_json.load(fh))
        if not videos:
            print("no videos registered in the project: extract frames first")
            return 1
        pv = live_preview.open(args.live_preview, "Flat-field")
        try:
            ff = build(videos, args.frames, args.seed, preview=pv)
        finally:
            pv.close()
        if not ff.cameras:
            print("no camera had enough readable frames; nothing saved")
            return 1
        ff.set_grey(args.grey)
        save_project_flatfield(project, ff)
        print(f"saved: {ff.describe()} -> {os.path.join(project, 'project_config.json')}")
        return 0
    if args.cmd == "flatfield-grey":
        from .mtt_flatfield import project_flatfield, save_project_flatfield
        project = os.path.dirname(args.project) if args.project.endswith(".json") else args.project
        ff = project_flatfield(project)
        if ff is None:
            print("the project has no flat-field: run flatfield-build --grey")
            return 1
        ff.set_grey(not args.off)
        save_project_flatfield(project, ff)
        print(f"saved: {ff.describe()} -> {os.path.join(project, 'project_config.json')}")
        return 0
    if args.cmd == "behavior-window":
        import cv2
        from .behavior_features import run_window, yolo_detector
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        cap.release()
        n = int(round(args.seconds * fps))
        pv = live_preview.open(args.live_preview, "Behaviour window")

        def progress(i, total):
            pv.progress(i, total, "frames")
            if i % 150 == 0 or i == total:
                print(f"  {i}/{total} frames", flush=True)

        detector = None
        if args.detector != "motion":
            if not args.model:
                print("--model is needed unless --detector motion", file=sys.stderr)
                return 1
            detector = yolo_detector(args.model, args.conf, args.imgsz, args.device, source=args.video)
        if args.detector != "model":
            from . import motion_particles as mop
            from .mtt_roi import model_roi
            roi = model_roi(args.model) if args.model else None
            roi = roi.for_source(args.video) if roi is not None else None
            body = args.body_px or mop.estimate_body_px(args.video, args.start, min(n, int(60 * fps)), roi)
            if not body:
                print("could not guess the body length: give --body-px", file=sys.stderr)
                return 1
            if not args.body_px:
                print(f"body length guessed at {body:.0f} px", flush=True)
            moving = mop.ParticleDetector(mop.Params(fps=fps, body_px=body), roi)
            moving.prime(args.video, args.start)
            detector = moving if detector is None else mop.add_moving(detector, moving)
        paths = run_window(args.video, args.start, n, args.out, detector,
                           os.path.basename(os.path.normpath(args.model)) if args.model else "motion particles",
                           args.crops, progress, preview=pv)
        pv.close()
        for k, v in paths.items():
            print(f"{k}: {v}")
        return 0
    if args.cmd == "motion-chases":
        from . import trail_chase
        from .mtt_roi import model_roi, project_roi
        windows = trail_chase.read_windows(args.windows) if args.windows else []
        windows += [{"video": v, "start_s": args.start, "dur_s": "" if args.seconds is None else args.seconds}
                    for v in args.videos]
        if not windows:
            print("give --videos or --windows", file=sys.stderr)
            return 1
        roi = None
        if args.roi:
            roi = model_roi(args.roi) if os.path.exists(os.path.join(args.roi, "training_config.json")) \
                else project_roi(args.roi)
            if roi is None:
                print(f"no ROI found in {args.roi}", file=sys.stderr)
                return 1
        exclude = [[float(x) for x in e.split(",")] for e in args.exclude]
        from . import motion_particles
        if args.device == "cuda" and motion_particles._cuda() is None:
            print("--device cuda: no graphics card that torch can use", file=sys.stderr)
            return 1
        motion_particles.DEVICE = args.device
        if args.threads:
            import cv2
            cv2.setNumThreads(max(1, args.threads))
            motion_particles.READ_THREADS = max(1, args.threads)
        pv = live_preview.open(args.live_preview, "Motion chases")
        try:
            paths = trail_chase.run(windows, args.out, args.body_px, args.scene, roi, exclude, not args.no_tracks,
                                    log=lambda m: print(m, flush=True), preview=pv)
        finally:
            pv.close()
        for k, v in paths.items():
            print(f"{k}: {v}")
        if args.clips:
            from . import chase_clips
            for k, v in chase_clips.render(args.out, log=lambda m: print(m, flush=True)).items():
                print(f"{k}: {v}")
        return 0
    if args.cmd == "motion-behaviors":
        from . import motion_behaviors
        pv = live_preview.open(args.live_preview, "Motion behaviours")
        try:
            paths = motion_behaviors.run(args.tracks, args.out, review=args.review, seed=args.seed, species=args.species,
                                         review_kinds=args.review_kinds or motion_behaviors.SOCIAL,
                                         log=lambda m: print(m, flush=True), preview=pv)
        finally:
            pv.close()
        for k, v in paths.items():
            print(f"{k}: {v}")
        if "behavior_bouts" in paths:
            print('review: python -m fnt.videoTracking.behavior_review --bouts "%s" --ethogram "%s"'
                  % (paths["behavior_bouts"], ",".join(motion_behaviors.ETHOGRAM)))
        return 0
    if args.cmd == "name-chases":
        from . import uwb_names
        pv = live_preview.open(args.live_preview, "Names for chases")
        try:
            paths = uwb_names.run(args.config, args.sure, args.shift, args.sample, args.workers, args.recalibrate,
                                  args.calibrate_only, args.parts, log=lambda m: print(m, flush=True), preview=pv)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr, flush=True)
            return 2
        finally:
            pv.close()
        for k, v in paths.items():
            print(f"{k}: {v}")
        return 0
    if args.cmd in ("location-ledger", "social-contacts"):
        from . import social_contacts, social_ledger
        led = args.cmd == "location-ledger"
        pv = live_preview.open(args.live_preview, "Location ledger" if led else "Huddles")
        say = lambda m: print(m, flush=True)  # noqa: E731
        try:
            paths = social_ledger.run(args.config, args.workers, log=say, preview=pv) if led else \
                social_contacts.run(args.config, log=say, preview=pv)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr, flush=True)
            return 2
        finally:
            pv.close()
        for k, v in paths.items():
            print(f"{k}: {v}")
        return 0
    if args.cmd == "rest-bouts":
        from . import rest_bouts
        if not args.folders and not args.config:
            print("error: give _MaskTracker folders or --config", file=sys.stderr, flush=True)
            return 2
        pv = live_preview.open(args.live_preview, "Rest")
        try:
            paths = rest_bouts.run(args.folders, args.config, args.still or rest_bouts.STILL,
                                   log=lambda m: print(m, flush=True), preview=pv, reuse=args.reuse)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr, flush=True)
            return 2
        finally:
            pv.close()
        for k, v in paths.items():
            print(f"{k}: {v}")
        return 0
    if args.cmd in ("learn-caps", "read-caps"):
        from . import cap_reader
        say = lambda m: print(m, flush=True)                 # noqa: E731
        pv = live_preview.open(args.live_preview, "Head caps")
        try:
            if args.cmd == "learn-caps":
                cap_reader.learn(args.config, args.device, log=say, preview=pv)
            else:
                cap_reader.read(args.folders, args.reader, args.every, args.device, log=say, preview=pv)
        except (ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr, flush=True)
            return 2
        finally:
            pv.close()
        return 0
    if args.cmd == "confirm-chases":
        from . import chase_confirm
        chase_confirm.confirm(args.chases, args.model, device=args.device, conf=args.conf, frames=args.frames,
                              least=args.least, log=lambda m: print(m, flush=True))
        return 0
    if args.cmd == "find-fights":
        from . import fight_finder
        pv = live_preview.open(args.live_preview, "Looking for fights")
        try:
            paths = fight_finder.run(args.chases, args.out, args.since, args.until, args.top,
                                     log=lambda m: print(m, flush=True), preview=pv)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr, flush=True)
            return 2
        finally:
            pv.close()
        for k, v in paths.items():
            print(f"{k}: {v}")
        print('review: python -m fnt.videoTracking.behavior_review --bouts "%s" --ethogram "fight,chase,contact,none"'
              % paths["fight_bouts"])
        return 0
    if args.cmd == "recount-chases":
        from . import trail_chase
        for k, v in trail_chase.recount(args.chases, args.out, log=lambda m: print(m, flush=True)).items():
            print(f"{k}: {v}")
        return 0
    if args.cmd == "chase-clips":
        from . import chase_clips
        from .mtt_roi import model_roi, project_roi
        say = lambda m: print(m, flush=True)  # noqa: E731
        if args.add_pairs:
            from . import trail_chase
            folder = os.path.dirname(args.chases) if args.chases.lower().endswith(".csv") else args.chases
            say(f"pairs filled for {trail_chase.add_pairs(folder)} chases")
        cols, rows = args.tiles
        pv = live_preview.open(args.live_preview, "Chase clips")
        try:
            paths = chase_clips.render(args.chases, args.out, args.pad, (cols, rows), args.limit, args.body_px,
                                       not args.no_reel, not args.no_tiles, args.speed, say, preview=pv)
        finally:
            pv.close()
        if args.explain or args.explain_ids:
            roi = None
            if args.roi:
                roi = model_roi(args.roi) if os.path.exists(os.path.join(args.roi, "training_config.json")) \
                    else project_roi(args.roi)
            exclude = [[float(x) for x in e.split(",")] for e in args.exclude]
            p = chase_clips.explain_chases(args.chases, args.out, args.explain or len(args.explain_ids),
                                           args.explain_ids, roi, exclude, args.body_px, args.pad, say)
            if p:
                paths["explained"] = p
            else:
                print("no chases to explain" + (f": there is no {args.explain_ids}" if args.explain_ids else ""),
                      file=sys.stderr)
        for k, v in paths.items():
            print(f"{k}: {v}")
        return 0
    if args.cmd == "behavior-session":
        from .behavior_features import build_session
        print(f"{build_session(args.bouts, args.out, args.per_kind)} bouts -> {args.out}")
        return 0
    if args.cmd == "behavior-rebout":
        from .behavior_features import rebuild_bouts
        for p in args.bouts:
            print(f"{rebuild_bouts(p)} bouts: {os.path.basename(p)}", flush=True)
        return 0
    if args.cmd == "pack-session":
        from .mtt_portable import pack_session, read_focus
        path = pack_session(args.project, read_focus(args.focus), args.out, args.name, args.note)
        print(f"session: {path}")
        return 0
    if args.cmd == "unpack-session":
        from .mtt_portable import unpack_session
        try:
            res = unpack_session(args.session, args.project, args.force, args.dry_run)
        except RuntimeError as e:
            print(str(e), file=sys.stderr)
            return 1
        print(f"{'would merge' if args.dry_run else 'merged'} {res['frames']} frame(s)"
              f"{'; overwrote ' + str(len(res['conflicts'])) + ' changed frame(s)' if res['conflicts'] else ''}"
              f"{'; backup ' + res['backup'] if res['backup'] else ''}")
        return 0
    if args.cmd == "exits-suggest":
        return exits_suggest_main(args)
    if args.cmd == "exits":
        from PyQt5.QtWidgets import QApplication
        from .mtt_exits import cameras_in
        from .mtt_exits_editor import ExitsWindow
        focus = []
        if args.focus:
            with open(args.focus, encoding="utf-8") as fh:
                focus = [ln.strip() for ln in fh if ln.strip()]
        cams = cameras_in(args.videos)
        if not cams:
            print("no videos found", file=sys.stderr)
            return 1
        app = QApplication.instance() or QApplication(sys.argv)
        w = ExitsWindow(cams, focus)
        w.show()
        return app.exec_()
    return 2


if __name__ == "__main__":
    sys.exit(main())
