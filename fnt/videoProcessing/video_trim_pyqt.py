"""
Video Trim and Crop Tool - PyQt5 Implementation (Batch Processing Version)

Interactive video trimming and cropping with batch processing support.
Allows users to:
- Add multiple videos for batch processing
- Set start position, duration, and crop region per video
- Process videos in batch with FFmpeg

Matches SLEAP ROI Tool styling and workflow.
"""

import os
import sys
import cv2
import ctypes
import shutil
import datetime
import time
import subprocess
import numpy as np
import tempfile
from typing import List, Tuple, Optional


def is_network_path(path):
    """True if *path* lives on a network/remote drive (UNC or mapped drive)."""
    if not path:
        return False
    p = str(path)
    if p.startswith('\\\\') or p.startswith('//'):
        return True
    if os.name == 'nt':
        drive = os.path.splitdrive(os.path.abspath(p))[0]
        if drive and drive.endswith(':'):
            DRIVE_REMOTE = 4
            try:
                return ctypes.windll.kernel32.GetDriveTypeW(drive + '\\') == DRIVE_REMOTE
            except Exception:
                return False
    return False


def _no_window_kwargs():
    """subprocess kwargs to suppress the console window that pops up on Windows."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def find_ffmpeg():
    """Return the ffmpeg executable path, or None if it isn't on PATH.

    Cross-platform: shutil.which resolves 'ffmpeg.exe' on Windows and 'ffmpeg'
    on macOS/Linux.
    """
    return shutil.which("ffmpeg")
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider,
    QPushButton, QFileDialog, QMessageBox, QGroupBox, QComboBox,
    QLineEdit, QTextEdit, QListWidget, QListWidgetItem, QApplication,
    QProgressBar, QCheckBox, QScrollArea, QFrame, QTableWidget,
    QTableWidgetItem, QHeaderView, QSplitter, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QUrl, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen, QBrush, QColor

# Playback is driven by OpenCV frame stepping into the preview label rather than
# QtMultimedia. QMediaPlayer's Windows backends (DirectShow/WMF) report
# themselves as "available" but fail to load media in common conda/pip Qt
# installs — and because errorString() comes back empty there is nothing to
# surface, so the video pane just sat black. Decoding with OpenCV reuses the
# same path that already renders the scrub preview, so it works for every codec
# the rest of the tool can already read (notably HEVC). Trade-off: video only,
# no audio track.


def describe_exit_code(code):
    """Human-readable hint for the FFmpeg/Windows exit codes we actually see."""
    known = {
        3221225477: "0xC0000005 ACCESS_VIOLATION — FFmpeg crashed mid-read, "
                    "almost always a transient network/mapped-drive read error",
        -1073741819: "0xC0000005 ACCESS_VIOLATION — FFmpeg crashed mid-read, "
                     "almost always a transient network/mapped-drive read error",
        3221225615: "0xC000008F FLOAT_INEXACT_RESULT — FFmpeg crashed on a "
                    "floating-point fault, usually following corrupt input data",
        3221225781: "0xC0000135 — a required DLL was not found",
        1: "generic FFmpeg error (bad input, unreadable file, or write failure)",
    }
    hint = known.get(code)
    return f"code {code} ({hint})" if hint else f"code {code}"


BLUE_BUTTON_STYLE = """
    QPushButton {
        background-color: #0078d4;
        color: #ffffff;
        padding: 5px 10px;
        font-size: 8pt;
        border: none;
    }
    QPushButton:hover {
        background-color: #1a88e0;
    }
    QPushButton:pressed {
        background-color: #006cbe;
    }
"""


class ElidingLabel(QLabel):
    """QLabel that truncates long text to its own width with an ellipsis and
    keeps the full string in the tooltip (hover to read it in full).

    Uses an Ignored horizontal size policy so a long filename shrinks with the
    panel instead of forcing the whole left column wider.
    """

    def __init__(self, text="", mode=Qt.ElideMiddle, parent=None):
        super().__init__(parent)
        self._full_text = ""
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def setText(self, text):
        self._full_text = text or ""
        self.setToolTip(self._full_text)
        self._update_elided()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_elided()

    def _update_elided(self):
        fm = self.fontMetrics()
        super().setText(
            fm.elidedText(self._full_text, self._mode, max(0, self.width() - 2)))


class VideoTrimConfig:
    """Configuration for a single video's trim/crop settings."""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.start_time = 0.0  # seconds
        self.stop_time = None  # seconds (None = use duration preset; float = manual mode)
        self.duration = 300  # seconds (5 minutes default)
        self.crop_polygon = []  # List of (x, y) points
        self.output_filename = ""
        self.output_dir = None  # folder for the clip; None = the source video's folder
        self.export_gif = False  # True = export a looping .gif instead of .mp4
        self.stabilize = False   # True = apply FFmpeg deshake stabilization
        self.stab_range = 16     # deshake rx/ry: max shake (px) to correct
        self.stab_edge = "mirror"  # deshake border fill: mirror/clamp/original/blank
        self.stab_zoom = 0       # % zoom-in after deshake to crop off wobbly edges (0 = off)
        self.configured = False
        
        # Video properties
        self.width = 0
        self.height = 0
        self.fps = 0
        self.total_duration = 0
        self.first_frame = None


class BatchTrimWorker(QThread):
    """Worker thread for batch processing videos"""
    progress = pyqtSignal(int, int)  # video_idx, progress_percent
    status = pyqtSignal(str)
    video_finished = pyqtSignal(int, bool, str)  # video_idx, success, message
    all_finished = pyqtSignal(bool, str)
    output_message = pyqtSignal(str)  # For FFmpeg output
    session_message = pyqtSignal(str, str)  # message, level — for Session Logs
    
    # Extra attempts after the first for a clip that fails. Reads straight off a
    # network share intermittently hand FFmpeg corrupt data and segfault it
    # (0xC0000005) at a random frame, so a retry usually succeeds.
    MAX_RETRIES = 2

    def __init__(self, video_configs: List[VideoTrimConfig]):
        super().__init__()
        self.video_configs = video_configs
        self.cancelled = False
        self._staged = {}      # original source path -> local staged copy
        self._stage_dir = None

    def _local_source(self, video_path):
        """Return a local path for *video_path*, staging it off the network once.

        Every clip cut from the same source reuses one staged copy, so a batch
        of six clips from one recording copies the file a single time.
        """
        if video_path in self._staged:
            return self._staged[video_path]
        if not is_network_path(video_path):
            return video_path

        if self._stage_dir is None:
            self._stage_dir = tempfile.mkdtemp(prefix="fnt_trim_")

        local = os.path.join(self._stage_dir, os.path.basename(video_path))
        size_mb = 0
        try:
            size_mb = os.path.getsize(video_path) / (1024 * 1024)
        except OSError:
            pass
        self.session_message.emit(
            f"Staging source off the network drive before trimming "
            f"({size_mb:.0f} MB): {os.path.basename(video_path)}", "info")
        self.output_message.emit(
            f"\n📥 Copying source to local temp ({size_mb:.0f} MB)…\n")
        try:
            shutil.copy2(video_path, local)
        except Exception as e:
            self.session_message.emit(
                f"Could not stage source locally ({e}); reading from the "
                f"network directly — crashes are more likely.", "warn")
            self._staged[video_path] = video_path
            return video_path

        self._staged[video_path] = local
        self.session_message.emit("Staged locally — trimming from local disk.", "ok")
        return local

    def _cleanup_stage(self):
        if self._stage_dir:
            shutil.rmtree(self._stage_dir, ignore_errors=True)
            self._stage_dir = None
        self._staged.clear()

    def run(self):
        """Process all videos in the batch"""
        total_videos = len(self.video_configs)
        successful = 0
        failed = 0

        try:
            for video_idx, config in enumerate(self.video_configs):
                if self.cancelled:
                    break

                name = os.path.basename(config.output_filename or config.video_path)
                self.status.emit(
                    f"Processing video {video_idx + 1}/{total_videos}: "
                    f"{os.path.basename(config.video_path)}")
                self.session_message.emit(
                    f"[{video_idx + 1}/{total_videos}] Trimming {name} "
                    f"({config.start_time:.1f}s → "
                    f"{min(config.start_time + config.duration, config.total_duration):.1f}s)",
                    "info")

                success = False
                for attempt in range(1, self.MAX_RETRIES + 2):
                    if self.cancelled:
                        break
                    if attempt > 1:
                        self.session_message.emit(
                            f"Retry {attempt - 1}/{self.MAX_RETRIES} for {name}…", "warn")
                    try:
                        success = self.process_video(config, video_idx)
                    except Exception as e:
                        self.session_message.emit(
                            f"Error while trimming {name}: {e}", "error")
                        success = False
                    if success:
                        if attempt > 1:
                            self.session_message.emit(
                                f"Succeeded on retry {attempt - 1}: {name}", "ok")
                        break

                if success:
                    successful += 1
                    self.session_message.emit(f"Wrote {name}", "ok")
                    self.video_finished.emit(
                        video_idx, True,
                        f"✅ Completed: {os.path.basename(config.video_path)}")
                else:
                    failed += 1
                    self.session_message.emit(
                        f"Gave up on {name} after {self.MAX_RETRIES + 1} attempts.",
                        "error")
                    self.video_finished.emit(
                        video_idx, False,
                        f"❌ Failed: {os.path.basename(config.video_path)}")
        finally:
            self._cleanup_stage()

        summary = f"Batch complete: {successful} successful, {failed} failed"
        self.session_message.emit(summary, "ok" if failed == 0 else "warn")
        self.all_finished.emit(failed == 0, summary)

    def process_video(self, config: VideoTrimConfig, video_idx: int) -> bool:
        """Process a single video"""
        try:
            # Calculate end time and expected frames
            end_time = min(config.start_time + config.duration, config.total_duration)
            trim_duration = end_time - config.start_time
            expected_frames = int(trim_duration * config.fps)
            
            # Diagnostic output
            self.output_message.emit(f"\n{'='*80}\n")
            self.output_message.emit(f"📊 VIDEO DIAGNOSTICS:\n")
            self.output_message.emit(f"  Input file: {os.path.basename(config.video_path)}\n")
            self.output_message.emit(f"  Video FPS: {config.fps}\n")
            self.output_message.emit(f"  Video dimensions: {config.width}x{config.height}\n")
            self.output_message.emit(f"  Total duration: {config.total_duration:.2f}s\n")
            self.output_message.emit(f"  Trim start: {config.start_time:.2f}s\n")
            self.output_message.emit(f"  Trim end: {end_time:.2f}s\n")
            self.output_message.emit(f"  Trim duration: {trim_duration:.2f}s\n")
            self.output_message.emit(f"  ⚠️ EXPECTED OUTPUT FRAMES: {expected_frames}\n")
            if getattr(config, "stabilize", False):
                _rng = max(16, min(64, int(round(config.stab_range / 16.0)) * 16))
                _zoom = getattr(config, "stab_zoom", 0)
                _zoom_str = f", zoom={_zoom}%" if _zoom else ""
                self.output_message.emit(
                    f"  Stabilization: ON (deshake rx=ry={_rng}, "
                    f"edge={config.stab_edge}{_zoom_str})\n")
            self.output_message.emit(f"{'='*80}\n\n")
            
            # Build output path. When the destination is a network share we
            # encode to a local temp file first and move it into place at the
            # end — writing directly over the network (especially the
            # +faststart rewrite pass) is a second 0xC0000005 crash vector.
            final_output = os.path.join(
                getattr(config, "output_dir", None) or os.path.dirname(config.video_path),
                config.output_filename)
            if is_network_path(final_output):
                if self._stage_dir is None:
                    self._stage_dir = tempfile.mkdtemp(prefix="fnt_trim_")
                output_file = os.path.join(
                    self._stage_dir, "out_" + config.output_filename)
            else:
                output_file = final_output
                os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

            # Build FFmpeg command
            # -hwaccel none: force software decoding to avoid GPU memory
            #   contention when inference (e.g. mask tracker) is running
            # -threads 1 (BEFORE -i): force single-threaded HEVC *decoding*.
            #   Multi-threaded (frame-parallel) HEVC decode is the actual cause
            #   of the random-frame 0xC0000005 / 0xC000009D crashes — it's a
            #   decoder race, not a network problem. Encoder threads are set
            #   separately after the input so libx264 still uses the CPU.
            # Read from a local copy when the source lives on a network share.
            source_path = self._local_source(config.video_path)

            command = [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-hwaccel", "none",
                "-threads", "1",
                "-ss", str(config.start_time),
                "-to", str(end_time),
                "-i", source_path,
            ]

            has_crop = len(config.crop_polygon) >= 3
            stabilize = getattr(config, "stabilize", False)
            temp_mask_file = None

            # Assemble the video filter graph compositionally so trim, optional
            # stabilization, optional crop, and optional GIF palettization can be
            # freely combined. Graph order is: stabilize -> crop -> GIF.
            # Stabilizing BEFORE the crop keeps the polygon mask fixed on screen
            # while the underlying footage is steadied (deshaking the composited
            # frame would instead drag the black mask edges around).
            segments = []       # filter sub-strings joined by ';'
            cur = "0:v"         # label of the current end of the chain

            if stabilize:
                # deshake: FFmpeg's built-in one-pass stabilizer (needs an
                # --enable-gpl build). rx/ry cap the horizontal/vertical shake
                # (px) it will correct; edge controls how exposed borders fill.
                # deshake requires rx/ry to be a multiple of 16, so coerce here
                # defensively (the UI already snaps, but a stray value would
                # otherwise abort the whole ffmpeg run).
                rng = max(16, min(64, int(round(config.stab_range / 16.0)) * 16))
                deshake = (
                    f"deshake=rx={rng}:ry={rng}"
                    f":edge={config.stab_edge}"
                )
                segments.append(f"[{cur}]{deshake}[stab]")
                cur = "stab"

                # Optional zoom-in to push the wobbling stabilization borders
                # off-screen: scale up by the zoom factor, then centre-crop back
                # to the original size. Output stays WxH so downstream crop/GIF
                # stages are unaffected.
                zoom_pct = getattr(config, "stab_zoom", 0)
                if zoom_pct and zoom_pct > 0:
                    z = 1.0 + zoom_pct / 100.0
                    segments.append(
                        f"[{cur}]scale=iw*{z}:ih*{z},"
                        f"crop={config.width}:{config.height}[zoom]")
                    cur = "zoom"

            if has_crop:
                temp_mask_file = self.create_mask(config)
                # The mask is a single PNG; -loop 1 keeps it available for every
                # video frame (without it the single-frame input is exhausted
                # immediately and ffmpeg crashes). -t bounds the otherwise-infinite
                # looping mask to the clip length so the alphamerge/overlay chain
                # terminates — this is REQUIRED for the GIF path (palettegen must
                # reach end-of-stream) and harmless for MP4.
                command.extend(
                    ["-loop", "1", "-t", str(trim_duration), "-i", temp_mask_file])
                segments.append(f"[1:v]scale={config.width}:{config.height}[mask]")
                segments.append(f"[{cur}][mask]alphamerge[vid_with_alpha]")
                if config.export_gif:
                    # Give the black background an explicit duration so the graph
                    # is finite — palettegen must reach end-of-stream to emit a
                    # palette, and the looping mask input never ends on its own.
                    segments.append(
                        f"color=black:s={config.width}x{config.height}"
                        f":r={config.fps}:d={trim_duration}[black]")
                else:
                    segments.append(
                        f"color=black:s={config.width}x{config.height}[black]")
                segments.append("[black][vid_with_alpha]overlay=format=auto[cropped]")
                cur = "cropped"

            if config.export_gif:
                # A good-looking GIF needs a per-clip color palette; generate and
                # apply it in one pass with split + palettegen/paletteuse.
                segments.append(f"[{cur}]split[s0][s1]")
                segments.append("[s0]palettegen=stats_mode=diff[pal]")
                segments.append(
                    "[s1][pal]paletteuse=dither=bayer:bayer_scale=5"
                    ":diff_mode=rectangle[out]")
                cur = "out"

            if segments:
                # The graph's final output must be unlabeled so ffmpeg auto-maps
                # it to the output file — strip the trailing label off the last
                # sub-filter.
                filter_complex = ";".join(segments)
                if filter_complex.endswith(f"[{cur}]"):
                    filter_complex = filter_complex[: -len(f"[{cur}]")]
                command.extend(["-filter_complex", filter_complex])

            if config.export_gif:
                # GIFs carry no audio; -loop 0 => the GIF repeats forever.
                command.extend(["-an", "-loop", "0", output_file])
            else:
                # --- Standard MP4 (H.264) output ---
                command.extend([
                    "-c:v", "libx264",
                    "-threads", "4",
                    "-preset", "medium",
                    "-crf", "18",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-avoid_negative_ts", "make_zero",
                    "-fflags", "+genpts",
                    "-an"
                ])

                # CRITICAL: Force exact frame count AND framerate when the crop
                # path's looping mask / synthetic color source would otherwise
                # not terminate.
                if has_crop:
                    command.extend([
                        "-r", str(config.fps),
                        "-frames:v", str(expected_frames),
                        "-shortest"
                    ])

                command.append(output_file)
            
            # Emit the FFmpeg command
            cmd_str = " ".join(command)
            self.output_message.emit(f"🎬 PROCESSING VIDEO {video_idx + 1}/{len(self.video_configs)}\n")
            self.output_message.emit(f"FFmpeg Command:\n{cmd_str}\n")
            self.output_message.emit(f"{'-'*80}\n")
            
            # Run FFmpeg. stdin=DEVNULL stops ffmpeg hanging on an interactive
            # prompt from a corrupt file; the no-window kwargs suppress the
            # console window that would otherwise flash on Windows.
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                **_no_window_kwargs()
            )
            
            # Read output in real-time and track frame count
            final_frame_count = 0
            for line in iter(process.stdout.readline, ''):
                if self.cancelled:
                    process.terminate()
                    break
                if line.strip():
                    self.output_message.emit(line.rstrip() + "\n")
                    # Extract frame count from FFmpeg output
                    if 'frame=' in line:
                        try:
                            parts = line.split('frame=')
                            if len(parts) > 1:
                                frame_str = parts[1].split()[0]
                                final_frame_count = int(frame_str)
                                if expected_frames > 0:
                                    self.progress.emit(video_idx, min(100, int(
                                        100 * final_frame_count / expected_frames)))
                        except:
                            pass
            
            process.wait()
            
            # Cleanup temp mask file
            if temp_mask_file and os.path.exists(temp_mask_file):
                try:
                    os.remove(temp_mask_file)
                except:
                    pass
            
            success = process.returncode == 0

            # Move the locally-encoded file onto the network share now that the
            # (crash-prone) encode is fully finished on local disk.
            if success and output_file != final_output:
                try:
                    os.makedirs(os.path.dirname(final_output), exist_ok=True)
                    shutil.move(output_file, final_output)
                except Exception as e:
                    self.session_message.emit(
                        f"Encoded {os.path.basename(final_output)} but could not "
                        f"move it to the network drive: {e}", "error")
                    success = False

            # Output final diagnostics
            self.output_message.emit(f"\n{'='*80}\n")
            self.output_message.emit(f"📊 PROCESSING RESULTS:\n")
            self.output_message.emit(f"  Expected frames: {expected_frames}\n")
            self.output_message.emit(f"  Actual frames: {final_frame_count}\n")
            self.output_message.emit(f"  Expected duration: {trim_duration:.2f}s @ {config.fps}fps\n")
            calc_duration = final_frame_count / config.fps if config.fps else 0.0
            self.output_message.emit(f"  Calculated output duration: {calc_duration:.2f}s\n")
            
            if success:
                if config.export_gif:
                    # palettegen/paletteuse report frame counts differently, so
                    # the strict expected-vs-actual check doesn't apply to GIFs.
                    self.output_message.emit(f"  ✅ Looping GIF created\n")
                    self.output_message.emit(f"✅ Successfully processed: {os.path.basename(config.video_path)}\n")
                elif final_frame_count == expected_frames:
                    self.output_message.emit(f"  ✅ Frame count matches expected!\n")
                    self.output_message.emit(f"✅ Successfully processed: {os.path.basename(config.video_path)}\n")
                else:
                    frame_diff = final_frame_count - expected_frames
                    self.output_message.emit(f"  ⚠️ WARNING: Frame count mismatch by {frame_diff} frames!\n")
                    self.output_message.emit(f"  ⚠️ Processed with unexpected frame count: {os.path.basename(config.video_path)}\n")
                    # A ±1 frame difference is just rounding on the trim
                    # boundary and doesn't warrant alarming the user.
                    if abs(frame_diff) > 1:
                        self.session_message.emit(
                            f"{config.output_filename}: got {final_frame_count} frames, "
                            f"expected {expected_frames} ({frame_diff:+d}).", "warn")
            else:
                self.output_message.emit(f"  ❌ FFmpeg returned error code: {process.returncode}\n")
                self.output_message.emit(f"❌ Failed to process: {os.path.basename(config.video_path)}\n")
                self.session_message.emit(
                    f"FFmpeg exited {describe_exit_code(process.returncode)} after "
                    f"{final_frame_count}/{expected_frames} frames.", "error")
            
            self.output_message.emit(f"{'='*80}\n\n")
            
            return success
            
        except Exception as e:
            self.status.emit(f"Error: {str(e)}")
            self.output_message.emit(f"❌ Exception: {str(e)}\n")
            return False
    
    def create_mask(self, config: VideoTrimConfig) -> str:
        """Create a temporary mask file for cropping"""
        mask = np.zeros((config.height, config.width, 3), dtype=np.uint8)
        pts = np.array(config.crop_polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], (255, 255, 255))
        
        temp_mask = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
        temp_mask_path = temp_mask.name
        temp_mask.close()
        cv2.imwrite(temp_mask_path, mask)
        
        return temp_mask_path
    
    def cancel(self):
        """Cancel processing"""
        self.cancelled = True


class StabPreviewWorker(QThread):
    """Runs a single FFmpeg command (used for the fast stabilization preview).

    Kept separate from BatchTrimWorker so the preview can use its own fast,
    downscaled, low-latency encode without touching the batch pipeline.
    """
    output_message = pyqtSignal(str)
    finished_ok = pyqtSignal(bool)

    def __init__(self, command):
        super().__init__()
        self.command = command
        self.cancelled = False

    def run(self):
        try:
            self.output_message.emit(
                "FFmpeg Command:\n" + " ".join(self.command) + "\n" + "-" * 80 + "\n")
            process = subprocess.Popen(
                self.command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                **_no_window_kwargs()
            )
            for line in iter(process.stdout.readline, ''):
                if self.cancelled:
                    process.terminate()
                    break
                if line.strip():
                    self.output_message.emit(line.rstrip() + "\n")
            process.wait()
            self.finished_ok.emit(process.returncode == 0)
        except Exception as e:
            self.output_message.emit(f"❌ Preview exception: {e}\n")
            self.finished_ok.emit(False)

    def cancel(self):
        self.cancelled = True


class TimeRangeSlider(QWidget):
    """Custom dual-handle range slider for selecting start/stop times.

    Adapted from the RangeSlider in simple_tracker_gui_v2.py.
    Operates in seconds (float) externally; uses *10 integer precision internally.
    Green handle = start, orange handle = stop.
    """

    rangeChanged = pyqtSignal(float, float)   # (start_seconds, stop_seconds)
    handleActivated = pyqtSignal(str)         # 'start' or 'stop'

    def __init__(self, parent=None):
        super().__init__(parent)
        self._min = 0        # internal integer (seconds * 10)
        self._max = 1000
        self._low = 0        # start handle (seconds * 10)
        self._high = 1000    # stop handle (seconds * 10)
        self._pressed = None  # 'low', 'high', or None
        self._handle_w = 16
        self._bar_h = 8
        self.setMinimumHeight(36)
        self.setMinimumWidth(200)
        self.setCursor(Qt.PointingHandCursor)

    # --- Public API (seconds as float) ---

    def setRange(self, min_sec, max_sec):
        """Set the total range in seconds."""
        self._min = int(min_sec * 10)
        self._max = max(self._min + 1, int(max_sec * 10))
        self._low = max(self._low, self._min)
        self._high = min(self._high, self._max)
        self.update()

    def setLow(self, seconds):
        """Set the start handle position in seconds."""
        val = int(seconds * 10)
        self._low = max(self._min, min(val, self._high))
        self.update()
        self.rangeChanged.emit(self._low / 10.0, self._high / 10.0)

    def setHigh(self, seconds):
        """Set the stop handle position in seconds."""
        val = int(seconds * 10)
        self._high = min(self._max, max(val, self._low))
        self.update()
        self.rangeChanged.emit(self._low / 10.0, self._high / 10.0)

    def low(self):
        """Return start position in seconds."""
        return self._low / 10.0

    def high(self):
        """Return stop position in seconds."""
        return self._high / 10.0

    # --- Internal coordinate mapping ---

    def _val_to_x(self, val):
        w = self.width() - self._handle_w
        if self._max == self._min:
            return self._handle_w // 2
        return int(self._handle_w // 2 + (val - self._min) / (self._max - self._min) * w)

    def _x_to_val(self, x):
        w = self.width() - self._handle_w
        if w <= 0:
            return self._min
        ratio = max(0.0, min(1.0, (x - self._handle_w // 2) / w))
        return int(self._min + ratio * (self._max - self._min))

    # --- Painting ---

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        h = self.height()
        bar_y = h // 2 - self._bar_h // 2

        # Track background
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(63, 63, 63)))
        p.drawRoundedRect(self._handle_w // 2, bar_y,
                          self.width() - self._handle_w, self._bar_h, 3, 3)

        # Active range (blue bar between handles)
        x_low = self._val_to_x(self._low)
        x_high = self._val_to_x(self._high)
        p.setBrush(QBrush(QColor(0, 120, 212)))
        p.drawRoundedRect(x_low, bar_y, max(1, x_high - x_low), self._bar_h, 3, 3)

        # Start handle (green)
        r = self._handle_w // 2
        if self._pressed == 'low':
            color_start = QColor(30, 160, 50)
        else:
            color_start = QColor(50, 200, 80)
        p.setBrush(QBrush(color_start))
        p.setPen(QPen(QColor(200, 200, 200), 1))
        p.drawEllipse(x_low - r, h // 2 - r, self._handle_w, self._handle_w)

        # Stop handle (orange)
        if self._pressed == 'high':
            color_stop = QColor(200, 120, 20)
        else:
            color_stop = QColor(240, 160, 40)
        p.setBrush(QBrush(color_stop))
        p.setPen(QPen(QColor(200, 200, 200), 1))
        p.drawEllipse(x_high - r, h // 2 - r, self._handle_w, self._handle_w)

        p.end()

    # --- Mouse interaction ---

    def mousePressEvent(self, event):
        x = event.pos().x()
        x_low = self._val_to_x(self._low)
        x_high = self._val_to_x(self._high)

        dist_low = abs(x - x_low)
        dist_high = abs(x - x_high)

        if dist_low <= dist_high:
            self._pressed = 'low'
            self.handleActivated.emit('start')
        else:
            self._pressed = 'high'
            self.handleActivated.emit('stop')
        self._move_handle(x)
        self.update()

    def mouseMoveEvent(self, event):
        if self._pressed:
            self._move_handle(event.pos().x())

    def mouseReleaseEvent(self, event):
        if self._pressed:
            self._pressed = None
            self.update()

    def _move_handle(self, x):
        val = self._x_to_val(x)
        if self._pressed == 'low':
            val = min(val, self._high)
            if val != self._low:
                self._low = val
                self.rangeChanged.emit(self._low / 10.0, self._high / 10.0)
                self.update()
        elif self._pressed == 'high':
            val = max(val, self._low)
            if val != self._high:
                self._high = val
                self.rangeChanged.emit(self._low / 10.0, self._high / 10.0)
                self.update()


class VideoTrimTool(QMainWindow):
    """Main window for batch video trimming and cropping"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video Trim and Crop - FieldNeuroToolbox")
        self.setGeometry(100, 100, 1600, 950)  # Increased size to prevent cutoff
        
        # State
        self.video_configs = []
        self.current_config_idx = 0
        self.preview_cap = None
        self.current_frame = None
        
        # Drawing state
        self.drawing_crop = False
        
        # Range slider state
        self.active_range_handle = 'start'  # 'start' or 'stop'

        # Processing queue
        self.processing_queue = []
        
        # Worker thread
        self.processor = None

        # Playback state (OpenCV frame stepping — see the import-block note)
        self.is_playing = False
        self.playback_timer = QTimer(self)
        self.playback_timer.timeout.connect(self._on_playback_tick)
        self._playback_cap = None       # VideoCapture currently being played
        self._playback_fps = 30.0
        self._playback_stop_time = None
        self._playback_pos_time = None  # where a pause left off, for resuming
        self._playback_owns_cap = False  # release the cap on stop (stab preview)

        # Stabilization preview state
        self._preview_worker = None
        self._previewing = False
        self._preview_out_path = None

        # Session log state — dedupe repeated FFmpeg errors so one bad file
        # doesn't flood the pane with the same line hundreds of times.
        self._session_seen_errors = set()

        # Per-clip pass/fail results for the running batch (indexed by queue position).
        self._batch_results = []

        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        # Apply dark theme matching ROI tool
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QWidget {
                background-color: #1e1e1e;
                color: #cccccc;
            }
            QPushButton {
                background-color: #0078d4;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #106ebe;
            }
            QPushButton:pressed {
                background-color: #005a9e;
            }
            QPushButton:disabled {
                background-color: #3f3f3f;
                color: #888888;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #3f3f3f;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 8px;
                color: #0078d4;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QLabel {
                color: #cccccc;
            }
            QLineEdit, QComboBox {
                padding: 5px;
                border: 1px solid #3f3f3f;
                border-radius: 3px;
                background-color: #2b2b2b;
                color: #cccccc;
            }
            QListWidget {
                background-color: #2b2b2b;
                border: 1px solid #3f3f3f;
                color: #cccccc;
            }
            QProgressBar {
                border: 1px solid #3f3f3f;
                border-radius: 3px;
                text-align: center;
                background-color: #2b2b2b;
            }
            QProgressBar::chunk {
                background-color: #0078d4;
            }
            QScrollBar:vertical {
                background-color: #2b2b2b;
                width: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background-color: #0078d4;
                border-radius: 4px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #106ebe;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }
            QScrollBar:horizontal {
                background-color: #2b2b2b;
                height: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:horizontal {
                background-color: #0078d4;
                border-radius: 4px;
                min-width: 20px;
            }
            QScrollBar::handle:horizontal:hover {
                background-color: #106ebe;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: none;
            }
        """)
        
        # Main container with resizable splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(5)
        splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #3f3f3f;
            }
            QSplitter::handle:hover {
                background-color: #0078d4;
            }
        """)

        # Left panel (video list and settings)
        left_panel = self.create_left_panel()
        left_panel.setMinimumWidth(300)
        splitter.addWidget(left_panel)

        # Right panel (preview)
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)

        # Set initial sizes (roughly 1:2 ratio)
        splitter.setSizes([450, 1100])
        splitter.setStretchFactor(0, 0)  # Left panel doesn't auto-stretch
        splitter.setStretchFactor(1, 1)  # Right panel takes extra space

        self.setCentralWidget(splitter)
    
    def create_left_panel(self):
        """Create the left panel with video list and settings"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # Title
        title = QLabel("Video Trim and Crop")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setStyleSheet("color: #0078d4;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Create scroll area for ALL sections
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # No horizontal scroll
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout()
        scroll_content.setLayout(scroll_layout)
        
        # Video selection section
        video_section = self.create_video_selection_section()
        scroll_layout.addWidget(video_section)
        
        # Settings section
        settings_section = self.create_settings_section()
        scroll_layout.addWidget(settings_section)
        
        # Processing section
        processing_section = self.create_processing_section()
        scroll_layout.addWidget(processing_section)
        
        # Add scroll area to main layout
        scroll_area.setWidget(scroll_content)
        layout.addWidget(scroll_area)
        
        return panel
    
    def create_video_selection_section(self):
        """Create video selection UI"""
        group = QGroupBox("1. Video Selection")
        layout = QVBoxLayout()
        
        # Buttons
        button_layout = QHBoxLayout()
        
        btn_add_folder = QPushButton("Add Folder")
        btn_add_folder.clicked.connect(self.add_folder)
        button_layout.addWidget(btn_add_folder)
        
        btn_add_videos = QPushButton("Add Video(s)")
        btn_add_videos.clicked.connect(self.add_videos)
        button_layout.addWidget(btn_add_videos)
        
        btn_clear = QPushButton("Clear All")
        btn_clear.clicked.connect(self.clear_videos)
        button_layout.addWidget(btn_clear)
        
        layout.addLayout(button_layout)
        
        # Video list. Elide long filenames to the panel width (full name on
        # hover) rather than letting them force the whole left column wider.
        self.video_list = QListWidget()
        self.video_list.setMinimumHeight(150)
        self.video_list.setTextElideMode(Qt.ElideMiddle)
        self.video_list.setWordWrap(False)
        self.video_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.video_list.currentRowChanged.connect(self.on_video_selected)
        layout.addWidget(self.video_list)
        
        # Navigation buttons
        nav_layout = QHBoxLayout()
        
        self.btn_previous = QPushButton("Previous")
        self.btn_previous.clicked.connect(self.previous_video)
        self.btn_previous.setEnabled(False)
        nav_layout.addWidget(self.btn_previous)
        
        self.btn_next = QPushButton("Next")
        self.btn_next.clicked.connect(self.next_video)
        self.btn_next.setEnabled(False)
        nav_layout.addWidget(self.btn_next)
        
        layout.addLayout(nav_layout)
        
        group.setLayout(layout)
        return group
    
    def create_settings_section(self):
        """Create settings UI"""
        group = QGroupBox("2. Configure Trim & Crop Settings")
        layout = QVBoxLayout()
        
        # Start position
        start_label = QLabel("Start Position:")
        start_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(start_label)
        
        self.start_time_input = QLineEdit()
        self.start_time_input.setPlaceholderText("00:00:00 (HH:MM:SS)")
        self.start_time_input.setEnabled(False)
        layout.addWidget(self.start_time_input)
        
        # Duration
        duration_label = QLabel("Duration:")
        duration_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(duration_label)
        
        duration_layout = QHBoxLayout()
        
        self.duration_combo = QComboBox()
        self.duration_combo.addItems(["Manual", "Original Video Duration", "1 minute", "5 minutes", "10 minutes", "20 minutes", "30 minutes", "1 hour", "Custom"])
        self.duration_combo.setCurrentText("Manual")
        self.duration_combo.setEnabled(False)
        self.duration_combo.currentTextChanged.connect(self.on_duration_changed)
        duration_layout.addWidget(self.duration_combo)
        
        # Custom duration inputs
        self.custom_duration_input = QLineEdit()
        self.custom_duration_input.setPlaceholderText("Value")
        self.custom_duration_input.setMaximumWidth(80)
        self.custom_duration_input.setText("5")
        self.custom_duration_input.setVisible(False)
        duration_layout.addWidget(self.custom_duration_input)
        
        self.custom_duration_unit = QComboBox()
        self.custom_duration_unit.addItems(["seconds", "minutes", "hours"])
        self.custom_duration_unit.setCurrentText("minutes")
        self.custom_duration_unit.setMaximumWidth(100)
        self.custom_duration_unit.setVisible(False)
        duration_layout.addWidget(self.custom_duration_unit)
        
        layout.addLayout(duration_layout)
        
        # Crop ROI
        crop_label = QLabel("Crop ROI (Optional):")
        crop_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(crop_label)
        
        crop_button_layout = QHBoxLayout()
        
        self.btn_draw_crop = QPushButton("Select Crop ROI")
        self.btn_draw_crop.clicked.connect(self.start_drawing_crop)
        self.btn_draw_crop.setEnabled(False)
        crop_button_layout.addWidget(self.btn_draw_crop)
        
        self.btn_clear_crop = QPushButton("Clear Crop")
        self.btn_clear_crop.clicked.connect(self.clear_crop)
        self.btn_clear_crop.setEnabled(False)
        crop_button_layout.addWidget(self.btn_clear_crop)
        
        layout.addLayout(crop_button_layout)
        
        self.crop_status_label = QLabel("No crop region defined")
        self.crop_status_label.setStyleSheet("color: #999999;")
        self.crop_status_label.setWordWrap(True)  # wrap instructions, don't widen the column
        layout.addWidget(self.crop_status_label)
        
        # Export as GIF option
        self.export_gif_check = QCheckBox("Export as GIF (looping, no audio)")
        self.export_gif_check.setChecked(False)
        self.export_gif_check.setEnabled(False)
        self.export_gif_check.setToolTip(
            "Export a looping .gif instead of an .mp4. Best for short clips — "
            "GIFs are far larger than video, so trim long videos down first.")
        self.export_gif_check.stateChanged.connect(self.on_export_gif_toggled)
        layout.addWidget(self.export_gif_check)

        # Output filename
        output_label = QLabel("Output Filename:")
        output_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(output_label)

        self.output_filename = QLineEdit()
        self.output_filename.setPlaceholderText("video_trimmed  (no extension needed)")
        self.output_filename.setEnabled(False)
        self.output_filename.textChanged.connect(self.update_filename_preview)
        layout.addWidget(self.output_filename)

        # Shows the full filename (with the extension we'll actually write) so
        # the user doesn't have to type — or worry about — .mp4 / .gif. Elides
        # when long; hover for the full name.
        self.output_filename_preview = ElidingLabel("")
        self.output_filename_preview.setStyleSheet("color: #888; font-style: italic;")
        layout.addWidget(self.output_filename_preview)

        # Image stabilization (optional, applied last in the pipeline)
        stab_label = QLabel("Image Stabilization (Optional):")
        stab_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(stab_label)

        self.stabilize_check = QCheckBox("Auto-stabilize shaky video (deshake)")
        self.stabilize_check.setChecked(False)
        self.stabilize_check.setEnabled(False)
        self.stabilize_check.setToolTip(
            "One-pass FFmpeg 'deshake' stabilization. Good for moderate handheld / "
            "head-mounted shake. Adds processing time and re-encodes the clip.")
        self.stabilize_check.stateChanged.connect(self.on_stabilize_toggled)
        layout.addWidget(self.stabilize_check)

        # Stabilization parameters (hidden until the checkbox is on)
        self.stab_params_widget = QWidget()
        stab_params_layout = QVBoxLayout()
        stab_params_layout.setContentsMargins(20, 0, 0, 0)

        # Shake range (deshake rx/ry). FFmpeg's deshake requires these to be a
        # multiple of 16, so the slider snaps to 16/32/48/64.
        range_row = QHBoxLayout()
        range_lbl = QLabel("Shake range:")
        range_lbl.setToolTip("Maximum shake (pixels) deshake will try to correct. "
                             "Higher = handles bigger jumps but crops in more. "
                             "Snaps to multiples of 16 (16/32/48/64).")
        range_row.addWidget(range_lbl)
        self.stab_range_slider = QSlider(Qt.Horizontal)
        self.stab_range_slider.setMinimum(16)
        self.stab_range_slider.setMaximum(64)
        self.stab_range_slider.setSingleStep(16)
        self.stab_range_slider.setPageStep(16)
        self.stab_range_slider.setTickInterval(16)
        self.stab_range_slider.setTickPosition(QSlider.TicksBelow)
        self.stab_range_slider.setValue(16)
        self.stab_range_slider.valueChanged.connect(self.on_stab_range_changed)
        range_row.addWidget(self.stab_range_slider)
        self.stab_range_value = QLabel("16 px")
        self.stab_range_value.setMinimumWidth(45)
        range_row.addWidget(self.stab_range_value)
        stab_params_layout.addLayout(range_row)

        # Border fill (deshake edge). Stabilization shifts each frame to cancel
        # shake, exposing empty wedges at the edges; this controls how they fill.
        edge_help = (
            "<b>Border fill</b> — how to fill the empty edges that appear when a "
            "frame is shifted to cancel out shake:<br><br>"
            "<b>mirror</b>: reflect the pixels just inside the frame outward. "
            "Usually the most natural-looking fill (recommended).<br><br>"
            "<b>clamp</b>: stretch the outermost edge pixels outward. Can leave "
            "slight smears along the borders.<br><br>"
            "<b>original</b>: fill the exposed borders with the original, "
            "un-stabilized footage, so the very edges still jitter while the "
            "center stays steady.<br><br>"
            "<b>blank</b>: fill the exposed borders with solid black. Cleanest, "
            "but you'll see thin black bars wobble at the edges."
        )
        edge_item_help = {
            "mirror": "Reflect edge pixels outward — most natural-looking (recommended).",
            "clamp": "Stretch the outermost pixels outward — can leave slight smears.",
            "original": "Show the original un-stabilized footage at the edges — borders still jitter.",
            "blank": "Fill the edges with solid black — clean, but black bars wobble.",
        }

        edge_row = QHBoxLayout()
        edge_lbl = QLabel("Border fill:")
        edge_lbl.setToolTip(edge_help)
        edge_row.addWidget(edge_lbl)
        self.stab_edge_combo = QComboBox()
        self.stab_edge_combo.addItems(["mirror", "clamp", "original", "blank"])
        self.stab_edge_combo.setCurrentText("mirror")
        # Widen so the option names aren't clipped, and give the whole control
        # plus each individual entry an explanatory hover tooltip.
        self.stab_edge_combo.setMinimumWidth(150)
        self.stab_edge_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.stab_edge_combo.setToolTip(edge_help)
        for i in range(self.stab_edge_combo.count()):
            name = self.stab_edge_combo.itemText(i)
            self.stab_edge_combo.setItemData(i, edge_item_help[name], Qt.ToolTipRole)
        self.stab_edge_combo.currentTextChanged.connect(self.on_stab_edge_changed)
        edge_row.addWidget(self.stab_edge_combo)

        # Small "ⓘ" info marker with the full explanation on hover.
        edge_info = QLabel("ⓘ")
        edge_info.setToolTip(edge_help)
        edge_info.setStyleSheet("color: #0078d4; font-weight: bold;")
        edge_info.setCursor(Qt.WhatsThisCursor)
        edge_row.addWidget(edge_info)

        edge_row.addStretch()
        stab_params_layout.addLayout(edge_row)

        # Zoom to hide edges (crop off the wobbling stabilization borders)
        zoom_help = (
            "<b>Zoom to hide edges</b> — instead of filling the exposed borders, "
            "zoom in slightly and crop them off entirely.<br><br>"
            "After stabilizing, the frame is scaled up by this amount and "
            "centre-cropped back to its original size, so the wobbling edges are "
            "pushed off-screen. The trade-off is a slightly tighter framing and a "
            "small loss of resolution.<br><br>"
            "<b>0% = Off</b> (borders are filled using the Border fill mode "
            "above). Roughly 8–12% is enough to hide the borders at higher "
            "shake-range settings."
        )
        zoom_row = QHBoxLayout()
        zoom_lbl = QLabel("Zoom to hide edges:")
        zoom_lbl.setToolTip(zoom_help)
        zoom_row.addWidget(zoom_lbl)
        self.stab_zoom_slider = QSlider(Qt.Horizontal)
        self.stab_zoom_slider.setMinimum(0)
        self.stab_zoom_slider.setMaximum(20)
        self.stab_zoom_slider.setSingleStep(1)
        self.stab_zoom_slider.setPageStep(2)
        self.stab_zoom_slider.setValue(0)
        self.stab_zoom_slider.setToolTip(zoom_help)
        self.stab_zoom_slider.valueChanged.connect(self.on_stab_zoom_changed)
        zoom_row.addWidget(self.stab_zoom_slider)
        self.stab_zoom_value = QLabel("Off")
        self.stab_zoom_value.setMinimumWidth(45)
        zoom_row.addWidget(self.stab_zoom_value)
        zoom_info = QLabel("ⓘ")
        zoom_info.setToolTip(zoom_help)
        zoom_info.setStyleSheet("color: #0078d4; font-weight: bold;")
        zoom_info.setCursor(Qt.WhatsThisCursor)
        zoom_row.addWidget(zoom_info)
        stab_params_layout.addLayout(zoom_row)

        # Preview button (renders a short stabilized sample and plays it)
        self.btn_preview_stab = QPushButton("Preview Stabilization (first 8s)")
        self.btn_preview_stab.clicked.connect(self.preview_stabilization)
        stab_params_layout.addWidget(self.btn_preview_stab)

        self.stab_params_widget.setLayout(stab_params_layout)
        self.stab_params_widget.setVisible(False)
        layout.addWidget(self.stab_params_widget)

        # Add to queue button
        layout.addSpacing(10)
        self.btn_add_to_queue = QPushButton("+ Add Video to Processing Queue")
        self.btn_add_to_queue.clicked.connect(self.add_to_queue)
        self.btn_add_to_queue.setEnabled(False)
        self.btn_add_to_queue.setStyleSheet("""
            QPushButton {
                background-color: #28a745;
                color: white;
                padding: 10px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #218838;
            }
            QPushButton:disabled {
                background-color: #3f3f3f;
                color: #888888;
            }
        """)
        layout.addWidget(self.btn_add_to_queue)
        
        layout.addStretch()
        
        group.setLayout(layout)
        return group
    
    def create_processing_section(self):
        """Create processing controls"""
        group = QGroupBox("3. Batch Processing")
        layout = QVBoxLayout()
        
        # Queue status
        self.queue_status_label = QLabel("Clips in queue: 0")
        self.queue_status_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(self.queue_status_label)
        
        # Queue list widget
        queue_label = QLabel("Queued Clips:")
        queue_label.setFont(QFont("Arial", 9, QFont.Bold))
        layout.addWidget(queue_label)
        
        self.queue_table = QTableWidget()
        self.queue_table.setColumnCount(4)  # Added Remove column
        self.queue_table.setHorizontalHeaderLabels(["", "Clip Name", "Duration", "Origin"])
        self.queue_table.setMinimumHeight(150)  # Show at least 5 rows
        self.queue_table.setEditTriggers(QTableWidget.DoubleClicked)  # Allow double-click editing on clip name
        self.queue_table.setSelectionBehavior(QTableWidget.SelectRows)
        header = self.queue_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        self.queue_table.setColumnWidth(0, 28)   # Remove button
        self.queue_table.setColumnWidth(2, 62)   # Duration
        self.queue_table.verticalHeader().setDefaultSectionSize(22)  # Smaller row height
        self.queue_table.setStyleSheet("""
            QTableWidget {
                background-color: #2b2b2b;
                border: 1px solid #3f3f3f;
                color: #cccccc;
                font-size: 8pt;
                gridline-color: #3f3f3f;
            }
            QTableWidget::item {
                padding: 1px;
            }
            QHeaderView::section {
                background-color: #3f3f3f;
                color: #cccccc;
                padding: 3px;
                border: 1px solid #2b2b2b;
                font-weight: bold;
                font-size: 8pt;
            }
        """)
        self.queue_table.cellChanged.connect(self.on_clip_name_changed)
        layout.addWidget(self.queue_table)
        
        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        
        # Elide the long "Processing video N/M: <filename>" status so it can't
        # force the whole left column wider (full text on hover).
        self.progress_label = ElidingLabel("", mode=Qt.ElideRight)
        self.progress_label.setStyleSheet("color: #999999;")
        layout.addWidget(self.progress_label)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.btn_start_batch = QPushButton("Start Batch Processing")
        self.btn_start_batch.clicked.connect(self.start_batch_processing)
        self.btn_start_batch.setEnabled(False)
        self.btn_start_batch.setStyleSheet("""
            QPushButton {
                background-color: #28a745;
                color: white;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #218838;
            }
            QPushButton:disabled {
                background-color: #3f3f3f;
                color: #888888;
            }
        """)
        button_layout.addWidget(self.btn_start_batch)
        
        self.btn_cancel_batch = QPushButton("Cancel")
        self.btn_cancel_batch.clicked.connect(self.cancel_batch_processing)
        self.btn_cancel_batch.setEnabled(False)
        button_layout.addWidget(self.btn_cancel_batch)
        
        layout.addLayout(button_layout)
        
        # --- FFmpeg output (raw, verbose) ---
        output_label = QLabel("FFmpeg Output:")
        output_label.setFont(QFont("Arial", 9, QFont.Bold))
        layout.addWidget(output_label)

        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        self.output_text.setMinimumHeight(200)
        self.output_text.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                font-family: 'Menlo', 'Consolas', 'Courier New', monospace;
                font-size: 9pt;
            }
        """)
        layout.addWidget(self.output_text)

        self.btn_copy_logs = QPushButton("Copy FFmpeg Output Logs to Clipboard")
        self.btn_copy_logs.clicked.connect(self.copy_logs_to_clipboard)
        self.btn_copy_logs.setStyleSheet(BLUE_BUTTON_STYLE)
        layout.addWidget(self.btn_copy_logs)

        # --- Session log (high-level actions + distilled errors) ---
        session_label = QLabel("Session Logs:")
        session_label.setFont(QFont("Arial", 9, QFont.Bold))
        layout.addWidget(session_label)

        self.session_text = QTextEdit()
        self.session_text.setReadOnly(True)
        self.session_text.setMinimumHeight(200)
        self.session_text.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                font-family: 'Menlo', 'Consolas', 'Courier New', monospace;
                font-size: 9pt;
            }
        """)
        layout.addWidget(self.session_text)

        self.btn_copy_session = QPushButton("Copy Session Logs to Clipboard")
        self.btn_copy_session.clicked.connect(self.copy_session_to_clipboard)
        self.btn_copy_session.setStyleSheet(BLUE_BUTTON_STYLE)
        layout.addWidget(self.btn_copy_session)

        group.setLayout(layout)
        return group
    
    def create_right_panel(self):
        """Create the right panel with preview"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # Preview section
        preview_group = QGroupBox("Video Preview")
        preview_layout = QVBoxLayout()
        
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("background-color: black; border: 2px solid #0078d4;")
        self.preview_label.setMinimumSize(480, 270)  # 16:9 floor; stretches to fill
        self.preview_label.setText("Select a video to begin")

        # Scrubbing, cropping and playback all render into this one label.
        preview_layout.addWidget(self.preview_label, stretch=1)
        
        # Start position controls (moved inside preview group, closer to video)
        position_controls = QVBoxLayout()
        position_controls.setSpacing(5)
        
        # Time display (single slider mode)
        self.time_label = QLabel("Start Time: 00:00:00")
        self.time_label.setFont(QFont("Arial", 12, QFont.Bold))
        self.time_label.setAlignment(Qt.AlignCenter)
        self.time_label.setVisible(False)  # Hidden by default (Manual mode is default)
        position_controls.addWidget(self.time_label)

        # Time display (Manual/range slider mode)
        self.manual_time_label = QLabel("Start: 00:00:00  |  Stop: 00:00:00  |  Duration: 00:00:00")
        self.manual_time_label.setFont(QFont("Arial", 12, QFont.Bold))
        self.manual_time_label.setAlignment(Qt.AlignCenter)
        self.manual_time_label.setVisible(True)  # Visible by default (Manual mode)
        position_controls.addWidget(self.manual_time_label)

        # Single slider (non-Manual modes)
        self.position_slider = QSlider(Qt.Horizontal)
        self.position_slider.setMinimum(0)
        self.position_slider.setMaximum(100)
        self.position_slider.setValue(0)
        self.position_slider.setEnabled(False)
        self.position_slider.setVisible(False)  # Hidden by default (Manual mode)
        self.position_slider.valueChanged.connect(self.on_slider_changed)
        position_controls.addWidget(self.position_slider)

        # Range slider (Manual mode — dual handles for start/stop)
        self.time_range_slider = TimeRangeSlider()
        self.time_range_slider.setEnabled(False)
        self.time_range_slider.setVisible(True)  # Visible by default (Manual mode)
        self.time_range_slider.rangeChanged.connect(self.on_range_slider_changed)
        self.time_range_slider.handleActivated.connect(self.on_range_handle_activated)
        position_controls.addWidget(self.time_range_slider)
        
        # Scrub with the range slider and the ±time buttons below. (There is no
        # play button: QtMultimedia playback was unreliable here — see the
        # import-block note — so the tool navigates by stepping to still
        # frames. The stabilization preview still animates via the internal
        # OpenCV playback engine.)

        # Adjustment buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        adjustments = [("-60s", -60), ("-30s", -30), ("-10s", -10), ("-1s", -1),
                      ("+1s", +1), ("+10s", +10), ("+30s", +30), ("+60s", +60)]
        
        self.adjustment_buttons = []
        for label, seconds in adjustments:
            btn = QPushButton(label)
            btn.setFixedWidth(60)
            btn.clicked.connect(lambda checked, s=seconds: self.adjust_position(s))
            # Hold the button down to keep stepping instead of clicking repeatedly.
            btn.setAutoRepeat(True)
            btn.setAutoRepeatDelay(400)      # ms before the repeat kicks in
            btn.setAutoRepeatInterval(120)   # ms between repeated steps
            btn.setEnabled(False)
            button_layout.addWidget(btn)
            self.adjustment_buttons.append(btn)
        
        button_layout.addStretch()
        position_controls.addLayout(button_layout)
        
        preview_layout.addLayout(position_controls)
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group, stretch=1)
        
        return panel
    
    # Video selection methods
    def add_folder(self):
        """Add all videos from a folder"""
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv')
            for filename in os.listdir(folder):
                if filename.lower().endswith(video_extensions):
                    video_path = os.path.join(folder, filename)
                    self.add_video_to_list(video_path)
    
    def add_videos(self):
        """Add individual videos"""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Videos",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.flv *.wmv);;All Files (*)"
        )
        for file_path in files:
            self.add_video_to_list(file_path)
    
    def add_video_to_list(self, video_path: str):
        """Add a video to the list"""
        # Check if already in list
        for config in self.video_configs:
            if config.video_path == video_path:
                return
        
        # Create config
        config = VideoTrimConfig(video_path)
        self.video_configs.append(config)
        net = " (network drive — will be staged locally when trimming)" \
            if is_network_path(video_path) else ""
        self.log_session(f"Added video: {os.path.basename(video_path)}{net}")
        
        # Add to list widget (full path on hover, since the name is elided)
        item = QListWidgetItem(f"📹 {os.path.basename(video_path)}")
        item.setToolTip(video_path)
        self.video_list.addItem(item)
        
        # Enable navigation
        self.btn_previous.setEnabled(len(self.video_configs) > 1)
        self.btn_next.setEnabled(len(self.video_configs) > 1)
        
        # Load first video automatically
        if len(self.video_configs) == 1:
            self.video_list.setCurrentRow(0)
    
    def clear_videos(self):
        """Clear all videos"""
        self.video_configs = []
        self.video_list.clear()
        self.processing_queue = []
        self.queue_table.setRowCount(0)  # Clear all rows from table
        self.update_queue_status()
        self.btn_previous.setEnabled(False)
        self.btn_next.setEnabled(False)
    
    def on_video_selected(self, row):
        """Handle video selection"""
        if row >= 0 and row < len(self.video_configs):
            self.current_config_idx = row
            self.load_current_video()
    
    def previous_video(self):
        """Go to previous video"""
        if self.current_config_idx > 0:
            self.video_list.setCurrentRow(self.current_config_idx - 1)
    
    def next_video(self):
        """Go to next video"""
        if self.current_config_idx < len(self.video_configs) - 1:
            self.video_list.setCurrentRow(self.current_config_idx + 1)
    
    def load_current_video(self):
        """Load the currently selected video"""
        if self.current_config_idx >= len(self.video_configs):
            return
        
        config = self.video_configs[self.current_config_idx]

        # Stop any playback before swapping the capture out from under it.
        if self.is_playing:
            self._stop_playback()
        self._playback_cap = None
        self._playback_pos_time = None

        # Release previous video
        if self.preview_cap:
            self.preview_cap.release()
        
        # Open video
        self.preview_cap = cv2.VideoCapture(config.video_path)
        if not self.preview_cap.isOpened():
            QMessageBox.critical(self, "Error", "Could not open video file.")
            return
        
        # Get properties
        config.width = int(self.preview_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        config.height = int(self.preview_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        config.fps = self.preview_cap.get(cv2.CAP_PROP_FPS)
        # Some codecs/containers report fps as 0 or NaN via OpenCV (and which
        # backend is used varies by OS). Fall back to a sane default so we never
        # divide by zero.
        if not config.fps or config.fps <= 0 or config.fps != config.fps:  # NaN != NaN
            config.fps = 30.0
            QMessageBox.warning(
                self, "Unknown Frame Rate",
                "This video's frame rate could not be read; assuming 30 fps. "
                "Trim times will be based on that estimate.")
        total_frames = int(self.preview_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        config.total_duration = total_frames / config.fps if config.fps > 0 else 0.0
        
        # Set default duration to full video if not configured
        if not config.configured:
            config.duration = config.total_duration
        
        # Read first frame
        ret, frame = self.preview_cap.read()
        if ret:
            config.first_frame = frame.copy()
            self.current_frame = frame.copy()
        
        # Set default output filename
        if not config.output_filename:
            base_name = os.path.splitext(os.path.basename(config.video_path))[0]
            ext = '.gif' if config.export_gif else '.mp4'
            config.output_filename = f"{base_name}_trimmed{ext}"
        
        # Update UI (show the bare name; the extension appears in the preview)
        self.output_filename.setText(
            os.path.splitext(config.output_filename)[0])
        self.output_filename.setEnabled(True)
        
        # Enable controls
        self.position_slider.setEnabled(True)
        self.position_slider.setMaximum(int(config.total_duration * 10))
        self.position_slider.setValue(int(config.start_time * 10))

        # Initialize range slider
        self.time_range_slider.setEnabled(True)
        self.time_range_slider.setRange(0, config.total_duration)
        self.time_range_slider.setLow(config.start_time)
        self.time_range_slider.setHigh(
            config.stop_time if config.stop_time is not None else config.total_duration)

        for btn in self.adjustment_buttons:
            btn.setEnabled(True)

        self.duration_combo.setEnabled(True)
        self.btn_draw_crop.setEnabled(True)
        self.start_time_input.setEnabled(True)
        self.export_gif_check.setEnabled(True)
        self.stabilize_check.setEnabled(True)
        self.btn_add_to_queue.setEnabled(True)

        # Trigger UI mode update (show correct slider for current duration mode)
        self.on_duration_changed(self.duration_combo.currentText())

        # Restore settings if configured
        self.restore_video_settings(config)
        
        # Update preview
        self.update_preview()
    
    def restore_video_settings(self, config: VideoTrimConfig):
        """Restore settings for a video"""
        # Sync the 'Export as GIF' checkbox without re-triggering the toggle
        # handler (which would rewrite the filename we just restored).
        self.export_gif_check.blockSignals(True)
        self.export_gif_check.setChecked(config.export_gif)
        self.export_gif_check.blockSignals(False)

        # Sync stabilization controls (block signals so we don't clobber config)
        self.stabilize_check.blockSignals(True)
        self.stabilize_check.setChecked(config.stabilize)
        self.stabilize_check.blockSignals(False)
        self.stab_params_widget.setVisible(config.stabilize)
        self.stab_range_slider.blockSignals(True)
        self.stab_range_slider.setValue(config.stab_range)
        self.stab_range_slider.blockSignals(False)
        self.stab_range_value.setText(f"{config.stab_range} px")
        self.stab_edge_combo.blockSignals(True)
        self.stab_edge_combo.setCurrentText(config.stab_edge)
        self.stab_edge_combo.blockSignals(False)
        self.stab_zoom_slider.blockSignals(True)
        self.stab_zoom_slider.setValue(config.stab_zoom)
        self.stab_zoom_slider.blockSignals(False)
        self.stab_zoom_value.setText(
            "Off" if config.stab_zoom == 0 else f"{config.stab_zoom}%")

        # Update start time display
        self.start_time_input.setText(self.format_time(config.start_time))
        self.time_label.setText(f"Start Time: {self.format_time(config.start_time)}")

        # Update manual time label if stop_time is set
        if config.stop_time is not None:
            self.manual_time_label.setText(
                f"Start: {self.format_time(config.start_time)}  |  "
                f"Stop: {self.format_time(config.stop_time)}  |  "
                f"Duration: {self.format_time(config.stop_time - config.start_time)}"
            )

        # Update crop status
        if len(config.crop_polygon) >= 3:
            self.crop_status_label.setText(f"✓ Crop region set with {len(config.crop_polygon)} points")
            self.crop_status_label.setStyleSheet("color: #4caf50; font-weight: bold;")
            self.btn_clear_crop.setEnabled(True)
        else:
            self.crop_status_label.setText("No crop region defined")
            self.crop_status_label.setStyleSheet("color: #999999;")
            self.btn_clear_crop.setEnabled(False)
    
    def on_slider_changed(self, value):
        """Handle slider value change"""
        if self.current_config_idx >= len(self.video_configs):
            return
        
        config = self.video_configs[self.current_config_idx]
        config.start_time = value / 10.0
        
        self.start_time_input.setText(self.format_time(config.start_time))
        self.time_label.setText(f"Start Time: {self.format_time(config.start_time)}")
        self.update_preview()
    
    def on_range_slider_changed(self, start_sec, stop_sec):
        """Handle range slider value changes (Manual mode)."""
        if self.current_config_idx >= len(self.video_configs):
            return

        config = self.video_configs[self.current_config_idx]
        config.start_time = start_sec
        config.stop_time = stop_sec
        config.duration = stop_sec - start_sec

        # Update text inputs
        self.start_time_input.setText(self.format_time(config.start_time))
        self.manual_time_label.setText(
            f"Start: {self.format_time(config.start_time)}  |  "
            f"Stop: {self.format_time(config.stop_time)}  |  "
            f"Duration: {self.format_time(config.duration)}"
        )

        # Preview the frame for whichever handle is active
        self.update_preview()

    def on_range_handle_activated(self, handle_name):
        """Track which range slider handle is being dragged."""
        self.active_range_handle = handle_name

    def adjust_position(self, seconds):
        """Adjust position by seconds (works with both single slider and range slider)."""
        if self.current_config_idx >= len(self.video_configs):
            return

        config = self.video_configs[self.current_config_idx]

        if self.duration_combo.currentText() == "Manual":
            # In Manual mode, adjust whichever handle was last touched
            if self.active_range_handle == 'stop' and config.stop_time is not None:
                new_stop = max(config.start_time + 0.1,
                               min(config.total_duration, config.stop_time + seconds))
                self.time_range_slider.setHigh(new_stop)
            else:
                stop_limit = config.stop_time if config.stop_time is not None else config.total_duration
                new_start = max(0, min(stop_limit - 0.1, config.start_time + seconds))
                self.time_range_slider.setLow(new_start)
        else:
            new_position = max(0, min(config.total_duration, config.start_time + seconds))
            self.position_slider.setValue(int(new_position * 10))

    def on_duration_changed(self, text):
        """Handle duration selection change."""
        is_custom = text == "Custom"
        is_manual = text == "Manual"

        # Toggle custom duration inputs
        self.custom_duration_input.setVisible(is_custom)
        self.custom_duration_unit.setVisible(is_custom)

        # Toggle between single slider and range slider
        self.position_slider.setVisible(not is_manual)
        self.time_label.setVisible(not is_manual)
        self.time_range_slider.setVisible(is_manual)
        self.manual_time_label.setVisible(is_manual)

        # Update config
        if self.current_config_idx < len(self.video_configs):
            config = self.video_configs[self.current_config_idx]
            if is_manual:
                # Initialize stop_time if not set
                if config.stop_time is None:
                    config.stop_time = config.total_duration if config.total_duration > 0 else 300.0
                config.duration = config.stop_time - config.start_time
                # Sync range slider
                if config.total_duration > 0:
                    self.time_range_slider.setRange(0, config.total_duration)
                    self.time_range_slider.setLow(config.start_time)
                    self.time_range_slider.setHigh(config.stop_time)
                self.manual_time_label.setText(
                    f"Start: {self.format_time(config.start_time)}  |  "
                    f"Stop: {self.format_time(config.stop_time)}  |  "
                    f"Duration: {self.format_time(config.duration)}"
                )
            else:
                config.stop_time = None
                config.duration = self.get_duration_from_ui()
    
    def get_duration_from_ui(self) -> float:
        """Get duration in seconds from UI"""
        selected = self.duration_combo.currentText()

        # Manual mode: duration = stop_time - start_time
        if selected == "Manual":
            if self.current_config_idx < len(self.video_configs):
                config = self.video_configs[self.current_config_idx]
                if config.stop_time is not None:
                    return max(0.1, config.stop_time - config.start_time)
            return 300  # Fallback

        # Handle original video duration
        if selected == "Original Video Duration":
            if self.current_config_idx < len(self.video_configs):
                config = self.video_configs[self.current_config_idx]
                return config.total_duration
            return 300  # Fallback default
        
        duration_map = {
            "1 minute": 60,
            "5 minutes": 300,
            "10 minutes": 600,
            "20 minutes": 1200,
            "30 minutes": 1800,
            "1 hour": 3600
        }
        
        if selected == "Custom":
            try:
                value = float(self.custom_duration_input.text())
                unit = self.custom_duration_unit.currentText()
                
                if unit == "seconds":
                    return value
                elif unit == "minutes":
                    return value * 60
                elif unit == "hours":
                    return value * 3600
            except:
                return 300
        
        return duration_map.get(selected, 300)
    
    def start_drawing_crop(self):
        """Start drawing crop region"""
        if self.current_config_idx >= len(self.video_configs):
            return
        
        # Crop drawing happens on the still frame — stop playback and restore it.
        if self.is_playing:
            self._stop_playback(rewind=True)

        self.drawing_crop = True
        config = self.video_configs[self.current_config_idx]
        config.crop_polygon = []

        self.btn_draw_crop.setEnabled(False)
        self.crop_status_label.setText("Drawing... Click to add points. Press ENTER when done.")
        self.crop_status_label.setStyleSheet("color: #28a745; font-weight: bold;")
        
        self.preview_label.setMouseTracking(True)
        self.preview_label.mousePressEvent = self.on_preview_click
        self.preview_label.setFocusPolicy(Qt.StrongFocus)
        self.preview_label.setFocus()
        self.preview_label.keyPressEvent = self.on_preview_key_press
    
    def on_preview_click(self, event):
        """Handle preview click for crop drawing"""
        if not self.drawing_crop or self.current_config_idx >= len(self.video_configs):
            return
        
        config = self.video_configs[self.current_config_idx]
        if self.current_frame is None:
            return
        
        # Get click coordinates
        label_width = self.preview_label.width()
        label_height = self.preview_label.height()
        
        frame_height, frame_width = self.current_frame.shape[:2]
        scale = min(label_width / frame_width, label_height / frame_height)
        
        x = int((event.x() - (label_width - frame_width * scale) / 2) / scale)
        y = int((event.y() - (label_height - frame_height * scale) / 2) / scale)
        
        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        
        config.crop_polygon.append((x, y))
        self.update_preview()
        
        self.crop_status_label.setText(f"{len(config.crop_polygon)} points defined. Press ENTER when done.")
    
    def on_preview_key_press(self, event):
        """Handle key press on preview"""
        if event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            if self.drawing_crop:
                self.finish_drawing_crop()
    
    def finish_drawing_crop(self):
        """Finish drawing crop region"""
        if self.current_config_idx >= len(self.video_configs):
            return
        
        config = self.video_configs[self.current_config_idx]
        
        if len(config.crop_polygon) < 3:
            QMessageBox.warning(self, "Invalid Crop", "Please define at least 3 points for the crop region.")
            return
        
        self.drawing_crop = False
        self.btn_draw_crop.setEnabled(True)
        self.btn_clear_crop.setEnabled(True)
        
        self.crop_status_label.setText(f"✓ Crop region set with {len(config.crop_polygon)} points")
        self.crop_status_label.setStyleSheet("color: #4caf50; font-weight: bold;")
        
        self.preview_label.setMouseTracking(False)
        self.preview_label.setFocusPolicy(Qt.NoFocus)
        
        self.update_preview()
    
    def clear_crop(self):
        """Clear crop region"""
        if self.current_config_idx >= len(self.video_configs):
            return
        
        config = self.video_configs[self.current_config_idx]
        config.crop_polygon = []
        
        self.drawing_crop = False
        self.btn_draw_crop.setEnabled(True)
        self.btn_clear_crop.setEnabled(False)
        
        self.crop_status_label.setText("No crop region defined")
        self.crop_status_label.setStyleSheet("color: #999999;")
        
        self.preview_label.setMouseTracking(False)
        self.update_preview()
    
    def _playback_interval_ms(self):
        """Timer interval for the current fps (real-time, 1x)."""
        fps = self._playback_fps if self._playback_fps and self._playback_fps > 0 else 30.0
        return max(10, int(round(1000.0 / fps)))

    def _start_playback(self, cap, fps, start_time, stop_time, owns_cap=False):
        """Begin frame-stepping *cap* from start_time up to stop_time."""
        self._playback_cap = cap
        self._playback_fps = fps if fps and fps > 0 else 30.0
        self._playback_stop_time = stop_time
        self._playback_owns_cap = owns_cap

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_time * self._playback_fps))

        self.is_playing = True
        self.playback_timer.start(self._playback_interval_ms())

    def _stop_playback(self, rewind=False):
        """Stop the playback timer. With rewind=True, snap back to the config frame."""
        self.playback_timer.stop()
        self.is_playing = False

        if self._playback_owns_cap and self._playback_cap is not None:
            self._playback_cap.release()
            self._playback_cap = None
            self._playback_owns_cap = False

        was_previewing = self._previewing
        self._previewing = False

        if rewind:
            self._playback_pos_time = None
            # Restore the still frame for the configured trim position.
            self.update_preview()
        elif was_previewing:
            self._playback_pos_time = None
            self.update_preview()

    def _on_playback_tick(self):
        """Render the next frame; stop at the trim stop time or end of stream."""
        cap = self._playback_cap
        if cap is None:
            self._stop_playback(rewind=True)
            return

        ret, frame = cap.read()
        if not ret:
            self._stop_playback(rewind=True)
            return

        fps = self._playback_fps if self._playback_fps > 0 else 30.0
        cur_time = cap.get(cv2.CAP_PROP_POS_FRAMES) / fps

        if self._playback_stop_time is not None and cur_time >= self._playback_stop_time:
            self._stop_playback(rewind=True)
            return

        self._playback_pos_time = cur_time
        self.current_frame = frame.copy()

        # Overlay the crop polygon on the real clip, but not on the standalone
        # stabilization preview (its geometry no longer matches the source).
        polygon = ()
        if not self._previewing and self.current_config_idx < len(self.video_configs):
            polygon = self.video_configs[self.current_config_idx].crop_polygon

        self._render_frame_to_label(frame, polygon)

    def _render_frame_to_label(self, frame, polygon=()):
        """Draw *frame* (plus an optional crop polygon) into the preview label."""
        frame_display = frame.copy()

        if len(polygon) > 0:
            for i in range(len(polygon)):
                pt1 = polygon[i]
                pt2 = polygon[(i + 1) % len(polygon)]
                cv2.line(frame_display, pt1, pt2, (0, 255, 0), 2)
            for pt in polygon:
                cv2.circle(frame_display, pt, 5, (0, 255, 0), -1)

        frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        qt_image = QImage(frame_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.preview_label.setPixmap(pixmap.scaled(
            self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def update_preview(self):
        """Update video preview"""
        if self.current_config_idx >= len(self.video_configs) or not self.preview_cap:
            return

        # Scrubbing/crop shows a still frame — stop playback so the two don't
        # fight over the capture's read position.
        if self.is_playing:
            self._stop_playback()
            self._playback_pos_time = None

        config = self.video_configs[self.current_config_idx]

        # Determine which time to preview: stop frame when stop handle is active
        if (self.duration_combo.currentText() == "Manual"
                and self.active_range_handle == 'stop'
                and config.stop_time is not None):
            preview_time = config.stop_time
        else:
            preview_time = config.start_time

        # Seek to position
        frame_number = int(preview_time * config.fps)
        self.preview_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.preview_cap.read()

        if not ret:
            return

        self.current_frame = frame.copy()
        self._render_frame_to_label(frame, config.crop_polygon)
    
    @staticmethod
    def _with_extension(name: str, ext: str) -> str:
        """Return `name` with the given extension (.mp4/.gif).

        Swaps a recognized video/gif extension; appends otherwise so a bare
        name like "clip" becomes "clip.gif".
        """
        base, cur_ext = os.path.splitext(name)
        if cur_ext.lower() in ('.mp4', '.gif'):
            return base + ext
        return name + ext

    def on_export_gif_toggled(self, _state):
        """Update the shown extension when 'Export as GIF' changes."""
        is_gif = self.export_gif_check.isChecked()
        ext = '.gif' if is_gif else '.mp4'

        text = self.output_filename.text().strip()
        self.update_filename_preview()

        if self.current_config_idx < len(self.video_configs):
            config = self.video_configs[self.current_config_idx]
            config.export_gif = is_gif
            if text:
                config.output_filename = self._with_extension(text, ext)

    def update_filename_preview(self):
        """Show the full output filename (with extension) below the text box."""
        text = self.output_filename.text().strip()
        ext = '.gif' if self.export_gif_check.isChecked() else '.mp4'
        if text:
            full = self._with_extension(text, ext)
            self.output_filename_preview.setText(f"Saves as:  {full}")
            self.output_filename.setToolTip(full)
        else:
            self.output_filename_preview.setText("")
            self.output_filename.setToolTip("")

    def on_stabilize_toggled(self, _state):
        """Show/hide stabilization params and store the flag on the config."""
        on = self.stabilize_check.isChecked()
        self.stab_params_widget.setVisible(on)
        if self.current_config_idx < len(self.video_configs):
            self.video_configs[self.current_config_idx].stabilize = on

    def on_stab_range_changed(self, value):
        """Snap the shake range to a multiple of 16 (deshake requires it)."""
        snapped = max(16, min(64, int(round(value / 16.0)) * 16))
        if snapped != value:
            self.stab_range_slider.blockSignals(True)
            self.stab_range_slider.setValue(snapped)
            self.stab_range_slider.blockSignals(False)
        self.stab_range_value.setText(f"{snapped} px")
        if self.current_config_idx < len(self.video_configs):
            self.video_configs[self.current_config_idx].stab_range = snapped

    def on_stab_edge_changed(self, text):
        """Store the deshake border-fill mode on the config."""
        if self.current_config_idx < len(self.video_configs):
            self.video_configs[self.current_config_idx].stab_edge = text

    def on_stab_zoom_changed(self, value):
        """Store the post-stabilization zoom (%) and update its label."""
        self.stab_zoom_value.setText("Off" if value == 0 else f"{value}%")
        if self.current_config_idx < len(self.video_configs):
            self.video_configs[self.current_config_idx].stab_zoom = value

    def preview_stabilization(self):
        """Render a short, downscaled stabilized sample and play it.

        The preview starts at the current Start position and covers the next
        ~8 seconds. It is deliberately downscaled and encoded with a fast preset
        so it renders quickly with immediate visible progress — deshake's cost
        scales with resolution and rx², so full-res previews feel like they hang.
        """
        if self.current_config_idx >= len(self.video_configs):
            return

        if find_ffmpeg() is None:
            QMessageBox.critical(
                self, "FFmpeg Not Found",
                "FFmpeg could not be found on your system PATH.")
            return

        # Don't run two ffmpeg jobs at once.
        if (self._preview_worker and self._preview_worker.isRunning()) or \
                (self.processor and self.processor.isRunning()):
            return

        src = self.video_configs[self.current_config_idx]

        preview_path = os.path.join(tempfile.gettempdir(), "fnt_stab_preview.mp4")
        self._preview_out_path = preview_path

        # Preview window: from the current Start position for up to 8 s.
        start = src.start_time
        remaining = max(0.5, src.total_duration - start)
        dur = min(8.0, remaining)
        end = start + dur

        # Downscale for speed. deshake's rx/ry must stay a multiple of 16, so
        # scale it by the same ratio and re-snap.
        preview_w = 640 if (src.width and src.width > 640) else (src.width or 0)
        ratio = (preview_w / src.width) if (src.width and preview_w) else 1.0
        rng = max(16, min(64, int(round((src.stab_range * ratio) / 16.0)) * 16))

        downscale = bool(preview_w and src.width and preview_w < src.width)
        if downscale and src.height:
            # Explicit even dimensions so the optional zoom crop has a known size.
            cur_w = preview_w - (preview_w % 2)
            cur_h = int(round(src.height * cur_w / src.width))
            cur_h -= cur_h % 2
        else:
            cur_w, cur_h = src.width, src.height

        vf_parts = []
        if downscale:
            vf_parts.append(f"scale={cur_w}:{cur_h}")
        vf_parts.append(f"deshake=rx={rng}:ry={rng}:edge={src.stab_edge}")
        # Optional zoom-in to crop off the wobbling stabilization borders.
        if src.stab_zoom and src.stab_zoom > 0 and cur_w and cur_h:
            z = 1.0 + src.stab_zoom / 100.0
            vf_parts.append(f"scale=iw*{z}:ih*{z}")
            vf_parts.append(f"crop={cur_w}:{cur_h}")
        vf = ",".join(vf_parts)

        command = [
            "ffmpeg", "-y", "-nostdin", "-hwaccel", "none", "-threads", "4",
            "-ss", str(start), "-to", str(end), "-i", src.video_path,
            "-vf", vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            preview_path,
        ]

        self.output_text.clear()
        _zoom_str = f", zoom={src.stab_zoom}%" if src.stab_zoom else ""
        self.output_text.insertPlainText(
            f"🎬 STABILIZATION PREVIEW\n"
            f"  Start: {self.format_time(start)}  Duration: {dur:.1f}s\n"
            f"  Preview scale: {cur_w or src.width}px wide, "
            f"deshake rx=ry={rng}, edge={src.stab_edge}{_zoom_str}\n"
            f"  (downscaled + fast preset for speed; the full export uses your "
            f"chosen resolution and quality)\n{'-'*80}\n")

        self.btn_preview_stab.setEnabled(False)
        self.btn_preview_stab.setText("Rendering preview…")

        self._preview_worker = StabPreviewWorker(command)
        self._preview_worker.output_message.connect(self.on_output_message)
        self._preview_worker.finished_ok.connect(self.on_preview_finished)
        self._preview_worker.start()

    def on_preview_finished(self, success):
        """Play the rendered stabilization preview (or report failure)."""
        self.btn_preview_stab.setEnabled(True)
        self.btn_preview_stab.setText("Preview Stabilization (first 8s)")

        if not success or not self._preview_out_path \
                or not os.path.exists(self._preview_out_path):
            QMessageBox.warning(
                self, "Preview Failed",
                "Could not render the stabilization preview. "
                "See the FFmpeg output for details.")
            return

        # Play the temp preview clip in the preview pane.
        if self.is_playing:
            self._stop_playback()

        cap = cv2.VideoCapture(self._preview_out_path)
        if not cap.isOpened():
            QMessageBox.warning(
                self, "Preview Failed",
                f"Rendered the preview but could not open it for playback:\n"
                f"{self._preview_out_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = (frames / fps) if fps else None

        self.log_session(f"Playing stabilization preview ({self.format_time(duration or 0)})")
        self._previewing = True
        self._start_playback(cap, fps, 0.0, duration, owns_cap=True)

    def add_to_queue(self):
        """Add current video clip to processing queue"""
        if self.current_config_idx >= len(self.video_configs):
            return
        
        config = self.video_configs[self.current_config_idx]
        
        # Get current UI values
        output_filename = self.output_filename.text().strip()
        is_gif = self.export_gif_check.isChecked()

        if not output_filename:
            QMessageBox.warning(self, "Invalid Filename", "Please enter an output filename.")
            return

        output_filename = self._with_extension(output_filename, '.gif' if is_gif else '.mp4')
        
        # Check for duplicate filenames in queue
        for queued_config in self.processing_queue:
            if queued_config.output_filename == output_filename:
                reply = QMessageBox.warning(
                    self, 
                    "Duplicate Filename", 
                    f"The filename '{output_filename}' is already in the processing queue.\n\nDo you want to add it anyway? (This will overwrite the previous file)",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No
                )
                if reply == QMessageBox.No:
                    return
        
        # Create a copy of the config for this specific clip
        clip_config = VideoTrimConfig(config.video_path)
        clip_config.video_path = config.video_path
        clip_config.start_time = config.start_time
        clip_config.stop_time = config.stop_time
        clip_config.duration = self.get_duration_from_ui()
        clip_config.crop_polygon = config.crop_polygon.copy()  # Keep the crop
        clip_config.output_filename = output_filename
        clip_config.export_gif = is_gif
        clip_config.stabilize = config.stabilize
        clip_config.stab_range = config.stab_range
        clip_config.stab_edge = config.stab_edge
        clip_config.stab_zoom = config.stab_zoom
        clip_config.configured = True
        clip_config.width = config.width
        clip_config.height = config.height
        clip_config.fps = config.fps
        clip_config.total_duration = config.total_duration
        
        self._append_to_queue(clip_config)

        # Reset output filename to default (indicates new clip from same video)
        base_name = os.path.splitext(os.path.basename(config.video_path))[0]
        ext = '.gif' if is_gif else '.mp4'
        config.output_filename = f"{base_name}_trimmed{ext}"
        self.output_filename.setText(f"{base_name}_trimmed")

        # DON'T auto-advance to next video - user can make multiple clips from same video
        # Crop stays applied for next clip

    def queue_clip(self, video_path: str, start: float, stop: float,
                   name: str, output_dir: Optional[str] = None) -> VideoTrimConfig:
        """Queue one clip, ``start``..``stop`` seconds of ``video_path``, written
        as ``name`` (.mp4 added) to ``output_dir`` (default: the video's folder).
        No crop, stabilisation or GIF. Used by ``--clips``; raises ValueError
        when the video cannot be read or the times do not fit it."""
        clip = make_clip_config(video_path, start, stop, name, output_dir)
        self.add_video_to_list(clip.video_path)
        self._append_to_queue(clip)
        return clip

    def _append_to_queue(self, clip_config: VideoTrimConfig):
        """Add a ready clip to the processing queue and its table."""
        output_filename = clip_config.output_filename
        self.processing_queue.append(clip_config)

        extras = []
        if clip_config.crop_polygon:
            extras.append(f"crop ({len(clip_config.crop_polygon)} pts)")
        if clip_config.stabilize:
            extras.append("stabilize")
        if clip_config.export_gif:
            extras.append("GIF")
        suffix = f" [{', '.join(extras)}]" if extras else ""
        self.log_session(
            f"Queued {output_filename}: {self.format_time(clip_config.start_time)} "
            f"+{self.format_time(clip_config.duration)}{suffix}")

        # Add to queue table
        row_position = self.queue_table.rowCount()
        self.queue_table.insertRow(row_position)
        
        # Block signals to prevent cellChanged from firing during setup
        self.queue_table.blockSignals(True)
        
        # Remove button (red minus sign)
        remove_btn = QPushButton("X")
        remove_btn.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
                color: white;
                border: none;
                padding: 2px;
                font-size: 10pt;
            }
            QPushButton:hover {
                background-color: #c82333;
            }
        """)
        remove_btn.setMaximumSize(25, 20)
        remove_btn.clicked.connect(lambda checked, row=row_position: self.remove_clip_from_queue(row))
        self.queue_table.setCellWidget(row_position, 0, remove_btn)
        
        # Clip Name (editable by double-click; full name on hover)
        clip_name_item = QTableWidgetItem(output_filename)
        clip_name_item.setFlags(clip_name_item.flags() | Qt.ItemIsEditable)
        clip_name_item.setToolTip(output_filename)
        self.queue_table.setItem(row_position, 1, clip_name_item)
        
        # Duration (read-only)
        duration_str = self.format_time(clip_config.duration)
        duration_item = QTableWidgetItem(duration_str)
        duration_item.setFlags(duration_item.flags() & ~Qt.ItemIsEditable)
        self.queue_table.setItem(row_position, 2, duration_item)
        
        # Origin Video (read-only; full path on hover)
        origin_video = os.path.basename(clip_config.video_path)
        origin_item = QTableWidgetItem(origin_video)
        origin_item.setFlags(origin_item.flags() & ~Qt.ItemIsEditable)
        origin_item.setToolTip(clip_config.video_path)
        self.queue_table.setItem(row_position, 3, origin_item)

        # Re-enable signals
        self.queue_table.blockSignals(False)

        self.update_queue_status()

    def remove_clip_from_queue(self, row):
        """Remove a clip from the queue by row index"""
        if 0 <= row < len(self.processing_queue):
            # Remove from processing queue
            self.processing_queue.pop(row)
            
            # Remove from table
            self.queue_table.removeRow(row)
            
            # Update remaining remove button connections (row indices have shifted)
            for i in range(row, self.queue_table.rowCount()):
                widget = self.queue_table.cellWidget(i, 0)
                if widget:
                    # Reconnect with updated row index
                    widget.clicked.disconnect()
                    widget.clicked.connect(lambda checked, r=i: self.remove_clip_from_queue(r))
            
            self.update_queue_status()
    
    def on_clip_name_changed(self, row, column):
        """Handle clip name changes in the table"""
        # Only process changes to column 1 (Clip Name)
        if column == 1 and 0 <= row < len(self.processing_queue):
            new_name = self.queue_table.item(row, column).text().strip()
            
            if new_name:
                # Ensure the extension matches this clip's output format
                ext = '.gif' if self.processing_queue[row].export_gif else '.mp4'
                new_name = self._with_extension(new_name, ext)

                # Update the config
                self.processing_queue[row].output_filename = new_name
                
                # Update the table cell (in case we added .mp4)
                self.queue_table.blockSignals(True)
                self.queue_table.item(row, column).setText(new_name)
                self.queue_table.blockSignals(False)
    
    def update_queue_status(self):
        """Update queue status label"""
        self.queue_status_label.setText(f"Clips in queue: {len(self.processing_queue)}")
        self.btn_start_batch.setEnabled(len(self.processing_queue) > 0)
    
    def start_batch_processing(self):
        """Start batch processing"""
        if len(self.processing_queue) == 0:
            return

        # Fail fast with a clear message if ffmpeg isn't installed / on PATH.
        if find_ffmpeg() is None:
            QMessageBox.critical(
                self, "FFmpeg Not Found",
                "FFmpeg could not be found on your system PATH.\n\n"
                "Install FFmpeg and ensure it is on your PATH:\n"
                "  • macOS:    brew install ffmpeg\n"
                "  • Windows:  download from ffmpeg.org and add it to PATH\n"
                "  • Linux:    sudo apt install ffmpeg (or your distro's package)")
            return

        # Clear output window
        self.output_text.clear()
        self._session_seen_errors.clear()

        # processing_queue now contains VideoTrimConfig objects directly
        configs_to_process = self.processing_queue

        self._batch_results = [None] * len(configs_to_process)

        self.log_session(
            f"Started batch processing — {len(configs_to_process)} clip(s) queued.")

        # Start worker
        self.processor = BatchTrimWorker(configs_to_process)
        self.processor.progress.connect(self.on_batch_progress)
        self.processor.status.connect(self.on_batch_status)
        self.processor.video_finished.connect(self.on_video_finished)
        self.processor.all_finished.connect(self.on_batch_finished)
        self.processor.output_message.connect(self.on_output_message)
        self.processor.session_message.connect(self.log_session)
        self.processor.start()
        
        # Update UI
        self.btn_start_batch.setEnabled(False)
        self.btn_cancel_batch.setEnabled(True)
        self.progress_bar.setValue(0)
    
    def cancel_batch_processing(self):
        """Cancel batch processing"""
        if self.processor and self.processor.isRunning():
            self.log_session("Batch cancelled by user.", "warn")
            self.processor.cancel()
    
    def on_batch_progress(self, video_idx, percent):
        """Handle batch progress update"""
        total = len(self.processing_queue)
        overall_progress = int((video_idx * 100 + percent) / total)
        self.progress_bar.setValue(overall_progress)
    
    def on_batch_status(self, message):
        """Handle batch status update"""
        self.progress_label.setText(message)
    
    def copy_logs_to_clipboard(self):
        """Copy FFmpeg output logs to clipboard"""
        clipboard = QApplication.clipboard()
        clipboard.setText(self.output_text.toPlainText())
        self.btn_copy_logs.setText("Copied!")
        QTimer.singleShot(2000, lambda: self.btn_copy_logs.setText(
            "Copy FFmpeg Output Logs to Clipboard"))

    def copy_session_to_clipboard(self):
        """Copy the session log to clipboard"""
        clipboard = QApplication.clipboard()
        clipboard.setText(self.session_text.toPlainText())
        self.btn_copy_session.setText("Copied!")
        QTimer.singleShot(2000, lambda: self.btn_copy_session.setText(
            "Copy Session Logs to Clipboard"))

    def log_session(self, message, level="info"):
        """Append a high-level entry to the Session Logs pane.

        This is the human-readable narrative of the session — what the user did
        and what went wrong — deliberately kept free of raw FFmpeg progress
        spam so it stays useful for troubleshooting.
        """
        if not hasattr(self, "session_text") or self.session_text is None:
            return
        prefix = {"info": "", "ok": "✅ ", "warn": "⚠️ ", "error": "❌ "}.get(level, "")
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.session_text.append(f"[{stamp}] {prefix}{message}")
        self.session_text.verticalScrollBar().setValue(
            self.session_text.verticalScrollBar().maximum())

    def on_output_message(self, message):
        """Handle FFmpeg output message"""
        self.output_text.insertPlainText(message)
        # Auto-scroll to bottom
        self.output_text.verticalScrollBar().setValue(
            self.output_text.verticalScrollBar().maximum()
        )
        self._scan_ffmpeg_line_for_session_log(message)

    # FFmpeg lines worth promoting into the Session Log, with a plain-English
    # explanation of what each one actually means for the user.
    _FFMPEG_DIAGNOSTICS = [
        ("Invalid data found when processing input",
         "FFmpeg hit undecodable data in the source — the read was corrupted or "
         "the source is damaged at that point."),
        ("error while decoding",
         "A frame failed to decode; output may be short or contain glitches."),
        ("Conversion failed",
         "FFmpeg aborted the conversion before finishing."),
        ("No such file or directory",
         "FFmpeg could not find the input or output path."),
        ("Permission denied",
         "FFmpeg could not write the output (file locked, or no write access)."),
        ("moov atom not found",
         "The source MP4 has no index — it is truncated or still being written."),
        ("Output file is empty",
         "Nothing was encoded — check the trim start/stop against the source duration."),
        ("non monotonically increasing dts",
         "Timestamps are out of order in the source; output timing may drift."),
    ]

    def _scan_ffmpeg_line_for_session_log(self, message):
        """Promote meaningful FFmpeg errors into the Session Log.

        Progress lines ("frame= ... fps= ...") and the banner/config dump are
        skipped — only lines that explain a failure are surfaced.
        """
        for line in message.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("frame="):
                continue
            for needle, explanation in self._FFMPEG_DIAGNOSTICS:
                if needle.lower() in stripped.lower():
                    if stripped not in self._session_seen_errors:
                        self._session_seen_errors.add(stripped)
                        self.log_session(f"FFmpeg: {stripped}", level="warn")
                        self.log_session(f"    → {explanation}")
                    break
    
    def on_video_finished(self, video_idx, success, message):
        """Handle individual video completion — mark the row green/red."""
        self.progress_label.setText(message)
        if video_idx < len(self._batch_results):
            self._batch_results[video_idx] = success

        # Colour the row so the user can see at a glance which clips made it.
        if video_idx < self.queue_table.rowCount():
            colour = QColor("#1a3d1a") if success else QColor("#3d1a1a")
            for col in range(self.queue_table.columnCount()):
                item = self.queue_table.item(video_idx, col)
                if item:
                    item.setBackground(colour)

    def on_batch_finished(self, success, message):
        """Handle batch completion — let the user choose what stays in the queue."""
        self.btn_start_batch.setEnabled(True)
        self.btn_cancel_batch.setEnabled(False)
        self.progress_bar.setValue(100)

        failed_indices = [
            i for i, ok in enumerate(self._batch_results) if not ok]

        if success:
            if getattr(self, "_quit_when_done", False):
                # Started with --quit-when-done: close instead of waiting on a
                # dialog (a batch with failures stays up, below).
                QTimer.singleShot(1500, self.close)
                return
            # Everything passed — just clear and confirm.
            QMessageBox.information(self, "Success", message)
            self.processing_queue = []
            self.queue_table.setRowCount(0)
            self.update_queue_status()
            return

        # Some clips failed — ask how to handle the queue.
        n_failed = len(failed_indices)
        n_ok = len(self._batch_results) - n_failed
        box = QMessageBox(self)
        box.setWindowTitle("Batch Complete")
        box.setIcon(QMessageBox.Warning)
        box.setText(message)
        box.setInformativeText(
            f"{n_ok} clip(s) succeeded, {n_failed} failed.\n\n"
            "What would you like to do with the queue?")
        btn_keep_failed = box.addButton(
            f"Keep {n_failed} Failed Clip(s)", QMessageBox.AcceptRole)
        btn_clear_all = box.addButton("Clear All", QMessageBox.DestructiveRole)
        box.setDefaultButton(btn_keep_failed)
        box.exec_()

        if box.clickedButton() == btn_clear_all:
            self.processing_queue = []
            self.queue_table.setRowCount(0)
        else:
            # Remove succeeded rows (iterate from bottom so indices stay valid)
            for i in sorted(
                    (i for i, ok in enumerate(self._batch_results) if ok),
                    reverse=True):
                self.queue_table.removeRow(i)
                del self.processing_queue[i]

            # Reset row background colours and reconnect remove buttons
            for row in range(self.queue_table.rowCount()):
                for col in range(self.queue_table.columnCount()):
                    item = self.queue_table.item(row, col)
                    if item:
                        item.setBackground(QColor("#2d2d2d"))
                widget = self.queue_table.cellWidget(row, 0)
                if widget is not None:
                    try:
                        widget.clicked.disconnect()
                    except TypeError:
                        pass
                    widget.clicked.connect(
                        lambda _checked, r=row: self.remove_clip_from_queue(r))

        self.update_queue_status()
    
    def format_time(self, seconds):
        """Format seconds as HH:MM:SS"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    
    def closeEvent(self, event):
        """Handle window close"""
        self.playback_timer.stop()
        if self._playback_owns_cap and self._playback_cap is not None:
            self._playback_cap.release()
        self._playback_cap = None
        if self.preview_cap:
            self.preview_cap.release()
        event.accept()


def video_trim():
    """Launch the video trim tool.

    Returns the window so callers can keep a reference. Only starts a Qt event
    loop when this function created the QApplication (standalone use). When an
    app is already running (e.g. launched from the FNT launcher), starting a
    second event loop raised "event loop is already running" and segfaulted.
    """
    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication(sys.argv)

    window = VideoTrimTool()
    window.show()

    if owns_app:
        app.exec_()

    return window


def parse_time(text) -> float:
    """Seconds from ``"95.5"``, ``"1:35.5"`` or ``"0:01:35.5"``."""
    parts = str(text).strip().split(":")
    if not 1 <= len(parts) <= 3 or not parts[-1]:
        raise ValueError(f"not a time: {text!r}")
    secs = 0.0
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def read_clip_list(path: str) -> List[dict]:
    """Clips from a CSV with columns ``video, start, stop, name`` and optionally
    ``output_dir``. Times are seconds into the video (or H:MM:SS); a relative
    video or output_dir is taken from the CSV's folder."""
    import csv
    base = os.path.dirname(os.path.abspath(path))
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    clips = []
    for i, r in enumerate(rows, start=2):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        missing = [c for c in ("video", "start", "stop", "name") if not r.get(c)]
        if missing:
            raise ValueError(f"{path} line {i}: no {', '.join(missing)}")
        out_dir = r.get("output_dir") or None
        clips.append({
            "video": os.path.join(base, r["video"]),
            "start": parse_time(r["start"]),
            "stop": parse_time(r["stop"]),
            "name": r["name"],
            "output_dir": os.path.join(base, out_dir) if out_dir else None,
        })
    return clips


def make_clip_config(video_path: str, start: float, stop: float, name: str,
                     output_dir: Optional[str] = None) -> VideoTrimConfig:
    """A ready-to-cut clip, ``start``..``stop`` s of ``video_path``, written as
    ``name`` (.mp4 added) to ``output_dir`` (default: the video's folder). No
    crop, stabilisation or GIF. ValueError when the video cannot be read or
    the times do not fit it."""
    video_path = os.path.abspath(video_path)
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps != fps:
            fps = 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    total = frames / fps
    if not (0 <= start < stop) or start >= total:
        raise ValueError(f"{name}: {start:g}-{stop:g} s does not fit "
                         f"{os.path.basename(video_path)} ({total:.1f} s)")
    clip = VideoTrimConfig(video_path)
    clip.start_time = float(start)
    clip.stop_time = float(stop)
    clip.duration = min(float(stop), total) - float(start)
    clip.output_filename = VideoTrimTool._with_extension(name, '.mp4')
    clip.output_dir = os.path.abspath(output_dir) if output_dir else None
    clip.configured = True
    clip.width, clip.height, clip.fps, clip.total_duration = width, height, fps, total
    return clip


def clips_from_csv(path: str) -> List[VideoTrimConfig]:
    """Every clip of a ``--clips`` CSV, checked against its video."""
    return [make_clip_config(c["video"], c["start"], c["stop"], c["name"], c["output_dir"])
            for c in read_clip_list(path)]


def _hms(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class TrimProgressWindow(QWidget):
    """A small window that cuts a list of clips and shows only their progress:
    a row per clip (status, bar, detail) and a bar for the batch, with the
    speed and time left. Used by ``--clips CSV --start``; the full tool is not
    opened. Closes itself a few seconds after a batch with no failures; one
    with failures stays up. Closing it stops the batch."""

    CLOSE_AFTER_MS = 8000
    COLOURS = {"waiting": "#777777", "cutting": "#0078d4", "done": "#4caf50",
               "failed": "#ef5350", "stopped": "#ef5350"}

    def __init__(self, clips: List[VideoTrimConfig], title: str = "Video Trim"):
        super().__init__()
        self.clips = clips
        self.title = title
        self.setWindowTitle(title)
        self.state = ["waiting"] * len(clips)
        self.pct = [0] * len(clips)
        self.t_start = {}
        self.t_done = {}
        self.ok = None
        self.worker = None
        self._done_s = 0.0          # clip seconds finished
        self._busy_s = 0.0          # wall seconds spent on them

        lay = QVBoxLayout(self)
        self.head = QLabel()
        self.head.setStyleSheet("font-size: 14px; font-weight: bold;")
        self.total = QProgressBar()
        self.total.setRange(0, 1000)
        self.table = QTableWidget(len(clips), 4)
        self.table.setHorizontalHeaderLabels(["Clip", "Status", "Progress", "Detail"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Fixed)
        self.table.setColumnWidth(2, 200)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        self.bars = []
        for i, c in enumerate(clips):
            it = QTableWidgetItem(c.output_filename)
            it.setToolTip(f"{c.video_path}\n{c.start_time:g}-{c.start_time + c.duration:g} s"
                          f" -> {c.output_dir or os.path.dirname(c.video_path)}")
            self.table.setItem(i, 0, it)
            self.table.setItem(i, 1, QTableWidgetItem(""))
            b = QProgressBar()
            b.setRange(0, 100)
            self.bars.append(b)
            self.table.setCellWidget(i, 2, b)
            self.table.setItem(i, 3, QTableWidgetItem(_hms(c.duration) + " of video"))
        self.foot = QLabel()
        self.foot.setStyleSheet("color: #999999;")
        self.foot.setWordWrap(True)
        lay.addWidget(self.head)
        lay.addWidget(self.total)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.foot)
        self.resize(900, min(150 + 32 * len(clips), 800))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._refresh()

    # -------------------------------------------------------------- running
    def start(self):
        if find_ffmpeg() is None:
            self.foot.setText("FFmpeg was not found on PATH; nothing was cut.")
            self.ok = False
            self._refresh()
            return
        self.worker = BatchTrimWorker(self.clips)
        self.worker.progress.connect(self._on_progress)
        self.worker.video_finished.connect(self._on_clip_finished)
        self.worker.all_finished.connect(self._on_all_finished)
        self.worker.session_message.connect(self._on_message)
        self.worker.start()
        self._timer.start(1000)

    def _current(self):
        return next((i for i, s in enumerate(self.state) if s == "cutting"), None)

    def _on_progress(self, idx, pct):
        if self.state[idx] != "cutting":
            self.state[idx] = "cutting"
            self.t_start[idx] = time.time()
        self.pct[idx] = pct

    def _on_message(self, msg, level):
        print(msg, flush=True)
        if msg.startswith("[") and "Trimming" in msg:          # "[k/N] Trimming name (...)"
            try:
                idx = int(msg[1:msg.index("/")]) - 1
                self.state[idx] = "cutting"
                self.t_start[idx] = time.time()
            except ValueError:
                pass
        cur = self._current()
        if cur is not None and ("Staging" in msg or "Retry" in msg):
            self.table.item(cur, 3).setText(msg)

    def _on_clip_finished(self, idx, ok, _msg):
        self.state[idx] = "done" if ok else "failed"
        self.pct[idx] = 100 if ok else self.pct[idx]
        if ok and idx in self.t_start:
            self._done_s += self.clips[idx].duration
            self._busy_s += time.time() - self.t_start[idx]
        self.t_done[idx] = time.time()

    def _on_all_finished(self, ok, summary):
        self._timer.stop()
        for i, s in enumerate(self.state):
            if s in ("waiting", "cutting"):
                self.state[i] = "stopped"
        self.ok = ok and all(s == "done" for s in self.state)
        self.summary = summary
        self._refresh()
        if self.ok:
            QTimer.singleShot(self.CLOSE_AFTER_MS, self.close)

    # -------------------------------------------------------------- display
    def _speed(self):
        """Clip seconds cut per wall second, from finished clips and the one running."""
        done_s, busy_s = self._done_s, self._busy_s
        cur = self._current()
        if cur is not None and cur in self.t_start:
            done_s += self.clips[cur].duration * self.pct[cur] / 100
            busy_s += time.time() - self.t_start[cur]
        return done_s / busy_s if busy_s > 5 and done_s > 0 else None

    def _refresh(self):
        total_s = sum(c.duration for c in self.clips) or 1.0
        cut_s = sum(c.duration * p / 100 for c, p in zip(self.clips, self.pct))
        n_done = sum(s == "done" for s in self.state)
        n_failed = sum(s in ("failed", "stopped") for s in self.state)
        speed = self._speed()
        self.total.setValue(int(1000 * cut_s / total_s))
        self.total.setFormat(f"{n_done} of {len(self.clips)} clips · {cut_s / total_s:.0%} of the video")
        if self.ok is None:
            left = f" · about {_hms((total_s - cut_s) / speed)} left" if speed else ""
            sp = f" · {speed:.1f}x real time" if speed else ""
            self.head.setText(f"Cutting {len(self.clips)} clip(s): {n_done} done" + sp + left)
            self.setWindowTitle(f"{self.title} — {n_done}/{len(self.clips)}")
        elif self.ok:
            self.head.setText(f"All {len(self.clips)} clip(s) written · closing")
            self.setWindowTitle(f"{self.title} — done")
        else:
            self.head.setText(f"{n_done} of {len(self.clips)} clip(s) written, {n_failed} failed")
            self.setWindowTitle(f"{self.title} — {n_failed} failed")
        for i, c in enumerate(self.clips):
            st = self.table.item(i, 1)
            st.setText(self.state[i])
            st.setForeground(QColor(self.COLOURS.get(self.state[i], "#dddddd")))
            self.bars[i].setValue(self.pct[i])
            if self.state[i] == "cutting" and i in self.t_start and self.pct[i] > 0:
                el = time.time() - self.t_start[i]
                rate = c.duration * self.pct[i] / 100 / max(el, 1e-6)
                self.table.item(i, 3).setText(
                    f"{rate:.1f}x real time · {_hms(c.duration * (100 - self.pct[i]) / 100 / rate)} left")
            elif self.state[i] == "done" and i in self.t_start:
                el = self.t_done.get(i, time.time()) - self.t_start[i]
                self.table.item(i, 3).setText(
                    f"{_hms(c.duration)} of video in {_hms(el)} -> "
                    f"{c.output_dir or os.path.dirname(c.video_path)}")
            elif self.state[i] == "failed":
                self.table.item(i, 3).setText("failed: see the messages printed by the run")
        if self.ok is None:
            self.foot.setText(f"updated {datetime.datetime.now():%H:%M:%S} · H.264 CRF 18 · "
                              "closing this window stops the batch")
        elif self.ok:
            self.foot.setText("This window closes by itself.")

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(10000)
        event.accept()


def _launch_parser():
    """``--clips CSV`` queues the clips listed in CSV; ``--start`` then cuts
    them in a small progress window (or in the full tool with
    ``--full-window``), so a dictated or queued run still shows its progress
    on screen."""
    import argparse
    p = argparse.ArgumentParser(prog="video-trim", description="FNT Video Trim and Crop.")
    p.add_argument("--clips", metavar="CSV",
                   help="CSV of clips to queue: video, start, stop, name "
                        "[, output_dir]. Times in seconds (or H:MM:SS).")
    p.add_argument("--start", action="store_true",
                   help="Cut the clips at once (needs --clips), showing only a "
                        "progress window that closes itself when every clip is written.")
    p.add_argument("--full-window", action="store_true",
                   help="With --start, run the batch in the full Video Trim and Crop "
                        "window instead of the progress window.")
    p.add_argument("--quit-when-done", action="store_true",
                   help="Full window: close it when every clip is written "
                        "(a batch with failures stays up). The progress window always does.")
    return p


def apply_launch_args(window, args) -> None:
    """Queue ``args.clips`` in ``window``; start if ``args.start``. A clip list
    that cannot be read stops the launch with the reason."""
    window._quit_when_done = bool(getattr(args, "quit_when_done", False))
    if not getattr(args, "clips", None):
        return
    try:
        for c in read_clip_list(args.clips):
            window.queue_clip(c["video"], c["start"], c["stop"], c["name"], c["output_dir"])
    except (OSError, ValueError) as e:
        raise SystemExit(f"--clips: {e}")
    window.log_session(f"Queued {len(window.processing_queue)} clip(s) from {args.clips}")
    if args.start and window.processing_queue:
        QTimer.singleShot(500, window.start_batch_processing)


def progress_window_for(args) -> Optional["TrimProgressWindow"]:
    """The progress window a launch asks for (``--clips CSV --start``, not
    ``--full-window``), or None when the full tool should open. SystemExit
    with the reason when the clip list cannot be used."""
    if not (getattr(args, "clips", None) and args.start and not args.full_window):
        return None
    try:
        clips = clips_from_csv(args.clips)
    except (OSError, ValueError) as e:
        raise SystemExit(f"--clips: {e}")
    if not clips:
        raise SystemExit(f"--clips: no clips in {args.clips}")
    return TrimProgressWindow(clips, f"Video Trim — {os.path.basename(args.clips)}")


def main(argv=None):
    args, qt_args = _launch_parser().parse_known_args(
        sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication([sys.argv[0]] + qt_args)
    try:
        win = progress_window_for(args)
    except SystemExit as e:
        # Started without a console (pythonw, a queue): say why on screen too.
        print(e, file=sys.stderr)
        QMessageBox.critical(None, "Video Trim", str(e))
        raise
    if win is not None:
        try:
            from fnt.theme import apply_dark_theme   # as the Camera Grid progress window
            apply_dark_theme(app)
        except Exception:
            pass
        win.show()
        QTimer.singleShot(300, win.start)
        sys.exit(app.exec_())
    window = VideoTrimTool()
    window.show()
    apply_launch_args(window, args)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
