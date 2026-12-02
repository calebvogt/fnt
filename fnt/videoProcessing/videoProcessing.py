#!/usr/bin/env python3
"""
Video PreProcessing Tool for FieldNeuroToolbox

Comprehensive video preprocessing combining downsampling, re-encoding, and format conversion.
Allows users to batch process videos with customizable quality, resolution, and encoding options.
"""

import os
import sys
import subprocess
import glob
import re
import shutil
import tempfile
import zlib
from pathlib import Path

from fnt.usv.usv_detector.power import keep_full_speed

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
        QGridLayout, QPushButton, QLabel, QSpinBox, QCheckBox, QComboBox,
        QFileDialog, QMessageBox, QProgressBar, QTextEdit, QGroupBox,
        QFrame, QSizePolicy, QScrollArea, QDialog, QColorDialog,
        QDialogButtonBox, QLineEdit
    )
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
    from PyQt5.QtGui import QFont, QIcon, QPalette, QColor, QPixmap, QPainter, QPainterPath
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False
    print("PyQt5 not available. Please install with: pip install PyQt5")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Subtitle (timestamp burn-in) helpers
# ---------------------------------------------------------------------------

# Numpad-style ASS alignment values (\an): 1=bottom-left … 9=top-right.
SUBTITLE_POSITIONS = [
    ("Top Left", 7), ("Top Center", 8), ("Top Right", 9),
    ("Middle Left", 4), ("Center", 5), ("Middle Right", 6),
    ("Bottom Left", 1), ("Bottom Center", 2), ("Bottom Right", 3),
]

# Proven defaults from the original iDVR-pro batch command.
DEFAULT_SUBTITLE_STYLE = {
    "font_size": 10,
    "alignment": 1,            # bottom-left
    "text_color": (255, 255, 255),   # white
    "box": True,               # opaque highlight box behind text (BorderStyle=3)
    "box_color": (0, 0, 0),    # black
    "outline": 1,
    "margin_v": 20,
}


_VIDEO_EXT_RE = r'\.(avi|mp4|mov|mkv|webm|flv|wmv|m4v)$'


# ---------------------------------------------------------------------------
# Network-drive detection
# ---------------------------------------------------------------------------

_NETWORK_FSTYPES = {
    'nfs', 'nfs4', 'cifs', 'smb', 'smbfs', 'afpfs', 'ftpfs', 'webdav',
    'fuse.sshfs', 'fuse.davfs', 'fuse.rclone', 'fuse.gvfsd-fuse', '9p',
}


def _posix_path_is_network(path):
    """Best-effort network check on POSIX by matching the path to its mount."""
    try:
        real = os.path.realpath(path)
        entries = []
        if os.path.exists('/proc/mounts'):
            with open('/proc/mounts', 'r', errors='ignore') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 3:
                        entries.append((parts[1], parts[2]))
        else:
            out = subprocess.run(['mount'], capture_output=True, text=True, timeout=5)
            for line in out.stdout.splitlines():
                m = re.search(r' on (.+?) \(([^,) ]+)', line)
                if m:
                    entries.append((m.group(1), m.group(2)))
        best = None
        for mountpoint, fstype in entries:
            mp = mountpoint.rstrip('/') or '/'
            if real == mp or real.startswith(mp + '/'):
                if best is None or len(mp) > len(best[0]):
                    best = (mp, fstype)
        if best:
            return best[1].lower() in _NETWORK_FSTYPES
    except Exception:
        pass
    return False


def is_network_path(path):
    """True if *path* lives on a network/remote drive."""
    if not path:
        return False
    p = str(path)
    if p.startswith('\\\\') or p.startswith('//'):
        return True
    if os.name == 'nt':
        import ctypes
        drive = os.path.splitdrive(os.path.abspath(p))[0]
        if drive and drive.endswith(':'):
            DRIVE_REMOTE = 4
            try:
                return ctypes.windll.kernel32.GetDriveTypeW(drive + '\\') == DRIVE_REMOTE
            except Exception:
                return False
        return False
    return _posix_path_is_network(p)

# All video extensions the tool understands, as glob patterns.
DEFAULT_VIDEO_GLOBS = ["*.avi", "*.mp4", "*.mov", "*.mkv",
                       "*.webm", "*.flv", "*.wmv", "*.m4v"]

# Presets for the "Input file types" selector. Restricting the input type is the
# clean way to avoid re-encoding (and colliding with) stray files of another
# format that happen to sit next to your source videos.
INPUT_TYPE_PRESETS = [
    ("All supported video files", list(DEFAULT_VIDEO_GLOBS)),
    ("AVI only (.avi)", ["*.avi"]),
    ("MP4 only (.mp4)", ["*.mp4"]),
    ("MOV only (.mov)", ["*.mov"]),
    ("MKV only (.mkv)", ["*.mkv"]),
]

# ffmpeg replaced the -vsync option with -fps_mode in 5.1 and has since removed
# -vsync entirely in recent builds. Detect which the installed ffmpeg supports
# once and cache it so we emit the right flag for variable-frame-rate output.
_FPS_MODE_ARGS = None


def get_fps_mode_args():
    """Return the ffmpeg args for VFR output: ['-fps_mode','vfr'] or ['-vsync','vfr']."""
    global _FPS_MODE_ARGS
    if _FPS_MODE_ARGS is None:
        use_fps_mode = True  # modern default
        try:
            r = subprocess.run(
                ["ffmpeg", "-hide_banner", "-h", "full"],
                capture_output=True, text=True, timeout=20)
            help_text = (r.stdout or "") + (r.stderr or "")
            if "fps_mode" in help_text:
                use_fps_mode = True
            elif "vsync" in help_text:
                use_fps_mode = False
        except Exception:
            use_fps_mode = True  # assume a modern ffmpeg if the probe fails
        _FPS_MODE_ARGS = ["-fps_mode", "vfr"] if use_fps_mode else ["-vsync", "vfr"]
    return list(_FPS_MODE_ARGS)


def make_output_filename(video_file, output_format, replace_whitespace=False,
                         prefix="", suffix=""):
    """Build the output filename for a source video.

    By default the output keeps the source basename exactly (only the extension
    changes to the chosen output format). An optional prefix/suffix are added
    around the name, and spaces are replaced with underscores when requested.
    """
    base = os.path.basename(video_file)
    base_no_ext = re.sub(_VIDEO_EXT_RE, '', base, flags=re.IGNORECASE)
    name = f"{prefix}{base_no_ext}{suffix}"
    if replace_whitespace:
        name = name.replace(" ", "_")
    return f"{name}.{output_format}"


def in_shard(video_file, shard):
    """True when *video_file* belongs to ``shard`` = ``(k, n)``, part k of n (1-based).

    The split is by a hash of the file name, not by position in a listing, so it
    does not depend on how many files a folder holds or the order they are found:
    n windows started on one folder with shards 1/n .. n/n never take the same file.
    ``None`` keeps every file.
    """
    if not shard:
        return True
    k, n = shard
    return zlib.crc32(os.path.basename(video_file).encode("utf-8")) % n == k - 1


def parse_shard(text):
    """``"2/4"`` -> ``(2, 4)``; raises ValueError unless 1 <= k <= n."""
    k, sep, n = str(text).partition("/")
    if not sep:
        raise ValueError(f"shard {text!r}: expected K/N, e.g. 2/4")
    k, n = int(k), int(n)
    if not 1 <= k <= n:
        raise ValueError(f"shard {text!r}: K must be between 1 and N")
    return k, n


def rgb_to_ass(rgb, alpha=0):
    """Convert an (r, g, b) tuple to an ASS colour string &HAABBGGRR.

    ASS stores colour as blue-green-red with an alpha byte where
    00 == fully opaque and FF == fully transparent.
    """
    r, g, b = rgb
    return "&H{:02X}{:02X}{:02X}{:02X}".format(alpha & 0xFF, b, g, r)


def find_subtitle_file(video_file):
    """Return the path to a sibling .smi subtitle for a video, or None.

    Matches the video's basename with a .smi extension (case-insensitive),
    mirroring the iDVR-pro naming convention (foo.avi -> foo.smi).
    """
    base = os.path.splitext(video_file)[0]
    for ext in (".smi", ".SMI", ".Smi"):
        candidate = base + ext
        if os.path.exists(candidate):
            return candidate
    return None


def build_force_style(style):
    """Build the ffmpeg subtitles `force_style` value from a style dict."""
    parts = [
        f"FontSize={style['font_size']}",
        f"Alignment={style['alignment']}",
        f"PrimaryColour={rgb_to_ass(style['text_color'])}",
        f"MarginV={style['margin_v']}",
        f"MarginL={style['margin_v']}",
        f"MarginR={style['margin_v']}",
        "Shadow=0",
    ]
    if style.get("box", True):
        # BorderStyle=3 => opaque box. Set both Outline/Back colours to the
        # chosen highlight colour so the box renders consistently across
        # libass versions regardless of which field a build uses for the box.
        box_ass = rgb_to_ass(style["box_color"])
        parts.append("BorderStyle=3")
        parts.append(f"Outline={style['outline']}")
        parts.append(f"OutlineColour={box_ass}")
        parts.append(f"BackColour={box_ass}")
    else:
        # BorderStyle=1 => outline + (disabled) shadow. Use box colour as the
        # text outline colour for readability on light backgrounds.
        parts.append("BorderStyle=1")
        parts.append(f"Outline={style['outline']}")
        parts.append(f"OutlineColour={rgb_to_ass(style['box_color'])}")
    return ",".join(parts)


class VideoProcessorWorker(QThread):
    """Worker thread for video processing to avoid blocking the GUI"""
    progress_update = pyqtSignal(str)  # status message
    file_progress = pyqtSignal(int, int)  # current file, total files
    results_update = pyqtSignal(int, int, int)  # completed, failed, skipped
    ffmpeg_output = pyqtSignal(str)  # FFmpeg output lines
    finished = pyqtSignal(bool, str)  # success, final message
    
    def __init__(self, input_dirs, input_videos, frame_rate, grayscale, apply_clahe,
                 remove_audio, output_format, crf_quality, resolution, codec, preset,
                 instance_id=1, skip_already_processed=False,
                 burn_subtitles=False, subtitle_style=None,
                 replace_whitespace=False, filename_prefix="", filename_suffix="",
                 input_extensions=None, shard=None, recover_damaged=True,
                 stream_copy=False):
        super().__init__()
        self.input_dirs = input_dirs
        self.input_videos = input_videos
        self.frame_rate = frame_rate
        self.grayscale = grayscale
        self.apply_clahe = apply_clahe
        self.remove_audio = remove_audio
        self.output_format = output_format
        self.crf_quality = crf_quality
        self.resolution = resolution
        self.codec = codec
        self.preset = preset
        self.instance_id = instance_id
        self.skip_already_processed = skip_already_processed
        self.burn_subtitles = burn_subtitles
        self.subtitle_style = subtitle_style or dict(DEFAULT_SUBTITLE_STYLE)
        self.replace_whitespace = replace_whitespace
        self.filename_prefix = filename_prefix
        self.filename_suffix = filename_suffix
        self.input_extensions = list(input_extensions) if input_extensions else list(DEFAULT_VIDEO_GLOBS)
        self.shard = shard  # (k, n): only this part of the files (see in_shard)
        # Damaged AVIs (lost blocks): rebuild at the recording's real length,
        # black where frames are lost (see avi_recovery), instead of failing or
        # encoding with the lost frames left out (video then runs ahead of the
        # camera clock).
        self.recover_damaged = recover_damaged
        # A source that already is what the encode would make (H.264/H.265 at the
        # target size and frame rate, gray when gray is asked for, no lost frames) is
        # copied into the output container instead of re-encoded (see
        # _stream_copy_blocker); anything else is encoded as usual.
        self.stream_copy = stream_copy
        self.should_stop = False
        # Retry transient failures (e.g. network drops reading from a mapped
        # network drive cause FFmpeg to crash mid-read). max_retries is the
        # number of *extra* attempts after the first, so 2 == 3 attempts total.
        self.max_retries = 2
        self.retry_delay = 5  # seconds to wait before each retry

    @staticmethod
    def _describe_exit_code(code):
        """Return a human-readable hint for common FFmpeg/Windows exit codes."""
        known = {
            3221225477: "0xC0000005 ACCESS_VIOLATION — FFmpeg crashed, often a "
                        "transient read error from a network/mapped drive",
            3221225781: "0xC0000135 — a required DLL was not found",
            3221226505: "0xC0000409 STACK_BUFFER_OVERRUN",
            -1073741819: "0xC0000005 ACCESS_VIOLATION (transient network read error?)",
            1: "generic FFmpeg error (bad input, unreadable file, or write failure)",
        }
        hint = known.get(code)
        return f"{code} ({hint})" if hint else str(code)
    
    def stop(self):
        """Stop the processing"""
        self.should_stop = True

    def _get_output_filename(self, video_file):
        """Get the expected output filename for a given input video."""
        return make_output_filename(
            video_file, self.output_format,
            replace_whitespace=self.replace_whitespace,
            prefix=self.filename_prefix, suffix=self.filename_suffix)

    def _get_video_resolution(self, filepath):
        """Get video resolution (width, height) via ffprobe. Returns (w, h) or None."""
        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=s=x:p=0",
                filepath
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if result.returncode == 0 and result.stdout.strip():
                parts = result.stdout.strip().split("x")
                if len(parts) == 2:
                    return int(parts[0]), int(parts[1])
        except Exception:
            pass
        return None

    @staticmethod
    def _media_duration(filepath):
        """Container duration in seconds via ffprobe, or None."""
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", filepath],
                               capture_output=True, text=True, timeout=30)
            return float(r.stdout.strip()) if r.returncode == 0 else None
        except Exception:
            return None

    @staticmethod
    def _avi_header_intact(filepath):
        """Whether an AVI still has its header (the list that leads to its frames)."""
        from fnt.videoProcessing.avi_recovery import _parse_header
        try:
            with open(filepath, "rb") as f:
                return _parse_header(f.read(1 << 20))[0] is not None
        except OSError:
            return True

    def _probe_gaps(self, video, name):
        """Lost stretches of a video with its own timestamps (frame_gaps), or None.
        Reports them; the encode then draws their frames black."""
        from fnt.videoProcessing import frame_gaps as G
        fg = G.probe(video)
        if fg and fg.gaps:
            self.progress_update.emit(
                f"  🩹 {name}: {len(fg.gaps):,} stretch(es) of lost frames "
                f"({fg.lost_s:,.1f} s); they stay at their real time, drawn black")
        return fg

    def _write_gap_csv(self, fg, partial_file, name):
        """The frames CSV (recovered_frames/, as for damaged AVIs) of an encode whose
        lost stretches were drawn black."""
        from fnt.videoProcessing import frame_gaps as G
        from fnt.videoProcessing import avi_recovery as R
        try:
            rows, n, black = G.frame_rows(fg, self.frame_rate)
            res = R.RecoveryResult(partial_file, n, n - black, black, rows,
                                   {"fps": self.frame_rate, "gaps": len(fg.gaps)})
            rep_dir = os.path.join(os.path.dirname(partial_file), "recovered_frames")
            os.makedirs(rep_dir, exist_ok=True)
            out_name = os.path.splitext(os.path.basename(partial_file[:-len(".partial")]))[0]
            R.write_frames_csv(res, os.path.join(rep_dir, out_name + "_frames.csv"))
            self.progress_update.emit(
                f"  🩹 {name}: {black:,} of {n:,} frames black — see proc/recovered_frames/")
        except Exception as e:
            self.progress_update.emit(f"  🩹 {name}: frames CSV not written: {e}")

    def _lost_time(self, source, output):
        """Seconds the encode is shorter than its source, when that is more than a
        few seconds (frames lost in the source were left out), else 0."""
        src, out = self._media_duration(source), self._media_duration(output)
        if not src or not out:
            return 0
        lost = src - out
        return lost if lost > max(5.0, 0.005 * src) else 0

    def _recover_avi(self, avi, original, partial_file):
        """Rebuild ``avi`` into ``partial_file`` at its real length (avi_recovery):
        surviving frames in place, black where frames are lost. ``original`` is
        the file's own path (its folder is searched for an intact recording of the
        same recorder when the header is lost). Writes a frames CSV beside the
        outputs (recovered_frames/). Returns True on success."""
        from fnt.videoProcessing import avi_recovery as R
        name = os.path.basename(original)
        try:
            with open(avi, "rb") as f:
                data = f.read()
            ref = None
            if R._parse_header(data)[0] is None:
                ref = R.find_reference(original)
                self.progress_update.emit(
                    f"  🩹 header lost; using {os.path.basename(ref['path'])} for its settings"
                    if ref else "  🩹 header lost and no intact recording beside it to borrow from")
            amap = R.map_avi(avi, data, ref)
            if amap is None:
                self.progress_update.emit(f"  🩹 {name}: nothing can be placed in time; not recoverable")
                return False
            usable = sum(len(r) for r in R.frame_runs(amap))
            self.progress_update.emit(
                f"  🩹 {name}: {usable:,} of {amap.total_frames:,} frames survive "
                f"({usable / max(1, amap.total_frames):.0%}); rebuilding at real length…")
            tmp = partial_file + ".recovering"
            step = [0]

            def prog(done, total):
                if done * 10 // max(1, total) > step[0]:
                    step[0] = done * 10 // max(1, total)
                    self.progress_update.emit(f"    {done:,}/{total:,} frames")

            res = R.recover_avi(avi, tmp, self.build_raw_encoder_command,
                                gray=self.grayscale, fps=self.frame_rate, progress=prog,
                                should_stop=lambda: self.should_stop, data=data, amap=amap)
            if res is None:
                if os.path.exists(tmp):
                    os.remove(tmp)
                self.progress_update.emit(f"  🩹 {name}: rebuild failed")
                return False
            os.replace(tmp, partial_file)
            rep_dir = os.path.join(os.path.dirname(partial_file), "recovered_frames")
            os.makedirs(rep_dir, exist_ok=True)
            out_name = os.path.splitext(os.path.basename(partial_file[:-len(".partial")]))[0]
            R.write_frames_csv(res, os.path.join(rep_dir, out_name + "_frames.csv"))
            est = sum(b - a + 1 for a, b, k, h in res.rows if h == "estimated")
            self.progress_update.emit(
                f"  🩹 {name}: {res.recovered:,}/{res.total_frames:,} frames recovered "
                f"({res.recovered / res.total_frames:.1%}), {res.black:,} black"
                + (f", {est:,} placed by estimate" if est else "")
                + " — see proc/recovered_frames/")
            return True
        except Exception as e:
            self.progress_update.emit(f"  🩹 {name}: rebuild error: {e}")
            return False

    # ------------------------------------------------------------ stream copy
    COPY_CODECS = ("h264", "hevc")
    COPY_PIX_FMTS = ("yuv420p", "yuvj420p", "gray")
    COPY_FORMATS = ("mp4", "mov", "mkv", "matroska")

    @staticmethod
    def _probe_stream(filepath):
        """codec, width, height, pix_fmt and frame rates of the first video stream."""
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate",
                                "-of", "json", filepath], capture_output=True, text=True, timeout=60)
            import json
            return json.loads(r.stdout)["streams"][0] if r.returncode == 0 else None
        except Exception:
            return None

    @staticmethod
    def _rate(text):
        try:
            a, b = str(text).split("/")
            return float(a) / float(b) if float(b) else None
        except Exception:
            return None

    def _has_colour(self, filepath, duration):
        """Whether any of three frames (10%, 50%, 90% in) has colour: chroma away from
        neutral. None when the frames cannot be read."""
        import numpy as np
        w, h = self._target_resolution()
        for frac in (0.1, 0.5, 0.9):
            try:
                # -ss before -i: jump to the keyframe near there (any frame will do)
                r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss",
                                    f"{(duration or 0) * frac:.2f}", "-i", filepath,
                                    "-frames:v", "1", "-f", "rawvideo",
                                    "-pix_fmt", "yuv420p", "-"], capture_output=True, timeout=120)
            except Exception:
                return None
            b = np.frombuffer(r.stdout, np.uint8)
            if len(b) != w * h * 3 // 2:
                return None
            uv = b[w * h:].astype(np.int16) - 128
            if np.mean(np.abs(uv) > 3) > 0.001:
                return True
        return False

    def _stream_copy_blocker(self, src, gaps, is_avi):
        """Why ``src`` cannot simply be copied into the output, or None when it can:
        it must already be H.264 or H.265, 8-bit 4:2:0, at the target size and frame
        rate, gray when gray is asked for, with no lost frames (mp4/mkv: no jumps in its
        timestamps; AVIs are checked after the copy)."""
        if self.burn_subtitles:
            return "burning subtitles needs a re-encode"
        if self.output_format not in self.COPY_FORMATS:
            return f"stream copy writes mp4/mov/mkv, not {self.output_format}"
        st = self._probe_stream(src)
        if not st:
            return "its video stream cannot be read"
        if st.get("codec_name") not in self.COPY_CODECS:
            return f"it is {st.get('codec_name')}, not H.264/H.265"
        if st.get("pix_fmt") not in self.COPY_PIX_FMTS:
            return f"its pixel format is {st.get('pix_fmt')}"
        if (st.get("width"), st.get("height")) != self._target_resolution():
            return f"it is {st.get('width')}x{st.get('height')}, not {'x'.join(map(str, self._target_resolution()))}"
        for key in ("r_frame_rate", "avg_frame_rate"):
            fps = self._rate(st.get(key))
            if fps is None or abs(fps - float(self.frame_rate)) > 0.01:
                return f"its frame rate is {st.get(key)}, not {self.frame_rate}"
        if not is_avi:
            if gaps is None:
                from fnt.videoProcessing import frame_gaps as G
                gaps = G.probe(src)
            if gaps is None:
                return "its timestamps cannot be read"
            if gaps.gaps:
                return f"it has {len(gaps.gaps)} stretch(es) of lost frames"
        if self.grayscale:
            colour = self._has_colour(src, self._media_duration(src))
            if colour is None:
                return "its frames cannot be checked for colour"
            if colour:
                return "it has colour"
        return None

    def _stream_copy(self, src, original, partial_file, is_avi):
        """Copy ``src``'s video into ``partial_file`` without re-encoding. Returns None
        when the copy is good, else why it is not (the caller encodes instead)."""
        st = self._probe_stream(src) or {}
        cmd = ["ffmpeg", "-y", "-nostdin", "-v", "error", "-fflags", "+genpts", "-i", src,
               "-map", "0:v:0", "-c:v", "copy"]
        if st.get("codec_name") == "hevc" and self.output_format in ("mp4", "mov"):
            cmd += ["-tag:v", "hvc1"]                    # HEVC in mp4 as players expect
        if self.remove_audio:
            cmd += ["-an"]
        else:
            cmd += ["-map", "0:a?", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-movflags", "+faststart", "-avoid_negative_ts", "make_zero",
                "-f", self.output_format, partial_file]
        try:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=3600)
        except Exception as e:
            return f"the copy failed: {e}"
        if r.returncode != 0:
            return f"the copy failed: {r.stderr.strip()[-300:]}"
        if is_avi and not self._avi_header_intact(src):
            return "its header is lost"
        src_d, out_d = self._media_duration(src), self._media_duration(partial_file)
        if not src_d or not out_d:
            return "the copy's length cannot be read"
        if abs(src_d - out_d) > max(1.0, 0.002 * src_d):
            return (f"the copy is {src_d - out_d:,.1f} s off the recording's length "
                    f"(frames lost in the source)")
        return None

    def _try_stream_copy(self, src, original, partial_file, output_file, gaps, is_avi):
        """Stream-copy ``src`` when it qualifies; True when the output is done."""
        name = os.path.basename(original)
        why = self._stream_copy_blocker(src, gaps, is_avi)
        if why is None:
            why = self._stream_copy(src, original, partial_file, is_avi)
            if why is None:
                os.replace(partial_file, output_file)
                self.progress_update.emit(f"✅ Completed (stream copy, not re-encoded): {name}")
                return True
            if os.path.exists(partial_file):
                os.remove(partial_file)
        self.progress_update.emit(f"  re-encoding {name}: {why}")
        return False

    def _copy_to_failed(self, video_file, parent_dir):
        """Copy a failed video file to proc_failed_copies/ directory."""
        failed_dir = os.path.join(parent_dir, "proc_failed_copies")
        os.makedirs(failed_dir, exist_ok=True)

        dest_path = os.path.join(failed_dir, os.path.basename(video_file))

        if os.path.exists(dest_path):
            os.remove(dest_path)

        try:
            shutil.copy2(video_file, dest_path)
            self.progress_update.emit(
                f"⚠️ Copied failed video to proc_failed_copies/: {os.path.basename(video_file)}"
            )
        except Exception as e:
            self.progress_update.emit(
                f"⚠️ Could not copy {os.path.basename(video_file)} to proc_failed_copies/: {str(e)}"
            )

    def _target_resolution(self):
        """(width, height) the current settings will produce."""
        return (1920, 1080) if self.resolution == "1080p" else (1280, 720)

    def _plan_work(self, file_list):
        """Split *file_list* into the files that need processing and those to skip.

        Done once, up front, instead of re-deciding inside the processing loop.
        Two phases, cheapest first:

        1. A stat-only pass (exists + size). Anything with no output, or a
           zero-byte one, needs processing and is never probed.
        2. Only the files that DO have a real output get their resolution
           verified, and those ffprobe calls run concurrently. Probing is
           process-spawn and network-latency bound rather than CPU bound, so
           running a poolful at once collapses what used to be a serial
           ffprobe-per-file walk over the whole library.

        Returns ``(work_list, skipped_count)``.
        """
        if not self.skip_already_processed:
            return file_list, 0

        target_w, target_h = self._target_resolution()

        # --- Phase 1: stat only, no subprocesses ---
        work = []
        candidates = []          # (video_file, out_dir, output_path)
        for video_file, out_dir in file_list:
            if self.should_stop:
                return work, 0
            output_path = os.path.join(out_dir, self._get_output_filename(video_file))
            try:
                if os.path.getsize(output_path) > 0:
                    candidates.append((video_file, out_dir, output_path))
                    continue
            except OSError:
                pass                      # missing or unreadable -> needs processing
            work.append((video_file, out_dir))

        if not candidates:
            return work, 0

        self.progress_update.emit(
            f"Checking {len(candidates)} existing output(s) in proc/ "
            f"before starting…"
        )

        # --- Phase 2: verify resolutions in parallel ---
        from concurrent.futures import ThreadPoolExecutor

        skipped = 0
        done = 0
        # Bounded so a huge library can't spawn thousands of ffprobes at once.
        workers = min(16, max(4, (os.cpu_count() or 4) * 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            resolutions = pool.map(
                self._get_video_resolution, [c[2] for c in candidates])

            for (video_file, out_dir, output_path), res in zip(candidates, resolutions):
                done += 1
                if done % 200 == 0:
                    self.progress_update.emit(
                        f"  …checked {done}/{len(candidates)}")

                if res == (target_w, target_h):
                    skipped += 1
                    continue

                if res is not None:
                    # Stale output from a run at a different target resolution.
                    self.progress_update.emit(
                        f"  🔄 Existing output has wrong resolution "
                        f"({res[0]}x{res[1]}, target {target_w}x{target_h}): "
                        f"{os.path.basename(output_path)} — will reprocess")
                    try:
                        os.remove(output_path)
                    except Exception:
                        pass
                work.append((video_file, out_dir))

        return work, skipped

    def run(self):
        """Main processing function"""
        import time
        try:
            processed_count = 0
            skipped_count = 0   # set by _plan_work() below
            failed_count = 0
            missing_files = []

            # --- Single-pass file discovery: build the complete list up front ---
            video_extensions = self.input_extensions

            # Each entry: (video_path, output_dir)
            file_list = []

            for input_dir in self.input_dirs:
                out_dir = os.path.join(input_dir, "proc")
                for ext in video_extensions:
                    for f in sorted(glob.glob(os.path.join(input_dir, ext))):
                        file_list.append((f, out_dir))

            for video_file in self.input_videos:
                video_dir = os.path.dirname(video_file)
                out_dir = os.path.join(video_dir, "proc")
                file_list.append((video_file, out_dir))

            total_files = len(file_list)
            discovered_total = total_files   # before skip-filtering, for the summary

            if total_files == 0:
                self.finished.emit(False, "No video files found in selected directories or video list.")
                return

            self.progress_update.emit(f"Found {total_files} video files...")

            if self.shard:
                file_list = [(f, d) for f, d in file_list if in_shard(f, self.shard)]
                self.progress_update.emit(
                    f"Shard {self.shard[0]}/{self.shard[1]}: {len(file_list)} of "
                    f"{total_files} files are this window's (the other shards take the rest)")
                total_files = len(file_list)
                discovered_total = total_files
                if total_files == 0:
                    self.finished.emit(True, "Nothing to do: no files in this shard.")
                    return

            # --- Decide what actually needs doing, once, before starting ---
            file_list, skipped_count = self._plan_work(file_list)

            if self.should_stop:
                self.finished.emit(False, "Processing stopped by user.")
                return

            if skipped_count:
                self.progress_update.emit(
                    f"Skipping {skipped_count} already-processed video(s); "
                    f"{len(file_list)} to process.")
                self.results_update.emit(0, 0, skipped_count)

            total_files = len(file_list)
            if total_files == 0:
                self.finished.emit(
                    True,
                    f"Nothing to do — all {skipped_count} video(s) were already "
                    f"processed at the selected resolution.")
                return

            # Create the output folders once, not once per file.
            for out_dir in dict.fromkeys(d for _, d in file_list):
                os.makedirs(out_dir, exist_ok=True)

            # --- Process the pre-collected file list ---
            for file_index, (video_file, out_dir) in enumerate(file_list, start=1):
                if self.should_stop:
                    break

                self.file_progress.emit(file_index, total_files)

                # Check that the file still exists (user may have moved/deleted it)
                if not os.path.exists(video_file):
                    self.progress_update.emit(
                        f"File not found (moved or deleted?): {video_file}"
                    )
                    missing_files.append(video_file)
                    continue

                self.progress_update.emit(f"Processing: {os.path.basename(video_file)}")

                # Process individual file, retrying transient failures
                parent_dir = os.path.dirname(video_file)
                success = False
                for attempt in range(1, self.max_retries + 2):  # 1..(max_retries+1)
                    if self.should_stop:
                        break
                    if attempt > 1:
                        self.progress_update.emit(
                            f"🔁 Retry {attempt - 1}/{self.max_retries} for "
                            f"{os.path.basename(video_file)} "
                            f"(waiting {self.retry_delay}s first)…")
                        # Sleep in short slices so Stop stays responsive
                        for _ in range(self.retry_delay):
                            if self.should_stop:
                                break
                            time.sleep(1)

                    success = self.process_single_file(
                        video_file, out_dir, file_index, attempt=attempt)
                    if success:
                        if attempt > 1:
                            self.progress_update.emit(
                                f"  ✔ Succeeded on retry {attempt - 1} for "
                                f"{os.path.basename(video_file)}")
                        break

                if success:
                    processed_count += 1
                elif not self.should_stop:
                    failed_count += 1
                    self.progress_update.emit(
                        f"❌ Giving up after {self.max_retries + 1} attempts: "
                        f"{os.path.basename(video_file)}")
                    self._copy_to_failed(video_file, parent_dir)
                self.results_update.emit(processed_count, failed_count, skipped_count)

            # Build summary
            if self.should_stop:
                self.finished.emit(False, "Processing stopped by user.")
                return

            parts = []
            success = True

            if missing_files:
                parts.append(f"{len(missing_files)} file(s) not found (moved or deleted since start)")
                success = False

            if failed_count > 0:
                parts.append(f"{failed_count} failed (copied to proc_failed_copies/)")
                success = False

            if skipped_count > 0:
                parts.append(f"{skipped_count} skipped (already processed)")

            summary = f"Processed {processed_count} of {discovered_total} videos found."
            if parts:
                summary += " " + ". ".join(parts) + "."

            if missing_files:
                summary += "\n\nMissing files:\n"
                for mf in missing_files[:20]:  # Show up to 20
                    summary += f"  - {mf}\n"
                if len(missing_files) > 20:
                    summary += f"  ... and {len(missing_files) - 20} more.\n"

            self.finished.emit(success and processed_count > 0, summary)

        except Exception as e:
            self.finished.emit(False, f"Error during processing: {str(e)}")
    
    def process_single_file(self, video_file, out_dir, file_index, attempt=1):
        """Process a single video file"""
        local_copy = None
        local_sub_copy = None
        tmp_dir = None
        partial_file = None
        try:
            # Get filename and build output path
            video_filename = os.path.basename(video_file)
            output_file = os.path.join(out_dir, self._get_output_filename(video_file))
            # FFmpeg writes here and the file is renamed to output_file only once
            # it is complete and verified, so a stop, a kill or a crash never
            # leaves a half-encoded video under the real name (which a later
            # --skip-existing run would count as done).
            partial_file = output_file + ".partial"

            self.progress_update.emit(f"Processing: {video_filename}")

            # Stage network files locally to avoid transient I/O crashes
            ffmpeg_input = video_file
            if is_network_path(video_file):
                tmp_dir = tempfile.mkdtemp(prefix="fnt_preproc_")
                local_copy = os.path.join(tmp_dir, video_filename)
                if attempt == 1:
                    self.progress_update.emit(
                        f"  📥 Staging from network drive → local temp…")
                try:
                    shutil.copy2(video_file, local_copy)
                except Exception as e:
                    self.progress_update.emit(
                        f"❌ Failed to copy {video_filename} locally: {e}")
                    return False
                ffmpeg_input = local_copy
                if self.burn_subtitles:
                    sub_file = find_subtitle_file(video_file)
                    if sub_file:
                        local_sub_copy = os.path.join(
                            tmp_dir, os.path.basename(sub_file))
                        shutil.copy2(sub_file, local_sub_copy)

            is_avi = video_file.lower().endswith(".avi")
            # Videos with their own timestamps (mp4, mkv, ...): frames lost in the
            # source leave a jump that the fps filter fills with copies of the last
            # frame; find the jumps first so the encode draws those frames black
            gaps = None
            if self.recover_damaged and not is_avi:
                gaps = self._probe_gaps(ffmpeg_input, video_filename)

            # Already what the encode would make: copy it as it is
            if self.stream_copy and self._try_stream_copy(
                    ffmpeg_input, video_file, partial_file, output_file, gaps, is_avi):
                return True

            # Build FFmpeg command based on settings
            cmd = self.build_ffmpeg_command(ffmpeg_input, partial_file, gaps=gaps)

            # When burning subtitles we run ffmpeg from the video's own folder so
            # the .smi can be referenced by basename in the filtergraph (avoids
            # Windows drive-letter/colon escaping). Input/output use absolute
            # paths, so this cwd is otherwise harmless.
            if self.burn_subtitles:
                run_cwd = os.path.dirname(ffmpeg_input)
            else:
                run_cwd = None

            # Run FFmpeg and capture output for GUI display.
            # stdin=subprocess.DEVNULL prevents FFmpeg from hanging on
            # interactive prompts (e.g. "Enter command:" from corrupt files).
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                universal_newlines=True,
                bufsize=1,
                cwd=run_cwd
            )
            # Windows throttles windowless children onto the E-cores once the
            # display is off; ffmpeg does not inherit our opt-out (see power.py).
            keep_full_speed(process.pid)

            # Use a background thread to read lines from stdout so we can
            # detect stalls without blocking (works cross-platform, inc. Windows).
            import time
            import threading
            import queue
            from collections import deque

            line_queue = queue.Queue()
            # Keep the last N FFmpeg output lines so we can surface the actual
            # error in the Status Log on failure (the full FFmpeg log is huge).
            recent_lines = deque(maxlen=20)

            def _reader():
                """Read lines from process stdout and put them in the queue."""
                try:
                    for ln in process.stdout:
                        line_queue.put(ln)
                except Exception:
                    pass
                finally:
                    line_queue.put(None)  # sentinel — EOF

            reader_thread = threading.Thread(target=_reader, daemon=True)
            reader_thread.start()

            last_progress_time = time.time()
            stall_timeout = 120  # seconds — kill if no output for 2 minutes

            while True:
                if self.should_stop:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    # The half-encoded partial is thrown away (finally below);
                    # the file starts over on the next run.
                    self.progress_update.emit(
                        f"⏹ Stopped: {video_filename} (partial output discarded)")
                    return False

                try:
                    line = line_queue.get(timeout=1.0)
                except queue.Empty:
                    # No output in the last second — check for stall
                    if process.poll() is not None:
                        break  # Process exited
                    if time.time() - last_progress_time > stall_timeout:
                        self.progress_update.emit(
                            f"⚠️ FFmpeg stalled for {stall_timeout}s on "
                            f"{video_filename} — killing process")
                        process.kill()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        return False  # the partial output is removed in finally
                    continue

                if line is None:
                    break  # EOF — process finished

                line = line.strip()
                if line:
                    self.ffmpeg_output.emit(line)
                    recent_lines.append(line)
                    last_progress_time = time.time()

            process.wait()
            success = process.returncode == 0

            if not success:
                self.progress_update.emit(
                    f"❌ Failed (exit code "
                    f"{self._describe_exit_code(process.returncode)}): "
                    f"{video_filename}")
                # Surface the tail of FFmpeg's output so the failure is
                # diagnosable from the Status Log without scrolling the full log.
                if recent_lines:
                    self.progress_update.emit("    ── last FFmpeg output ──")
                    for ln in list(recent_lines)[-12:]:
                        self.progress_update.emit(f"    │ {ln}")
                    self.progress_update.emit("    ────────────────────────")
                if not (self.recover_damaged and is_avi and not self.should_stop
                        and self._recover_avi(ffmpeg_input, video_file, partial_file)):
                    return False  # the partial output is removed in finally
            elif self.recover_damaged and is_avi:
                why = None
                if not self._avi_header_intact(ffmpeg_input):
                    why = "its header is lost, so FFmpeg read only what it could guess"
                else:
                    lost = self._lost_time(ffmpeg_input, partial_file)
                    if lost:
                        why = (f"the encode is {lost:,.0f} s shorter than the recording (frames "
                               f"lost in the source were left out, so the video runs ahead of "
                               f"its clock)")
                if why:
                    self.progress_update.emit(f"⚠️ {video_filename}: {why}")
                    if not self._recover_avi(ffmpeg_input, video_file, partial_file):
                        self.progress_update.emit(
                            "  keeping the shortened encode")
            elif gaps and gaps.gaps:
                self._write_gap_csv(gaps, partial_file, video_filename)

            # --- Post-processing verification: confirm output resolution ---
            if self.resolution == "1080p":
                target_w, target_h = 1920, 1080
            else:
                target_w, target_h = 1280, 720

            res = self._get_video_resolution(partial_file)
            if res is not None:
                actual_w, actual_h = res
                if actual_w != target_w or actual_h != target_h:
                    self.progress_update.emit(
                        f"⚠️ Resolution mismatch after processing {video_filename}: "
                        f"got {actual_w}x{actual_h}, expected {target_w}x{target_h}")
                    return False  # the bad partial is removed in finally

            # Complete: give it the real name (replaces an older output, if any)
            os.replace(partial_file, output_file)
            self.progress_update.emit(f"✅ Completed: {video_filename}")
            return True

        except Exception as e:
            self.progress_update.emit(f"❌ Error processing {video_filename}: {str(e)}")
            return False

        finally:
            # Whatever stopped the encode (Stop, a failure, a stall, an error),
            # its half-written output is thrown away.
            if partial_file and os.path.exists(partial_file):
                try:
                    os.remove(partial_file)
                except Exception:
                    pass
            if tmp_dir:
                try:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                except Exception:
                    pass
    
    def _encoder_args(self):
        """The encoder part of the FFmpeg command: the chosen codec and its quality.

        CPU codecs (libx265/libx264) take the speed preset and CRF. The NVIDIA GPU
        encoders (*_nvenc) have neither: they run constant-quality VBR at the
        balanced preset p4, with CQ = CRF + 8. On VT-P001 resource-zone IR video
        (720p HEVC sources, 2026-10-23) CQ 28 matched x265 ultrafast CRF 20 in
        SSIM against the source (0.945 vs 0.942) at about 1.5x the size at 720p,
        but upscaled to 1080p the files came out ~3.7x x265's (500 vs 136 kbps)
        at the same speed (decode + scale on the CPU set the pace). Use them to
        keep encoding off an unstable CPU, not as the standard settings.
        """
        if self.codec.endswith("_nvenc"):
            return ["-c:v", self.codec, "-preset", "p4", "-rc", "vbr",
                    "-cq", str(min(51, int(self.crf_quality) + 8)), "-b:v", "0"]
        return ["-vcodec", self.codec,                 # libx265 or libx264
                "-preset", self.preset,                # speed preset
                "-crf", str(self.crf_quality)]         # quality (0-51): lower is better

    def build_ffmpeg_command(self, input_file, output_file, gaps=None):
        """Build the FFmpeg command based on user settings with SLEAP-compatible frame handling.
        ``gaps`` (frame_gaps.FrameGaps): stretches of lost frames, drawn black."""
        
        # Get resolution dimensions
        if self.resolution == "1080p":
            width, height = 1920, 1080
        else:  # 720p
            width, height = 1280, 720
        
        # Build FFmpeg command with SLEAP-compatible settings
        cmd = [
            "ffmpeg", "-y", "-nostdin",
            "-hwaccel", "none",
            "-threads", "4",
            "-i", input_file,
        ] + self._encoder_args() + [
            "-pix_fmt", "yuv420p",
        ]
        
        # Override color metadata: some DVRs (e.g. ViewTron) write bogus
        # values (colorspace=gbr, primaries/trc=reserved) that crash
        # swscaler during format conversion (especially to grayscale).
        # setparams only relabels metadata — no pixel reprocessing.
        video_filters = [
            "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709",
            f"fps={self.frame_rate}",
        ]
        # Lost stretches: the fps filter repeats the last frame across them; paint
        # those frames black (t is still the source's time here)
        if gaps is not None:
            from fnt.videoProcessing.frame_gaps import blackout_filter
            box = blackout_filter(gaps, self.frame_rate)
            if box:
                video_filters.append(box)

        # Add audio option
        if self.remove_audio:
            cmd.append("-an")  # Remove audio
        else:
            cmd.extend(["-c:a", "aac", "-b:a", "128k"])  # Keep audio with AAC codec
        
        # SLEAP-compatible settings for better frame handling
        cmd.extend([
            "-movflags", "+faststart",           # Move moov atom to beginning
            "-avoid_negative_ts", "make_zero",   # Fix timestamp issues
            "-max_muxing_queue_size", "10000000",
            "-fflags", "+genpts",                # Generate presentation timestamps
        ])
        # Variable frame rate (preserves timing). Uses -fps_mode on modern
        # ffmpeg, falling back to -vsync on older builds.
        cmd.extend(get_fps_mode_args())
        
        # Scaling and padding
        video_filters.extend([
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:eval=frame",
            f"pad={width}:{height}:-1:-1:color=black"
        ])
        
        # CONTRAST ENHANCEMENT - COMMENTED OUT FOR NOW
        # Can be re-enabled later if needed
        # Add contrast enhancement if requested (works with both color and grayscale)
        # if self.apply_clahe:
        #     if self.grayscale:
        #         video_filters.append("format=gray")
        #         # Contrast enhancement for grayscale
        #         video_filters.append("eq=contrast=1.3:brightness=0.05")
        #     else:
        #         # Contrast enhancement for color videos
        #         video_filters.append("eq=contrast=1.2:brightness=0.03:saturation=1.1")
        # elif self.grayscale:
        #     video_filters.append("format=gray")
        
        # Grayscale conversion (without contrast enhancement)
        if self.grayscale:
            video_filters.append("format=gray")

        # Burn in timestamps from a sibling .smi subtitle file (last in the
        # chain so it draws on top of the scaled/padded/grayscale frame).
        # ffmpeg runs with cwd == the video's directory (see process_single_file),
        # so we reference the subtitle by basename to avoid Windows drive-letter
        # and path-escaping headaches in the filtergraph.
        if self.burn_subtitles:
            smi_path = find_subtitle_file(input_file)
            if smi_path:
                smi_name = os.path.basename(smi_path)
                # Escape characters special to the filtergraph value.
                esc = smi_name.replace("\\", "\\\\").replace("'", "\\'")
                force_style = build_force_style(self.subtitle_style)
                video_filters.append(
                    f"subtitles='{esc}':force_style='{force_style}'")
            else:
                self.progress_update.emit(
                    f"  ⚠️ No .smi subtitle found for "
                    f"{os.path.basename(input_file)} — processing without timestamps")

        video_filter = ",".join(video_filters)
        # The container is named, not read from the extension: the encode
        # writes to "<output>.partial" (see process_single_file).
        cmd.extend(["-vf", video_filter, "-f", self.output_format, output_file])

        return cmd


    def build_raw_encoder_command(self, width, height, pix_fmt, fps, output_file):
        """FFmpeg command that encodes raw frames from stdin (width x height,
        ``pix_fmt``, at ``fps``) with this run's settings: frame rate, scaling and
        padding, grayscale, encoder. Used to rebuild damaged AVIs; no audio."""
        width_t, height_t = self._target_resolution()
        vf = [f"fps={self.frame_rate}",
              f"scale={width_t}:{height_t}:force_original_aspect_ratio=decrease:eval=frame",
              f"pad={width_t}:{height_t}:-1:-1:color=black"]
        if self.grayscale:
            vf.append("format=gray")
        cmd = ["ffmpeg", "-y", "-nostdin", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{width}x{height}",
               "-r", f"{fps:g}", "-i", "pipe:"]
        cmd += self._encoder_args() + ["-pix_fmt", "yuv420p", "-an",
                                       "-movflags", "+faststart",
                                       "-vf", ",".join(vf), "-f", self.output_format, output_file]
        return cmd


class SubtitleStyleDialog(QDialog):
    """Dialog to configure how burned-in .smi timestamps look."""

    def __init__(self, parent=None, style=None):
        super().__init__(parent)
        self.setWindowTitle("Subtitle / Timestamp Style")
        self.setModal(True)
        # Work on a copy so Cancel discards changes.
        self.style = dict(DEFAULT_SUBTITLE_STYLE)
        if style:
            self.style.update(style)

        layout = QGridLayout()
        self.setLayout(layout)
        r = 0

        # Font size
        layout.addWidget(QLabel("Text Size:"), r, 0)
        self.size_spin = QSpinBox()
        self.size_spin.setRange(6, 72)
        self.size_spin.setValue(self.style["font_size"])
        self.size_spin.valueChanged.connect(self._on_change)
        layout.addWidget(self.size_spin, r, 1)
        r += 1

        # Position
        layout.addWidget(QLabel("Position:"), r, 0)
        self.pos_combo = QComboBox()
        for label, _ in SUBTITLE_POSITIONS:
            self.pos_combo.addItem(label)
        # Select current alignment
        for i, (_, align) in enumerate(SUBTITLE_POSITIONS):
            if align == self.style["alignment"]:
                self.pos_combo.setCurrentIndex(i)
                break
        self.pos_combo.currentIndexChanged.connect(self._on_change)
        layout.addWidget(self.pos_combo, r, 1)
        r += 1

        # Text colour
        layout.addWidget(QLabel("Text Color:"), r, 0)
        self.text_color_btn = QPushButton()
        self.text_color_btn.clicked.connect(self._pick_text_color)
        layout.addWidget(self.text_color_btn, r, 1)
        r += 1

        # Background box toggle
        self.box_check = QCheckBox("Draw background highlight box")
        self.box_check.setChecked(self.style["box"])
        self.box_check.setToolTip(
            "Opaque box behind the text (recommended for readability). "
            "When off, text is drawn with a coloured outline instead.")
        self.box_check.stateChanged.connect(self._on_box_toggle)
        layout.addWidget(self.box_check, r, 0, 1, 2)
        r += 1

        # Background / outline colour
        self.box_color_label = QLabel("Background Color:")
        layout.addWidget(self.box_color_label, r, 0)
        self.box_color_btn = QPushButton()
        self.box_color_btn.clicked.connect(self._pick_box_color)
        layout.addWidget(self.box_color_btn, r, 1)
        r += 1

        # Outline width
        layout.addWidget(QLabel("Outline Width:"), r, 0)
        self.outline_spin = QSpinBox()
        self.outline_spin.setRange(0, 6)
        self.outline_spin.setValue(self.style["outline"])
        self.outline_spin.valueChanged.connect(self._on_change)
        layout.addWidget(self.outline_spin, r, 1)
        r += 1

        # Margin
        layout.addWidget(QLabel("Edge Margin (px):"), r, 0)
        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 300)
        self.margin_spin.setValue(self.style["margin_v"])
        self.margin_spin.setToolTip("Distance from the frame edge (applied to the chosen corner/side)")
        self.margin_spin.valueChanged.connect(self._on_change)
        layout.addWidget(self.margin_spin, r, 1)
        r += 1

        # Preview
        layout.addWidget(QLabel("Preview:"), r, 0)
        r += 1
        self.preview = QLabel()
        self.preview.setFixedSize(360, 140)
        self.preview.setStyleSheet(
            "background-color: #444444; border: 1px solid #666666;")
        layout.addWidget(self.preview, r, 0, 1, 2)
        r += 1

        # OK / Cancel / Reset
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._reset_defaults)
        layout.addWidget(buttons, r, 0, 1, 2)

        self._refresh_color_buttons()
        self._on_box_toggle()
        self._update_preview()

    # -- helpers -----------------------------------------------------------
    def _swatch_style(self, rgb):
        r, g, b = rgb
        # Pick readable label text colour based on luminance.
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        fg = "#000000" if lum > 140 else "#ffffff"
        return (f"background-color: rgb({r},{g},{b}); color: {fg}; "
                f"border: 1px solid #888888; padding: 4px;")

    def _refresh_color_buttons(self):
        tc = self.style["text_color"]
        bc = self.style["box_color"]
        self.text_color_btn.setText("rgb(%d, %d, %d)" % tc)
        self.text_color_btn.setStyleSheet(self._swatch_style(tc))
        self.box_color_btn.setText("rgb(%d, %d, %d)" % bc)
        self.box_color_btn.setStyleSheet(self._swatch_style(bc))

    def _pick_text_color(self):
        c = QColorDialog.getColor(QColor(*self.style["text_color"]), self, "Text Color")
        if c.isValid():
            self.style["text_color"] = (c.red(), c.green(), c.blue())
            self._refresh_color_buttons()
            self._update_preview()

    def _pick_box_color(self):
        c = QColorDialog.getColor(QColor(*self.style["box_color"]), self, "Background Color")
        if c.isValid():
            self.style["box_color"] = (c.red(), c.green(), c.blue())
            self._refresh_color_buttons()
            self._update_preview()

    def _on_box_toggle(self):
        is_box = self.box_check.isChecked()
        self.box_color_label.setText("Background Color:" if is_box else "Outline Color:")
        self._on_change()

    def _on_change(self):
        self._sync_style()
        self._update_preview()

    def _sync_style(self):
        self.style["font_size"] = self.size_spin.value()
        self.style["alignment"] = SUBTITLE_POSITIONS[self.pos_combo.currentIndex()][1]
        self.style["box"] = self.box_check.isChecked()
        self.style["outline"] = self.outline_spin.value()
        self.style["margin_v"] = self.margin_spin.value()

    def _reset_defaults(self):
        self.style = dict(DEFAULT_SUBTITLE_STYLE)
        self.size_spin.setValue(self.style["font_size"])
        for i, (_, align) in enumerate(SUBTITLE_POSITIONS):
            if align == self.style["alignment"]:
                self.pos_combo.setCurrentIndex(i)
                break
        self.box_check.setChecked(self.style["box"])
        self.outline_spin.setValue(self.style["outline"])
        self.margin_spin.setValue(self.style["margin_v"])
        self._refresh_color_buttons()
        self._update_preview()

    def _update_preview(self):
        # Approximate the on-frame appearance. Scale the ASS font size up for
        # legibility in the small preview (ASS sizes are tuned for 1080p).
        tr, tg, tb = self.style["text_color"]
        br, bg, bb = self.style["box_color"]
        px = max(9, int(self.style["font_size"] * 1.6))
        align = self.style["alignment"]
        # Map numpad alignment -> Qt alignment for the preview.
        vert = {7: Qt.AlignTop, 8: Qt.AlignTop, 9: Qt.AlignTop,
                4: Qt.AlignVCenter, 5: Qt.AlignVCenter, 6: Qt.AlignVCenter,
                1: Qt.AlignBottom, 2: Qt.AlignBottom, 3: Qt.AlignBottom}[align]
        horiz = {7: Qt.AlignLeft, 4: Qt.AlignLeft, 1: Qt.AlignLeft,
                 8: Qt.AlignHCenter, 5: Qt.AlignHCenter, 2: Qt.AlignHCenter,
                 9: Qt.AlignRight, 6: Qt.AlignRight, 3: Qt.AlignRight}[align]
        self.preview.setAlignment(vert | horiz)
        m = max(2, int(self.style["margin_v"] * 0.4))
        if self.style["box"]:
            text_css = (f"color: rgb({tr},{tg},{tb}); "
                        f"background-color: rgb({br},{bg},{bb}); padding: 1px 4px;")
        else:
            # Simulate outline with a text-shadow halo.
            text_css = (f"color: rgb({tr},{tg},{tb}); background: transparent;")
        self.preview.setText("CAM1 2018-07-17 19:49:37")
        self.preview.setStyleSheet(
            "QLabel { background-color: #444444; border: 1px solid #666666; }")
        # Inner styling via a rich-text span so box/margins render.
        self.preview.setTextFormat(Qt.RichText)
        self.preview.setText(
            f"<div style='margin:{m}px; font-size:{px}px; "
            f"font-family:Arial;'>"
            f"<span style='{text_css}'>CAM1 2018-07-17 19:49:37</span></div>")

    def get_style(self):
        self._sync_style()
        return dict(self.style)


class VideoProcessingGUI(QMainWindow):
    """Main GUI window for combined video processing"""
    
    # Class variable to track instance count
    instance_count = 0
    
    def __init__(self):
        super().__init__()
        
        # Increment instance counter and set unique ID
        VideoProcessingGUI.instance_count += 1
        self.instance_id = VideoProcessingGUI.instance_count
        
        self.selected_dirs = []
        self.selected_videos = []
        self.worker = None
        self._user_stopped = False
        self.subtitle_style = dict(DEFAULT_SUBTITLE_STYLE)
        self._arrow_paths = self._create_arrow_images()
        self.init_ui()
    
    @staticmethod
    def _create_arrow_images():
        """Create small arrow PNG files for stylesheet use (CSS border-triangles don't render on Windows Qt)."""
        import tempfile
        arrow_dir = os.path.join(tempfile.gettempdir(), "fnt_arrows")
        os.makedirs(arrow_dir, exist_ok=True)
        paths = {}
        for name, points in [
            ("up", [(2, 8), (6, 2), (10, 8)]),
            ("down", [(2, 2), (6, 8), (10, 2)]),
        ]:
            path = os.path.join(arrow_dir, f"{name}.png")
            if not os.path.exists(path):
                pix = QPixmap(12, 10)
                pix.fill(Qt.transparent)
                p = QPainter(pix)
                p.setRenderHint(QPainter.Antialiasing)
                tri = QPainterPath()
                tri.moveTo(points[0][0], points[0][1])
                tri.lineTo(points[1][0], points[1][1])
                tri.lineTo(points[2][0], points[2][1])
                tri.closeSubpath()
                p.fillPath(tri, QColor("#ffffff"))
                p.end()
                pix.save(path, "PNG")
            paths[name] = path.replace("\\", "/")
        return paths

    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle(f"Video PreProcessing Tool #{self.instance_id} - FieldNeuroToolbox")
        self.setGeometry(200 + (self.instance_id - 1) * 50, 200 + (self.instance_id - 1) * 50, 900, 700)
        self.setMinimumSize(700, 600)
        
        # Set application style - Dark Mode
        up_arrow = self._arrow_paths["up"]
        down_arrow = self._arrow_paths["down"]
        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: #2b2b2b;
                color: #cccccc;
            }}
            QWidget {{
                background-color: #2b2b2b;
                color: #cccccc;
            }}
            QPushButton {{
                background-color: #0078d4;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
                min-height: 20px;
            }}
            QPushButton:hover {{
                background-color: #106ebe;
            }}
            QPushButton:pressed {{
                background-color: #005a9e;
            }}
            QPushButton:disabled {{
                background-color: #3f3f3f;
                color: #888888;
            }}
            QGroupBox {{
                font-weight: bold;
                border: 1px solid #3f3f3f;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 8px;
                color: #cccccc;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }}
            QLabel {{
                color: #cccccc;
                background-color: transparent;
            }}
            QSpinBox, QComboBox {{
                padding: 5px;
                border: 1px solid #3f3f3f;
                border-radius: 3px;
                background-color: #1e1e1e;
                color: #cccccc;
            }}
            QSpinBox::up-button {{
                subcontrol-origin: border;
                subcontrol-position: top right;
                width: 20px;
                background-color: #3f3f3f;
                border: 1px solid #555555;
                border-bottom: none;
                border-top-right-radius: 3px;
            }}
            QSpinBox::down-button {{
                subcontrol-origin: border;
                subcontrol-position: bottom right;
                width: 20px;
                background-color: #3f3f3f;
                border: 1px solid #555555;
                border-top: none;
                border-bottom-right-radius: 3px;
            }}
            QSpinBox::up-arrow {{
                image: url({up_arrow});
                width: 10px;
                height: 8px;
            }}
            QSpinBox::down-arrow {{
                image: url({down_arrow});
                width: 10px;
                height: 8px;
            }}
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
                background-color: #0078d4;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: center right;
                width: 22px;
                border: none;
                background-color: #3f3f3f;
                border-top-right-radius: 3px;
                border-bottom-right-radius: 3px;
            }}
            QComboBox::drop-down:hover {{
                background-color: #0078d4;
            }}
            QComboBox::down-arrow {{
                image: url({down_arrow});
                width: 10px;
                height: 8px;
            }}
            QComboBox QAbstractItemView {{
                background-color: #1e1e1e;
                color: #cccccc;
                selection-background-color: #0078d4;
                border: 1px solid #3f3f3f;
            }}
            QCheckBox {{
                color: #cccccc;
                spacing: 8px;
            }}
            QTextEdit {{
                background-color: #1e1e1e;
                border: 1px solid #3f3f3f;
                color: #cccccc;
            }}
            QProgressBar {{
                border: 1px solid #3f3f3f;
                border-radius: 3px;
                text-align: center;
                background-color: #1e1e1e;
                color: #cccccc;
            }}
            QProgressBar::chunk {{
                background-color: #0078d4;
            }}
            QScrollArea {{
                border: none;
                background-color: #2b2b2b;
            }}
            QFrame {{
                background-color: #2b2b2b;
                border-color: #3f3f3f;
            }}
        """)
        
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout()
        central_widget.setLayout(layout)
        
        # Header
        self.create_header(layout)
        
        # Main content in scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout()
        scroll_widget.setLayout(scroll_layout)
        
        # Directory selection
        self.create_directory_selection(scroll_layout)
        
        # Processing options
        self.create_processing_options(scroll_layout)
        
        # Control buttons
        self.create_control_buttons(scroll_layout)
        
        # Progress section
        self.create_progress_section(scroll_layout)
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll)
    
    def create_header(self, layout):
        """Create header section"""
        header_frame = QFrame()
        header_frame.setFrameStyle(QFrame.Box | QFrame.Raised)
        header_frame.setStyleSheet("background-color: #1e1e1e; padding: 15px; border: 1px solid #3f3f3f;")
        
        header_layout = QVBoxLayout()
        header_frame.setLayout(header_layout)
        
        title = QLabel(f"Video PreProcessing Tool #{self.instance_id}")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setStyleSheet("color: #0078d4; background-color: transparent;")
        header_layout.addWidget(title)
        
        subtitle = QLabel("Comprehensive video preprocessing with downsampling, re-encoding, and format conversion")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setFont(QFont("Arial", 10))
        subtitle.setStyleSheet("color: #999999; font-style: italic; background-color: transparent;")
        header_layout.addWidget(subtitle)
        
        layout.addWidget(header_frame)
    
    def create_directory_selection(self, layout):
        """Create directory selection section"""
        group = QGroupBox("Input Directories")
        group_layout = QVBoxLayout()
        
        # Instructions
        instructions = QLabel("Select directories containing video files (.avi, .mp4, .mov, .mkv, .webm, .flv, .wmv, .m4v)")
        instructions.setWordWrap(True)
        instructions.setStyleSheet("color: #999999; margin-bottom: 10px;")
        group_layout.addWidget(instructions)
        
        # Directory list display
        self.dir_list_label = QLabel("No directories selected")
        self.dir_list_label.setStyleSheet("border: 1px solid #3f3f3f; padding: 10px; background-color: #1e1e1e; min-height: 60px; color: #cccccc;")
        self.dir_list_label.setWordWrap(True)
        group_layout.addWidget(self.dir_list_label)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.add_dir_btn = QPushButton("Add Folder")
        self.add_dir_btn.clicked.connect(self.add_directory)
        button_layout.addWidget(self.add_dir_btn)
        
        self.add_videos_btn = QPushButton("Add Video(s)")
        self.add_videos_btn.clicked.connect(self.add_videos)
        button_layout.addWidget(self.add_videos_btn)
        
        self.clear_dirs_btn = QPushButton("Clear All")
        self.clear_dirs_btn.clicked.connect(self.clear_directories)
        button_layout.addWidget(self.clear_dirs_btn)
        
        button_layout.addStretch()
        group_layout.addLayout(button_layout)
        
        group.setLayout(group_layout)
        layout.addWidget(group)
    
    def create_processing_options(self, layout):
        """Create processing options section"""
        group = QGroupBox("Processing Options")
        group_layout = QGridLayout()
        
        row = 0

        # Input file types — restrict which source formats are processed.
        group_layout.addWidget(QLabel("Input File Types:"), row, 0)
        self.input_types_combo = QComboBox()
        for label, _ in INPUT_TYPE_PRESETS:
            self.input_types_combo.addItem(label)
        self.input_types_combo.setToolTip(
            "Which source video formats to process from each input folder. "
            "Restrict this (e.g. 'AVI only') to skip stray files of other "
            "formats that sit next to your videos.")
        self.input_types_combo.currentIndexChanged.connect(self._update_filename_preview)
        group_layout.addWidget(self.input_types_combo, row, 1)
        row += 1

        # Frame rate option
        group_layout.addWidget(QLabel("Frame Rate (fps):"), row, 0)
        self.frame_rate_spin = QSpinBox()
        self.frame_rate_spin.setRange(1, 120)
        self.frame_rate_spin.setValue(30)
        self.frame_rate_spin.setToolTip("Target frame rate for output videos")
        group_layout.addWidget(self.frame_rate_spin, row, 1)
        row += 1
        
        # Output format option
        group_layout.addWidget(QLabel("Output Format:"), row, 0)
        self.format_combo = QComboBox()
        self.format_combo.addItems(["mp4", "avi"])
        self.format_combo.setCurrentText("mp4")
        self.format_combo.setToolTip("Output video file format")
        group_layout.addWidget(self.format_combo, row, 1)
        row += 1
        
        # Grayscale option
        self.grayscale_check = QCheckBox("Convert to Grayscale")
        self.grayscale_check.setChecked(True)
        self.grayscale_check.setToolTip("Convert videos to grayscale to reduce file size")
        group_layout.addWidget(self.grayscale_check, row, 0, 1, 2)
        row += 1
        
        # Remove audio option
        self.remove_audio_check = QCheckBox("Remove Audio")
        self.remove_audio_check.setChecked(True)
        self.remove_audio_check.setToolTip("Remove audio track from videos to reduce file size")
        group_layout.addWidget(self.remove_audio_check, row, 0, 1, 2)
        row += 1

        # Burn-in timestamps from .smi subtitles
        self.subtitles_check = QCheckBox("Burn in timestamps from .smi subtitles")
        self.subtitles_check.setChecked(False)
        self.subtitles_check.setToolTip(
            "Hardcode timestamps from sibling .smi subtitle files (e.g. iDVR-pro "
            "security cameras) directly into the output video.")
        self.subtitles_check.stateChanged.connect(self._on_subtitles_toggle)
        group_layout.addWidget(self.subtitles_check, row, 0, 1, 1)

        self.subtitle_style_btn = QPushButton("Subtitle Style…")
        self.subtitle_style_btn.setEnabled(False)
        self.subtitle_style_btn.setToolTip("Adjust text size, position, colours and background box")
        self.subtitle_style_btn.clicked.connect(self._open_subtitle_style_dialog)
        group_layout.addWidget(self.subtitle_style_btn, row, 1, 1, 1)
        row += 1

        # Damaged AVIs: rebuild at real length
        self.recover_check = QCheckBox("Keep damaged videos at their real length (lost frames black)")
        self.recover_check.setChecked(True)
        self.recover_check.setToolTip(
            "When an AVI has lost blocks (FFmpeg cannot open it, or its encode comes out "
            "shorter than the recording), rebuild it from the frames that survive, each at "
            "its real time, with black where frames are lost, so the video stays in step "
            "with the camera clock. In an mp4, mkv or other video with its own timestamps, "
            "frames lost in the source are drawn black instead of repeating the last frame "
            "before them. A frames CSV in proc/recovered_frames/ lists what is recovered "
            "and what is black.")
        group_layout.addWidget(self.recover_check, row, 0, 1, 2)
        row += 1

        # Stream copy: keep a source that already is what the encode would make
        self.stream_copy_check = QCheckBox("Copy videos that need no re-encoding (much faster)")
        self.stream_copy_check.setChecked(True)
        self.stream_copy_check.setToolTip(
            "A video that is already H.264/H.265 at the chosen size and frame rate, gray "
            "(when Convert to Grayscale is on), with no lost frames, is copied into the "
            "output as it is: no re-encoding, so it takes seconds instead of minutes and "
            "loses no detail; audio is dropped as usual. Its file is larger than an x265 "
            "encode (about the camera's own bitrate). Anything else (other codecs, sizes "
            "or frame rates, colour, lost frames) is encoded with the settings below.")
        group_layout.addWidget(self.stream_copy_check, row, 0, 1, 2)
        row += 1

        # Remove whitespace from output filenames option
        self.replace_whitespace_check = QCheckBox("Remove whitespace from filenames")
        self.replace_whitespace_check.setChecked(False)
        self.replace_whitespace_check.setToolTip(
            "Replace spaces with underscores in output filenames "
            "(e.g. 'CAM1 2018-07-17.mp4' -> 'CAM1_2018-07-17.mp4')")
        self.replace_whitespace_check.stateChanged.connect(self._update_filename_preview)
        group_layout.addWidget(self.replace_whitespace_check, row, 0, 1, 2)
        row += 1

        # Optional filename prefix / suffix
        group_layout.addWidget(QLabel("Filename Prefix:"), row, 0)
        self.prefix_edit = QLineEdit()
        self.prefix_edit.setPlaceholderText("(none)")
        self.prefix_edit.setToolTip("Text added to the front of each output filename")
        self.prefix_edit.textChanged.connect(self._update_filename_preview)
        group_layout.addWidget(self.prefix_edit, row, 1)
        row += 1

        group_layout.addWidget(QLabel("Filename Suffix:"), row, 0)
        self.suffix_edit = QLineEdit()
        self.suffix_edit.setPlaceholderText("(none)")
        self.suffix_edit.setToolTip("Text added to the end of each output filename (before the extension)")
        self.suffix_edit.textChanged.connect(self._update_filename_preview)
        group_layout.addWidget(self.suffix_edit, row, 1)
        row += 1

        # Live filename preview
        self.filename_preview_label = QLabel()
        self.filename_preview_label.setWordWrap(True)
        self.filename_preview_label.setStyleSheet(
            "color: #7fd1b9; font-family: 'Courier New', monospace; "
            "font-size: 11px; margin: 2px 0 6px 0;")
        group_layout.addWidget(self.filename_preview_label, row, 0, 1, 2)
        row += 1

        # Output format changes the extension shown in the preview.
        self.format_combo.currentTextChanged.connect(self._update_filename_preview)
        self._update_filename_preview()
        
        # CLAHE contrast enhancement option - COMMENTED OUT FOR NOW
        # Can be re-enabled later if needed
        # self.clahe_check = QCheckBox("Apply Contrast Enhancement")
        # self.clahe_check.setChecked(False)
        # self.clahe_check.setToolTip("Apply contrast and brightness enhancement for better visibility (works with both color and grayscale)")
        # group_layout.addWidget(self.clahe_check, row, 0, 1, 2)
        # row += 1
        
        # Show/Hide Advanced Options Button
        self.advanced_btn = QPushButton("Show Advanced Options ▼")
        self.advanced_btn.clicked.connect(self.toggle_advanced_options)
        self.advanced_btn.setStyleSheet("""
            QPushButton {
                background-color: #3f3f3f;
                color: #cccccc;
                text-align: left;
                padding-left: 10px;
            }
            QPushButton:hover {
                background-color: #4f4f4f;
            }
        """)
        group_layout.addWidget(self.advanced_btn, row, 0, 1, 2)
        row += 1
        
        # Advanced options frame (initially hidden)
        self.advanced_frame = QFrame()
        self.advanced_frame.setVisible(False)
        self.advanced_frame.setStyleSheet("QFrame { border: 1px solid #3f3f3f; background-color: #1e1e1e; padding: 10px; }")
        advanced_layout = QGridLayout()
        self.advanced_frame.setLayout(advanced_layout)
        
        # Video Codec option
        advanced_layout.addWidget(QLabel("Video Codec:"), 0, 0)
        self.codec_combo = QComboBox()
        self.codec_combo.addItems(["libx265 (H.265/HEVC)", "libx264 (H.264/AVC)",
                                   "hevc_nvenc (H.265, NVIDIA GPU)", "h264_nvenc (H.264, NVIDIA GPU)"])
        self.codec_combo.setCurrentText("libx265 (H.265/HEVC)")
        self.codec_combo.setToolTip(
            "Video codec: H.265 offers better compression but slower encoding; H.264 is more compatible.\n"
            "The NVIDIA GPU encoders (nvenc) take the encoding off the CPU. They ignore the speed preset and\n"
            "use quality CQ = CRF + 8. Their files are much larger than x265's (~3.7x for 720p video upscaled\n"
            "to 1080p), so x265 stays the standard.")
        advanced_layout.addWidget(self.codec_combo, 0, 1)
        
        # Speed Preset option
        advanced_layout.addWidget(QLabel("Speed Preset:"), 1, 0)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems([
            "ultrafast", "superfast", "veryfast", "faster", 
            "fast", "medium", "slow", "slower", "veryslow"
        ])
        self.preset_combo.setCurrentText("ultrafast")
        self.preset_combo.setToolTip("Encoding speed: ultrafast = fastest encoding but larger files; slower = better compression but takes longer")
        advanced_layout.addWidget(self.preset_combo, 1, 1)
        
        # CRF Quality option
        advanced_layout.addWidget(QLabel("CRF Quality:"), 2, 0)
        self.crf_combo = QComboBox()
        self.crf_combo.addItems(["10 (Best)", "15 (High)", "20 (Good)", "25 (Medium)", "30 (Low)"])
        self.crf_combo.setCurrentText("20 (Good)")
        self.crf_combo.setToolTip("Lower values = better quality but larger file size. CRF 15 is near-lossless.")
        advanced_layout.addWidget(self.crf_combo, 2, 1)
        
        # Resolution option
        advanced_layout.addWidget(QLabel("Resolution:"), 3, 0)
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["1080p (1920x1080)", "720p (1280x720)"])
        self.resolution_combo.setCurrentText("1080p (1920x1080)")
        self.resolution_combo.setToolTip("Target output resolution")
        advanced_layout.addWidget(self.resolution_combo, 3, 1)
        
        group_layout.addWidget(self.advanced_frame, row, 0, 1, 2)
        row += 1
        
        # Output info
        info_label = QLabel("Videos saved to 'proc' subfolder in each input directory")
        info_label.setStyleSheet("color: #999999; font-style: italic; margin-top: 10px;")
        info_label.setWordWrap(True)
        group_layout.addWidget(info_label, row, 0, 1, 2)
        
        group.setLayout(group_layout)
        layout.addWidget(group)
    
    def _selected_input_globs(self):
        """Return the glob patterns for the chosen input file types."""
        idx = self.input_types_combo.currentIndex()
        if 0 <= idx < len(INPUT_TYPE_PRESETS):
            return list(INPUT_TYPE_PRESETS[idx][1])
        return list(DEFAULT_VIDEO_GLOBS)

    def _on_subtitles_toggle(self):
        """Enable/disable the style button with the subtitles checkbox."""
        self.subtitle_style_btn.setEnabled(self.subtitles_check.isChecked())

    def _update_filename_preview(self):
        """Live-update the example output filename from the current options."""
        # Use the first selected video as the example, else a representative name.
        example = None
        if self.selected_videos:
            example = os.path.basename(self.selected_videos[0])
        elif self.selected_dirs:
            for ext in self._selected_input_globs():
                hits = glob.glob(os.path.join(self.selected_dirs[0], ext))
                if hits:
                    example = os.path.basename(hits[0])
                    break
        if not example:
            example = "CAM1 2018-07-17 19 49 37 025.avi"

        out_name = make_output_filename(
            example,
            self.format_combo.currentText(),
            replace_whitespace=self.replace_whitespace_check.isChecked(),
            prefix=self.prefix_edit.text(),
            suffix=self.suffix_edit.text(),
        )
        self.filename_preview_label.setText(f"Example:  {example}  →  proc/{out_name}")

    def _open_subtitle_style_dialog(self):
        """Open the subtitle styling dialog and store the result."""
        dlg = SubtitleStyleDialog(self, self.subtitle_style)
        if dlg.exec_() == QDialog.Accepted:
            self.subtitle_style = dlg.get_style()

    def toggle_advanced_options(self):
        """Toggle visibility of advanced options"""
        is_visible = self.advanced_frame.isVisible()
        self.advanced_frame.setVisible(not is_visible)
        
        if is_visible:
            self.advanced_btn.setText("Show Advanced Options ▼")
        else:
            self.advanced_btn.setText("Hide Advanced Options ▲")
    
    def create_control_buttons(self, layout):
        """Create control buttons section"""
        button_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("Start Processing")
        self.start_btn.clicked.connect(self.start_processing)
        self.start_btn.setEnabled(False)
        button_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("Stop Processing")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)
        
        button_layout.addStretch()
        
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        button_layout.addWidget(close_btn)
        
        layout.addLayout(button_layout)
    
    def create_progress_section(self, layout):
        """Create progress section"""
        group = QGroupBox("Progress")
        group_layout = QVBoxLayout()
        
        # File progress
        self.file_progress_label = QLabel("Ready to start...")
        group_layout.addWidget(self.file_progress_label)

        self.results_label = QLabel("")
        self.results_label.setStyleSheet("color: #999999;")
        self.results_label.setVisible(False)
        group_layout.addWidget(self.results_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        group_layout.addWidget(self.progress_bar)
        
        # FFmpeg output log (shown above the status log)
        ffmpeg_label = QLabel("FFmpeg Output:")
        ffmpeg_label.setStyleSheet("font-weight: bold; margin-top: 10px; color: #cccccc;")
        group_layout.addWidget(ffmpeg_label)

        self.ffmpeg_log = QTextEdit()
        self.ffmpeg_log.setMaximumHeight(150)
        self.ffmpeg_log.setReadOnly(True)
        self.ffmpeg_log.setStyleSheet("background-color: #1e1e1e; border: 1px solid #3f3f3f; color: #cccccc; font-family: 'Courier New', monospace; font-size: 9px;")
        group_layout.addWidget(self.ffmpeg_log)

        # Status log
        status_label = QLabel("Status Log:")
        status_label.setStyleSheet("font-weight: bold; margin-top: 10px; color: #cccccc;")
        group_layout.addWidget(status_label)

        self.status_log = QTextEdit()
        self.status_log.setMaximumHeight(100)
        self.status_log.setReadOnly(True)
        self.status_log.setStyleSheet("background-color: #1e1e1e; border: 1px solid #3f3f3f; color: #cccccc;")
        group_layout.addWidget(self.status_log)

        # Copy status log to clipboard
        self.copy_log_btn = QPushButton("Copy Status Log to Clipboard")
        self.copy_log_btn.clicked.connect(self.copy_status_log)
        group_layout.addWidget(self.copy_log_btn)

        group.setLayout(group_layout)
        layout.addWidget(group)
    
    def add_directory(self):
        """Add a directory to the processing list"""
        directory = QFileDialog.getExistingDirectory(
            self, 
            "Select Directory with Video Files",
            "", 
            QFileDialog.ShowDirsOnly
        )
        
        if directory and directory not in self.selected_dirs:
            self.selected_dirs.append(directory)
            self.update_directory_display()
            self.start_btn.setEnabled(len(self.selected_dirs) > 0 or len(self.selected_videos) > 0)
    
    def add_videos(self):
        """Add individual video files to the processing list"""
        video_files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Video Files",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm);;All Files (*.*)"
        )
        
        if video_files:
            # Only add videos that aren't already in the list
            for video_file in video_files:
                if video_file not in self.selected_videos:
                    self.selected_videos.append(video_file)
            self.update_directory_display()
            self.start_btn.setEnabled(len(self.selected_dirs) > 0 or len(self.selected_videos) > 0)
    
    def clear_directories(self):
        """Clear all selected directories and videos"""
        self.selected_dirs.clear()
        self.selected_videos.clear()
        self.update_directory_display()
        self.start_btn.setEnabled(False)
    
    def update_directory_display(self):
        """Update the directory list display"""
        if not self.selected_dirs and not self.selected_videos:
            self.dir_list_label.setText("No directories or videos selected")
        else:
            display_items = []
            if self.selected_dirs:
                display_items.append(f"Directories ({len(self.selected_dirs)}):")
                display_items.extend([f"  • {d}" for d in self.selected_dirs])
            if self.selected_videos:
                display_items.append(f"\\nVideos ({len(self.selected_videos)}):")
                display_items.extend([f"  • {v}" for v in self.selected_videos])
            self.dir_list_label.setText("\\n".join(display_items))
        # Refresh the filename preview to reflect the current selection.
        if hasattr(self, "filename_preview_label"):
            self._update_filename_preview()
    
    def _scan_subtitle_matches(self):
        """Count how many selected videos have a matching .smi file.

        Returns (with_smi, total_videos).
        """
        video_extensions = self._selected_input_globs()
        videos = []
        for input_dir in self.selected_dirs:
            for ext in video_extensions:
                videos.extend(glob.glob(os.path.join(input_dir, ext)))
        videos.extend(self.selected_videos)

        with_smi = sum(1 for v in videos if find_subtitle_file(v) is not None)
        return with_smi, len(videos)

    def _find_output_collisions(self, output_format, replace_whitespace,
                                prefix, suffix):
        """Return {output_path: [source_files]} for outputs that ≥2 inputs share.

        Two inputs collide only when they resolve to the same file in the same
        proc/ folder (e.g. 'clip.avi' and 'clip.mov' both -> 'clip.mp4').
        """
        video_extensions = self._selected_input_globs()
        # normcase_key -> {"out": real_output_path, "srcs": [sources]}
        groups = {}

        def register(src, proc_dir):
            real_out = os.path.join(
                proc_dir,
                make_output_filename(src, output_format, replace_whitespace,
                                     prefix, suffix))
            key = os.path.normcase(os.path.normpath(real_out))
            g = groups.setdefault(key, {"out": real_out, "srcs": []})
            g["srcs"].append(src)

        for input_dir in self.selected_dirs:
            proc_dir = os.path.join(input_dir, "proc")
            for ext in video_extensions:
                for vf in glob.glob(os.path.join(input_dir, ext)):
                    register(vf, proc_dir)
        for video_file in self.selected_videos:
            register(video_file, os.path.join(os.path.dirname(video_file), "proc"))

        # Preserve the real (non-normcased) output name for display.
        return {g["out"]: g["srcs"] for g in groups.values() if len(g["srcs"]) > 1}

    def start_processing(self):
        """Start video processing"""
        if not self.selected_dirs and not self.selected_videos:
            QMessageBox.warning(self, "Warning", "Please select at least one directory or video file.")
            return
        
        # Get user settings
        frame_rate = self.frame_rate_spin.value()
        grayscale = self.grayscale_check.isChecked()
        # apply_clahe = self.clahe_check.isChecked()  # COMMENTED OUT - contrast enhancement disabled
        apply_clahe = False  # Set to False since feature is disabled
        remove_audio = self.remove_audio_check.isChecked()
        output_format = self.format_combo.currentText()
        
        # Get codec (extract first word from selection)
        codec_text = self.codec_combo.currentText()
        codec = codec_text.split()[0]  # Extract "libx265" or "libx264"
        
        # Get speed preset
        preset = self.preset_combo.currentText()
        
        # Get CRF quality value (extract number from selection)
        crf_text = self.crf_combo.currentText()
        crf_quality = int(crf_text.split()[0])  # Extract number from "15 (High)"
        
        # Get resolution (extract value from selection)
        resolution_text = self.resolution_combo.currentText()
        resolution = resolution_text.split()[0]  # Extract "1080p" or "720p"

        replace_whitespace = self.replace_whitespace_check.isChecked()
        filename_prefix = self.prefix_edit.text()
        filename_suffix = self.suffix_edit.text()
        input_extensions = self._selected_input_globs()

        # --- Guard: warn if multiple inputs map to the same output file ---
        collisions = self._find_output_collisions(
            output_format, replace_whitespace, filename_prefix, filename_suffix)
        if collisions:
            lines = []
            for out, srcs in list(collisions.items())[:5]:
                names = ", ".join(os.path.basename(s) for s in srcs)
                lines.append(f"  • {os.path.basename(out)}  ⟵  {names}")
            more = "" if len(collisions) <= 5 else f"\n  … and {len(collisions) - 5} more."
            resp = QMessageBox.warning(
                self, "Output Filename Collision",
                f"{len(collisions)} output filename(s) would be produced by more "
                f"than one source video. Each group writes to the same file in "
                f"proc/, so only the last one processed would survive:\n\n"
                + "\n".join(lines) + more +
                "\n\nProcess anyway (files will overwrite each other)?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if resp == QMessageBox.No:
                return

        # --- Subtitle burn-in detection / confirmation ---
        burn_subtitles = self.subtitles_check.isChecked()
        with_smi, total_scanned = self._scan_subtitle_matches()

        if not burn_subtitles and with_smi > 0:
            # Auto-detect: offer to turn it on since matching .smi files exist.
            resp = QMessageBox.question(
                self, "Subtitle Files Detected",
                f"{with_smi} of {total_scanned} videos have a matching .smi "
                f"subtitle file.\n\nBurn these timestamps into the processed "
                f"videos?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if resp == QMessageBox.Yes:
                burn_subtitles = True
                self.subtitles_check.setChecked(True)

        if burn_subtitles:
            if with_smi == 0:
                resp = QMessageBox.warning(
                    self, "No Subtitle Files Found",
                    "Timestamp burn-in is enabled, but no matching .smi files "
                    "were found next to your videos.\n\nProcess anyway (without "
                    "timestamps)?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if resp == QMessageBox.No:
                    return
            elif with_smi < total_scanned:
                resp = QMessageBox.question(
                    self, "Some Videos Missing Subtitles",
                    f"{with_smi} of {total_scanned} videos have a matching .smi "
                    f"file. The remaining {total_scanned - with_smi} will be "
                    f"processed without burned-in timestamps.\n\nContinue?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
                if resp == QMessageBox.No:
                    return

        # --- Detect already-processed videos ---
        skip_already_processed = False
        video_extensions_check = self._selected_input_globs()

        already_processed_count = 0
        total_video_count = 0

        for input_dir in self.selected_dirs:
            proc_dir = os.path.join(input_dir, "proc")
            for ext in video_extensions_check:
                video_files = glob.glob(os.path.join(input_dir, ext))
                for vf in video_files:
                    total_video_count += 1
                    expected_output = os.path.join(
                        proc_dir,
                        make_output_filename(
                            vf, output_format, replace_whitespace,
                            filename_prefix, filename_suffix)
                    )
                    if os.path.exists(expected_output) and os.path.getsize(expected_output) > 0:
                        already_processed_count += 1

        for video_file in self.selected_videos:
            total_video_count += 1
            video_dir = os.path.dirname(video_file)
            proc_dir = os.path.join(video_dir, "proc")
            expected_output = os.path.join(
                proc_dir,
                make_output_filename(
                    video_file, output_format, replace_whitespace,
                    filename_prefix, filename_suffix)
            )
            if os.path.exists(expected_output) and os.path.getsize(expected_output) > 0:
                already_processed_count += 1

        if already_processed_count > 0 and getattr(self, '_auto_skip_existing', False):
            # --skip-existing: an unattended launch answers "Skip Already
            # Processed" itself instead of waiting on the dialog.
            skip_already_processed = True
            self.log_message(
                f"Skipping videos already processed ({already_processed_count} of "
                f"{total_video_count} have output in proc/) -- --skip-existing")
        elif already_processed_count > 0:
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("Already Processed Videos Detected")
            msg_box.setText(
                f"{already_processed_count} of {total_video_count} videos have already "
                f"been processed (output files found in proc/)."
            )
            msg_box.setInformativeText(
                "Would you like to skip these videos or reprocess all?"
            )
            skip_btn = msg_box.addButton("Skip Already Processed", QMessageBox.AcceptRole)
            reprocess_btn = msg_box.addButton("Reprocess All", QMessageBox.RejectRole)
            cancel_btn = msg_box.addButton("Cancel", QMessageBox.DestructiveRole)
            msg_box.setDefaultButton(skip_btn)
            msg_box.exec_()

            clicked = msg_box.clickedButton()
            if clicked == cancel_btn:
                return
            elif clicked == skip_btn:
                skip_already_processed = True
            # else: reprocess_btn clicked, skip_already_processed stays False

        # Disable controls
        self._user_stopped = False
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.add_dir_btn.setEnabled(False)
        self.add_videos_btn.setEnabled(False)
        self.clear_dirs_btn.setEnabled(False)
        
        # Show progress bar and reset results
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.results_label.setText("")
        self.results_label.setVisible(False)

        # Clear logs
        self.status_log.clear()
        self.ffmpeg_log.clear()
        self.log_message("Starting video preprocessing...")
        self.log_message(f"Settings: {frame_rate} fps, {resolution}, {codec}, Preset: {preset}, CRF: {crf_quality}, Format: {output_format}")
        self.log_message(f"Input types: {self.input_types_combo.currentText()}")
        self.log_message(f"Options: Grayscale: {grayscale}, Remove Audio: {remove_audio}, Contrast: {apply_clahe}, Remove Whitespace: {replace_whitespace}, Keep damaged videos at real length: {self.recover_check.isChecked()}, Copy videos that need no re-encoding: {self.stream_copy_check.isChecked()}")
        if filename_prefix or filename_suffix:
            self.log_message(
                f"Filename: prefix='{filename_prefix}', suffix='{filename_suffix}'")
        if burn_subtitles:
            s = self.subtitle_style
            pos = next((lbl for lbl, a in SUBTITLE_POSITIONS if a == s["alignment"]), "?")
            self.log_message(
                f"Subtitles: burning .smi timestamps ({with_smi} matched) — "
                f"size {s['font_size']}, {pos}, "
                f"box {'on' if s['box'] else 'off'}")

        # Start worker thread
        self.worker = VideoProcessorWorker(
            self.selected_dirs,
            self.selected_videos,
            frame_rate,
            grayscale,
            apply_clahe,
            remove_audio,
            output_format,
            crf_quality,
            resolution,
            codec,
            preset,
            self.instance_id,
            skip_already_processed=skip_already_processed,
            burn_subtitles=burn_subtitles,
            subtitle_style=dict(self.subtitle_style),
            replace_whitespace=replace_whitespace,
            filename_prefix=filename_prefix,
            filename_suffix=filename_suffix,
            input_extensions=input_extensions,
            shard=getattr(self, '_shard', None),
            recover_damaged=self.recover_check.isChecked(),
            stream_copy=self.stream_copy_check.isChecked(),
        )
        self.worker.progress_update.connect(self.log_message)
        self.worker.file_progress.connect(self.update_file_progress)
        self.worker.results_update.connect(self.update_results)
        self.worker.ffmpeg_output.connect(self.log_ffmpeg_output)
        self.worker.finished.connect(self.processing_finished)
        self.worker.start()
    
    def stop_processing(self):
        """Stop video processing"""
        if self.worker:
            self._user_stopped = True
            self.worker.stop()
            self.log_message("Stopping processing...")

    def _collect_output_folders(self):
        """Return (proc_dirs, failed_dirs) that exist for the current inputs."""
        base_dirs = list(self.selected_dirs)
        base_dirs += [os.path.dirname(v) for v in self.selected_videos]
        # De-duplicate while preserving order.
        seen, bases = set(), []
        for d in base_dirs:
            key = os.path.normcase(os.path.normpath(d))
            if key not in seen:
                seen.add(key)
                bases.append(d)

        proc_dirs, failed_dirs = [], []
        for d in bases:
            p = os.path.join(d, "proc")
            if os.path.isdir(p):
                proc_dirs.append(p)
            f = os.path.join(d, "proc_failed_copies")
            if os.path.isdir(f):
                failed_dirs.append(f)
        return proc_dirs, failed_dirs

    @staticmethod
    def _count_videos_in(dirs):
        """Count video files across the given directories."""
        exts = ["*.avi", "*.mp4", "*.mov", "*.mkv",
                "*.webm", "*.flv", "*.wmv", "*.m4v"]
        n = 0
        for d in dirs:
            for e in exts:
                n += len(glob.glob(os.path.join(d, e)))
        return n

    def _prompt_cleanup_folders(self):
        """After a user stop, offer to delete the proc / proc_failed_copies folders."""
        proc_dirs, failed_dirs = self._collect_output_folders()
        if not proc_dirs and not failed_dirs:
            return

        proc_count = self._count_videos_in(proc_dirs)
        failed_count = self._count_videos_in(failed_dirs)

        dlg = QDialog(self)
        dlg.setWindowTitle("Clean Up Output Folders")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            "Processing was stopped. Would you like to delete any of the "
            "output folders below?\n(Both are kept by default.)"))

        proc_cb = failed_cb = None
        if proc_dirs:
            folder_word = "folder" if len(proc_dirs) == 1 else "folders"
            proc_cb = QCheckBox(
                f"Delete 'proc' {folder_word} "
                f"({len(proc_dirs)} {folder_word}, {proc_count} processed video(s))")
            proc_cb.setChecked(False)
            lay.addWidget(proc_cb)
        if failed_dirs:
            folder_word = "folder" if len(failed_dirs) == 1 else "folders"
            failed_cb = QCheckBox(
                f"Delete 'proc_failed_copies' {folder_word} "
                f"({len(failed_dirs)} {folder_word}, {failed_count} copy/copies)")
            failed_cb.setChecked(False)
            lay.addWidget(failed_cb)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Apply")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)

        if dlg.exec_() != QDialog.Accepted:
            return

        to_delete = []
        if proc_cb is not None and proc_cb.isChecked():
            to_delete += proc_dirs
        if failed_cb is not None and failed_cb.isChecked():
            to_delete += failed_dirs

        for d in to_delete:
            try:
                shutil.rmtree(d)
                self.log_message(f"🗑️ Deleted {d}")
            except Exception as e:
                self.log_message(f"⚠️ Could not delete {d}: {e}")
    
    def update_file_progress(self, current, total):
        """Update file progress"""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.file_progress_label.setText(f"Processing file {current} of {total}")

    def update_results(self, completed, failed, skipped):
        """Update running tally of completed/failed/skipped videos"""
        parts = []
        if completed > 0:
            parts.append(f"✅ {completed} completed")
        if failed > 0:
            parts.append(f"❌ {failed} failed")
        if skipped > 0:
            parts.append(f"⏭ {skipped} skipped")
        self.results_label.setText("  |  ".join(parts))
        self.results_label.setVisible(True)
    
    def log_message(self, message):
        """Add message to status log"""
        self.status_log.append(message)
        # Auto-scroll to bottom
        cursor = self.status_log.textCursor()
        cursor.movePosition(cursor.End)
        self.status_log.setTextCursor(cursor)
    
    def copy_status_log(self):
        """Copy the entire status log to the system clipboard"""
        text = self.status_log.toPlainText()
        QApplication.clipboard().setText(text)
        # Brief visual confirmation on the button itself
        original = "Copy Status Log to Clipboard"
        self.copy_log_btn.setText("✅ Copied!")
        QTimer.singleShot(1500, lambda: self.copy_log_btn.setText(original))

    def log_ffmpeg_output(self, output_line):
        """Add FFmpeg output to the FFmpeg log"""
        self.ffmpeg_log.append(output_line)
        # Auto-scroll to bottom
        cursor = self.ffmpeg_log.textCursor()
        cursor.movePosition(cursor.End)
        self.ffmpeg_log.setTextCursor(cursor)
    
    def processing_finished(self, success, message):
        """Handle processing completion"""
        # Re-enable controls
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.add_dir_btn.setEnabled(True)
        self.add_videos_btn.setEnabled(True)
        self.clear_dirs_btn.setEnabled(True)
        
        # Hide progress bar
        self.progress_bar.setVisible(False)
        self.file_progress_label.setText("Ready")
        
        # Log final message
        self.log_message(f"\\n{'✅' if success else '❌'} {message}")

        user_stopped = getattr(self, "_user_stopped", False)
        clean = success and "failed" not in message.lower()

        # Started with --quit-when-done: a clean run closes the window instead
        # of waiting on a dialog; failures and stops stay up to be read.
        if clean and not user_stopped and getattr(self, "_quit_when_done", False):
            self.worker = None
            QTimer.singleShot(1500, self.close)
            return

        # Show completion dialog
        if user_stopped:
            QMessageBox.information(self, "Stopped", message)
        elif success and "failed" not in message.lower():
            QMessageBox.information(self, "Complete", message)
        elif success and "failed" in message.lower():
            QMessageBox.warning(self, "Completed with Failures", message)
        else:
            QMessageBox.critical(self, "Error", message)

        # On a user-initiated stop, offer to clean up the output folders.
        if user_stopped:
            self._prompt_cleanup_folders()
        self._user_stopped = False

        self.worker = None
    
    def closeEvent(self, event):
        """Handle window close event"""
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, 
                "Confirm Close", 
                "Video processing is still running. Do you want to stop it and close?",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.worker.stop()
                self.worker.wait()  # Wait for thread to finish
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


def _launch_parser():
    """``--input-dir DIR`` (repeatable) preselects folders; ``--start`` then
    runs them with the window's default settings, exactly as pressing Start
    would -- so a dictated or queued run still shows its progress on screen."""
    import argparse
    p = argparse.ArgumentParser(prog="video-preprocessing",
                                description="FNT Video PreProcessing.")
    p.add_argument("--input-dir", action="append", default=[], metavar="DIR",
                   help="Folder of videos to process (repeatable).")
    p.add_argument("--start", action="store_true",
                   help="Start processing the --input-dir folders at once, "
                        "with the default settings.")
    p.add_argument("--codec", default=None, metavar="CODEC",
                   help="Video codec to select: libx265, libx264, hevc_nvenc or "
                        "h264_nvenc (the last two encode on an NVIDIA GPU).")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip videos that already have an output in proc/ without "
                        "asking (to resume an unattended run).")
    p.add_argument("--shard", default=None, metavar="K/N",
                   help="Process only part K of N of the files (split by file name), "
                        "so N windows started with 1/N .. N/N encode one folder in "
                        "parallel without taking the same file.")
    p.add_argument("--no-stream-copy", action="store_true",
                   help="Re-encode every video, also those that could be copied as they are.")
    p.add_argument("--quit-when-done", action="store_true",
                   help="Close the window when the run ends with no failures "
                        "(a failed or stopped run stays up).")
    return p


def apply_launch_args(window, args) -> None:
    """Preselect ``args.input_dir`` in ``window``, the ``args.codec`` and the
    ``args.shard``; start if ``args.start``."""
    if getattr(args, 'shard', None):
        try:
            window._shard = parse_shard(args.shard)
        except ValueError as e:
            raise SystemExit(f"--shard: {e}")
        window.setWindowTitle(f"{window.windowTitle()} (shard {args.shard})")
    if getattr(args, 'codec', None):
        items = [window.codec_combo.itemText(i) for i in range(window.codec_combo.count())]
        match = [t for t in items if t.split()[0] == args.codec]
        if not match:
            raise SystemExit(f"--codec {args.codec}: not one of "
                             + ", ".join(t.split()[0] for t in items))
        window.codec_combo.setCurrentText(match[0])
    window._auto_skip_existing = bool(getattr(args, 'skip_existing', False))
    window._quit_when_done = bool(getattr(args, 'quit_when_done', False))
    if getattr(args, 'no_stream_copy', False):
        window.stream_copy_check.setChecked(False)
    for d in args.input_dir:
        d = os.path.abspath(d)
        if os.path.isdir(d) and d not in window.selected_dirs:
            window.selected_dirs.append(d)
    if window.selected_dirs:
        window.update_directory_display()
        window.start_btn.setEnabled(True)
        if args.start:
            QTimer.singleShot(500, window.start_processing)


def main(argv=None):
    """Main entry point"""
    if not PYQT_AVAILABLE:
        print("PyQt5 is required for this tool. Please install it with: pip install PyQt5")
        return

    args, qt_args = _launch_parser().parse_known_args(
        sys.argv[1:] if argv is None else argv)
    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName("Video Processing Tool")
    app.setApplicationVersion("1.0")

    window = VideoProcessingGUI()
    window.show()
    apply_launch_args(window, args)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()