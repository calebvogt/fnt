"""Small path helpers shared across FNT tools.

`is_network_path` exists in several tools already (video trim, video
preprocessing, SLEAP inference, UWB preprocessing). New code should import it
from here rather than adding a fifth copy.
"""

import ctypes
import errno
import os
import shutil

#: GetDriveTypeW's code for a network drive.
_DRIVE_REMOTE = 4


def is_network_path(path):
    """True if `path` lives on a network or mapped drive.

    Matters because FNT routinely reads from and writes to lab shares, and a
    share that stalls mid-operation is a real failure mode: the input side of
    the trim and preprocessing tools already stages files locally for exactly
    this reason.
    """
    if not path:
        return False
    text = str(path)
    if text.startswith("\\\\") or text.startswith("//"):
        return True                      # UNC path
    if os.name == "nt":
        drive = os.path.splitdrive(os.path.abspath(text))[0]
        if drive and drive.endswith(":"):
            try:
                return ctypes.windll.kernel32.GetDriveTypeW(
                    drive + "\\") == _DRIVE_REMOTE
            except Exception:
                return False
    return False


def same_file(a, b):
    """True if two paths name one file, however they are written (``/`` or
    ``\\``, case, relative)."""
    if os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b)):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:                      # one of them is not there
        return False


def partial_path(final):
    """The name an output has while it is being written, beside ``final``; the
    extension stays, as ffmpeg goes by it. `put_in_place` gives it its name."""
    stem, ext = os.path.splitext(final)
    return f"{stem}.partial{ext}"


def put_in_place(tmp, final):
    """Move a finished file to ``final``, replacing what is there. ``final`` is
    always the old file or the whole new one, also when it is on another drive
    and the copy breaks off."""
    try:
        os.replace(tmp, final)
        return
    except OSError as e:
        if e.errno != errno.EXDEV and getattr(e, "winerror", None) != 17:
            raise
    part = partial_path(final)
    try:
        shutil.copy2(tmp, part)
        os.replace(part, final)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise
    os.remove(tmp)
