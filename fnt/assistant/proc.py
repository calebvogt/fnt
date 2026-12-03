"""Running a program for FNT-AI so it can be stopped: the Stop button, a request's time limit or the window closing
ends the program and everything it started (ffmpeg under a video command, say), not just the first process.

The program gets a process group of its own (a new session on the Mac, a new process group on Windows), and
stopping it ends the whole group.
"""

import os
import signal
import subprocess
import time

POLL_S = 0.2


class Stopped(Exception):
    """The program was ended early: the reason is the message."""


def _kill(p):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run(args, cwd=None, timeout=300, env=None, should_stop=None, preexec_fn=None):
    """subprocess.run-like: (returncode, stdout, stderr) as a CompletedProcess. subprocess.TimeoutExpired after
    `timeout` seconds; Stopped when should_stop() turns true. Either way the program and its children are ended."""
    kw = dict(cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
              errors="replace")
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    else:
        kw["start_new_session"] = True
        if preexec_fn is not None:
            kw["preexec_fn"] = preexec_fn
    p = subprocess.Popen(args, **kw)
    end = time.monotonic() + timeout
    while True:
        try:
            out, err = p.communicate(timeout=POLL_S)
            return subprocess.CompletedProcess(args, p.returncode, out, err)
        except subprocess.TimeoutExpired:
            pass
        if should_stop is not None and should_stop():
            _kill(p)
            p.communicate()
            raise Stopped("stopped")
        if time.monotonic() > end:
            _kill(p)
            p.communicate()
            raise subprocess.TimeoutExpired(args, timeout)
