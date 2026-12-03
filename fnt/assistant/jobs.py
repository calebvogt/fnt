"""Commands that write or run long, run in the background as jobs: FNT-AI starts one (after the user's OK), says
so, and reads its log when asked. A job keeps going when the chat (or FNT) is closed.

Each job is a folder-less pair in ~/.fnt/assistant/jobs/: <id>.json (the command, folder, start, pid, and when
it ends its exit code) and <id>.log (everything it printed). The job runs under a small runner
(`python -m fnt.assistant.jobs RUN <id>.json`) that writes the exit code when the command ends.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

from fnt.assistant import JOBS


def _meta_path(job_id: str) -> str:
    return os.path.join(JOBS, f"{job_id}.json")


def _write(meta: Dict) -> None:
    path = meta.get("meta") or _meta_path(meta["id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, path)


def read(job_id: str, path: Optional[str] = None) -> Optional[Dict]:
    try:
        with open(path or _meta_path(job_id), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def start(argv: List[str], label: str, folder: Optional[str] = None, popen=subprocess.Popen) -> Dict:
    """Start the command (argv: the process to run) as a job; returns its record."""
    os.makedirs(JOBS, exist_ok=True)
    job_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    n = 1
    while os.path.exists(_meta_path(job_id)):
        n += 1
        job_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{n}"
    meta = {"id": job_id, "command": label, "argv": list(argv), "folder": folder or os.path.expanduser("~"),
            "started": datetime.now().isoformat(timespec="seconds"), "log": os.path.join(JOBS, f"{job_id}.log"),
            "pid": None, "exit_code": None, "ended": None, "meta": _meta_path(job_id)}
    _write(meta)
    kw = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    runner = ([sys.executable, "assistant", "_job", "RUN", _meta_path(job_id)] if getattr(sys, "frozen", False)
              else [sys.executable, "-m", "fnt.assistant.jobs", "RUN", _meta_path(job_id)])
    p = popen(runner, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    meta["runner_pid"] = p.pid
    _write(meta)
    return meta


def _alive(pid) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"], capture_output=True, text=True).stdout
        return str(int(pid)) in out
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def state(meta: Dict) -> str:
    if meta.get("exit_code") is not None:
        return "finished" if meta["exit_code"] == 0 else f"failed (exit code {meta['exit_code']})"
    if meta.get("stopped"):
        return "stopped"
    return "running" if _alive(meta.get("pid") or meta.get("runner_pid")) else "ended without reporting"


def tail(meta: Dict, chars: int = 2500) -> str:
    try:
        with open(meta["log"], "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - chars))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    # progress bars rewrite one line with \r: keep what the line says last
    lines = [ln.split("\r")[-1] for ln in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(lines).strip()


def all_jobs() -> List[Dict]:
    if not os.path.isdir(JOBS):
        return []
    found = [read(f[:-5]) for f in os.listdir(JOBS) if f.endswith(".json")]
    return sorted((m for m in found if m), key=lambda m: m["id"], reverse=True)


def describe(job_id: Optional[str] = None, recent: int = 8) -> str:
    """One job's state and the end of its log, or (no id) the recent jobs."""
    if job_id:
        meta = read(job_id)
        if meta is None:
            return f"(failed) No job {job_id}. Recent: " + ", ".join(m["id"] for m in all_jobs()[:recent])
        return (f"Job {meta['id']}: {state(meta)}\n{meta['command']}\nstarted {meta['started']}"
                + (f", ended {meta['ended']}" if meta.get("ended") else "") + f"\nlog: {meta['log']}\n\n"
                + (tail(meta) or "(nothing printed yet)"))
    jobs = all_jobs()[:recent]
    if not jobs:
        return "No jobs yet."
    return "\n".join(f"{m['id']}  {state(m):24s}  {m['command']}" for m in jobs)


def stop(job_id: str) -> str:
    meta = read(job_id)
    if meta is None:
        return f"(failed) No job {job_id}."
    if state(meta) != "running":
        return f"Job {job_id} is not running ({state(meta)})."
    pid = meta.get("pid") or meta.get("runner_pid")
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:
        import signal
        try:
            os.killpg(int(pid), signal.SIGTERM)
        except OSError:
            pass
    meta["stopped"] = True
    meta["ended"] = datetime.now().isoformat(timespec="seconds")
    _write(meta)
    return f"Stopped job {job_id}."


def wait(meta: Dict, seconds: float) -> Dict:
    """The job's record once it ends, or after `seconds` (whichever comes first)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        m = read(meta["id"], meta.get("meta")) or meta
        if m.get("exit_code") is not None:
            return m
        time.sleep(0.25)
    return read(meta["id"], meta.get("meta")) or meta


def _run(meta_path: str) -> int:
    """The runner: start the command with its output in the log, note its pid, wait, note the exit code."""
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NO_WINDOW}
    with open(meta["log"], "ab") as log:
        log.write(f"$ {meta['command']}\n(in {meta['folder']})\n\n".encode("utf-8"))
        log.flush()
        try:
            p = subprocess.Popen(meta["argv"], cwd=meta["folder"] if os.path.isdir(meta["folder"]) else None,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **kw)
        except OSError as e:
            log.write(f"could not start: {e}\n".encode("utf-8"))
            code = 127
        else:
            m = read(meta["id"], meta_path) or meta
            m["pid"] = p.pid
            _write(m)
            code = p.wait()
    m = read(meta["id"], meta_path) or meta
    m["exit_code"], m["ended"] = code, datetime.now().isoformat(timespec="seconds")
    _write(m)
    return code


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "RUN":
        sys.exit(_run(sys.argv[2]))
    print(describe(sys.argv[1] if len(sys.argv) > 1 else None))
