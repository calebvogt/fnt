"""Everything FNT-AI can do, as tools for the model, and whether each call needs the user's OK.

    run_fnt       an FNT command (commands.py): read ones run at once, the rest ask first and run as a job
    fnt_help      a command's options, from the knowledge pack (nothing runs)
    search_docs   FNT's documentation, searched offline
    list_folder   what is in a folder (names, sizes); nothing is opened or changed
    job_status    a background job's state and the end of its log (or the recent jobs)
    stop_job      stop a job FNT-AI started (asks first)
    open_tool     open an FNT window (the launcher's tools)

decide(): read and open run; change asks. Nothing that deletes reaches this far (commands.classify refuses it).
"""
from __future__ import annotations

import fnmatch
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional

from fnt.assistant import commands, jobs

QUICK_S = 15            # a job that ends this soon is reported like a command that ran at once
MAX_LISTED = 200


def _fn(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
TOOLS = [
    _fn("run_fnt", "Run one FNT command on this computer and return what it prints (or, for a command that writes "
                   "or runs long, start it as a background job after the user's OK). Example: "
                   '{"command": "mad analyze --model \\"D:/MAD/model\\" --input \\"D:/recordings\\""}',
        {"command": {**_S, "description": "The FNT command, without `fnt`."}}, ["command"]),
    _fn("fnt_help", "The exact usage and options of an FNT command (e.g. \"mask-tracker track\"), or a command "
                    "line's subcommands (e.g. \"mad\"). Nothing is run.",
        {"command": {**_S, "description": "The command's name, e.g. \"mad analyze\"."}}, ["command"]),
    _fn("search_docs", "Search FNT's documentation (offline) for how to do something or what something means.",
        {"query": {**_S, "description": "A few key words, e.g. \"flat-field uneven lighting\"."}}, ["query"]),
    _fn("list_folder", "List what is in a folder: sub-folders and files with sizes (nothing is opened).",
        {"path": {**_S, "description": "The folder; default the working folder."},
         "pattern": {**_S, "description": "Only names matching this, e.g. *.wav"}}, []),
    _fn("job_status", "A background job's state and the end of its log; without a job id, the recent jobs.",
        {"job": {**_S, "description": "The job id (from when it started)."}}, []),
    _fn("stop_job", "Stop a background job FNT-AI started.", {"job": _S}, ["job"]),
    _fn("open_tool", "Open an FNT window, e.g. \"mask_tracker\" or \"uwb_preprocessing\".", {"name": _S}, ["name"]),
]
NAMES = [t["function"]["name"] for t in TOOLS]
COMMAND_NAMES = ("run_fnt", "run_command", "fnt")      # small models sometimes name the tool after the program


def decide(kind: str) -> str:
    """'run' or 'ask' for a call of this kind."""
    return "run" if kind in ("read", "open") else "ask"


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def list_folder(path: str, pattern: str = "") -> str:
    if not os.path.isdir(path):
        return f"(failed) No folder {path}."
    try:
        names = sorted(os.listdir(path), key=str.lower)
    except OSError as e:
        return f"(failed) {e}"
    if pattern:
        names = [n for n in names if fnmatch.fnmatch(n.lower(), pattern.lower())]
    dirs = [n for n in names if os.path.isdir(os.path.join(path, n))]
    files = [n for n in names if n not in dirs]
    lines = [f"{path}: {len(dirs)} folder(s), {len(files)} file(s)" + (f" matching {pattern}" if pattern else "")]
    lines += [f"  {d}/" for d in dirs[:MAX_LISTED]]
    for f in files[:max(0, MAX_LISTED - len(dirs))]:
        try:
            lines.append(f"  {f}  ({_size(os.path.getsize(os.path.join(path, f)))})")
        except OSError:
            lines.append(f"  {f}")
    if len(dirs) + len(files) > MAX_LISTED:
        lines.append(f"  ... and {len(dirs) + len(files) - MAX_LISTED} more")
    exts = {}
    for f in files:
        e = os.path.splitext(f)[1].lower() or "(none)"
        exts[e] = exts.get(e, 0) + 1
    if len(files) > 10:
        lines.append("  by type: " + ", ".join(f"{e} {n}" for e, n in sorted(exts.items(), key=lambda x: -x[1])))
    return "\n".join(lines)


def open_window(key: str, popen=subprocess.Popen) -> str:
    from fnt.tool_launcher import TOOL_REGISTRY
    spec = TOOL_REGISTRY.get(key) or next((s for s in TOOL_REGISTRY.values()
                                            if s.title.lower() == key.lower()), None)
    if spec is None:
        raise ValueError(f"No FNT window called {key!r}. Windows: {', '.join(TOOL_REGISTRY)}.")
    exe = sys.executable
    if os.name == "nt" and os.path.exists(os.path.join(os.path.dirname(exe), "pythonw.exe")):
        exe = os.path.join(os.path.dirname(exe), "pythonw.exe")
    args = [exe, "-m", "fnt.tool_host", spec.module, spec.attr, "--title", spec.title]
    if spec.post_show:
        args += ["--post-show", spec.post_show]
    kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    return f"Opened {spec.title}."


def as_command(name: str, args: Dict, specs: Dict) -> Optional[str]:
    """A small model often calls a command line as if it were a tool of its own: `mask_tracker` with
    {"command": "pack-session --project X"}, `fed preview` with {"file": "p.yaml"}, `avi-recovery` with
    {"--map-only": true}. The FNT command it meant, or None if `name` isn't an FNT command line."""
    words = name.replace("_", "-").split()
    if not words or words[0] not in specs:
        return None
    parts = list(words)
    rest = dict(args)
    cmd = str(rest.pop("command", "") or "").strip()
    if cmd:
        inner = commands.parse(cmd)
        if inner[:len(words)] == words:
            inner = inner[len(words):]
        parts += inner
    for k, v in rest.items():
        if v in (None, False, ""):
            continue
        flag = k if k.startswith("-") else None
        if flag is None:
            sub = parts[1] if len(parts) > 1 and "" not in specs[words[0]]["commands"] else ""
            cmd_spec = specs[words[0]]["commands"].get(sub, {})
            dests = {o["dest"]: o["flags"][-1] for o in cmd_spec.get("options", [])}
            positional = {p["dest"] for p in cmd_spec.get("positionals", [])}
            key = k.replace("-", "_")
            if key in positional or k in ("path", "paths", "file", "folder", "input") and key not in dests:
                parts += [str(x) for x in (v if isinstance(v, list) else [v])]
                continue
            flag = dests.get(key, "--" + k.replace("_", "-"))
        parts.append(flag)
        if v is not True:
            parts += [str(x) for x in (v if isinstance(v, list) else [v])]
    return " ".join(f'"{p}"' if " " in p else p for p in parts)


class Call:
    """One tool request from the model, checked: its kind (read / open / change), a one-line label for the window
    and the log, and run(). ValueError (a sentence for the model) if it isn't something FNT-AI can do."""

    def __init__(self, raw: Dict, knowledge, folder: str):
        fn = raw.get("function", {})
        self.name = fn.get("name", "")
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"command": args}
        args = args if isinstance(args, dict) else {}
        if self.name not in NAMES and self.name not in COMMAND_NAMES:
            meant = as_command(self.name, args, knowledge.specs)
            if meant:                                     # a command line called as a tool: the command it meant
                self.name, args = "run_fnt", {"command": meant}
        self.args, self.knowledge, self.folder = args, knowledge, folder
        self.argv, self.note = None, ""
        if self.name in COMMAND_NAMES:
            command = str(self.args.get("command") or "").strip()
            if not command:
                raise ValueError("run_fnt needs a `command` argument.")
            self.argv = commands.parse(command)
            self.kind, self.note = commands.classify(self.argv, knowledge.specs)
            self.label = commands.render(self.argv)
        elif self.name == "fnt_help":
            self.kind, self.label = "read", f"help: {self.args.get('command', '')}"
        elif self.name == "search_docs":
            self.kind, self.label = "read", f"search the docs for \u201c{self.args.get('query', '')}\u201d"
        elif self.name == "list_folder":
            self.kind, self.label = "read", f"list {self.args.get('path') or folder}"
        elif self.name == "job_status":
            self.kind, self.label = "read", f"job status {self.args.get('job') or ''}".strip()
        elif self.name == "stop_job":
            self.kind, self.label = "change", f"stop job {self.args.get('job', '')}"
        elif self.name == "open_tool":
            self.kind, self.label = "open", f"open {self.args.get('name', '')}"
        else:
            raise ValueError(f"There is no tool called {self.name!r}. Tools: {', '.join(NAMES)}.")

    def run(self, should_stop=None, start_job=None) -> str:
        try:
            if self.argv is not None:
                if self.kind == "read":
                    return commands.run_now(self.argv, self.folder, should_stop=should_stop)
                if self.kind == "open":
                    meta = (start_job or jobs.start)(commands.command_line(self.argv), self.label, self.folder)
                    return f"Opened it (job {meta['id']})."
                meta = (start_job or jobs.start)(commands.command_line(self.argv), self.label, self.folder)
                meta = jobs.wait(meta, QUICK_S) if start_job is None else meta
                if meta.get("exit_code") is not None:
                    out = commands.trim(jobs.tail(meta, commands.MAX_OUTPUT))
                    return (f"(failed, exit code {meta['exit_code']})\n" if meta["exit_code"] else "") + out
                return (f"Started job {meta['id']} in the background: {self.label}\nIts log: {meta['log']}\n"
                        f"It keeps running if this chat closes; job_status \"{meta['id']}\" shows how it is going.")
            if self.name == "fnt_help":
                return self.knowledge.command_help(str(self.args.get("command", "")))
            if self.name == "search_docs":
                return self.knowledge.search_text(str(self.args.get("query", "")))
            if self.name == "list_folder":
                path = str(self.args.get("path") or self.folder)
                if not os.path.isabs(path):
                    path = os.path.join(self.folder, path)
                return list_folder(path, str(self.args.get("pattern") or ""))
            if self.name == "job_status":
                return jobs.describe(str(self.args.get("job") or "") or None)
            if self.name == "stop_job":
                return jobs.stop(str(self.args.get("job", "")))
            if self.name == "open_tool":
                return open_window(str(self.args.get("name", "")))
        except (ValueError, OSError, TypeError, RuntimeError) as e:
            return f"(failed) {e}"
        except Exception as e:  # noqa: BLE001 — the model reads it and carries on
            return f"(failed) {e.__class__.__name__}: {e}"
        return "(failed) nothing to do"
