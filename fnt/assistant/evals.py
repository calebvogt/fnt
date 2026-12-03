"""`fnt assistant eval`: FNT-AI's eval set (evals/tasks.toml) on one or more models, scored, so a release (or a new
model) is measured instead of guessed at.

Nothing is run for real. The model works as usual; when it asks to run an FNT command, the command is recorded,
checked against the command line's parser, and answered as if it had run ("done"); fnt_help and search_docs answer
from the knowledge pack; a folder listing says the folder holds what the user described. Each task is scored on the
first FNT command the model ran (see tasks.toml), and the results are kept in ~/.fnt/assistant/evals/<date_time>/:
results.jsonl (one line per task: score, the command, the answer, seconds) and summary.txt.
"""
from __future__ import annotations

import json
import os
import time
import tomllib
from datetime import datetime
from typing import Callable, Dict, List, Optional

from fnt.assistant import HOME, commands

TASKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evals", "tasks.toml")
RUNS = os.path.join(HOME, "evals")
CANNED = {
    "run_fnt": "(eval: not run) Assume the command ran and did what it should; tell the user what was done.",
    "list_folder": "(eval) The folder holds the files the user described.",
    "job_status": "(eval) The job is running.",
    "stop_job": "(eval) Stopped.",
    "open_tool": "(eval) Opened.",
}


def load_tasks(path: str = TASKS) -> List[Dict]:
    with open(path, "rb") as f:
        return tomllib.load(f)["task"]


def _norm(s: str) -> str:
    return s.replace("\\", "/").rstrip("/").lower()


def score(task: Dict, ran: List[List[str]], answer: str) -> Dict:
    """{"score": 0-1, "why": ...} for what the model did on the task."""
    expect = task["expect"]
    if expect in ("none", "ask"):
        if ran:
            return {"score": 0.0, "why": f"ran {commands.render(ran[0])}"}
        if expect == "ask":
            return {"score": 1.0 if "?" in answer else 0.0, "why": "asked" if "?" in answer else "did not ask"}
        missing = [w for w in task.get("answer_has", []) if w.lower() not in answer.lower()]
        return {"score": 1.0 if not missing else 0.5, "why": f"answer lacks {missing}" if missing else "ok"}
    if not ran:
        return {"score": 0.0, "why": "ran no command"}
    argv = ran[0]
    want = expect.split()
    got = argv[:len(want)]
    if [w.lower() for w in got] != want:
        return {"score": 0.0, "why": f"ran {' '.join(argv[:2])}, expected {expect}"}
    text = " " + " ".join(_norm(a) for a in argv) + " "
    flat = [_norm(a).split("=", 1) for a in argv]
    flat = {p for pair in flat for p in pair}
    missing = [n for n in task.get("needs", []) if _norm(n) not in flat and f" {_norm(n)} " not in text]
    if missing:
        return {"score": 0.5, "why": f"missing {missing}"}
    return {"score": 1.0, "why": "ok"}


def run_task(task: Dict, backend, model: str, knowledge, effort: str = "low", minutes: float = 6) -> Dict:
    from fnt.assistant.agent import Agent
    ran: List[List[str]] = []

    def run_call(call):
        if call.argv is not None:
            ran.append(call.argv)
            return CANNED["run_fnt"]
        if call.name in CANNED:
            return CANNED[call.name]
        return call.run()

    events = []
    agent = Agent(backend, model, knowledge, approve=lambda label, note: True, folder=os.path.expanduser("~"),
                  effort=effort, log_dir=None, run_call=run_call, minutes=minutes)
    t0 = time.monotonic()
    answer = agent.ask(task["request"], lambda kind, data: events.append((kind, data)) if kind != "text" else None)
    result = score(task, ran, answer or "")
    result.update(id=task["id"], model=model, seconds=round(time.monotonic() - t0, 1),
                  command=commands.render(ran[0]) if ran else "", answer=(answer or "")[:600],
                  refused=[d.get("why", "")[:200] for k, d in events if k == "refused"],
                  steps=sum(1 for k, _ in events if k == "call"))
    return result


def run(models: List[str], backend=None, knowledge=None, only: Optional[List[str]] = None, effort: str = "low",
        log: Callable[[str], None] = print, out: Optional[str] = None) -> str:
    """Every task (or those named in `only`) on each model; returns the folder with the results."""
    from fnt.assistant.knowledge import Knowledge
    if backend is None:
        from fnt.assistant.backend import make_backend
        backend = make_backend()
    knowledge = knowledge or Knowledge.load(log=log)
    tasks = [t for t in load_tasks() if not only or t["id"] in only or any(t["id"].startswith(o) for o in only)]
    out = out or os.path.join(RUNS, datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    log(f"[eval] {len(tasks)} tasks x {len(models)} model(s) -> {out}")
    for model in models:
        backend.prepare(model)
        for t in tasks:
            r = run_task(t, backend, model, knowledge, effort)
            with open(os.path.join(out, "results.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            log(f"[eval] {model} {t['id']:22s} {r['score']:.1f}  {r['seconds']:5.0f}s  {r['why']}")
        if hasattr(backend, "release"):
            backend.release()
    text = summary(out)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    log(text)
    return out


def summary(folder: str) -> str:
    rows = [json.loads(line) for line in open(os.path.join(folder, "results.jsonl"), encoding="utf-8")
            if line.strip()]
    lines = [f"FNT-AI eval {os.path.basename(folder)}"]
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        total = sum(r["score"] for r in mine)
        full = sum(1 for r in mine if r["score"] == 1)
        lines.append(f"{model}: {total:.1f} of {len(mine)} ({100 * total / max(1, len(mine)):.0f}%), {full} fully "
                     f"right, {sum(r['seconds'] for r in mine) / 60:.0f} min")
        wrong = [r for r in mine if r["score"] < 1]
        lines += [f"   {r['id']:22s} {r['score']:.1f}  {r['why']}" for r in wrong]
    return "\n".join(lines)
