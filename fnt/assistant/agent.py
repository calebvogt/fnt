"""The loop that makes a local model useful: send the conversation, run the tool it asks for (as toolbox.decide
says), give it the output, repeat until it answers in words.

The agent knows nothing about windows: what happens is reported through `on_event(kind, data)`:
    text      a piece of the answer as it streams in
    call      {"label", "kind", "note"}: about to run (kind: read / open / change)
    result    {"label", "output"}: what it gave back
    declined  {"label"}: the user said no
    refused   {"label", "why"}: not something FNT-AI may do (or a command with a mistake in it)
    done      the final answer
    error     a sentence saying what went wrong
`approve(label, note)` returns True to run a change; it may block (the window waits for a click).

Safeguards: cancel() (the Stop button) ends a request at the next token, and a read command it is running; a
request has a time limit; it stops if the computer reports it is running hot; the same failing step three times
ends it. Every request, call, decision and result is appended to ~/.fnt/assistant/logs/<date>.jsonl.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime

from fnt.assistant import LOGS, commands, hardware, manual, toolbox

_JSON_COMMAND = re.compile(r'\{[^{}]*"command"\s*:\s*"(?:[^"\\]|\\.)*"[^{}]*\}')

EFFORT = {                         # thinking (and its budget in tokens), steps and minutes per request
    "low": {"think": False, "think_budget": None, "max_steps": 10, "minutes": 5},
    "medium": {"think": True, "think_budget": 1024, "max_steps": 14, "minutes": 10},
    "high": {"think": True, "think_budget": 4096, "max_steps": 20, "minutes": 20},
}
REPEATS = 3
REPLY_TOKENS = 2048
CHARS_PER_TOKEN = 3.0
MAX_TOOL_CHARS = 8000
OLD_TOOL_CHARS = 1200
DEFAULT_CONTEXT = 16384


def salvage(text, specs):
    """A small model sometimes writes the command as text instead of calling the tool. When the whole reply is
    nothing but one valid FNT command, treat it as the call it meant; anything longer is an answer."""
    text = (text or "").strip()
    if not text or len(text) > 400:
        return None
    m = _JSON_COMMAND.search(text)
    if m:
        try:
            command = json.loads(m.group(0))["command"]
        except (ValueError, KeyError):
            return None
    else:
        lines = [ln.strip().strip("`") for ln in text.splitlines() if ln.strip().strip("`")]
        if lines and lines[0] in toolbox.COMMAND_NAMES + ("bash", "shell", "powershell"):
            lines = lines[1:]
        if len(lines) != 1:
            return None
        command = lines[0]
    try:
        commands.validate(commands.parse(command), specs)
    except ValueError:
        return None
    return {"function": {"name": "run_fnt", "arguments": {"command": command}}}


_CODE = re.compile(r"```[a-z]*\n?(.*?)```|`([^`\n]+)`", re.S)


def proposed_read(text, specs):
    """A small model often answers "run `abma --list-presets` to see them" instead of running it. When a reply
    proposes exactly one complete FNT command (in backticks or a code block) and that command only reads, return it
    as the call it should have made, so it runs and the model answers from its output. A command that writes is
    left in the answer for the user (it would need their OK anyway); placeholders like <folder> never run."""
    found = []
    for m in _CODE.finditer(text or ""):
        for line in (m.group(1) or m.group(2) or "").splitlines():
            line = line.strip()
            if not line or "<" in line or "..." in line or line.startswith("#"):
                continue
            try:
                argv = commands.parse(line)
                if commands.classify(argv, specs)[0] == "read" and "--help" not in argv:
                    found.append(" ".join(argv))
            except ValueError:
                continue
    found = list(dict.fromkeys(found))
    if len(found) != 1:
        return None
    return {"function": {"name": "run_fnt", "arguments": {"command": found[0]}}}


_CLAIM = re.compile(r"\b(has|have) been (run|executed|started|stopped|compressed|processed|re-?encoded|tracked|"
                    r"analy[sz]ed|exported|created|built|opened|recovered|removed|launched|completed)\b|"
                    r"\b(I|I've|I have) (ran|run|started|stopped|executed|opened|launched)\b", re.I)
CHECK_NOTE = ("(FNT-AI check: nothing was run in this request, but your answer says something was. If the user asked "
              "for something to be done, call run_fnt now with the command. If you need a path or value the user did "
              "not give, ask for it. Otherwise answer without saying anything was done.)")


def claims_done(text):
    """The answer says a command ran (a small model sometimes says so without calling any tool)."""
    return bool(_CLAIM.search(text or ""))


def context_tokens(backend, model):
    e = backend.engine_for(model) if hasattr(backend, "engine_for") else backend
    return getattr(e, "n_ctx", None) or DEFAULT_CONTEXT


def _size(m):
    return len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "", default=str))


def _cut(m, limit):
    text = m.get("content") or ""
    if m.get("role") != "tool" or len(text) <= limit:
        return m
    return {**m, "content": text[:limit] + f"\n[... {len(text) - limit:,} more characters left out to save room]"}


def window(messages, room):
    """The messages to send (system first) within `room` characters: older tool results cut short first, then the
    oldest whole turns left out; the latest request is always kept."""
    system, hist = messages[0], list(messages[1:])
    total = lambda: sum(_size(m) for m in hist)  # noqa: E731
    if total() <= room:
        return messages
    starts = [i for i, m in enumerate(hist) if m.get("role") == "user"]
    latest = starts[-1] if starts else 0
    hist = [_cut(m, OLD_TOOL_CHARS) if i < latest else m for i, m in enumerate(hist)]
    dropped = 0
    while total() > room:
        starts = [i for i, m in enumerate(hist) if m.get("role") == "user"]
        if len(starts) < 2:
            break
        dropped += starts[1]
        hist = hist[starts[1]:]
    if total() > room:
        hist = [_cut(m, OLD_TOOL_CHARS) for m in hist]
    if dropped:
        system = {**system, "content": system["content"] + "\n\n(The start of this conversation was left out to fit; "
                  "if something from it matters, ask.)"}
    return [system] + hist


class Stopped(Exception):
    """A request ended early: the reason is the message."""


class Agent:
    """One conversation with FNT-AI. `folder` is the working folder (relative paths, where commands run);
    `effort` sets thinking and limits; `run_call(call)` can replace how tool calls run (the evals)."""

    def __init__(self, backend, model, knowledge, approve=lambda label, note: False, folder=None, effort="low",
                 log_dir=LOGS, run_call=None, minutes=None, max_steps=None):
        self.backend, self.model, self.knowledge, self.approve = backend, model, knowledge, approve
        self.folder = folder or os.path.expanduser("~")
        self.effort, self._minutes, self._max_steps = effort, minutes, max_steps
        self.run_call = run_call
        self.cancelled = threading.Event()
        self._deadline = None
        self.log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log = os.path.join(log_dir, datetime.now().strftime("%Y-%m-%d") + ".jsonl")
        self.chat_id = datetime.now().strftime("%H%M%S")
        self.messages = [self._system()]

    @property
    def think(self):
        return EFFORT[self.effort]["think"]

    @property
    def minutes(self):
        return self._minutes or EFFORT[self.effort]["minutes"]

    @property
    def max_steps(self):
        return self._max_steps or EFFORT[self.effort]["max_steps"]

    def _system(self):
        return {"role": "system", "content": manual.system_prompt(self.knowledge, self.folder, self.model)}

    def _record(self, event, **data):
        if not self.log:
            return
        try:
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": datetime.now().isoformat(timespec="seconds"), "chat": self.chat_id,
                                    "model": self.model, "event": event, **data}, default=str) + "\n")
        except OSError:
            pass

    def cancel(self):
        """Stop the request in progress at the next token (any thread)."""
        self.cancelled.set()

    def reset(self):
        self.messages = [self._system()]
        self.chat_id = datetime.now().strftime("%H%M%S")

    def _stop_now(self):
        return self.cancelled.is_set() or (self._deadline is not None and time.monotonic() > self._deadline)

    def _guard(self):
        def check():
            if self.cancelled.is_set():
                raise Stopped("stopped")
            if time.monotonic() > self._deadline:
                raise Stopped(f"stopped: it took longer than {self.minutes} minutes")
            if getattr(self.backend, "on_gpu", False) and hardware.too_hot():
                raise Stopped("stopped: this computer reports it is running hot; let it cool down")
        return check

    def _room(self, budget):
        ctx = context_tokens(self.backend, self.model)
        fixed = len(self.messages[0]["content"]) + len(json.dumps(toolbox.TOOLS))
        return max(2000, int((ctx - REPLY_TOKENS - (budget or 0)) * CHARS_PER_TOKEN) - fixed)

    def ask(self, text, on_event=lambda kind, data: None):
        """Answer one request (several model turns if it uses tools); returns the final answer."""
        self.messages[0] = self._system()                 # the working folder may have changed
        self.messages.append({"role": "user", "content": text})
        self._record("request", text=text, folder=self.folder)
        budget = EFFORT[self.effort]["think_budget"] if self.think else None
        self.cancelled.clear()
        self._deadline = time.monotonic() + 60 * self.minutes
        check = self._guard()
        failures, ran_proposal, checked, ran_any = {}, False, False, False
        for _ in range(self.max_steps):
            try:
                check()
                sent = window(self.messages, self._room(budget))
                msg = self.backend.chat(self.model, sent, tools=toolbox.TOOLS, think=self.think,
                                        on_text=lambda d: on_event("text", d), think_budget=budget, check=check)
            except Stopped as e:
                return self._finish(f"({e})", on_event)
            except Exception as e:  # noqa: BLE001 — any engine failure becomes a sentence in the window
                self.messages.append({"role": "assistant", "content": f"(failed: {e})"})
                self._record("error", error=str(e))
                on_event("error", str(e))
                return ""
            if not msg.get("tool_calls"):
                call = salvage(msg.get("content"), self.knowledge.specs)
                if call:
                    msg = {"role": "assistant", "content": "", "tool_calls": [call]}
                elif not ran_proposal:
                    call = proposed_read(msg.get("content"), self.knowledge.specs)
                    if call:                              # run what it proposed, once; it answers from the output
                        ran_proposal = True
                        msg = {"role": "assistant", "content": msg.get("content", ""), "tool_calls": [call]}
                        on_event("text", "\n")
            self.messages.append({k: v for k, v in msg.items() if v or k == "content"})
            if not msg.get("tool_calls") and not ran_any and not checked and claims_done(msg.get("content")):
                checked = True                            # it says it ran something it never ran: one nudge
                self._record("check", text=msg.get("content", "")[:500])
                self.messages.append({"role": "user", "content": CHECK_NOTE})
                on_event("text", "\n")
                continue
            if not msg.get("tool_calls"):
                self._record("answer", text=msg.get("content", ""))
                on_event("done", msg.get("content", ""))
                return msg.get("content", "")
            for raw in msg["tool_calls"]:
                fn = raw.get("function", {})
                if self._stop_now():
                    self.messages.append({"role": "tool", "tool_name": fn.get("name", ""),
                                          "content": "(not run: stopped)"})
                    continue
                out = self._call(raw, on_event)
                ran_any = ran_any or getattr(self, "_ran_command", False)
                if len(out) > MAX_TOOL_CHARS:
                    out = out[:MAX_TOOL_CHARS] + f"\n[... {len(out) - MAX_TOOL_CHARS:,} more characters not shown]"
                self.messages.append({"role": "tool", "tool_name": fn.get("name", ""), "content": out})
                if out.startswith(("(failed", "Declined")) or out == getattr(self, "_last_refusal", None):
                    key = json.dumps(fn, sort_keys=True, default=str)
                    failures[key] = failures.get(key, 0) + 1
                    if failures[key] >= REPEATS:
                        return self._finish(f"(stopped: the same step failed {REPEATS} times: {out[:200]})", on_event)
            if self._stop_now():
                return self._finish("(stopped)" if self.cancelled.is_set()
                                    else f"(stopped: it took longer than {self.minutes} minutes)", on_event)
        return self._finish(f"(stopped after {self.max_steps} steps; ask again to continue)", on_event)

    def _finish(self, note, on_event):
        self.messages.append({"role": "assistant", "content": note})
        self._record("answer", text=note)
        on_event("done", note)
        return note

    def _call(self, raw, on_event):
        fn = raw.get("function", {})
        self._ran_command = False
        try:
            call = toolbox.Call(raw, self.knowledge, self.folder)
        except ValueError as e:
            args = fn.get("arguments")
            label = args.get("command") if isinstance(args, dict) else None
            on_event("refused", {"label": label or fn.get("name", ""), "why": str(e)})
            self._record("refused", tool=fn.get("name"), arguments=args, why=str(e))
            self._last_refusal = str(e)
            return str(e)
        verdict = toolbox.decide(call.kind)
        on_event("call", {"label": call.label, "kind": call.kind, "note": call.note})
        self._record("call", tool=call.name, label=call.label, kind=call.kind, note=call.note, verdict=verdict)
        if verdict == "ask":
            ok = bool(self.approve(call.label, call.note))
            self._record("approved" if ok else "declined", label=call.label)
            if not ok:
                on_event("declined", {"label": call.label})
                return "Declined by the user; it was not run."
        self._ran_command = call.argv is not None or call.name in ("open_tool", "stop_job")
        output = self.run_call(call) if self.run_call else call.run(should_stop=self._stop_now)
        self._record("result", label=call.label, output=output[:4000])
        on_event("result", {"label": call.label, "output": output})
        return output
