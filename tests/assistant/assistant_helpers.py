"""A small stand-in for FNT's command lines and a scripted model, so the assistant is tested without FNT's heavy
modules or a real language model."""
import argparse

from fnt.assistant import clis
from fnt.assistant.knowledge import Knowledge


def tiny_specs():
    """Two command lines shaped like FNT's: `audio` with subcommands, `grid` without."""
    p = argparse.ArgumentParser(prog="audio")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="Run a model over wav files.")
    a.add_argument("--model", required=True, help="the model folder")
    a.add_argument("--input", nargs="+", help="wav files or folders")
    a.add_argument("--threshold", type=float, help="probability threshold")
    a.add_argument("--overwrite", action="store_true", help="redo finished files")
    a.add_argument("--dry-run", action="store_true", help="report only")
    e = sub.add_parser("export", help="Write CSV tables.")
    e.add_argument("--input", nargs="+")
    e.add_argument("--list-models", action="store_true")
    d = sub.add_parser("delete-runs", help="remove old runs")
    d.add_argument("folder")
    g = argparse.ArgumentParser(prog="grid", description="tile cameras into a grid")
    g.add_argument("trial")
    g.add_argument("--clear", action="store_true")
    g.add_argument("--days", type=int)
    specs = {}
    for name, parser in (("audio", p), ("grid", g)):
        subs = clis._subparsers(parser)
        spec = {"name": name, "module": f"tests.{name}", "summary": name, "help_text": parser.format_help()}
        if subs:
            helps = clis._sub_help(parser)
            spec["global_options"] = []
            spec["commands"] = {s: clis._command(sp, helps.get(s, "")) for s, sp in subs.items()}
        else:
            spec["commands"] = {"": clis._command(parser, "tile cameras into a grid")}
        specs[name] = spec
    return specs


def tiny_knowledge(chunks=None):
    return Knowledge({"format": 1, "fnt_version": "test", "clis": tiny_specs(), "chunks": chunks or [
        {"source": "docs/audio.md", "title": "Audio > Analyze", "text": "Run audio analyze with --model to detect "
                                                                         "calls in wav recordings."},
        {"source": "docs/grid.md", "title": "Grid", "text": "The grid tiles several cameras into one video."}]})


class ScriptedBackend:
    """Answers with the replies given, in order; records what it was sent."""
    n_ctx = 16384
    on_gpu = False

    def __init__(self, replies):
        self.replies, self.sent = list(replies), []

    def chat(self, model, messages, tools=None, think=False, on_text=None, think_budget=None, check=None, **kw):
        self.sent.append(list(messages))
        if check:
            check()
        reply = self.replies.pop(0) if self.replies else {"content": "(no more replies)"}
        if isinstance(reply, str):
            reply = {"content": reply}
        if on_text and reply.get("content"):
            on_text(reply["content"])
        return {"role": "assistant", "content": reply.get("content", ""), "tool_calls": reply.get("tool_calls", [])}

    def prepare(self, model):
        pass

    def models(self):
        return ["m"]


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}
