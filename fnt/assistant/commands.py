"""FNT-AI's FNT commands: checked against the installed command lines, sorted by what they may do, and run.

There is no shell. The model names an FNT command (the text after `fnt`, e.g. `mad analyze --model M --input D`);
it is split like a shell would (Windows backslashes kept), checked against that command line's own options (from
its argparse parser, clis.py), and sorted:
    read     only looks (fed check, photometry info, --help, --dry-run, mad export --list-models ...): runs at once
    open     opens an FNT window (behavior-review, fusion-view, photometry gui ...): runs at once
    change   writes or runs long (everything else): waits for the user's OK, then runs in the background as a job
and refused outright: anything that deletes (a subcommand or option named delete/remove/purge/wipe/erase, or
--clear). A command with a mistake (an unknown option, a missing required one) comes back as an error naming the
command's real options, before anything runs.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Tuple

from fnt.assistant import clis, proc

READ = {("fed", "check"), ("fed", "compile"), ("fed", "preview"), ("photometry", "info"),
        ("camera-grid-progress", "")}
OPEN = {("photometry", "gui"), ("behavior-review", ""), ("fusion-view", ""), ("mask-tracker", "exits")}
READ_FLAGS = {"-h", "--help", "--dry-run", "--list-models", "--list-presets", "--list-brains", "--list-anatomies",
              "--map-only"}
# read-only unless one of these options is given
READ_UNLESS = {("mask-tracker", "exits-suggest"): {"--write", "--preview"}}
DELETING = ("delete", "remove", "purge", "wipe", "erase")
REFUSED_FLAGS = {"--clear"}
OVERWRITING = {"--overwrite", "--force", "--redo"}
MAX_OUTPUT = 6000
READ_TIMEOUT_S = 180


class CommandError(ValueError):
    """Not a command FNT-AI may run as written: the message says why (and what would work)."""


def parse(command: str) -> List[str]:
    """Split a command like a shell would, but keep Windows backslashes (C:\\Users\\...) as they are; a leading
    `fnt` or `python -m fnt...` is dropped."""
    lex = shlex.shlex(command.strip(), posix=True)
    lex.whitespace_split = True
    lex.escape = ""
    try:
        argv = list(lex)
    except ValueError as e:                               # an unclosed quote
        raise CommandError(f"Could not read the command ({e}); check its quotes.") from None
    if argv[:1] == ["fnt"]:
        argv = argv[1:]
    if argv[:2] == ["python", "-m"] or argv[:2] == ["python3", "-m"]:
        module = argv[2] if len(argv) > 2 else ""
        cli = next((c for c in clis.CLIS if c.module == module), None)
        argv = [cli.name, *argv[3:]] if cli else argv
    return argv


def _is_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _flag(tok: str) -> Optional[str]:
    return tok.split("=", 1)[0] if tok.startswith("-") and not _is_number(tok) and tok != "-" else None


def split_sub(argv: List[str], spec: Dict) -> Tuple[str, List[str]]:
    """(subcommand, the arguments after it). A CLI without subcommands has the subcommand ''."""
    cmds = spec["commands"]
    if "" in cmds:
        return "", argv[1:]
    for i, tok in enumerate(argv[1:], start=1):
        if not tok.startswith("-"):
            return tok, argv[1:i] + argv[i + 1:]
    return "", argv[1:]


def _options(spec: Dict, sub: str) -> Dict[str, Dict]:
    opts = list(spec["commands"].get(sub, {}).get("options", [])) + list(spec.get("global_options", []))
    return {f: o for o in opts for f in o["flags"]}


def validate(argv: List[str], specs: Dict[str, Dict]) -> Tuple[str, List[str]]:
    """(subcommand, flags given) if `argv` fits the command line's parser; CommandError naming what is wrong."""
    if not argv:
        raise CommandError("Empty command.")
    spec = specs.get(argv[0])
    if spec is None:
        raise CommandError(f"`{argv[0]}` is not an FNT command. The commands: {', '.join(sorted(specs))}. "
                           "(To open a window, use open_tool.)")
    sub, rest = split_sub(argv, spec)
    if sub not in spec["commands"]:
        names = ", ".join(s for s in spec["commands"] if s)
        if not sub and any(f in ("-h", "--help") for f in rest):
            return sub, ["--help"]
        raise CommandError(f"`{argv[0]}` needs one of its subcommands: {names}." if not sub else
                           f"`{argv[0]}` has no subcommand `{sub}`; it has: {names}.")
    known = _options(spec, sub)
    given, positional, i = [], [], 0
    while i < len(rest):
        tok = rest[i]
        f = _flag(tok)
        if f is None:
            positional.append(tok)
            i += 1
            continue
        if f in ("-h", "--help"):
            given.append("--help")
            i += 1
            continue
        if f not in known:
            prefixed = [k for k in known if k.startswith(f) and k.startswith("--")]
            if len(prefixed) != 1:
                where = f"{argv[0]} {sub}".strip()
                pos = spec["commands"][sub].get("positionals", [])
                bare = ""
                if pos:
                    names = " ".join((p.get("metavar") or p["dest"]).upper() for p in pos)
                    bare = (f" It takes {names} WITHOUT a flag, right after the command: "
                            f"`{where} \"<{(pos[0].get('metavar') or pos[0]['dest'])}>\" ...`.")
                raise CommandError(f"`{where}` has no option {f}.{bare} Its options: "
                                   f"{', '.join(sorted(k for k in known if k.startswith('--')))}. "
                                   f"See fnt_help \"{where}\".")
            f = prefixed[0]
        given.append(f)
        o = known[f]
        i += 1
        if o.get("takes_value") and "=" not in tok:
            nargs = o.get("nargs")
            if nargs in ("+", "*"):
                while i < len(rest) and _flag(rest[i]) is None:
                    i += 1
            elif nargs == "?":
                if i < len(rest) and _flag(rest[i]) is None:
                    i += 1
            else:
                n = int(nargs) if nargs and nargs.isdigit() else 1
                if i + n > len(rest) or any(_flag(t) is not None for t in rest[i:i + n]):
                    raise CommandError(f"Option {f} needs a value.")
                i += n
    if "--help" in given:
        return sub, given
    cmd = spec["commands"][sub]
    where = f"{argv[0]} {sub}".strip()
    for o in cmd.get("options", []):
        if o.get("required") and not any(fl in given for fl in o["flags"]):
            raise CommandError(f"`{where}` needs {o['flags'][-1]} ({o.get('help', '')[:120]}).")
    needed = sum(1 for p in cmd.get("positionals", []) if p.get("nargs") not in ("?", "*"))
    if len(positional) < needed:
        names = " ".join((p.get("metavar") or p["dest"]).upper() for p in cmd.get("positionals", []))
        raise CommandError(f"`{where}` needs {needed} argument(s) without a flag: {names}.")
    return sub, given


def classify(argv: List[str], specs: Dict[str, Dict]) -> Tuple[str, str]:
    """(kind, note): kind is read / open / change; note says what to look out for ('' if nothing).
    CommandError if it isn't valid, or deletes."""
    sub, given = validate(argv, specs)
    words = [argv[0], sub] + given
    if any(d in w.lower() for w in words for d in DELETING) or REFUSED_FLAGS & set(given):
        raise CommandError("FNT-AI never deletes or clears anything. If that is what is needed, the user can do it "
                           "themselves in the tool's window.")
    if READ_FLAGS & set(given):
        return "read", ""
    key = (argv[0], sub)
    if key in READ:
        return "read", ""
    if key in READ_UNLESS and not READ_UNLESS[key] & set(given):
        return "read", ""
    if key in OPEN:
        return "open", ""
    over = sorted(OVERWRITING & set(given))
    return "change", (f"replaces existing results ({', '.join(over)})" if over else "")


def python_for_commands() -> str:
    """The interpreter that runs FNT commands: settings.json's "python", else this one."""
    from fnt.assistant import load_settings
    return load_settings().get("python") or sys.executable


def command_line(argv: List[str], python: Optional[str] = None) -> List[str]:
    """The process to start for an FNT command. In a frozen FNT (the installer's app) the app itself runs it
    (`FNT.exe mad analyze ...`, gui_pyqt.main hands it to clis.dispatch)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, *argv]
    return [python or python_for_commands(), *clis.module_argv(argv)]


def trim(out: str, limit: int = MAX_OUTPUT) -> str:
    if len(out) > limit:
        out = out[:limit // 2] + "\n[... trimmed ...]\n" + out[-limit // 2:]
    return out


def run_now(argv: List[str], folder: Optional[str] = None, timeout: float = READ_TIMEOUT_S,
            should_stop: Optional[Callable[[], bool]] = None) -> str:
    """Run a read command and return what it printed (trimmed), with a line saying if it failed."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", QT_QPA_PLATFORM="offscreen")
    try:
        r = proc.run(command_line(argv), cwd=folder if folder and os.path.isdir(folder) else None,
                     timeout=timeout, should_stop=should_stop, env=env)
    except subprocess.TimeoutExpired:
        return f"(stopped after {timeout:.0f} s without finishing)"
    except proc.Stopped:
        return "(stopped before it finished)"
    except OSError as e:
        return f"(failed) could not start it: {e}"
    out = trim((r.stdout + ("\n" + r.stderr if r.stderr.strip() else "")).strip())
    if r.returncode:
        out = f"(failed, exit code {r.returncode})\n{out}"
    return out or "(done, no output)"


def render(argv: List[str]) -> str:
    """The command as the user would type it in a terminal."""
    return "fnt " + " ".join(f'"{a}"' if (not a or any(c in a for c in " &|;()'")) else a for a in argv)
