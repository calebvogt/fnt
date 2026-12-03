"""FNT-AI's knowledge pack: what it knows about FNT, versioned with FNT and searched offline.

The pack holds
- every FNT command line's parser, read from argparse (clis.py): its subcommands, options, choices and --help;
- FNT's documentation (docs/**/*.md) and the notes for agents (AGENTS.md), cut into sections;
and is searched with BM25 (word overlap, weighted by how rare a word is), so no second model is needed.

It is built when FNT is released (`fnt assistant pack --out fnt/assistant/pack/knowledge.json`, in the build
workflow) and shipped inside the app. In a checkout (pip install -e .) it is built on first use, and again whenever
the docs or a command line change, into ~/.fnt/assistant/pack/; that takes about ten seconds.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from datetime import datetime
from typing import Callable, Dict, List, Optional

from fnt.assistant import HOME, fnt_version

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SHIPPED = os.path.join(HERE, "pack", "knowledge.json")
CACHE = os.path.join(HOME, "pack", "knowledge.json")
FORMAT = 1
CHUNK_CHARS = 1500
_WORD = re.compile(r"[a-z0-9][a-z0-9_\-\.]*[a-z0-9]|[a-z0-9]")
_STOP = set("a an and are as at be by for from has have how i if in into is it its of on or that the this to was "
            "what when where which with you your can do does my me".split())


# ------------------------------------------------------------------ sources
def doc_files(repo: str = REPO) -> List[str]:
    out = []
    docs = os.path.join(repo, "docs")
    for d, _, files in os.walk(docs):
        out += [os.path.join(d, f) for f in files if f.endswith(".md")]
    agents = os.path.join(repo, "AGENTS.md")
    if os.path.exists(agents):
        out.append(agents)
    return sorted(out)


def stamp(repo: str = REPO) -> str:
    """Changes whenever a doc or a command line's module changes (or FNT's version does)."""
    from fnt.assistant import clis
    h = hashlib.sha1(fnt_version().encode())
    paths = doc_files(repo)
    for c in clis.CLIS:
        rel = c.module.replace(".", os.sep)
        for cand in (os.path.join(REPO, rel + ".py"), os.path.join(REPO, rel, "__main__.py")):
            if os.path.exists(cand):
                paths.append(cand)
    for p in paths:
        st = os.stat(p)
        h.update(f"{os.path.relpath(p, repo)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def _sections(text: str):
    """(heading trail, body) for each markdown section; fenced code kept whole."""
    trail, body, fence = [], [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            if any(b.strip() for b in body):
                yield list(trail), "\n".join(body).strip()
            level = len(m.group(1))
            trail = trail[:level - 1] + [m.group(2).strip()]
            body = []
        else:
            body.append(line)
    if any(b.strip() for b in body):
        yield list(trail), "\n".join(body).strip()


def _split(text: str, limit: int = CHUNK_CHARS) -> List[str]:
    if len(text) <= limit:
        return [text]
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) > limit:
            out.append(cur.strip())
            cur = ""
        while len(para) > limit:
            out.append(para[:limit])
            para = para[limit:]
        cur += para + "\n\n"
    if cur.strip():
        out.append(cur.strip())
    return out


def doc_chunks(repo: str = REPO) -> List[Dict]:
    chunks = []
    for path in doc_files(repo):
        rel = os.path.relpath(path, repo).replace(os.sep, "/")
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        for trail, body in _sections(text):
            title = " > ".join(trail) or rel
            for part in _split(body):
                chunks.append({"source": rel, "title": title, "text": part})
    return chunks


def cli_chunks(specs: Dict[str, Dict]) -> List[Dict]:
    out = []
    for name, spec in specs.items():
        for sub, cmd in spec["commands"].items():
            where = f"{name} {sub}".strip()
            out.append({"source": f"fnt {where} --help", "title": f"fnt {where}: {cmd['help']}",
                        "text": cmd["help_text"][:4000]})
    return out


# ------------------------------------------------------------------ building, loading
def build(repo: str = REPO, log: Callable[[str], None] = lambda s: None) -> Dict:
    from fnt.assistant import clis
    specs, missing = clis.all_specs(log)
    chunks = doc_chunks(repo) + cli_chunks(specs)
    commit = ""
    try:
        import subprocess
        commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 — not a checkout
        pass
    return {"format": FORMAT, "fnt_version": fnt_version(), "commit": commit, "stamp": stamp(repo),
            "built": datetime.now().isoformat(timespec="seconds"), "clis": specs, "missing": missing,
            "chunks": chunks}


def save(pack: Dict, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def _read(path: str) -> Optional[Dict]:
    try:
        with open(path, encoding="utf-8") as f:
            pack = json.load(f)
        return pack if pack.get("format") == FORMAT else None
    except (OSError, ValueError):
        return None


def load_pack(rebuild: bool = False, log: Callable[[str], None] = lambda s: None) -> Dict:
    """The pack for the FNT installed here: the one shipped with FNT (a release), else the one built here, rebuilt
    when FNT's docs or command lines have changed since."""
    pinned = os.environ.get("FNT_ASSISTANT_PACK")         # a pack named outright (tests, another interpreter)
    if pinned and not rebuild:
        pack = _read(pinned)
        if pack:
            return pack
    checkout = os.path.isdir(os.path.join(REPO, "docs"))
    now = stamp() if checkout else None
    if not rebuild:
        for path in (SHIPPED, CACHE):
            pack = _read(path)
            if pack and pack.get("fnt_version") == fnt_version() and (now is None or pack.get("stamp") == now):
                return pack
    log("[FNT-AI] building the knowledge pack (docs and command lines)...")
    pack = build(log=log)
    save(pack, CACHE)
    return pack


class Knowledge:
    """The pack, searchable."""

    def __init__(self, pack: Dict):
        self.pack = pack
        self.specs: Dict[str, Dict] = pack.get("clis", {})
        self.chunks: List[Dict] = pack.get("chunks", [])
        self._docs = [Counter(tokens(c["title"] + " " + c["title"] + " " + c["text"])) for c in self.chunks]
        self._len = [sum(d.values()) for d in self._docs]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        df = Counter(w for d in self._docs for w in d)
        n = len(self._docs)
        self._idf = {w: math.log(1 + (n - k + 0.5) / (k + 0.5)) for w, k in df.items()}

    @classmethod
    def load(cls, rebuild: bool = False, log: Callable[[str], None] = lambda s: None) -> "Knowledge":
        return cls(load_pack(rebuild, log))

    def describe(self) -> str:
        p = self.pack
        n_cmd = sum(len(s["commands"]) for s in self.specs.values())
        return (f"knowledge pack for FNT {p.get('fnt_version')}" + (f" ({p['commit']})" if p.get("commit") else "")
                + f", built {p.get('built', '?')[:16]}: {len(self.specs)} command lines ({n_cmd} commands), "
                f"{len(self.chunks)} sections")

    def search(self, query: str, k: int = 4, k1: float = 1.4, b: float = 0.75) -> List[Dict]:
        q = [w for w in tokens(query) if w in self._idf]
        if not q:
            return []
        scores = []
        for i, d in enumerate(self._docs):
            s = 0.0
            for w in q:
                f = d.get(w, 0)
                if f:
                    s += self._idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * self._len[i] / self._avg))
            if s:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [dict(self.chunks[i], score=round(s, 2)) for s, i in scores[:k]]

    def search_text(self, query: str, k: int = 4, chars: int = 1400) -> str:
        hits = self.search(query, k)
        if not hits:
            return "Nothing in FNT's documentation matches that; try other words."
        return "\n\n".join(f"[{h['source']} | {h['title']}]\n{h['text'][:chars]}" for h in hits)

    def command_help(self, command: str) -> str:
        """--help of `<cli> [sub]`; the CLI's subcommands if only its name is given."""
        words = [w for w in command.replace("fnt ", "", 1).split() if not w.startswith("-")]
        if not words or words[0] not in self.specs:
            return (f"No command `{command}`. The commands: {', '.join(sorted(self.specs))}.")
        spec = self.specs[words[0]]
        cmds = spec["commands"]
        if "" in cmds:
            return compact_help(words[0], "", cmds[""])
        if len(words) < 2 or words[1] not in cmds:
            lines = [f"`{words[0]}` subcommands (fnt_help \"{words[0]} SUB\" for one's options):"]
            lines += [f"  {s:18s} {c['help'][:110]}" for s, c in cmds.items()]
            return "\n".join(lines)
        return compact_help(words[0], words[1], cmds[words[1]], spec.get("global_options", []))

    def index(self, width: int = 100) -> str:
        """The commands for the instructions the model gets: each command line with what it is for, then its
        subcommands (and what each takes without a flag), one line each."""
        lines = []
        for name, spec in self.specs.items():
            cmds = spec["commands"]
            if "" in cmds:
                pos = _bare(cmds[""])
                lines.append(f"{(name + ' ' + pos).strip():34s} {spec.get('summary', '')}"[:width].rstrip())
                continue
            lines.append(f"{name}: {spec.get('summary', '')}")
            for sub, cmd in cmds.items():
                where = f"  {name} {sub} {_bare(cmd)}".rstrip()
                lines.append(f"{where:34s} {cmd['help']}"[:width].rstrip())
        return "\n".join(lines)


def _bare(cmd: Dict) -> str:
    """What a command takes without a flag, e.g. 'TRIAL' or 'PATHS...'."""
    return " ".join((p.get("metavar") or p["dest"]).upper() + ("..." if p.get("nargs") in ("+", "*") else "")
                    for p in cmd.get("positionals", []) if p.get("nargs") not in ("?", "*"))


def compact_help(cli: str, sub: str, cmd: Dict, global_options: List[Dict] = (), width: int = 110) -> str:
    """A command's options, one line each (the --help text is several times longer, and a small model on a CPU
    reads every word of it): arguments without a flag, required options, then the rest."""
    where = f"{cli} {sub}".strip()
    pos = " ".join((p.get("metavar") or p["dest"]).upper() + ("..." if p.get("nargs") in ("+", "*") else "")
                   for p in cmd.get("positionals", []))
    lines = [f"fnt {where} {pos}".rstrip() + (f": {cmd['help']}" if cmd.get("help") else "")]
    for p in cmd.get("positionals", []):
        opt = " (optional)" if p.get("nargs") in ("?", "*") else ""
        lines.append(f"  {(p.get('metavar') or p['dest']).upper():22s} {p.get('help', '')}{opt}"[:width])

    def line(o):
        flag = ", ".join(o["flags"])
        if o.get("takes_value"):
            flag += " " + (o.get("metavar") or o["dest"].upper())
        extra = []
        if o.get("choices"):
            extra.append("one of " + "/".join(o["choices"]))
        if o.get("required"):
            extra.append("REQUIRED")
        text = o.get("help", "").replace("\n", " ")
        return (f"  {flag:22s} {text}" + (f" [{'; '.join(extra)}]" if extra else ""))[:width + 40]
    opts = list(cmd.get("options", [])) + list(global_options)
    lines += [line(o) for o in opts if o.get("required")]
    lines += [line(o) for o in opts if not o.get("required")]
    return "\n".join(lines)


def tokens(text: str) -> List[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        if w in _STOP:
            continue
        out.append(w)
        if "-" in w or "_" in w:
            out += [p for p in re.split(r"[-_]", w) if p and p not in _STOP]
    return out
