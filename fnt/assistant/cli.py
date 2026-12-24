"""`fnt assistant` (or `python -m fnt.assistant`): FNT-AI from a terminal.

    fnt assistant status              this computer, the engine, the models here, the pick for it, the knowledge pack
    fnt assistant install             install the model engine (llama-cpp-python; mlx-lm on Apple Silicon)
    fnt assistant pull [NAME]         download a model (default: the pick for this computer) and use it
    fnt assistant use NAME            the model FNT-AI uses from now on (a downloaded one)
    fnt assistant ask "request"       one request, answered here; changes are asked for at the prompt (--yes: run them)
    fnt assistant chat                a conversation in the terminal
    fnt assistant pack [--out FILE]   build the knowledge pack (docs + command lines) now
    fnt assistant search "words"      search the knowledge pack, as FNT-AI does
    fnt assistant jobs [ID]           the background jobs FNT-AI started, or one job's log
    fnt assistant eval [MODEL ...]    run the eval set (evals/tasks.toml) on models (default: the one in use)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from fnt.cli_run import plain_errors


def _model(prefs, backend):
    from fnt.assistant import catalog, hardware
    from fnt.assistant.engine import gpu_offload
    have = backend.models()
    chosen = prefs.get("model")
    if chosen and chosen in have:
        return chosen
    pick = catalog.recommend(hardware.detect(), gpu_offload()).name
    if pick in have:
        return pick
    return have[0] if have else None


def install_command():
    """pip's command line for the engine: the prebuilt llama-cpp-python wheels (CPU, or Metal on a Mac)."""
    import platform
    kind = "metal" if platform.system() == "Darwin" else "cpu"
    cmd = [sys.executable, "-m", "pip", "install", "llama-cpp-python>=0.3.16", "huggingface_hub", "jinja2",
           "--prefer-binary", "--extra-index-url", f"https://abetlen.github.io/llama-cpp-python/whl/{kind}"]
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        cmd.insert(cmd.index("huggingface_hub"), "mlx-lm")
    return cmd


def _status(a):
    from fnt.assistant import HOME, catalog, fnt_version, hardware, load_settings, models_dir
    from fnt.assistant.backend import engine_ready, make_backend
    from fnt.assistant.engine import gpu_offload
    from fnt.assistant.knowledge import Knowledge
    hw = hardware.detect()
    prefs = load_settings()
    ready, why = engine_ready()
    print(f"FNT {fnt_version()}; FNT-AI home {HOME}")
    print(f"This computer: {hw.describe()}")
    pick = catalog.recommend(hw, gpu_offload())
    print(f"Pick for it: {pick.name} ({pick.size_gb} GB) - {pick.note}")
    if not ready:
        print(f"Engine: not ready ({why}); run: fnt assistant install")
    else:
        b = make_backend(prefs)
        have = b.models()
        print(f"Engine: {b.version()}" + (" (GPU build)" if gpu_offload() else ""))
        print(f"Models in {models_dir()}: {', '.join(have) or 'none yet (fnt assistant pull)'}")
        print(f"In use: {_model(prefs, b) or '-'}")
    print(Knowledge.load(log=print).describe())


def _install(a):
    cmd = install_command()
    print("Running: " + " ".join(cmd))
    if not a.yes and input("Install? [y/N] ").strip().lower()[:1] != "y":
        return 1
    return subprocess.call(cmd)


def _pull(a):
    from fnt.assistant import catalog, hardware, save_settings
    from fnt.assistant.backend import engine_ready, make_backend
    from fnt.assistant.engine import gpu_offload
    ready, why = engine_ready()
    if not ready:
        sys.exit(f"FNT-AI: {why}; run `fnt assistant install` first.")
    name = a.name or catalog.recommend(hardware.detect(), gpu_offload()).name
    if catalog.by_name(name) is None:
        sys.exit(f"No model {name}; the list: {', '.join(m.name for m in catalog.load())}")
    b = make_backend()
    last = [0.0]

    def progress(status, done, total):
        import time
        if time.monotonic() - last[0] > 2 or status == "success":
            last[0] = time.monotonic()
            pct = f"{100 * done / total:.0f}%" if total else ""
            print(f"\r{name}: {status} {done / 1e9:.2f} of {total / 1e9:.2f} GB {pct}   ", end="", flush=True)
    b.pull(name, progress)
    print()
    save_settings(model=name)
    print(f"FNT-AI will use {name}.")


def _use(a):
    from fnt.assistant import save_settings
    from fnt.assistant.backend import make_backend
    have = make_backend().models()
    if a.name not in have:
        sys.exit(f"{a.name} is not downloaded here ({', '.join(have) or 'none'}).")
    save_settings(model=a.name)
    print(f"FNT-AI will use {a.name}.")


def _agent(a):
    from fnt.assistant import load_settings
    from fnt.assistant.agent import Agent
    from fnt.assistant.backend import engine_ready, make_backend
    from fnt.assistant.knowledge import Knowledge
    ready, why = engine_ready()
    if not ready:
        sys.exit(f"FNT-AI: {why}; run `fnt assistant install`, then `fnt assistant pull`.")
    prefs = load_settings()
    backend = make_backend(prefs)
    model = a.model or _model(prefs, backend)
    if model is None:
        sys.exit("FNT-AI: no model downloaded yet; run `fnt assistant pull`.")
    knowledge = Knowledge.load(log=print)

    def approve(label, note):
        if a.yes:
            return True
        extra = f"  ({note})" if note else ""
        return input(f"\nRun  {label}{extra}  ? [y/N] ").strip().lower().startswith("y")

    folder = os.path.abspath(a.folder or prefs.get("folder") or os.getcwd())
    print(f"[{model}; working folder {folder}; loading...]", flush=True)
    backend.prepare(model)
    return Agent(backend, model, knowledge, approve=approve, folder=folder, effort=a.effort)


def show(kind, data):
    if kind == "text":
        print(data, end="", flush=True)
    elif kind == "call":
        print(f"\n  > {data['label']}" + (f"  [{data['kind']}]" if data["kind"] != "read" else ""), flush=True)
    elif kind == "result":
        print("    " + data["output"].replace("\n", "\n    ")[:1500], flush=True)
    elif kind in ("declined", "refused"):
        print(f"\n  ({kind}) {data['label']}" + (f": {data['why']}" if data.get("why") else ""), flush=True)
    elif kind == "error":
        print(f"\nerror: {data}", flush=True)
    elif kind == "done":
        print(flush=True)


def _ask(a):
    _agent(a).ask(" ".join(a.request), show)


def _chat(a):
    agent = _agent(a)
    print("FNT-AI: ask about FNT or your data; an empty line or Ctrl+C ends.")
    try:
        while True:
            text = input("\n> ").strip()
            if not text:
                break
            agent.ask(text, show)
    except (KeyboardInterrupt, EOFError):
        print()


def _pack(a):
    from fnt.assistant import knowledge as K
    pack = K.build(log=print)
    path = K.save(pack, os.path.abspath(a.out) if a.out else K.CACHE)
    print(f"{K.Knowledge(pack).describe()}\n-> {path}")
    if pack["missing"]:
        print("left out: " + "; ".join(f"{k} ({v})" for k, v in pack["missing"].items()))


def _search(a):
    from fnt.assistant.knowledge import Knowledge
    print(Knowledge.load(log=print).search_text(" ".join(a.words), k=a.k))


def _jobs(a):
    from fnt.assistant import jobs
    print(jobs.describe(a.id))


def _eval(a):
    from fnt.assistant import evals, load_settings
    from fnt.assistant.backend import make_backend
    backend = make_backend()
    models = a.models or [_model(load_settings(), backend)]
    if not models or models[0] is None:
        sys.exit("FNT-AI: no model downloaded yet; run `fnt assistant pull`.")
    evals.run(models, backend=backend, only=a.only, effort=a.effort)


def _job_runner(a):
    from fnt.assistant import jobs
    return jobs._run(a.meta)


@plain_errors
def main(argv=None):
    p = argparse.ArgumentParser(prog="fnt assistant", description="FNT-AI, the offline assistant inside FNT.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("status", help="this computer, the engine, models and knowledge pack").set_defaults(fn=_status)
    s = sub.add_parser("install", help="install the model engine (pip)")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(fn=_install)
    s = sub.add_parser("pull", help="download a model (default: the pick for this computer)")
    s.add_argument("name", nargs="?")
    s.set_defaults(fn=_pull)
    s = sub.add_parser("use", help="the model FNT-AI uses from now on")
    s.add_argument("name")
    s.set_defaults(fn=_use)
    for name, fn, hl in (("ask", _ask, "one request, answered in the terminal"), ("chat", _chat, "a conversation")):
        s = sub.add_parser(name, help=hl)
        if name == "ask":
            s.add_argument("request", nargs="+")
        s.add_argument("--model")
        s.add_argument("--folder", help="working folder (default: here)")
        s.add_argument("--effort", choices=("low", "medium", "high"), default="low")
        s.add_argument("--yes", action="store_true", help="run changes without asking")
        s.set_defaults(fn=fn)
    s = sub.add_parser("pack", help="build the knowledge pack")
    s.add_argument("--out", help="where to write it (default ~/.fnt/assistant/pack/knowledge.json)")
    s.set_defaults(fn=_pack)
    s = sub.add_parser("search", help="search the knowledge pack")
    s.add_argument("words", nargs="+")
    s.add_argument("-k", type=int, default=4)
    s.set_defaults(fn=_search)
    s = sub.add_parser("jobs", help="FNT-AI's background jobs")
    s.add_argument("id", nargs="?")
    s.set_defaults(fn=_jobs)
    s = sub.add_parser("eval", help="run the eval set on models")
    s.add_argument("models", nargs="*")
    s.add_argument("--only", nargs="+", help="task ids (or their starts)")
    s.add_argument("--effort", choices=("low", "medium", "high"), default="low")
    s.set_defaults(fn=_eval)
    s = sub.add_parser("_job", help=argparse.SUPPRESS)
    s.add_argument("run", choices=["RUN"])
    s.add_argument("meta")
    s.set_defaults(fn=_job_runner)
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        p.print_help()
        return 0
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
