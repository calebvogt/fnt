"""FNT-AI: an optional, offline assistant inside FNT.

Ask in plain words ("detect the calls in D:/recordings with the newest MAD model") and FNT-AI renders the FNT
command that does it, runs it once you allow it, and reads you the result. A local language model (Qwen, run by
llama.cpp, or by MLX on Apple Silicon) does the talking; nothing leaves the computer once the model is downloaded.

How it knows FNT:
- a knowledge pack (knowledge.py): FNT's documentation, every command line's --help and the notes in AGENTS.md,
  versioned with FNT and searched offline;
- the command lines themselves (clis.py): their argparse parsers are read, so the command list and the options it
  checks always match the installed FNT.

What it may do (commands.py, toolbox.py): commands that only read run at once; anything that writes or runs long
waits for an OK and then runs in the background as a job; nothing that deletes is run at all. Every request, call,
decision and result is logged in ~/.fnt/assistant/logs/.

Install: pip install "fnt[assistant]" (see docs/tools/assistant.md), then `fnt assistant pull`, or use the FNT-AI
tab of the FNT launcher, which sets itself up and downloads a model sized for the computer.
"""
import json
import os

HOME = os.environ.get("FNT_ASSISTANT_HOME") or os.path.join(os.path.expanduser("~"), ".fnt", "assistant")
LOGS = os.path.join(HOME, "logs")
JOBS = os.path.join(HOME, "jobs")
SETTINGS = os.path.join(HOME, "settings.json")
NAME = "FNT-AI"


def models_dir() -> str:
    """Where models are kept: FNT_ASSISTANT_MODELS, else settings.json's "models_dir", else ~/.fnt/assistant/models."""
    return (os.environ.get("FNT_ASSISTANT_MODELS") or load_settings().get("models_dir")
            or os.path.join(HOME, "models"))


def load_settings() -> dict:
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(**changes) -> dict:
    """Merge `changes` into settings.json (None removes a key) and return the result."""
    data = load_settings()
    for k, v in changes.items():
        if v is None:
            data.pop(k, None)
        else:
            data[k] = v
    os.makedirs(HOME, exist_ok=True)
    tmp = SETTINGS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, SETTINGS)
    return data


def fnt_version() -> str:
    try:
        from importlib.metadata import version
        return version("fnt")
    except Exception:  # noqa: BLE001 — a checkout that was never pip-installed
        return "unknown"
