"""The model list (models.toml) and the pick for this computer."""

import functools
import os
import tomllib
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class Model:
    name: str
    size_gb: float
    note: str = ""
    gguf_repo: str = ""
    gguf_file: str = ""
    mlx_repo: str = ""
    rank: int = 0
    tool_format: str = "json"


@functools.cache
def load(path=os.path.join(HERE, "models.toml")):
    """The models, smallest first."""
    with open(path, "rb") as f:
        entries = tomllib.load(f).get("model", [])
    models = [Model(m["name"], float(m["size_gb"]), m.get("note", ""), m.get("gguf_repo", ""), m.get("gguf_file", ""),
                    m.get("mlx_repo", ""), int(m.get("rank", 0)), m.get("tool_format", "json")) for m in entries]
    return sorted(models, key=lambda m: m.size_gb)


def by_name(name):
    return next((m for m in load() if m.name == name), None)


def budget_gb(hw, gpu_engine=False):
    """Roughly how large a model (its download) answers at a usable speed here: most of an Apple Silicon Mac's
    memory; the free memory of an NVIDIA card when llama.cpp was built for it (gpu_engine); else ~3 GB on the CPU
    (more fits, but past that it is too slow to talk to)."""
    if hw.apple_silicon:
        return hw.ram_gb * 0.6
    if gpu_engine and hw.gpu and hw.vram_gb >= 4:
        return hw.vram_gb * 0.85
    return min(hw.ram_gb * 0.4, 3.0)


def recommend(hw, gpu_engine=False, models=None):
    """The highest-ranked model that fits this computer (the smallest if none does)."""
    models = models or load()
    if hw.apple_silicon:
        models = [m for m in models if m.mlx_repo or m.gguf_repo]
    else:
        models = [m for m in models if m.gguf_repo]
    fits = [m for m in models if m.size_gb <= budget_gb(hw, gpu_engine)]
    return max(fits, key=lambda m: (m.rank, m.size_gb)) if fits else models[0]
