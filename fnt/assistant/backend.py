"""Which engine runs the model.

On Apple Silicon with mlx-lm installed FNT-AI has two engines (Both): Apple's MLX (engine_mlx.MLX) for models with
an MLX build, and llama.cpp (engine.BuiltIn) for GGUF files. Elsewhere it is llama.cpp. "engine" in
~/.fnt/assistant/settings.json overrides the choice: "mlx" for MLX alone, "llamacpp" for llama.cpp alone. Either way
everything stays on this computer.
"""

from fnt.assistant import catalog


def make_backend(prefs=None):
    from fnt.assistant import load_settings
    from fnt.assistant.engine import BuiltIn
    prefs = load_settings() if prefs is None else prefs
    gguf = BuiltIn(gpu_layers=prefs.get("gpu_layers"), threads=prefs.get("threads"))
    if prefs.get("engine") != "llamacpp":
        from fnt.assistant import engine_mlx
        if engine_mlx.available():
            return engine_mlx.MLX() if prefs.get("engine") == "mlx" else Both(engine_mlx.MLX(), gguf)
    return gguf


def engine_ready():
    """(ready, what is missing): llama-cpp-python (or mlx-lm on Apple Silicon) is installed."""
    import importlib.util
    from fnt.assistant import engine_mlx
    if importlib.util.find_spec("llama_cpp") is not None or engine_mlx.available():
        return True, ""
    return False, "the model engine (llama-cpp-python) is not installed"


class Both:
    """MLX and llama.cpp behind one face: each model goes to the engine that has it downloaded, else the one
    models.toml names a repository for (MLX first, as it is faster on a Mac)."""
    engine = "both"

    def __init__(self, mlx, gguf):
        self.mlx, self.gguf = mlx, gguf
        self.last = mlx

    @property
    def stats(self):
        return getattr(self.last, "stats", {})

    @property
    def on_gpu(self):
        return getattr(self.last, "on_gpu", False)

    def version(self):
        found = [v for v in (self.mlx.version(), self.gguf.version()) if v]
        return " · ".join(found) or None

    def models(self):
        mlx = self.mlx.models()
        return mlx + [n for n in self.gguf.models() if n not in mlx]

    def engine_for(self, name):
        if name in self.mlx.models():
            return self.mlx
        if name in self.gguf.models():
            return self.gguf
        m = catalog.by_name(name)
        return self.gguf if m and m.gguf_repo and not m.mlx_repo else self.mlx

    def pull(self, name, progress=lambda status, done, total: None):
        return self.engine_for(name).pull(name, progress)

    def _switch(self, name):
        e = self.engine_for(name)
        if e is not self.last:
            getattr(self.last, "release", lambda: None)()
        self.last = e
        return e

    def prepare(self, name):
        return self._switch(name).prepare(name)

    def chat(self, model, messages, **kw):
        return self._switch(model).chat(model, messages, **kw)

    def release(self):
        for e in (self.mlx, self.gguf):
            getattr(e, "release", lambda: None)()
