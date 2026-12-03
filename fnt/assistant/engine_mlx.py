"""Apple's MLX engine, for FNT-AI on Apple Silicon: the same methods as engine.BuiltIn (version, models, pull,
prepare, chat, release), with the models from Hugging Face's mlx-community in the models folder
(~/.fnt/assistant/models/mlx/<name>).

MLX (the mlx-lm package) runs the model on the Mac's GPU straight from its unified memory, faster than llama.cpp on
the same Mac. The conversation is formatted by the model's own chat template (from its tokenizer); the model writes
Qwen3-style text either way, so engine._Visible streams it (hiding <think> and <tool_call>) and engine.parse picks
out the tool requests.

One model stays loaded, with a prompt cache: each request reads only what is new since the last one, so the system
prompt and the earlier turns are read once. When the conversation changes further back (a new chat, a turn
re-worded by the template), the cache is cut back to where it still matches.
"""

import importlib.util
import os
from collections import OrderedDict
import platform
import threading
import time

from fnt.assistant import catalog, models_dir
from fnt.assistant.engine import CLOSE_THINK, _thinking, _Visible, opens_thinking, parse


def available():
    """True on Apple Silicon with mlx-lm installed."""
    return (platform.system() == "Darwin" and platform.machine() == "arm64"
            and importlib.util.find_spec("mlx_lm") is not None)


def _complete(path):
    """A model folder holds config.json and every weight file its index names (a partial download does not)."""
    import json
    if not os.path.exists(os.path.join(path, "config.json")):
        return False
    index = os.path.join(path, "model.safetensors.index.json")
    if not os.path.exists(index):
        return os.path.exists(os.path.join(path, "model.safetensors"))
    with open(index, encoding="utf-8") as f:
        files = set(json.load(f).get("weight_map", {}).values())
    return all(os.path.exists(os.path.join(path, w)) for w in files)


def _size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
               if os.path.exists(os.path.join(d, f)))


def _common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class _Slot:
    """A loaded model, its tokenizer, and the prompt cache with the tokens it has read."""

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self.cache, self.tokens = None, []

    def offset(self):
        return getattr(self.cache[0], "offset", None) if self.cache else None

    def reuse(self, tokens):
        """The tokens the model still has to read; the cache is cut back to the part `tokens` shares with it."""
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
        if self.cache is None or self.offset() != len(self.tokens):
            self.cache, self.tokens = make_prompt_cache(self.model), []
        n = min(_common(self.tokens, tokens), len(tokens) - 1)       # always read at least one token
        extra = len(self.tokens) - n
        if extra and not (can_trim_prompt_cache(self.cache) and trim_prompt_cache(self.cache, extra) == extra):
            self.cache, n = make_prompt_cache(self.model), 0
        self.tokens = list(tokens[:n])
        return list(tokens[n:])


class MLX:
    _lock = threading.Lock()
    _loaded = OrderedDict()                              # model name -> _Slot, shared by every window and chat
    MAX_LOADED = 2                                       # a front desk and its specialist; the least recent goes
    engine = "mlx"                                       # what the model browser lists for it

    on_gpu = True                                        # Apple Silicon: the GPU, from unified memory

    def __init__(self, folder=None, max_tokens=2048, n_ctx=32768):
        self.dir, self.max_tokens = folder or os.path.join(models_dir(), "mlx"), max_tokens
        self.n_ctx = n_ctx            # what the agent fits a request into (MLX itself has no fixed limit)
        self.stats = {}                                  # the last request: seconds to the first word, words/s

    # ------------------------------------------------------------- the same face as engine.BuiltIn
    def version(self):
        """'MLX <mlx-lm version>', or None when mlx-lm is not installed."""
        try:
            import mlx_lm
        except ImportError:
            return None
        return f"MLX {mlx_lm.__version__}"

    def models(self):
        if not os.path.isdir(self.dir):
            return []
        here = {d for d in os.listdir(self.dir) if _complete(os.path.join(self.dir, d))}
        names = [m.name for m in catalog.load() if m.name in here]
        return names + sorted(here - set(names))

    def pull(self, name, progress=lambda status, done, total: None):
        """Download the model from Hugging Face into the models folder's mlx/<name> (an interrupted download
        resumes)."""
        m = catalog.by_name(name)
        if m is None or not m.mlx_repo:
            raise ValueError(f"{name} has no MLX repository in models.toml")
        from huggingface_hub import HfApi, snapshot_download
        dest = os.path.join(self.dir, name)
        total = sum(s.size or 0 for s in HfApi().model_info(m.mlx_repo, files_metadata=True).siblings)
        done, failed = threading.Event(), []

        def fetch():
            try:
                snapshot_download(m.mlx_repo, local_dir=dest)
            except Exception as e:  # noqa: BLE001 — handed to the caller below
                failed.append(e)
            finally:
                done.set()
        threading.Thread(target=fetch, daemon=True).start()
        while not done.wait(0.5):
            progress("downloading", min(_size(dest), total), total)
        if failed:
            raise failed[0]
        progress("success", total, total)

    def prepare(self, name):
        """Load the model now (seconds), so the first question isn't the slow one."""
        with self._lock:
            self._slot(name)

    def chat(self, model, messages, tools=None, think=False, on_text=None, num_ctx=None, think_budget=None,
             check=None):
        """One assistant turn, streamed through on_text. With think and a think_budget (tokens), reasoning that
        runs past the budget is closed (</think>) and the model goes on to answer. check(), if given, is called for
        every token, hidden reasoning included; it raises to stop the turn (the Stop button, a time limit, heat)."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        sampler = (make_sampler(temp=0.6, top_p=0.95, top_k=20) if think
                   else make_sampler(temp=0.7, top_p=0.8, top_k=20))
        visible, raw, made, last = _Visible(on_text), [], [], None
        with self._lock:                                  # one generation at a time per process
            slot = self._slot(model)
            prompt = slot.tokenizer.apply_chat_template(messages, tools=tools or None, add_generation_prompt=True,
                                                        enable_thinking=bool(think), tokenize=False)
            if opens_thinking(prompt):                    # the reply starts inside <think>: say so, to hide it
                raw.append("<think>\n")
                visible.feed("<think>\n")
            tokens = slot.tokenizer.encode(prompt, add_special_tokens=False)
            full, budget, read = tokens, (think_budget if think else None), None
            limit = self.max_tokens + (budget or 0)       # the answer's room besides any thinking
            t0, first = time.perf_counter(), None
            while True:
                todo = slot.reuse(full)
                read = len(todo) if read is None else read
                this, cut = [], False
                for r in stream_generate(slot.model, slot.tokenizer, todo, max_tokens=max(1, limit - len(made)),
                                         sampler=sampler, prompt_cache=slot.cache):
                    this.append(r.token)
                    raw.append(r.text)
                    if check:
                        check()
                    if first is None and r.text.strip():
                        first = time.perf_counter() - t0
                    visible.feed(r.text)
                    last = r
                    if budget and _thinking("".join(raw)) and len(made) + len(this) >= budget:
                        cut = True
                        break
                # the cache has read the prompt and the reply, usually its end-of-turn token too
                slot.tokens = (full + this)[:slot.offset() or 0]
                made += this
                if not cut:
                    break
                raw.append(CLOSE_THINK)                      # reasoning over budget: close it and let it answer
                visible.feed(CLOSE_THINK)
                full = full + this + slot.tokenizer.encode(CLOSE_THINK, add_special_tokens=False)
                budget = None
        visible.close()
        if last is not None:
            took = time.perf_counter() - t0
            self.stats = {"prompt_tokens": len(tokens), "read_tokens": read, "first_word_s": first,
                          "reply_tokens": len(made), "tokens_per_s": last.generation_tps,
                          "words_per_s": len("".join(raw).split()) / max(took - (first or 0), 1e-6)}
        answer, calls = parse("".join(raw))
        return {"role": "assistant", "content": answer, "tool_calls": calls}

    def release(self):
        """Let go of every loaded model and give the memory back (the bench does, between models)."""
        with self._lock:
            self._loaded.clear()
        import gc
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:  # noqa: BLE001 — an older MLX: the memory goes back when it's next needed
            pass

    # ------------------------------------------------------------- internals
    def _slot(self, name):
        """The loaded model (call with the lock held)."""
        if name not in self._loaded:
            path = os.path.join(self.dir, name)
            if not _complete(path):
                raise FileNotFoundError(f"{name} is not downloaded ({path})")
            from mlx_lm import load
            while len(self._loaded) >= self.MAX_LOADED:
                self._loaded.popitem(last=False)
            self._loaded[name] = _Slot(*load(path))
        self._loaded.move_to_end(name)
        return self._loaded[name]
