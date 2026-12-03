"""FNT-AI's own engine: runs a model file from the models folder (~/.fnt/assistant/models/llm) inside FNT, with no
other program.

llama.cpp (the llama-cpp-python package) does the arithmetic on the GGUF model file from Hugging Face; this module
does what a model server would otherwise do:
- formats the conversation with the model's own chat template (stored inside the GGUF);
- streams the answer, hiding the model's private reasoning (<think>...</think>) and its tool requests;
- picks the tool requests out of the text. Qwen3 (and other Hermes-style models) ask for a tool as
      <tool_call>{"name": "run_fnt", "arguments": {"command": "fed check protocol.yaml"}}</tool_call>
- downloads models from Hugging Face into the models folder (resuming an interrupted download).

It has the same methods as engine_mlx.MLX (version, models, pull, prepare, chat, release), so the agent and the
window work with either. The loaded model is kept between requests, and llama.cpp reuses the part of the
conversation it has already read, so only the first request after loading is slow.
"""

import json
import os
import re
import threading

import requests

from fnt.assistant import catalog, models_dir
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.S)
# Hidden from the screen: reasoning, tool calls, Qwen3-Coder's bare <function=...> blocks (it often leaves out the
# opening <tool_call>) and a stray closing tag (an empty end: dropped on its own).
_HIDDEN = {"<think>": "</think>", "<tool_call>": "</tool_call>", "<function=": "</function>", "</tool_call>": "",
           "</think>": ""}


def opens_thinking(prompt):
    """The chat template itself opened the reasoning (Qwen3.5 and later end the prompt with <think>): the reply
    starts inside it, without the tag."""
    return prompt.rstrip().endswith("<think>")
CLOSE_THINK = "\n</think>\n\n"                       # appended when reasoning runs past its budget


def _thinking(text):
    """Inside an unfinished <think> block (a prompt with thinking on leaves the model to open it)."""
    return "<think>" in text and "</think>" not in text


class _Visible:
    """Passes streamed text on, minus anything inside <think> or <tool_call> (tags may arrive split in pieces)."""

    def __init__(self, emit):
        self.emit, self.buf, self.inside, self.started = emit, "", None, False

    def _out(self, text):
        if not self.started:
            text = text.lstrip()
            self.started = bool(text)
        if text and self.emit:
            self.emit(text)

    def feed(self, text):
        self.buf += text
        while self.buf:
            if self.inside:
                end = _HIDDEN[self.inside]
                i = self.buf.find(end)
                if i < 0 and not end:
                    i = 0
                if i < 0:
                    self.buf = self.buf[-(len(end) - 1):]
                    return
                self.buf, self.inside = self.buf[i + len(end):], None
                continue
            i = self.buf.find("<")
            if i < 0:
                self._out(self.buf)
                self.buf = ""
                return
            if i:
                self._out(self.buf[:i])
                self.buf = self.buf[i:]
            start = next((s for s in _HIDDEN if self.buf.startswith(s)), None)
            if start:
                self.inside, self.buf = start, self.buf[len(start):]
            elif any(s.startswith(self.buf) for s in _HIDDEN):
                return                                    # maybe the start of a tag: wait for more
            else:
                self._out(self.buf[0])
                self.buf = self.buf[1:]

    def close(self):
        if not self.inside and self.buf:
            self._out(self.buf)


_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
# <parameter=ARG>value</parameter>; models drift to <name=ARG>…</name> and the like, so any tag of that shape counts
_XML_PARAM = re.compile(r"<(\w+)=([^>\s]+)>\n?(.*?)\n?(?:</\1>|(?=<\w+=)|$)", re.S)


def _xml_call(raw):
    """Qwen3-Coder's tool call: <function=NAME><parameter=ARG>value</parameter>...</function> (values are text).
    None when it never closed: a reply cut off mid-call (out of tokens) must not run half an edit."""
    m = _XML_FUNCTION.search(raw)
    if not m or "</function>" not in raw[m.start():]:
        return None
    return {"name": m.group(1), "arguments": {k: v for _tag, k, v in _XML_PARAM.findall(m.group(2))}}


_GLM_ARG = re.compile(r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def _glm_call(raw):
    """GLM's tool call: NAME<arg_key>k</arg_key><arg_value>v</arg_value>... (inside <tool_call>); None if it isn't one."""
    name, _, rest = raw.strip().partition("<arg_key>")
    name = name.strip()
    if not name or not re.fullmatch(r"[\w.-]+", name):
        return None
    return {"name": name, "arguments": {k: v for k, v in _GLM_ARG.findall("<arg_key>" + rest)} if rest else {}}


def parse(text):
    """(answer text, tool calls) from a raw model reply. Tool calls come as JSON inside <tool_call> (Qwen3, Hermes),
    as Qwen3-Coder's XML (<function=...>), or as GLM's NAME<arg_key>…</arg_key><arg_value>…</arg_value>."""
    calls = []
    rest = _TOOL_CALL.sub("", text)
    bare = [m.group(0) for m in _XML_FUNCTION.finditer(rest)]       # <function=...> without its <tool_call>
    for raw in _TOOL_CALL.findall(text) + bare:
        try:
            if raw.lstrip().startswith("<function="):
                obj = _xml_call(raw)
            elif raw.lstrip().startswith(("{", "[")):
                obj = json.loads(raw)
            else:
                obj = _glm_call(raw)
        except ValueError:
            continue
        if obj is None:
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"command": args}
        calls.append({"function": {"name": obj.get("name", ""), "arguments": args}})
    answer = _XML_FUNCTION.sub("", _TOOL_CALL.sub("", _THINK.sub("", text)))
    answer = answer.replace("</tool_call>", "").replace("</think>", "").strip()
    return answer, calls


_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def gguf_parts(file):
    """Every part's file name for a model split in parts ("x-00001-of-00003.gguf" -> the three), else (file,).
    llama.cpp is given the first part and finds the rest beside it."""
    m = _SPLIT.search(file or "")
    if not m:
        return (file,)
    n = int(m.group(2))
    return tuple(f"{file[:m.start()]}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1))


def _chatml(messages, think):
    """Fallback formatting (ChatML, Qwen's) for a model file without a chat template."""
    out = []
    for m in messages:
        content = m.get("content") or ""
        for c in m.get("tool_calls") or []:
            content += "\n<tool_call>\n" + json.dumps({"name": c["function"]["name"],
                                                       "arguments": c["function"]["arguments"]}) + "\n</tool_call>"
        role = m["role"]
        if role == "tool":
            role, content = "user", f"<tool_response>\n{content}\n</tool_response>"
        out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    out.append("<|im_start|>assistant\n" + ("" if think else "<think>\n\n</think>\n\n"))
    return "".join(out)


def gpu_offload():
    """True when the installed llama.cpp was built for a GPU (CUDA, Metal...); the plain CPU build runs on the CPU."""
    try:
        import llama_cpp
        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:  # noqa: BLE001 — not installed, or an old build without the call
        return False


def default_gpu_layers(path):
    """-1 (the whole model on the GPU) on Apple Silicon, or on an NVIDIA card with room for the whole file when
    llama.cpp was built for it; else 0 (the CPU). A GPU busy with another FNT run (MAD, Mask Tracker) has no room,
    so the model stays on the CPU then."""
    import platform
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return -1
    if not gpu_offload():
        return 0
    from fnt.assistant import hardware
    hw = hardware.detect()
    size_gb = os.path.getsize(path) / 1e9 if os.path.exists(path) else 1e9
    return -1 if hw.gpu and hw.vram_gb >= size_gb * 1.2 + 0.5 else 0


class BuiltIn:
    _lock = threading.Lock()
    _loaded = {}                                         # model name -> Llama, shared by every window and chat

    engine = "gguf"                                      # what the model browser lists for it

    def __init__(self, folder=None, n_ctx=16384, gpu_layers=None, threads=None):
        self.dir, self.n_ctx = folder or os.path.join(models_dir(), "llm"), n_ctx
        self.gpu_layers, self.threads = gpu_layers, threads
        self.on_gpu = False                               # the loaded model runs (partly) on a GPU

    # ------------------------------------------------------------- the same face as backend.Ollama
    def version(self):
        """'llama.cpp <version>', or None when llama-cpp-python is not installed."""
        try:
            import llama_cpp
        except ImportError:
            return None
        return f"llama.cpp {llama_cpp.__version__}"

    def _file(self, name):
        m = catalog.by_name(name)
        return os.path.join(self.dir, m.gguf_file if m and m.gguf_file else f"{name}.gguf")

    def models(self):
        """The models downloaded here: models.toml's (every part of a split one), then loose .gguf files."""
        if not os.path.isdir(self.dir):
            return []
        names = [m.name for m in catalog.load() if m.gguf_file
                 and all(os.path.exists(os.path.join(self.dir, p)) for p in gguf_parts(m.gguf_file))]
        known = {os.path.basename(catalog.by_name(n).gguf_file) for n in names}
        files = {f for f in os.listdir(self.dir) if f.endswith(".gguf") and not _SPLIT.search(f)}
        return names + sorted(f[:-5] for f in files - known)

    def pull(self, name, progress=lambda status, done, total: None):
        """Download the model file (every part, for a model split in several) from Hugging Face into the models
        folder, resuming a partial download."""
        m = catalog.by_name(name)
        if m is None or not m.gguf_repo:
            raise ValueError(f"{name} has no Hugging Face file in models.toml")
        parts = gguf_parts(m.gguf_file)
        sizes = [0] * len(parts)
        for i, file in enumerate(parts):
            dest = os.path.join(self.dir, file)
            if os.path.exists(dest):
                sizes[i] = os.path.getsize(dest)
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            part = dest + ".part"
            have = os.path.getsize(part) if os.path.exists(part) else 0
            url = f"https://huggingface.co/{m.gguf_repo}/resolve/main/{file}"
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0                              # the server ignored the resume: start again
                sizes[i] = have + int(r.headers.get("Content-Length", 0))
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        progress("downloading", sum(sizes[:i]) + have,
                                 sum(sizes[:i + 1]) + int(m.size_gb * 1e9 * (len(parts) - i - 1) / len(parts)))
            os.replace(part, dest)
        progress("success", sum(sizes), sum(sizes))

    def release(self):
        """Let go of the loaded model and give the memory back."""
        with self._lock:
            self._loaded.clear()

    def prepare(self, name):
        """Load the model now (seconds to a minute), so the first question isn't the slow one."""
        self._llm(name)

    def chat(self, model, messages, tools=None, think=False, on_text=None, num_ctx=None, think_budget=None,
             check=None):
        """One assistant turn, streamed through on_text. With think and a think_budget (tokens), reasoning that
        runs past the budget is closed (</think>) and the model goes on to answer. check(), if given, is called for
        every token, hidden reasoning included; it raises to stop the turn (the Stop button, a time limit, heat)."""
        llm = self._llm(model)
        prompt = self._prompt(llm, messages, tools, think)
        sampling = dict(temperature=0.6, top_p=0.95) if think else dict(temperature=0.7, top_p=0.8)
        visible, raw, n = _Visible(on_text), [], 0
        budget = think_budget if think else None
        limit = 2048 + (budget or 0)                      # the answer's room besides any thinking (agent.REPLY_TOKENS)
        if opens_thinking(prompt):
            prompt = prompt.rstrip()[:-len("<think>")]           # the reply carries the tag, so it can be hidden
            raw.append("<think>\n")
            visible.feed("<think>\n")
        with self._lock:                                  # one generation at a time per process
            while True:
                cut = False
                for chunk in llm.create_completion(prompt + "".join(raw), max_tokens=max(1, limit - n), stream=True,
                                                   top_k=20, min_p=0.0, stop=["<|im_end|>", "<|endoftext|>"],
                                                   **sampling):
                    piece = chunk["choices"][0]["text"]
                    raw.append(piece)
                    if check:
                        check()
                    visible.feed(piece)
                    n += 1
                    if budget and n >= budget and _thinking("".join(raw)):
                        cut = True
                        break
                if not cut:
                    break
                raw.append(CLOSE_THINK)                   # reasoning over budget: close it and let it answer
                visible.feed(CLOSE_THINK)
                budget = None
        visible.close()
        answer, calls = parse("".join(raw))
        return {"role": "assistant", "content": answer, "tool_calls": calls}

    # ------------------------------------------------------------- internals
    def _llm(self, name):
        with self._lock:
            if name not in self._loaded:
                path = self._file(name)
                if not os.path.exists(path):
                    raise FileNotFoundError(f"{name} is not downloaded ({path})")
                from llama_cpp import Llama
                gpu = self.gpu_layers
                if gpu is None:
                    gpu = default_gpu_layers(path)
                self.on_gpu = gpu != 0
                self._loaded.clear()                      # one model in memory at a time
                self._loaded[name] = Llama(model_path=path, n_ctx=self.n_ctx, n_gpu_layers=gpu,
                                           n_threads=self.threads or max(1, (os.cpu_count() or 2) // 2),
                                           verbose=False)
            return self._loaded[name]

    def _prompt(self, llm, messages, tools, think):
        template = llm.metadata.get("tokenizer.chat_template")
        if not template:
            return _chatml(messages, think)
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda v, indent=None, **_: json.dumps(v, ensure_ascii=False, indent=indent)

        def fail(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = fail
        return env.from_string(template).render(messages=messages, tools=tools, add_generation_prompt=True,
                                                enable_thinking=bool(think), bos_token="", eos_token="")
