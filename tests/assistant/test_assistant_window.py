"""The launcher's FNT-AI tab: set-up offers the next step, the chat shows calls and answers, and a change waits at
the Allow / Skip bar."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication([])


def _panel():
    from fnt.assistant.window import AssistantPanel
    return AssistantPanel()


INFO = {"hw": "test CPU · 16 GB RAM · no usable GPU", "pick": "qwen3-4b", "gpu_engine": False,
        "catalog": [("qwen3-1.7b", 1.7, ""), ("qwen3-4b", 2.3, "")]}


def test_setup_offers_install_then_download_then_chat():
    p = _panel()
    p._on_setup(dict(INFO, ready=False, why="not installed"))
    assert p.setup_btn.text() == "Install the engine" and not p.send_btn.isEnabled()
    p._on_setup(dict(INFO, ready=True, version="llama.cpp 0.3.36", have=[]))
    assert p.setup_btn.text() == "Download qwen3-4b (2.3 GB)" and p.model == "qwen3-4b"
    assert "pick for this computer" in p.model_box.itemText(p.model_box.findData("qwen3-4b"))
    p._on_setup(dict(INFO, ready=True, version="llama.cpp 0.3.36", have=["qwen3-4b"]))
    assert p.setup_btn.isHidden() and p.send_btn.isEnabled()
    assert "llama.cpp 0.3.36" in p.hw_label.text()


def test_chat_shows_calls_results_and_the_streamed_answer():
    p = _panel()
    p._add("user", "which models?")
    p._on_event("call", {"label": "fnt mad export --input D:/x --list-models", "kind": "read", "note": ""})
    p._on_event("result", {"label": "", "output": "m1: 10 files"})
    for piece in ("Two ", "models: `m1`"):
        p._on_event("text", piece)
    p._on_event("done", "Two models: `m1`")
    text = p.chat.toPlainText()
    assert "fnt mad export --input D:/x --list-models" in text and "m1: 10 files" in text
    assert text.count("Two models: m1") == 1
    p._on_event("refused", {"label": "mad delete", "why": "FNT-AI never deletes"})
    assert "Not run: mad delete: FNT-AI never deletes" in p.chat.toPlainText()


def test_a_change_waits_at_the_allow_bar():
    p = _panel()

    class Worker:
        said = None

        def answer(self, ok):
            Worker.said = ok
    p.worker = Worker()
    p._ask_ok("fnt mask-tracker track --videos E:/v --redo", "replaces existing results (--redo)")
    assert not p.ok_bar.isHidden() and "--redo" in p.ok_label.text()
    p.allow_btn.click()
    assert Worker.said is True and p.ok_bar.isHidden()


def test_the_working_folder_is_remembered(tmp_path):
    import fnt.assistant as A
    p = _panel()
    p._set_folder(str(tmp_path))
    assert p.folder == str(tmp_path) and A.load_settings()["folder"] == str(tmp_path)
    p._set_folder(str(tmp_path / "missing"))
    assert p.folder == str(tmp_path)
