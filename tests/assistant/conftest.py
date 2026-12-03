"""FNT-AI's tests never touch the real ~/.fnt/assistant: settings, logs and jobs go to a throwaway folder."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def assistant_home(tmp_path, monkeypatch):
    import fnt.assistant as A
    from fnt.assistant import jobs
    home = tmp_path / "fnt_assistant"
    monkeypatch.setattr(A, "HOME", str(home))
    monkeypatch.setattr(A, "LOGS", str(home / "logs"))
    monkeypatch.setattr(A, "JOBS", str(home / "jobs"))
    monkeypatch.setattr(A, "SETTINGS", str(home / "settings.json"))
    monkeypatch.setattr(jobs, "JOBS", str(home / "jobs"))
    monkeypatch.delenv("FNT_ASSISTANT_PACK", raising=False)
    monkeypatch.delenv("FNT_ASSISTANT_MODELS", raising=False)
    return home
