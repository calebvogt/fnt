"""FNT-AI's pieces that need no model: reading tool calls out of a reply, checking and sorting FNT commands, the
knowledge pack and its search, the model pick, and reading a real FNT command line's parser."""
import json
import os

import pytest

from assistant_helpers import tiny_knowledge, tiny_specs
from fnt.assistant import catalog, commands, engine, knowledge
from fnt.assistant.hardware import Hardware


# ------------------------------------------------------------------ the model's replies
def test_tool_calls_in_each_format_are_read_and_hidden():
    text = ('<think>which one?</think>Checking.\n<tool_call>\n{"name": "run_fnt", "arguments": '
            '{"command": "fed check p.yaml"}}\n</tool_call>')
    answer, calls = engine.parse(text)
    assert answer == "Checking."
    assert calls[0]["function"] == {"name": "run_fnt", "arguments": {"command": "fed check p.yaml"}}
    xml = "<tool_call>\n<function=run_fnt>\n<parameter=command>\nmad export --input D:/x\n</parameter>\n</function>\n</tool_call>"
    assert engine.parse(xml)[1][0]["function"]["arguments"] == {"command": "mad export --input D:/x"}
    glm = "<tool_call>fnt_help<arg_key>command</arg_key><arg_value>mad</arg_value></tool_call>"
    assert engine.parse(glm)[1][0]["function"] == {"name": "fnt_help", "arguments": {"command": "mad"}}
    cut = "<tool_call>\n<function=run_fnt>\n<parameter=command>\nmad"      # cut off mid-call: not run
    assert engine.parse(cut)[1] == []


def test_streamed_text_hides_reasoning_and_tool_calls_split_across_pieces():
    seen = []
    v = engine._Visible(seen.append)
    for piece in ["<thi", "nk>secret</th", "ink>Hello ", "<tool_", 'call>{"x":1}</tool_call>', " world"]:
        v.feed(piece)
    v.close()
    assert "".join(seen) == "Hello  world"


# ------------------------------------------------------------------ commands
def test_commands_are_checked_against_the_parser():
    specs = tiny_specs()
    ok = commands.parse('fnt audio analyze --model "D:/my model" --input D:/a D:/b --threshold 0.7')
    assert ok[:2] == ["audio", "analyze"] and "D:/my model" in ok
    assert commands.classify(ok, specs) == ("change", "")
    bad = [("audio analyse --model m", "no subcommand `analyse`"),
           ("audio analyze --input D:/x", "needs --model"),
           ("audio analyze --model m --bogus 1", "has no option --bogus"),
           ("audio analyze --model", "needs a value"),
           ("grid", "needs 1 argument"),
           ("video cut", "not an FNT command"),
           ("audio", "needs one of its subcommands")]
    for text, why in bad:
        with pytest.raises(commands.CommandError, match=why):
            commands.classify(commands.parse(text), specs)


def test_commands_are_sorted_by_what_they_may_do():
    specs = tiny_specs()
    kind = lambda text: commands.classify(commands.parse(text), specs)  # noqa: E731
    assert kind("audio analyze --model m --dry-run")[0] == "read"
    assert kind("audio export --input D:/x --list-models")[0] == "read"
    assert kind("audio --help")[0] == "read"
    assert kind("audio analyze --model m --overwrite") == ("change", "replaces existing results (--overwrite)")
    assert kind("audio analyze --mod m")[0] == "change"                  # argparse's unique prefixes are fine
    for deleting in ("audio delete-runs D:/old", "grid T1 --clear"):
        with pytest.raises(commands.CommandError, match="never deletes"):
            kind(deleting)


def test_windows_paths_and_python_m_forms_are_understood():
    assert commands.parse(r'fnt audio export --input D:\data\x') == ["audio", "export", "--input", r"D:\data\x"]
    assert commands.parse("python -m fnt.fed3.cli check p.yaml") == ["fed", "check", "p.yaml"]
    assert commands.render(["audio", "analyze", "--input", "D:/my recs"]) == 'fnt audio analyze --input "D:/my recs"'
    with pytest.raises(commands.CommandError, match="quotes"):
        commands.parse('audio analyze --model "D:/x')


def test_a_real_fnt_command_line_is_read_without_running_it():
    from fnt.assistant import clis
    spec = clis.spec_of(clis.BY_NAME["fed"])
    assert set(spec["commands"]) == {"check", "compile", "preview"}
    assert spec["commands"]["preview"]["usage"].startswith("fed preview")
    flags = {f for o in spec["commands"]["preview"]["options"] for f in o["flags"]}
    assert "--days" in flags
    assert commands.classify(["fed", "check", "p.yaml"], {"fed": spec}) == ("read", "")


def test_fnt_dispatches_a_command_line_from_the_terminal(capsys):
    from fnt.assistant import clis
    assert clis.dispatch(["not-a-cli"]) is None
    assert clis.dispatch(["fed", "--help"]) == 0
    assert "check" in capsys.readouterr().out


# ------------------------------------------------------------------ knowledge
def test_docs_are_cut_into_sections_and_searched(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "tool.md").write_text(
        "# Mask Tracker\nIntro.\n## Uneven lighting (flat-field)\nA lamp lights the centre; flat-field evens it.\n"
        "```bash\n# not a heading\nflatfield-build --project P\n```\n## Exits\nOpenings in the wall.\n", "utf-8")
    (tmp_path / "AGENTS.md").write_text("# Agents\nKeep the license.\n", "utf-8")
    chunks = knowledge.doc_chunks(str(tmp_path))
    titles = [c["title"] for c in chunks]
    assert "Mask Tracker > Uneven lighting (flat-field)" in titles and "Agents" in titles
    assert any("# not a heading" in c["text"] for c in chunks)                 # fenced code stays whole
    k = tiny_knowledge(chunks)
    assert k.search("uneven lighting lamp")[0]["title"].endswith("(flat-field)")
    assert k.search("zzz-nothing") == []


def test_command_help_is_compact_and_names_subcommands():
    k = tiny_knowledge()
    assert "analyze" in k.command_help("audio") and "export" in k.command_help("audio")
    h = k.command_help("audio analyze")
    assert h.splitlines()[0].startswith("fnt audio analyze") and "--model MODEL" in h and "REQUIRED" in h
    assert "No command" in k.command_help("video")
    index = k.index().splitlines()
    assert index[0] == "audio: audio" and index[1].strip().startswith("audio analyze")
    assert any(line.startswith("grid TRIAL") for line in index)               # what it takes without a flag


def test_a_pinned_pack_is_used_as_it_is(tmp_path, monkeypatch):
    pack = {"format": 1, "fnt_version": "x", "clis": tiny_specs(), "chunks": []}
    path = knowledge.save(pack, str(tmp_path / "pack.json"))
    monkeypatch.setenv("FNT_ASSISTANT_PACK", path)
    assert knowledge.load_pack()["fnt_version"] == "x"
    assert json.load(open(path, encoding="utf-8"))["format"] == knowledge.FORMAT


# ------------------------------------------------------------------ the model for this computer
def test_the_pick_follows_the_hardware():
    laptop = Hardware("Windows", "cpu", 16, "", 0, False)
    gpu_pc = Hardware("Windows", "cpu", 32, "RTX 4090", 22, False)
    mac = Hardware("Darwin", "M2 Max", 64, "M2 Max", 64, True)
    assert catalog.recommend(laptop).name == "qwen3-4b"
    assert catalog.recommend(gpu_pc, gpu_engine=False).name == "qwen3-4b"     # a CPU build can't use the card
    assert catalog.recommend(gpu_pc, gpu_engine=True).size_gb <= 22 * 0.85
    assert catalog.recommend(mac).name == "qwen3.6-35b-a3b"
    assert catalog.recommend(Hardware("Linux", "c", 4, "", 0, False)).name == "qwen3-1.7b"
    assert all(m.gguf_repo and m.gguf_file for m in catalog.load())


def test_settings_live_in_the_assistant_home(assistant_home):
    import fnt.assistant as A
    assert A.save_settings(model="qwen3-4b", folder="D:/x")["model"] == "qwen3-4b"
    assert A.load_settings() == {"model": "qwen3-4b", "folder": "D:/x"}
    A.save_settings(folder=None)
    assert A.load_settings() == {"model": "qwen3-4b"}
    assert os.path.dirname(A.SETTINGS) == str(assistant_home)
