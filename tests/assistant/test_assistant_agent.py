"""FNT-AI's conversation loop with a scripted model: what runs at once, what waits for the user, what is refused,
what is logged; background jobs; and the eval scoring."""
import json
import os
import sys
import time

from assistant_helpers import ScriptedBackend, call, tiny_knowledge
from fnt.assistant import evals, jobs, toolbox
from fnt.assistant.agent import Agent, proposed_read, salvage


def _agent(replies, tmp_path, approve=lambda label, note: False, ran=None):
    ran = [] if ran is None else ran

    def run_call(c):
        ran.append((c.name, c.label, c.kind))
        return "(ran)" if c.argv is not None else c.run()
    backend = ScriptedBackend(replies)
    return Agent(backend, "m", tiny_knowledge(), approve=approve, folder=str(tmp_path), log_dir=str(tmp_path / "logs"),
                 run_call=run_call), backend, ran


def _log(tmp_path):
    (path,) = (tmp_path / "logs").iterdir()
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_a_read_command_runs_at_once_and_the_answer_follows(tmp_path):
    asked = []
    agent, backend, ran = _agent([{"tool_calls": [call("run_fnt", command="audio export --input D:/x --list-models")]},
                                  "Two models: m1 and m2."], tmp_path,
                                 approve=lambda label, note: asked.append(label) or True)
    events = []
    assert agent.ask("which models?", lambda k, d: events.append(k)) == "Two models: m1 and m2."
    assert ran == [("run_fnt", "fnt audio export --input D:/x --list-models", "read")] and asked == []
    assert backend.sent[1][-1] == {"role": "tool", "tool_name": "run_fnt", "content": "(ran)"}
    assert [e["event"] for e in _log(tmp_path)] == ["request", "call", "result", "answer"]
    assert "call" in events and events[-1] == "done"


def test_a_change_waits_for_the_user_and_a_no_runs_nothing(tmp_path):
    asked = []
    agent, backend, ran = _agent([{"tool_calls": [call("run_fnt", command="audio analyze --model m --overwrite")]},
                                  "OK, not run."], tmp_path,
                                 approve=lambda label, note: asked.append((label, note)) or False)
    agent.ask("redo the analysis")
    assert asked == [("fnt audio analyze --model m --overwrite", "replaces existing results (--overwrite)")]
    assert ran == []
    assert backend.sent[1][-1]["content"] == "Declined by the user; it was not run."
    log = _log(tmp_path)
    assert [e["event"] for e in log][:4] == ["request", "call", "declined", "answer"]
    assert log[1]["verdict"] == "ask" and log[1]["kind"] == "change"


def test_deleting_and_mistaken_commands_are_refused_with_a_reason(tmp_path):
    agent, backend, ran = _agent([{"tool_calls": [call("run_fnt", command="audio delete-runs D:/old")]},
                                  {"tool_calls": [call("run_fnt", command="audio analyze --input D:/x")]},
                                  {"tool_calls": [call("shell", command="rm -rf D:/x")]},
                                  "I can't delete anything."], tmp_path, approve=lambda label, note: True)
    refused = []
    agent.ask("clean up", lambda k, d: refused.append(d["why"]) if k == "refused" else None)
    assert ran == []
    assert "never deletes" in refused[0] and "needs --model" in refused[1] and "no tool called 'shell'" in refused[2]


def test_the_same_failing_step_three_times_ends_the_request(tmp_path):
    bad = {"tool_calls": [call("run_fnt", command="audio analyze --input D:/x")]}
    agent, _, _ = _agent([bad, bad, bad, "never reached"], tmp_path)
    assert agent.ask("go").startswith("(stopped: the same step failed 3 times")


def test_a_command_written_as_text_is_taken_as_the_call_it_meant():
    specs = tiny_knowledge().specs
    assert salvage("audio export --input D:/x", specs)["function"]["arguments"]["command"] == "audio export --input D:/x"
    assert salvage('run_fnt\n{"command": "grid T1"}', specs)["function"]["arguments"]["command"] == "grid T1"
    assert salvage("Here is a longer answer about grids.", specs) is None
    proposal = "To list them, run:\n```\naudio export --input D:/x --list-models\n```\nThat prints them."
    assert proposed_read(proposal, specs)["function"]["arguments"]["command"] == \
        "audio export --input D:/x --list-models"
    assert proposed_read("Run `audio analyze --model m` to start.", specs) is None        # writes: left to the user
    assert proposed_read("Run `audio export --input <folder> --list-models`.", specs) is None   # a placeholder


def test_a_proposed_read_command_is_run_once_and_answered_from(tmp_path):
    agent, backend, ran = _agent(["Use `audio export --input D:/x --list-models` to see them.",
                                  "They are m1 and m2.", ], tmp_path)
    assert agent.ask("which models?") == "They are m1 and m2."
    assert ran == [("run_fnt", "fnt audio export --input D:/x --list-models", "read")]


def test_a_command_line_called_as_a_tool_becomes_the_command_it_meant(tmp_path):
    specs = tiny_knowledge().specs
    assert toolbox.as_command("audio", {"command": "export --input D:/x"}, specs) == "audio export --input D:/x"
    assert toolbox.as_command("audio analyze", {"model": "D:/m", "threshold": 0.7, "dry_run": True}, specs) == \
        "audio analyze --model D:/m --threshold 0.7 --dry-run"
    assert toolbox.as_command("grid", {"trial": "E:/my trial", "days": 3}, specs) == 'grid "E:/my trial" --days 3'
    assert toolbox.as_command("shell", {"command": "rm x"}, specs) is None
    agent, _, ran = _agent([{"tool_calls": [call("audio", command="export --input D:/x --list-models")]}, "done"],
                           tmp_path)
    agent.ask("which models?")
    assert ran == [("run_fnt", "fnt audio export --input D:/x --list-models", "read")]


def test_saying_it_ran_something_it_never_ran_gets_one_nudge(tmp_path):
    agent, backend, ran = _agent(["The analysis has been started.",
                                  {"tool_calls": [call("run_fnt", command="audio export --input D:/x")]},
                                  "Exported."], tmp_path, approve=lambda label, note: True)
    assert agent.ask("export D:/x") == "Exported."
    assert ran == [("run_fnt", "fnt audio export --input D:/x", "change")]
    assert "nothing was run" in backend.sent[1][-1]["content"]
    agent, backend, _ = _agent(["It has been stopped.", "It has been stopped."], tmp_path)
    assert agent.ask("stop it") == "It has been stopped."                     # one nudge only, then it answers
    assert len(backend.sent) == 2


def test_a_positional_given_as_a_flag_is_explained():
    import pytest
    from fnt.assistant import commands
    with pytest.raises(commands.CommandError, match="TRIAL WITHOUT a flag"):
        commands.classify(["grid", "--trial", "E:/t"], tiny_knowledge().specs)


def test_help_docs_and_folders_answer_from_the_pack_and_disk(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x" * 2048)
    (tmp_path / "sub").mkdir()
    k = tiny_knowledge()
    run = lambda name, **a: toolbox.Call(call(name, **a), k, str(tmp_path)).run()  # noqa: E731
    assert "--model MODEL" in run("fnt_help", command="audio analyze")
    assert run("search_docs", query="detect calls wav").startswith("[docs/audio.md")
    listing = run("list_folder", pattern="*.wav")
    assert "a.wav  (2.0 KB)" in listing and "sub/" not in listing
    assert "sub/" in run("list_folder")
    assert run("list_folder", path=str(tmp_path / "nope")).startswith("(failed)")
    assert toolbox.decide("read") == "run" and toolbox.decide("open") == "run" and toolbox.decide("change") == "ask"


def test_a_job_runs_in_the_background_and_its_log_is_read(tmp_path):
    meta = jobs.start([sys.executable, "-c", "print('hello from the job')"], "fnt say hello", str(tmp_path))
    meta = jobs.wait(meta, 60)
    assert meta["exit_code"] == 0 and jobs.state(meta) == "finished"
    assert "hello from the job" in jobs.tail(meta)
    assert "finished" in jobs.describe(meta["id"]) and meta["id"] in jobs.describe()
    slow = jobs.start([sys.executable, "-c", "import time; time.sleep(60)"], "fnt wait", str(tmp_path))
    end = time.monotonic() + 30
    while (jobs.read(slow["id"]) or {}).get("pid") is None and time.monotonic() < end:
        time.sleep(0.2)
    assert jobs.state(jobs.read(slow["id"])) == "running"
    assert jobs.stop(slow["id"]).startswith("Stopped")
    assert jobs.state(jobs.read(slow["id"])) == "stopped"


def test_eval_scores():
    task = {"expect": "audio analyze", "needs": ["--model", "D:/m", "--input", "D:/x"]}
    assert evals.score(task, [["audio", "analyze", "--model", "D:\\m\\", "--input=D:/x"]], "")["score"] == 1.0
    assert evals.score(task, [["audio", "analyze", "--model", "D:/m"]], "")["score"] == 0.5
    assert evals.score(task, [["audio", "export"]], "")["score"] == 0.0
    assert evals.score(task, [], "I would run it")["score"] == 0.0
    assert evals.score({"expect": "none", "answer_has": ["flat"]}, [], "Flat-field divides...")["score"] == 1.0
    assert evals.score({"expect": "none"}, [["audio", "analyze"]], "")["score"] == 0.0
    assert evals.score({"expect": "ask"}, [], "Which folder?")["score"] == 1.0


def test_an_eval_task_runs_without_running_anything(tmp_path):
    backend = ScriptedBackend([{"tool_calls": [call("fnt_help", command="audio analyze")]},
                               {"tool_calls": [call("run_fnt", command="audio analyze --model D:/m --input D:/x")]},
                               "Started."])
    r = evals.run_task({"id": "t", "request": "analyze D:/x with D:/m", "expect": "audio analyze",
                        "needs": ["--model", "D:/m", "--input", "D:/x"]}, backend, "m", tiny_knowledge())
    assert r["score"] == 1.0 and r["command"] == "fnt audio analyze --model D:/m --input D:/x" and r["steps"] == 2


def test_the_shipped_eval_set_names_real_commands():
    from fnt.assistant import clis
    tasks = evals.load_tasks()
    assert 30 <= len(tasks) <= 50 and len({t["id"] for t in tasks}) == len(tasks)
    names = {c.name for c in clis.CLIS}
    for t in tasks:
        assert t["expect"] in ("none", "ask") or t["expect"].split()[0] in names, t["id"]
