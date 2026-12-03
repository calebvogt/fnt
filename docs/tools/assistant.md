# FNT-AI (offline assistant)

!!! warning "Experimental"
    FNT-AI is a small language model running on your computer. It can choose
    the wrong command or the wrong option. It shows every command before
    anything that writes runs, checks each one against FNT's own options, and
    never deletes anything, but read what it proposes before you allow it.

FNT-AI is an optional assistant inside FNT. You ask in plain words, for example
*"detect the calls in D:/USV/trial3 with the model in D:/MAD/models/unet_v4"*.
FNT-AI writes the FNT command that does this, runs it once you allow it, and
tells you the result. Once the model is downloaded it works fully offline, for
example at a field site.

Open it from the **FNT-AI** tab of the FNT launcher, or from a terminal with
`fnt assistant`.

## Setting it up

The tab walks you through two steps:

1. **Install the engine.** The engine is llama.cpp (the `llama-cpp-python`
   package), plus Apple's MLX on Apple Silicon. It takes a few minutes, using
   prebuilt packages.
2. **Download a model.** FNT-AI picks one of Qwen's open models for your
   computer's memory:

    | Computer | Model |
    |---|---|
    | laptop or PC, CPU only | Qwen3-4B (2.3 GB) |
    | NVIDIA GPU (with llama.cpp built for CUDA) | the largest that fits the card's free memory |
    | Apple Silicon Mac | up to Qwen3.6-35B-A3B on 48 GB+ |

    The download resumes if it is interrupted. Models are kept in
    `~/.fnt/assistant/models`.

From a terminal, the same steps are:

```bash
pip install -e ".[assistant]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
fnt assistant pull            # the model picked for this computer
fnt assistant status          # what is installed, and the pick
```

On a Mac, use `.../whl/metal` in place of `.../whl/cpu`.

The installer app (FNT.exe) cannot install the engine itself. Use FNT-AI from a
pip installation of FNT.

## Asking

Set the **Folder** to where your data are; relative paths are taken from there.
Then ask. The chat shows each step FNT-AI takes, and each step falls in one of
three kinds:

| Kind | Examples | What happens |
|---|---|---|
| reads | `fed check`, `photometry info`, `mad export --list-models`, any `--dry-run`, looking up a command's options, searching the docs, listing a folder | runs at once |
| writes or runs long | `mad analyze`, `mask-tracker track`, `camera-grid` ... | waits at an **Allow / Skip** bar; once allowed it runs in the background as a *job* |
| deletes or clears | anything named delete/remove/purge, `--clear` | never run |

A job keeps running if you close the chat or FNT. Ask *"how is the job going?"*,
or run `fnt assistant jobs`. Each job's output is in
`~/.fnt/assistant/jobs/<id>.log`.

**Stop** (or Esc) ends a request. Every request, command, decision and result is
logged in `~/.fnt/assistant/logs/<date>.jsonl`.

FNT-AI shows each command as `fnt <command> ...`. You can run the same line in a
terminal yourself: `fnt mad analyze ...` is the same as
`python -m fnt.usv.usv_detector.cli analyze ...`.

## How it knows FNT

FNT-AI is not trained on FNT. It looks things up as it goes:

- **The command lines themselves.** Each FNT command line's argparse parser is
  read (without running anything), so FNT-AI's list of commands and options is
  always the installed FNT's. A command with an unknown option, or a missing
  required one, comes back to the model with the real option list before
  anything runs.
- **A knowledge pack.** It holds this documentation, every command's `--help`
  and the repository notes (`AGENTS.md`), cut into sections. It is searched
  offline with BM25 (word overlap, weighted by how rare a word is), so no
  second model is needed.
    - A release ships the pack with FNT.
    - In a source checkout, the pack is built on first use, and again whenever
      the docs or a command line change (about ten seconds), in
      `~/.fnt/assistant/pack/`.
    - `fnt assistant pack` builds it by hand. `fnt assistant search "words"`
      searches it the way FNT-AI does.

## Measuring it: the eval set

`fnt/assistant/evals/tasks.toml` holds 44 real FNT requests, each with the
command that answers it. They span MAD, Mask Tracker, video processing, FED3,
photometry and ABMA, plus requests FNT-AI must refuse or ask about.

```bash
fnt assistant eval                       # the model in use
fnt assistant eval qwen3-4b qwen3-8b     # compare models
```

Nothing is run during an eval. The first FNT command the model asks for is
recorded and scored:

- half a point for the right command;
- the other half when every required option and the user's paths are in it.

Results go to `~/.fnt/assistant/evals/<date_time>/`. Run the eval on every
release, and before switching the default model.

## Command line

| Command | What it does |
|---|---|
| `fnt assistant status` | this computer, the engine, the models here, the pick, the knowledge pack |
| `fnt assistant install` | install the engine (pip) |
| `fnt assistant pull [NAME]` | download a model (default: the pick) and use it |
| `fnt assistant use NAME` | switch to a downloaded model |
| `fnt assistant ask "..."` | one request in the terminal; `--folder`, `--yes` to run changes without asking |
| `fnt assistant chat` | a conversation in the terminal |
| `fnt assistant jobs [ID]` | the background jobs, or one job's log |
| `fnt assistant pack` / `search` | build / search the knowledge pack |
| `fnt assistant eval [MODEL ...]` | run the eval set |

Settings are kept in `~/.fnt/assistant/settings.json`:

- `model`: the model in use.
- `folder`: the working folder.
- `python`: the interpreter that runs FNT commands.
- `gpu_layers`: `-1` puts the whole model on the GPU, `0` keeps it on the CPU.
- `models_dir`: where the models are kept.
