# Command line

Most FNT tools also run from a terminal:

```bash
fnt --help                    # the commands
fnt mask-tracker --help       # one command
fnt mask-tracker track --help # one of its parts
```

| Command | Does |
|---|---|
| `fnt mad` | Mask Audio Detector: detect calls, train, export ([MAD](../mad/overview.md)) |
| `fnt compress-wavs` | smaller copies of wavs |
| `fnt mask-tracker` | frames, prediction, tracking, flat-field, chases, behaviour ([Mask Tracker](mask-tracker.md)) |
| `fnt mtt-counts`, `mtt-identity`, `mtt-floor`, `mtt-midline` | after tracking: counts per zone, names, floor plane, midlines |
| `fnt behavior-review`, `fnt fusion-view` | review behaviour bouts; cameras, RFID and UWB on one timeline |
| `fnt video-preprocessing`, `video-trim`, `camera-grid`, `tracked-grid`, `avi-recovery` | [video processing](video-processing.md) |
| `fnt sleap-roi` | time in regions from SLEAP tracks |
| `fnt uwb export` | export UWB databases with their saved settings ([UWB](uwb.md#from-the-command-line)) |
| `fnt rfid run` | process an RFID dataset with saved settings ([RFID](rfid.md#from-the-command-line)) |
| `fnt photometry` | fiber photometry |
| `fnt fed` | FED3 protocols |
| `fnt assistant` | [FNT-AI](assistant.md) |

## What every command shares

**Exit codes.** 0: all done. 1: something failed, and the output says what. 2: the command
could not start (a wrong flag, a file that isn't there). A queue can rely on them:

```bat
fnt photometry process D:\photometry\day1 || pause
```

**Errors.** A missing or locked file is one line. `FNT_TRACEBACK=1` shows where in the code
it happened. A misspelt flag stops the command, also for the ones that open a window.

**Live preview.** Commands that work through pictures or data show a window with what they
are doing. `--live-preview off` runs without it; `FNT_LIVE_PREVIEW=off` turns it off for a
whole session. Closing the window does not stop the run.
