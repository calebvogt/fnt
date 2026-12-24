# MAD Workflow — from a new project to a finished batch

This is the practical, step-by-step path. It says what to click and why, and
where the traps are. For *how the pieces work* (storage layout, the CSV columns,
the normalization rule, resume semantics) see the technical reference in
[`fnt/usv/usv_detector/MAD_README.md`](https://github.com/calebvogt/fnt/blob/dev/fnt/usv/usv_detector/MAD_README.md).

The loop you are running, end to end:

```
label a few calls → train → run on your labeled files → accept/reject
       ↑                                                       │
       └──── add breadth, retrain ◄──── evaluate ◄─────────────┘
                                          │
                                   good enough? → batch run over everything
```

Most of the time goes into the loop, not the batch. The batch is the easy part
once the model is right.

---

## 0. Before you start

Three checks, once per machine.

**GPU.** Open MAD and go to **Help ▸ Check GPU / CUDA setup…**. It should say
*GPU ready*. If it says PyTorch is CPU-only, it prints the exact `pip` command for
your driver — run it in the `fnt` env and restart. Do not skip this: on CPU,
inference runs at roughly realtime, which makes a 3,000-file batch a matter of
months rather than hours.

**Acoustic settings.** `nperseg / noverlap / nfft` and the dB range are fixed
for the life of a project and its models. The defaults (512 / 384 / 1024,
−100…−20 dB) are right for 250 kHz rodent USV recordings. Changing them later
means re-labeling, so decide now.

**Normalization.** `db_norm` is `fixed` by default. `per_file` normalizes each
recording to its own range and generalizes better across trials with different
gain and noise floors — but a label saved under one rule cannot be used under
the other, and training will refuse a mixed store. **Decide before you label.**
Reasonable default: stay `fixed`, get labeling breadth first, revisit if
cross-trial performance disappoints.

---

## 1. Create a project

**File ▸ New Project…** Pick a folder that will hold the project metadata,
the example store and the model checkpoints. It will *not* hold your audio.

A project references recordings where they already live, the way a SLEAP
project points at videos. That keeps projects small (kilobytes, not hundreds of
GB) and means one source of truth per recording. If you ever need a
self-contained copy — to archive it or hand it to someone — **File ▸ Pack
Project** copies the audio in.

---

## 2. Add audio

**Add Folder…** or **Add Files…** in the *Audio* panel. Add Folder offers the
whole subtree when there is one, which is what you want for a nested
`experiment / mic / day` layout.

Everything in the list is labelable, and **every confirmed call in the list
trains the model**. There is no separate training set to manage: if a recording
is in the list, its labels train; take it out and they stop.

Do not add your whole production set here. Add the handful you intend to label.
Large batches run through the **Folder** inference target in step 8, which never
touches this list.

A **⚠** row means the audio has moved or its drive is not mounted. Nothing is
broken — labels, the training store and saved detections are all fine, only
preview needs the file. **File ▸ Locate Missing Recordings…** repoints one file
and fixes every sibling that moved with it.

---

## 3. Label your first calls

Click a recording. Zoom with `↑`/`↓` or the wheel; pan with `←`/`→`. A 0.3–0.5 s
window is comfortable for USVs.

Three tools, one key each:

| Key | Tool | Use it for |
|---|---|---|
| **M** | SAM | Click a call, get a proposed mask. Right-click to add a negative point. This is the fast path. |
| **P** | Paint | Brush over pixels by hand. Wheel resizes the brush. |
| **E** | Eraser | Trim a proposal. |

**Enter** confirms the pending mask and saves it as a training example. With
more than one class it asks which; with one it does not (**Shift+Enter** asks
anyway, and typing a new name there makes a second class).
**Esc** / **Clear** discards it. **U** takes back the last stroke; **Ctrl+Z**
undoes the last decision.

**What to label — decide once, write it down, hold to it.** The model learns
the boundary you draw; an inconsistent boundary teaches it that the boundary
is ambiguous, and you get unstable low-confidence predictions in exactly that
regime. A defensible policy for counting vocalizations:

- **Label every fundamental you can reliably trace**, including faint and
  distant ones. Skipping faint calls under-counts animals far from the mic.
- **Do not label harmonics.** Harmonic visibility tracks amplitude and
  distance, so labeling them turns one vocalization into 1–N detections and
  makes the count partly a measure of proximity to the microphone. Your
  training tiles span the full frequency axis, so an unpainted harmonic sitting
  above a painted fundamental is actively taught as *not a call*. A detection
  that inference grouped as a harmonic is shown as `USV·H2` with a dotted line to
  its call, and a call queue does not ask you to decide it.
- Pick a concrete faint-call floor (e.g. "a contour I can follow across ≥3
  columns") and keep it. The CSV records `snr_db` per call, so you can filter
  later; labeling low preserves that option, skipping does not.

Aim for **breadth over depth**: thirty calls from each of twenty recordings
across your trials beats a thousand calls from three. Generalization, not
capacity, is what limits a first model.

---

## 4. Train a first model

In *Run Training*, open **Training settings** if you want to change them —
you usually don't for a first model. The defaults are
sensible:

- **U-Net + resnet18** for a first model. Move to resnet34/50 or **HRNet** (crisp
  thin contours) once you have a few thousand labels.
- **Max epochs 100, patience 20** — early stopping keeps the best checkpoint.
- **Augmentation on.** It is the biggest lever against overfitting a small set.
- **Device auto** picks the GPU.

Click **Run Training**. The live graph opens in its own window. If **Then
run inference on** is set to anything but *Nothing*, those recordings are
analyzed automatically on the new weights when training finishes — using the
detection settings (probability threshold, minimum blob size) from *Run
Inference*, so set those first if you want something other than the defaults.
The model lands in the *Model* dropdown, selected.

**Read the split line in the log.** By default training holds out *calls*
(`split_level: call`), from recordings it also trains on: your newest corrections
are learnt from, and the score is optimistic. For a number that means "works on a
recording it never saw", set **Validation split** to *By recording* (`mad train
--split-mode file`); it needs labels on two recordings or more. With very unbalanced per-file label counts the split can
hold out most of your data; check `n_val_tiles` rather than trusting the score.

---

## 5. Run on your labeled files and review

In *Run Inference*, tick **Audio list** with **All**, then click
**Run Inference**. (To predict as soon as training finishes instead, set
*Run Training*'s **Then run inference on** dropdown before you train.)
Predictions appear as pending (colored per the legend under *Labeling Tools*;
colors follow the color map so they stay visible). A rejected call has a dashed
outline, a confirmed one a solid one, so the two differ without the colors.

Review with the keyboard:

| Key | Action |
|---|---|
| **A** | Accept — saves it as a training example |
| **R** | Reject — keeps a visible record, **and stores it as a hard negative** |
| **D** | Delete — removes every trace |
| **S** | Skip |
| **N / B** | Next / Back |
| **C** | The next recording with calls to review (**X**: the recording before) |
| **Ctrl+Z** | Undo (covers the example store too) |
| **G** | Gallery — a grid of the pending calls, click to mark, Apply |

**Reject is worth the keystroke.** A rejection is exactly a false positive a
human identified, and it is fed back to the model as a negative example. This is
also how harmonic suppression gets taught under the policy in step 3: reject the
harmonics the model finds, and it learns to stop.

**Q** runs the selected model on just the visible window, with the threshold and
minimum blob size of *Run Inference* — useful for spot checks without a full run.

A red line above the spectrogram means a decision could not be saved, usually
because another program has the `.mad` open. It names the file and stays until
saving works; make the change again then.

**Play** (and **Het**) starts just before the selected call when it is on
screen, so a wide view doesn't mean waiting through the audio to its left; the
lead is half a second of listening (15 ms of audio at 0.03x). With nothing
selected, Play starts at the left edge of the view.

**Fixing a call's shape.** Right-click a call → **Edit shape** to repaint it:
Paint (P) adds, Eraser (E, or right-drag) removes, Enter saves the new shape and
accepts the call, Esc leaves it as it was.

**Joining a call that came out in pieces.** A faint or oscillating call often
comes out of the model as several pieces. Shift-click the pieces (or drag a box
around them), right-click one of them and choose **Edit N shapes together**:
every selected call goes into one shape edit. Paint the stretches that join
them (erase anything that does not belong) and press Enter. Calls that now
touch, through your stroke or because they already overlapped, become one
accepted call; it stays tied to the model detection you right-clicked (the
queued call's, in a call queue). A selected call you did not touch and did not
join keeps its status, so a pending detection stays pending; one whose shape
you changed on its own is saved as an edited shape and accepted, as with Edit
shape. A stroke that reaches none of the calls is a join that fell short:
Enter says so and leaves the edit open. Esc cancels with nothing changed, and
one Ctrl+Z undoes the whole edit. **Merge N selected calls** on the same menu
joins pieces that already touch, without painting.

**Call queues.** A focus list (`--focus list.txt`) can name detections as well
as recordings: `recording<TAB>detection<TAB>note`, the detection being its
number (blob_id). Next (N) and Back (B) then walk those calls in the list's
order across recordings, each opened centred and selected, with the note in
the status bar; deciding the queued call moves on to the next one. Deciding it
also puts its training window (the call plus the context on each side) into
training, so with Auto-advance on MAD first selects each pending detection
inside that window, nearest first, and moves on only once none is left; each
decision widens the window, so a call in a bout can lead through the whole
bout. The header shows how many are still pending in the window, and Skip (S)
leaves them undecided (trained as background) and goes to the next queued
call. On a queued call you have not decided, Skip means **unsure**: the mark
is saved with the detection in the recording's `.mad` file (its `unsure`
attribute, the time you skipped it), the header counts the unsure calls
separately, and the queue does not come back to them. Back (B) or a click on
the recording still opens one, and accepting or rejecting it clears the mark. Editing a pending call's shape (right-click → Edit shape, then Enter)
accepts it, so it counts as a decision here too: editing the queued call, or
a pending call in its window during that walk, moves on exactly as Accept
would. The same holds for Edit N shapes together when it changes or joins the
queued call. While you work on one call, MAD reads the queue's next recording in the
background, so stepping to it skips the few seconds a 10-minute recording takes
to decode. Moving forward (deciding, Skip, Next) goes to the next queued call
still to decide: calls already decided, in the window walk or an earlier
session, and calls marked unsure are passed over, and after the last call the
queue returns to the first one you passed with Next without deciding, if any. Back (B) steps one call at a time, decided or not, so
earlier decisions can be revisited. The counter reads "Call 37/200", the header
says how many calls are left to decide, and the queue reopens on the first
undecided call at or after where it was left. A queue never
looks like an ordinary focus: the window title says "call queue", the line above
the spectrogram starts with a cyan **CALL QUEUE 37/200** tag, the queued call
has a dashed cyan frame labelled QUEUED CALL (V hides it with the other
overlays, so the call can be seen clean), and in the Detections list its row
is bold cyan with a ▶ while the recording's other detections are dimmed (they
are context, not part of the queue). Skip (S), the Audio list's Prev / Next and
clicking a recording all move through the queue too; clicking a recording
opens its next undecided queued call. Use it to judge a
random sample of detections (an honest precision) or the calls two models
disagree on. Lines without a detection keep the ordinary per-recording focus.

A queue can ask something other than call / not a call. Put the question and
the meaning of the keys in a comment on the first line of its file, for example
`# Trills: is it a trill? A = a trill, R = not a trill, Skip = unsure`. MAD shows
them in a small window when the queue opens and keeps them on a line above the
spectrogram while it runs. In a queue of more than 150 calls the same line says
how many are done and names a stopping point every 100 calls; the queue reopens
where you left it.

**Fragment (F)** is for a real call whose mask covers only part of it. The
detection counts as accepted and is tagged `#fragment`, but it does not train:
accepting a partial mask would teach the model that the uncovered part of the
call is background. The sound around a fragment is also left out of the loss in
every other example's window. Accept (A) on a fragment makes it an ordinary
accepted call; Reject (R) says it was not a call. The **?** beside the button
opens the same explanation.

When one call was found in several pieces, select them all (drag a box or
shift-click) and press F once: each becomes a fragment and they share a
`fragment_group`, which records that they are one call. If the call clearly
carries on across the gaps, **Edit N shapes together** (right-click) is better:
paint the gaps, press Enter, and the pieces become one whole call that trains.

The **Min score** slider hides pending calls below a confidence. It never hides
accepted or rejected calls, and the count label always says how many are hidden.
The completion prompt will not claim a file is done while the filter is hiding
calls.

---

## 6. Iterate

Add a few recordings from a *different* trial, channel or time of day. Run the
current model on them, correct it, retrain. Two or three rounds of this is
normally where a model goes from "finds the obvious ones" to usable.

Where to spend labeling time: sort the Detections list by **Score** and work the
middle — calls near the decision threshold are where a label changes the model
most. Confidently right and confidently wrong calls teach it little.

### When the spectrogram can't decide: Fusion QC

A running wheel, a mouse chewing or scrabbling in bedding, and a faint call can
look alike in a spectrogram. If the arena was filmed, **Fusion QC** (right end of
the controls bar) shows what was happening at the microphone over the view (plus
1 s either side):

- the camera that watched the microphone, synced to the playhead both ways —
  Play the audio and the frame keeps pace; drag the video's slider, or play it
  silently, and the playhead line moves on the spectrogram;
- the mice that camera's Mask Tracker model finds, outlined (every few frames;
  colours tell mice apart within a frame, they are not identities);
- the RFID reads and visit bouts at the microphone's zone, one row per mouse,
  under the video;
- **Layout ▸ Arena**: every camera at once, laid out as the arena is, each zone
  camera labelled with the mice RFID places in it at that moment — calls carry
  between zones, so a call on one microphone can come from the next zone;
- frames during the selected detection get a red border.

It needs a `video_qc.json` in the project folder: how to read each recording's
trial, channel and start time (from its file name or the Avisoft log), which
camera watched each channel, where each camera's files are and how to read their
start times, and optionally the Mask Tracker model per camera, the RFID tables,
the arena layout and per-trial clock offsets. The fields are documented at the
top of `fnt/usv/usv_detector/mad_video.py`. Without the file the button stays off.

Clocks: each sensor kept its own clock, so check the time a camera burns into its
frames against the one Fusion QC prints above it, and set `offsets_s` (video) and
`rfid.offsets_s` per trial once you know them.

---

## 7. Evaluate before you scale

**Evaluate Model…** (next to *Load Project Models*) scores the model at
**call level** — precision, recall, F1 across a sweep of thresholds, from one
inference pass. Training reports pixel Dice on tiles, which cannot tell you how
many real calls you will catch or how much junk you will reject.

Read it carefully:

- Use recordings you have **fully reviewed**. An unreviewed prediction is not
  ground truth, so re-detecting one scores as a false positive. The dialog says
  when precision is understated for this reason and by how many calls.
- Use recordings the model was **not trained on**, or the numbers flatter it.
- The best-F1 threshold is highlighted; **Use Selected Threshold** copies it
  into the inference settings. Raise it when false positives cost you review
  time, lower it when missed calls matter more.

---

## 8. The batch run

Tick **Folder**, click **Choose Folder…**, point it at the production tree. It
scans once (recursively) and streams paths to the worker; thousands of files
never become thousands of list rows.

Settings that matter:

- **Threshold / Min blob pixels** — from step 7.
- **Batch size 8, mixed precision on** — measured optimum on a 4070 Ti-class GPU;
  larger batches do not help this model.
- **Re-detect from scratch** off — a normal run keeps hand-labels and reviewed
  calls and only regenerates pending predictions.

Then **Run Inference**. Every finished file is logged immediately, so a crash or
a deliberate stop loses nothing: run it again and it offers to **resume**,
skipping files already analyzed *by this model at these settings*. Retrain,
re-run the same folder, and it correctly analyzes everything again.

For an overnight run without the GUI:

```bash
mad analyze --model <project>/models/<run>/weights.pt --input <folder> --device cuda
```

It resumes the same way (`--no-resume` to force a redo). Closing the MAD window
during a run asks first, then finishes the recording it is on. A recording whose
`.mad` file could not be written (a dropped network drive, say) is listed as
failed, not as done.

**Batch Run Summary** (`Ctrl+B`) is the triage view: per-file detection counts,
calls per minute, scan speed. Sort by detections, filter to files with calls or
to failures, double-click a row to open it for review.

---

## 8b. Getting a picture out

**Copy View**, at the right of the controls bar under the spectrogram, puts the
current view on the clipboard as an image — window, frequency range, colour map,
boxes, masks and labels exactly as they stand — ready to paste into a slide, a
document or a message. The **dpi** box beside it chooses the resolution: 150,
300 (the default, and the usual journal minimum) or 600. **File > Save View as
PNG…** (`Ctrl+Shift+S`) writes the same image to a file.

The picture keeps the panel's own geometry and physical size, so raising the dpi
makes it finer rather than bigger, and it is tagged with that dpi so Word and
PowerPoint place it at the intended size instead of guessing. A very large
window is capped at 40 megapixels — 600 dpi on a full-screen panel lands nearer
450 — and the status bar says so rather than quietly under-delivering.

**What the resolution is and is not.** The view is re-rendered, not
screengrabbed, so axes, tick labels, detection boxes, mask outlines and contours
are drawn at the output resolution. That part is real at every zoom and it is
most of the benefit. The spectrogram raster behind them is bounded by the
analysis:

| View width | What the extra pixels buy |
|---|---|
| 0.3 s | nothing — 590 STFT columns against a ~1300 px panel, already interpolated |
| 1 s | 1.4x |
| 2 s | 1.8x |
| 5 s | 2.3x |

The crossover is around a 0.7 s window: below it the view holds fewer columns
than the panel has pixels, so there is nothing to recover; above it there is,
and the copy recovers it. Vertically there is never anything to recover — 513
frequency bins against a 700–1300 px pane is always upsampling.

---

## 9. What you get

A run records itself in `<recording>_FNT.mad` beside the wav — masks,
detections, review status and harmonic assignments in one HDF5 file. That store
is the record; nothing else is written during a run.

**File ▸ Export Annotations to CSV…** turns it into one standalone
`<recording>_FNT_MAD_annotations.csv` per wav — the same per-file profile SLEAP
and DLC use. Export when you are done reviewing, not before: the CSV is a
snapshot, and re-exporting after more review simply overwrites it.

**File ▸ Export…** (or `mad export`) writes the whole run as a few tables in
one folder instead: one row per recording, one per detection and one per
labelled call, with optional spectrogram images of the labelled calls.
Exporting again into the same folder reads only the recordings that changed, so
it can be re-run while a batch is still going. See
[Exporting tables](export.md).

Every row is one call: onset/offset, frequency box and contour metrics (peak,
bandwidth, slope, excursion, sinuosity), spectral shape (centroid, entropy,
tonality), power and SNR, sequence metrics (inter-call interval, local call
rate), the model score, and `status` (`pending` / `accepted` / `rejected`).
Columns are documented in the technical reference.


---

## Gotchas

- **"GPU present, but PyTorch is CPU-only."** Step 0. It is the single biggest
  factor in how long everything takes.
- **Training refuses to start: "more than one dB normalization rule."** Labels
  were saved under both `fixed` and `per_file`. Pick one and re-label the
  minority; a saved patch cannot be re-normalized.
- **Validation score looks great but the model is poor on new files.** Check
  `split_level`. If it is `call` or `tile`, the score was measured on
  recordings the model trained on. Label a second recording.
- **A file shows ⚠.** Its audio moved. Training and detections are unaffected;
  use *Locate Missing Recordings…* to restore preview.
- **Resume skipped files it should have analyzed / analyzed files it should
  have skipped.** Resume keys on model *and* threshold *and* min-blob *and* the
  merge options. Change any of them and prior results are correctly not reused.
  The last run over a file decides: a file run with model A and then with model B
  is not done for A.
- **"Recordings cannot be found" when training starts.** Their labels are in the
  `.mad` files beside them, so training would leave those labels out. Connect the
  drive they are on, or choose to train without them (`mad train
  --allow-missing` on the command line).
- **Accept-All on a file with the score filter set** only accepts the visible
  calls. That is intentional; the count label tells you how many are hidden.
