---
hide:
  - navigation
---

# Mask Tracker

Label animals in video frames with SAM, train a YOLO instance-segmentation model
on them, review its predictions, and run it over whole videos. One window does
the labelling, training and review; a command-line tool does the long runs.

Launch from the FNT main GUI: **Video** tab ▸ **FNT Tracking Tools** ▸ **Mask
Tracker**, or from a terminal in the `fnt` env:

```bash
python -m fnt.videoTracking.mask_tracker_gui --project <project folder>
```

The loop:

```
pick frames → label (SAM) → train → predict the unlabelled frames → accept / reject / fix
      ↑                                                                  │
      └──────────── frames where the model is weakest ◄──────────────────┘
```

---

## The project folder

A project lives next to the video it is for:

```
<project>/
    project_config.json        videos, classes, the ROI
    LABELING_GUIDE.md          the project's labelling rules (optional)
    training_frames/*.png      the frames you label
    annotations/annotations.json   labels, predictions, empty/skipped flags (COCO)
    models/<date>_<time>_<arch>_n=<frames>/   one folder per training run
    focus_*.txt                frame lists for --focus sessions
```

Labels save on every action; there is no Save step to forget. Work on a project
in one window at a time. If another window or a command (`predict-frames`,
`unpack-session`) has changed `annotations.json` meanwhile, the next save asks
whether to load that version or keep this window's; the other is kept in a copy
beside it. **Edit Classes** renames a class without touching its masks. Removing
a class, and **Import COCO JSON**, ask first and keep a copy of the labels.

## Labelling

The **Training Frames Queue** lists the frames to label. Frames come from the
source videos (arrow keys scrub the video; **E** extracts the frame on screen to
the queue) or from a script (`mask_tracker_cli extract-frames`, below).
`--focus <list.txt>` opens the window on just those frames.

| Key | Does |
|-----|------|
| **Q** (or **M**) | SAM: click each animal; a click on or near a pending one adds to it, Shift+click starts a new one, right-click excludes a spot. **Enter** saves each as its own mask. |
| **W** (or **P**) / **X** | Paint / Eraser on a pending or saved mask (wheel = brush size) |
| **U**, Ctrl+Z / Ctrl+Shift+Z | Undo a click or stroke; undo / redo |
| **E** | Mark the frame empty: no animals (it trains as background). Ctrl+Z brings back its predictions |
| **S** | Skip: leave the frame for now and go to the next one to label (the queue notes it as skipped) |
| **C** / **Z** (or **N** / **B**) | Next / back in the queue |
| **Space** / Shift+Space | Save what is pending, then the next / previous queue frame along this video's timeline (the tool stays on) |
| ← → (Shift ±10, Ctrl ±100) | Scrub the source video; landing on a queue frame opens it with its masks |
| **V** | Show / hide the masks (and the ROI shading) |
| **1**–**9**, **0** | Class: save the pending mask as that class, or switch the active class |
| **+** / **−**, scroll | Zoom in / out; or the **−** **+** **Fit** buttons beside the zoom % (bottom right). **Fit** shows the whole frame again (100%) |

**Show**, above the queue, lists only some frames: still to do, with predictions
to review, partly reviewed (some masks accepted, some predictions waiting),
skipped or finished. The keys then step through those only. **Conf** is the
frame's least sure prediction; click the heading to start with those. A yellow
line above the picture means a source video is shown, not a queue frame: **E**
adds the frame, and only then can it be labelled.

The timeline under the frame marks the queue's frames from this video: blue
labelled, yellow predicted, white still to do.

**Small animals.** Zoom in (scroll or **+**) before you click: SAM sees what you see.
Label every animal in a frame, or the model learns the ones you left as
background.

### Labelling guide

**Guide** (next to **ROI**) shows the project's rules on hover and opens them to
read or edit. They are kept in `LABELING_GUIDE.md` in the project folder, travel
with portable sessions, and MAD has the same button. Write a rule down the first
time you make a judgement call (a mouse half in an entrance, a mouse seen through
a lid) so every session, and every labeller, makes it the same way.

## Region of interest

A fixed camera sees more than the animals' space: the room around the arena, the
lids of boxes the animals hide under. **ROI** draws, once per project, where the
model may look:

- **Include area**: click the corners of the area the animals can be in. The
  model sees only the box around it, so each animal has more pixels at the same
  input size; everything outside the outline is filled flat grey.
- **Exclude area**: holes in that area the model must ignore (a lid it sees mice
  through).

Close an outline by clicking its first corner again (or double-click,
right-click, Enter); drag a finished outline's corners to adjust it.
**Show what the model sees** previews the prepared frame. The preview then shades
what the model won't see (dark outside, red hatching in holes).

The ROI is saved in `project_config.json` and copied into each model trained
after it is drawn. Training cuts frames and labels to it, and every way of
running that model (post-training prediction, Predict, `infer-videos`, the
behaviour tools, MAD's Fusion QC) prepares frames the same way, maps the masks
back to full-frame coordinates and drops detections centred outside the area.
Models trained before the ROI keep seeing whole frames.

**Margin** grows the area the model sees beyond the drawn outline by that many
pixels (and shrinks excluded holes by as much); the editor shows it as a dashed
line. An animal seen at an angle stands out past the floor it is on, as near the
walls of an overhead camera's view, and an outline drawn on the floor alone cuts
it off.

**One outline per trial.** A camera bumped between trials frames the arena
differently. With a frame from a trial on screen, **ROI** offers **Only for
<trial folder>**: the outline is then kept for that trial's videos alone (the
folder the video is in, or the one above a `cam5`/`Camera5`/`ch1_...` camera
folder). Training frames, videos and predictions each use their own trial's
outline, and the project's outline for trials without one; the preview shows the
one of the frame on screen. Outlines placed by alignment rather than by hand are
marked *proposed* until saved from the editor.

!!! note
    This is not FNT's separate **ROI Tool** (zones for occupancy analysis of
    finished tracks).

## Uneven lighting (flat-field)

A lamp over a box lights its centre and leaves its edges dark; brightening the
whole picture blows the centre out, and animals at the edges are hard to see
and to learn. A flat-field evens out each camera's lighting:

```bash
python -m fnt.videoTracking.mask_tracker_cli flatfield-build --project <project> --frames 40
```

For every camera (the folder a project's videos are in, e.g. `A7_Ch1`) it
takes one frame from each of 40 of that folder's videos, takes their median
(the animals move, the lamp does not) and blurs it into a map of the light.
Each frame is then divided by that map and stretched between a fixed black
and white level, the same for every frame of the camera, so a video stays
consistent.

The maps are saved in `project_config.json` and travel with each model, like
the ROI. The labelling window shows corrected frames, and SAM works on them.
Training exports corrected frames, and every prediction corrects frames the
same way. Training frames themselves stay as cut from the videos.

`--clear` removes the flat-field. Build it before training a model; a model
trained without one keeps predicting on uncorrected frames. Rebuild it after a
camera is moved or its lamp changed.

**Greyscale.** Infrared cameras switch to colour when there is enough
daylight (a lid off, a bright afternoon). With greyscale on, every frame is
made grey before it is corrected, everywhere the flat-field applies, so a
model learning from night-time IR frames never sees colour:

```bash
python -m fnt.videoTracking.mask_tracker_cli flatfield-grey --project <project>        # on
python -m fnt.videoTracking.mask_tracker_cli flatfield-grey --project <project> --off  # off
```

(`flatfield-build --grey` builds the maps with greyscale on.) Like the maps,
the setting travels with each model, so retrain after changing it.

**In the labelling window**, the View row has display-only controls:
**Flat-field (F)** shows the frame corrected or as recorded, and **Bright**,
**Contrast** and **Auto (L)** (each frame stretched to its own darkest 1% and
brightest 0.5%) help with dark frames. They change only what you see: SAM,
training and tracking always use the corrected frame. **Frame Only (V)** hides
all masks, pending ones included; a SAM click or Paint stroke shows them
again. **Ctrl+Paint** adds a separate piece to the mask being edited, such as
a tail on the far side of a plank.

Flat-field and CLAHE compared:

- **Flat-field** removes the lamp's fall-off only, so a mouse looks the same
  at the edge as at the centre.
- **CLAHE** (local histogram equalisation) also evens lighting, but it
  sharpens texture everywhere, the bedding included.

## Training

**Train Model** (bottom of the Mask tab) trains on the approved frames: those
with labelled masks or empty. Pending predictions and skipped frames are
left out. A frame with some masks accepted and some still pending trains with
the accepted ones only, so its other animals count as background; Train Model
says how many such frames there are. The run opens a training window with the loss, validation mAP and
live predictions on a few validation frames.

The same run from a terminal (useful for overnight runs):

```bash
python -m fnt.videoTracking.mask_tracker_gui --project <project> --focus <list.txt> \
    --train --training-window-only --arch yolo11n-seg --imgsz 1600 --batch 2 \
    --epochs 200 --patience 60 --augment --aug-rotation 180 --mosaic 1.0 \
    --copy-paste 0.5 --post-infer --post-infer-conf 0.25
```

With `--training-window-only` only the training window shows, and it closes
itself when the run is over (after the post-training inference, if any). The
model, `training_log.csv` and `training_summary.json` are in the run folder. If
the run fails, the window stays up with the error.

- `--imgsz`: input size. 640 is fine for large animals; small mice in a wide
  view want 1280-1600 (and an ROI). On a 3 GB card, 1600 needs `--batch 2`.
- `--augment --aug-rotation 180`: flips, rotation, scale and brightness; 180 for
  top-down cameras, 15 for side views.
- `--copy-paste`: animals pasted between training frames by their masks; strong
  with few labelled frames.
- `--arch`: `yolo11n-seg` (fast) to `yolo11l-seg`; `yolo26n-seg`, `yolo26s-seg` or
  `yolo26l-seg` (the generation after; needs Ultralytics 8.4); or `maskrcnn`.
- `--touching 1`: adds, for every training frame with animals, one in which animals
  cut from other frames are laid against its own, partly over or under them. For
  animals that huddle: a model learns where one ends and the next begins only from
  frames in which they touch.
- `--val-split video` (the default): whole videos are held out for validation. With
  `frame`, validation frames have neighbours in training and the score is too good.
- `--no-overlap-mask`, `--mask-ratio`: YOLO's own mask settings.
- `--post-infer`: when training ends, the model predicts the queue's frames that
  have no approved mask, for review.
- `--train-only <list>`: train on a subset of the frames.
- `--optimizer` and `--lr` combine: picking an optimizer resets the learning
  rate to its default (SGD 0.01, AdamW 0.002) only when `--lr` is not given.

When the run ends, the best model is tried on the validation frames with touching
animals counted apart: how many touching pairs got a mask each, and how many got one
mask drawn over both. It is in the log and in `training_summary.json`
(`validation`). Average precision (mAP) hardly shows this fault.

The run's model, plots and summary go in the project's `models/` folder. The
YOLO copy of the frames that training reads is built in a temporary folder on
the local disk and removed when the run ends. On Windows, a mapped drive is
opened by its network path (`Z:` becomes `\\server\share`), and without
long-path support a label file 260 or more characters deep cannot be opened,
so YOLO would train that frame as empty; the short local copy avoids that, and
a run whose paths are still too long stops with an error instead.

## Reviewing predictions

Predictions appear yellow. **A** accepts the bold one (click another to pick it),
**R** rejects it, Shift+A accepts all on the frame; a SAM click on a prediction
replaces it with SAM's mask, and Paint / Eraser fix it before you accept.
**Next to Review** jumps to the next frame with predictions. A rejected spot is
not offered again on that frame. A frame whose every prediction you rejected,
with nothing labelled, counts as empty (it trains as background); **E** unmarks
it. The queue's Annotations column counts rejections as ✗.

`--predict <model folder>` (or **File ▸ Predict Unreviewed Frames with a Model…**) runs any
trained model over the queue's unreviewed frames.

The same without the window, e.g. on the CPU while another job has the GPU:

```bash
python -m fnt.videoTracking.mask_tracker_cli predict-frames --project <project> \
    --model <model folder> --focus <list.txt> --device cpu
```

A new project with no labels yet takes its classes from `project_config.json` (else from the model), so the
predictions are saved; the count it prints is of the masks it saved.

The next frames worth labelling are the ones the model gets wrong: low-scored
masks, animals it missed, counts that jump. Pick them from videos and trials the
model has not seen.

## Whole videos

```bash
python -m fnt.videoTracking.mask_tracker_cli infer-videos --model <model folder> \
    --videos <folders, files or a .txt list> --step 250
```

Segments every `--step`-th frame and writes `<video>_masks.h5` beside each
video (masks as RLE, scores, boxes, centroids). It resumes where it stopped and
skips videos already done with the same model and settings (folders named
`*_MaskTracker` and `_TO_DELETE*` are left out, and `#` starts a comment in a list); `--order coarse`
(the default) spreads the work over every folder and camera first, so a stopped
run is still an even sample.

`--gate` (MP4/MOV, fixed cameras) chooses the frames by activity instead of
`--step`. A still scene compresses to tiny frames and a moving animal multiplies
their size, so the frame sizes in each file's index show where something moves
without decoding the video. The gate then segments every frame of the moving
seconds (padded by `--gate-pad`, 1 s), `--gate-low-fps` frames a second (2) where
it is unsure, and only the keyframes elsewhere, where a resting animal can still
be. On the 2021_8x8 resource-zone cameras the moving seconds are about a fifth
of the video. `--gate-hi` and `--gate-lo` (2 and 1.3) are the size ratios over
the camera's still level that mark moving and unsure seconds.

`behavior-window` runs the model on every frame of a stretch of video and links
the masks into tracks, with candidate behaviour bouts for review. On a fixed
camera, `--detector both` adds the moving animals the model missed and
`--detector motion` needs no model at all (see
[Fixed cameras](#fixed-cameras-moving-animals-and-chases-without-a-model)).

### Tracking every frame

The **Inference** tab tracks every frame of the queued videos and writes
`<video>_MaskTracker/` beside each (`trajectories.csv`, the annotated video, the
masks for proofreading). One video at a time leaves the GPU mostly idle: the work
around the model (reading, tracking, drawing, writing) runs on the CPU one step
after another. **Several videos at once** runs one worker process per video, and
the preview pane shows a small tile per running video with its masks, progress
and speed. Each video's outputs are the same as when it runs alone. **At once:
Auto** takes as many as the machine allows (the smallest of physical CPU cores
/ 3, free GPU memory / 1.5 GB, available RAM / 3 GB, and 8); a number sets it.
On the lab PC (RTX 4070 Ti SUPER, i9-14900K), 1080p open-field videos with
yolo11l-seg masks ran at 23 frames/s one at a time and 88 frames/s seven at once,
with the GPU then fully busy. **Stop** ends every worker after its current frame
and removes what tracking wrote for the unfinished videos; finished videos and
the ROI Tool's drawings stay. A run that broke off (power cut, crash) is marked
as not complete, and its video is tracked again next time. A video that cannot be
tracked is listed as FAILED and the queue goes on. Closing the window during
training or tracking asks first.

Each animal keeps one mask. Of two masks that share more than half of the smaller
one, the better-scored stays. Boxes are not used for this when there are masks: the
boxes of two animals curled up together overlap as much as two boxes on one animal
(until 2026-12-30 the boxes decided, and the second animal of a huddle was sometimes
dropped). For huddles, a lower **confidence** (0.25) finds more of the animals
than 0.5.

### Checking tracks

Double-click a finished video in **Results** to check its identities. The usual
mistake is a swap: two animals cross and leave with each other's number.

| Key | Does |
|---|---|
| F, Shift+F | next, previous frame where a track starts or ends: where mistakes are |
| A, D (or arrows) | a frame back, forward; with Shift 10; Ctrl+arrow 100 |
| S | swap two tracks from this frame on: the two selected, or the two in the frame |
| Ctrl+Z | undo |

**Merge B into A** is for one animal that got a new number; where both have a
detection in a frame, the better one stays. **Delete track** drops a reflection or a
hand. **Save Corrections** writes the numbers into the track file and `trajectories.csv`;
behaviours already classified (`behavior_predictions.csv`) move with the animals. The
first save keeps the original tables as `*_original.csv`.

### Behaviour classifier

The **Behavior** tab trains a small image classifier on what an animal's outline does over
about half a second.

1. **Extract Clips** from the loaded videos, or press **E** at a behaviour you have found.
2. Give each clip its behaviour (**Edit Behavior Classes** makes the list).
3. **Train Classifier**. With fewer than 100 clips keep *Freeze backbone* on.
4. In the **Inference** tab tick **Enable behavior classification** and pick the model.

Clips keep the frame rate of their video, so speeds are right at any rate. Classifiers
trained before December 2026 on videos that are not 30 frames a second learnt wrong
speeds: train them again. Classification needs every frame (*Analyze every* 1), as the
clips had.

Right-click a finished video in **Results** for its ethogram: click a bout and press 1–9 to
correct it, and export bouts, totals per behaviour and transitions.

From the command line, the same run in the same window:

```bash
python -m fnt.videoTracking.mask_tracker_cli track --videos <folders, files or a .txt list> \
    --model <model folder> --parallel auto --max-objects 1 --conf 0.5
```

Folders are searched recursively. The project is the one the model folder is in
(`--project` for a model kept elsewhere). Every Inference setting has a flag
(`--masks`/`--no-masks`, `--tracked-video`/`--no-tracked-video`,
`--save-masks`, `--preview`, `--infer-device`, `--resolution`, `--max-disappear`,
`--frame-step`, `--linker` and its settings, `--iou`, `--matching`, `--classifier`
and its four settings); one not given keeps the tab's value.

With several videos at once, a run outlasts a restart of the graphics driver
(Windows does this when the GPU stops answering): the video being tracked is queued
again in a new process, up to three times. Before December 2026 every video after
the restart failed. Starting the same command again also carries on where a run
stopped: videos that have a finished track are skipped.

**Analyse every Nth frame** (`--frame-step N`, default 1) detects and tracks
only every Nth frame: 3 on 30 fps video gives 10 positions per second at about a
third of the model time (every frame is still decoded). Frame numbers and
`time_s` in `trajectories.csv` stay the video's, speeds use the real time between
analysed frames, and the tracked video shows the analysed frames at fps / N, so it
keeps the source's length. **Max disappear** then counts analysed frames.

**Speed.** On an NVIDIA GPU a YOLO model detects four frames in one pass. That
changes confidences and mask edges by rounding only: on a two-minute shelter
clip with 5,607 detections, 7 differed from the one-at-a-time run. The preview draws only the
frames it shows, so leaving it on costs little.

**Activity gate** (`--activity-gate`, command line only) runs the model only
where the video moves, for long recordings from fixed cameras. How much each
second moves is read from the MP4's own index of frame sizes, without decoding
a frame (`frame_activity`; a still scene compresses to tiny frames, a moving
animal multiplies their size). The model sees:

- every analysed frame of busy seconds (above `--activity-hi` times the camera's
  still level, default 2, widened by a second);
- `--activity-low-fps` frames a second (default 2) of uncertain seconds (above
  `--activity-lo`, default 1.3);
- the keyframes elsewhere, which catch an animal resting without moving.

Every other analysed frame holds the last detections: nothing moved, so the
animals are where they were. `trajectories.csv` gets a `held` column (1 on
those rows), `run_settings.json` records the gate's settings and how many
frames were held, and the mask store has every analysed frame. Counts,
relinking and the Fusion View read a gated run like any other.

With `--frame-step 3` on 30 fps video, the gate gives 10 positions per second
wherever animals move. A video without a readable MP4 index (AVI, a recording
cut off before its index) is detected on every analysed frame. Check the
thresholds on a camera before a long run: on the VoleCosm resource-zone cameras
(VC-T015, one day) about 21% of seconds were busy.

How detections join tracks (**Linker**, `--linker`):

- **ByteTrack** (default since 2026-11-20). Each analysed frame, a detection's
  cost to a track is its centroid's distance from where the track is predicted
  to be (a constant-velocity Kalman filter, `--motion kalman`) divided by the
  gate, plus `--iou-weight` (1) x (1 - the overlap of its mask with the track's
  last mask moved to that prediction; boxes when there are no masks). Pairs
  beyond the gate never match. Confident detections are matched first and may
  start tracks; detections below `--two-pass-conf` then only continue a track
  that got none, and one that continues none keeps an id of its own (from
  1000001 up), so no detection is lost and a doubtful one never starts a
  track. A track ends after 5 missed analysed frames (**Max disappear: Auto**),
  so an animal lost in a huddle comes back as a new track piece rather than as
  someone else; joining the pieces into animals is the names step's job (see
  Names across cameras). Autos: the gate (`--gate-px`, per video frame, x frame
  step) is half the median animal size (square root of the mask area), at
  least 1.2% of the frame diagonal; the two-pass split is 0.8 x the median
  confidence, at most 0.5. With **Max objects** 1 every detection is the one
  animal (one id for the whole video, as before). On the VC-T005 drop day
  (mesocosm, 6 voles, every 3rd frame) it cut the zone cameras' track pieces in
  the crowded box from 306 to 150 and the frames where one vole is named twice
  at once from 71 to 14, with no more swaps (`--no-takeover`/`--takeover`: at
  Max objects tracks an unmatched detection continues the nearest free track;
  on by default only with Max objects 1).
- **Centroid**: the linker before 2026-11-20, kept to repeat older runs (a run
  recorded without a linker setting repeats with it under `--settings-from`).
  Detections are matched to tracks by centroid distance (Hungarian or greedy,
  **Matching**); a pair further apart than 15% of the frame diagonal never
  matches. Tracks never end by default. A detection left over starts a new
  track; once there are **Max objects** tracks it continues the nearest track
  that got no detection on that frame, wherever it is, and a detection beyond
  the limit with every track taken is left out. Where animals crowd, the few
  ids jump between animals.

`run_settings.json` records the linker settings as given and, under
`linker_resolved`, as used (the autos worked out).

**Linking a finished run again.** The linker only joins detections, so a run
can be relinked from its saved detections without the model:

```bash
python -m fnt.videoTracking.mask_tracker_cli relink <MaskTracker folders, folders holding them or a .txt list>
```

It reads each folder's mask store (`*_tracks.h5`; `trajectories.csv` for
box-only runs), links again with the current linker (linker flags as for
`track`; the run's frame step, object limit and model stay), and writes
`trajectories.csv`, the mask store with the new ids, `run_settings.json` (with
`relinked` and the previous settings) and `inference.log` (the old log, then the
relink's). What the run wrote before moves to
`_TO_DELETE_tracking/<folder>/` beside it, as with `--redo`. The tracked video
showed the old ids, so it moves aside too; `--tracked-video` draws a new one
from the source video. A progress window closes itself when every folder
succeeded (it stays up on a failure); `--live-preview off` (or `--no-window`)
prints instead. The drop
day's four zone cameras (56,000 detections) relinked in under a minute.

Videos that already have a track in their `<video>_MaskTracker` folder are
left out; `--redo` tracks them again, first moving the files tracking wrote to
`_TO_DELETE_tracking/<video>_MaskTracker/` beside them (nothing is deleted). The
folder stays, with the files other tools keep in it, such as the ROI Tool's
drawing (`*_roi*`). `--quit-when-done` closes the window at
the end.

Each `<video>_MaskTracker` folder records its run: `run_settings.json` (the
model, every setting, the FNT version, when, frames per second, and how many
frames had no detection) and `inference.log`. `--settings-from <that folder>`
repeats the run exactly on other videos (flags given as well win). Nothing else is
written beside the videos: each video's record is in its own folder.

### Exits

Tracking that keeps a count of the animals needs to know where an animal can
leave the view: each opening in the wall (in a resource zone, the square
cut-outs). Draw one outline per opening, over the gap and the strip just
outside it. Don't outline the floor or cover inside the view (a water tower,
a nest): an animal that vanishes there is hiding and stays in the count; one
that vanishes within 60 px of an exit has left.

```bash
python -m fnt.videoTracking.mask_tracker_cli exits --videos <folders or files> \
    [--focus <cameras.txt>]
```

In the Mask Tracker window, **Exits...** on the Inference tab's Video Queue
opens the same window for the queued videos' folders (or a folder you pick
when the queue is empty).

The window is dark and uses the labelling window's keys. It lists every folder
and camera, unchecked ones first (a `--focus` file of `folder/camera` lines puts
those at the top), and shows each camera's median frame.

| Action | How |
|---|---|
| Select an exit | Click it |
| Move an exit | Drag it |
| Pan | Drag empty frame, or middle-drag |
| Zoom | Wheel, or **+** / **-**; **0** fits |
| Exit's menu (accept, reject, edit corners, grow, shrink) | Right-click the exit |
| Edit corners | **E** or double-click. Drag a corner; right-click an edge to add one, or a corner to remove it. **Enter** keeps the edit, **Esc** undoes it |
| Add an exit | Right-click empty frame, or **Add exit**. Click its corners; **Enter**, a click on the first corner or a double-click closes it, **Esc** drops it |
| Accept | **A** (**Shift+A**: every proposal on the camera) |
| Reject | **R**, **D** or **Delete** |
| Undo | **Ctrl+Z** |
| Save, next camera / back | **Space** (or **Enter**, **N**) / **Shift+Space** (or **B**) |
| Save and close | **Done** |

A camera is saved as checked once no proposal on it is pending. The exits are
saved per camera in `exits.json` in each video folder. A
fixed outline cannot follow an exit that moves (a tube that slides in its hole
over a trial), so check those cameras across the trial. Cameras are told apart
by the start of the video name (`CAM13_...`); recorder names that put the camera
second (`VoleCosm_Camera1_{...}_<time>.mp4`, several cameras in one folder) keep
it (`VoleCosm_Camera1`).

#### Exits proposed from the tracks

Once a camera's videos are tracked, its exits can be proposed instead of drawn
from scratch. A track begins where an animal came into view and ends where it
left, so the openings are where tracks start and end most.

```bash
python -m fnt.videoTracking.mask_tracker_cli exits-suggest --videos <folders or files> \
    --preview <folder for pictures> [--write] \
    [--uwb <smoothed.csv> --zones <zone_definitions.csv> --zone-of RZ1_Cam1=Z1 RZ2_Cam2=Z2 ... --uwb-offset -9]
```

Most starts and ends are not arrivals or departures, so these are set aside
first:

- starts and ends at the file's first or last second;
- tracks under a second long;
- an end followed within 5 s by a start close by (the tracker lost the animal
  for a moment);
- starts and ends with another animal close by (a pile merging or splitting).

The rest are mapped, and the places where they pile up are the proposed exits.
Starts and ends pile up in the middle of an opening, so each outline is then
grown outward to reach the opening's edges (`--grow`, a share of its radius).
The default, 1.0, makes it twice as wide; on VoleCosm 0.25 and 0.5 left the
corners of the wall cut-outs outside.

A resource zone also has places where animals hide without leaving: under a
feeder, behind a water tower, inside a tube. Tracks start and end there too. With
UWB (`--uwb`, plus the box each camera films and the clock offset), each start
or end is checked against the voles UWB places in the box 5–30 s before and
after it. An arrival should add one, a departure take one away. An exit needs
UWB to agree with at least 40% of the starts and ends inside it
(`--min-agree`); places below that are hides and are left out.

On VoleCosm VC-T015 the openings in the walls scored 46–75% and the hides
12–34%.

`--preview` writes a picture per camera:

- the median frame;
- the proposed exits shaded amber, with UWB's agreement;
- arrivals as green dots and departures as magenta dots, with no colour where
  none pile up;
- starts and ends UWB disagreed with in pale blue, with the hides outlined in
  grey.

`--write` saves the proposals to `exits.json` with `source: "auto"` and a score:
the share of the remaining starts and ends they hold. Exits a person has checked
are never replaced unless you add `--force`.

Review them in the exits window (`mask_tracker_cli exits`):

- Proposed exits are dashed yellow and listed with UWB's agreement and how many
  arrivals and departures they hold.
- Move or reshape one if needed, then press **A** to accept it (it turns green)
  or **R** to reject it (it is removed).
- Deciding the last proposal on a camera saves it as checked and opens the
  next camera. **A** and **R** work during a corner edit too: the edit is kept,
  then the exit is decided.
- **Space** saves the camera and opens the next one. A camera that still has
  pending proposals is saved with them pending.

### Counting through huddles

In a huddle the model cannot tell animals apart: they lie on and under each
other, and the number of masks it draws there says little about how many
animals there are. The count does not need it. Animals arrive and leave only
through the exits, so a huddle holds the animals that went into it minus those
that came out, even when it was there before the video started (the animals
leaving it show how many it held). An animal lost from view anywhere other than
an exit is hiding (under a feeder, beyond the frame's edge), not gone.

```bash
python -m fnt.videoTracking.mtt_counts <tracked videos or their _MaskTracker folders> \
    [--animals N] [--workers N] [--skip-existing]
```

Give it a folder to count every tracked video in it, `--workers 6` to do six at once. One that cannot be counted is
named and the rest go on.

It reads each video's masks (`<video>_tracks.h5`; track with **Save masks**,
`--save-masks`), or, without them, the boxes in `trajectories.csv`, and the
camera's exits from `exits.json`. Masks that touch are one group; a group
followed from frame to frame until animals join or leave it is a segment. One
whole number of animals per segment is then solved for the whole video at once:
animals are conserved where segments meet and split; they arrive and leave
cheaply at the exits and at the video's start and end; a segment starting or
ending anywhere else is animals coming out of or going into hiding, and the
number hiding can never go below zero; a lone animal-sized mask is at least one
animal, and a group at least as many as its area holds and as many as the whole
animals it shows apart (masks of at least 0.6 of one animal, not lying over a
bigger mask: animals side by side touch and curl up, so their group has little
more area than one animal, but each keeps its own mask); `--animals` caps the
total. Without exits drawn every start and end counts as an arrival or a
departure and nothing hides. In the `_MaskTracker` folder:

- `counts.csv`: per analysed frame, animals in view, hiding, and both (`in_space`),
  with the groups and masks seen;
- `group_seconds.csv`: where each group is, second by second.
- `segments.csv`: each segment's frames, place, masks, area (in animals), whole
  masks, the least it can hold, and solved count;
- `count_events.csv`: arrivals and departures at the exits, and animals going
  into and coming out of hiding.

#### With UWB (fusion)

Video alone cannot tell an animal resting behind cover from one that slipped out
unseen, for example behind a water tower next to an exit. Each such case adds a
hidden animal that never goes. On VoleCosm VC-T015 (11/18) the four
resource-zone cameras together held more than the trial's three voles 99% of
the time. Their counts matched UWB on only 14–47% of seconds, although the
animals in view alone matched on 68–99%.

With UWB the count is held near the number of animals UWB puts in the camera's
box:

```bash
python -m fnt.videoTracking.mtt_counts <tracked videos> --animals 3 \
    --uwb <smoothed.csv> --zones <zone_definitions.csv> \
    --zone-of RZ1_Cam1=Z1 RZ2_Cam2=Z2 ... --uwb-offset -9
```

- Each animal-second the count spends above UWB's costs 0.1; each second below
  costs 0.02.
- A hidden animal may leave unseen, or one arrive unseen into hiding, at a
  cost of 1.5. So UWB must disagree for about 15 s before a hidden animal is
  let go, and a vole resting out of sight stays counted while UWB still has it
  in the box.
- Those changes can happen every 5 s and wherever UWB's count changes. They are
  listed in `count_events.csv` as `left unseen` and `arrived unseen`.
- `counts.csv` gains a `presence` column with UWB's count.

The video clock comes from the NVR segment names. `--uwb-offset` is UWB's clock
minus the camera's: −9 s on VC-T015, from correlating counts.

On VC-T015 11/18 the four cameras' counts now match UWB on 77–99% of seconds.

### Who is in which box (location ledger)

A camera on a box counts well but cannot name; a UWB tag names but is not sure which side of a wall it is on. About a
third of the pings of a vole asleep in a half-metre box fall outside it, and the error can last a minute, so UWB alone
shows visits that never happened. `location-ledger` reads the two together and gives every animal one place, the
floor or a box, at each second:

```
python -m fnt.videoTracking.mask_tracker_cli location-ledger --config ledger.json
```

```json
{"uwb": "UltraWideBand/trial1_smoothed.csv",
 "zones": "UltraWideBand/zone_definitions.csv",
 "cameras": {"Z1": ["RZ1_Cam1/video1_MaskTracker"], "Z2": ["RZ2_Cam2/video1_MaskTracker"]},
 "offset_s": 120.1,
 "out": "ledger",
 "gone": {"F9476": "2026-02-16 10:32"}}
```

Track the boxes' videos with **Save masks** on, draw or confirm the exits, and run `mtt_counts` on them first. Then:

- a change of place is cheap when the box's camera saw an animal come or go at that moment, dear when it was
  recording and saw nothing, and in between when it was not recording;
- a box holds at least the animals its camera shows;
- pings are weighed for how long their errors last, so an hour of rest does not outvote a door;
- all animals are placed together, so one animal's place can follow from the others'.

`offset_s` is the camera clock minus the UWB clock; instead, `calibration` can name the `calibration.json` that
`name-chases` wrote. Optional: `start` and `stop` (camera clock), `arena` (x0, x1, y0, y1 in metres), `video_starts`
(when the file names do not tell the time). Boxes without a camera are placed by UWB alone.

`ledger.csv` has one row per stay with its `margin`: how much worse the best history is that puts the animal somewhere
else. A second is *sure* at 6 or more. `ledger_seconds.npz` has the place and margin of every second. The solution is
exact and its size grows quickly with the group: up to 7 animals with 4 boxes.

### Reading head caps (or other marks)

When every animal wears a mark that a camera can see from above, such as an ID written on a white head cap or a pattern
bleached into its back, FNT can learn to read it. **Nobody labels anything**: at many moments the UWB tags put exactly one
animal in a box and all the others well away, and the camera's picture at such a moment shows a known animal.

```bash
python -m fnt.videoTracking.mask_tracker_cli learn-caps --config caps.json
python -m fnt.videoTracking.mask_tracker_cli read-caps --reader <out folder> <_MaskTracker folders, or folders of them>
```

`caps.json` is a `ledger.json` with a `model` (a Mask Tracker model that finds the animals). The videos need not be
tracked; name them under `videos`:

```json
{"uwb": "<FNT UWB CSV>", "zones": "zone_definitions.csv",
 "videos": {"Z1": ["RZ1_Cam1/*_processed.mp4"], "Z2": ["RZ2_Cam2/*_processed.mp4"]},
 "model": "<model folder>", "out": "caps", "offset_s": 121,
 "gone": {"F9476": "2026-02-16 10:32"}}
```

`offset_s` is the camera clock minus the UWB clock. The run first looks at 120 of the moments: if the camera does not
mostly show exactly one animal, the clocks (or zones, or model) do not fit and it stops, before anything wrong is learned.
Give an animal whose tag stopped under `gone`, or no moment after that counts.

`learn-caps` learns from the first days, tests itself on the later ones, then learns again from all of them. In `out`:

- `reader.pt` and `reader.json`: the reader, with the test's result.
- `test.csv`: every picture of the later days with the tag's name, the name read and its chance.
- `check_these.jpg`: pictures where the reader is sure of another name than the tag's. Look at these: it is either a
  wrong reading or two tags mixed up.
- `pictures/` and `pictures.csv`: what it learned from. They are used again; move `pictures.csv` away to collect new ones.

`read-caps` writes into each `_MaskTracker` folder `cap_reads.csv` (one row per picture, every 2 s) and
`cap_evidence.csv`: one row per stretch of a track in which the animal touched no other, with the best `animal`, its
`margin` over the next in nats (3 is about 20 to 1, 6 about 400 to 1), the evidence for every name (`ev_<name>`) and, when
names start with M or F, the `sex` with its own `sex_margin`: the letter is often legible when the number is not. A
picture is left out when another animal reaches into it.

**How well it works** (one VoleCosm trial, six voles with IDs written on white caps, infrared shelter cameras, 2026-12-31):

- One picture, on later days the reader never saw: 91% right (chance 17%). Where it is sure (78% of pictures) 98.6%. Sex alone: 93%.
- A night the reader never saw, against the location ledger: two voles seen apart at the same moment got exactly the two
  right names in 97% of 720 moments (chance 7%; five pairs, 19 ten-minute blocks).
- An animal with few pictures to learn from is read worst (79%, but only 24 test pictures).
- Marks change: a reader should learn from days spread over the whole trial, and each trial needs its own.

The evidence is meant to be weighed **together with** the tags and the tracks, not to replace them. An unreadable cap says
nothing, and many pictures of one resting animal count for little more than one. `mtt_identity`, `location-ledger` and
`name-chases` do not use it yet.

### Who huddles with whom

```
python -m fnt.videoTracking.mask_tracker_cli social-contacts --config ledger.json
```

A huddle is a group of touching animals in a box that stays put for 30 s or more. No behaviour model is needed: the
masks give the group, `mtt_counts` its size, and the ledger its members. Two animals must be seen in it (two masks, or the
area of more than one): one vole asleep in view while another is hidden in the box is no huddle. Members are **sure** when that group is the
only one in the box, is as large as the number of animals the ledger has there, and the ledger is sure of each.
Otherwise they are **possible**, and their time is kept in a column of its own.

- `huddles.csv`: each huddle's box, start, stop, size and members.
- `huddle_pairs.csv`: the seconds each pair spent in each huddle, sure and possible.
- `pair_totals.csv`: hours per pair, beside the hours both tags were heard. Compare pairs by `share_of_heard`: a tag
  that was silent for a day cannot huddle.
- `huddle_bouts.csv`: the huddles as a review session. The window draws **one outline round the whole pile**, no fill,
  with its members' names above it ("?" after a name that is only possible); other animals get a thin grey outline. A
  long huddle plays as a time lapse, from just before it forms to just after it ends. After the first answer it asks
  whether the members are right.

  ```bash
  python -m fnt.videoTracking.behavior_review --bouts <out>/huddle_bouts.csv --ethogram "huddle,contact,none"
  ```

Any bout list can show a group this way: give it `tracks_h5` and a `group` column, `frame:names@x,y;frame:names@x,y`
(who is in the pile from that frame on, and where it lies).

### Rest

```
python -m fnt.videoTracking.mask_tracker_cli rest-bouts <_MaskTracker folders, or folders of them>
python -m fnt.videoTracking.mask_tracker_cli rest-bouts --config ledger.json
```

Finds when animals lie still, from the saved masks, without a behaviour model. Masks
that touch are one group, so a pile needs no telling apart. A group is still when less
than 5% of its outline changes in a second (`--still`; the middle value over 11
seconds). Still for 10 s is `quiet`, for 40 s `rest`. Stirring for up to 3 s does not end
a bout. In mice 40 s without movement agrees with sleep on EEG; in other species take
it as rest.

`--reuse` keeps the tables of videos already done since they were tracked. Folders without a readable track (not tracked yet, or a run that broke off) are named and left out. Each folder gets `rest_seconds.csv` (change and roundness by second: near 1 is curled
up, low is stretched out) and `rest_bouts.csv`. With `--config` (after `location-ledger`)
the ledger's folder gets `animal_rest_bouts.csv` and `animal_rest.csv`: each animal's
bouts, the company it had, and the share of its time in filmed boxes spent at rest. An
animal counts as resting when every group in its box is; seconds in which only some are
stay out.

### Midline keypoints

Keypoints along the body come from the masks themselves, with no keypoint
labelling: each frame's mask is thinned to its spine, the spine's ends are
extended to the mask's edge, and five keypoints are placed along it (nose,
neck, mid, hip, tail base, plus the tail tip when the tail is in the mask).

```bash
python -m fnt.videoTracking.mtt_midline <tracked videos, folders or .txt lists> \
    [--head bright|motion|none] [--objects largest|all] [--scale auto|N] [--workers N] \
    [--frame-workers N] [--skip-existing]
```

`--workers` runs that many videos at once; `--frame-workers N` splits each
video's frames across N processes (a long or crowded video, such as a mesocosm
overhead camera with several enlarged animals). Each frame's midline is worked
out on its own and the head/tail orientation over time is done afterwards on
the joined results, so the CSV is the same as with one process.

`--objects largest` (default) does one animal, the track with the most frames
(an open field). `--objects all` does every tracked animal (a mesocosm or any
group video): each is oriented along its own frames, and the CSV has one row
per animal per analysed frame with its `object_id` (with a frame step, only the
analysed frames).

Small animals are analysed enlarged. The size limits (smallest mask, smallest
head marker, tail length) were set on open-field voles, whose masks are about
7000 px. When a video's median mask is smaller, `--scale auto` (default)
enlarges each crop to that size first: a mesocosm overhead vole of about
560 px, with a hat 6–8 px across, is enlarged about 3.5×. Every value in the
CSV is still in the video's pixels. `--scale N` sets the factor by hand.

The video must have been tracked with **Save masks** (`--save-masks`). Which
end is the head is decided from a head cue and kept consistent from frame to
frame:

- `bright` (default): a bright marker on the head (a tracking tag or headcap),
  the largest patch in the mask brighter than the body by `--bright-delta`
  grey levels (40);
- `motion`: the end leading the direction of travel, for animals without a
  marker. This is a weak cue: on VoleCosm open-field videos it agreed with the
  head marker on only about 70% of moving frames (animals turn, back up and
  move sideways), so check the orientation before relying on it;
- `none`: frame-to-frame continuity only; the first frame's head end is
  arbitrary.

Written to `<video>_MaskTracker/<video>_midline.csv`, one row per frame, in
pixels: the keypoints, body and tail length, head and body direction, the
head-body angle, bend, total turning, the mask and marker area (frames without
a marker hold their orientation from neighbouring frames), and `ok` (the frame
had a usable mask). A 10-minute video takes about 5 minutes per worker.

### Overhead camera to floor metres

```bash
python -m fnt.videoTracking.mtt_floor fit --outline <a run_settings.json or ROI json> \
    --arena X0 X1 Y0 Y1 [--flip-x] [--no-flip-y] --out floor_map.json [--check-frame frame.png]
```

A wide overhead lens bends the arena's straight walls outward, so a plain
perspective mapping is off near the walls. `mtt_floor` uses the floor outline
drawn as the camera's ROI (it follows the walls): it fits the lens's radial
distortion so the outline's points along each wall become straight (points off
a wall's smooth curve, such as notches cut round boxes, are left out),
intersects the four walls for the floor's corners and maps them onto the arena
rectangle in floor-plan metres (`--arena`; by default the image's top is the
plan's high y). `--check-frame` draws the floor grid on a frame to look at.
In Python, `FloorMap.load(path).to_floor(pixels)` gives metres and
`to_pixels(metres)` goes back; `FloorMap.align(pixels, targets)` fits a robust
affine onto another tracking system's coordinates (for example UWB positions
matched to the same animals), so the two can be compared directly. On the
VoleCosm overhead camera the walls' bow went from about 3% to 0.7% of a wall's
length.

### Names across cameras (UWB)

```bash
python -m fnt.videoTracking.mtt_identity identity.json
```

For an arena filmed by several cameras whose animals also wear position tags
(UWB): it names every track and hands names between cameras. Tracks from the
cameras must share frame numbers (clock-synced clips, `fnt-grid --clips`).
UWB is too coarse indoors to name animals moment by moment, but it is
trustworthy when an animal is alone, so names are anchored there and carried
along the tracks:

- **Tracklets**: each camera's tracks, cut where they jump faster than an
  animal moves or are lost for long; an overhead camera's positions go to floor
  metres through its floor map (`mtt_floor`). On the overhead camera a second
  mask on an animal already detected in that frame (two masks overlapping,
  typically the whole body and the head alone) is left out first; the larger
  mask is kept, since the higher-confidence one is often the head. Set
  `"dedupe": true` or `false` on a camera to change this (off for zone cameras).
- **Anchors**: a zone camera that sees one animal while UWB has exactly one
  animal in that box and all others clear of it; an overhead animal whose
  nearest UWB animal is close, the next one far, and no other animal near it.
  A tracklet anchored to two animals holds a swap and is cut between them.
- **Links**: handoffs (a zone tracklet ends in one of its camera's exits, from
  the Exits window, and an overhead tracklet starts by that box within a few
  seconds, or the reverse) and bridges (a tracklet ends and another starts close
  by soon after in the same camera: mask flicker), plus doorway links: in a
  frame where exactly one zone detection touches an exit and exactly one
  overhead detection is at that exit's door on the floor (within 0.15 m), the
  two are one animal seen twice, and their tracklets get a strong link. The
  door positions are taken from the data (the overhead position of the one
  animal by the box while one zone detection touches the exit) and saved as
  `doors.json` in the output folder; a later run reads that file, so a door
  can be moved by hand, and `--derive-doors` places them again.
- **Names**: one integer programme names all tracklets at once. Anchors decide,
  the plain UWB distance breaks ties, and a link whose two ends get different
  names costs its weight, so a name travels along a chain. No animal is on two
  tracklets at once (except the two views of an animal in a doorway: the
  overhead view stays within 0.5 m of the box for 90% of the shared frames) or
  in two places further apart than it could run in the time between. A tracklet
  nothing anchors or links stays unnamed; a chain whose evidence barely favours
  its name is marked unsure.
- **Conflicts**: when one of those rules leaves a tracklet unnamed that its
  anchors or UWB name, because the animal is already on another tracklet for
  part of that time, the tracklet is cut around that stretch (widened by the
  time the animal would need to get between the two places) and the names are
  solved again, up to 3 rounds. Only the stretch in conflict stays unnamed,
  not the whole tracklet (a long zone tracklet once lost all its names to a
  short overhead one).

`identity.json` gives the clock time of frame 0 (`start`), the frame count,
the UWB CSV and its columns, the UWB clock offset (`uwb_offset_s`: UWB second =
video clock second + offset), the zones CSV (box corners in metres) and, per
camera, its Mask Tracker folder plus either its `zone` and `exits` or its
`floor_map`. It writes `identities.csv` (one row per tracklet: camera,
object_id, first and last frame, animal, unsure, anchors), `links.csv`,
`doors.json`, and `duplicates.csv` / `door_links.csv` when there are any.
On a VoleCosm minute it named 83% of tracked detections, 4% of them unsure; a
box holding several animals at once is never anchored, so its tracks take their
names from the doorway handoffs.

**Grouping events (names through contact):** when animals touch on one camera,
the tracker often breaks their tracks or swaps their ids as they part. So
naming works on the touching itself:

- Where an animal's box comes within `contact_px` of another's, its tracklet is
  cut where the contact starts and where it ends.
- Contacts that overlap in time make one grouping event.
- Every tracklet going into the event is linked to every tracklet coming out
  (`w_group`). These links replace the short-gap bridges between them, which
  would otherwise settle which-is-which on proximity alone.
- Each way of matching the in-pieces to the out-pieces breaks the same number of
  links, so the choice is made by the evidence before and after the group:
  anchors, and each animal's UWB track along the whole chain, forward and back.

On VoleCosm VC-T015 (RZ2, one 2-hour file), this cut the name changes on one
vole at the same spot from 72 to 46. Names given during contact stay `unsure`.

**Box maps (where in a box):** a zone camera's picture can be mapped onto the
floor (`mtt_box_map`: a homography, pixels to UWB metres, in `box_map.json`
beside the videos, keyed by camera like `exits.json`). Each track's UWB distance
then counts where in the box the animal is, not only whether it is in it. That
breaks the tie between two animals in one box when they are apart.

```python
from fnt.videoTracking.mtt_box_map import fit_box_map, save_box_map
r = fit_box_map(pixel_xy, uwb_xy)          # lone-animal moments; RANSAC, best of several
save_box_map(video_folder, "VoleCosm_Camera2", r.pop("H"), **r)
```

`mtt_identity` uses `box_map.json` on its own when it is beside a camera's
videos. A camera's `"box_map"` in identity.json can also give the path or the
matrix, or `false` to switch it off.

On VoleCosm VC-T015 the maps were fitted from four days of moments with one vole
on camera and one UWB animal in the box:

- UWB's median error inside the 0.51 m box was 0.12–0.14 m.
- Two voles 0.2 m or more apart were named right 86–100% of the time; two
  touching, at chance.
- Names given while two animals were together stay `unsure`, and Fusion View
  draws those animals as `?` (grey, thin). A name is carried along each track
  from the moments the evidence is plain (a vole alone, or UWB telling two
  apart), forward and back, so a `?` marks where names could swap. The
  *Guess names where unsure* toggle (`tracked_grid --guesses` when
  rendering) draws the naming's best guess there instead, faint.
- With UWB hidden in alternating 5-min windows (VC-T015, six 2-h resource-zone
  videos, ~120,000 lone-vole moments), names carried in from outside the
  windows were right 65% of the time, wrong 0.3%, `?` 35%. Confident names
  were right 99.5%; a `?` is a stretch no evidence reaches, where a guess is
  right only about a third of the time (chance for three voles).

An animal counts as in the arena only from its first UWB fix to its last, so
nothing seen before its release (hands at the release point) takes its name.
On the 35-minute VoleCosm VC-T005 drop test each vole was first named within a
minute of its UWB release.

**Corrections**: `corrections.csv` in the `out` folder (camera, object_id,
frame_first, frame_last, animal; `none` = not an animal), written by the
Fusion View window. Tracklets are cut at each correction's ends and the
stretch inside keeps the name given, every other rule still applying, so a
correction renames whatever its chain carries. A correction the rules can't
meet (the same animal twice at once) is reported, not forced. `identities.csv`
marks corrected tracklets (`fixed`).

### Fusion View

```bash
python -m fnt.videoTracking.fusion_view identity.json [--at HH:MM:SS | --at FRAME]
```

A window for checking and correcting the names, without rendering a video:
the camera grid drawn live with each animal's mask, keypoints and name. `--at`
opens it at a clock time on the run's day, or at a frame.

- **Masks are outlines** in the animal's colour, so you can read the ID written
  on a head cap through them and check the name against it. **Fill masks**
  brings back the shaded mask.
- **Missed detections:** a named animal the model missed for up to 1 s keeps
  its last outline, dashed, instead of blinking out.
- **Hidden animals:** where `mtt_counts` has run on a camera's tracks (its
  `counts.csv`, `count_events.csv` and `segments.csv` beside them), an animal
  that went out of sight away from an exit stays as a hatched ghost at its
  last outline, with its name. It stays until it comes back into view or the
  count lets it go (`left unseen`, with UWB).
- **Counts:** each counted camera shows its count, seen + hidden = in the
  zone, beside UWB's. The legend says which camera an animal is hidden in.
- **One camera:** a single-camera identity.json (`"layout": "RZ2"`) shows the
  camera at its own proportions with the legend beside it.

- **Play and scroll**: slider, play/pause at 0.25-8x, step by an analysed
  frame, a second or ten seconds (arrow keys, Shift, Ctrl; Space plays, whatever
  was clicked last; a jump while playing plays on from the new place). A
  timeline has a row per animal, coloured by the camera that names it (faint
  where unsure); click it to go there. Tracks made at a frame step play their
  analysed frames only (option).
- **Zoom**: pinch on a trackpad or touch screen, Ctrl+scroll or the mouse
  wheel zoom about the pointer (up to 12x); drag, or scroll with two fingers,
  to move about; `+` / `-` / `0` (or the -, Fit, + buttons) zoom in, out and
  back to the whole grid. Zoomed in, the grid is drawn at 4K so the cameras and
  labels stay sharp; whole, at 1080 for speed. A click that doesn't drag still
  picks an animal.
- **Show** (toggles): masks (outlines; fill), keypoints, names (`?` where
  unsure; or the naming's guess, faint), exits (green),
  hidden animals (ghosts), counts, video tails, UWB positions
  (a filled dot and the animal's name on the overhead camera; who UWB puts in
  or near each box on the zone cameras), UWB tails, a floor map in metres with
  the video positions (squares) and UWB positions (dots and names) side by
  side, and the legend, which gives each animal's distance between its video
  and UWB positions. Tail length is set in seconds. The UWB positions are the
  file named by `uwb` in identity.json as they are: with FNT's smoothed export,
  its smoothing (e.g. a 10-s forward-backward EWMA) shows as UWB cutting
  corners and falling short of fast runs.
- **Go to** (N / P): the next or previous unsure name, name change on a track
  (a possible swap), handoff between cameras, long unnamed track, or
  correction.
- **Correct**: click an animal to see its track, frames, name, margin, anchors
  and its mean UWB distance to every animal over the stretch, then name the
  stretch (or from here on, or up to here) as an animal or as not an animal.
  Corrections are saved at once; **Re-solve names** runs the naming again with
  them held (about half a minute for a 35-minute test) and redraws. Corrected
  names are drawn in a white frame.
- **USV lane** (when identity.json names the trial's USV folder): under the grid, a
  spectrogram strip (15-125 kHz) of the microphone around the playhead, MAD's
  detected calls drawn as boxes (fundamentals bright, harmonics faint) and call
  bouts as an orange band. Mic N belongs to the zone camera of zone N: on
  **Auto** the strip follows the zone camera under the pointer (or the animal
  last clicked); choose a mic, or **All mics** stacked. The wheel over the strip
  shows more or fewer seconds (2-60; ±5 s to start); drag it to scrub, click it
  to go to that moment. **Bout** buttons and `[` / `]` step to the previous or
  next bout (on Auto the strip moves to that bout's mic); "USV call bout" is
  also a **Go to** kind. **Audio = video clock +** sets the clock offset in
  seconds (the PC's clock, which Avisoft and UWB share, minus the video's:
  -121 in VoleCosm, the same as `uwb_offset_s`, which is the default); fine-tune
  it with a sound you can see. Bouts come from the trial's bout table
  (`<trial>/usv_bouts/*_usv_bouts.csv`: `mic`, `start_utc_s`, `end_utc_s` in PC
  time), or, without one, from the calls themselves (fundamentals no more than
  the **Bout gap** apart). The microphones come from identity.json's `usv`
  entry; **File > Set USV folder...** picks the folder (and, optionally, the
  bout table), writes them there and reopens the trial. Nothing is guessed from
  where the cameras' files sit, since folder layouts differ between projects:

  ```json
  "usv": {"dir": ".../VC-T005_prairie_anosmic-saline/UltrasonicVocalizations",
          "offset_s": -121, "bouts": ".../usv_bouts/VC-T005_usv_bouts.csv",
          "tz": "America/Denver"}
  ```

  The wav names are the PC's local clock; `tz` names its time zone (default:
  the zone of identity.json's `start`). The strip is made off screen a few
  seconds at a time (Avisoft's compressed wavs are cut exactly, without
  decoding them from the start) and kept, so playing on is smooth.

Jumping far takes up to a second (the clips have a keyframe every ~8 s);
playing on and stepping are quick.

## Fixed cameras: moving animals and chases without a model

For a camera that does not move, filming a scene where nothing moves but the
animals (an indoor arena or cage: no wind, no passing shadows), the moving
animals can be found with no model and no labels. Every patch of the picture
that differs from the scene's background **and has just changed** is an animal,
or something an animal has just pushed. These patches are **motion particles**:

- The background is the median of frames from the last minute, so an animal
  that sits still joins it and one that moves through does not.
- A patch that differs from the background but has not changed in the last
  ~0.13 s is not a particle: a sitting animal, the place it sat in, an object
  left somewhere new.
- Particles are linked into tracks from frame to frame. A pushed object's track
  is short and ends where the object came to rest, so it is dropped; an animal
  keeps going.
- Two animals in contact are one patch; both tracks follow it, marked merged.

A still animal is, by design, not a particle. Use this for what moves: counting
fast social events, and finding the running, blurred animals a mask model
loses. It is not for outdoor video or a camera that moves.

The only thing to give is the body length in pixels (nose to tail base). If it
is left out it is guessed from the video and printed; check it against a frame.

### Counting chases

A **chase** is one animal running along the trail another has just run: it is
running (3.75 body lengths a second or more), within about a body length of
where the other ran 0.13 to 1.6 s earlier, and heading the same way. Stretches
of this less than 8 s apart are one chase, and a chase counts when at least 8
body lengths of trail were followed at a mean of 5 body lengths a second.
Animals running side by side, or at the same time in different places, are not
on each other's trail. No identities are needed, so this counts chases for the
whole group.

```bash
python -m fnt.videoTracking.mask_tracker_cli motion-chases --windows windows.csv \
    --out <folder> --body-px 40 --roi <project or model folder> [--live-preview on|off]
```

`windows.csv` lists the stretches to count: columns `video`, `start_s`,
`dur_s`, and any others you want carried to the outputs (trial, night, ...).
`--videos <files>` with `--start` and `--seconds` does the same for whole files.
`--roi` looks only inside a Mask Tracker project's (or model's) outline, and
`--exclude X0,Y0,X1,Y1` leaves out a box such as a burned-in clock, which
changes every second.

To count many hours, split the stretches over several runs, each with its own
`--out` folder, and give every run `--threads 1` (picture work and video reading
on one processor thread each). The tracks are the same, and each run takes about
a third less processor time than when it spreads its picture work over every
core.

With an NVIDIA graphics card, the background picture is worked out on it, about
8 times faster than on the processor for a 1080-line arena. The tracks are the
same with and without one. Each run then takes about 250 MB of the card's memory
and 400 MB more of the computer's; `--device cpu` leaves the card to another job,
and a run that finds the card full carries on with the processor. Reading the
video, now the longest step, is always done by the processor. A run that was stopped picks up where it left off.

A chase is one animal's pursuit. Pieces of trail-following by the same chaser
(the same track, or a track that picks up within three seconds near where it
ended: tracks break when an animal passes under something) that overlap or
follow within two seconds are one chase, even when the animal chased changes:
a chaser that turns from one animal to the next without stopping. After a
longer pause, up to eight seconds, they are one chase only when the chased
animal is the same too: an animal that chases one, wanders, and then chases
another has made two chases. The chaser is never also the chased in its own
chase; a piece that says so (the two turning round at the end) is dropped.
`chases.csv` lists each chase's pieces in `pairs`
(`leader>follower@frame0-frame1;...`). What tracks alone cannot settle: which
animal is which when several run close together, and whether a track that
picks up after a break is the same animal; those need masks or tags.

`recount-chases --chases <folder> --out <new folder>` counts a folder again
from its saved tracks, with the rules as they are now, without reading any
video: the way to try a change of rule on stretches already tracked.

`--scene box` is for a small box with one way out seen by its own camera (a
nest box, a resource zone). A chase there is too short to leave a trail; it
counts when two animals run at once and both leave within 1.5 s and two body
lengths of each other.

The output folder gets:

| File | Holds |
|---|---|
| `chases.csv` | One row per chase: video, frames, seconds, trail followed (body lengths), the follower's speed, the two tracks, where |
| `windows.csv` | One row per stretch with its number of chases |
| `bouts.csv` | The chases as a behaviour review session |
| `<video>_<frame>_tracks.csv` | Each stretch's tracks: place, speed, merged or not, and the patch's area, axes, angle and changing share (`--no-tracks` leaves them out) |

**Live preview.** While it counts, a window shows the video being worked on with what
the tracking sees drawn on it: each moving animal's patch and the trail of its last two
seconds (orange when it is running, with its speed in body lengths a second; grey when
slower), the outline of the area looked at, and a blue ring with a number where each
chase happened. Below are the video and place in the stretch, how many animals are
moving, the chases seen so far and a progress bar for the whole run. The chases in the
window come from running the rule on the last half minute every few seconds, so they
show a moment after they happen; the count itself is made from the whole stretch when
it ends. The window only watches: closing it turns the preview off and the count
carries on. `--live-preview off` runs without it.
Drawing takes about a twentieth of the run's time at most: on a busy machine
the picture simply changes less often. `extract-frames`, `predict-frames`,
`flatfield-build`, `behavior-window`, `motion-behaviors`, `find-fights` and `chase-clips` have the
same window and switch; the environment variable `FNT_LIVE_PREVIEW=off` turns it off
for a whole session.

A run that is stopped picks up at the next stretch not yet in `windows.csv`.
To look at what was counted, open `bouts.csv` in the review window (accept,
reject or relabel each one):

```bash
python -m fnt.videoTracking.behavior_review --bouts <folder>/bouts.csv
```

`--view-size 860` makes the video bigger (640 screen pixels a side unless you say
otherwise), which helps when a bout shows a whole room. Paths in the list may be
relative to it, so a folder with the list and its clips can be reviewed on another
computer.

In that window **Save clip (C)** writes the bout on screen, as shown (labels,
border, timeline), to an MP4 in a `clips` folder beside `bouts.csv`. Labels sit
on see-through plates, so an animal passing behind one stays visible. **⚑ Needs
review (V)** flags a bout that is neither right nor wrong as it stands (the
wrong animal marked, too many animals to tell); it is saved as `flag` in the
review file, to be looked at again. **Undo (Z)** takes back the last decision and
shows that bout again. **Speed trace (T)** shows the two animals'
speed against time under the clip (off to start with).

**Bouts with names.** When the tracks file has a `name` column (the animal on
each track, frame by frame, for example from UWB tags), the name stands before
the label ("M9384 chase →", or "?" where it is not sure) and the other named
animals get a thin grey ring. A `tags_csv` column in the bout list (a file with
`frame`, `name`, `cx`, `cy` in video pixels) draws the tags' own positions as
small diamonds, so you can see what a name rests on; **U** hides them. After the
answer to what the bout is, the window asks **Are the names right?**: **A** yes,
**W** the two are swapped, **R** wrong, **S** can't tell. Both answers are saved
(`names_ok`, with the names shown in `names`). Rejected and skipped bouts, and
bouts where no name is sure, don't ask. `--pad 2` shows two seconds before and
after each bout instead of half a second.

**Films for a quick look.** `chase-clips` films what was counted, so a person
can judge the count in a few minutes without opening anything:

```bash
python -m fnt.videoTracking.mask_tracker_cli chase-clips --chases <folder> \
    [--explain 4] [--roi <project>] [--tiles 4x3] [--pad 2] [--max 100] [--speed]
```

| File | Shows |
|---|---|
| `chase_reel.mp4` | Every chase in turn, cut close around the animals: each moving animal's trail, the chaser (orange) and the chased (blue) marked, another running animal yellow, a slow one grey; the chase's place, time, trail length and speed written on it; an orange border while the chase lasts; `--speed` adds the two animals' speed against time under each clip |
| `chase_tiles.mp4` | The same clips twelve to the screen, each looping, page after page. Each tile carries the chase's number, the `bout_id` of `bouts.csv`, so one that looks wrong can be found in the review window and rejected |
| `chase_explained.mp4` | With `--explain N` (or `--explain-ids`): a few chases in four panels showing how each was found. 1: the video. 2: what differs from the last minute's background (blue) and what of that has just changed (orange), with the patches kept as particles outlined. 3: the particles linked into tracks, with speeds. 4: the rule at work: the band the leader has just run, the follower on it, and the trail followed so far against the eight body lengths a chase needs |

`motion-chases --clips` writes the reel and the tiles at the end of a count.
The films need the tracks (so not `--no-tracks`); give `--explain` the same
`--roi` and `--exclude` the count was made with. H.264 through ffmpeg when it
is installed, else OpenCV's MPEG-4.

Every frame of each stretch is decoded; expect 60 to 90 frames a second on a
1080p video (4 to 6 times real time at 15 frames a second).

**Basic behaviours from the same tracks.** `motion-behaviors` scores a
`motion-chases` folder again, from its saved tracks, for everything that shows
in where the moving animals went and how fast. It reads no video, so a whole
trial takes minutes.

```bash
python -m fnt.videoTracking.mask_tracker_cli motion-behaviors --tracks <folder> \
    --out <folder>/behaviors --review 20
```

| Behaviour | Animals | What it is |
|---|---|---|
| `run` | one | at or over the running speed (3.75 body lengths a second) for a second or more |
| `dart` | one | a burst at running speed shorter than a second |
| `walk` | one | moving, under the running speed |
| `pause` | one | hardly moving (under 0.75 body lengths a second), inside a track |
| `approach` | actor, recipient | the two close in by 3 body lengths or more and end within 2; the actor did more of the closing |
| `leave` | actor, recipient | the two start within 2 body lengths and draw 3 or more apart; the actor did more of it |
| `near` | two, mutual | centres within 1.5 body lengths for a second or more |
| `follow` | actor, recipient | the actor moves along the trail the recipient has just made, too slowly for a chase |
| `chase` | actor, recipient | the chase rule of `motion-chases` |

It writes `behaviors.csv` (one row per bout: kind, frames, time, actor and
recipient track, place, the actor's speed, the other animal's top speed, path,
closest distance; for a chase or a follow these are the fled animal's top speed
and the closest the pursuer came),
`behavior_windows.csv` (one row per stretch: bouts and seconds of each kind)
and, with `--review N`, `behavior_bouts.csv`: N bouts of each social kind drawn
at random, which opens in the behaviour review window (the command prints the
line to run). The live preview shows each stretch's tracks with the bouts drawn
on them in colour.

`--species vole|mouse` picks that species' settings. Body lengths take care of
size but not of speed: at the same body lengths a second a vole may be fleeing
while a mouse is only walking. Every table has a `species` column and
`behavior_settings.json` holds the thresholds used, so a result always says
which settings made it. The vole and mouse settings start equal; neither has
been set against hand scoring yet.

What it cannot see: a sitting animal is not a moving patch, so huddling,
grooming, sniffing and fights without a pursuit need masks. Tracks are pieces
with no identity: an animal that stops and starts again is a new track, and
`near` ends when both animals stop. Bouts of different kinds overlap (a chase
is also a run and often an approach). The saved tracks are smoothed once
already, so the chase count here differs a little from `chases.csv` (8% more on
one vole trial). Apart from the chase rule the thresholds are first settings,
not yet checked against hand scoring.

**How well it counts.** Checked on the 2021_8x8 MUP trials (2026-12-19) against
a person's scoring of chases and fights in sampled 10-minute stretches (5
trials, 5 cameras, about 1,300 events): chases per trial-night from tracks
against hers r = 0.84, and trial totals 0.84 to 1.26 times hers. Event by event
about 0.6 of her events are found and about 0.6 of the chases found are hers;
those she did not score that were looked at were clear pursuits. Fights without
a pursuit are not found: at these resolutions a fight is not told from other
contact. Use the counts to compare groups and nights, not as a list of every
event.

### Two animals, or one counted twice

Motion can take one animal for two: a big one whose body and tail move apart, or one that changes from dark on bright to
bright on dark where it crosses a lit board. On such cameras let a mask model that knows them look at each chase:

```bash
python -m fnt.videoTracking.mask_tracker_cli confirm-chases --chases <motion-chases folder> --model <model folder>
```

It reads ten frames a second around each chase (at most 45, `--frames`) and keeps the chase when at least two of them
(`--least`) show two animals that both move; one animal running past another that sits still is not a chase.
`chases.csv` stays as it is; `chases_confirmed.csv` has every chase with `two_seen`, `two_moving` and `confirmed`, and
`bouts_confirmed.csv` is the list for the review window. A tail on its own does not count as an animal.

On the 2021 field boxes (30 fps, wood boards under one lamp) `motion-chases` counted 614 chases in 9.4 hours with two
animals about. Of 80 looked at by eye, most of them with two animals in the picture, 35 were clear, 14 doubtful and 31 one
animal running alone or past a sitting one. The check kept 31, 11 and 6 of these. It was set on these same 80, so
expect somewhat less elsewhere, and look at some of its answers on a new camera. It cannot help where the model misses the
second animal.

### Moments that could be fights

```bash
python -m fnt.videoTracking.mask_tracker_cli find-fights --chases <motion-chases folder> \
    [--from "2026-05-21 18:00" --to "2026-05-22 11:45"] [--top 50]
```

Fights are rare and short, and they matter, so this lists every moment that could be one, the most violent first, **for
checking by eye**. It is not a count of fights. It looks for two animals that are one patch for 0.4 s or more, whose centre
stays about where it is while much of the patch changes: it turns, or swells and shrinks. A runaway at the end, several
rounds within seconds and longer contact move a candidate up. Two running together, two circling a dish, and a huddle
in which somebody stirs are left out.

- `fights.csv`: one row per candidate with its score and what the score is made of (`contact_s`, `moved`, `turn_dps`,
  `swell`, `path_bls`, `bolt_bls`).
- `fight_bouts.csv`: the same list as a review session.

The tracks need the patches' shape, which `motion-chases` saves since 2026-12-30; track older stretches again. In the
two 10-minute stretches it was first tried on (VoleCosm overhead camera) it listed 28 candidates. Of those looked at
most were pairs meeting in a tunnel doorway or at the water dish. How many real fights it finds or misses has not been
measured. `--from` and `--to` use the `file_clock` column of `windows.csv`: start with the hours before a wound was seen.

### Names for the chases (UWB)

`motion-chases` counts chases without knowing the animals. When every animal wears a UWB tag, `name-chases` says who
they were:

```
python -m fnt.videoTracking.mask_tracker_cli name-chases --config chase_names.json
```

```json
{"chases": "MotionChases/trial1",
 "uwb": "UltraWideBand/trial1_smoothed.csv",
 "start_points": {"px": [[697, 853], [680, 213], [1370, 158], [1413, 812]],
                  "m": [[0.718, 0.714], [0.718, 2.305], [2.494, 2.305], [2.494, 0.718]]},
 "out": "MotionChases/trial1/names",
 "gone": {"F9476": "2026-02-16 10:32"},
 "leave_out": "MotionChases/trial1/people_in_view.csv"}
```

- `chases`: the `motion-chases` folder. Its `windows.csv` needs a `file_clock` column, the camera's clock at the start
  of each stretch (give it to `motion-chases --windows`; other columns are carried through).
- `uwb`: FNT's UWB export. The raw positions in it are used (`location_x`, `location_y`), not the smoothed ones, which
  lag behind a running animal.
- `start_points`: four or more places whose position is known in the picture and on the floor. Rough is enough.
- Optional: `gone` (animals that left early, and when), `leave_out` (clock times with people in view, columns `from`
  and `to`), `fps` (30), `frame_size` ([1920, 1080]), `offset_range_s` ([-30, 200], where to look for the camera
  clock minus the UWB clock).

**First the clocks and the floor.** Animals running alone settle both: each lone track is given the tag whose pings
lie closest along it, if the next best is far worse. From these come the picture-to-floor map and the clock offset,
one for each video file. They are kept in `calibration.json` and used again; `--recalibrate` fits them anew and
`--calibrate-only` stops there. Check `held_out_m` in it, the distance between pings and tracks that were not used in
the fit: 0.15 to 0.25 m is usual.

**Then the names.** Every tag's pings are scored along the whole tracks around a chase, 20 to 80 seconds before and
after it, and all tracks are named at once, so that no animal is in two places. `chases_named.csv` is `chases.csv` with
`leader_name`, `follower_name` and a margin for each: how much worse the best answer without that name would be. A
chase is `named` when both margins are 6 or more (`--sure`). In tests about 1% of such names were wrong. Below 6, treat
a name as a guess.

How many chases get names depends on how often the tags are heard, which differs between tags and trials: in ten vole
trials 23 to 80%. **Before you compare animals or groups, count how long each tag was heard**: an animal whose tag was
silent is missing from the names, not from the chases.

`--shift 420` is a chance check: with the UWB clock moved by seven minutes hardly any chase should be named.
`--parts` also writes the names given by the pings before, after and during the chase alone, which should agree.

### With the mask model

Against 363 hand-drawn masks on the 2021_8x8 overhead camera, 82% of moving mice
had a particle on them (95% of the fastest; median overlap 0.70 IoU) and 98% of
particles were on a mouse, while the mask model saw 86% of running mice in the
middle of a chase (61% in its worst trial). So the two cover each other: the
model for animals at rest, motion for the running ones.
`behavior-window --detector both` uses the model's masks plus every particle
the model missed; `--detector motion` uses particles alone. Chases found by the
trail rule are among the candidate bouts of every behaviour window, whichever
detector made the tracks.

## Labelling on another machine

A focus list can be labelled anywhere FNT is installed, e.g. on a laptop through
OneDrive:

```bash
python -m fnt.videoTracking.mask_tracker_cli pack-session --project <project> \
    --focus <list.txt> --out "<OneDrive>/sessions" --note "what to do"
```

copies the frames and their labels into a session folder that opens as an
ordinary project (`README.txt` inside says how). When it's done:

```bash
python -m fnt.videoTracking.mask_tracker_cli unpack-session --session <session folder>
```

merges the labels back frame by frame (the project's `annotations.json` is
backed up first). A frame whose labels changed in the project since packing
stops the merge, unless `--force`; `--dry-run` reports without writing.

## Zones in finished tracks (ROI Tool)

FNT's **ROI Tool** (`python -m fnt.sleapProcessing.sleap_roi_tool_pyqt`, or the main GUI)
measures time, entries and distance in zones drawn on each video: for an open field, the
tracking area, a scale bar (e.g. one floor edge, 39.5 cm) and the floor's four corners;
the centre zone is the floor shrunk to half its area. It reads a Mask Tracker track
(`<video>_MaskTracker/trajectories.csv`), a SLEAP
analysis CSV or a SimpleTracker CSV. Folders or videos named on the command line open
already loaded.

A video's drawing is saved as `<video>_roiConfig.json` as soon as the video is added to the
queue (in the `_MaskTracker` folder for a Mask Tracker track), so a cancelled run or a closed
window loses nothing. A saved drawing loaded for another kind of track keeps only the
keypoints that track has (a Mask Tracker track names its animals `vole_1`, ...).

Saved drawings run without the window:

```bash
python -m fnt.sleapProcessing.roi_cli <folders or roiConfig.json files> --source mtt --workers 8
```

Every video's CSVs (position coordinates, zone occupancy, `<video>_roiSummary.csv`) are
written first, a few seconds each, then the tracking plots and tracked videos, which take
minutes each, `--workers` at a time. `--data-only` stops after the CSVs; `--visuals-only`
makes only the plots and videos. Outputs go where the window put them; the drawing itself is
not rewritten. Folders named like backups or to-delete are skipped.
