# Video Tracking

Three tools of the launcher's **Video** tab follow animals in video and say where they spent their time.

| Tool | Use it when |
|---|---|
| [Mask Tracker](mask-tracker.md) | Animals must be told from their surroundings by shape: shelters, bedding, several animals, long recordings. You label some frames, train a model and run it. Needs a graphics card to train. |
| Simple Tracker | A fixed camera, an even floor and animals that stand out from it, such as an open field test. No labels, no model, no graphics card. |
| ROI Tool | You have tracks from either tool or from SLEAP, and want time, entries and latency per zone. |

## Simple Tracker

Finds what moves against a learned background.

1. **Select Videos.**
2. **Draw Area**: the floor the animals can be on. Nothing outside it is tracked.
3. **Object Detection**: set the number of animals, and adjust the sliders until each animal is one blob. The **Background Subtraction** button switches between the video and what the tracker sees.
4. **Export options**: fill short gaps, and draw a tracked video.
5. **Add Video to Queue** for each video, then **Start Batch Processing**.

For each video it writes `<video>_positionCoordinates.csv`, a plot of the track, a heat map, `<video>_trackerConfig.json` (the settings) and, if asked for, `<video>_tracked.mp4`.

An animal that sits still for long becomes part of the background and is lost. Use Mask Tracker when that matters.

## ROI Tool

1. Select videos. Their tracks are found beside them: Mask Tracker, Simple Tracker, or a SLEAP table (`.csv`).
2. Draw the tracking area, the zones, and a scale bar if distances should be in centimetres.
3. Choose the body points or animals to measure, and add the video to the queue. This saves the drawing as `<video>_roiConfig.json`.
4. Start the batch.

| File | Holds |
|---|---|
| `_roiSummary.csv` | Per point: distance, and per zone time, latency to enter, entries and frames |
| `_roiOccupancy_<point>.csv` | The zone in each frame |
| `_roiPositionCoordinates.csv` | The positions used, after the tracking area and gap filling |
| `_roiTrackingPlot_<point>.png` | The path over the zones |
| `_roiTracked.mp4` | The video with zones and points drawn on it |

**Several animals in a SLEAP file.** Each track is measured on its own, and the tables have a `track` column. A file with several animals in a frame and no tracks is refused: track it in SLEAP first. Before 2026-12-24 such files were read as one animal, so the time in a zone was added up over animals and the distance counted the jumps between them. Run those videos again.

Saved drawings can be run again without the window:

```bash
fnt sleap-roi path/to/folder --workers 4
```

`--data-only` leaves out the plots and videos. `fnt sleap-roi --help` lists the options.
