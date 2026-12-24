# fnt/videoTracking

Mask Tracker and Simple Tracker, and the tools that work on their tracks. The user documentation is in `docs/`:

- [Mask Tracker](../../docs/tools/mask-tracker.md): labelling, training, tracking, exits, identities, chases, Fusion View
- [Video Tracking](../../docs/tools/video-tracking.md): Simple Tracker and the ROI Tool

| Module | Does |
|---|---|
| `mask_tracker_gui.py`, `mask_tracker_cli.py` | The Mask Tracker window and its command line |
| `mask_tracker_annotator.py` | The labels (`annotations/annotations.json`) |
| `mask_tracker_inference.py`, `yolo_inference.py`, `mask_tracker_parallel.py` | Tracking videos with a trained model |
| `mtt_runs.py` | What a tracking run leaves in its folder, and finding videos to track |
| `motion_particles.py`, `trail_chase.py`, `motion_behaviors.py` | Tracking by movement, chases, and simple behaviours, without a model |
| `fusion_view.py`, `behavior_review.py`, `track_proofreader.py` | Looking at tracks and correcting them |
| `simple_tracker_gui_v2.py` | Simple Tracker |

Tests: `tests/videoTracking/`.
