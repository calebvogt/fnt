# Audio / USV

Tools for processing, detecting, and classifying ultrasonic vocalizations (USVs) and other audio signals. Supports high-sample-rate recordings (up to 250+ kHz) commonly used in rodent vocal communication research.

Launch any tool from the FNT main GUI **Audio** tab.

## Mask Audio Detector (MAD)

Project-based spectrogram labeling, training, and inference tool. See the [MAD Overview](../mad/overview.md) for a full description of the pipeline.

- **Interactive spectrogram viewer** — pan, zoom, and adjust frequency range across the full recording
- **Paint-based labeling** — brush and SAM2-assisted tools to paint call masks directly on the spectrogram
- **Label workflow** — pending → confirmed or rejected annotations
- **Training** — train a U-Net segmentation model on labeled examples within the GUI
- **Inference** — run trained models on new recordings; review and correct predictions
- **Project system** — references recordings where they live; the project folder holds the training data and models
- **Output** — a `<recording>_FNT.mad` file beside each wav (masks, detections, review status), exported to CSV on request

## Classic Audio Detector (CAD)

Signal-processing detection and review tool, no trained model. See the [CAD page](cad.md) for the pipeline and every output column.

- **Spectrogram-based detection** using configurable thresholds and filters (frequency band, energy threshold, duration, bandwidth, SNR, tonality, entropy, sweep rate), with saveable species profiles
- **Review** — accept, reject or skip each call; add, resize or re-draw calls by hand, re-measured automatically
- **Per-call statistics** — timing, frequency (min, max, peak, mean, 5-point contour), power, SNR, tonality, entropy and contour shape
- **Harmonic linking** — harmonics at 2× and 3× the fundamental are labelled and grouped with it
- **Output** — a `<recording>_FNT_CAD_detections.csv` beside each wav, one row per call, saved after every edit

## Compress Audio Files

Makes smaller WAV copies of whole folders, written to a sub-folder (`proc` by default).

**The copies are not lossless.** Every file becomes 250 kHz and mono, by default in ADPCM (4 bits a sample instead of 16). That is fine for looking at and detecting vole or mouse calls, but a recording made faster than 250 kHz, or with several channels, loses information. Keep the originals if you may need them.

A file that fails is left out, and the window names it at the end; the originals are never replaced. **Skip files already compressed** carries on with an interrupted run.

```bash
fnt compress-wavs --input-dir path/to/wavs --start --skip-done
```

## Trim Audio File

Interactive audio trimming with spectrogram visualization, visual start/end selection, frequency filtering, and heterodyne playback for previewing ultrasonic content in the audible range. The cut is band-passed to the chosen frequencies and saved beside the recording as `<name>_trimmed.wav`; the recording itself is never replaced.

## USV Heterodyne Processing

Batch conversion of ultrasonic recordings to audible heterodyne signals — mixes the recording with a carrier frequency (default 40 kHz) to shift ultrasonic content into the audible range, with band-pass filtering to isolate the difference frequencies.

## Audio format support

The module uses **soundfile** for standard WAV formats and falls back to **FFmpeg** for exotic encodings (e.g., ADPCM). FFmpeg must be installed and on PATH for full format support — see [Installation](../installation.md).
