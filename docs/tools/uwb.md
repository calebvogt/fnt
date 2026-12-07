# UWB Tracking

Preprocessing and analysis tools for **Ultra-Wideband (UWB)** positional tracking data. Designed for multi-animal tracking systems (e.g., Qorvo/Decawave DWM1001) used in field and laboratory neuroethology.

Launch from the FNT main GUI **UWB** tab.

## UWB PreProcessing Tool

Interactive GUI for loading, cleaning, and exporting UWB tracking data:

- **Load raw data** from `.db` (SQLite) or `.csv` files containing timestamped tag positions
- **Tag identity mapping** — assign animal IDs, sex, and metadata to each UWB tag
- **Deployment windows and off-animal intervals** — a Start/Stop per tag, plus any number of intervals when a tag was reporting but not on its animal (e.g. a head cap found off and re-attached); fixes in either are dropped from the preview and every export
- **Downsampling** — optionally thin every tag to a common read rate before the thresholds and the smoothing (see below)
- **Coordinate smoothing** — Savitzky-Golay, rolling average or median, or forward-backward EWMA, each with its window in seconds or in reads (see below)
- **Timezone handling** — convert UTC timestamps to local time
- **Day/night segmentation** based on a configurable light cycle
- **Visual preview** of smoothed trajectories per tag
- **Weather, sunlight and sky** for the site (latitude/longitude you enter or load from a site profile): a weather line, a daylight strip, the moon's phase, and a sky icon (clear, partly cloudy, overcast, fog, light/moderate/heavy rain, snow, thunderstorm) that follows the playhead in the preview and the video. Measured data win: rain comes from the weather station's gauge wherever it has a record and daytime cloud from measured sunlight; the Open-Meteo model fills only gaps and what nothing measures (night cloud, thunder, fog), and is labelled "model". Exported minute by minute to `{db}_sky.csv` with the evidence behind each minute
- **Regions of interest** — draw regions on the arena (or import the site XML's zones) for visit and occupancy tables
- **Contact and chases** — contact bouts between every pair of animals within a distance threshold, and directed chase bouts
- **Export** cleaned data, social and region tables, plots and animations, one trial at a time or as a batch queue

## Exports

Everything goes to `<database>_FNT_analysis/` beside the database, with the settings in `fnt_config.json`. The tables are in `csvs/`:

| File | One row per |
|------|-------------|
| `<db>_smoothed.csv` | fix of a configured tag inside its deployment window: raw and smoothed positions (m), local time, animal |
| `<db>_raw.csv` | the same fixes before smoothing (optional) |
| `<db>_SocialOverlapBouts.csv` | contact bout of a pair: `animal1`, `animal2`, `Day`, `Date`, `bout_start`, `bout_stop`, `duration_s`, `mean_distance`, `n_reads` |
| `<db>_behavior_events.csv` | directed chase: `behavior`, `actor`, `target`, sexes, `Day`, `bout_start`, `bout_stop`, `duration_s` |
| `<db>_ROI_bout_occupancy.csv` | visit to a drawn region: `SexID`, `Day`, `ROI`, `bout_start`, `bout_stop`, `duration_s`, `n_reads` |
| `<db>_ROI_DailySummary.csv` | animal, region and day: time in the region and its rank among the animals that entered |
| `<db>_sky.csv` | minute: weather, daylight and sky state, with the evidence for each |

Contact bouts are specific to the distance threshold and the bridging gap chosen at export; export again to try other values. Plots go to `plots/` and tracking or social-network animations to `animation_*/`.

**A queued export is one record.** The batch queue runs each trial in three passes: data (the tables), then plots, then the animation. Each pass makes only its own products, but `fnt_config.json` and `<db>_messageLog.txt` describe the whole run:

- The data pass writes `fnt_config.json`, including `filter_stats`, the run time and the product settings.
- The plots and animation passes add to that file instead of replacing it. Their own settings are added, but the data pass's product flags, `filter_stats` and `run_timestamp` stay.
- `passes` lists every pass with its time, FNT version and products, for example `data` (raw CSV, contacts, chases, regions), then `plots` (`save_plots`), then `animation` (`save_animation`).
- The message log gets each pass appended under its own header.

An export made in one go writes `passes` with a single `full` entry. Configs written before 2026-12-07 recorded only the last pass of a queued run: they say contacts, chases and plots were off and have no `filter_stats`, even where those files exist.

## Downsampling

Tags flashed with different rate pairs (10/1, 4/1, 1/1) record the same movement with very different numbers of reads. The thresholds compare consecutive reads, and a smoothing window in reads (Savitzky-Golay over 31) covers about 3–4 s of a 10/1 tag's track but 30–40 s of a 1/1 tag's. So distance, speed and chases come out lower for an animal on a slow tag because of the tag, not the animal. Resampling the exported positions to 1 Hz afterwards does not undo this, because the smoothing has already happened.

**Downsampling** (top of the preview's processing settings) runs first, before the thresholds and the smoothing:

- **None (all reads)**, the default: every read is used.
- **Random, to at most N reads/s**: each tag's time line is cut into bins of 1/N seconds and one read per bin, picked at random, is kept. A tag already at or below N is left almost untouched; faster tags are brought down to N.

Set N to the rate of the slowest tags, the same for every trial you will compare (**Tag Statistics...** shows each tag's measured rate). The pick is random but reproducible: it depends only on the tag, the read's time and a seed, so the preview keeps exactly the reads the export keeps and a re-export gives the same file. `fnt_config.json` records `downsampling`, `downsampling_hz` and `downsampling_seed`, and the export log reports how many reads each tag kept.

## Smoothing

Every smoothing method takes a **Smoothing Window** in **Seconds** or **Samples** (reads). A window in reads smooths a different stretch of time on tags with different read rates (31 reads is about 4 s of a 10/1 tag and 40 s of a 1/1 tag); a window in seconds smooths the same stretch of time on every tag. Use Seconds when tags read at different rates.

| Method | Samples | Seconds |
|--------|---------|---------|
| Savitzky-Golay | local quadratic over N reads (odd, at most the tag's length) | the same local quadratic fit over the reads within ±W/2 s, on their real times |
| Rolling Average / Median | centred mean / median of N reads | centred mean / median of the reads within W s |
| Forward-Backward EWMA | span of N reads, alpha = 2/(N+1); for a Wiser hardware filter value F use N = 2F−1 | span of W s: each read's weight halves every ln(2)·W/2 ≈ 0.35·W s of time, on the real read times |

All are centred (zero-phase), so smoothing adds no lag. Each method keeps its own window in the preview: switching method restores that method's last window (defaults: Savitzky-Golay 31 samples, EWMA 20 samples, rolling 30 s). `fnt_config.json` records the window and its units for every method; configs written before this change, which recorded none for Savitzky-Golay or EWMA, load as what they ran (31 samples, and the EWMA's span in samples).

## Input data format

The tool expects UWB data with at minimum:

| Column | Description |
|--------|-------------|
| `Timestamp` | ISO 8601 timestamp (UTC or local) |
| `shortid` | UWB tag identifier |
| `location_x` | X position (metres) |
| `location_y` | Y position (metres) |

Additional columns (e.g., `location_z`, `location_quality`) are preserved during export.

!!! tip "Positions for analysis"
    Use `smoothed_x` and `smoothed_y` from `<db>_smoothed.csv`, at 1 Hz or finer. Tag read rates can differ several-fold between animals, so time spent anywhere is a sum of per-fix durations, never a count of fixes.

!!! note "Every smoothing method in one file"
    Tick **Add every smoothing method to the Smoothed CSV** to also write `sg_x/sg_y` (Savitzky-Golay, order 2), `rollmean_x/rollmean_y` (Rolling Average), `rollmedian_x/rollmedian_y` (Rolling Median) and `ewma_x/ewma_y` (Forward-Backward EWMA). All are computed from the same filtered `location_x/location_y` with the export's Smoothing Window and units (for EWMA the window is the span). `fnt_config.json` records them under `all_smoothing_columns`. FNT's own outputs (zones, contacts, chases, plots, animation) always use `smoothed_x/smoothed_y`, the method chosen in the Smoothing method box.
