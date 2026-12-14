# flexContour

Local Windows tool that turns Flexiness pressure-sensor recordings (thin-cell experiments) into spatial
pressure maps, synchronized time histories and shareable animations. One engineer, one recording at a time.
Everything runs on this PC: the source CSV is referenced by path, never copied or uploaded.

## Start

```powershell
.\setup.ps1     # once: creates %USERPROFILE%\.venvs\flexcontour (outside OneDrive) and installs requirements.txt
.\run.ps1       # opens http://localhost:8501
```

In the sidebar: **Browse for CSV** (or paste a path and **Load**), or **Load demo** for a synthetic recording
with a moving hotspot, a missing channel (R08C2), a noisy strip masked inactive (column 3) and an SOC file.

## Tests

```powershell
& "$env:USERPROFILE\.venvs\flexcontour\Scripts\python.exe" -m pytest tests -q
```

Tests use synthetic fixtures only. To also drive the real recording through the UI headlessly:

```powershell
$env:FLEXCONTOUR_REAL_CSV = "C:\path\to\Pressure data formation 111226.csv"
```

## Layout

| File | Role |
|---|---|
| `flexcontour/importer.py` | wide-CSV import, ID normalisation, time parsing, data checks |
| `flexcontour/geometry.py` | drawing-based and manual geometry (mm), display transform |
| `flexcontour/processing.py` | segments, resampling, filters, downsampling, statistics |
| `flexcontour/soc.py` | SOC read, time alignment, charge/discharge labelling |
| `flexcontour/pipeline.py` | **the one pipeline**: mapping -> series -> mask -> frame/map state |
| `flexcontour/render.py` | shared raster + scene; Plotly (interactive) and Matplotlib (PNG/video) |
| `flexcontour/export.py` | MP4/GIF (streamed to ffmpeg), PNG, CSV, settings |
| `flexcontour/project.py` | project save/reopen, source-file fingerprint |
| `app.py` | Streamlit UI only (Dashboard, Input, Data Processing, Outputs) |

Dashboard, Outputs and every export call `pipeline.frame_state` / `map_state`, so an exported frame and the
on-screen frame cannot diverge.

## Import format

Wide CSV: optional `Frame`, a time column, optional `Average`, and channel columns named `R<row>C<col>`.

- `R1C1`, `R01C1`, `r001c01` are the same grid ID (canonical form `R01C1`). Channels map **by header**, so column
  order does not matter. Two columns that normalise to the same ID are a collision: by default both are excluded
  (the cell shows as missing) until you choose *keep first* / *keep last*.
- Time is either timestamps or elapsed numbers (ms / s / min / h) - chosen explicitly on the Input tab. Analysis
  uses elapsed seconds from the first accepted time; original time text and frame IDs are kept and exported.
- Exact zeros are data. Blank or non-numeric cells are missing (NaN). Nothing is filled.
- Duplicate timestamps and backwards steps are flagged. Duplicates can be kept (segment break) or reduced to the
  first/last row. Backwards steps must be resolved (sort or drop) before analysis: until then only the Input tab
  is shown and exports are refused. Every normalisation action is listed and saved with the project.
- Loading a new recording clears the SOC file (it belongs to one run) and tells you that the mask and any wiring
  overrides were kept.
- The source `Average` column is kept only for comparison. flexContour computes its own mean. In the sample file
  the first `Average` is 474.77 while the mean of the 45 channels is 453.6667 - they are not the same quantity.

## Geometry assumptions (read before using coordinates)

Routing (tail drawing), array size, channel mapping, display rotation/mirror and ABB/CBB labels are separate
settings. A label swap changes text only; rotation/mirror moves drawing and markers together; a wiring remap
(mapping editor) changes which data belongs to a location.

Drawing-based preset values and where they come from (all editable, all shown in the app with their source):

| Quantity | Value | Source |
|---|---|---|
| Body (film) length / width | 80 / 6 mm | drawing dims "80", "6" |
| Row pitch (centre spacing) | 5.012 mm | "75,18" / 15 intervals; the "5,01" label is this rounded |
| Centre-to-centre span | 75.18 mm (16 rows), 70.17 mm (15 rows) | (rows - 1) x pitch |
| Film end to first row centre | 2.4 mm | **assumption**: dim "2,4" (80 - 75.18 = 2 x 2.41) |
| Column pitch | 1.05 mm | **assumption**: dim "1,05" = "3,15" / 3; not dimensioned directly |
| Physical sensing-element size | unknown | not in the drawings |
| Tail | 150 x 6 mm, connector 10 mm | dims "150", "6", "10" |

The drawing preset is always marked **provisional**. Open points:

1. The bend drawing shows 16 rows, the straight drawing 15, and the sample CSV has 15. The 15-row preset places
   rows 1-15 starting 2.4 mm from the row-1 end; if the absent row is at the other end, change the first-row offset.
2. Which physical end is row 1, and which end is ABB vs CBB, is not stated by the CSV. Defaults: row 1 at the
   free end, labelled ABB (as in the annotated bend drawing). Swap labels or remap rows if your wiring differs.
3. Dims "1,87", "0,87", "1,4" are not used (ambiguous at drawing resolution).

Because the element size is unknown, maps use a labelled **visualization tile** (one pitch) and no sensing area
is reported. Enter the real element length and width (drawing or manual mode) to get physical footprints and
area in mm^2 (e.g. 2 mm x 3 mm = 6 mm^2). A pitch or film width is never used as a sensing area.

Maps are drawn at physical aspect ratio. The sensing zone is only ~3 mm wide, so there is an optional
*across-strip exaggeration* for readability; axes are then labelled "not to scale".

## Pressure units

The sample CSV does not state a unit, so values are labelled **raw units** until you declare a verified unit
(Input tab, section 5), optionally with `value = raw x scale + offset`. A conversion without a unit name is
refused. The same label is used in plots, statistics and exports. "Raw" data is always the imported values.

## Processing

Order: imported values -> gap detection -> (uniform resampling if needed) -> unit conversion -> low-pass filter
-> downsampling -> baseline subtraction -> statistics. Conversion can instead be applied after filtering; the
order actually used is listed in the settings summary and saved.

- **Gaps**: a time step longer than 2.5 x the median interval (configurable) splits the recording into segments.
  Gaps are never filled or bridged, in processing or in plots.
- **Resampling**: filters and downsampling assume uniform time. The sample file has 9.3 % interval jitter, so
  selecting a filter resamples to 1/median-dt by linear interpolation inside each segment (stated in the
  summary). Resampled samples have no source frame ID. With no filter the data is untouched.
- **Filters**: Butterworth or Chebyshev I low-pass (SciPy SOS), zero-phase `sosfiltfilt` or causal. Cutoff must be
  below Nyquist. An isolated missing sample splits the filter run; runs too short for zero-phase padding become
  missing and are counted in a warning. Invalid settings show an error; the screen then shows the imported
  values labelled "UNPROCESSED", and processed CSV, PNG and animation exports are refused until fixed.
- **Downsampling**: by integer factor or output rate; an 8th-order Chebyshev I anti-alias filter at 0.8 x the new
  Nyquist runs before samples are dropped.
- **Active mean**: per sample, arithmetic mean of finite values among mapped, active cells. Zeros count; inactive
  and missing do not. Valid and expected counts are reported; no valid cell gives a missing mean.
- **Window statistics**: per-sensor maximum (each at its own time), per-sensor time average (arithmetic mean of
  valid samples), and the snapshot at the time the active mean peaks.
- Plot traces are min/max-reduced **for display only**; statistics and exports always use full data.

## SOC alignment

Optional CSV with a time column and an SOC column. Choose timestamp or elapsed mode, percent or fraction, a time
offset (added to SOC time) and a maximum interpolation gap. SOC is linearly interpolated to pressure timestamps;
it is missing outside the SOC time range and between SOC points further apart than the gap limit. Samples keep
acquisition order and are labelled charge / discharge / rest, so a revisited SOC value stays on its own path.
The rest threshold (|ΔSOC| per sample, default 0) is adjustable; raise it if a noisy plateau splits into many paths.
A missing SOC file is reported in the sidebar.

## Maps and exports

- Stepped blue-to-red bands with numbered boundaries and units. Colour limits are fixed across an animation:
  automatic (min/max of active valid data in the analysis window) or a saved fixed range for comparing runs.
- Only valid active cells are coloured. *Smooth* style interpolates only between four mutually adjacent valid
  active cells; everywhere else (sparse, collinear, next to a masked or missing cell) it shows measured footprints.
- Green outline = active, yellow dashed = inactive, grey x = missing/unmapped, with a separate legend.
- Animation: contour-only or contour + XY (pressure vs time, or vs SOC), MP4 (H.264) or GIF, real-time-proportional
  or sample-step timing, progress and cancel. Frames stream to the bundled ffmpeg; a failed or cancelled export
  leaves no partial file.
- CSV (raw, processed, SOC-aligned), snapshot and summary PNG, and `settings.json` go to the output folder.
- **Save project** writes a JSON with every setting plus a fingerprint of the source file; **Open project**
  restores it and warns if the source is missing or has changed.

## Measured baselines (sample recording, 17,124 frames x 45 channels)

| Operation | Time |
|---|---|
| CSV import | 0.23 s |
| Pipeline, no filter / resample + Butterworth | 5 ms / 37 ms |
| One scrub step (state + map figure) | 25 ms |
| MP4, 100 frames, 1280x720, contour + XY / contour only | 9.7 s / 7.7 s |
| Full processed CSV export | 0.6 s |
