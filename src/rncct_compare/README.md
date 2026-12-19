# rncct_compare

A browser-based Dash app for comparing `run_rncct` output between two runs:
aggregate scatter plots of summary quantities across all shared cases, and
per-case side-by-side image/volume views.

## Usage

```bash
compare_rncct_runs --base-dir /mnt/NAS/DATABASES/RUNS
```

Then open the printed URL (defaults to `http://127.0.0.1:8050`). Pick a run
folder in each of the "Run A" / "Run B" dropdowns — anything under
`--base-dir` whose subfolders contain a `processing_summary.json` shows up as
a run.

| Flag | Default | Description |
|------|---------|-------------|
| `--base-dir` | `/mnt/NAS/DATABASES/RUNS` | Parent folder containing run folders |
| `--host` | `127.0.0.1` | Host to bind the server to |
| `--port` | `8050` | Port to bind the server to |
| `--debug` | off | Run the Dash dev server in debug mode |

- **Aggregate tab**: pick a metric, see a scatter of that metric across every
  case shared by both runs (identity line included; both axes share one range).
  Drag pans, the scroll wheel zooms at the cursor, double-click resets; hover
  shows the case and its x / y values (the axis titles name the runs). Click a point to jump to that case's
  detail view.
- **Case detail tab**: pick a case and a view from the lists on the left
  (always open). Ctrl+click a view to star it (★, remembered by the browser);
  Up/Down step through the views, or only the starred ones if any are starred.
  Volume views get a slice
  slider. Run A and Run B are both loaded and stacked; switching between them
  is instant and keeps the zoom and position, so differences show up as
  flicker at the same spot. Controls:

  | Input | Action |
  |---|---|
  | Space (or the button) | switch between Run A and Run B |
  | scroll wheel | zoom around the cursor |
  | drag | pan |
  | double-click, `0` | fit to the window |
  | `+` / `-` | zoom around the centre |

  Space is ignored while typing in a text field or while a dropdown is open.
  A new image size (other view or case) refits; another run or slice keeps
  the zoom. Past 150 % pixels are drawn sharp (no smoothing).

## Run layouts on disk

Two layouts exist under `/mnt/NAS/DATABASES/RUNS`. The layout is detected
from the files (`layouts.py`), never from the version: version numbers are
not chronological (`1.0.0.post2` predates `0.1.dev44`) and some runs have
plain names like `baseline`.

| Layout | On disk | Compared |
|---|---|---|
| staged (0.1.dev33 and later) | `<case>/00_import/ .. 11_lesion_masks/`, summary with `elapsed_times` | every named output, lesion volumes, stage timings |
| flat (older) | every file directly in `<case>/`, summary without timings | the 38 PNGs that match a staged artifact (rNCCT, overlay, template reg, brain masking, mirroring, CSF masks, smoothing), lesion volumes |

A run is any direct child of `--base-dir` with at least one case folder
holding a `processing_summary.json`; runs are matched by case folder name.
Views and metrics that one of the two selected runs cannot provide are shown
greyed out. Debug PNGs exist only in debug-mode runs; for other runs a mapped
view shows a "not found" placeholder. Flat volumes are not mapped, and neither
are `ipsi_csfmaskA/B.png`: staged runs only write the mirror CSF-mask montages.

## Package layout

| File | Responsibility |
|------|----------------|
| `artifacts.py` | `ARTIFACTS`: every named output of a case, with its kind (png / volume / transform) and its staged path |
| `layouts.py` | Layout adapters (`StagedLayout`, `FlatLayout`) mapping artifact keys to files; `Run`, `Case`, `CaseSummary` (normalized summary), `RunVersion` (version, git sha, uncommitted-build date from the folder name); `discover_runs` |
| `registry.py` | The extensibility contract: `AggregateMetric` and `CaseView` dataclasses |
| `metrics.py` | Registered aggregate metrics (`AGGREGATE_METRICS`) |
| `views.py` | Registered case views (`CASE_VIEWS`), one generated per PNG/volume artifact |
| `rendering.py` | Passes PNG files through as is; renders volume slices (scalar or RGB); encodes as base64 data URIs |
| `plotting.py` | Generic interactive scatter (identity line, per-case hover/click) used by the Aggregate tab |
| `app.py` | The Dash layout and callbacks (`create_app(base_dir)`); the A/B switch is a clientside callback |
| `assets/theme.css` | Dark theme: app colours/fonts as CSS variables, plus the `--Dash-*` variables that theme Dash 4 components (keep `plotting.py` colours in step) |
| `assets/viewer.js`, `assets/viewer.css` | Zoom/pan/keyboard for the case viewer (served automatically by Dash; shipped via `package-data`) |

All images are returned as base64 data URIs generated inside callbacks --
there is no Flask static-file route serving paths off the NAS, so there's no
path-traversal surface to defend.

## Adding a new comparison

Adding a comparison should never require touching `app.py`, and views and
metrics never build paths or read raw JSON themselves.

**A new output file of the pipeline** -- add an `Artifact` to `ARTIFACTS` in
`artifacts.py`. A PNG or volume automatically gets a case view. If an older
layout also has the file, add its path to that layout's `relative_paths`.

**A new scalar from `processing_summary.json`** -- add an `AggregateMetric`
to `metrics.py`. `extract` gets a `CaseSummary` and returns `None` when the
value is not available; set `available` when only some runs can have it
(as for the timing metrics), so it is disabled for other run pairs.

**A new layout** -- subclass `Layout` in `layouts.py` with `detect` and
`relative_paths`, and add it to `LAYOUTS` (most specific first).

**A custom view** (not "one artifact, shown as is") -- append a `CaseView`
with a `render(case, slice_index)` function and the artifact keys it
`requires`; it is offered only when both runs' layouts support them.

Tests: `test/unit/test_rncct_compare_layouts.py`.
