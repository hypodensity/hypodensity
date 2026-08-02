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
  case shared by both runs (identity line included). Click a point to jump to
  that case's detail view.
- **Case detail tab**: pick a case and a view; NIfTI-backed views get a slice
  slider. A toggle button switches the displayed image between Run A and
  Run B (rather than showing both side by side), so it's easy to spot
  differences by clicking back and forth on the same image position.

## How a run/case is laid out on disk

```
<run_folder>/<case_id>/
  00_import/ .. 11_lesion_masks/     # numbered stage folders: .nii.gz volumes, .png renders
  processing_summary.json            # lesion_volumes, elapsed_times, run config
```

A run is matched between Run A and Run B by case folder name.

## Package layout

| File | Responsibility |
|------|----------------|
| `discovery.py` | Finds run/case folders on disk, loads `processing_summary.json` (cached) |
| `registry.py` | The extensibility contract: `AggregateMetric` and `CaseView` dataclasses |
| `metrics.py` | Registered aggregate metrics (`AGGREGATE_METRICS`) |
| `views.py` | Registered case views (`CASE_VIEWS`) |
| `rendering.py` | Turns on-disk PNGs/NIfTI volumes into images; encodes everything as base64 data URIs |
| `plotting.py` | Generic interactive scatter (identity line, per-case hover/click) used by the Aggregate tab |
| `app.py` | The Dash layout and callbacks (`create_app(base_dir)`) |

All images are returned as base64 data URIs generated inside callbacks —
there is no Flask static-file route serving paths off the NAS, so there's no
path-traversal surface to defend.

## Adding a new comparison

This is the intended extension point — adding a comparison should never
require touching `app.py`.

**A new scalar from `processing_summary.json`** — add an entry to
`AGGREGATE_METRICS` in `metrics.py`:

```python
AggregateMetric(
    id="elapsed_csf_seg_ipsi",
    label="CSF seg (ipsi) time (s)",
    extract=_elapsed_stage("csf_seg_ipsi"),
)
```

`extract` should use defensive `.get(...)` lookups and return `None` when the
value isn't available — older runs use different `processing_summary.json`
schemas (e.g. some lack `elapsed_times` entirely), and cases with a `None`
value on either side are silently dropped from the scatter rather than
crashing.

**A new per-case image or volume view** — add an entry to `CASE_VIEWS` in
`views.py`. For a pre-rendered PNG from a stage folder:

```python
CaseView(
    id="my_new_view",
    label="My new view",
    sliceable=False,
    render=_static_png("07_refine_csf_mask", "some_output.png"),
)
```

For a `.nii.gz`/`.nii` volume (slice slider shown automatically):

```python
_my_render, _my_path = _nifti_slice("06_csf_seg", "some_volume.nii.gz")
CaseView(
    id="my_volume_view",
    label="My volume view",
    sliceable=True,
    render=_my_render,
    volume_path=_my_path,
)
```

If a quantity needs a genuinely custom rendering (not "one image per run,
optionally sliceable"), write its own `render`/`extract` function — the
dataclasses in `registry.py` only require the function signature, not a
particular implementation.
