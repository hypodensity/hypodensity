# CLAUDE.md: run comparison viewer (`rncct_compare`)

Dash app comparing two `run_rncct` runs: an aggregate scatter across shared
cases and a per-case A/B image viewer. User docs and extension recipes:
`README.md` in this folder. This file is the working context for changing it.

## Run it
- `uv run compare_rncct_runs` → http://127.0.0.1:8050. Options `--base-dir`
  (default `/mnt/NAS/DATABASES/RUNS`), `--host`, `--port`, `--debug` (auto-reload).
  Entry point: `src/scripts/compare_runs.py` → `create_app(base_dir)` in `app.py`.
- Python changes need a server restart (without `--debug`). CSS/JS in `assets/`
  are re-served on page reload.
- Runs are the direct children of `--base-dir` that have at least one case folder
  with a `processing_summary.json`. The NAS is CIFS: avoid repeated directory
  scans (runs are cached in `create_app`, rescanned only by the Refresh button).

## Data model (read before touching views/metrics)
- Two on-disk layouts, detected from files, never from the version (on-disk
  versions are not chronological; some runs are named `baseline`, `comparator`):
  - **staged** (0.1.dev33+): `<case>/00_import/ .. 11_lesion_masks/`, summary has
    `elapsed_times`.
  - **flat** (older): everything in `<case>/`, summary has no timings.
- `artifacts.py`: every staged output has a stable key, kind (png/volume/transform)
  and staged path. Add new pipeline outputs here.
- `layouts.py`: `StagedLayout` / `FlatLayout` map keys → relative paths.
  `FlatLayout` maps only PNGs verified to match a staged artifact (same size,
  r ≥ 0.99 on case 1009, `public_v0.1` vs `0.1.dev44`). Do not map by name
  guessing: check content. Deliberately unmapped: flat volumes,
  `ipsi_csfmaskA/B.png` (staged runs only write mirror CSF montages).
- `Run`, `Case`, `CaseSummary`, `RunVersion` are the only things views and
  metrics touch. `case.artifact(key)` returns a path or `None`;
  `case.supports(key)` says whether the layout has it at all.
- `registry.py`: `AggregateMetric(extract, available)`, `CaseView(requires, render,
  volume_path)`. `views.py` generates one view per PNG/volume artifact; `_FIRST`
  orders the view list. `metrics.py` has lesion volumes + per-stage timings.
- Rule: a new comparison never edits `app.py` and never builds paths.
  Unsupported views/metrics for a run pair are greyed out automatically.

## UI structure (`app.py`)
- Header (sticky): brand, Run A / Run B pickers (`_run_picker`) with info chips
  (`_run_info`), Refresh. Tabs (`dcc.Tabs`, styled as a segmented control).
- Aggregate panel: metric dropdown + `dcc.Graph`. Graph height is set **inline**
  (`style=`), because `dcc.Graph` overrides stylesheet heights. Config:
  `scrollZoom`, `dragmode="pan"`, double-click resets. Clicking a point stores
  the case and switches to the Case tab (`jump_to_case`).
- Run/metric dropdowns set `maxHeight=_DROPDOWN_LIST_HEIGHT` (Dash default 200 px
  is too short for the run list).
- Case panel: toolbar (A|B toggle `#toggle-run-button` with `#ab-seg-a/b`, key
  hints), slice slider (only for sliceable views), then `.case-body`: sidebar
  with `#case-list` / `#view-list` (`dcc.RadioItems` in `_list_panel`, always
  open, scrollable) beside the viewport. A clientside callback scrolls the
  selected items into view (case picked from the scatter).
- Dash 4 RadioItems markup: `label.dash-options-list-option(.selected)` >
  wrapper span with the input + text span; `labelClassName` lands on the text
  span, so style via the Dash classes. The list is `role="listbox"`, options
  `role="option"`: in Playwright scope dropdown options to
  `.dash-dropdown-content [role=option]`.
- Viewer: `#case-viewport` > `#case-stage` > `#case-image-a` + `#case-image-b`.
  The server callback fills **both** srcs; the A/B switch is a **clientside**
  callback toggling `visibility` (keep it free of server round trips, as it is
  what makes switching instant and keeps zoom).
- Tab panels are hidden with `display: none` (visible = `{}` so CSS decides).

## Viewer behaviour (`assets/viewer.js`)
- Zoom/pan via a CSS transform on `#case-stage` (natural image size). Wheel
  zooms at the cursor, drag pans, double-click/`0` fits, `+`/`-` zoom.
- New image size → refit; same size (other run, other slice) → keep zoom.
- Fit is deferred while the viewport has zero size (Case tab hidden): a fit at
  size 0 gives scale 0, and the next zoom divides by it (NaN transform, silently
  ignored by the browser). `zoomAt` refuses scale ≤ 0.
- Keys are handled on `window` in the **capture** phase with `stopPropagation`,
  so a focused dropdown/button never sees Space. Space is ignored only when
  typing in a text field or while a dropdown is open (`[aria-expanded="true"]`
  anywhere: Dash 4 dropdown options live in a popover outside the dropdown, and
  focus sits on an option checkbox). Inside `.list-panel` (also a listbox)
  Space still switches runs. Key repeat is ignored (no flicker).
- After a Dash 4 dropdown pick, focus stays on the dropdown's trigger button.
- Starred views: Ctrl/Cmd+click on a `#view-list` item toggles a star (capture
  click handler, so the item is not selected). Stars live only in the browser
  (`localStorage["rncct_compare.starredViews"]`, view ids), shown as a
  `data-starred` attribute (React leaves it alone; a MutationObserver re-applies
  it to re-created items). Up/Down step through enabled views, wrapping, starred
  only if any are starred; selection is made by `input.click()` so Dash sees it.
  A focused `#case-list` keeps native arrow keys.

## Look (`assets/theme.css`, `assets/viewer.css`)
- Dark theme; all colours are CSS variables in `:root`. Run A = blue
  (`--run-a`), Run B = red (`--run-b`), used consistently on picker letters,
  the A|B toggle and the viewer badge. Accent = cyan.
- Dash 4 components are themed through `--Dash-*` variables, not class
  overrides. `dcc.Tabs` uses inline styles, hence `!important` in `.app-tab*`.
- Fonts: local only (Inter if installed, else Ubuntu Sans; mono: Ubuntu Sans
  Mono). No web font downloads: the app may run offline next to the NAS.
- `plotting.py` mirrors the theme colours as constants; keep them in step.
  Scatter: same range on both axes (identity line corner to corner) but not
  forced square, so it fills the panel; hover shows `x` / `y` only (axis titles
  name the runs); marker size and hover font size are single constants there.

## Rendering (`rendering.py`)
- Images reach the browser only as base64 data URIs from callbacks. No static
  file route serving NAS paths (no path traversal surface). Keep it that way.
- PNGs are passed through as bytes (no decode/re-encode: they are 3072² and
  that was the slow part). Volumes (`.nii`, `.nii.gz`, `.mha`, RGB vector
  volumes) are read once and cached (`lru_cache(maxsize=4)`, keyed on mtime);
  slices are percentile-windowed, falling back to min/max for masks.
- Missing files render a placeholder image naming the file, not an error.

## Testing
- Unit: `uv run pytest test/unit/test_rncct_compare_layouts.py` (layouts,
  summaries, metrics availability, views per layout, RGB slices, version parsing).
- UI (manual, not in the suite): Playwright against the system Chrome, without
  adding it to the project: `uv run --no-project --with playwright python <script>`
  with `p.chromium.launch(channel="chrome", headless=True)`. Start the app on a
  spare port first and stop it afterwards. Tips:
  - Dash 4 dropdowns: click `#<id>`, wait ~500 ms, type, wait, Enter; or click
    `get_by_role("option", name=...)`. Typing too fast loses the selection.
  - Plot points: `.scatterlayer .trace` (last) `path.point`; move the mouse to
    the point's box centre (Playwright `hover()` on SVG points times out); read
    `.hoverlayer` via `textContent`.
  - Viewer state: `#case-stage` `style.transform`, `#viewer-badge` text,
    computed `visibility` of `#case-image-a/b`.
  - Take screenshots and look at them: the zoom bug above passed every
    non-visual check.

## Known data quirks on the NAS
- `02_downsample/downsampled.nii.gz` exists for only a few cases (placeholder
  elsewhere). Debug PNGs exist only in debug-mode runs (`0.1.1.dev3` has 9/38
  flat mappings).
- `run_performance_cases` lists every entry of `SOURCE_DATA`, so `README.txt`
  became a half-finished case in some runs (no summary, so hidden here).
- `processing_summary.json` `output` paths can be stale (runs were moved); use
  the folder location, never that field.
