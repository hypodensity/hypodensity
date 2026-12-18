# CLAUDE.md

Context for Claude Code sessions in this repo. Keep it short and current.

## Project
`hypodensity`: NCCT hypodensity quantification relative to the contralateral
mirror region (stroke). Pipeline: input → template registration → brain mask →
flip-to-self (mirror) registration → CSF-aware masking → smoothing →
% HU depression map → lesion volumes. See README.md.

- Packages live in `src/` (`ncct_utils`, `regutils`, `dicomutils`, `scripts`,
  `rncct_compare`); tests in `test/`.
- Version comes from git via setuptools-scm (`src/ncct_utils/_version.py`).
  Uncommitted changes give a `.dYYYYMMDD` suffix, so commit before building.
- Env is managed by uv; `python` is not on PATH. Use `uv run ...`.
- Pre-commit runs `ruff check`, `ruff format`, `mypy src`.

## Commands
- Pipeline: `uv run run_rncct --input <nii|dicom> --output <dir> [--thin2thick --caching --debug]`
- Build wheel: `uv build --wheel` → `dist/hypodensity-<version>-py3-none-any.whl`
- Performance run: `uv run run_performance_cases --test-case-folder /mnt/NAS/DATABASES/SOURCE_DATA --output-folder-parent /mnt/NAS/DATABASES/RUNS --wheel dist/<wheel>`
  - `--wheel` installs the wheel into a temp uv venv and uses its `run_rncct`;
    output folder = wheel version. Without `--wheel`, uses the `run_rncct`
    next to the current interpreter. Always passes `--caching --debug`.
  - Existing case output folders are skipped (resumable).
- End-to-end (clean repo check → build → run → summarize): `scripts/perf_characterize.py`
- Summary plot of two runs: `scripts.summarize_performance` (`--folder-a/--folder-b`)

## Performance comparison web viewer (`src/rncct_compare/`), current focus
Dash app comparing two `run_rncct` runs. Details in `src/rncct_compare/README.md`.

- Launch: `uv run compare_rncct_runs` (default `--base-dir /mnt/NAS/DATABASES/RUNS`)
  → http://127.0.0.1:8050 (`--host/--port/--debug`). Entry: `src/scripts/compare_runs.py`.
- `--base-dir` must be the direct parent of run folders: discovery only looks one
  level down (`<base>/<run>/<case>/processing_summary.json`). Runs live directly
  in `/mnt/NAS/DATABASES/RUNS/<run>/`.
- Two on-disk layouts, detected from files (never from version; versions on
  disk are not chronological): **staged** (`<case>/00_import/ .. 11_lesion_masks/`,
  summary has `elapsed_times`) and **flat** (older; files directly in `<case>/`,
  no timings). Flat runs map only the PNGs verified to match a staged output
  (see `FlatLayout`); flat volumes are not mapped. Lesion volumes work across both.
- Every staged output has a named key in `artifacts.py`; `layouts.py` adapters
  (`StagedLayout`, `FlatLayout`) map keys to files. `Run`/`Case`/`CaseSummary`
  are what views and metrics use. Unsupported views/metrics are greyed out.
- Extension rule: add outputs in `artifacts.py`, metrics in `metrics.py`, custom
  views in `views.py`; never edit `app.py` for a new comparison and never build
  paths in views. Details in `src/rncct_compare/README.md`.
- Images are served only as data URIs from callbacks (no static file route, so no
  path traversal surface). Keep it that way.
- Look: dark theme in `assets/theme.css` (CSS variables; Dash 4 components are
  themed via `--Dash-*` variables, not class overrides; local fonts only, no
  downloads). Plot colours in `plotting.py` mirror those variables. Python
  changes need a server restart; CSS/JS assets do not.
- Case viewer: both runs' images are stacked in `#case-stage`; zoom/pan/Space
  live in `assets/viewer.js` (keys caught in capture phase; Space ignored in text
  fields and open dropdowns). The A/B switch is a clientside callback, so keep
  it free of server round trips.
- Tests: `test/unit/test_rncct_compare_layouts.py`. UI checked with Playwright
  against system Chrome (`uv run --no-project --with playwright`, `channel="chrome"`);
  not part of the test suite.
- The NAS (`/mnt/NAS`) may not be mounted in every environment.

## Mirror registration config
- `src/ncct_utils/resources/affine_param_map.txt` and `bspline_param_map.txt`,
  used by `flipped2self` in `src/ncct_utils/rNCCTfunctions.py`.
- Code overrides: a midline-derived initial affine is prepended; after
  registration the B-spline map's `FinalBSplineInterpolationOrder` is forced to 0.
- Known issue: `flip_to_self_affine.txt` is written from
  `to_affine_only.GetParameterMap(0)`, which is the init map, not the affine.
