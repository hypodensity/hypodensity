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
- Performance run: `uv run run_performance_cases --test-case-folder /mnt/NAS/DATABASES/SOURCE_DATA --output-folder-parent /mnt/NAS/DATABASES/RUNS/HYPODENSITY --wheel dist/<wheel>`
  - `--wheel` installs the wheel into a temp uv venv and uses its `run_rncct`;
    output folder = wheel version. Without `--wheel`, uses the `run_rncct`
    next to the current interpreter. Always passes `--caching --debug`.
  - Existing case output folders are skipped (resumable).
- End-to-end (clean repo check → build → run → summarize): `scripts/perf_characterize.py`
- Summary plot of two runs: `scripts.summarize_performance` (`--folder-a/--folder-b`)

## Performance comparison web viewer (`src/rncct_compare/`), current focus
Dash app comparing two `run_rncct` runs. Details in `src/rncct_compare/README.md`.

- Launch: `uv run compare_rncct_runs --base-dir /mnt/NAS/DATABASES/RUNS/HYPODENSITY`
  → http://127.0.0.1:8050 (`--host/--port/--debug`). Entry: `src/scripts/compare_runs.py`.
- `--base-dir` must be the direct parent of run folders: discovery only looks one
  level down (`<base>/<run>/<case>/processing_summary.json`). The default
  `/mnt/NAS/DATABASES/RUNS` is one level too high for the HYPODENSITY runs.
- Case layout: `<run>/<case>/00_import/ .. 11_lesion_masks/` (stage folders with
  `.nii.gz` + `.png`), plus `processing_summary.json` (lesion_volumes,
  elapsed_times, config). Runs are matched by case folder name.
- Module roles: `discovery.py` (runs/cases, cached summary load), `registry.py`
  (`AggregateMetric`, `CaseView` dataclasses), `metrics.py` (`AGGREGATE_METRICS`),
  `views.py` (`CASE_VIEWS`), `rendering.py` (PNG/NIfTI slice → base64 data URI),
  `plotting.py` (scatter with identity line), `app.py` (layout + callbacks).
- Extension rule: new metrics/views are added by registering in `metrics.py` /
  `views.py`, not by editing `app.py`. Extractors must tolerate older
  `processing_summary.json` schemas (`.get`, return `None`; such cases are dropped).
- Images are served only as data URIs from callbacks (no static file route, so no
  path traversal surface). Keep it that way.
- No tests for `rncct_compare` yet.
- The NAS (`/mnt/NAS`) may not be mounted in every environment.

## Mirror registration config
- `src/ncct_utils/resources/affine_param_map.txt` and `bspline_param_map.txt`,
  used by `flipped2self` in `src/ncct_utils/rNCCTfunctions.py`.
- Code overrides: a midline-derived initial affine is prepended; after
  registration the B-spline map's `FinalBSplineInterpolationOrder` is forced to 0.
- Known issue: `flip_to_self_affine.txt` is written from
  `to_affine_only.GetParameterMap(0)`, which is the init map, not the affine.
