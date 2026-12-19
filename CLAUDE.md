# CLAUDE.md

Context for Claude Code sessions in this repo. Keep it short and current.

## Project
`hypodensity`: NCCT hypodensity quantification relative to the contralateral
mirror region (stroke). Pipeline: input → template registration → brain mask →
flip-to-self (mirror) registration → CSF-aware masking (ICV + CSF network) → smoothing →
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
  - `--label <name>` names the run folder `<name>_<version>`.
  - The wheel's venv is pinned to this checkout's `uv.lock` (unpinned, torch
    upgrades broke monai). Cases with a `processing_summary.json` are skipped
    (resumable); failed cases are re-run and make the script exit non-zero.
- End-to-end (clean repo check → build → run → summarize): `scripts/perf_characterize.py`
- Summary plot of two runs: `scripts.summarize_performance` (`--folder-a/--folder-b`)

## Performance comparison web viewer (`src/rncct_compare/`)
Dash app comparing two `run_rncct` runs (aggregate scatter + A/B case viewer
with zoom/pan, Space switches run, dark theme). Launch:
`uv run compare_rncct_runs` → http://127.0.0.1:8050 (runs in `/mnt/NAS/DATABASES/RUNS`).
Working context: `src/rncct_compare/CLAUDE.md`; user docs: `src/rncct_compare/README.md`.
The NAS (`/mnt/NAS`) may not be mounted in every environment.

## ICV + CSF network (`src/ncct_utils/monai_seg.py`)
- 2.5D MONAI UNet trained in `~/CODE/monai_ncct` (`ncct_seg`); checkpoint in
  `resources/ncct_seg_finished_v6.pt` (path + source run in `ncct_paths.py`).
  Inference is re-implemented here; it must match `ncct_seg` STAGE 2/6.
  `test/unit/test_monai_seg.py` checks parity against `ncct_seg` (needs that repo).
- Checkpoints must be LPS-oriented; input must have identity direction (`ncct_lps_centered`).
- Native image → ICV (brain mask) + ipsi CSF (`04_brainmasking`); mirror image →
  mirror CSF (`06_csf_seg`); mirror ICV = native ICV warped by `flipped2self`.
  Tissue = ICV and CSF prob < 0.25. No erosion.
- `12_csf_check`: one-sided CSF (review aid for infarct labelled as CSF), written
  to `processing_summary.json["csf_check"]`; changes no pipeline output.

## Mirror registration config
- `src/ncct_utils/resources/affine_param_map.txt` and `bspline_param_map.txt`,
  used by `flipped2self` in `src/ncct_utils/rNCCTfunctions.py`.
- Affine + B-spline run on a crop: ICV bounding box + 20 mm, symmetric in x about
  the array centre so one box crops native and flipped (`mirror_crop_box`, box in
  `05_mirroring/mirror_crop.json`). The affine and B-spline maps are reset to the
  full native grid before resampling; outside the box the mirror is affine only.
- Code overrides: a midline-derived initial affine is prepended; after
  registration the B-spline map's `FinalBSplineInterpolationOrder` is forced to 0.
- Known issue: `flip_to_self_affine.txt` is written from
  `to_affine_only.GetParameterMap(0)`, which is the init map, not the affine.
