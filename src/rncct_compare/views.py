"""Registry of case-level views: image/volume comparisons for one case.

To add a new view: write a `render` function (CaseContext -> PIL.Image) and
append a CaseView to CASE_VIEWS. Use `sliceable=True` for anything backed by
a NIfTI volume so the slice slider appears; `sliceable=False` for
pre-rendered PNGs.
"""

from rncct_compare.discovery import CaseContext, stage_dir
from rncct_compare.registry import CaseView
from rncct_compare.rendering import load_nifti_slice, load_png


def _static_png(stage: str, filename: str):
    def render(ctx: CaseContext):
        path = stage_dir(ctx.run_path, ctx.case_id, stage) / filename
        return load_png(path)

    return render


def _nifti_slice(stage: str, filename: str):
    def render(ctx: CaseContext):
        path = stage_dir(ctx.run_path, ctx.case_id, stage) / filename
        slice_index = ctx.slice_index if ctx.slice_index is not None else 0
        return load_nifti_slice(path, slice_index)

    def volume_path(run_path: str, case_id: str):
        return stage_dir(run_path, case_id, stage) / filename

    return render, volume_path


_pct_depression_render, _pct_depression_path = _nifti_slice(
    "09_ratio", "pct_depression.nii.gz"
)
_input_ct_render, _input_ct_path = _nifti_slice("00_import", "input_nifti.nii.gz")

CASE_VIEWS: list[CaseView] = [
    CaseView(
        id="lesion_mask_overlay",
        label="Lesion mask overlay",
        sliceable=False,
        render=_static_png("11_lesion_masks", "masks_RGB_overlay.png"),
    ),
    CaseView(
        id="depression_rgb_a",
        label="Depression map A",
        sliceable=False,
        render=_static_png("10_depression_rgb", "rNCCT_A.png"),
    ),
    CaseView(
        id="depression_rgb_b",
        label="Depression map B",
        sliceable=False,
        render=_static_png("10_depression_rgb", "rNCCT_B.png"),
    ),
    CaseView(
        id="pct_depression_slice",
        label="% depression volume (slice)",
        sliceable=True,
        render=_pct_depression_render,
        volume_path=_pct_depression_path,
    ),
    CaseView(
        id="input_ct_slice",
        label="Input CT (slice)",
        sliceable=True,
        render=_input_ct_render,
        volume_path=_input_ct_path,
    ),
]

VIEWS_BY_ID = {view.id: view for view in CASE_VIEWS}
