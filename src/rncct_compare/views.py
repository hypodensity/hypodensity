"""Registry of case-level views: image/volume comparisons for one case.

One view is generated per PNG or volume artifact in `artifacts.ARTIFACTS`;
`_FIRST` sets which ones lead the dropdown. For a view that is not "one
artifact, shown as is", write a `render(case, slice_index)` function and
append a CaseView with the artifact keys it `requires`.
"""

from rncct_compare.artifacts import ARTIFACTS, Artifact, ArtifactKind
from rncct_compare.layouts import Case
from rncct_compare.registry import CaseView
from rncct_compare.rendering import load_nifti_slice, message_image, read_png_bytes

# shown first, in this order; the rest follow in pipeline order
_FIRST = ["rncct_a", "rncct_b", "lesion_overlay", "pct_depression", "input_ct"]


def _missing(case: Case, key: str):
    return message_image(f"{key}\nnot found in\n{case.run.name}/{case.case_id}")


def _png_view(artifact: Artifact) -> CaseView:
    def render(case: Case, _slice_index: int | None):
        path = case.artifact(artifact.key)
        return read_png_bytes(path) if path else _missing(case, artifact.key)

    return CaseView(
        id=artifact.key,
        label=artifact.label,
        sliceable=False,
        requires=(artifact.key,),
        render=render,
    )


def _volume_view(artifact: Artifact) -> CaseView:
    def render(case: Case, slice_index: int | None):
        path = case.artifact(artifact.key)
        if path is None:
            return _missing(case, artifact.key)
        return load_nifti_slice(path, slice_index or 0)

    return CaseView(
        id=artifact.key,
        label=f"{artifact.label} (slice)",
        sliceable=True,
        requires=(artifact.key,),
        render=render,
        volume_path=lambda case: case.artifact(artifact.key),
    )


def _view_for(artifact: Artifact) -> CaseView | None:
    if artifact.kind is ArtifactKind.PNG:
        return _png_view(artifact)
    if artifact.kind is ArtifactKind.VOLUME:
        return _volume_view(artifact)
    return None  # transforms are not shown as images


_ordered = sorted(
    ARTIFACTS,
    key=lambda a: _FIRST.index(a.key) if a.key in _FIRST else len(_FIRST),
)
CASE_VIEWS: list[CaseView] = [v for a in _ordered if (v := _view_for(a)) is not None]

VIEWS_BY_ID = {view.id: view for view in CASE_VIEWS}
