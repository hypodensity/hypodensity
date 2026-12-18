"""Extensibility contract for comparisons: aggregate metrics and case views.

Adding a new comparison quantity means writing one small function and adding
one entry to `metrics.AGGREGATE_METRICS` or `views.CASE_VIEWS` -- nothing
else in the app needs to change. Both work through the layout adapters in
`layouts.py`, so they never deal with paths or summary schema versions.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from rncct_compare.layouts import Case, CaseSummary, Run


@dataclass(frozen=True)
class AggregateMetric:
    id: str
    label: str
    # normalized summary -> scalar value, or None if unavailable for this case
    extract: Callable[[CaseSummary], float | None]
    # whether a run can provide this metric at all (used to disable it in the UI)
    available: Callable[[Run], bool] = lambda run: True


@dataclass(frozen=True)
class CaseView:
    id: str
    label: str
    sliceable: bool
    # artifact keys the view needs; the view is offered only when both runs'
    # layouts support all of them
    requires: tuple[str, ...]
    # render one run's image for this case; slice_index is None unless sliceable.
    # Return encoded PNG bytes to pass a file through without re-encoding.
    render: Callable[[Case, int | None], Image.Image | bytes]
    # only for sliceable views: the volume that sizes the slice slider
    volume_path: Callable[[Case], Path | None] | None = None

    def supported_by(self, run: Run) -> bool:
        return run.layout is not None and all(
            run.layout.supports(k) for k in self.requires
        )
