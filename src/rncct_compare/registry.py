"""Extensibility contract for comparisons: aggregate metrics and case views.

Adding a new comparison quantity means writing one small function and adding
one entry to `metrics.AGGREGATE_METRICS` or `views.CASE_VIEWS` -- nothing
else in the app needs to change.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from rncct_compare.discovery import CaseContext


@dataclass(frozen=True)
class AggregateMetric:
    id: str
    label: str
    # processing_summary.json dict -> scalar value, or None if unavailable
    extract: Callable[[dict], float | None]


@dataclass(frozen=True)
class CaseView:
    id: str
    label: str
    sliceable: bool
    # render one run's image for this case; slice_index is set on ctx when sliceable
    render: Callable[[CaseContext], Image.Image]
    # only needed when sliceable=True, to size the slice slider without rendering
    volume_path: Callable[[str, str], Path] | None = None
