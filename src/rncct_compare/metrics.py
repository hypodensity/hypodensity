"""Registry of aggregate (cross-case) metrics from processing_summary.json.

To add a new metric: write an `extract` function (CaseSummary -> float | None)
and append an AggregateMetric to AGGREGATE_METRICS. Set `available` when only
some runs can provide it, so the UI disables it for other run pairs.
"""

from rncct_compare.layouts import CaseSummary, Run
from rncct_compare.registry import AggregateMetric

# stage keys in elapsed_times, in pipeline order
TIMED_STAGES: list[tuple[str, str]] = [
    ("import", "Import"),
    ("standard_orientation", "Standard orientation"),
    ("template_reg", "Template registration"),
    ("brainmasking", "Brain masking"),
    ("mirroring", "Mirroring"),
    ("csf_seg_ipsi", "CSF seg (ipsi)"),
    ("csf_seg_contra", "CSF seg (contra)"),
    ("refine_csf_mask_ipsi", "Refine CSF mask (ipsi)"),
    ("refine_csf_mask_contra", "Refine CSF mask (contra)"),
    ("smooth_ipsi", "Smoothing (ipsi)"),
    ("smooth_contra", "Smoothing (contra)"),
]


def _lesion_volume(threshold_key: str):
    def extract(summary: CaseSummary) -> float | None:
        return summary.lesion_volumes.get(threshold_key)

    return extract


def _elapsed_stage(stage: str):
    def extract(summary: CaseSummary) -> float | None:
        return (summary.elapsed_times or {}).get(stage)

    return extract


def _elapsed_total(summary: CaseSummary) -> float | None:
    elapsed = summary.elapsed_times
    return sum(elapsed.values()) if elapsed else None


def _has_timings(run: Run) -> bool:
    return run.has_timings


AGGREGATE_METRICS: list[AggregateMetric] = [
    AggregateMetric(
        id="lesion_volume_1.0",
        label="Lesion volume @ 1.0% threshold (ml)",
        extract=_lesion_volume("1.00"),
    ),
    AggregateMetric(
        id="lesion_volume_4.9",
        label="Lesion volume @ 4.9% threshold (ml)",
        extract=_lesion_volume("4.90"),
    ),
    AggregateMetric(
        id="elapsed_total",
        label="Total elapsed time (s)",
        extract=_elapsed_total,
        available=_has_timings,
    ),
    *[
        AggregateMetric(
            id=f"elapsed_{stage}",
            label=f"{label} time (s)",
            extract=_elapsed_stage(stage),
            available=_has_timings,
        )
        for stage, label in TIMED_STAGES
    ],
]

METRICS_BY_ID = {metric.id: metric for metric in AGGREGATE_METRICS}
