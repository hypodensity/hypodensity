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
    ("csf_check", "CSF asymmetry check"),
]


def _lesion_volume(threshold_key: str):
    def extract(summary: CaseSummary) -> float | None:
        return summary.lesion_volumes.get(threshold_key)

    return extract


def _elapsed_stage(stage: str):
    def extract(summary: CaseSummary) -> float | None:
        return (summary.elapsed_times or {}).get(stage)

    return extract


def _csf_check(field: str, threshold_key: str | None = None):
    """processing_summary.json "csf_check" (runs with the ICV/CSF network)."""

    def extract(summary: CaseSummary) -> float | None:
        value = (summary.raw.get("csf_check") or {}).get(field)
        if threshold_key is not None:
            value = (value or {}).get(threshold_key)
        return None if value is None else float(value)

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
        id="one_sided_csf_ml",
        label="One-sided CSF volume (ml)",
        extract=_csf_check("one_sided_csf_ml"),
    ),
    AggregateMetric(
        id="one_sided_csf_median_hu",
        label="One-sided CSF median HU",
        extract=_csf_check("one_sided_csf_median_hu"),
    ),
    AggregateMetric(
        id="lesion_removed_by_csf_1.0",
        label="Lesion volume removed by CSF exclusion @ 1.0% (ml)",
        extract=_csf_check("lesion_volume_removed_by_csf", "1.00"),
    ),
    AggregateMetric(
        id="lesion_removed_by_csf_4.9",
        label="Lesion volume removed by CSF exclusion @ 4.9% (ml)",
        extract=_csf_check("lesion_volume_removed_by_csf", "4.90"),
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
