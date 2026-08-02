"""Registry of aggregate (cross-case) metrics extracted from
processing_summary.json.

To add a new metric: write an `extract` function (dict -> float | None,
defensive against missing keys since older runs use different schemas) and
append an AggregateMetric to AGGREGATE_METRICS.
"""

from rncct_compare.registry import AggregateMetric


def _lesion_volume(threshold_key: str):
    def extract(summary: dict) -> float | None:
        return summary.get("lesion_volumes", {}).get(threshold_key)

    return extract


def _elapsed_stage(stage: str):
    def extract(summary: dict) -> float | None:
        return summary.get("elapsed_times", {}).get(stage)

    return extract


def _elapsed_total(summary: dict) -> float | None:
    elapsed = summary.get("elapsed_times", {})
    return sum(elapsed.values()) if elapsed else None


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
    ),
    AggregateMetric(
        id="elapsed_mirroring",
        label="Mirroring time (s)",
        extract=_elapsed_stage("mirroring"),
    ),
    AggregateMetric(
        id="elapsed_brainmasking",
        label="Brainmasking time (s)",
        extract=_elapsed_stage("brainmasking"),
    ),
]

METRICS_BY_ID = {metric.id: metric for metric in AGGREGATE_METRICS}
