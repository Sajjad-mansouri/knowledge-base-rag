from statistics import fmean, median

from evaluation.latency.results import (
    LATENCY_STAGES,
    LatencyQuestionResult,
    LatencyStatistics,
)


def _percentile(values: list[float], percentile: float) -> float:
    """Calculate a percentile using linear interpolation."""

    if not values:
        raise ValueError("Cannot calculate a percentile without values.")

    if not 0 <= percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    sorted_values = sorted(values)

    if len(sorted_values) == 1:
        return sorted_values[0]

    position = (len(sorted_values) - 1) * percentile / 100
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]

    weight = position - lower_index

    return lower_value + (upper_value - lower_value) * weight


def _calculate_statistics(values: list[float]) -> LatencyStatistics:
    """Calculate aggregate statistics for a collection of measurements."""

    if not values:
        return LatencyStatistics(
            sample_count=0,
            mean_ms=None,
            median_ms=None,
            p95_ms=None,
            p99_ms=None,
        )

    return LatencyStatistics(
        sample_count=len(values),
        mean_ms=fmean(values),
        median_ms=median(values),
        p95_ms=_percentile(values, 95),
        p99_ms=_percentile(values, 99),
    )


def aggregate_latency_results(
    results: tuple[LatencyQuestionResult, ...],
) -> dict[str, LatencyStatistics]:
    """Aggregate latency measurements for each pipeline stage."""

    statistics: dict[str, LatencyStatistics] = {}

    for stage in LATENCY_STAGES:
        attribute = f"{stage}_ms"

        values = [
            value
            for result in results
            if result.status == "success"
            and (value := getattr(result, attribute)) is not None
        ]

        statistics[stage] = _calculate_statistics(values)

    return statistics
