"""Shared validation and score-threshold semantics for dense adapters."""

import math


def validate_min_score(value: float | None) -> float | None:
    """Validate a cutoff; direction determines whether it is a minimum or maximum."""
    if value is None:
        return None
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_score 必须是有限数值") from exc
    if not math.isfinite(threshold):
        raise ValueError("min_score 必须是有限数值")
    return threshold


def score_filter_reason(
    score: float | None,
    threshold: float | None,
    direction: str,
) -> str | None:
    """Apply a direction-aware cutoff to a backend-native score/distance."""
    if score is None or not math.isfinite(score):
        return "invalid_score"
    if threshold is None:
        return None
    outside = score < threshold if direction == "higher_is_better" else score > threshold
    return "below_min_score" if outside else None
