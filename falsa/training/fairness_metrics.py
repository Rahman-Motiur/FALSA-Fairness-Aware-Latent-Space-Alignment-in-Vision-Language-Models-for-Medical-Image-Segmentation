from __future__ import annotations

import numpy as np


def group_standard_deviation(scores: dict[str, float]) -> float:
    return float(np.std(list(scores.values()))) if scores else 0.0


def equity_scaled_metric(overall: float, group_scores: dict[str, float], eps: float = 1e-8) -> float:
    if not group_scores:
        return overall
    penalty = sum(abs(overall - value) for value in group_scores.values())
    return float(overall / (1.0 + penalty + eps))


def disparity_index(group_scores: dict[str, float]) -> float:
    if not group_scores:
        return 0.0
    values = np.asarray(list(group_scores.values()), dtype=np.float64)
    return float(values.max() - values.min())


def relative_performance_gap(group_scores: dict[str, float], eps: float = 1e-8) -> float:
    if not group_scores:
        return 0.0
    values = np.asarray(list(group_scores.values()), dtype=np.float64)
    return float(100.0 * (values.max() - values.min()) / (values.mean() + eps))
