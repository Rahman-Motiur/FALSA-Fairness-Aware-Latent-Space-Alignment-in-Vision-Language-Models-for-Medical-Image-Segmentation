from __future__ import annotations

import torch


def unifair_loss(
    per_sample_utility: torch.Tensor,
    attributes: dict[str, torch.Tensor],
    alpha: float = 0.5,
    beta: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    deviations = []
    for values in attributes.values():
        group_scores = []
        for value in torch.unique(values):
            mask = values == value
            if mask.any():
                group_scores.append(per_sample_utility[mask].mean())
        if len(group_scores) < 2:
            continue
        scores = torch.stack(group_scores)
        mean = scores.mean().clamp_min(eps)
        deviations.append((scores - mean) / mean)

    if not deviations:
        return per_sample_utility.new_tensor(0.0)

    flat_delta = torch.cat(deviations)
    intra = torch.mean(flat_delta.pow(2))
    centered = flat_delta - flat_delta.mean()
    covariance = torch.outer(centered, centered)
    cross = covariance.mean()
    return alpha * intra + beta * cross
