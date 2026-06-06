from __future__ import annotations

import torch
import torch.nn.functional as F


def _same_attribute_matrix(attributes: dict[str, torch.Tensor]) -> torch.Tensor:
    values = torch.stack([v.long() for v in attributes.values()], dim=1)
    return (values[:, None, :] == values[None, :, :]).any(dim=-1)


def demographic_invariant_contrastive_loss(
    image_z: torch.Tensor,
    text_z: torch.Tensor,
    attributes: dict[str, torch.Tensor],
    temperature: float = 0.07,
    semantic_threshold: float = 0.5,
) -> torch.Tensor:
    image_z = F.normalize(image_z, dim=-1)
    text_z = F.normalize(text_z, dim=-1)
    logits = image_z @ text_z.T / temperature
    with torch.no_grad():
        cos = image_z @ text_z.T
        semantic_match = cos > semantic_threshold
        same_attr = _same_attribute_matrix(attributes)
        positives = torch.eye(image_z.shape[0], dtype=torch.bool, device=image_z.device)
        negatives = same_attr | (~semantic_match)
        mask = positives | negatives
    masked_logits = logits.masked_fill(~mask, -1e9)
    labels = torch.arange(image_z.shape[0], device=image_z.device)
    return F.cross_entropy(masked_logits, labels)
