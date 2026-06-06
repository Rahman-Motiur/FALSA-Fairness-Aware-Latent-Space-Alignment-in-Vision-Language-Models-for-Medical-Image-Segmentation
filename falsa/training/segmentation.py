from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, masks: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    num_classes = logits.shape[1]
    target = F.one_hot(masks.long(), num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = torch.sum(probs * target, dim=dims)
    denominator = torch.sum(probs + target, dim=dims)
    return 1.0 - ((2.0 * intersection + smooth) / (denominator + smooth)).mean()


def segmentation_loss(logits: torch.Tensor, masks: torch.Tensor, dice_weight: float = 1.0, ce_weight: float = 1.0) -> torch.Tensor:
    return dice_weight * dice_loss(logits, masks) + ce_weight * F.cross_entropy(logits, masks.long())
