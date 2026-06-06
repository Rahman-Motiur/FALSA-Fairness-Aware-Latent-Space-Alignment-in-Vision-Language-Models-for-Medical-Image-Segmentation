from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .contrastive import demographic_invariant_contrastive_loss
from .segmentation import segmentation_loss
from .unifair import unifair_loss


@dataclass
class FALSALossConfig:
    dice_weight: float = 1.0
    ce_weight: float = 1.0
    dicl_weight: float = 1.0
    afc_weight: float = 1.0
    unifair_weight: float = 1.0
    unifair_alpha: float = 0.5
    unifair_beta: float = 0.5
    temperature: float = 0.07
    semantic_threshold: float = 0.5


def per_sample_dice(logits: torch.Tensor, masks: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    pred = torch.argmax(logits, dim=1)
    scores = []
    for i in range(logits.shape[0]):
        p = pred[i] > 0
        t = masks[i] > 0
        denom = p.sum() + t.sum()
        if denom == 0:
            scores.append(logits.new_tensor(1.0))
        else:
            scores.append((2.0 * (p & t).sum().float() + smooth) / (denom.float() + smooth))
    return torch.stack(scores)


class FALSALoss(nn.Module):
    def __init__(self, config: FALSALossConfig = FALSALossConfig()):
        super().__init__()
        self.config = config

    def forward(self, outputs: dict, masks: torch.Tensor, attributes: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        task = segmentation_loss(outputs["logits"], masks, self.config.dice_weight, self.config.ce_weight)
        dicl = demographic_invariant_contrastive_loss(
            outputs["image_z"], outputs["text_z"], attributes, self.config.temperature, self.config.semantic_threshold
        )

        per_attr_losses = {}
        afc = outputs["afc"]
        adv_terms = []
        for name, target in attributes.items():
            image_loss = F.cross_entropy(afc["image_logits"][name], target.long())
            text_loss = F.cross_entropy(afc["text_logits"][name], target.long())
            per_attr_losses[name] = 0.5 * (image_loss + text_loss)
            adv_terms.extend([image_loss, text_loss])
        adv = torch.stack(adv_terms).mean()

        utility = per_sample_dice(outputs["logits"].detach(), masks)
        fair = unifair_loss(utility, attributes, self.config.unifair_alpha, self.config.unifair_beta)
        total = task + self.config.dicl_weight * dicl + self.config.afc_weight * adv + self.config.unifair_weight * fair
        return {
            "loss": total,
            "task_loss": task.detach(),
            "dicl_loss": dicl.detach(),
            "afc_loss": adv.detach(),
            "unifair_loss": fair.detach(),
            "per_attribute_adv_losses": per_attr_losses,
        }
