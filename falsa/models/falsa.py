from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .adversarial import AdaptiveFairnessCalibration
from .backbones import DemoVisionLanguageSegmenter, VisionLanguageSegmentationBackbone


@dataclass
class FALSAConfig:
    image_channels: int = 3
    num_classes: int = 2
    vocab_size: int = 4096
    embedding_dim: int = 128
    adversary_hidden_dim: int = 256
    afc_gamma: float = 1.0
    afc_momentum: float = 0.95


class FALSA(nn.Module):
    def __init__(
        self,
        config: FALSAConfig,
        attribute_cardinalities: dict[str, int],
        backbone: VisionLanguageSegmentationBackbone | None = None,
    ):
        super().__init__()
        self.config = config
        self.backbone = backbone or DemoVisionLanguageSegmenter(
            config.image_channels, config.num_classes, config.vocab_size, config.embedding_dim
        )
        self.afc = AdaptiveFairnessCalibration(
            config.embedding_dim,
            attribute_cardinalities,
            config.adversary_hidden_dim,
            config.afc_gamma,
            config.afc_momentum,
        )

    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor, attributes: dict[str, torch.Tensor]) -> dict:
        outputs = self.backbone(images, text_tokens)
        afc_outputs = self.afc(outputs["image_z"], outputs["text_z"], attributes)
        outputs.update({"afc": afc_outputs})
        return outputs
