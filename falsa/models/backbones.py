from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn


class VisionLanguageSegmentationBackbone(nn.Module, ABC):
    @abstractmethod
    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return segmentation logits plus image/text embeddings."""


class DemoVisionLanguageSegmenter(VisionLanguageSegmentationBackbone):
    """Small runnable backbone for testing FALSA without SAM/SAMed weights."""

    def __init__(
        self,
        image_channels: int = 3,
        num_classes: int = 2,
        vocab_size: int = 4096,
        embedding_dim: int = 128,
    ):
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(image_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, embedding_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(embedding_dim),
            nn.GELU(),
        )
        self.text_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.text_projection = nn.Sequential(nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, embedding_dim))
        self.mask_decoder = nn.Sequential(
            nn.Conv2d(embedding_dim, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.image_encoder(images)
        logits = self.mask_decoder(features)
        logits = F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
        image_z = F.normalize(features.mean(dim=(2, 3)), dim=-1)

        text_mask = (text_tokens != 0).float().unsqueeze(-1)
        text_emb = self.text_embedding(text_tokens)
        pooled = (text_emb * text_mask).sum(dim=1) / text_mask.sum(dim=1).clamp_min(1.0)
        text_z = F.normalize(self.text_projection(pooled), dim=-1)
        return {"logits": logits, "image_z": image_z, "text_z": text_z}
