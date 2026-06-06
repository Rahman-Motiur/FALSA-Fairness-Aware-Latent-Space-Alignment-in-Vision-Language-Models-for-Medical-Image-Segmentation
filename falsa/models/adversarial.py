from __future__ import annotations

import torch
from torch import nn
from torch.autograd import Function


class _GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(strength)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (strength,) = ctx.saved_tensors
        while strength.ndim < grad_output.ndim:
            strength = strength.unsqueeze(-1)
        return -strength * grad_output, None


class GradientReversal(nn.Module):
    def forward(self, x: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFn.apply(x, strength)


class AttributeAdversary(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int, hidden_dim: int = 256, drop: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdaptiveFairnessCalibration(nn.Module):
    """AFC with per-attribute adaptive gradient reversal."""

    def __init__(
        self,
        embedding_dim: int,
        attribute_cardinalities: dict[str, int],
        hidden_dim: int = 256,
        gamma: float = 1.0,
        momentum: float = 0.95,
    ):
        super().__init__()
        self.gamma = gamma
        self.momentum = momentum
        self.grl = GradientReversal()
        self.image_adversaries = nn.ModuleDict(
            {name: AttributeAdversary(embedding_dim, n, hidden_dim) for name, n in attribute_cardinalities.items()}
        )
        self.text_adversaries = nn.ModuleDict(
            {name: AttributeAdversary(embedding_dim, n, hidden_dim) for name, n in attribute_cardinalities.items()}
        )
        self.register_buffer("running_losses", torch.ones(len(attribute_cardinalities)))
        self.attribute_names = list(attribute_cardinalities.keys())

    def _strengths(self, device: torch.device) -> dict[str, torch.Tensor]:
        denom = self.running_losses.max().clamp_min(1e-6)
        values = (self.running_losses / denom).pow(self.gamma).to(device)
        return {name: values[i] for i, name in enumerate(self.attribute_names)}

    def forward(self, image_z: torch.Tensor, text_z: torch.Tensor, attributes: dict[str, torch.Tensor]) -> dict:
        strengths = self._strengths(image_z.device)
        image_logits = {}
        text_logits = {}
        for name in self.attribute_names:
            s = strengths[name]
            image_logits[name] = self.image_adversaries[name](self.grl(image_z, s))
            text_logits[name] = self.text_adversaries[name](self.grl(text_z, s))
        return {"image_logits": image_logits, "text_logits": text_logits, "strengths": strengths}

    @torch.no_grad()
    def update_running_losses(self, per_attribute_losses: dict[str, torch.Tensor]) -> None:
        for i, name in enumerate(self.attribute_names):
            value = per_attribute_losses[name].detach()
            self.running_losses[i] = self.momentum * self.running_losses[i] + (1.0 - self.momentum) * value
