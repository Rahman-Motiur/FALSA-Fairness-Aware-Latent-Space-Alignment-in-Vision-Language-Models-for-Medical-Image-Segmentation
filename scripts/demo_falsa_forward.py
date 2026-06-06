from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from falsa import FALSA, FALSAConfig
from falsa.training import FALSALoss, FALSALossConfig


def main() -> None:
    attributes = {"gender": 2, "race": 3, "ethnicity": 2, "language": 3}
    model = FALSA(FALSAConfig(num_classes=2, embedding_dim=64, adversary_hidden_dim=64), attributes)
    images = torch.randn(8, 3, 64, 64)
    masks = torch.randint(0, 2, (8, 64, 64))
    text_tokens = torch.randint(1, 512, (8, 16))
    batch_attributes = {name: torch.randint(0, classes, (8,)) for name, classes in attributes.items()}

    outputs = model(images, text_tokens, batch_attributes)
    losses = FALSALoss(FALSALossConfig())(outputs, masks, batch_attributes)
    model.afc.update_running_losses(losses["per_attribute_adv_losses"])

    print("logits:", tuple(outputs["logits"].shape))
    print("image embedding:", tuple(outputs["image_z"].shape))
    print("text embedding:", tuple(outputs["text_z"].shape))
    print("loss:", float(losses["loss"].detach()))


if __name__ == "__main__":
    main()
