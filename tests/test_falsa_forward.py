import torch

from falsa import FALSA, FALSAConfig
from falsa.training import FALSALoss


def test_falsa_forward_and_loss():
    attributes = {"gender": 2, "race": 3}
    model = FALSA(FALSAConfig(num_classes=2, embedding_dim=32, adversary_hidden_dim=32), attributes)
    images = torch.randn(4, 3, 32, 32)
    masks = torch.randint(0, 2, (4, 32, 32))
    text_tokens = torch.randint(1, 128, (4, 8))
    batch_attributes = {name: torch.randint(0, n, (4,)) for name, n in attributes.items()}
    outputs = model(images, text_tokens, batch_attributes)
    assert outputs["logits"].shape == (4, 2, 32, 32)
    losses = FALSALoss()(outputs, masks, batch_attributes)
    assert torch.isfinite(losses["loss"])
