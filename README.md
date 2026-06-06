# FALSA PyTorch

PyTorch implementation of **FALSA: Fairness-Aware Latent Space Alignment for Vision-Language Models**.

FALSA is a fairness-aware training framework for segmentation vision-language models. It adds three complementary components around a segmentation backbone:

- **DICL**: Demographic-Invariant Contrastive Learning for image-text latent alignment.
- **AFC**: Adaptive Fairness Calibration with gradient reversal and demographic adversaries.
- **UniFairLoss**: Unified Cross-Attribute Fairness Loss for single and intersectional group fairness.

This repository is written as a clean research starter project. It includes a lightweight demo segmentation VLM so the training pipeline can run without SAM weights, while keeping adapter hooks for SAM/SAMed-style encoders.

## Repository Layout

```text
falsa-pytorch/
  falsa/
    data/              CSV dataset loader for image, mask, text, and attributes
    models/            Backbone interface, demo VLM, FALSA wrapper, AFC module
    training/          DICL, UniFairLoss, task losses, fairness metrics
    utils/             Reproducibility helpers
  configs/             Example experiment config
  scripts/             Demo, training, and evaluation entry points
  tests/               Forward and loss tests
```

## Install

```bash
git clone https://github.com/<your-user>/falsa-pytorch.git
cd falsa-pytorch
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Demo Forward Pass

```bash
python scripts/demo_falsa_forward.py
```

The demo creates random images, masks, text token IDs, and demographic labels, then runs FALSA end to end.

## Train

Prepare a CSV file:

```csv
image,mask,text,gender,race,ethnicity,language
data/images/case_001.npy,data/masks/case_001.npy,"optic disc segmentation",Female,Asian,Hispanic,English
```

Run:

```bash
python scripts/train_falsa.py --config configs/falsa_harvard_fairseg.yaml
```

## Paper-to-Code Mapping

| Paper component | Code |
| --- | --- |
| VLM embeddings `zI`, `zT` | `falsa/models/backbones.py` |
| Demographic-Invariant Contrastive Learning | `falsa/training/contrastive.py` |
| Adaptive Fairness Calibration | `falsa/models/adversarial.py` |
| Gradient reversal layer | `GradientReversal` in `falsa/models/adversarial.py` |
| Unified Cross-Attribute Fairness Loss | `falsa/training/unifair.py` |
| Final objective `DICL + AFC + UniFair` | `falsa/training/objectives.py` |
| ES-Dice, GSD, DI, RPG | `falsa/training/fairness_metrics.py` |

## Notes

The paper evaluates FALSA with SAM and SAMed. This repository provides a backbone interface so you can wrap those models when their checkpoints and preprocessing are available. The included `DemoVisionLanguageSegmenter` is intentionally small and exists for testing the FALSA training logic.
