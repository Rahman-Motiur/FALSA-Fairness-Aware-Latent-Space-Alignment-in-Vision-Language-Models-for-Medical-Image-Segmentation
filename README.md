# FALSA: Fairness-Aware Latent Space Alignment for Vision-Language Models

Official PyTorch implementation of:

**FALSA: Fairness-Aware Latent Space Alignment in Vision-Language Models for Medical Image Segmentation**

Md Motiur Rahman, Smriti Bhatt, Miad Faezipour  
Purdue University

FALSA is a fairness-aware training framework for segmentation vision-language models. It improves demographic and intersectional fairness by aligning image-text latent spaces while preserving segmentation performance.

## Key Components

- **Demographic-Invariant Contrastive Learning (DICL)** aligns image-text embeddings based on semantic similarity rather than protected attributes.
- **Adaptive Fairness Calibration (AFC)** uses adversarial demographic classifiers with gradient reversal to suppress demographic cues in visual and textual embeddings.
- **Unified Cross-Attribute Fairness Loss (UniFairLoss)** reduces intra-group, cross-group, and intersectional performance disparities.

## Framework

<p align="center">
  <img src="figures/FALSA.png" width="900">
</p>

The modules marked with `+` correspond to the fairness components introduced in this work.

## Repository Layout

```text
FALSA/
  falsa/
    data/              CSV dataset loader for image, mask, text, and attributes
    models/            Backbone interface, demo VLM, FALSA wrapper, AFC module
    training/          DICL, UniFairLoss, task losses, fairness metrics
    utils/             Reproducibility helpers
  configs/             Example experiment config
  scripts/             Demo and training entry points
  tests/               Forward and loss tests
```

## Installation

```bash
git clone https://github.com/Rahman-Motiur/FALSA.git
cd FALSA
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Demo Forward Pass

```bash
python scripts/demo_falsa_forward.py
```

The demo creates random images, masks, text token IDs, and demographic labels, then runs FALSA end to end.

## Training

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

## Datasets

The paper evaluates FALSA on Harvard-FairSeg for optic cup and rim segmentation using image, mask, clinical text, and demographic metadata.

Demographic attributes include:

- gender
- race
- ethnicity
- language

## Evaluation Metrics

Segmentation performance:

- Dice coefficient
- Intersection over Union (IoU)

Fairness performance:

- Equity-Scaled Dice (ES-Dice)
- Equity-Scaled IoU (ES-IoU)
- Group Standard Deviation (GSD)
- Disparity Index (DI)
- Relative Performance Gap (RPG)

## Notes

The paper evaluates FALSA with SAM and SAMed. This repository provides a backbone interface so those models can be wrapped when checkpoints and preprocessing are available. The included `DemoVisionLanguageSegmenter` is intentionally small and exists for testing the FALSA training logic.

## Citation

```bibtex
@article{rahman2026falsa,
  title={FALSA: Fairness-Aware Latent Space Alignment in Vision-Language Models for Medical Image Segmentation},
  author={Rahman, Md Motiur and Bhatt, Smriti and Faezipour, Miad},
  journal={Submitted},
  year={2026}
}
```

## Contact

Md Motiur Rahman  
PhD Candidate, Electrical & Computer Engineering Technology  
Purdue University  

Email: rahma112@purdue.edu

## License

This project is released under the MIT License.
