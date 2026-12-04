# Spatio-Temporal Visual-Tactile Cross-Modal Fusion and Sim-to-Real Transfer Learning for Robotic Grasp State Perception

This repository provides a research implementation accompanying the manuscript **Spatio-Temporal Visual-Tactile Cross-Modal Fusion and Sim-to-Real Transfer Learning for Robotic Grasp State Perception**.

## Overview

The framework integrates synchronized visual and tactile sequences for post-contact grasp-state classification. It combines:

- Spatial and temporal attention for visual-tactile feature extraction.
- Token reorganization and modality-gated cross-modal fusion.
- Visual domain randomization and diffusion-based tactile domain adaptation for Sim-to-Real transfer.
- Nested random modality masking for robustness evaluation.

## Repository Structure

```text
Visuotactile_Sim2Real_GraspPerception/
├── models/                 # Network architectures and fusion modules
├── preprocessing/          # Dataset preparation and preprocessing
├── sim2real/               # Tactile domain adaptation
├── simulation/             # Simulation and domain randomization utilities
├── tests/                  # Unit and protocol tests
├── tools/                  # Auxiliary research utilities
├── .gitignore
├── common.py               # Shared utilities
├── config.yaml             # Model and training configuration
├── data.py                 # Visual-tactile dataset loader
├── evaluate.py             # Model evaluation
├── evaluate_masking.py     # Nested random modality masking evaluation
├── main.py                 # Training entry point
├── README.md
├── requirements.txt        # Python dependencies
├── sim2real_config.yaml     # Sim-to-Real configuration
└── train.py                # Training and validation pipeline
```

## Datasets

The data resources are organized into two categories: slip detection and grasp-state perception.

### 1. Slip Detection Dataset

This external benchmark originates from [Slip Detection with Combined Tactile and Vision Information](https://arxiv.org/abs/1802.10153). Data access information is maintained by the [GTLIDAR/DeformableObjectsGrasping](https://github.com/GTLIDAR/DeformableObjectsGrasping) project.

The dataset comprises synchronized GelSight tactile images and RealSense camera frames of robotic interactions with 89 everyday objects. Observations are annotated for slip or non-slip classification. The GTLIDAR project reports five random training, validation, and test partitions.

- Full dataset (legacy link): ~~https://drive.google.com/file/d/1_iTPxl8TENznXVh-82I26kW9qXrsNsv-/view~~
- [Sample subset (Google Drive)](https://drive.google.com/file/d/1NPcZYStp2pLPyeWLwv3-jbltz04RUuSp/view?usp=drive_link)

According to the dataset provider, only a small subset is maintained; it is insufficient for training a complete model from scratch.

### 2. Grasping Dataset

The accompanying manuscript describes simulated and real-world visual-tactile grasping experiments.

- **Simulation:** Synchronized visual and tactile observations of objects drawn from the YCB and BigBird collections, with grasp-outcome labels derived from simulated lifting trials.
- **Real world:** Visual-tactile sequences acquired using a UR5 arm, Robotiq 2F-85 gripper, RealSense D455 camera, and GelSight Mini sensor, for grasp-state assessment and Sim-to-Real evaluation.

No download location for the study-specific grasping dataset is provided in this release documentation.

### Data Format

The reconstruction uses JSON Lines (`.jsonl`) manifests. Each record contains `sample_id`, `object_id`, `trial_id`, `label`, `visual`, and `tactile` fields. The visual and tactile frame lists must be temporally aligned and have equal lengths.

Example record (illustrative paths):

```json
{"sample_id":"s001","object_id":"obj01","trial_id":"trial001","label":1,"visual":["visual/000.jpg","visual/001.jpg"],"tactile":["tactile/000.jpg","tactile/001.jpg"]}
```

Labels: `0` = slip / unstable grasp; `1` = stable grasp. Dataset roots and split manifests are specified in `config.yaml`.

## Installation

The core implementation uses Python, PyTorch, NumPy, Pillow, and PyYAML.

```bash
pip install -r requirements.txt
```

## Training

Set the dataset paths and experiment parameters in `config.yaml`.

```bash
python main.py --config config.yaml --variant proposed
```

Supported model variants include `proposed`, `wo_mg`, `df`, `visual`, `tactile`, `patch_only`, `patch_sa`, and `patch_ta`.

## Evaluation

Evaluate a trained model using its corresponding configuration and checkpoint:

```bash
python evaluate.py --config config.yaml --checkpoint path/to/best.pt --output outputs/evaluation
```

The evaluation reports accuracy, recall, and F1-score.

### Modality Masking (Table 6 Protocol)

```bash
python evaluate_masking.py --config config.yaml --checkpoint path/to/best.pt --output outputs/masking
```

The evaluator applies nested random token masking at 0%, 25%, 50%, 75%, and 100% independently to the visual (Mask-V) or tactile (Mask-T) modality, while preserving the complementary modality. All masking levels share the same token-validity mechanism and fixed checkpoint.

Outputs include `summary.csv`, `per_seed.csv`, `predictions.csv`, `mask_audit.csv`, `paired_100_minus_75.csv`, and `provenance.json`.

## Sim-to-Real Transfer

The transfer pipeline combines visual appearance and physical domain randomization (`simulation/`) with diffusion-based tactile image adaptation (`sim2real/`). Transfer parameters are organized in `sim2real_config.yaml`.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Reproducibility

This release is based on the manuscript's reconstructed implementation and includes the revised masking evaluation protocol. It is not the original historical source tree; exact reproduction of reported results requires the corresponding datasets, configurations, and trained checkpoints.

## Citation and Acknowledgements

If you use this implementation, please cite the accompanying manuscript:

> Spatio-Temporal Visual-Tactile Cross-Modal Fusion and Sim-to-Real Transfer Learning for Robotic Grasp State Perception.

Please also cite the original dataset and simulator publications where applicable. Third-party datasets and assets are subject to their respective terms of use.

## Contact

For technical questions, please use the repository's GitHub Issues.
