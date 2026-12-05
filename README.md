# Spatio-Temporal Visual-Tactile Cross-Modal Fusion and Sim-to-Real Transfer Learning for Robotic Grasp State Perception

This repository provides a research implementation accompanying the manuscript **Spatio-Temporal Visual-Tactile Cross-Modal Fusion and Sim-to-Real Transfer Learning for Robotic Grasp State Perception**.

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

### 1. Slip Detection Dataset

This external benchmark originates from [Slip Detection with Combined Tactile and Vision Information](https://arxiv.org/abs/1802.10153). Data access information is maintained by the [https://github.com/wkoa/slip_detection](https://github.com/GTLIDAR/DeformableObjectsGrasping) project.

The dataset comprises synchronized GelSight tactile images and RealSense camera frames of robotic interactions with 89 everyday objects. Observations are annotated for slip or non-slip classification. The  project reports five random training, validation, and test partitions.

- Full dataset (legacy link): ~~https://drive.google.com/file/d/1_iTPxl8TENznXVh-82I26kW9qXrsNsv-/view~~
- [Sample subset (Google Drive)](https://drive.google.com/file/d/1NPcZYStp2pLPyeWLwv3-jbltz04RUuSp/view?usp=drive_link)

### 2. XELA Grasping Dataset

The XELA Grasping Dataset, originates from Grasp State Assessment of Deformable Objects Using Visual-Tactile Fusion Perception. The dataset and reference implementation are provided by the Grasping-state-assessment project.

The XELA Grasping Dataset was introduced by Cui et al.(ICRA 2020) for visual-tactile grasp state assessment of deformable objects. The dataset contains visual observations and tactile measurements acquired using a robotic grasping platform equipped with a XELA
tactile sensor.

- [Dataset (Google Drive)](https://drive.google.com/drive/folders/1ialG2_z73bw0xYB7KpoNe-kmfED-G1p3?usp=sharing)

### 3. Simulation Grasping Dataset 

The simulation dataset is generated using the TACTO-Robot framework introduced in TACTO: A Fast, Flexible and Open-source Simulator for High-Resolution Vision-based Tactile Sensors.

TACTO-Robot integrates GelSight tactile rendering with physics-based robotic simulation in PyBullet, enabling the generation of synthetic tactile observations through contact modeling and optical simulation.

The simulation environment consists of a UR5e robotic arm, a parallel-jaw gripper, virtual GelSight tactile sensing, and external visual observations. The visual-tactile data collection pipeline extends the original tactile simulation framework by recording rendered RGB observations together with synthetic GelSight tactile images during robotic grasping.

Each grasping trial follows a sequence of initialization, object approaching, grasp execution, tactile observation, lifting and shaking, and grasp outcome evaluation.By varying object geometries, grasping configurations, and gripping forces, the simulation environment generates diverse visual-tactile observations for binary grasp-state classification:

The resulting synthetic visual-tactile data serve as the source-domain training data for learning multimodal grasp representations and investigating simulation-to-reality transfer.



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

## Evaluation

Evaluate a trained model using its corresponding configuration and checkpoint:

```bash
python evaluate.py --config config.yaml --checkpoint path/to/best.pt --output outputs/evaluation
```

The evaluation reports accuracy, recall, and F1-score.

## Sim-to-Real Transfer

The transfer pipeline combines visual appearance and physical domain randomization (`simulation/`) with diffusion-based tactile image adaptation (`sim2real/`). Transfer parameters are organized in `sim2real_config.yaml`.

## Tests

```bash
python -m unittest discover -s tests -v
```

## ## Citation and Acknowledgements

If you use this implementation, please cite the accompanying manuscript:

> Spatio-Temporal Visual-Tactile Cross-Modal Fusion and Sim-to-Real Transfer Learning for Robotic Grasp State Perception.

Please also cite the original dataset and simulator publications where applicable. Third-party datasets and assets are subject to their respective terms of use.

## Contact

For technical questions, please use the repository's GitHub Issues.
