This repository contains the complete implementation, trained checkpoints, and evaluation results for the paper *"Beyond Appearance: Sensor-Physics Priors for LiDAR Spoofing Defense"*.

## Overview

Per-point purification defenses for LiDAR spoofing have been shown to damage detection more than the attack itself: a learned appearance gate removes 100% of injected phantom points while also removing 66.2% of genuine car returns, because the injection attack pastes real car templates and makes the two point populations indistinguishable on `(x, y, z, I)`.

SPARC replaces attacker-copyable appearance features with **car-agnostic sensor-physics scores**:

1. **R1 — laser-calibration residual.** Distance from each point's elevation to the nearest calibrated laser row.
2. **R2 — angular-density law deviation.** Deviation of local point count from the expected count given a range-conditioned scanning law.
3. **R3 — co-axial free-space violation.** A point lying behind another point along the same azimuth-elevation ray is physically impossible for an opaque surface.

These three scores are fused with a `k`-NN vector-attention encoder and mapped to a per-point weight `w_i ∈ [0, 1]` that gates point features before pillar pooling.

**Key result.** On the full 3,385-frame KITTI val split under injection attack, SPARC at `τ = 0.005` exceeds the undefended baseline by **+0.0176 ± 0.0035** (mean ± std over 3 seeds, p < 0.02) while removing 27.7% of phantom returns.


## Repository Structure
├── code/
│ ├── sparc.py # SPARC gate (RAY + SET + fusion)
│ ├── bps_lib.py # PointPillars + VoxelNet + voxelizers
│ └── attacks.py # Injection attack implementation
├── ckpts/
│ ├── pp_kitti_seed0.pth # Trained PointPillars (2.63M params)
│ ├── voxelnet_seed0.pth # Trained VoxelNet (2.80M params)
│ ├── sparc_rwr_seed0.pt # Trained SPARC gate (44K params)
│ └── psg_v1_seed0.pth # Baseline: appearance gate
├── results/ # All evaluation JSON files
│ ├── multiseed_W1.json # 3-seed full validation
│ ├── sparc_v5_full_3769.json # Main result table
│ ├── fix_W1_full_matched_removal.json
│ ├── fix_W2_full_baselines.json
│ ├── fix_W3_range_only.json
│ ├── fix_W4_adaptive.json
│ ├── fix_W7_attacks.json
│ ├── sparc_v7_ablation_clean.json
│ ├── sparc_v7c_combinations.json
│ ├── sparc_voxelnet_subset100.json
│ ├── soft_gate_diagnostic.json
│ └── w5_reconciliation.json
├── figs/ # Figure source files
├── data/ # (empty) — KITTI dataset goes here
├── requirements.txt
└── README.md


## Requirements

- Python 3.10+
- PyTorch 2.0+ (CPU or CUDA)
- NumPy
- SciPy
- scikit-learn (for AUC computations)
- matplotlib (for figure generation)

No `spconv`, no OpenPCDet, no CUDA compilation required. The detectors are re-implemented in pure PyTorch.

## Install dependencies:

```bash
pip install -r requirements.txt
numpy>=1.24
torch>=2.0
scipy>=1.10
scikit-learn>=1.2
matplotlib>=3.7
tqdm

## Dataset Preparation:

data/kitti/training/
├── velodyne/       # 7,481 .bin files
├── label_2/        # 7,481 .txt files
├── calib/          # 7,481 .txt files
└── ImageSets/
    ├── train_all.txt      # 3,712 frames (000000–003711)
    ├── val_full.txt       # 3,769 frames (003712–007480)
    └── val_100.txt        # 100 frames (for quick testing)

