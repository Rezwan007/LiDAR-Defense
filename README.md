# TEMPEST: Signal Attribution in Multi-Channel LiDAR Spoofing Defense

**Official Repository for *Journal of Systems Architecture* (JSA) Resubmission**

## Overview
This repository provides the code, multi-seed checkpoints, configuration files, and verified evaluation JSON logs for **TEMPEST**, a lightweight (`62,913`-parameter) per-point consistency gate combining intra-frame sensor physics (`delta_cal`, `R2`, `R3`), SE(3) ego-motion compensated temporal consistency, and camera-projection agreement.

### Key Verified Results
1. **Single-Frame KITTI Validation (`3,385` frames):** Raises PointPillars Car AP@0.5 from `0.4279` to `0.5863` (`+0.1584`, `+37.0%`) under Level 0 template transplant and `0.5848` under Level 1 re-projection (attack-level invariant). Channel isolation attributes `85%` of the gain to temporal consistency and `34%` to sensor physics (sub-additive), while single-frame C3 buffer spoofing collapses AP@0.5 to `0.4274`.
2. **Sequential KITTI Tracking (`1,515` consecutive SE(3)-registered frames, sequences `0009`, `0011`, `0018`, 3 seeds):**
   - **Full Tri-Modal Gate (`tau = 0.20`):** Removes **`75.8% ± 0.8%`** of Level 0 phantom points (`81.1% ± 0.6%` at `tau = 0.30`) while keeping **`95.6% ± 0.1%`** of genuine car points—outperforming a matched non-learned 1-NN distance threshold (`45.7%`) by **`+30.1 pp`**.
   - **World-Coherent C3 Spoofing:** While SE(3) registration drives inter-frame 1-NN residuals toward zero and collapses standalone temporal gating, intra-frame sensor physics sustains **`63.2% ± 0.8%`** phantom removal and **`95.4% ± 0.2%`** genuine car retention.
   - **End-to-End Frozen Detector Trade-Off:** Applying hard pre-voxelization filtering at `tau = 0.20` ahead of an un-retrained PointPillars detector (`epoch_20.pth`) reduces clean Moderate 3D AP@0.7 from `70.76%` to `59.13%` (`-11.63 pp`), whereas relaxing the threshold to `tau = 0.05` on raw Velodyne scans preserves clean AP (`+0.42 pp`).

## Repository Structure
    TEMPEST-JSA/
    ├── README.md                  # Repository overview and benchmark tables
    ├── LICENSE                    # MIT (code/checkpoints), CC-BY-4.0 (text/figures/results)
    ├── CITATION.cff               # Machine-readable citation metadata
    ├── requirements.txt           # Python dependencies
    ├── .gitignore
    ├── MANIFEST.txt               # Complete file manifest with byte sizes
    ├── SHA256SUMS                 # SHA-256 integrity checksums
    ├── code/                      # Gate architecture, attacks, pipeline, and patched evaluators
    ├── configs/                   # Hyperparameters and template provenance metadata
    ├── checkpoints/               # 12 multi-seed gate checkpoints (62,913 params each)
    ├── results/                   # Verified JSON logs for all paper tables and figures
    ├── figures/                   # Publication-ready PDF/PNG figures and graphical abstract
    └── docs/                      # DATA.md, REPRODUCING.md, MODEL.md, RESULTS.md

## Quick Start
    pip install -r requirements.txt

    import sys, torch
    sys.path.insert(0, "code")
    import tempest

    gate = tempest.TempestGate()
    gate.load_state_dict(torch.load("checkpoints/gate_full_seed0.pt", map_location="cpu"))
    gate.eval()

## Citation
    @article{rezwan2026tempest,
      title   = {Signal Attribution in Multi-Channel LiDAR Spoofing Defense: Temporal Dominance and a Collapse Boundary},
      author  = {Rezwan, Hasan E. and Kong, Weiqiang and Watanabe, Masahiko and Sakamoto, Shin and Khalid, Muhammad and Farhat Ullah, Muhammad},
      journal = {Journal of Systems Architecture},
      year    = {2026}
    }
