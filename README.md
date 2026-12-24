# Signal Attribution in Multi-Channel LiDAR Spoofing Defense

[![License: MIT](https://img.shields.io/badge/Code%20%26%20Checkpoints-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Text%2C%20Figures%20%26%20Results-CC--BY--4.0-lightgrey.svg)](LICENSE)

This repository contains the code, multi-seed checkpoints, configuration metadata, and verified JSON evaluation logs for **TEMPEST**, a lightweight (`62,913`-parameter) per-point consistency gate combining intra-frame sensor physics ($\delta_{\mathrm{cal}}$, $R_2$, $R_3$), $\mathrm{SE}(3)$ ego-motion-compensated temporal correspondence, and camera-projection cues.

> **Scope & Provenance Notice:** All headline claims follow the label-agnostic `uniform_downsample` audit. The **E14–E17** revision runs executed on the restored **400-frame** `cache_agnostic` subset (**E15** channel ablation on **n = 200**), not the full `1,515`-frame test split; `e14_uniform_1515_multiseed.json` retains a legacy filename. Synthetic-reference KITTI AP@0.5 results (`3,385` frames) are preserved solely for historical comparison and are superseded for real-sequence deployment claims.

## Key Verified Results

### 1. Sequential KITTI Tracking & Label-Agnostic Revision Suite (`E14`–`E18`)
- **Primary Multi-Seed Gate (`e1_gate_multiseed_tau020.json`, $\tau = 0.20$):** `72.81% ± 4.07%` phantom removal, `92.09% ± 1.42%` car retention, and `97.65% ± 0.29%` background retention (historical `1,515`-frame sweep: `75.8% ± 0.8%` at `95.6% ± 0.1%` car retention; non-learned 1-NN baseline: `45.7%`).
- **Leak-Free Multi-Seed Retraining (`E14`, `e14_uniform_1515_multiseed.json`, `36/36` runs, `n = 400`, $\tau = 0.20$):** `physics_only` removes `76.49% ± 2.93%` of phantoms (`78.88% ± 1.58%` car, `89.32% ± 1.73%` BG) versus `73.99% ± 2.33%` for `full` (`80.94% ± 0.76%` car, `93.28% ± 0.45%` BG). Under uniform sampling, `temporal_only` suffers heavy background loss (`61.60%` at $\tau = 0.20$, `49.71%` at $\tau = 0.30$), and `multimodal_only` collapses on car retention at $\tau = 0.30$ (`35.45% ± 3.88%`).
- **Physics Channel Ablation (`E15`, `e15_physics_ablation_and_realistic_attacks.json`, `n = 200`, seed `0`, $\tau = 0.20$):** `R2` angular-density deviation accounts for `74.35%` phantom removal alone (`74.01%` for `all_phys`); dropping `R2` collapses removal to `0.00%`, whereas dropping $\delta_{\mathrm{cal}}$ retains `73.99%`.
- **Bootstrap Controls & Chassis Guard (`E16`, `e16_detector_ap_multiseed_controls.json`, `n = 400`, seed `0`, $\tau = 0.20$):** `ph_removed = 76.60% [74.45%, 78.81%]`, `car_kept_gate = 91.95% [90.54%, 93.15%]`, `car_kept_random_ctrl = 92.67% [91.33%, 93.75%]`, `bg_kept_gate = 92.94% [92.71%, 93.16%]`, and `car_kept_lowz_guard = 96.30% [95.52%, 96.97%]` (`+4.35 pp`, unchanged phantom removal). End-to-end OD AP remains blocked by missing `velodyne` roots (`E11`, `e11_e2e_od_multiseed_agnostic.json`).
- **Causal Persistent C3 Proxy (`E17`, `e17_causal_c3_and_class_safety.json`, `n = 400`, seed `0`, $\tau = 0.20$):** `mean_abs_branch_diff = 0.3299`, `ph_removed_full = 76.60%`, `ph_removed_physics_only = 46.86%`, `ph_removed_causal_temp_zeroed = 62.73%`, and `car_kept_causal_temp_zeroed = 95.29%`. Pedestrian and cyclist masks are absent from the cached `.npz` keys.

### 2. Detector-Level Transfer (Single-Seed Frozen PointPillars)
- At $\tau = 0.20$ (`seed 0`, `1,515`-frame evaluation), hard pre-voxelization gating lowers clean Car 3D AP@0.7 (Moderate) from `70.76%` to `59.13%` (`-11.63 pp`, exceeding the `4.19 pp` Level 0 attack cost).
- A separate `300`-frame FOV-reduced diagnostic at $\tau = 0.05$ yields `+0.42 pp` relative to its own subset baseline (`81.83%`) and is not directly comparable to the `1,515`-frame split.

### 3. Superseded Synthetic-Reference Appendix (`3,385` Frames)
- Raises PointPillars Car AP@0.5 from `0.4279` to `0.5863` (`+0.1584`, `+37.0%`) under Level 0 and `0.5848` under Level 1 (`85%` temporal / `34%` physics attribution; `0.4274` under single-frame `C3-syn`). Not used for real-sequence deployment claims.

## Repository Structure

```text
TEMPEST-JSA/
├── README.md                  # Repository overview and verified summaries
├── LICENSE                    # MIT (code/checkpoints), CC-BY-4.0 (text/figures/results)
├── CITATION.cff               # Machine-readable citation metadata
├── requirements.txt           # Python dependencies
├── .gitignore
├── MANIFEST.txt               # Complete file manifest with byte sizes
├── SHA256SUMS                 # SHA-256 integrity checksums
├── code/                      # Gate architecture, attacks, pipeline, and patched evaluators
├── configs/                   # Hyperparameters and template provenance metadata
├── checkpoints/               # 12 multi-seed gate checkpoints (62,913 params each)
├── results/                   # Verified JSON logs (including results/jsa_rev_suite/ E11, E14-E18)
├── figures/                   # Publication-ready PDF/PNG figures and graphical abstract
└── docs/                      # DATA.md, REPRODUCING.md, MODEL.md, RESULTS.md