# Verified Results Summary
## Point-Level Sequential Evaluation (`1,515` frames, `tau = 0.20`, seeds `0–2`)
- **Non-Learned 1-NN Baseline (`d_1NN >= 0.75 m`):** `45.7%` L0 phantom removed (`91.0%` car kept)
- **Multimodal Only:** `0.0% ± 0.0%` L0 removed (`100.0% ± 0.0%` car kept)
- **Temporal Only:** `30.6% ± 12.0%` L0 removed (`95.6% ± 3.3%` car kept); collapses under C3
- **Physics Only:** `69.9% ± 3.5%` L0 removed (`97.0% ± 0.9%` car kept)
- **Full Tri-Modal Gate (`tau = 0.20`):** **`75.8% ± 0.8%`** L0 removed (`+30.1 pp` vs 1-NN), **`95.6% ± 0.1%`** car kept; **`63.2% ± 0.8%`** C3 removed (`95.4% ± 0.2%` car kept)
- **Full Tri-Modal Gate (`tau = 0.30`):** **`81.1% ± 0.6%`** L0 removed (`93.1% ± 0.2%` car kept)

## End-to-End PointPillars Car 3D / BEV AP@0.7 (`tau = 0.20`)
- **Clean (No Defense):** `82.50 / 70.76 / 64.46` (3D) | `84.18` (BEV Mod.)
- **Clean + Full Gate:** `68.07 / 59.13 / 53.20` (3D) | `73.45` (BEV Mod.)
- **L0 Undefended:** `82.31 / 66.57 / 63.84` (3D) | `80.12` (BEV Mod.)
- **L0 + CARLO Ray-Casting:** `82.76 / 67.02 / 62.82` (3D) | `80.49` (BEV Mod.)
- **L0 + Full Gate:** `67.82 / 58.73 / 52.87` (3D) | `73.01` (BEV Mod.)
- **C3 + Full Gate:** `67.88 / 58.62 / 52.69` (3D) | `72.94` (BEV Mod.)
