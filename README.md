SPARC project snapshot
Generated: 2026-10-13T02:08:04.179546

Contents:
  sparc/code/     — SPARC gate implementation (sparc.py, helpers)
  sparc/results/  — all experiment JSONs (source of every number)
  sparc/ckpts/    — trained gate checkpoints
  sparc/figs/     — figures for the paper
  sparc/logs/     — training logs
  bps/code/       — detector + voxelizer (PointPillars, VoxelNet)
  bps/ckpts/      — trained detector checkpoints
  paper/          — LaTeX source, bib, style file

EXCLUDED:
  bps/data/kitti/ — KITTI dataset (too large; not zipped)
                    download separately from KITTI official site

To reproduce:
  1. Unzip this archive
  2. Place KITTI training data at bps/data/kitti/training/
  3. Run cells in order per the paper's reproducibility section

Key checkpoints:
  sparc/ckpts/sparc_rwr_seed0.pt — production gate (44,145 params)
  bps/ckpts/pp_kitti_seed0.pth   — production detector (2.6M params)
