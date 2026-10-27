# SPARK - Signal Attribution in Multi-Channel LiDAR Spoofing Defense

Official code, checkpoints, result artifacts, and manuscript sources for:

> **Signal Attribution in Multi-Channel LiDAR Spoofing Defense:
> Temporal Dominance and a Collapse Boundary**
> Hasan E Rezwan, Kong Weiqiang, Masahiko Watanabe, Shin Sakamoto,
> Muhammad Khalid, Muhammad Farhat Ullah
> *Computers & Security* (Elsevier), under review.

This repository accompanies the paper and contains every artifact needed
to reproduce every number in the manuscript. No new experiments are
required to verify any claim.

## What this paper is -- and is not

A **mechanism characterization**, not a defense claim. It asks: for a
fusion of three per-point consistency channels, how much of the defense's
effectiveness is attributable to each channel, and under what condition
does the fusion collapse?

- Temporal consistency carries **85%** of the gain; physics **34%**;
  multimodal marginal.
- The temporal branch learns a **per-point 1-NN distance check** against
  the previous frame (disclosed in Section 4.3).
- The fusion **collapses exactly to zero** under the C3 attacker (phantom
  in the previous frame). This collapse is **predicted** by the mechanism.
- Both properties are **IoU-invariant** (verified at IoU = 0.5 and 0.7).

## Results at a glance

| Attack | @0.5 baseline | @0.5 defended | @0.5 delta | @0.7 delta |
|---|---|---|---|---|
| L0 (transplant)   | 0.4279 | 0.5863 | **+0.1584** | **+0.0322** |
| L1 (re-projected) | 0.4284 | 0.5848 | **+0.1564** | **+0.0285** |
| C3 (coherent)     | 0.4280 | 0.4274 | **-0.0006** | **0.0000** |

Bootstrap 95% CIs exclude zero for the L0/L1 gains at both IoU thresholds;
the C3 collapse CI is exactly a point. Full statistical table in Section 5.3
and Table 1 Panel C.

## Repository layout

```
manuscript/   LaTeX sources
code/         tempest.py, bps_lib.py, attacks.py
ckpts/        Gate + detector checkpoints
results/      Every JSON + per-frame detections
figs/         All figure PDFs
```

NOTE: these manuscript source files were not available at release time: main.tex, SPARK_cvmbib.bib, highlights.tex, cover_letter.tex, title_page.tex. All other artifacts are complete.

## Dataset

All experiments use **KITTI**, not redistributed here. Download from the
official KITTI Vision Benchmark Suite and place at `<root>/data/kitti/training`.

- Train (detector): 000000-003711 (3,712 frames)
- Train (gate): 500 sampled from the same split
- Validation: 003712-007480 (3,385 frames with >=1 Car label)

## Environment

- Python 3 + PyTorch (CPU for gate + PointPillars; single GPU for VoxelNet)
- No CUDA extensions; pure PyTorch
- Gate: 76,625 parameters, runs on CPU
- PointPillars: 2,632,555 parameters
- VoxelNet-style: 2,798,347 parameters

## Reproducing the results

Every row in every table maps to one JSON in `results/` and one checkpoint
in `ckpts/`. See `MANIFEST.txt` for the mapping.

## Manuscript build

```bash
cd manuscript
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Requires the `cas-dc` class from the Elsevier CAS Bundle (not included --
download separately from the journal's Guide for Authors).

## License

Code: MIT. Manuscript, figures, text: CC BY 4.0. See LICENSE.

## Integrity

SHA-256 checksums for every file are in SHA256SUMS. Verify:

```bash
sha256sum -c SHA256SUMS
```
