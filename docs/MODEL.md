# TEMPEST Gate Architecture (62,913 Parameters)
- **Physics Branch (`3 -> 16 -> 32`):** Calibration residual `delta_cal`, range-conditioned angular density `R2`, co-axial free-space violation `R3`.
- **Temporal Branch (`5 -> 32 -> 32`):** 3D 1-NN residual `[dx, dy, dz, d_1NN, dI]` against SE(3) ego-motion registered scan `P_tilde_{t-1}`.
- **Multimodal Branch (`3 -> 32 -> 32`):** Camera image bounds, depth, and IMU channel.
- **Fusion & Graph Attention:** Linear `96 -> 96`, two vector-attention layers over a shared k=16 Euclidean k-NN graph, and output MLP `96 -> 64 -> 1` with sigmoid activation.
- **Training:** AdamW (`lr=1e-3`, `wd=1e-4`), class-balanced BCE with genuine vehicle protection weight `lambda_g = 34.23`, trained across seeds `0, 1, 2`.
