
"""sparc.py — SPARC gate. Single file, no internal imports."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class SPARCConfig:
    k_nn: int = 16
    knn_chunk: int = 4096
    d_ray: int = 32
    cell_deg: float = 0.4
    delta_r_min: float = 0.5
    d_set: int = 64
    n_attn_blocks: int = 2
    d_fusion_hidden: int = 128
    tau_low: float = 0.3
    tau_high: float = 0.7
    lambda_con: float = 0.5
    lambda_phys: float = 0.3
    lambda_hinge: float = 0.2
    r_min: float = 3.0
    r_max: float = 50.0


class ScanLaw(nn.Module):
    def __init__(self, coeffs, r_min=3.0, r_max=50.0):
        super().__init__()
        self.register_buffer('coeffs',
                             torch.as_tensor(coeffs, dtype=torch.float32))
        self.r_min = r_min
        self.r_max = r_max

    def forward(self, r):
        coeffs = self.coeffs.to(r.device)
        r_clip = r.clamp(self.r_min, self.r_max)
        log_r = torch.log(r_clip)
        log_D = torch.zeros_like(log_r)
        for c in coeffs:
            log_D = log_D * log_r + c
        return torch.exp(log_D)


def fit_scan_law(clean_clouds, n_bins=20, degree=3, r_min=3.0, r_max=50.0):
    all_r = [np.linalg.norm(p[:, :3], axis=1) for p in clean_clouds]
    r = np.concatenate(all_r)
    edges = np.linspace(r_min, r_max, n_bins + 1)
    counts, _ = np.histogram(r, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dr = edges[1] - edges[0]
    density = counts / (dr * centers ** 2 + 1e-8)
    valid = counts > 100
    if valid.sum() < degree + 1:
        coeffs = np.zeros(degree + 1)
        if degree >= 2:
            coeffs[-3] = -2.0
        return ScanLaw(coeffs, r_min, r_max)
    log_r = np.log(centers[valid])
    log_D = np.log(density[valid] + 1e-12)
    coeffs = np.polyfit(log_r, log_D, degree)
    return ScanLaw(coeffs, r_min, r_max)


def compute_R1(points, calib_theta):
    calib_theta = calib_theta.to(points.device)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = torch.sqrt(x * x + y * y + z * z).clamp(min=1e-6)
    theta = torch.asin((z / r).clamp(-1.0, 1.0))
    d = (theta.unsqueeze(1) - calib_theta.unsqueeze(0)).abs()
    delta = d.min(dim=1).values
    spacing = (calib_theta[1:] - calib_theta[:-1]).abs().mean().clamp(min=1e-6)
    return delta / spacing


def compute_R2_R3(points, scan_law, cell_deg=0.4, delta_r_min=0.5):
    device = points.device
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = torch.sqrt(x * x + y * y + z * z).clamp(min=1e-6)
    theta = torch.asin((z / r).clamp(-1.0, 1.0))
    phi = torch.atan2(y, x)
    cell = float(np.deg2rad(cell_deg))
    phi_bin = torch.floor((phi + np.pi) / cell).long()
    theta_bin = torch.floor((theta + np.pi / 2) / cell).long()
    n_theta = int(np.pi / cell) + 2
    lin_bin = phi_bin * n_theta + theta_bin
    _, inverse, counts = torch.unique(lin_bin, return_inverse=True,
                                      return_counts=True)
    n_bins = int(counts.shape[0])
    max_r_per_bin = torch.full((n_bins,), -1.0, device=device)
    max_r_per_bin.scatter_reduce_(0, inverse, r, reduce='amax',
                                  include_self=True)
    expected = scan_law(r)
    observed = counts[inverse].float()
    R2 = (observed - expected).abs() / expected.clamp(min=1.0)
    max_r_in_bin = max_r_per_bin[inverse]
    R3 = (max_r_in_bin - r - delta_r_min).clamp(min=0.0)
    return R2, R3


class RAYBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Sequential(
            nn.Conv1d(6, 16, 1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, cfg.d_ray, 1), nn.BatchNorm1d(cfg.d_ray), nn.ReLU(),
        )

    def forward(self, points, calib_theta, scan_law):
        R1 = compute_R1(points, calib_theta)
        R2, R3 = compute_R2_R3(points, scan_law, self.cfg.cell_deg,
                               self.cfg.delta_r_min)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        r = torch.sqrt(x * x + y * y + z * z).clamp(min=1e-6)
        theta = torch.asin((z / r).clamp(-1.0, 1.0))
        phi = torch.atan2(y, x)
        raw = torch.stack([R1, R2, R3, torch.log(r), phi, theta], dim=-1)
        a = self.embed(raw.unsqueeze(0).transpose(1, 2))
        a = a.squeeze(0).transpose(0, 1)
        a_raw = (R1.clamp(0, 3) / 3.0
                 + R2.clamp(0, 1.0)
                 + R3.clamp(0, 2.0) / 2.0) / 3.0
        return a, a_raw


def chunked_knn(xyz, k=16, chunk=4096):
    N = xyz.shape[0]
    k = min(k, N - 1)
    out = torch.empty(N, k, dtype=torch.long, device=xyz.device)
    arange = torch.arange(N, device=xyz.device)
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        d = torch.cdist(xyz[i:j], xyz)
        local = torch.arange(j - i, device=xyz.device)
        d[local, arange[i:j]] = float('inf')
        out[i:j] = d.topk(k, dim=1, largest=False).indices
    return out


class SetLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(5, d_out), nn.ReLU(), nn.Linear(d_out, d_out))
        self.q_proj = nn.Linear(d_in, d_out)
        self.out_proj = nn.Linear(d_out, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.scale = d_out ** 0.5

    def forward(self, h, points, knn_idx):
        xyz = points[:, :3]
        I = points[:, 3:4]
        nbr_xyz = xyz[knn_idx]
        d_p = nbr_xyz - xyz.unsqueeze(1)
        nbr_I = I[knn_idx]
        d_I = nbr_I - I.unsqueeze(1)
        d_r = d_p.norm(dim=-1, keepdim=True)
        edge = torch.cat([d_p, d_I, d_r], dim=-1)
        edge_emb = self.edge_mlp(edge)
        q = self.q_proj(h)
        scores = (q.unsqueeze(1) * edge_emb).sum(-1) / self.scale
        attn = F.softmax(scores, dim=-1)
        out = (attn.unsqueeze(-1) * edge_emb).sum(1)
        out = self.out_proj(out)
        return self.norm(out + q)


class SetBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.k_nn
        self.chunk = cfg.knn_chunk
        layers = []
        d_in = 4
        for _ in range(cfg.n_attn_blocks):
            layers.append(SetLayer(d_in, cfg.d_set))
            d_in = cfg.d_set
        self.layers = nn.ModuleList(layers)

    def forward(self, points, knn_idx=None):
        if knn_idx is None:
            knn_idx = chunked_knn(points[:, :3], self.k, self.chunk)
        h = points
        for layer in self.layers:
            h = layer(h, points, knn_idx)
        return h


class SPARCGate(nn.Module):
    def __init__(self, cfg, calib_theta, scan_law):
        super().__init__()
        self.cfg = cfg
        self.register_buffer('calib_theta', calib_theta.float())
        self.scan_law = scan_law
        self.ray = RAYBlock(cfg)
        self.set = SetBlock(cfg)
        d_in = 4 + cfg.d_ray + cfg.d_set
        self.fusion = nn.Sequential(
            nn.Linear(d_in, cfg.d_fusion_hidden), nn.ReLU(),
            nn.Linear(cfg.d_fusion_hidden, cfg.d_fusion_hidden // 2), nn.ReLU(),
            nn.Linear(cfg.d_fusion_hidden // 2, 1),
        )

    def forward(self, points, knn_idx=None):
        a, a_raw = self.ray(points, self.calib_theta, self.scan_law)
        s = self.set(points, knn_idx)
        feat = torch.cat([points, a, s], dim=-1)
        w = torch.sigmoid(self.fusion(feat).squeeze(-1))
        return w, a_raw


def sparc_losses(w, a_raw, spoofed_mask, gt_car_mask, clean_mask, L_det, cfg):
    zero = torch.tensor(0.0, device=w.device)
    hinge_spoof = w[spoofed_mask].mean() if spoofed_mask.any() else zero
    hinge_clean = (1 - w[clean_mask]).mean() if clean_mask.any() else zero
    L_hinge = hinge_spoof + hinge_clean
    L_con = (1 - w[gt_car_mask]).mean() if gt_car_mask.any() else zero
    high = w * F.relu(a_raw - cfg.tau_high)
    low = (1 - w) * F.relu(cfg.tau_low - a_raw)
    L_phys = (high + low).mean()
    total = (L_det
             + cfg.lambda_con * L_con
             + cfg.lambda_phys * L_phys
             + cfg.lambda_hinge * L_hinge)
    log = {
        'L_det': float(L_det) if not torch.is_tensor(L_det) else L_det.item(),
        'L_con': float(L_con), 'L_phys': float(L_phys),
        'L_hinge': float(L_hinge),
        'w_mean': float(w.mean()), 'w_std': float(w.std()),
    }
    return total, log


def _auc(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    desc = np.argsort(-y_score)
    y_sorted = y_true[desc]
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    tpr = tp / n_pos
    fpr = fp / n_neg
    if hasattr(np, 'trapezoid'):
        return float(np.trapezoid(tpr, fpr))
    return float(np.trapz(tpr, fpr))


def _norm(s):
    s = np.asarray(s).astype(float)
    return (s - s.min()) / (s.max() - s.min() + 1e-8)


def v1_separability_probe(points, phantom_mask, gt_car_mask,
                          calib_theta, scan_law, cfg):
    with torch.no_grad():
        R1 = compute_R1(points, calib_theta)
        R2, R3 = compute_R2_R3(points, scan_law, cfg.cell_deg, cfg.delta_r_min)
    pos = phantom_mask.cpu().numpy().astype(bool)
    neg = gt_car_mask.cpu().numpy().astype(bool)
    valid = pos | neg
    y = pos[valid].astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return {'error': 'one class missing in probe'}
    r1 = R1[valid].cpu().numpy()
    r2 = R2[valid].cpu().numpy()
    r3 = R3[valid].cpu().numpy()
    joint = (_norm(r1) + _norm(r2) + _norm(r3)) / 3.0
    return {'R1': _auc(y, r1), 'R2': _auc(y, r2),
            'R3': _auc(y, r3), 'joint': _auc(y, joint)}
