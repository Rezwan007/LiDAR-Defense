
"""tempest.py — All helpers, classes, and fitted constants for TEMPEST."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from pathlib import Path

# ============ Paths ============
BPS_ROOT     = Path("/content/drive/MyDrive/bps")
TEMPEST_ROOT = Path("/content/drive/MyDrive/tempest")
KITTI_ROOT   = BPS_ROOT / "data" / "kitti" / "training"
VELO_DIR     = KITTI_ROOT / "velodyne"
LABEL_DIR    = KITTI_ROOT / "label_2"
CALIB_DIR    = KITTI_ROOT / "calib"

device = torch.device('cpu')


# ============ Helpers ============
def load_velodyne(fid):
    return np.fromfile(str(VELO_DIR / f"{fid}.bin"), dtype=np.float32).reshape(-1, 4)


def parse_calib(fid):
    out = {}
    with open(CALIB_DIR / f"{fid}.txt") as f:
        for line in f:
            if ':' in line:
                k, v = line.split(':', 1)
                out[k.strip()] = np.array([float(x) for x in v.split()])
    return out


def parse_labels(fid):
    rows = []
    p = LABEL_DIR / f"{fid}.txt"
    if not p.exists(): return rows
    with open(p) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 15:
                rows.append(parts)
    return rows


def box_corners_cam(L):
    h, w, l = float(L[8]), float(L[9]), float(L[10])
    x, y, z, ry = float(L[11]), float(L[12]), float(L[13]), float(L[14])
    xc = np.array([ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2])
    yc = np.array([  0,    0,    0,    0,   -h,   -h,   -h,   -h ])
    zc = np.array([ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2])
    R = np.array([[np.cos(ry), 0, np.sin(ry)],
                  [0, 1, 0],
                  [-np.sin(ry), 0, np.cos(ry)]])
    c = R @ np.stack([xc, yc, zc], 0)
    c[0] += x; c[1] += y; c[2] += z
    return c.T


def gt_car_mask_lidar_tight(points, fid):
    cal = parse_calib(fid)
    R0 = np.eye(4); R0[:3, :3] = cal['R0_rect'].reshape(3, 3)
    Tr = np.vstack([cal['Tr_velo_to_cam'].reshape(3, 4), [0,0,0,1]])
    velo_from_cam = np.linalg.inv(R0 @ Tr)
    xyz = points[:, :3]; N = len(xyz)
    xyz_h = np.concatenate([xyz, np.ones((N, 1))], 1)
    cam_pts = (np.linalg.inv(velo_from_cam) @ xyz_h.T).T[:, :3]
    mask = np.zeros(N, dtype=bool)
    for L in parse_labels(fid):
        if L[0] != 'Car': continue
        h, w, l = float(L[8]), float(L[9]), float(L[10])
        x, y, z, ry = float(L[11]), float(L[12]), float(L[13]), float(L[14])
        q = cam_pts - np.array([x, y, z])
        R = np.array([[ np.cos(-ry), 0, np.sin(-ry)],
                      [ 0,          1, 0         ],
                      [-np.sin(-ry), 0, np.cos(-ry)]])
        qb = q @ R.T
        inside = ((np.abs(qb[:, 0]) <= l/2) &
                  (qb[:, 1] >= -h) & (qb[:, 1] <= 0) &
                  (np.abs(qb[:, 2]) <= w/2))
        mask |= inside
    return mask


def extract_car_templates(frame_ids, n=50, min_pts=50):
    templates = []
    for fid in frame_ids:
        if not (VELO_DIR / f"{fid}.bin").exists(): continue
        pts = load_velodyne(fid)
        mask = gt_car_mask_lidar_tight(pts, fid)
        if mask.sum() < min_pts: continue
        local = pts[mask].copy()
        cx, cy = local[:, 0].mean(), local[:, 1].mean()
        local[:, 0] -= cx; local[:, 1] -= cy
        templates.append(local)
        if len(templates) >= n: break
    return templates


def inject_phantom_cars(points, templates, n_clusters=2, seed=0,
                        r_min=8.0, r_max=26.0, lateral=10.0):
    rng = np.random.default_rng(seed)
    N = len(points)
    chunks = [points]
    for _ in range(n_clusters):
        t = templates[rng.integers(0, len(templates))].copy()
        r = rng.uniform(r_min, r_max)
        lat = rng.uniform(-lateral, lateral)
        t[:, 0] += r; t[:, 1] += lat
        chunks.append(t)
    injected = np.concatenate(chunks, 0)
    mask = np.zeros(len(injected), dtype=bool)
    mask[N:] = True
    return injected, mask


def compute_R1(points, calib_theta):
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = torch.sqrt(x*x + y*y + z*z).clamp(min=1e-6)
    theta = torch.asin((z / r).clamp(-1.0, 1.0))
    d = (theta.unsqueeze(1) - calib_theta.unsqueeze(0)).abs()
    delta = d.min(dim=1).values
    spacing = (calib_theta[1:] - calib_theta[:-1]).abs().mean().clamp(min=1e-6)
    return delta / spacing


def compute_R2_R3(points, scan_law, cell_deg=0.4, delta_r_min=0.5):
    dev = points.device
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = torch.sqrt(x*x + y*y + z*z).clamp(min=1e-6)
    theta = torch.asin((z / r).clamp(-1.0, 1.0))
    phi = torch.atan2(y, x)
    cell = float(np.deg2rad(cell_deg))
    phi_bin = torch.floor((phi + np.pi) / cell).long()
    theta_bin = torch.floor((theta + np.pi / 2) / cell).long()
    n_theta = int(np.pi / cell) + 2
    lin = phi_bin * n_theta + theta_bin
    _, inverse, counts = torch.unique(lin, return_inverse=True, return_counts=True)
    n_bins = int(counts.shape[0])
    max_r = torch.full((n_bins,), -1.0, device=dev)
    max_r.scatter_reduce_(0, inverse, r, reduce='amax', include_self=True)
    expected = scan_law(r)
    observed = counts[inverse].float()
    R2 = (observed - expected).abs() / expected.clamp(min=1.0)
    R3 = (max_r[inverse] - r - delta_r_min).clamp(min=0.0)
    return R2, R3


def fit_scan_law(clean_clouds, cell_deg=0.4, n_bins=20, degree=3,
                 r_min=3.0, r_max=50.0):
    all_r, all_phi, all_theta = [], [], []
    for pts in clean_clouds:
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        r = np.sqrt(x*x + y*y + z*z)
        th = np.arcsin(np.clip(z / np.clip(r, 1e-6, None), -1, 1))
        ph = np.arctan2(y, x)
        all_r.append(r); all_phi.append(ph); all_theta.append(th)
    r = np.concatenate(all_r); phi = np.concatenate(all_phi); theta = np.concatenate(all_theta)
    cell = np.deg2rad(cell_deg)
    phi_bin = np.floor((phi + np.pi) / cell).astype(np.int64)
    th_bin = np.floor((theta + np.pi/2) / cell).astype(np.int64)
    n_th = int(np.pi / cell) + 2
    lin = phi_bin * n_th + th_bin
    r_bins = np.linspace(r_min, r_max, n_bins + 1)
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    r_idx = np.digitize(r, r_bins) - 1
    mean_count = np.zeros(n_bins); n_pts = np.zeros(n_bins)
    for i in range(n_bins):
        sel = (r_idx == i)
        if sel.sum() == 0: continue
        n_pts[i] = sel.sum()
        mean_count[i] = sel.sum() / max(np.unique(lin[sel]).size, 1)
    valid = n_pts > 100
    log_r = np.log(r_centers[valid])
    log_E = np.log(mean_count[valid] + 1e-6)
    return np.polyfit(log_r, log_E, degree)


def ego_motion_compensation(P_prev, T_prev_from_t):
    xyz = P_prev[:, :3]; N = len(xyz)
    xyz_h = np.concatenate([xyz, np.ones((N, 1))], 1)
    return (T_prev_from_t @ xyz_h.T).T[:, :3]


def nearest_neighbor_residual(P_t, P_warped):
    tree = cKDTree(P_warped[:, :3])
    dist, idx = tree.query(P_t[:, :3], k=1)
    return dist.astype(np.float32), idx.astype(np.int64)


def camera_lidar_projection(P, calib):
    R0 = np.eye(4); R0[:3, :3] = calib['R0_rect'].reshape(3, 3)
    Tr = np.vstack([calib['Tr_velo_to_cam'].reshape(3, 4), [0, 0, 0, 1]])
    P2 = calib['P2'].reshape(3, 4)
    cam_from_velo = R0 @ Tr
    xyz = P[:, :3]; N = len(xyz)
    xyz_h = np.concatenate([xyz, np.ones((N, 1))], 1)
    cam = (cam_from_velo @ xyz_h.T).T[:, :3]
    cam_h = np.concatenate([cam, np.ones((N, 1))], 1)
    img = (P2 @ cam_h.T).T[:, :3]
    img = img / np.clip(img[:, 2:3], 1e-6, None)
    return img[:, :2], cam[:, 2]


def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False)
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


def kdtree_knn(xyz, k=16):
    xyz_np = xyz.cpu().numpy() if torch.is_tensor(xyz) else xyz
    tree = cKDTree(xyz_np)
    _, idx = tree.query(xyz_np, k=k + 1)
    out = idx[:, 1:].astype(np.int64)
    out = np.clip(out, 0, len(xyz_np) - 1)
    dev = xyz.device if torch.is_tensor(xyz) else 'cpu'
    return torch.from_numpy(out).long().to(dev)


# ============ Classes ============
class ScanLawCells(nn.Module):
    def __init__(self, coeffs, r_min=3.0, r_max=50.0):
        super().__init__()
        self.register_buffer('coeffs', torch.as_tensor(coeffs, dtype=torch.float32))
        self.r_min = r_min; self.r_max = r_max
    def forward(self, r):
        c = self.coeffs.to(r.device)
        log_r = torch.log(r.clamp(self.r_min, self.r_max))
        out = torch.zeros_like(log_r)
        for k in c:
            out = out * log_r + k
        return torch.exp(out)


class RayBlock(nn.Module):
    def __init__(self, d_out=32):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv1d(6, 16, 1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, d_out, 1), nn.BatchNorm1d(d_out), nn.ReLU())
    def forward(self, points, calib_theta, scan_law):
        R1 = compute_R1(points, calib_theta)
        R2, R3 = compute_R2_R3(points, scan_law)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        r = torch.sqrt(x*x + y*y + z*z).clamp(min=1e-6)
        theta = torch.asin((z / r).clamp(-1.0, 1.0))
        phi = torch.atan2(y, x)
        raw = torch.stack([R1.clamp(0, 3), R2, R3, torch.log(r), phi, theta], dim=-1)
        return self.embed(raw.unsqueeze(0).transpose(1, 2)).squeeze(0).transpose(0, 1)


class TemporalBlock(nn.Module):
    def __init__(self, d_out=32):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv1d(8, 32, 1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, d_out, 1), nn.BatchNorm1d(d_out), nn.ReLU())
    def forward(self, points, points_prev_warped):
        pts_np = _to_numpy(points); prev_np = _to_numpy(points_prev_warped)
        dev = points.device if torch.is_tensor(points) else torch.device('cpu')
        dist, idx = nearest_neighbor_residual(pts_np, prev_np)
        dist_t = torch.from_numpy(dist).float().to(dev).unsqueeze(-1)
        idx_t = torch.from_numpy(idx).long().to(dev)
        pts_t = torch.from_numpy(pts_np).float().to(dev)
        prev_t = torch.from_numpy(prev_np).float().to(dev)
        delta_p = pts_t[:, :3] - prev_t[idx_t, :3]
        delta_I = pts_t[:, 3:4] - prev_t[idx_t, 3:4]
        pad = torch.zeros(pts_t.shape[0], 3, device=dev)
        feat = torch.cat([delta_p, delta_I, dist_t, pad], dim=-1)
        a = self.embed(feat.unsqueeze(0).transpose(1, 2)).squeeze(0).transpose(0, 1)
        return a, dist_t.squeeze(-1)


class MultimodalBlock(nn.Module):
    def __init__(self, d_out=32, img_w=1242, img_h=375):
        super().__init__()
        self.img_w = img_w; self.img_h = img_h
        self.embed = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, d_out), nn.ReLU())
    def forward(self, points, img_uv, depth, imu_vel):
        pts_t = points if torch.is_tensor(points) else torch.from_numpy(_to_numpy(points)).float()
        dev = pts_t.device; N = pts_t.shape[0]
        img_uv = img_uv if torch.is_tensor(img_uv) else torch.from_numpy(_to_numpy(img_uv)).float()
        img_uv = img_uv.to(dev)
        depth = depth if torch.is_tensor(depth) else torch.from_numpy(_to_numpy(depth)).float()
        depth = depth.to(dev)
        imu_vel = imu_vel if torch.is_tensor(imu_vel) else torch.tensor([float(imu_vel)], device=dev)
        imu_vel = imu_vel.to(dev)
        in_bounds = ((img_uv[:, 0] >= 0) & (img_uv[:, 0] < self.img_w) &
                     (img_uv[:, 1] >= 0) & (img_uv[:, 1] < self.img_h)).float()
        depth_feat = depth.clamp(0, 100) / 100.0
        imu_feat = imu_vel.expand(N) if imu_vel.numel() == 1 else imu_vel[:N]
        feat = torch.zeros(N, 16, device=dev)
        feat[:, 0] = in_bounds
        feat[:, 1] = depth_feat
        feat[:, 2] = imu_feat
        return self.embed(feat)


class FusionLayer(nn.Module):
    def __init__(self, d=96):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d))
        self.q_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.scale = d ** 0.5
    def forward(self, h, xyz, knn_idx):
        nbr_xyz = xyz[knn_idx]
        d_p = nbr_xyz - xyz.unsqueeze(1)
        d_r = d_p.norm(dim=-1, keepdim=True)
        edge = torch.cat([d_p, d_r], dim=-1)
        edge_emb = self.edge_mlp(edge)
        q = self.q_proj(h)
        scores = (q.unsqueeze(1) * edge_emb).sum(-1) / self.scale
        attn = F.softmax(scores, dim=-1)
        out = (attn.unsqueeze(-1) * edge_emb).sum(1)
        out = self.out_proj(out)
        return self.norm(out + q)


class FusionGate(nn.Module):
    def __init__(self, d_phys=32, d_temp=32, d_mm=32, d_fuse=96, k_nn=16):
        super().__init__()
        self.ray = RayBlock(d_out=d_phys)
        self.temp = TemporalBlock(d_out=d_temp)
        self.mm = MultimodalBlock(d_out=d_mm)
        self.k_nn = k_nn
        self.fuse_proj = nn.Linear(d_phys + d_temp + d_mm, d_fuse)
        self.attn1 = FusionLayer(d_fuse)
        self.attn2 = FusionLayer(d_fuse)
        self.out = nn.Sequential(nn.Linear(d_fuse, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, points, calib_theta, scan_law,
                points_prev_warped=None, img_uv=None, depth=None, imu_vel=None):
        pts_t = points if torch.is_tensor(points) else torch.from_numpy(_to_numpy(points)).float()
        dev = pts_t.device
        a_phys = self.ray(pts_t, calib_theta, scan_law)
        if points_prev_warped is not None:
            a_temp, _ = self.temp(pts_t, points_prev_warped)
        else:
            a_temp = torch.zeros_like(a_phys)
        if img_uv is not None:
            a_mm = self.mm(pts_t, img_uv, depth, imu_vel)
        else:
            a_mm = torch.zeros_like(a_phys)
        feat = torch.cat([a_phys, a_temp, a_mm], dim=-1)
        h = self.fuse_proj(feat)
        knn = kdtree_knn(pts_t[:, :3].cpu(), k=self.k_nn).to(dev)
        h = self.attn1(h, pts_t[:, :3], knn)
        h = self.attn2(h, pts_t[:, :3], knn)
        return torch.sigmoid(self.out(h).squeeze(-1))


class AblatableGate(FusionGate):
    def forward(self, points, calib_theta, scan_law,
                points_prev_warped=None, img_uv=None, depth=None, imu_vel=None,
                use_physics=True, use_temporal=True, use_mm=True):
        pts_t = points if torch.is_tensor(points) else torch.from_numpy(_to_numpy(points)).float()
        dev = pts_t.device
        if use_physics:
            a_phys = self.ray(pts_t, calib_theta, scan_law)
        else:
            a_phys = torch.zeros(pts_t.shape[0], 32, device=dev)
        if use_temporal and points_prev_warped is not None:
            a_temp, _ = self.temp(pts_t, points_prev_warped)
        else:
            a_temp = torch.zeros_like(a_phys)
        if use_mm and img_uv is not None:
            a_mm = self.mm(pts_t, img_uv, depth, imu_vel)
        else:
            a_mm = torch.zeros_like(a_phys)
        feat = torch.cat([a_phys, a_temp, a_mm], dim=-1)
        h = self.fuse_proj(feat)
        knn = kdtree_knn(pts_t[:, :3].cpu(), k=self.k_nn).to(dev)
        h = self.attn1(h, pts_t[:, :3], knn)
        h = self.attn2(h, pts_t[:, :3], knn)
        return torch.sigmoid(self.out(h).squeeze(-1))
