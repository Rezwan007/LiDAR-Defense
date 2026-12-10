"""tempest.py — multi-channel per-point consistency gate."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Sequential(nn.Conv1d(3,16,1), nn.ReLU(), nn.Conv1d(16,32,1), nn.ReLU())
    def forward(self, x):
        return self.emb(x)

class TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Sequential(nn.Conv1d(5,32,1), nn.ReLU(), nn.Conv1d(32,32,1), nn.ReLU())
    def forward(self, x):
        return self.emb(x)

class MultimodalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(3,32), nn.ReLU(), nn.Linear(32,32), nn.ReLU())
    def forward(self, x):
        return self.emb(x).transpose(1,2)

class GraphAttnLayer(nn.Module):
    def __init__(self, dim=96, k=16):
        super().__init__()
        self.k = k
        self.edge_mlp = nn.Sequential(nn.Linear(4,32), nn.ReLU(), nn.Linear(32,dim))
        self.q = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
    def _knn(self, xyz):
        from scipy.spatial import cKDTree
        B, N, _ = xyz.shape
        k = min(self.k, N-1)
        xyz_np = xyz.detach().cpu().numpy()
        out = np.empty((B,N,k), dtype=np.int64)
        for b in range(B):
            _, idx_b = cKDTree(xyz_np[b]).query(xyz_np[b], k=k+1)
            out[b] = idx_b[:, 1:]
        return torch.from_numpy(out).to(xyz.device)
    def forward(self, x, xyz):
        B, D, N = x.shape
        k = min(self.k, N-1)
        idx = self._knn(xyz)
        idx_flat = idx.reshape(B, N*k)
        x_t = x.transpose(1,2)
        neigh_xyz = torch.gather(xyz, 1, idx_flat.unsqueeze(-1).expand(-1,-1,3)).reshape(B,N,k,3)
        delta = neigh_xyz - xyz.unsqueeze(2)
        dist = delta.norm(dim=-1, keepdim=True)
        edge_emb = self.edge_mlp(torch.cat([delta, dist], -1))
        q = self.q(x_t)
        attn = F.softmax((q.unsqueeze(2)*edge_emb).sum(-1), dim=-1)
        neigh_x = torch.gather(x_t, 1, idx_flat.unsqueeze(-1).expand(-1,-1,D)).reshape(B,N,k,D)
        msg = (attn.unsqueeze(-1) * neigh_x).sum(2)
        return self.norm(x_t + self.out(msg)).transpose(1,2)


class TempestGate(nn.Module):
    def __init__(self, k=16):
        super().__init__()
        self.phys = PhysicsBranch()
        self.temp = TemporalBranch()
        self.mm   = MultimodalBranch()
        self.fuse = nn.Linear(96, 96)
        self.g1   = GraphAttnLayer(96, k)
        self.g2   = GraphAttnLayer(96, k)
        self.head = nn.Sequential(nn.Linear(96,64), nn.ReLU(), nn.Linear(64,1))
    def forward(self, phys, temp, mm, xyz):
        p = self.phys(phys); t = self.temp(temp); m = self.mm(mm)
        f = torch.cat([p,t,m], dim=1)
        f = self.fuse(f.transpose(1,2)).transpose(1,2)
        f = self.g1(f, xyz)
        f = self.g2(f, xyz)
        return torch.sigmoid(self.head(f.transpose(1,2)).squeeze(-1))


def compute_physics_features(pc, laser_rows_deg, calib_tr, density_stats):
    xyz = pc[:, :3]
    r = np.linalg.norm(xyz, axis=1)
    el = np.degrees(np.arcsin(xyz[:, 2] / np.maximum(r, 1e-6)))
    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    if len(laser_rows_deg) > 1:
        diffs = np.abs(el[:, None] - laser_rows_deg[None, :])
        delta_cal = diffs.min(axis=1) / np.mean(np.diff(np.sort(laser_rows_deg)))
    else:
        delta_cal = np.zeros_like(el)
    az_bin = (az / 0.4).astype(np.int64)
    el_bin = (el / 0.4).astype(np.int64)
    keys = az_bin * 10000 + el_bin
    from collections import Counter
    cnt = Counter(keys.tolist())
    n_local = np.array([cnt[k] for k in keys], dtype=np.float32)
    expected = np.full_like(n_local, n_local.mean())
    scale    = np.full_like(n_local, n_local.std() + 1e-6)
    R2 = (n_local - expected) / (scale + 1e-6)
    max_r = {}
    for k, ri in zip(keys.tolist(), r.tolist()):
        if k not in max_r or ri > max_r[k]: max_r[k] = ri
    r_max = np.array([max_r[k] for k in keys], dtype=np.float32)
    R3 = np.maximum(0.0, r_max - r - 0.5)
    return np.stack([delta_cal, R2, R3], axis=0).astype(np.float32)


def compute_temporal_features(cur_pc, prev_warped):
    from scipy.spatial import cKDTree
    d, idx = cKDTree(prev_warped[:, :3]).query(cur_pc[:, :3], k=1)
    dp = cur_pc[:, :3] - prev_warped[idx, :3]
    if cur_pc.shape[1] >= 4 and prev_warped.shape[1] >= 4:
        dI = cur_pc[:, 3] - prev_warped[idx, 3]
    else:
        dI = np.zeros(len(cur_pc), dtype=np.float32)
    return np.stack([dp[:,0], dp[:,1], dp[:,2], d, dI], axis=0).astype(np.float32)


def compute_multimodal_features(pc, P2, tr_velo_to_cam):
    xyz_h = np.hstack([pc[:, :3], np.ones((len(pc),1))])
    cam = (tr_velo_to_cam @ xyz_h.T).T
    img = (P2 @ cam.T).T
    in_front = cam[:, 2] > 0
    uvw = img[:, :2] / np.maximum(img[:, 2:3], 1e-6)
    in_bounds = ((uvw[:,0]>=0)&(uvw[:,0]<1242)&(uvw[:,1]>=0)&(uvw[:,1]<375)&in_front).astype(np.float32)
    depth = cam[:, 2].astype(np.float32)
    imu   = np.zeros_like(depth)
    return np.stack([in_bounds, depth, imu], axis=-1).astype(np.float32)
