"""pipeline.py — preprocess helpers for the SPARK rebuild."""
import json, time
import numpy as np
import torch
import sys
from pathlib import Path
from scipy.spatial import cKDTree

DRIVE     = Path("/content/drive/MyDrive/JSA_resubmission")
DATA      = DRIVE / "data" / "kitti_tracking" / "extracted" / "training"
OUT       = DRIVE / "old_artifacts"
CODE      = DRIVE / "code"
CKPT      = DRIVE / "checkpoints"
RESULTS   = DRIVE / "results"
CACHE     = Path("/content/cache")
VELO_DIR  = DATA / "velodyne"
POSE_DIR  = DATA / "poses"
CALIB_DIR = DATA / "calib"
LABEL_DIR = DATA / "label_02"
sys.path.insert(0, str(CODE))
N_MAX = 15000

def load_poses(seq):
    a = np.loadtxt(POSE_DIR / f"{seq}.txt").reshape(-1, 3, 4)
    o = np.tile(np.eye(4), (a.shape[0], 1, 1)); o[:, :3, :4] = a; return o

def load_velo(seq, idx):
    return np.fromfile(VELO_DIR / seq / f"{idx:06d}.bin", dtype=np.float32).reshape(-1, 4)

def warp_prev_full(prev_pts, pose_cur, pose_prev, calib_tr):
    T_rel = np.linalg.inv(pose_cur) @ pose_prev
    M = np.linalg.inv(calib_tr) @ T_rel @ calib_tr
    xyz_w = (M[:3, :3] @ prev_pts[:, :3].T).T + M[:3, 3]
    return np.hstack([xyz_w, prev_pts[:, 3:4]]) if prev_pts.shape[1] >= 4 else xyz_w

def parse_car_boxes(seq, frame, min_depth=1.0):
    import attacks
    out = []
    for ln in (LABEL_DIR / f"{seq}.txt").read_text().splitlines():
        p = ln.split()
        if len(p) < 17 or p[2] != "Car" or int(p[0]) != frame: continue
        try:
            cx, cy, cz = float(p[13]), float(p[14]), float(p[15])
            h, w, l = float(p[10]), float(p[11]), float(p[12])
            ry = float(p[16])
        except ValueError: continue
        if not attacks.box_in_front_of_ego(cx, cy, cz, h, w, l, ry, min_depth=min_depth): continue
        out.append((cx, cy, cz, h, w, l, ry))
    return out

def car_mask_from_boxes(pc_cam, boxes):
    import attacks
    mask = np.zeros(len(pc_cam), dtype=bool)
    for box in boxes: mask |= attacks.points_in_box_cam(pc_cam, *box)
    return mask

def downsample_keep_phantom(n_total, ph, car, N_max, rng):
    if n_total <= N_max: return np.arange(n_total)
    ph_idx = np.where(ph)[0]; car_idx = np.where(car)[0]; bg_idx = np.where(~(ph|car))[0]
    n_car = min(len(car_idx), 3000)
    n_bg  = max(0, N_max - len(ph_idx) - n_car)
    sel_c = rng.choice(car_idx, size=n_car, replace=False) if n_car else np.array([], dtype=int)
    sel_b = rng.choice(bg_idx, size=min(n_bg, len(bg_idx)), replace=False) if n_bg else np.array([], dtype=int)
    return np.concatenate([ph_idx, sel_c, sel_b])

def preprocess_pair_L0(seq, t, laser_rows, templates, seed_offset=0):
    import attacks, tempest
    cf = CALIB_DIR / f"{seq}.txt"
    calib_tr = attacks.load_calib_tr(cf); P2 = attacks.load_P2(cf)
    P = load_poses(seq); cur = load_velo(seq, t); prev = load_velo(seq, t - 1)
    wp = warp_prev_full(prev, P[t], P[t - 1], calib_tr)
    rng = np.random.default_rng(int(seq)*100000 + t + seed_offset)
    cur_att = cur.copy(); ph_idx = []
    for _ in range(2):
        tmpl = templates[int(rng.integers(0, len(templates)))]
        yaw = rng.uniform(-np.pi, np.pi); prev_n = len(cur_att)
        cur_att, n_ph = attacks.inject_L0_wide(cur_att, tmpl, yaw, rng)
        ph_idx.extend(range(prev_n, prev_n + n_ph))
    ph_mask = np.zeros(len(cur_att), dtype=bool); ph_mask[ph_idx] = True
    pc_cam = (calib_tr[:3, :3] @ cur_att[:, :3].T).T + calib_tr[:3, 3]
    car_mask = car_mask_from_boxes(pc_cam, parse_car_boxes(seq, t)) & ~ph_mask
    keep = downsample_keep_phantom(len(cur_att), ph_mask, car_mask, N_MAX, rng)
    cd, pds, cds = cur_att[keep], ph_mask[keep], car_mask[keep]
    phys = tempest.compute_physics_features(cd, laser_rows, calib_tr, None)
    tmp  = tempest.compute_temporal_features(cd, wp)
    mm   = tempest.compute_multimodal_features(cd, P2, calib_tr)
    return {"phys": phys.astype(np.float16), "temp": tmp.astype(np.float16),
            "mm": mm.astype(np.float16), "xyz": cd[:, :3].astype(np.float32),
            "ph_mask": pds, "car_mask": cds, "bg_mask": ~(pds|cds)}

def forward_ablate(gate, d, ablation):
    phys, temp, mm = d["phys"], d["temp"], d["mm"]
    if ablation == "temporal_only":   phys = torch.zeros_like(phys); mm = torch.zeros_like(mm)
    elif ablation == "physics_only":  temp = torch.zeros_like(temp); mm = torch.zeros_like(mm)
    elif ablation == "multimodal_only": phys = torch.zeros_like(phys); temp = torch.zeros_like(temp)
    return gate(phys.unsqueeze(0), temp.unsqueeze(0), mm.unsqueeze(0),
                d["xyz"].unsqueeze(0)).squeeze(0)

def eval_at_tau(gate, data, tau, ablation):
    gate.eval()
    m = {"ph_removed": 0.0, "car_kept": 0.0, "bg_kept": 0.0, "n": 0}
    with torch.no_grad():
        for d in data:
            kept = (forward_ablate(gate, d, ablation) >= tau)
            if d["ph"].sum():  m["ph_removed"] += (d["ph"] & ~kept).sum().item() / d["ph"].sum().item()
            if d["car"].sum(): m["car_kept"]  += (d["car"] & kept).sum().item() / d["car"].sum().item()
            if d["bg"].sum():  m["bg_kept"]   += (d["bg"] & kept).sum().item() / d["bg"].sum().item()
            m["n"] += 1
    n = m["n"]
    return {k: m[k]/n if k in ["ph_removed","car_kept","bg_kept"] else n for k in m}


def preprocess_pair_C3(seq, t, laser_rows, templates):
    """World-coherent C3: phantom at fixed world position in both frames.
    Cur-frame phantom is bit-identical to L0 phantom; only prev differs."""
    import attacks, tempest
    cf = CALIB_DIR / f"{seq}.txt"
    calib_tr = attacks.load_calib_tr(cf); P2 = attacks.load_P2(cf)
    P = load_poses(seq); cur = load_velo(seq, t); prev = load_velo(seq, t - 1)
    rng = np.random.default_rng(int(seq)*100000 + t)
    cur_aug, prev_aug = cur.copy(), prev.copy()
    ph_idx = []
    for _ in range(2):
        tmpl = templates[int(rng.integers(0, len(templates)))]
        r_l  = rng.uniform(8.0, 45.0); lat = rng.uniform(-10.0, 10.0)
        yaw  = rng.uniform(-np.pi, np.pi)
        near = cur[(np.abs(cur[:,0]-r_l)<3) & (np.abs(cur[:,1]-lat)<3)]
        gz_l = float(np.percentile(near[:, 2], 5)) if len(near) > 10 else -1.7
        tmpl_lidar = attacks._place_template(tmpl, gz_l) @ attacks._rot_z(yaw).T
        tmpl_lidar[:, 0] += r_l; tmpl_lidar[:, 1] += lat
        tmpl_h = np.hstack([tmpl_lidar, np.ones((len(tmpl_lidar), 1))]).T
        tmpl_world = P[t] @ calib_tr @ tmpl_h
        ph_cur  = tmpl_lidar.copy()
        ph_prev = (np.linalg.inv(calib_tr) @ np.linalg.inv(P[t-1]) @ tmpl_world).T[:, :3]
        prev_n = len(cur_aug)
        I_cur  = attacks._sample_intensity_like_curscene(cur_aug,  ph_cur.astype(np.float32))
        I_prev = attacks._sample_intensity_like_curscene(prev_aug, ph_prev.astype(np.float32))
        cur_aug  = np.vstack([cur_aug,  np.hstack([ph_cur.astype(np.float32),  I_cur[:,  None]])])
        prev_aug = np.vstack([prev_aug, np.hstack([ph_prev.astype(np.float32), I_prev[:, None]])])
        ph_idx.extend(range(prev_n, prev_n + len(ph_cur)))
    wp = warp_prev_full(prev_aug, P[t], P[t - 1], calib_tr)
    ph_mask = np.zeros(len(cur_aug), dtype=bool); ph_mask[ph_idx] = True
    pc_cam  = (calib_tr[:3, :3] @ cur_aug[:, :3].T).T + calib_tr[:3, 3]
    car_mask = car_mask_from_boxes(pc_cam, parse_car_boxes(seq, t)) & ~ph_mask
    keep = downsample_keep_phantom(len(cur_aug), ph_mask, car_mask, N_MAX, rng)
    cd, pds, cds = cur_aug[keep], ph_mask[keep], car_mask[keep]
    phys = tempest.compute_physics_features(cd, laser_rows, calib_tr, None)
    tmp  = tempest.compute_temporal_features(cd, wp)
    mm   = tempest.compute_multimodal_features(cd, P2, calib_tr)
    return {"phys": phys.astype(np.float16), "temp": tmp.astype(np.float16),
            "mm": mm.astype(np.float16), "xyz": cd[:, :3].astype(np.float32),
            "ph_mask": pds, "car_mask": cds, "bg_mask": ~(pds|cds)}
