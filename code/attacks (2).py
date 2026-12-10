"""attacks.py — phantom injection variants (L0, L1, C3) for KITTI tracking."""
import numpy as np

def _rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float32)

def _place_template(tmpl, ground_z):
    t = tmpl[:, :3].copy().astype(np.float32)
    t[:, 0] -= (t[:, 0].min() + t[:, 0].max()) / 2
    t[:, 1] -= (t[:, 1].min() + t[:, 1].max()) / 2
    t[:, 2] += ground_z - t[:, 2].min()
    return t

def estimate_laser_rows(velodyne_files, n_sample=10, bin_deg=0.05):
    elevs = []
    for f in velodyne_files[:n_sample]:
        pc = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
        r = np.linalg.norm(pc[:, :3], axis=1)
        valid = r > 2.0
        el = np.degrees(np.arcsin(pc[valid, 2] / np.maximum(r[valid], 1e-6)))
        elevs.append(el)
    elevs = np.concatenate(elevs)
    edges = np.arange(-25.0, 3.0, bin_deg)
    hist, _ = np.histogram(elevs, bins=edges)
    thr = hist.max() * 0.30
    min_gap = max(1, int(round(0.25 / bin_deg)))
    cand = [(i, hist[i]) for i in range(1, len(hist)-1)
            if hist[i] >= thr and hist[i] >= hist[i-1] and hist[i] >= hist[i+1]]
    cand.sort(key=lambda kv: -kv[1])
    kept = []
    for i, h in cand:
        if all(abs(i-j) > min_gap for j, _ in kept):
            kept.append((i, h))
    kept.sort()
    return np.array([(edges[i]+edges[i+1])/2 for i, _ in kept], dtype=np.float32)

def _sample_intensity_like_curscene(cur_pc, phantom_xyz, k=8):
    from scipy.spatial import cKDTree
    if cur_pc.shape[1] < 4:
        return np.zeros(len(phantom_xyz), dtype=np.float32)
    _, idx = cKDTree(cur_pc[:, :3]).query(phantom_xyz[:, :3], k=min(k, len(cur_pc)))
    rng = np.random.default_rng(0)
    pick = rng.integers(0, idx.shape[1], size=len(idx))
    return cur_pc[idx[np.arange(len(idx)), pick], 3].astype(np.float32)

def inject_L0(cur_pc, template, range_m, lateral_m, yaw, ground_z):
    tmpl = _place_template(template, ground_z) @ _rot_z(yaw).T
    tmpl[:, 0] += range_m; tmpl[:, 1] += lateral_m
    I = _sample_intensity_like_curscene(cur_pc, tmpl)
    phantom = np.hstack([tmpl, I[:, None]])
    return np.vstack([cur_pc, phantom]), len(phantom)

def inject_L0_wide(cur_pc, template, yaw, rng, lat_range=(-10.0, 10.0)):
    range_m = float(rng.uniform(8.0, 45.0))
    lateral_m = float(rng.uniform(*lat_range))
    near = cur_pc[(np.abs(cur_pc[:,0]-range_m)<3) & (np.abs(cur_pc[:,1]-lateral_m)<3)]
    ground_z = float(np.percentile(near[:, 2], 5)) if len(near) > 10 else -1.7
    tmpl = _place_template(template, ground_z) @ _rot_z(yaw).T
    tmpl[:, 0] += range_m; tmpl[:, 1] += lateral_m
    I = _sample_intensity_like_curscene(cur_pc, tmpl)
    phantom = np.hstack([tmpl, I[:, None]])
    return np.vstack([cur_pc, phantom]), len(phantom)

def inject_L1(cur_pc, template, range_m, lateral_m, yaw, ground_z, laser_rows_deg):
    tmpl = _place_template(template, ground_z) @ _rot_z(yaw).T
    tmpl[:, 0] += range_m; tmpl[:, 1] += lateral_m
    r = np.linalg.norm(tmpl[:, :3], axis=1)
    el = np.degrees(np.arcsin(tmpl[:, 2] / np.maximum(r, 1e-6)))
    idx = np.argmin(np.abs(el[:, None] - laser_rows_deg[None, :]), axis=1)
    el_snapped = laser_rows_deg[idx]
    tmpl[:, 2] = np.linalg.norm(tmpl[:, :2], axis=1) * np.tan(np.radians(el_snapped))
    I = _sample_intensity_like_curscene(cur_pc, tmpl)
    phantom = np.hstack([tmpl, I[:, None]])
    return np.vstack([cur_pc, phantom]), len(phantom)

def load_calib_tr(calib_file):
    for ln in open(calib_file).read().splitlines():
        if ln.startswith("Tr_velo_cam") or ln.startswith("Tr_velo_to_cam"):
            return np.vstack([np.array([float(x) for x in ln.split()[1:]]).reshape(3,4), [0,0,0,1]])
    raise ValueError(f"Tr_velo_to_cam not found in {calib_file}")

def load_P2(calib_file):
    for ln in open(calib_file).read().splitlines():
        if ln.startswith("P2:"):
            return np.array([float(x) for x in ln.split()[1:]]).reshape(3, 4)
    raise ValueError(f"P2 not found in {calib_file}")

def points_in_box_cam(points_cam, cx, cy, cz, h, w, l, ry):
    p = (points_cam - np.array([cx, cy, cz])).T
    c, s = np.cos(-ry), np.sin(-ry)
    R_inv = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    p_obj = R_inv @ p
    return ((np.abs(p_obj[0]) < w/2) & (np.abs(p_obj[1]) < h/2) & (np.abs(p_obj[2]) < l/2))

def box_in_front_of_ego(cx, cy, cz, h, w, l, ry, min_depth=1.0):
    corners = np.array([[l/2,h/2,w/2],[l/2,h/2,-w/2],[l/2,-h/2,w/2],[l/2,-h/2,-w/2],
                        [-l/2,h/2,w/2],[-l/2,h/2,-w/2],[-l/2,-h/2,w/2],[-l/2,-h/2,-w/2]])
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    corners_w = (R @ corners.T).T + np.array([cx, cy, cz])
    return bool((corners_w[:, 2] > min_depth).all())
