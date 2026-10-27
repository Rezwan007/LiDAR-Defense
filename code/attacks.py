
import numpy as np

class AttackResult:
    __slots__ = ("points",)
    def __init__(self, points):
        self.points = np.ascontiguousarray(points, dtype=np.float32)

def _surface_box(center, l, w, h, n, rng):
    """Sample n points on the surface of an axis-aligned box."""
    pts = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
    half = np.array([l, w, h], np.float32) / 2.0
    pts *= half
    norm = np.abs(pts) / half
    dom = norm.argmax(1)
    for k in range(3):
        m = dom == k
        if m.any():
            pts[m, k] = np.sign(pts[m, k]) * half[k]
    pts += np.asarray(center, np.float32)
    return pts

def _phantom_car(center, rng, n=250):
    l, w, h = 4.0, 1.8, 1.5
    xyz = _surface_box(center, l, w, h, n, rng)
    inten = rng.uniform(0.15, 0.85, (n, 1)).astype(np.float32)
    return np.hstack([xyz, inten]).astype(np.float32)

def injection(pts, seed=0):
    """Phantom-obstacle injection: place 1-3 fake cars in front of the ego."""
    rng = np.random.default_rng(seed)
    n_cars = int(rng.integers(1, 4))
    chunks = [pts]
    for _ in range(n_cars):
        cx = float(rng.uniform(8.0, 28.0))
        cy = float(rng.uniform(-9.0, 9.0))
        cz = float(rng.uniform(-1.6, -0.2))
        chunks.append(_phantom_car((cx, cy, cz), rng))
    return AttackResult(np.vstack(chunks))

def physical(pts, seed=0):
    """Physical spoofing: mirror a band of returns to a fake azimuth, dim intensity."""
    rng = np.random.default_rng(seed)
    out = pts.copy()
    band = (out[:, 0] > 4.0) & (out[:, 0] < 30.0)
    if band.any():
        idx = np.where(band)[0]
        n_g = min(800, idx.size)
        sel = rng.choice(idx, n_g, replace=False)
        ghost = out[sel].copy()
        ghost[:, 1] = -ghost[:, 1] + rng.normal(0.0, 0.8, n_g).astype(np.float32)
        ghost[:, 0] =  ghost[:, 0] + rng.normal(0.0, 0.8, n_g).astype(np.float32)
        ghost[:, 2] =  ghost[:, 2] + rng.normal(0.0, 0.2, n_g).astype(np.float32)
        out = np.vstack([out, ghost])
    out[:, 3] = (out[:, 3] * float(rng.uniform(0.3, 0.9))).astype(np.float32)
    return AttackResult(out)

def shape(pts, seed=0):
    """Shape perturbation: stretch object returns laterally, inflate z noise."""
    rng = np.random.default_rng(seed)
    out = pts.copy()
    band = (out[:, 0] > 4.0) & (out[:, 0] < 28.0) & (np.abs(out[:, 1]) < 8.0)
    if band.any():
        sy = float(rng.uniform(1.4, 2.0))
        out[band, 1] = (out[band, 1] * sy).astype(np.float32)
        out[band, 2] = (out[band, 2] + rng.normal(0.0, 0.35, band.sum())).astype(np.float32)
    return AttackResult(out)

def deletion(pts, seed=0):
    """Object deletion: drop ~70% of returns in a frontal wedge."""
    rng = np.random.default_rng(seed)
    band = (pts[:, 0] > 4.0) & (pts[:, 0] < 34.0) & (np.abs(pts[:, 1]) < 6.0)
    keep = np.ones(len(pts), bool)
    idx = np.where(band)[0]
    if idx.size:
        drop = rng.choice(idx, int(0.70 * idx.size), replace=False)
        keep[drop] = False
    return AttackResult(pts[keep])

def hybrid(pts, seed=0):
    """Chain shape -> deletion -> injection."""
    rng = np.random.default_rng(seed)
    p = shape(pts,    int(rng.integers(1 << 30))).points
    p = deletion(p,   int(rng.integers(1 << 30))).points
    p = injection(p,  int(rng.integers(1 << 30))).points
    return AttackResult(p)

ALL_ATTACKS = {
    "injection": injection,
    "physical":  physical,
    "shape":     shape,
    "deletion":  deletion,
    "hybrid":    hybrid,
}


# ========================================================================
# Copy-paste injection (Cao et al. CCS 2019 technique)
# ========================================================================
_CAR_TEMPLATES = None

def _extract_car_templates(kitti_root, n_templates=50, min_pts=150):
    """Scan KITTI training frames, extract car clusters from GT boxes."""
    import os as _os
    from bps_lib import read_labels
    labels_dir = _os.path.join(kitti_root, "training", "label_2")
    velo_dir   = _os.path.join(kitti_root, "training", "velodyne")
    ids = sorted([f for f in _os.listdir(velo_dir) if f.endswith(".bin")])[:500]
    templates = []
    for fname in ids:
        fid = fname[:-4]
        lbl = _os.path.join(labels_dir, fid + ".txt")
        if not _os.path.exists(lbl): continue
        try:
            boxes, classes = read_labels(lbl)
        except Exception:
            continue
        pts = np.fromfile(_os.path.join(velo_dir, fname),
                          np.float32).reshape(-1, 4)
        for b, c in zip(boxes, classes):
            if c != 0: continue                     # Car only
            x, y, z, dx, dy, dz, ry = b
            if dx < 3.0 or dx > 6.5: continue       # reasonable car size
            # points inside the box (small margin)
            m = ((np.abs(pts[:,0]-x) < dx/2 + 0.2) &
                 (np.abs(pts[:,1]-y) < dy/2 + 0.2) &
                 (np.abs(pts[:,2]-z) < dz/2 + 0.2))
            sub = pts[m]
            if len(sub) < min_pts: continue
            # localize to origin, unrotate
            local = sub.copy()
            local[:, 0] -= x; local[:, 1] -= y; local[:, 2] -= z
            c_, s_ = np.cos(-ry), np.sin(-ry)
            lx = local[:,0]*c_ - local[:,1]*s_
            ly = local[:,0]*s_ + local[:,1]*c_
            local[:, 0] = lx; local[:, 1] = ly
            r0 = float(np.sqrt(x*x + y*y + z*z))
            templates.append({"pts": local.astype(np.float32),
                              "range": r0,
                              "dims": (dx, dy, dz)})
            if len(templates) >= n_templates:
                return templates
    return templates


def _paste_car(template, center, yaw):
    """Rotate + translate template car to new pose; rescale intensity."""
    pts = template["pts"].copy()
    c_, s_ = np.cos(yaw), np.sin(yaw)
    rx = pts[:,0]*c_ - pts[:,1]*s_
    ry = pts[:,0]*s_ + pts[:,1]*c_
    pts[:, 0] = rx + center[0]
    pts[:, 1] = ry + center[1]
    pts[:, 2] = pts[:, 2] + center[2]
    r_new = float(np.linalg.norm(center))
    r_old = max(template["range"], 1.0)
    scale = (r_old / max(r_new, 1.0)) ** 0.5
    pts[:, 3] = np.clip(pts[:, 3] * scale, 0.02, 1.0)
    return pts.astype(np.float32)


def injection_cp(pts, seed=0, n_cars=None, kitti_root=None):
    """Copy-paste injection using real KITTI car clusters."""
    import os as _os
    global _CAR_TEMPLATES
    if kitti_root is None:
        kitti_root = _os.path.join(_os.environ.get("BPS", "."),
                                   "data", "kitti")
    if _CAR_TEMPLATES is None:
        _CAR_TEMPLATES = _extract_car_templates(kitti_root, n_templates=50)
        print(f"[injection_cp] loaded {len(_CAR_TEMPLATES)} car templates")
    if not _CAR_TEMPLATES:
        return injection(pts, seed=seed, n_cars=n_cars)
    rng = np.random.default_rng(seed)
    if n_cars is None:
        n_cars = int(rng.integers(1, 4))
    chunks = [pts]
    for _ in range(n_cars):
        tpl = _CAR_TEMPLATES[int(rng.integers(0, len(_CAR_TEMPLATES)))]
        cx = float(rng.uniform(8.0, 26.0))
        cy = float(rng.uniform(-10.0, 10.0))
        cz = float(rng.uniform(-1.5, -0.4))
        yaw = float(rng.uniform(-np.pi, np.pi))
        chunks.append(_paste_car(tpl, (cx, cy, cz), yaw))
    return AttackResult(np.vstack(chunks))


# ========================================================================
# Copy-paste injection (Cao et al. CCS 2019 technique)
# ========================================================================
_CAR_TEMPLATES = None

def _extract_car_templates(kitti_root, n_templates=50, min_pts=150):
    """Scan KITTI training frames, extract car clusters from GT boxes."""
    import os as _os
    from bps_lib import read_labels
    labels_dir = _os.path.join(kitti_root, "training", "label_2")
    velo_dir   = _os.path.join(kitti_root, "training", "velodyne")
    ids = sorted([f for f in _os.listdir(velo_dir) if f.endswith(".bin")])[:500]
    templates = []
    for fname in ids:
        fid = fname[:-4]
        lbl = _os.path.join(labels_dir, fid + ".txt")
        if not _os.path.exists(lbl): continue
        try:
            boxes, classes = read_labels(lbl)
        except Exception:
            continue
        pts = np.fromfile(_os.path.join(velo_dir, fname),
                          np.float32).reshape(-1, 4)
        for b, c in zip(boxes, classes):
            if c != 0: continue                     # Car only
            x, y, z, dx, dy, dz, ry = b
            if dx < 3.0 or dx > 6.5: continue       # reasonable car size
            # points inside the box (small margin)
            m = ((np.abs(pts[:,0]-x) < dx/2 + 0.2) &
                 (np.abs(pts[:,1]-y) < dy/2 + 0.2) &
                 (np.abs(pts[:,2]-z) < dz/2 + 0.2))
            sub = pts[m]
            if len(sub) < min_pts: continue
            # localize to origin, unrotate
            local = sub.copy()
            local[:, 0] -= x; local[:, 1] -= y; local[:, 2] -= z
            c_, s_ = np.cos(-ry), np.sin(-ry)
            lx = local[:,0]*c_ - local[:,1]*s_
            ly = local[:,0]*s_ + local[:,1]*c_
            local[:, 0] = lx; local[:, 1] = ly
            r0 = float(np.sqrt(x*x + y*y + z*z))
            templates.append({"pts": local.astype(np.float32),
                              "range": r0,
                              "dims": (dx, dy, dz)})
            if len(templates) >= n_templates:
                return templates
    return templates


def _paste_car(template, center, yaw):
    """Rotate + translate template car to new pose; rescale intensity."""
    pts = template["pts"].copy()
    c_, s_ = np.cos(yaw), np.sin(yaw)
    rx = pts[:,0]*c_ - pts[:,1]*s_
    ry = pts[:,0]*s_ + pts[:,1]*c_
    pts[:, 0] = rx + center[0]
    pts[:, 1] = ry + center[1]
    pts[:, 2] = pts[:, 2] + center[2]
    r_new = float(np.linalg.norm(center))
    r_old = max(template["range"], 1.0)
    scale = (r_old / max(r_new, 1.0)) ** 0.5
    pts[:, 3] = np.clip(pts[:, 3] * scale, 0.02, 1.0)
    return pts.astype(np.float32)


def injection_cp(pts, seed=0, n_cars=None, kitti_root=None):
    """Copy-paste injection using real KITTI car clusters."""
    import os as _os
    global _CAR_TEMPLATES
    if kitti_root is None:
        kitti_root = _os.path.join(_os.environ.get("BPS", "."),
                                   "data", "kitti")
    if _CAR_TEMPLATES is None:
        _CAR_TEMPLATES = _extract_car_templates(kitti_root, n_templates=50)
        print(f"[injection_cp] loaded {len(_CAR_TEMPLATES)} car templates")
    if not _CAR_TEMPLATES:
        return injection(pts, seed=seed, n_cars=n_cars)
    rng = np.random.default_rng(seed)
    if n_cars is None:
        n_cars = int(rng.integers(1, 4))
    chunks = [pts]
    for _ in range(n_cars):
        tpl = _CAR_TEMPLATES[int(rng.integers(0, len(_CAR_TEMPLATES)))]
        cx = float(rng.uniform(8.0, 26.0))
        cy = float(rng.uniform(-10.0, 10.0))
        cz = float(rng.uniform(-1.5, -0.4))
        yaw = float(rng.uniform(-np.pi, np.pi))
        chunks.append(_paste_car(tpl, (cx, cy, cz), yaw))
    return AttackResult(np.vstack(chunks))
