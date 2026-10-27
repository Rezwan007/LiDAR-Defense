
import os, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

CFG = dict(
    H=80, W=40,
    x_range=(0.0, 40.0), y_range=(-20.0, 20.0), z_range=(-3.0, 1.0),
    max_pts=32, max_pillars=10000, n_cls=3,
    classes=["Car", "Pedestrian", "Cyclist"],
)
CLASSES = CFG["classes"]

# ------------------------------ voxelizer ------------------------------
def voxelize(points):
    x, y, z = points[:,0], points[:,1], points[:,2]
    H, W = CFG["H"], CFG["W"]
    xmin, xmax = CFG["x_range"]; ymin, ymax = CFG["y_range"]
    zmin, zmax = CFG["z_range"]
    vx = ((x - xmin) / (xmax - xmin) * H).astype(np.int32)
    vy = ((y - ymin) / (ymax - ymin) * W).astype(np.int32)
    ok = (vx >= 0) & (vx < H) & (vy >= 0) & (vy < W) & (z > zmin) & (z < zmax)
    vx, vy, pts = vx[ok], vy[ok], points[ok]
    if len(pts) == 0:
        return (np.zeros((0, CFG["max_pts"], 4), np.float32),
                np.zeros((0,), np.int64), np.zeros((0,), np.int32))
    flat = vx * W + vy
    order = np.argsort(flat, kind="stable")
    flat, pts = flat[order], pts[order]
    uniq, starts, counts = np.unique(flat, return_index=True, return_counts=True)
    if len(uniq) > CFG["max_pillars"]:
        uniq, starts, counts = uniq[:CFG["max_pillars"]], starts[:CFG["max_pillars"]], counts[:CFG["max_pillars"]]
    P, M = len(uniq), CFG["max_pts"]
    pillars = np.zeros((P, M, 4), np.float32)
    # vectorized pillar assignment (no Python loop)
    counts_clip = np.minimum(counts, M)
    # for each sorted point, which pillar does it belong to?
    flat_sorted = flat                                # already sorted
    pillar_id = np.searchsorted(uniq, flat_sorted)    # index into uniq
    # position within pillar: global index - pillar start
    global_pos = np.arange(len(pts))
    starts_per_pt = starts[pillar_id]
    col_pos = global_pos - starts_per_pt
    mask = col_pos < M
    pillars[pillar_id[mask], col_pos[mask]] = pts[mask]
    npts = counts_clip.astype(np.int32)
    return pillars, uniq.astype(np.int64), npts

# ------------------------------ calib + labels ------------------------------
def _parse_calib(path):
    d = {}
    for line in open(path):
        if ":" not in line: continue
        k, v = line.split(":", 1)
        d[k.strip()] = np.array([float(x) for x in v.split()], np.float32)
    return d

def read_labels(label_path, calib_path=None, max_range=40.0):
    if calib_path is None:
        calib_path = label_path.replace("label_2", "calib")
    if not os.path.exists(calib_path):
        print(f"WARN no calib: {calib_path}")
        return np.zeros((0,7), np.float32), np.zeros((0,), np.int64)
    c = _parse_calib(calib_path)
    if "Tr_velo_to_cam" not in c or "R0_rect" not in c:
        return np.zeros((0,7), np.float32), np.zeros((0,), np.int64)
    Tr = c["Tr_velo_to_cam"].reshape(3, 4)
    R0 = c["R0_rect"].reshape(3, 3)
    Tr4 = np.eye(4, dtype=np.float32); Tr4[:3,:4] = Tr # FIX: Added dtype= for np.eye
    R04 = np.eye(4, dtype=np.float32); R04[:3,:3] = R0 # FIX: Added dtype= for np.eye
    cam_from_velo = R04 @ Tr4
    velo_from_cam = np.linalg.inv(cam_from_velo)
    boxes, classes = [], []
    for line in open(label_path):
        f = line.strip().split()
        if len(f) < 15 or f[0] not in CLASSES: continue
        h, w, l = float(f[8]), float(f[9]), float(f[10])
        xc, yc, zc = float(f[11]), float(f[12]), float(f[13])
        ry_cam = float(f[14])
        p_cam = np.array([xc, yc - h/2.0, zc, 1.0], np.float32)
        p_l = velo_from_cam @ p_cam
        xl, yl, zl = float(p_l[0]), float(p_l[1]), float(p_l[2])
        if xl*xl + yl*yl > max_range*max_range: continue
        rz = -(ry_cam + math.pi / 2.0)
        boxes.append([xl, yl, zl, l, w, h, rz])
        classes.append(CLASSES.index(f[0]))
    if not boxes:
        return np.zeros((0,7), np.float32), np.zeros((0,), np.int64)
    return np.array(boxes, np.float32), np.array(classes, np.int64)

# ------------------------------ targets ------------------------------
def build_targets(gt_boxes, gt_classes):
    H, W = CFG["H"], CFG["W"]
    xmin, xmax = CFG["x_range"]; ymin, ymax = CFG["y_range"]
    hm = np.zeros((CFG["n_cls"], H, W), np.float32)
    reg = np.zeros((8, H, W), np.float32)
    mask = np.zeros((H, W), bool)
    for box, cls in zip(gt_boxes, gt_classes):
        x, y, z, dx, dy, dz, ry = box
        if not (xmin <= x < xmax and ymin <= y < ymax): continue
        fx = (x - xmin) / (xmax - xmin) * H
        fy = (y - ymin) / (ymax - ymin) * W
        ix, iy = int(fx), int(fy)
        if not (0 <= ix < H and 0 <= iy < W): continue
        r = max(1, int(min(dx, dy) * 0.6))
        for u in range(max(0, ix-r), min(H, ix+r+1)):
            for v in range(max(0, iy-r), min(W, iy+r+1)):
                d2 = (u-ix)**2 + (v-iy)**2
                g = math.exp(-d2 / (2*r*r))
                if g > hm[cls, u, v]: hm[cls, u, v] = g
        reg[0, ix, iy] = fx - ix
        reg[1, ix, iy] = fy - iy
        reg[2, ix, iy] = z
        reg[3, ix, iy] = math.log(max(dx, 1e-3))
        reg[4, ix, iy] = math.log(max(dy, 1e-3))
        reg[5, ix, iy] = math.log(max(dz, 1e-3))
        reg[6, ix, iy] = math.sin(ry)
        reg[7, ix, iy] = math.cos(ry)
        mask[ix, iy] = True
    return hm, reg, mask

def focal_loss(pred, gt, alpha=2.0, beta=4.0):
    pos = (gt >= 0.999).float()
    neg = 1.0 - pos
    pl = -(1-pred).pow(alpha) * (pred + 1e-6).log() * pos
    nl = -(1-gt).pow(beta) * pred.pow(alpha) * (1-pred+1e-6).log() * neg
    n_pos = pos.sum()
    return (pl.sum() + nl.sum()) / n_pos.clamp(min=1.0)

# ------------------------------ model ------------------------------
class PFN(nn.Module):
    def __init__(self, cin=4, dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cin, dim), nn.BatchNorm1d(dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU())
    def forward(self, pillars, npts):
        P, M, C = pillars.shape
        x = pillars.reshape(P*M, C)
        x = self.mlp(x).reshape(P, M, -1)
        ar = torch.arange(M, device=pillars.device)[None, :]
        m = (ar < npts[:, None].long()).float().unsqueeze(-1)
        x = x * m
        return x.max(1).values

class Backbone(nn.Module):
    def __init__(self, cin=64, ch=(96, 192, 320)):
        super().__init__()
        def blk(i, o, s=1):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, stride=s, padding=1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU())
        self.b1 = nn.Sequential(blk(cin, ch[0]), blk(ch[0], ch[0]))
        self.b2 = nn.Sequential(blk(ch[0], ch[1], 2), blk(ch[1], ch[1]))
        self.b3 = nn.Sequential(blk(ch[1], ch[2], 2), blk(ch[2], ch[2]))
        self.up2 = nn.Sequential(nn.ConvTranspose2d(ch[2], ch[1], 2, stride=2),
                                 nn.BatchNorm2d(ch[1]), nn.ReLU())
        self.up1 = nn.Sequential(nn.ConvTranspose2d(ch[1], ch[0], 2, stride=2),
                                 nn.BatchNorm2d(ch[0]), nn.ReLU())
        self.out = nn.Sequential(blk(ch[0], ch[0]))
    def forward(self, x):
        x1 = self.b1(x); x2 = self.b2(x1); x3 = self.b3(x2)
        y = self.up2(x3); y = self.up1(y)
        return self.out(x1 + y)

class Head(nn.Module):
    def __init__(self, cin=96):
        super().__init__()
        self.hm = nn.Sequential(
            nn.Conv2d(cin, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, CFG["n_cls"], 1))
        self.reg = nn.Sequential(
            nn.Conv2d(cin, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 8, 1))
        nn.init.constant_(self.hm[-1].bias, -2.19)

class PointPillars(nn.Module):
    def __init__(self, use_range_view=False): # Added use_range_view parameter
        super().__init__()
        self.use_range_view = use_range_view # Store the parameter
        self.pfn = PFN(4, 64)
        # Adjust backbone input channels if using range view (e.g., if range image is 1-channel)
        backbone_cin = 64 # Default for pillar features
        if use_range_view:
            # If range view replaces pillar features, it is 1 channel
            # or if range view is concatenated, it would be 64 + 1.
            # For now, let's assume it replaces and is processed separately.
            # This part needs clarification from the user on how range view should be integrated
            # For now, keeping as 64, assuming range view would be processed and features extracted to 64 if it is an alternative to PFN.
            # Or, if concatenated, it would be PFN output (64) + RangeView_processed_features (X). Let's assume the PFN output is replaced or augmented by a 64-dim range view feature.
            pass # Placeholder for range view integration if needed
        self.backbone = Backbone(backbone_cin, (96, 192, 320))
        self.head = Head(96)
    def forward(self, pillars, flat_idx, npts, range_view_img=None):
        # Conditional logic for range view
        if self.use_range_view and range_view_img is not None:
            # Placeholder: In a real scenario, range_view_img would be processed here
            # For simplicity in this base model, we will assume PFN output is used.
            # If range view is to REPLACE PFN, this block would generate features
            # from range_view_img that are compatible with the backbone input (64 channels).
            # For now, stick to original PFN output for the core model.
            feats = self.pfn(pillars, npts) # Still use PFN for now, as no clear instruction on RV feature extraction
            # If range_view_img features (e.g., from a CNN on RV) were 64 channels, we would use them here.
            # Example: range_view_feats = self.range_view_extractor(range_view_img)
            # bev = range_view_feats.squeeze(0).permute(1,2,0) # Assuming RV extractor outputs [1,C,H,W]
        else:
            feats = self.pfn(pillars, npts)

        H, W = CFG["H"], CFG["W"]
        bev = feats.new_zeros(H*W, feats.shape[-1])
        bev = bev.index_copy(0, flat_idx.long(), feats)
        bev = bev.view(H, W, -1).permute(2, 0, 1).unsqueeze(0)
        f = self.backbone(bev)
        return self.head.hm(f), self.head.reg(f)

# ------------------------------ IoU + decode ------------------------------
def _rot_iou_bev(a, b):
    ang = a[4]
    ca, sa = math.cos(-ang), math.sin(-ang)
    dx_, dy_ = b[0]-a[0], b[1]-a[1]
    x = dx_*ca - dy_*sa; y = dx_*sa + dy_*ca
    dth = b[4] - a[4]
    cb, sb = math.cos(dth), math.sin(dth)
    bx = abs(cb)*b[2]/2 + abs(sb)*b[3]/2
    by = abs(sb)*b[2]/2 + abs(cb)*b[3]/2
    ax, ay = a[2]/2, a[3]/2
    ix = max(0.0, min(ax, x+bx) - max(-ax, x-bx))
    iy = max(0.0, min(ay, y+by) - max(-ay, y-by))
    inter = ix*iy
    ua, ub = a[2]*a[3], b[2]*b[3]
    return inter / (ua + ub - inter + 1e-9)

def iou_3d(a, b):
    i_bev = _rot_iou_bev((a[0],a[1],a[3],a[4],a[6]),
                         (b[0],b[1],b[3],b[4],b[6]))
    az0, az1 = a[2]-a[5]/2, a[2]+a[5]/2
    bz0, bz1 = b[2]-b[5]/2, b[2]+b[5]/2
    ih = max(0.0, min(az1, bz1) - max(az0, bz0))
    va = a[3]*a[4]*a[5]; vb = b[3]*b[4]*b[5]
    vi = i_bev * min(a[3],b[3]) * min(a[4],b[4]) * ih
    return max(0.0, min(1.0, vi/(va+vb-vi+1e-9)))

def decode_hm(hm_np, reg_np, thr=0.05, top_k=40):
    C, H, W = hm_np.shape
    out = {c: [] for c in range(C)}
    for c in range(C):
        h = hm_np[c]
        idx = np.argsort(h.ravel())[::-1][:top_k]
        for k in idx:
            s = h.ravel()[k]
            if s < thr: break
            u, v = k // W, k % W
            dx_ = reg_np[0,u,v]; dy_ = reg_np[1,u,v]
            z = reg_np[2,u,v]
            lw = math.exp(reg_np[3,u,v]); ll = math.exp(reg_np[4,u,v])
            lh = math.exp(reg_np[5,u,v])
            sh = reg_np[6,u,v]; ch = reg_np[7,u,v]
            ry = math.atan2(sh, ch)
            xmin, xmax = CFG["x_range"]; ymin, ymax = CFG["y_range"]
            fx = (u + dx_) / H * (xmax - xmin) + xmin
            fy = (v + dy_) / W * (ymax - ymin) + ymin
            out[c].append((np.array([fx,fy,z,lw,ll,lh,ry], np.float32), float(s)))
    return out

# ------------------------------ dataset-level AP ------------------------------
def dataset_level_ap(all_dets, all_gts, iou_thr=0.5, n_pts=40):
    """
    all_dets: list of per-frame dicts {cls: [(box7, score), ...]}
    all_gts:  list of per-frame dicts {cls: [box7, ...]}
    """
    per_cls = {}
    for c in range(CFG["n_cls"]):
        dets = []
        for fi, fd in enumerate(all_dets):
            for box, score in fd.get(c, []):
                dets.append((score, fi, box))
        dets.sort(key=lambda x: -x[0])
        gts_by = {}
        n_gt_total = 0
        for fi, fg in enumerate(all_gts):
            bl = fg.get(c, [])
            gts_by[fi] = [{"box": b, "matched": False} for b in bl]
            n_gt_total += len(bl)
        if n_gt_total == 0:
            per_cls[c] = 0.0
            continue
        tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
        for di, (score, fi, dbox) in enumerate(dets):
            best_iou, best_j = iou_thr, -1
            for j, g in enumerate(gts_by[fi]):
                if g["matched"]: continue
                v = iou_3d(dbox, g["box"])
                if v > best_iou: best_iou, best_j = v, j
            if best_j >= 0:
                tp[di] = 1; gts_by[fi][best_j]["matched"] = True
            else:
                fp[di] = 1
        tp_c = np.cumsum(tp); fp_c = np.cumsum(fp)
        rec = tp_c / n_gt_total
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        s = 0.0
        for r in np.linspace(0, 1, n_pts):
            p = prec[rec >= r].max() if (rec >= r).any() else 0.0
            s += p / n_pts
        per_cls[c] = float(s)
    out = {CLASSES[c]: per_cls[c] for c in range(CFG["n_cls"])}
    out["mAP"] = float(np.mean(list(per_cls.values())))
    return out


# ========================================================================
# Dense 3D voxelizer (VoxelNet-style, no spconv required)
# ========================================================================
def voxelize_3d(points, H=80, W=40, D=8):
    """Dense voxel grid with 5 channels: mean x, y, z, intensity, log(count)."""
    x, y, z = points[:,0], points[:,1], points[:,2]
    xmin, xmax = CFG["x_range"]; ymin, ymax = CFG["y_range"]
    zmin, zmax = CFG["z_range"]
    vx = ((x - xmin) / (xmax - xmin) * H).astype(np.int32)
    vy = ((y - ymin) / (ymax - ymin) * W).astype(np.int32)
    vz = ((z - zmin) / (zmax - zmin) * D).astype(np.int32)
    ok = ((vx >= 0) & (vx < H) & (vy >= 0) & (vy < W) &
          (vz >= 0) & (vz < D))
    vx, vy, vz, pts = vx[ok], vy[ok], vz[ok], points[ok]
    grid = np.zeros((5, H, W, D), np.float32)
    if len(pts) == 0:
        return grid
    sums = np.zeros((4, H, W, D), np.float32)
    counts = np.zeros((H, W, D), np.float32)
    np.add.at(sums[0], (vx, vy, vz), pts[:,0])
    np.add.at(sums[1], (vx, vy, vz), pts[:,1])
    np.add.at(sums[2], (vx, vy, vz), pts[:,2])
    np.add.at(sums[3], (vx, vy, vz), pts[:,3])
    np.add.at(counts, (vx, vy, vz), 1.0)
    nz = counts > 0
    for c in range(4):
        grid[c][nz] = sums[c][nz] / counts[nz]
    grid[4] = np.log1p(counts)
    return grid


# ========================================================================
# VoxelNet3D: dense 3D conv encoder, then reuse PointPillars backbone + head
# ========================================================================
class VoxelNet3D(nn.Module):
    def __init__(self, in_ch=5, ch3d=(32, 64, 64), bev_ch=None):
        super().__init__()
        if bev_ch is None:
            bev_ch = ch3d[-1]
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_ch, ch3d[0], 3, padding=1, bias=False),
            nn.BatchNorm3d(ch3d[0]), nn.ReLU(inplace=True),
            nn.Conv3d(ch3d[0], ch3d[1], 3, padding=1, bias=False),
            nn.BatchNorm3d(ch3d[1]), nn.ReLU(inplace=True),
            nn.Conv3d(ch3d[1], ch3d[2], 3, padding=1, bias=False),
            nn.BatchNorm3d(ch3d[2]), nn.ReLU(inplace=True),
        )
        self.backbone = Backbone(bev_ch, (96, 192, 320))
        self.head = Head(96)

    def forward(self, voxel_grid):
        # voxel_grid: (B, 5, H, W, D)
        x = self.conv3d(voxel_grid)          # (B, C3, H, W, D)
        x = x.max(dim=-1).values             # collapse depth -> (B, C3, H, W)
        f = self.backbone(x)
        return self.head.hm(f), self.head.reg(f)
