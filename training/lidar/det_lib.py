"""Model B: a small CenterPoint-style 3D detector on a bird's-eye grid (pure PyTorch, no custom ops, runs on CPU too).
Input = the team-preprocessed non-ground points (ROI, voxel 0.2 m, TF-RANSAC ground removal, height band -1..10 m),
in world axes centred on the sensor. Output = class, centre, size and yaw of each object."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from shapely.geometry import Polygon

import lcommon as L

NC = len(L.CLASSES)
RANGE, CELL = 56.0, 0.25  # input grid: +-56 m at 0.25 m -> 448 x 448
G = int(2 * RANGE / CELL)
STRIDE = 2  # heads at 0.5 m
OG = G // STRIDE
ZB = [-1.0, 0.3, 1.0, 2.0, 3.0, 4.5, 6.5, 10.01]
CIN = len(ZB) - 1 + 2
MAXOBJ = 96


def box_params(c):
    """(8,3) corners (bottom 4 then top 4) -> cx, cy, cz, l, w, h, yaw."""
    c = np.asarray(c, np.float64)
    a, b, d = c[1] - c[0], c[3] - c[0], c[4] - c[0]
    ctr = c.mean(0)
    return np.array([ctr[0], ctr[1], ctr[2], np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(d), math.atan2(a[1], a[0])])


def footprint(b):
    cx, cy, _, l, w, _, yaw = b
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2)]
    return Polygon([(cx + c * x - s * y, cy + s * x + c * y) for x, y in pts])


def iou3d(a, b):
    pa, pb = footprint(a), footprint(b)
    inter = pa.intersection(pb).area
    if inter <= 0:
        return 0.0
    zo = max(0.0, min(a[2] + a[5] / 2, b[2] + b[5] / 2) - max(a[2] - a[5] / 2, b[2] - b[5] / 2))
    v = inter * zo
    return float(v / max(pa.area * a[5] + pb.area * b[5] - v, 1e-9))


def load_frame(f):
    """Points and boxes in world axes, sensor at the origin of x, y. Unobservable GT (<3 points) becomes ignore."""
    z = np.load(f)
    pts = z["points"].astype(np.float32)
    s = z["sensor"].astype(np.float32)
    pts[:, :2] -= s[:2]
    boxes, cls, ign = [], [], []
    for c, cor in zip(z["gt_cls"], z["gt_corners"]):
        cor = cor.astype(np.float64)
        b = box_params(cor)
        b[:2] -= s[:2]
        n = L.inside_box(z["points"].astype(np.float64), cor).sum()
        (boxes.append(b), cls.append(int(c))) if n >= 3 else ign.append(b)
    for cor in z["ign_corners"]:
        b = box_params(cor)
        b[:2] -= s[:2]
        ign.append(b)
    return pts, np.array(boxes, np.float64).reshape(-1, 7), np.array(cls, np.int64), np.array(ign, np.float64).reshape(-1, 7)


def augment(pts, boxes, ign, rng):
    a = rng.uniform(-np.pi, np.pi)
    sc = rng.uniform(0.95, 1.05)
    flip = rng.random() < 0.5
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, -s], [s, c]])

    def tb(b):
        b = b.copy()
        if flip:
            b[:, 1] *= -1
            b[:, 6] *= -1
        b[:, :2] = b[:, :2] @ R.T
        b[:, 6] += a
        b[:, :6] *= sc
        return b
    if flip:
        pts = pts * np.array([1, -1, 1], np.float32)
    pts = pts.copy()
    pts[:, :2] = pts[:, :2] @ R.T.astype(np.float32)
    pts *= sc
    keep = rng.random(len(pts)) > rng.uniform(0, 0.1)
    return pts[keep], tb(boxes), tb(ign)


def gaussian(hm, cx, cy, sigma):
    r = int(3 * sigma) + 1
    x0, x1, y0, y1 = max(0, int(cx) - r), min(OG, int(cx) + r + 1), max(0, int(cy) - r), min(OG, int(cy) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    xs, ys = np.arange(x0, x1), np.arange(y0, y1)
    g = np.exp(-((xs[None] - cx) ** 2 + (ys[:, None] - cy) ** 2) / (2 * sigma * sigma))
    hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g)


def targets(boxes, cls, ign):
    """Heatmap (NC, OG, OG), ignore mask (OG, OG) and regression targets at object centres."""
    hm = np.zeros((NC, OG, OG), np.float32)
    mask = np.ones((OG, OG), np.float32)
    cs = OG * CELL * STRIDE / 2
    ys, xs = np.mgrid[0:OG, 0:OG]
    wx, wy = (xs + 0.5) * CELL * STRIDE - cs, (ys + 0.5) * CELL * STRIDE - cs
    for b in ign:
        cx, cy, _, l, w, _, yaw = b
        c, s = math.cos(yaw), math.sin(yaw)
        u, v = (wx - cx) * c + (wy - cy) * s, -(wx - cx) * s + (wy - cy) * c
        mask[(np.abs(u) <= l / 2 + 0.5) & (np.abs(v) <= w / 2 + 0.5)] = 0
    ind = np.zeros(MAXOBJ, np.int64)
    reg = np.zeros((MAXOBJ, 8), np.float32)
    valid = np.zeros(MAXOBJ, np.float32)
    k = 0
    for b, c in zip(boxes, cls):
        gx, gy = (b[0] + cs) / (CELL * STRIDE), (b[1] + cs) / (CELL * STRIDE)
        if not (0 <= gx < OG and 0 <= gy < OG) or k >= MAXOBJ:
            continue
        sigma = max(0.8, max(b[3], b[4]) / (CELL * STRIDE) / 6)
        ix, iy = int(gx), int(gy)
        gaussian(hm[c], ix, iy, sigma)  # integer centre: exactly 1 there, the focal loss positive
        ind[k] = iy * OG + ix
        reg[k] = [gx - ix, gy - iy, b[2], math.log(max(b[3], 0.05)), math.log(max(b[4], 0.05)), math.log(max(b[5], 0.05)),
                  math.sin(2 * b[6]), math.cos(2 * b[6])]
        valid[k] = 1
        k += 1
    return hm, mask, ind, reg, valid


def rasterize(pts_list, dev):
    """Bird's-eye input: log point count per height slice, max height, total log count."""
    B = len(pts_list)
    x = torch.zeros(B, CIN, G, G, device=dev)
    for i, p in enumerate(pts_list):
        p = torch.as_tensor(p, device=dev)
        ix = ((p[:, 0] + RANGE) / CELL).long()
        iy = ((p[:, 1] + RANGE) / CELL).long()
        ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
        ix, iy, z = ix[ok], iy[ok], p[ok, 2]
        zb = torch.bucketize(z, torch.tensor(ZB[1:-1], device=dev))
        flat = zb * G * G + iy * G + ix
        cnt = torch.zeros((len(ZB) - 1) * G * G, device=dev).index_add_(0, flat, torch.ones_like(z))
        x[i, :len(ZB) - 1] = torch.log1p(cnt.view(len(ZB) - 1, G, G))
        cell = iy * G + ix
        mz = torch.full((G * G,), -1.0, device=dev).scatter_reduce_(0, cell, z, "amax")
        x[i, -2] = (mz.view(G, G) + 1) / 11
        x[i, -1] = torch.log1p(torch.zeros(G * G, device=dev).index_add_(0, cell, torch.ones_like(z))).view(G, G)
    return x


def block(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class Det(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem, self.d1, self.d2, self.d3 = block(CIN, 32), block(32, 64, 2), block(64, 128, 2), block(128, 256, 2)
        self.u3, self.c3 = nn.ConvTranspose2d(256, 128, 2, 2), block(256, 128)
        self.u2, self.c2 = nn.ConvTranspose2d(128, 64, 2, 2), block(128, 64)

        def head(o, bias=0.0):
            h = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(64, o, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h
        self.hm, self.reg = head(NC, -2.19), head(8)

    def forward(self, x):
        a = self.d1(self.stem(x))
        b = self.d2(a)
        c = self.d3(b)
        b = self.c3(torch.cat([self.u3(c), b], 1))
        a = self.c2(torch.cat([self.u2(b), a], 1))
        return self.hm(a), self.reg(a)


def focal(pred, gt, mask):
    p = pred.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = (1 - pos) * mask[:, None]
    pl = torch.log(p) * (1 - p) ** 2 * pos
    nl = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    return -(pl.sum() + nl.sum()) / pos.sum().clamp(min=1)


def loss_fn(out, hm, mask, ind, reg, valid):
    phm, preg = out
    B = phm.shape[0]
    pr = preg.view(B, 8, -1).gather(2, ind[:, None, :].expand(-1, 8, -1)).transpose(1, 2)
    w = torch.tensor([1, 1, 1, 1, 1, 1, 0.5, 0.5], device=pr.device)
    lr = ((pr - reg).abs() * w * valid[..., None]).sum() / valid.sum().clamp(min=1)
    return focal(phm, hm, mask) + lr


@torch.no_grad()
def decode(out, score=0.1, k=120):
    """Peaks -> list per image of (cls, score, cx, cy, cz, l, w, h, yaw) in sensor-centred metres."""
    phm, preg = out
    h = phm.sigmoid()
    peak = (F.max_pool2d(h, 3, 1, 1) == h).float() * h
    B = h.shape[0]
    res = []
    cs = OG * CELL * STRIDE / 2
    for i in range(B):
        s, idx = peak[i].view(-1).topk(k)
        keep = s > score
        s, idx = s[keep], idx[keep]
        c, pix = idx // (OG * OG), idx % (OG * OG)
        iy, ix = pix // OG, pix % OG
        r = preg[i].view(8, -1)[:, pix]
        cx = (ix.float() + r[0]) * CELL * STRIDE - cs
        cy = (iy.float() + r[1]) * CELL * STRIDE - cs
        yaw = torch.atan2(r[6], r[7]) / 2
        res.append(torch.stack([c.float(), s, cx, cy, r[2], r[3].exp(), r[4].exp(), r[5].exp(), yaw], 1).cpu().numpy())
    return res


def match_ap(dets, gts, thr=1.0):
    """Centre-distance AP per class (bird's-eye distance <= thr metres), over a list of frames.
    dets: list of arrays (cls, score, cx, cy, ...); gts: list of (boxes, cls)."""
    aps = {}
    for c in range(NC):
        n_gt = sum(int((g[1] == c).sum()) for g in gts)
        if n_gt == 0:
            continue
        rows = []
        for fi, d in enumerate(dets):
            for r in d[d[:, 0] == c]:
                rows.append((r[1], fi, r[2], r[3]))
        rows.sort(key=lambda t: -t[0])
        used = [np.zeros(int((g[1] == c).sum()), bool) for g in gts]
        tp = []
        for _, fi, x, y in rows:
            gb = gts[fi][0][gts[fi][1] == c]
            if len(gb):
                dd = np.hypot(gb[:, 0] - x, gb[:, 1] - y)
                dd[used[fi]] = 1e9
                j = int(dd.argmin())
                if dd[j] <= thr:
                    used[fi][j] = True
                    tp.append(1)
                    continue
            tp.append(0)
        tp = np.array(tp, np.float64)
        if not len(tp):
            aps[L.CLASSES[c]] = 0.0
            continue
        ctp = np.cumsum(tp)
        rec, prec = ctp / n_gt, ctp / np.arange(1, len(tp) + 1)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        grid = np.linspace(0, 1, 41)
        aps[L.CLASSES[c]] = float(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0.0 for t in grid]))
    return aps
