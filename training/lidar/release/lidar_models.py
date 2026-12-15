"""Capstone LiDAR models (2026-11-08). Needs only numpy and torch; CPU is enough.

Both models take the team pipeline's output for one frame (team repo lidar/, main 6663463):
  ROI -> voxel 0.2 m -> TF-based RANSAC ground removal -> height band -1..10 m -> Euclidean clusters 0.6 m,
with the kept points moved to the reference frame by ReferencePose.to_reference (z up, ground at z = 0).
sensor_xy = the LiDAR x, y in that frame (the TF translation).

    import lidar_models as LM
    cls = LM.ClusterClassifier("lidar_cluster_cls_20261108.pt")
    names, probs = cls([world[o.point_indices] for o in objects], sensor_xy)   # one name per cluster, or "background"
    det = LM.Detector("lidar_det_20261108.pt")
    boxes = det(world, sensor_xy, score=0.3)   # rows: class id, score, x, y, z, l, w, h, yaw (reference frame)
    det.classes[int(boxes[0, 0])]
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNet(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                               nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU())
        self.h = nn.Sequential(nn.Linear(256 + 5, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, nc))

    def forward(self, x, g):
        return self.h(torch.cat([self.f(x.transpose(1, 2)).max(2).values, g], 1))


class ClusterClassifier:
    """Model A: one of the 22 classes or "background" for every cluster the team pipeline produces."""

    def __init__(self, path, device="cpu"):
        ck = torch.load(path, map_location=device)
        self.classes, self.npts, self.keep, self.dev = list(ck["classes"]), int(ck["npts"]), int(ck["keep"]), device
        self.model = PointNet(len(self.classes)).to(device).eval()
        self.model.load_state_dict(ck["model"])

    def features(self, clusters, sensor_xy):
        s = np.asarray(sensor_xy, np.float32)[:2]
        xs, gs = [], []
        for i, w in enumerate(clusters):
            w = np.asarray(w, np.float32)[:, :3]
            if len(w) > self.keep:
                w = w[np.random.default_rng(i).choice(len(w), self.keep, replace=False)]
            r = float(np.hypot(*(w[:, :2].mean(0) - s)))
            w = w - np.r_[w[:, :2].mean(0), 0.0].astype(np.float32)  # centred in x, y; z stays height above ground
            size = w.max(0) - w.min(0)
            xs.append(w[np.resize(np.arange(len(w)), self.npts)])
            gs.append([size[0], size[1], size[2], np.log1p(len(w)), r / 50.0])
        return torch.tensor(np.stack(xs)), torch.tensor(np.array(gs, np.float32))

    @torch.no_grad()
    def __call__(self, clusters, sensor_xy):
        if not len(clusters):
            return [], np.zeros((0, len(self.classes)), np.float32)
        x, g = self.features(clusters, sensor_xy)
        p = self.model(x.to(self.dev), g.to(self.dev)).softmax(1).cpu().numpy()
        return [self.classes[k] for k in p.argmax(1)], p


def _block(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class Det(nn.Module):
    def __init__(self, cin, nc):
        super().__init__()
        self.stem, self.d1, self.d2, self.d3 = _block(cin, 32), _block(32, 64, 2), _block(64, 128, 2), _block(128, 256, 2)
        self.u3, self.c3 = nn.ConvTranspose2d(256, 128, 2, 2), _block(256, 128)
        self.u2, self.c2 = nn.ConvTranspose2d(128, 64, 2, 2), _block(128, 64)
        self.hm = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(64, nc, 1))
        self.reg = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(64, 8, 1))

    def forward(self, x):
        a = self.d1(self.stem(x))
        b = self.d2(a)
        c = self.d3(b)
        b = self.c3(torch.cat([self.u3(c), b], 1))
        a = self.c2(torch.cat([self.u2(b), a], 1))
        return self.hm(a), self.reg(a)


class Detector:
    """Model B: CenterPoint-style bird's-eye detector (+-56 m grid at 0.25 m, outputs at 0.5 m)."""

    def __init__(self, path, device="cpu"):
        ck = torch.load(path, map_location=device)
        self.classes, self.dev = list(ck["classes"]), device
        self.range, self.cell, self.zb, self.stride = float(ck["range"]), float(ck["cell"]), [float(v) for v in ck["zb"]], int(ck["stride"])
        self.g = int(2 * self.range / self.cell)
        self.og = self.g // self.stride
        self.model = Det(len(self.zb) - 1 + 2, len(self.classes)).to(device).eval()
        self.model.load_state_dict(ck["model"])

    def rasterize(self, p):
        """Input grid: log point count per height slice, max height, total log count (sensor at the centre)."""
        G, nz, dev = self.g, len(self.zb) - 1, self.dev
        x = torch.zeros(1, nz + 2, G, G, device=dev)
        p = torch.as_tensor(p, device=dev)
        ix = ((p[:, 0] + self.range) / self.cell).long()
        iy = ((p[:, 1] + self.range) / self.cell).long()
        ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
        ix, iy, z = ix[ok], iy[ok], p[ok, 2]
        zb = torch.bucketize(z, torch.tensor(self.zb[1:-1], device=dev))
        cnt = torch.zeros(nz * G * G, device=dev).index_add_(0, zb * G * G + iy * G + ix, torch.ones_like(z))
        x[0, :nz] = torch.log1p(cnt.view(nz, G, G))
        cell = iy * G + ix
        mz = torch.full((G * G,), -1.0, device=dev).scatter_reduce_(0, cell, z, "amax")
        x[0, -2] = (mz.view(G, G) + 1) / 11
        x[0, -1] = torch.log1p(torch.zeros(G * G, device=dev).index_add_(0, cell, torch.ones_like(z))).view(G, G)
        return x

    def decode(self, out, score, k=120):
        phm, preg = out
        h = phm.sigmoid()
        peak = (F.max_pool2d(h, 3, 1, 1) == h).float() * h
        og, step = self.og, self.cell * self.stride
        cs = og * step / 2
        s, idx = peak[0].view(-1).topk(k)
        keep = s > score
        s, idx = s[keep], idx[keep]
        c, pix = idx // (og * og), idx % (og * og)
        iy, ix = pix // og, pix % og
        r = preg[0].view(8, -1)[:, pix]
        cx = (ix.float() + r[0]) * step - cs
        cy = (iy.float() + r[1]) * step - cs
        yaw = torch.atan2(r[6], r[7]) / 2
        return torch.stack([c.float(), s, cx, cy, r[2], r[3].exp(), r[4].exp(), r[5].exp(), yaw], 1).cpu().numpy()

    @torch.no_grad()
    def __call__(self, points_world, sensor_xy, score=0.3):
        p = np.array(points_world, np.float32)[:, :3]
        s = np.asarray(sensor_xy, np.float32)[:2]
        p[:, :2] -= s
        d = self.decode(self.model(self.rasterize(p)), score)
        d[:, 2:4] += s
        return d
