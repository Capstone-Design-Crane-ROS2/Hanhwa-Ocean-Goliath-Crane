"""Feasibility check: LiDAR -> camera projection + box-based distance, using GT 2D boxes
as a stand-in for YOLO. Re-implements ROI / voxel / approximate ground locally; reads bags
read-only and writes only to the output directory given on the command line."""
import csv
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from bagread import *  # noqa

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

ROI_LO = np.array([-50.0, -30.0, -5.0])
ROI_HI = np.array([50.0, 30.0, 15.0])
GROUND_T = 0.08
OVERLAY = {"x030.0m", "x050.0m", "x005.0m", "cap07", "s00_yaw000"}


def voxel(p, size=0.2):
    idx = np.floor(p / size).astype(np.int64)
    idx -= idx.min(axis=0)
    ext = idx.max(axis=0) + 1
    key = (idx[:, 0] * ext[1] + idx[:, 1]) * ext[2] + idx[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inv, p[:, i], len(cnt)) for i in range(3)]) / cnt[:, None]


def obb_mask(world, c, margin=0.1):
    c = np.asarray(c)
    o = c[0]
    mask = np.ones(len(world), dtype=bool)
    for e in (c[1] - o, c[3] - o, c[4] - o):
        L = np.linalg.norm(e)
        s = (world - o) @ (e / L)
        mask &= (s >= -margin) & (s <= L + margin)
    return mask


def choose_cluster(depth, gap=0.5):
    """Largest depth-gap cluster among the points in a box; returns index array."""
    order = np.argsort(depth)
    d = depth[order]
    cuts = np.where(np.diff(d) > gap)[0] + 1
    groups = np.split(order, cuts)
    return max(groups, key=len)


class Cam:
    def __init__(self, tfs, ci):
        self.Rc = quat_to_R(tfs["camera_A"]["q_xyzw"])
        self.tc = np.array(tfs["camera_A"]["t"])
        self.fx, self.fy, self.cx, self.cy = ci["k"][0], ci["k"][4], ci["k"][2], ci["k"][5]
        self.w, self.h = ci["w"], ci["h"]

    def project(self, world):
        pc = (world - self.tc) @ self.Rc  # R^T (p - t)
        opt = pc * np.array([1.0, -1.0, -1.0])
        z = opt[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * opt[:, 0] / z + self.cx
            v = self.fy * opt[:, 1] / z + self.cy
        return u, v, z


def process_frame(frame, scans, cam, Rs, ts, ev, corners_lookup, bag_name, writer, img=None):
    pts = np.concatenate([scans[s] for s in frame["lidar_stamps_ns"]]).astype(np.float64)
    to_world = lambda p: p @ Rs.T + ts
    stages = {}
    stages["raw"] = pts
    roi = pts[((pts >= ROI_LO) & (pts <= ROI_HI)).all(axis=1)]
    stages["roi"] = roi
    vox = voxel(roi)
    stages["voxel"] = vox
    vw = to_world(vox)
    final = vw[np.abs(vw[:, 2]) >= GROUND_T]
    # same cloud without the ROI step, to isolate the effect of ROI
    v2 = to_world(voxel(pts))
    noroi = v2[np.abs(v2[:, 2]) >= GROUND_T]
    raw_w = to_world(pts)
    roi_w = to_world(roi)

    eval_xy = lambda w: np.column_stack((ev["dx"] * (w[:, 0] - ev["ox"]), ev["sy"] * (w[:, 1] - ev["oy"])))

    for name, cloud in (("final", final), ("noroi", noroi)):
        u, v, z = cam.project(cloud)
        for obj in frame["objects"]:
            corners = obj.get("box_corners_world") or corners_lookup[obj["object_id"]]
            cw = np.asarray(corners)
            cu, cv_, cz = cam.project(cw)
            in_front = bool((cz > 0.1).all())
            row = {"bag": bag_name, "frame": frame.get("measurement_frame_index"), "cloud": name,
                   "object": obj["object_id"], "label": obj["label"],
                   "gt_x": obj["ground_truth"]["x"], "gt_y": obj["ground_truth"]["y"], "in_front": in_front}
            center = cw.mean(axis=0)
            gc = eval_xy(center[None])[0]
            row["gc_x"], row["gc_y"] = round(gc[0], 3), round(gc[1], 3)
            row["n3d_raw"] = int(obb_mask(raw_w, cw).sum())
            row["n3d_roi"] = int(obb_mask(roi_w, cw).sum())
            row["n3d_final"] = int(obb_mask(final, cw).sum())
            row["n3d_noroi"] = int(obb_mask(noroi, cw).sum())
            if in_front:
                x0, x1 = np.clip([cu.min(), cu.max()], 0, cam.w)
                y0, y1 = np.clip([cv_.min(), cv_.max()], 0, cam.h)
                vis = x1 > x0 and y1 > y0
            else:
                vis = False
            row["visible"] = bool(vis)
            if vis:
                row["box_px_w"], row["box_px_h"] = round(float(x1 - x0), 1), round(float(y1 - y0), 1)
                m = (z > 0.1) & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
                row["n2d"] = int(m.sum())
                if m.sum():
                    sel = cloud[m]
                    # depth = range in the eval XY plane from the sensor
                    rng = np.linalg.norm(sel[:, :2] - ts[:2], axis=1)
                    idx = choose_cluster(rng)
                    ex = eval_xy(sel)
                    row["n_cluster"] = len(idx)
                    row["est_x_all"] = round(float(np.median(ex[:, 0])), 3)
                    row["est_x"] = round(float(np.median(ex[idx, 0])), 3)
                    row["est_y"] = round(float(np.median(ex[idx, 1])), 3)
                    row["near_x"] = round(float(ex[idx, 0].min()), 3)
                    # fraction of the selected cluster that truly lies on the object
                    on = obb_mask(sel[idx], cw)
                    row["cluster_on_obj"] = round(float(on.mean()), 3)
            writer.writerow(row)

    if img is not None:
        u, v, z = cam.project(final)
        vis = img[:, :, ::-1].copy()
        m = (z > 0.1) & (u >= 0) & (u < cam.w) & (v >= 0) & (v < cam.h)
        d = np.linalg.norm(final[m][:, :2] - ts[:2], axis=1)
        col = cv2.applyColorMap(np.uint8(np.clip(d / 60 * 255, 0, 255)).reshape(-1, 1), cv2.COLORMAP_TURBO)
        for (a, b), c in zip(zip(u[m].astype(int), v[m].astype(int)), col[:, 0]):
            cv2.circle(vis, (int(a), int(b)), 2, tuple(int(x) for x in c), -1)
        for obj in frame["objects"]:
            cw = np.asarray(obj.get("box_corners_world") or corners_lookup[obj["object_id"]])
            cu, cv_, cz = cam.project(cw)
            if (cz > 0.1).all():
                cv2.rectangle(vis, (int(cu.min()), int(cv_.min())), (int(cu.max()), int(cv_.max())), (0, 255, 0), 2)
        cv2.imwrite(str(OUT / f"overlay_{bag_name}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])


def run_bag(bag_dir, writer, n_frames):
    gt = json.load(open(bag_dir / "gt.json", encoding="utf-8"))
    ev = gt["eval_frame"]
    corners = {o["object_id"]: o["box_corners_world"] for o in gt["ground_truth"]}
    con, topics = open_bag(bag_dir / "bag")
    tfs, ci = load_static(con, topics)
    cam = Cam(tfs, ci)
    Rs, ts = quat_to_R(tfs["OS1_A"]["q_xyzw"]), np.array(tfs["OS1_A"]["t"])
    frames = [f for f in load_gt_frames(con, topics) if f.get("measurement_state") == "MEASURING"]
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).astype(int)]
    need = {s for f in picks for s in f["lidar_stamps_ns"]}
    scans = {}
    for _, buf in msgs(con, topics, "/point_cloud_A"):
        c = Cdr(buf)
        st = c.header()[0]
        if st in need:
            scans[st] = decode_cloud(buf)[3]
    want_overlay = any(k in bag_dir.name for k in OVERLAY)
    imgs = {}
    if want_overlay:
        target = picks[len(picks) // 2]["camera_stamp_ns"]
        for _, buf in msgs(con, topics, "/rgb"):
            if Cdr(buf).header()[0] == target:
                imgs[target] = decode_image(buf)[3].copy()
                break
    done = 0
    skipped = 0
    for f in picks:
        if any(s not in scans for s in f["lidar_stamps_ns"]):
            skipped += 1
            continue
        process_frame(f, scans, cam, Rs, ts, ev, corners, bag_dir.name, writer, imgs.get(f["camera_stamp_ns"]))
        done += 1
    print(f"{bag_dir.name}: frames={done} skipped={skipped} measuring={len(frames)}", flush=True)
    con.close()


FIELDS = ["bag", "frame", "cloud", "object", "label", "gt_x", "gt_y", "gc_x", "gc_y", "in_front", "visible",
          "box_px_w", "box_px_h", "n3d_raw", "n3d_roi", "n3d_final", "n3d_noroi", "n2d", "n_cluster",
          "est_x_all", "est_x", "est_y", "near_x", "cluster_on_obj"]
with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, FIELDS)
    w.writeheader()
    for scen, n in (("S2_거리스윕_3명", 3), ("S4_차량방향_8방향", 2), ("S1a_클래스갤러리_차량", 2),
                    ("S1b_클래스갤러리_소품", 2), ("S7_트럭횡단", 15)):
        for d in sorted((ROOT / scen).iterdir()):
            if (d / "gt.json").exists():
                run_bag(d, w, n)
                fh.flush()
print("DONE", flush=True)
