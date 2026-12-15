#!/usr/bin/env python3
"""Real-time YOLO + LiDAR check as a ROS 2 node (replay a bag with `ros2 bag play <bag> --clock`).

  source /opt/ros/humble/setup.bash
  python rt_yolo_lidar.py --model <openvino_dir or .pt> --imgsz 960 --device intel:gpu --out results

Subscribes /rgb, /point_cloud_A, /tf_static, /camera_info, /eval/scene_info, /eval/ground_truth.
Publishes /yolo_lidar/overlay (sensor_msgs/Image). The newest image is processed and older ones are dropped, so the
processed FPS and the drop count show whether it keeps up. Writes overlays, per-object rows and timing to --out.
"""
import argparse
import array
import csv
import json
import statistics as st
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from ultralytics import YOLO

ROI_LO, ROI_HI = np.array([-55.0, -35.0, -5.0]), np.array([55.0, 35.0, 15.0])
GROUND_Z, GAP, VOX = 0.08, 0.5, 0.2


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def voxel(p, size=VOX):
    if len(p) == 0:
        return p
    idx = np.floor(p / size).astype(np.int64)
    idx -= idx.min(axis=0)
    ext = idx.max(axis=0) + 1
    key = (idx[:, 0] * ext[1] + idx[:, 1]) * ext[2] + idx[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inv, p[:, i], len(cnt)) for i in range(3)]) / cnt[:, None]


def stamp_ns(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix, 1e-6)


class RT(Node):
    def __init__(self, a):
        super().__init__("yolo_lidar_rt")
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(a.model, task="detect")
        self.lock = threading.Lock()
        self.img, self.clouds, self.tf, self.K, self.ev, self.boxes, self.gt = None, deque(maxlen=3), {}, None, None, {}, {}
        self.rx_img, self.drop, self.t_inf, self.t_lid, self.t_all, self.rows, self.saved = 0, 0, [], [], [], [], 0
        self.first = None
        latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Image, "/rgb", self.on_img, 5)
        self.create_subscription(PointCloud2, "/point_cloud_A", self.on_cloud, 10)
        self.create_subscription(TFMessage, "/tf_static", self.on_tf, latched)
        self.create_subscription(CameraInfo, "/camera_info", self.on_info, 5)
        self.create_subscription(String, "/eval/scene_info", self.on_scene, latched)
        self.create_subscription(String, "/eval/scene_info", self.on_scene, 5)
        self.create_subscription(String, "/eval/ground_truth", self.on_gt, 50)
        self.pub = self.create_publisher(Image, "/yolo_lidar/overlay", 2)
        self.stop = False
        threading.Thread(target=self.loop, daemon=True).start()
        self.create_timer(5.0, self.report)

    def on_img(self, m):
        with self.lock:
            self.rx_img += 1
            if self.img is not None:
                self.drop += 1
            self.img = m

    def on_cloud(self, m):
        with self.lock:
            self.clouds.append(m)

    def on_tf(self, m):
        for t in m.transforms:
            r, q = t.transform.translation, t.transform.rotation
            self.tf[t.child_frame_id] = (quat_to_mat((q.x, q.y, q.z, q.w)), np.array([r.x, r.y, r.z]))

    def on_info(self, m):
        self.K = np.array(m.k).reshape(3, 3)

    def on_scene(self, m):
        d = json.loads(m.data)
        self.ev = d["eval_frame"]
        self.boxes = {g["object_id"]: g["box_corners_world"] for g in d["ground_truth"]}

    def on_gt(self, m):
        g = json.loads(m.data)
        self.gt[g["camera_stamp_ns"]] = g
        if len(self.gt) > 200:
            self.gt.pop(next(iter(self.gt)))

    def cloud_world(self, msgs):
        Rs, Ts = self.tf["OS1_A"]
        parts = []
        for m in msgs:
            names = {f.name: f.offset for f in m.fields}
            dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [names["x"], names["y"], names["z"]], "itemsize": m.point_step})
            a = np.frombuffer(m.data, dt)
            parts.append(np.column_stack((a["x"], a["y"], a["z"])).astype(np.float64))
        P = np.concatenate(parts)
        P = P[np.isfinite(P).all(1) & (np.abs(P).sum(1) > 0.01)]
        P = voxel(P[((P >= ROI_LO) & (P <= ROI_HI)).all(1)])
        W = P @ Rs.T + Ts
        return W[np.abs(W[:, 2]) >= GROUND_Z] if len(W) else W

    def project(self, W):
        Rc, Tc = self.tf["camera_A"]
        pc = (W - Tc) @ Rc  # camera_A: x right, y up, looks along -z
        z = -pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.K[0, 0] * pc[:, 0] / z + self.K[0, 2], -self.K[1, 1] * pc[:, 1] / z + self.K[1, 2], z

    def loop(self):
        while not self.stop and rclpy.ok():
            with self.lock:
                m, self.img = self.img, None
                clouds = list(self.clouds)
            if m is None or "OS1_A" not in self.tf or "camera_A" not in self.tf or self.K is None or self.ev is None or not clouds:
                time.sleep(0.002)
                continue
            self.process(m, clouds)

    def process(self, m, clouds):
        t0 = time.perf_counter()
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        res = self.model.predict(rgb[..., ::-1], imgsz=self.a.imgsz, conf=self.a.conf, device=self.a.device or None, verbose=False)[0]
        t1 = time.perf_counter()
        W = self.cloud_world(clouds)
        ev = self.ev
        E = np.column_stack((ev["dx"] * (W[:, 0] - ev["ox"]), ev["sy"] * (W[:, 1] - ev["oy"]))) if len(W) else np.zeros((0, 2))
        Ts = self.tf["OS1_A"][1]
        sxy = np.array([ev["dx"] * (Ts[0] - ev["ox"]), ev["sy"] * (Ts[1] - ev["oy"])])
        u, v, z = self.project(W) if len(W) else (np.zeros(0),) * 3
        dets = []
        for c, cf, xy in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy):
            x0, y0, x1, y1 = map(float, xy)
            est = None
            mask = (z > 0.1) & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
            if mask.sum() >= 2:
                sel = E[mask]
                r = np.linalg.norm(sel - sxy, axis=1)
                o = np.argsort(r)
                groups = np.split(o, np.where(np.diff(r[o]) > GAP)[0] + 1)
                need = max(3, 0.1 * len(o))  # nearest cluster with enough points: the wall behind a thin object has more
                g = sel[next((k for k in groups if len(k) >= need), max(groups, key=len))]
                est = (float(np.median(g[:, 0])), float(np.median(g[:, 1])))
            dets.append((self.model.names[int(c)], float(cf), (x0, y0, x1, y1), est))
        t2 = time.perf_counter()
        self.t_inf.append(t1 - t0)
        self.t_lid.append(t2 - t1)
        vis = rgb[..., ::-1].copy()
        for name, cf, b, est in dets:
            p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
            cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
            txt = f"{name} {cf:.2f}" + (f" x={est[0]:.1f} y={est[1]:.1f}" if est else "")
            cv2.putText(vis, txt, (p1[0], max(p1[1] - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        fps = len(self.t_all) / max(sum(self.t_all), 1e-6) if self.t_all else 0.0
        cv2.putText(vis, f"{fps:.1f} FPS  yolo {1000 * (t1 - t0):.0f} ms  lidar {1000 * (t2 - t1):.0f} ms", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        o = Image()
        o.header, o.height, o.width, o.encoding, o.step = m.header, vis.shape[0], vis.shape[1], "bgr8", vis.shape[1] * 3
        o.data = array.array("B", vis.tobytes())  # plain bytes cost 400 ms per frame in rclpy's uint8[] check
        self.pub.publish(o)
        g = self.gt.get(stamp_ns(m.header))
        if g and g.get("measurement_state") == "MEASURING":
            self.score(g, dets)
        if self.first is None:
            self.first = time.perf_counter()
        n = len(self.t_all)
        if n % self.a.save_every == 0 and self.saved < self.a.max_saved:
            cv2.imwrite(str(self.out / f"rt_{self.saved:03d}.jpg"), cv2.resize(vis, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 88])
            self.saved += 1
        self.t_all.append(time.perf_counter() - t0)

    def score(self, g, dets):
        Rc, Tc = self.tf["camera_A"]
        ev = self.ev
        for o in g["objects"]:
            cw = np.asarray(o.get("box_corners_world") or self.boxes.get(o["object_id"]), float)
            u, v, z = self.project(cw)
            if (z <= 0.3).any():
                continue
            b = (max(u.min(), 0), max(v.min(), 0), min(u.max(), 1920), min(v.max(), 1080))
            if b[2] - b[0] < 5 or b[3] - b[1] < 5:
                continue
            best, hit = 0.3, None
            for d in dets:
                ov = iou(b, d[2])
                if ov > best:
                    best, hit = ov, d
            ct = cw.mean(0)
            gx, gy = ev["dx"] * (ct[0] - ev["ox"]), ev["sy"] * (ct[1] - ev["oy"])
            self.rows.append(dict(stamp=g["camera_stamp_ns"], cls=o["object_class"], gt_x=round(gx, 2), gt_y=round(gy, 2), found=hit is not None,
                                  pred=hit[0] if hit else "", err_x=round(hit[3][0] - gx, 2) if hit and hit[3] else "", err_y=round(hit[3][1] - gy, 2) if hit and hit[3] else ""))

    def summary(self):
        d = dict(images_received=self.rx_img, processed=len(self.t_all), dropped=self.drop)
        if self.t_all:
            d.update(fps=round(len(self.t_all) / sum(self.t_all), 2), yolo_ms=round(1000 * st.median(self.t_inf), 1), lidar_ms=round(1000 * st.median(self.t_lid), 1), total_ms=round(1000 * st.median(self.t_all), 1))
        e = sorted(abs(r["err_x"]) for r in self.rows if r["err_x"] != "")
        if self.rows:
            d.update(objects=len(self.rows), found=round(sum(r["found"] for r in self.rows) / len(self.rows), 3))
        if e:
            d.update(x_err_median=round(st.median(e), 2), x_err_p90=round(e[int(len(e) * 0.9)], 2))
        return d

    def report(self):
        if self.t_all:
            self.get_logger().info(json.dumps(self.summary()))

    def finish(self):
        self.stop = True
        json.dump(self.summary(), open(self.out / "summary.json", "w"), indent=1)
        if self.rows:
            with open(self.out / "rows.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(self.rows[0]))
                w.writeheader()
                w.writerows(self.rows)
        print(json.dumps(self.summary()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="intel:gpu", help="intel:gpu, intel:cpu, 0, cpu ...; empty for the default")
    ap.add_argument("--out", default="results")
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-saved", type=int, default=30)
    a = ap.parse_args()
    rclpy.init()
    n = RT(a)
    ex = MultiThreadedExecutor(4)
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        n.finish()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
