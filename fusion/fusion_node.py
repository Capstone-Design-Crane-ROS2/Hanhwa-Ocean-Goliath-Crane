#!/usr/bin/env python3
"""ROS2 camera-LiDAR fusion node (system Python).

Inputs
    /camera/detections      String JSON camera-detections-v1 (camera node)
    /lidar/merge_sync       String JSON {camera_stamp_ns, lidar_stamps_ns}
    /lidar/objects          String JSON lidar-objects-v1 (team object node)
    /lidar/objects/points   PointCloud2 x, y, z, object_id (team object node)
    /camera_info, TF world -> camera_A and world -> OS1_A (/tf_static or
                            /tf), looked up per frame: camera_A at the
                            camera stamp (projection), OS1_A at the LiDAR
                            stamp (points, crane pose); fusion/tf_lookup.py
                            rule (exact, else latest within
                            tf_max_latest_age_s, else the frame is published
                            as timeout, reason "no tf")
Outputs
    /fusion/objects         String JSON fusion-objects-v1 (fusion_messages.py)
    /fusion/markers         MarkerArray in "world" for RViz2

Frames are joined by camera stamp (frame_sync.FrameAssembler) and fused by
fusion_core.fuse_frame. Only world, OS1_A and camera_A are used; no /eval
topic is read. Every joined frame is published, also camera_only /
lidar_only / timeout ones, so a consumer sees every camera stamp.

Times: perf_counter for processing; wall clock (time.time_ns) for latency,
comparable with the camera node's rx_wall_ns on the same machine.

Crane front, monitoring zone and crane mask (fusion/crane_site.py): from
system_params_file (the launch passes its params_file, the LiDAR nodes'
config/system/<dataset>.yaml), moved with the crane pose at the LiDAR stamp
when its crane.motion_source is "tf"; empty = the fixed 1st dataset values
of config/fusion/zone.yaml and crane_mask.yaml (standalone runs).

Parameters: system_params_file (""), class_sizes_file
(config/fusion/class_sizes.yaml), tuning_file, tf_max_latest_age_s (0.1),
conf, max_wait_s, max_frames, world_frame, camera_frame, lidar_frame,
stats_file.

Run (system python3, ROS_DOMAIN_ID=11):
    python3 fusion/fusion_node.py [--ros-args
        -p system_params_file:=config/system/dataset_20261122.yaml
        -p stats_file:=/path/stats.json]
"""

import json
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import rclpy
import tf2_ros
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, PointCloud2
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from correction import DEFAULT_SIZES, load_class_sizes  # noqa: E402
from detections import decode_frame  # noqa: E402
from frame_sync import FrameAssembler  # noqa: E402
from fusion_core import (  # noqa: E402
    FusionConfig, apply_tuning, fuse_frame, load_tuning, object_to_dict)
from fusion_messages import frame_to_json, frame_to_markers  # noqa: E402
from object_estimator import ReferencePose  # noqa: E402
from projection import Camera  # noqa: E402
from crane_site import Site, crane_pose  # noqa: E402
from tf_lookup import EXACT, LATEST, lookup_at, pose_parts  # noqa: E402


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def labeled_points(msg):
    """{object_id: (n, 3) float32 OS1_A} from /lidar/objects/points."""
    fields = {f.name: f.offset for f in msg.fields}
    if msg.width * msg.height == 0:
        return {}
    dtype = np.dtype({"names": ["x", "y", "z", "object_id"],
                      "formats": ["<f4", "<f4", "<f4", "<u4"],
                      "offsets": [fields["x"], fields["y"], fields["z"],
                                  fields["object_id"]],
                      "itemsize": msg.point_step})
    data = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
    xyz = np.column_stack([data["x"], data["y"], data["z"]])
    ids = data["object_id"]
    order = np.argsort(ids, kind="stable")
    uniq, start = np.unique(ids[order], return_index=True)
    groups = np.split(order, start[1:])
    return {int(u): xyz[g] for u, g in zip(uniq, groups)}


def summary(values):
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "p50": round(float(np.percentile(v, 50)), 2),
            "p95": round(float(np.percentile(v, 95)), 2),
            "max": round(float(v.max()), 2)}


class FusionNode(Node):

    def __init__(self):
        super().__init__("fusion_node")
        p = self.declare_parameter
        self.conf = float(p("conf", 0.25).value)
        self.world_frame = p("world_frame", "world").value
        self.camera_frame = p("camera_frame", "camera_A").value
        self.lidar_frame = p("lidar_frame", "OS1_A").value
        self.stats_file = p("stats_file", "").value
        max_wait = float(p("max_wait_s", 0.5).value)
        max_frames = int(p("max_frames", 30).value)

        self.tf_max_age = float(p("tf_max_latest_age_s", 0.1).value)
        sizes_file = p("class_sizes_file", str(DEFAULT_SIZES)).value
        system_file = p("system_params_file", "").value
        self.site = (Site.from_system_params(system_file) if system_file
                     else Site.legacy())
        static = None if self.site.moving else self.site.at()

        sizes, entries = load_class_sizes(sizes_file)
        self.config = FusionConfig(
            class_sizes=sizes,
            zone=static.zone if static else None,
            crane_mask=static.crane_mask if static else None,
            front=static.front if static else None,
            conf_threshold=self.conf,
            aabb_references={c: tuple(e["reference_catalog"][:2])
                             for c, e in entries.items()
                             if "reference_catalog" in e})
        tuning_file = p("tuning_file", "").value
        self.config = apply_tuning(
            self.config, load_tuning(tuning_file) if tuning_file
            else load_tuning())
        self.assembler = FrameAssembler(max_wait, max_frames)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.K = None
        self.image_wh = None
        self.tf_counts = {EXACT: 0, LATEST: 0, "no_tf": 0}

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=30,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/camera/detections",
                                 self.on_detections, qos)
        self.create_subscription(String, "/lidar/merge_sync", self.on_sync, qos)
        self.create_subscription(String, "/lidar/objects", self.on_objects, qos)
        self.create_subscription(PointCloud2, "/lidar/objects/points",
                                 self.on_points, qos)
        self.create_subscription(CameraInfo, "/camera_info", self.on_info, 5)
        self.pub = self.create_publisher(String, "/fusion/objects", qos)
        self.marker_pub = self.create_publisher(MarkerArray, "/fusion/markers",
                                                qos)
        self.create_timer(0.02, self.flush)

        self.times = {"fusion_ms": [], "callback_ms": [], "latency_ms": [],
                      "camera_path_ms": [], "lidar_path_ms": []}
        self.published = 0
        self.no_calibration = 0
        self.get_logger().info(
            f"fusion node started, conf {self.conf}, max_wait {max_wait}s, "
            f"class sizes {sizes_file}, {self.site.describe()}")

    # ---- inputs ---------------------------------------------------------------
    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.image_wh = (msg.width, msg.height)

    def on_detections(self, msg):
        data = decode_frame(msg.data)
        self.assembler.add_detections(data["stamp_ns"], data, time.time())
        self.flush()

    def on_sync(self, msg):
        data = json.loads(msg.data)
        self.assembler.add_sync(data["camera_stamp_ns"],
                                data["lidar_stamps_ns"][-1], time.time())
        self.flush()

    def on_objects(self, msg):
        data = json.loads(msg.data)
        self.assembler.add_objects(data["stamp_ns"], data, time.time())
        self.flush()

    def on_points(self, msg):
        self.assembler.add_points(stamp_ns(msg.header), labeled_points(msg),
                                  time.time())
        self.flush()

    # ---- calibration ----------------------------------------------------------
    def lookup(self, child, stamp):
        stamped, kind = lookup_at(self.tf_buffer, self.world_frame, child,
                                  stamp, self.tf_max_age)
        self.tf_counts[kind] += 1
        return pose_parts(stamped)

    def calibration(self, frame):
        """(camera, lidar_pose, FusionConfig) for one frame, or the reason
        string ("no calibration": no camera_info yet; "no tf")."""
        if self.K is None:
            return "no calibration"
        lidar_stamp = frame.lidar_stamp or frame.camera_stamp
        try:
            camera = Camera.from_tf(self.K, *self.image_wh,
                                    *self.lookup(self.camera_frame,
                                                 frame.camera_stamp))
            lidar_pose = ReferencePose(*self.lookup(self.lidar_frame,
                                                    lidar_stamp))
            config = self.config
            if self.site.moving:
                crane = self.site.crane_frame
                pose = lidar_pose if crane in ("", self.lidar_frame) \
                    else ReferencePose(*self.lookup(crane, lidar_stamp))
                site = self.site.at(crane_pose(pose))
                config = replace(config, zone=site.zone,
                                 crane_mask=site.crane_mask, front=site.front)
        except tf2_ros.TransformException:
            self.tf_counts["no_tf"] += 1
            return "no tf"
        return camera, lidar_pose, config

    # ---- fusion ---------------------------------------------------------------
    def flush(self):
        for frame in self.assembler.poll(time.time()):
            self.process(frame)

    def process(self, frame):
        start = time.perf_counter()
        objects, counts = [], {}
        if frame.status != "timeout":
            calib = self.calibration(frame)
            if isinstance(calib, str):
                if calib == "no calibration":
                    self.no_calibration += 1
                frame.status, frame.reason = "timeout", calib
            else:
                camera, lidar_pose, config = calib
                dets = frame.detections["detections"] if frame.detections \
                    else []
                lidar = frame.objects["objects"] if frame.objects else []
                points = frame.points or {}
                ids = [o["id"] for o in lidar if o["id"] in points]
                result = fuse_frame([points[i] for i in ids], ids, dets,
                                    camera, lidar_pose, config)
                objects = [object_to_dict(o) for o in result.objects]
                counts = result.counts
        fusion_ms = (time.perf_counter() - start) * 1e3

        timing = {"fusion_ms": round(fusion_ms, 2)}
        det_timing = (frame.detections or {}).get("timing", {})
        if det_timing:
            timing["camera_rx_wall_ns"] = det_timing.get("rx_wall_ns")
            timing["det_pub_wall_ns"] = det_timing.get("pub_wall_ns")
        if "detections" in frame.walls:
            timing["det_rx_wall_ns"] = int(frame.walls["detections"] * 1e9)
        lidar_walls = [frame.walls[k] for k in ("objects", "points")
                       if k in frame.walls]
        if lidar_walls:
            timing["lidar_rx_wall_ns"] = int(max(lidar_walls) * 1e9)
        pub_wall = time.time_ns()
        timing["fusion_pub_wall_ns"] = pub_wall
        if frame.reason:
            timing["reason"] = frame.reason

        self.pub.publish(String(data=frame_to_json(
            frame.camera_stamp, frame.lidar_stamp, frame.status, objects,
            counts, timing)))
        self.marker_pub.publish(frame_to_markers(frame.camera_stamp, objects))
        self.published += 1

        self.times["fusion_ms"].append(fusion_ms)
        self.times["callback_ms"].append((time.perf_counter() - start) * 1e3)
        rx = timing.get("camera_rx_wall_ns")
        if rx:
            if frame.status == "full":
                self.times["latency_ms"].append((pub_wall - rx) / 1e6)
            if timing.get("det_pub_wall_ns"):
                self.times["camera_path_ms"].append(
                    (timing["det_pub_wall_ns"] - rx) / 1e6)
            if timing.get("lidar_rx_wall_ns"):
                self.times["lidar_path_ms"].append(
                    (timing["lidar_rx_wall_ns"] - rx) / 1e6)

    def report(self):
        for frame in self.assembler.poll(time.time() + 1e6):  # drain
            self.process(frame)
        data = {"node": "fusion_node", "published": self.published,
                "status_counts": self.assembler.counts,
                "no_calibration": self.no_calibration,
                "tf_lookups": self.tf_counts,
                "times_ms": {k: summary(v) for k, v in self.times.items()}}
        self.get_logger().info(json.dumps(data))
        if self.stats_file:
            Path(self.stats_file).parent.mkdir(parents=True, exist_ok=True)
            with open(self.stats_file, "w", encoding="utf8") as handle:
                json.dump(data, handle, indent=1)


def main():
    # SIGINT / SIGTERM only set a flag; the loop stops between callbacks,
    # then report() and shutdown run with a valid context. rclpy's handler
    # (context shut down while a callback publishes) and a KeyboardInterrupt
    # raised inside rclpy's C++ calls ("Unable to convert call argument")
    # both printed tracebacks when a run was stopped during playback (demo
    # window 정지, 2026-12-06).
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    node = None
    try:
        node = FusionNode()
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        while not stop.is_set() and rclpy.ok():
            executor.spin_once(timeout_sec=0.1)
    except ExternalShutdownException:
        pass
    finally:
        if node is not None:
            node.report()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
