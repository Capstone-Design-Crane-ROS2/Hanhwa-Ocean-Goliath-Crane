#!/usr/bin/env python3
"""ROS2 overlay node: draw /fusion/objects on the camera image (system Python).

Inputs:  /rgb, /fusion/objects, /camera_info, TF world -> camera_A at each
         image stamp (fusion/tf_lookup.py rule, tf_max_latest_age_s 0.1)
Output:  /fusion/overlay  sensor_msgs/Image bgr8, scaled (default 0.5 ->
         960x540), header = the /rgb header
Optional: save_dir -> one JPEG per drawn frame (for the demo video).
risk_band (default true): a band with the latest /risk/state level, its
object, distance from the crane front and time to collision is added above
the image (fusion/risk_band.py; the image grows by the band height, 12 %).
risk_band:=false gives the previous image.
Labels show each object's front_distance_m from the fusion node (no crane
geometry here).

stabilize (default false; the demo window passes true): steadier screen,
fusion/overlay_hold.py. In a camera_only / lidar_only frame the fused
objects of the last full frame (at most hold_s = 0.5 s before, sensor time)
are drawn again, dimmed and marked "(held)", in place of the same objects of
this frame (same LiDAR track id, /lidar/objects, or overlapping box); a
timeout frame shows the previous image again with a small note; the first
warmup_s = 2 s of playback show "준비 중". /fusion/objects is not changed.
draw_log (default ""): one JSON line per published image (stamp, status,
plan, drawn objects) for checks.

The latest images are kept by stamp (max 40); a fusion frame is drawn when
its camera image is available. This node is for display only; it is not part
of the measured pipeline (the extra /rgb subscriber costs CPU), so measured
runs start without it.

Run: python3 fusion/fusion_overlay_node.py [--ros-args -p save_dir:=DIR]
"""

import array
import json
import signal
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import rclpy
import tf2_ros
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from overlay import draw_frame, draw_notice  # noqa: E402
from overlay_hold import OverlayHold  # noqa: E402
from risk_band import draw_risk_band  # noqa: E402
from projection import Camera  # noqa: E402
from tf_lookup import lookup_at, pose_parts  # noqa: E402


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def header_lines(frame, note=""):
    t = frame.get("timing", {})
    lines = [f"stamp {frame['camera_stamp_ns'] / 1e9:.3f}  {frame['status']}"
             + (f"  ({note})" if note else "")]
    rx, pub = t.get("camera_rx_wall_ns"), t.get("fusion_pub_wall_ns")
    if rx and pub:
        lines.append(f"latency {(pub - rx) / 1e6:.0f} ms  "
                     f"fusion {t.get('fusion_ms', 0):.1f} ms")
    src = {}
    for o in frame["objects"]:
        src[o["source"]] = src.get(o["source"], 0) + 1
    lines.append(" ".join(f"{k} {v}" for k, v in sorted(src.items())))
    return lines


class FusionOverlayNode(Node):

    def __init__(self):
        super().__init__("fusion_overlay_node")
        self.scale = float(self.declare_parameter("scale", 0.5).value)
        self.save_dir = self.declare_parameter("save_dir", "").value
        if self.save_dir:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
        self.tf_max_age = float(
            self.declare_parameter("tf_max_latest_age_s", 0.1).value)
        self.risk_band = bool(self.declare_parameter("risk_band", True).value)
        # clean (demo screen): short Korean labels only, no debug text
        self.clean = bool(self.declare_parameter("clean", False).value)
        self.risk_state = None
        self.images = OrderedDict()
        self.waiting = OrderedDict()
        self.K = self.wh = None
        self.no_tf = 0
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Image, "/rgb", self.on_image, qos)
        self.create_subscription(String, "/fusion/objects", self.on_fusion,
                                 QoSProfile(history=HistoryPolicy.KEEP_LAST,
                                            depth=30,
                                            reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(CameraInfo, "/camera_info", self.on_info, 5)
        if self.risk_band:
            self.create_subscription(String, "/risk/state", self.on_risk, 10)
        self.pub = self.create_publisher(Image, "/fusion/overlay", 2)
        self.drawn = 0
        self.draw_ms = []
        self.stabilize = bool(self.declare_parameter("stabilize", False).value)
        self.hold = OverlayHold(
            float(self.declare_parameter("hold_s", 0.5).value),
            float(self.declare_parameter("warmup_s", 2.0).value))
        self.tracks = OrderedDict()   # LiDAR stamp -> {object id: track id}
        self.last_vis = None
        self.plans = {}
        if self.stabilize:
            self.create_subscription(String, "/lidar/objects", self.on_objects,
                                     QoSProfile(history=HistoryPolicy.KEEP_LAST,
                                                depth=30,
                                                reliability=ReliabilityPolicy.RELIABLE))
        log = self.declare_parameter("draw_log", "").value
        self.draw_log = open(log, "a") if log else None

    def on_objects(self, msg):
        data = json.loads(msg.data)
        self.tracks[int(data["stamp_ns"])] = {
            o["id"]: o.get("track_id") for o in data.get("objects", [])}
        while len(self.tracks) > 60:
            self.tracks.popitem(last=False)

    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.wh = (msg.width, msg.height)

    def on_risk(self, msg):
        # Latest state (LiDAR stamps differ from camera stamps; the band
        # shows the level the risk node published last).
        self.risk_state = json.loads(msg.data)

    def get_camera(self, stamp):
        """Camera at the image stamp (fusion node's TF rule), or None: then
        lidar_only objects are listed in the side panel only."""
        if self.K is None:
            return None
        try:
            stamped, _ = lookup_at(self.tf_buffer, "world", "camera_A",
                                   stamp, self.tf_max_age)
        except tf2_ros.TransformException:
            self.no_tf += 1
            return None
        return Camera.from_tf(self.K, *self.wh, *pose_parts(stamped))

    def on_image(self, msg):
        stamp = stamp_ns(msg.header)
        self.images[stamp] = msg
        while len(self.images) > 40:
            self.images.popitem(last=False)
        if stamp in self.waiting:
            self.draw(msg, self.waiting.pop(stamp))

    def on_fusion(self, msg):
        frame = json.loads(msg.data)
        stamp = frame["camera_stamp_ns"]
        if stamp in self.images:
            self.draw(self.images[stamp], frame)
        else:
            self.waiting[stamp] = frame
            while len(self.waiting) > 40:
                self.waiting.popitem(last=False)

    def draw(self, img_msg, frame):
        start = time.perf_counter()
        img = np.frombuffer(img_msg.data, np.uint8).reshape(
            img_msg.height, img_msg.step // 3, 3)[:, :img_msg.width]
        bgr = img[:, :, ::-1] if img_msg.encoding == "rgb8" else img
        plan = None
        if self.stabilize:
            plan = self.hold.plan(
                frame, self.tracks.get(frame.get("lidar_stamp_ns") or -1))
            self.plans[plan.kind] = self.plans.get(plan.kind, 0) + 1
        if plan is None or plan.kind == "draw":
            objects = frame["objects"] if plan is None else plan.objects
            vis = draw_frame(np.ascontiguousarray(bgr), objects,
                             self.get_camera(frame["camera_stamp_ns"]),
                             header_lines(frame, plan.note if plan else ""),
                             self.scale, clean=self.clean)
        elif plan.kind == "keep" and self.last_vis is not None:
            vis = self.last_vis.copy()
            if not self.clean:
                cv2.putText(vis, f"{frame['camera_stamp_ns'] / 1e9:.3f} timeout "
                            "- previous image", (8, vis.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200),
                            1, cv2.LINE_AA)
        else:   # warmup, or timeout before anything was drawn
            vis = draw_frame(np.ascontiguousarray(bgr), [], None,
                             header_lines(frame, plan.note), self.scale,
                             clean=self.clean)
            if plan.kind == "warmup":
                draw_notice(vis, "준비 중", "재생 시작 직후 2초")
        if plan is not None and plan.kind == "draw":
            self.last_vis = vis.copy()
        if self.risk_band:
            band = np.zeros((max(28, int(vis.shape[0] * 0.12)), vis.shape[1],
                             3), np.uint8)
            vis = np.vstack([draw_risk_band(band, self.risk_state,
                                            height_frac=1.0), vis])
        out = Image()
        out.header = img_msg.header
        out.height, out.width = vis.shape[:2]
        out.encoding, out.step = "bgr8", vis.shape[1] * 3
        data = array.array("B")
        data.frombytes(vis.tobytes())
        out.data = data
        self.pub.publish(out)
        if self.save_dir:
            cv2.imwrite(str(Path(self.save_dir) / f"{frame['camera_stamp_ns']}.jpg"),
                        vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.drawn += 1
        self.draw_ms.append((time.perf_counter() - start) * 1e3)
        if self.draw_log:
            shown = frame["objects"] if plan is None else (
                plan.objects if plan.kind == "draw" else [])
            self.draw_log.write(json.dumps({
                "stamp": frame["camera_stamp_ns"], "status": frame["status"],
                "plan": plan.kind if plan else "plain",
                "held": plan.held if plan else 0,
                "objects": [[o["source"], o["class"], bool(o.get("held")),
                             o.get("lidar_ids"), o.get("box_xyxy"),
                             o.get("center_raw_world")] for o in shown]}) + "\n")
            self.draw_log.flush()

    def report(self):
        if self.draw_ms:
            self.get_logger().info(
                f"drawn {self.drawn}, draw p50 {np.median(self.draw_ms):.1f} ms, "
                f"no camera TF {self.no_tf}"
                + (f", stabilize {self.plans}" if self.stabilize else ""))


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
        node = FusionOverlayNode()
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
