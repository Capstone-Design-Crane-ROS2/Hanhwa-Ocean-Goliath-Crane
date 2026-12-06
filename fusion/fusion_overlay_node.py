#!/usr/bin/env python3
"""ROS2 overlay node: draw /fusion/objects on the camera image (system Python).

Inputs:  /rgb, /fusion/objects, /camera_info, TF world -> camera_A at each
         image stamp (fusion/tf_lookup.py rule, tf_max_latest_age_s 0.1)
Output:  /fusion/overlay  sensor_msgs/Image bgr8, scaled (default 0.5 ->
         960x540), header = the /rgb header
Optional: save_dir -> one JPEG per drawn frame (for the demo video).

The latest images are kept by stamp (max 40); a fusion frame is drawn when
its camera image is available. This node is for display only; it is not part
of the measured pipeline (the extra /rgb subscriber costs CPU), so measured
runs start without it.

Run: python3 fusion/fusion_overlay_node.py [--ros-args -p save_dir:=DIR]
"""

import array
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import rclpy
import tf2_ros
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from background import load_crane_front  # noqa: E402
from overlay import draw_frame  # noqa: E402
from projection import Camera  # noqa: E402
from tf_lookup import lookup_at, pose_parts  # noqa: E402


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def header_lines(frame):
    t = frame.get("timing", {})
    lines = [f"stamp {frame['camera_stamp_ns'] / 1e9:.3f}  {frame['status']}"]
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
        self.front_x, self.outward = load_crane_front()
        self.tf_max_age = float(
            self.declare_parameter("tf_max_latest_age_s", 0.1).value)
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
        self.pub = self.create_publisher(Image, "/fusion/overlay", 2)
        self.drawn = 0
        self.draw_ms = []

    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.wh = (msg.width, msg.height)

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
        vis = draw_frame(np.ascontiguousarray(bgr), frame["objects"],
                         self.get_camera(frame["camera_stamp_ns"]),
                         self.front_x, self.outward,
                         header_lines(frame), self.scale)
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

    def report(self):
        if self.draw_ms:
            self.get_logger().info(
                f"drawn {self.drawn}, draw p50 {np.median(self.draw_ms):.1f} ms, "
                f"no camera TF {self.no_tf}")


def main():
    rclpy.init()
    node = None
    try:
        node = FusionOverlayNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.report()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
