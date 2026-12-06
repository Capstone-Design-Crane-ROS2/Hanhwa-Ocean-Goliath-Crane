#!/usr/bin/env python3
"""ROS2 camera detection node (runs in ~/venv_camera: ultralytics, OpenVINO).

Input:  /rgb                 sensor_msgs/Image (rgb8)
Output: /camera/detections   std_msgs/String JSON camera-detections-v1
                             (fusion/detections.py), stamp = /rgb header stamp

Images are converted with numpy + cv2.cvtColor (cv_bridge is broken in the
venv by numpy 2; the venv's own opencv works).
The newest image is processed and older unprocessed ones are dropped, so the
camera never builds a backlog; received / processed / dropped counts and the
per-stage times (perf_counter) are logged and written at shutdown.

Timing fields (wall clock, time.time_ns, comparable across processes on the
same machine): rx_wall_ns (callback received the image), pub_wall_ns.
Stage times in ms: wait (rx -> start), convert, pre/infer/post (ultralytics
speed), total (start -> publish).

Run (venv, ROS_DOMAIN_ID=11, no use_sim_time needed):
    ~/venv_camera/bin/python camera/camera_detector_node.py --ros-args \
        [-p model:=<OpenVINO model dir>]   (default: DEFAULT_MODEL, v3)
"""

import json
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fusion"))

from detections import Detection, encode_frame  # noqa: E402

# Team final model v3 (GitHub release model-v3-20261129, 23 classes incl.
# large_vehicle, imgsz 960), unpacked under ~/capstone_rt.
DEFAULT_MODEL = str(Path.home() / "capstone_rt"
                    / "yolo26s_capstone_v3_20261129_openvino960"
                    / "yolo26s_capstone_v3_20261129_openvino_model")


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def to_bgr(msg):
    """sensor_msgs/Image (rgb8 or bgr8) -> contiguous (H, W, 3) BGR array.

    cv2.cvtColor instead of a reversed-channel view: ultralytics
    preprocessing of the non-contiguous view took 12.7 ms vs 6.0 ms
    (intel:gpu, 960; total 47.4 -> 41.3 ms per image, 2026-11-09).
    """
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"Unsupported encoding {msg.encoding}")
    img = np.frombuffer(msg.data, np.uint8).reshape(
        msg.height, msg.step // 3, 3)[:, :msg.width]
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(img)


def summary(values):
    if not values:
        return None
    v = np.asarray(values)
    return {"n": int(v.size), "p50": round(float(np.percentile(v, 50)), 2),
            "p95": round(float(np.percentile(v, 95)), 2),
            "max": round(float(v.max()), 2)}


class CameraDetectorNode(Node):

    def __init__(self):
        super().__init__("camera_detector_node")
        p = self.declare_parameter
        self.model_path = p("model", DEFAULT_MODEL).value
        self.imgsz = int(p("imgsz", 960).value)
        self.conf = float(p("conf", 0.25).value)
        self.device = p("device", "intel:gpu").value
        input_topic = p("input_topic", "/rgb").value
        output_topic = p("output_topic", "/camera/detections").value
        self.stats_file = p("stats_file", "").value

        from ultralytics import YOLO
        self.model = YOLO(self.model_path, task="detect")
        t0 = time.perf_counter()
        self.model.predict(np.zeros((1080, 1920, 3), np.uint8),
                           imgsz=self.imgsz, conf=self.conf,
                           device=self.device, verbose=False)
        self.get_logger().info(
            f"model warm-up {1e3 * (time.perf_counter() - t0):.0f} ms "
            f"({self.model_path}, imgsz {self.imgsz}, {self.device})")

        # depth 5: with depth 2, 1-4 images per bag were never delivered at
        # --rate 2.6 (batch_v1); the callback only keeps the newest image, so
        # a deeper queue does not build a backlog.
        qos_in = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5,
                            reliability=ReliabilityPolicy.RELIABLE)
        qos_out = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=20,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.publisher = self.create_publisher(String, output_topic, qos_out)
        self.create_subscription(Image, input_topic, self.on_image, qos_in)

        self.lock = threading.Condition()
        self.latest = None            # (msg, rx_wall_ns, rx_perf)
        self.running = True
        self.counts = {"received": 0, "processed": 0, "dropped": 0,
                       "failed": 0}
        self.dropped_stamps = []
        self.times = {k: [] for k in ("wait", "convert", "pre", "infer",
                                      "post", "total")}
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()
        self.get_logger().info(f"{input_topic} -> {output_topic}")

    def on_image(self, msg):
        with self.lock:
            self.counts["received"] += 1
            if self.latest is not None:
                self.counts["dropped"] += 1
                self.dropped_stamps.append(stamp_ns(self.latest[0].header))
            self.latest = (msg, time.time_ns(), time.perf_counter())
            self.lock.notify()

    def loop(self):
        while self.running:
            with self.lock:
                while self.running and self.latest is None:
                    self.lock.wait(0.1)
                if not self.running:
                    return
                msg, rx_wall, rx_perf = self.latest
                self.latest = None
            try:
                self.process(msg, rx_wall, rx_perf)
            except Exception as exc:  # keep the node alive
                self.counts["failed"] += 1
                self.get_logger().error(f"detection failed: {exc}")

    def process(self, msg, rx_wall, rx_perf):
        start = time.perf_counter()
        bgr = to_bgr(msg)
        converted = time.perf_counter()
        result = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf,
                                    device=self.device, verbose=False)[0]
        names = self.model.names
        dets = [Detection(int(c), names[int(c)], float(s),
                          tuple(float(v) for v in box))
                for c, s, box in zip(result.boxes.cls.tolist(),
                                     result.boxes.conf.tolist(),
                                     result.boxes.xyxy.tolist())]
        timing = {
            "rx_wall_ns": rx_wall,
            "wait_ms": round((start - rx_perf) * 1e3, 2),
            "convert_ms": round((converted - start) * 1e3, 2),
            "pre_ms": round(result.speed["preprocess"], 2),
            "infer_ms": round(result.speed["inference"], 2),
            "post_ms": round(result.speed["postprocess"], 2),
        }
        total = (time.perf_counter() - start) * 1e3
        timing["total_ms"] = round(total, 2)
        timing["pub_wall_ns"] = time.time_ns()
        self.publisher.publish(String(data=encode_frame(
            stamp_ns(msg.header), dets, frame_id=msg.header.frame_id,
            image_wh=(msg.width, msg.height), model=Path(self.model_path).name,
            imgsz=self.imgsz, conf_threshold=self.conf, timing=timing)))
        self.counts["processed"] += 1
        for key, value in (("wait", timing["wait_ms"]),
                           ("convert", timing["convert_ms"]),
                           ("pre", timing["pre_ms"]),
                           ("infer", timing["infer_ms"]),
                           ("post", timing["post_ms"]), ("total", total)):
            self.times[key].append(value)
        if self.counts["processed"] % 50 == 0:
            self.get_logger().info(
                f"processed={self.counts['processed']} "
                f"dropped={self.counts['dropped']} "
                f"total p50={np.median(self.times['total']):.1f} ms")

    def report(self):
        self.running = False
        with self.lock:
            self.lock.notify_all()
        self.worker.join(timeout=5.0)
        data = {"node": "camera_detector_node", "counts": self.counts,
                "times_ms": {k: summary(v) for k, v in self.times.items()},
                "dropped_stamps": self.dropped_stamps,
                "model": self.model_path, "imgsz": self.imgsz,
                "device": self.device}
        self.get_logger().info(json.dumps(
            {k: data[k] for k in ("counts", "times_ms")}))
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
        node = CameraDetectorNode()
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
