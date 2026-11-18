#!/usr/bin/env python3
"""Record the fusion pipeline's outputs while a bag plays (system Python).

Light topics only (no /rgb): stamps, arrival wall times and the timing
fields of /camera/detections, /lidar/merge_sync, /lidar/objects and
/fusion/objects. Writes one JSON file at shutdown (SIGINT / SIGTERM), used
by tools/runtime_report.py to count frames, drops and latencies.

Usage: python3 tools/fusion_recorder.py --out recorder.json
Same pattern as tools/object_topic_monitor.py (kept separate; that file is
the LiDAR team's).
"""

import argparse
import json
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class Recorder(Node):

    def __init__(self):
        super().__init__("fusion_recorder")
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=100,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.data = {"detections": [], "merge_sync": [], "lidar_objects": [],
                     "fusion": []}
        self.create_subscription(String, "/camera/detections", self.on_det, qos)
        self.create_subscription(String, "/lidar/merge_sync", self.on_sync, qos)
        self.create_subscription(String, "/lidar/objects", self.on_obj, qos)
        self.create_subscription(String, "/fusion/objects", self.on_fusion, qos)

    def on_det(self, msg):
        d = json.loads(msg.data)
        self.data["detections"].append({
            "stamp": d["stamp_ns"], "rx": time.time_ns(),
            "n": len(d["detections"]), "timing": d.get("timing", {})})

    def on_sync(self, msg):
        d = json.loads(msg.data)
        self.data["merge_sync"].append({
            "camera": d["camera_stamp_ns"], "lidar": d["lidar_stamps_ns"],
            "rx": time.time_ns()})

    def on_obj(self, msg):
        d = json.loads(msg.data)
        self.data["lidar_objects"].append({
            "stamp": d["stamp_ns"], "rx": time.time_ns(),
            "n": d["object_count"]})

    def on_fusion(self, msg):
        d = json.loads(msg.data)
        src = {}
        for o in d["objects"]:
            src[o["source"]] = src.get(o["source"], 0) + 1
        self.data["fusion"].append({
            "camera": d["camera_stamp_ns"], "lidar": d["lidar_stamp_ns"],
            "status": d["status"], "rx": time.time_ns(),
            "timing": d["timing"], "sources": src, "counts": d["counts"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        with open(args.out, "w", encoding="utf8") as handle:
            json.dump(node.data, handle)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
