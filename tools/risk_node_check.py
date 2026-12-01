#!/usr/bin/env python3
"""ROS2 communication check of risk/risk_node.py with synthetic frames.

Starts risk_node as a subprocess (config/risk.yaml), publishes synthetic
lidar-objects-v1 frames on /lidar/objects and checks:
    no_input      FAULT (code 3) before the first frame
    levels        NORMAL / CAUTION (2nd frame) / WARNING, one /risk/state per
                  frame with the same stamp_ns, /risk/level code equal
    markers       /risk/markers published, DELETEALL first, boundary line
    tf_fault      frame with gravity_aligned false -> FAULT not_world_frame
    stale         no input for > stale_input_s -> FAULT stale_input
    qos           a BEST_EFFORT subscriber also receives /risk/level
                  (RELIABLE publisher is compatible with both)
Prints one PASS / FAIL line per check, exit code 1 on any FAIL.

Usage (ROS sourced, nothing else publishing /lidar/objects in the domain):
    python3 tools/risk_node_check.py
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String, UInt8
from visualization_msgs.msg import Marker, MarkerArray

ROOT = Path(__file__).resolve().parents[1]
S = 1_000_000_000


def obj(distance, ttc=None):
    status = "valid" if ttc is not None else "not_approaching"
    return {"id": 0, "track_id": 1, "center_reference": [160.0, 0.0, 1.0],
            "distance_m": 20.0,
            "motion": {"state": "moving", "valid": True, "reason": None},
            "crane_boundary": {"distance_m": distance,
                               "closing_speed_mps": 1.0, "ttc_s": ttc,
                               "ttc_range_s": None, "ttc_status": status}}


def frame(stamp, objects, world=True):
    return {"schema": "lidar-objects-v1", "stamp_ns": stamp,
            "frame_id": "OS1_A",
            "reference_frame": "world" if world else "OS1_A",
            "gravity_aligned": world, "objects": objects,
            "motion_model": {},
            "crane_boundary_model": {"boundary": {
                "type": "plane", "point_xy": [156.0, 0.052],
                "normal_xy": [1.0, 0.0], "width": "unlimited"}},
            "predicted_tracks": []}


class Probe(Node):
    def __init__(self):
        super().__init__("risk_node_check")
        rel = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=50,
                         reliability=ReliabilityPolicy.RELIABLE)
        be = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=50,
                        reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub = self.create_publisher(String, "/lidar/objects", rel)
        self.states, self.levels, self.levels_be, self.markers = [], [], [], []
        self.create_subscription(String, "/risk/state",
                                 lambda m: self.states.append(
                                     json.loads(m.data)), rel)
        self.create_subscription(UInt8, "/risk/level",
                                 lambda m: self.levels.append(m.data), rel)
        self.create_subscription(UInt8, "/risk/level",
                                 lambda m: self.levels_be.append(m.data), be)
        self.create_subscription(MarkerArray, "/risk/markers",
                                 self.markers.append, rel)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)


def main():
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    node_proc = subprocess.Popen(
        [sys.executable, str(ROOT / "risk/risk_node.py"), "--ros-args",
         "--params-file", str(ROOT / "config/risk.yaml"),
         "-p", "use_fusion:=false"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rclpy.init()
    probe = Probe()
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)

    try:
        probe.spin_for(2.5)   # discovery + no_input faults
        faults = [s for s in probe.states if s["level"] == "FAULT"]
        check("no_input", bool(faults) and all(
            s["fault"]["reason"] == "no_input" and s["level_code"] == 3
            for s in faults), f"{len(faults)} FAULT no_input")

        probe.states.clear(); probe.levels.clear(); probe.markers.clear()
        probe.levels_be.clear()
        seq = [(20.0, None), (4.0, None), (4.0, None), (10.0, 2.5)]
        stamps = []
        for k, (d, ttc) in enumerate(seq):
            stamp = 100 * S + k * S // 10
            stamps.append(stamp)
            probe.pub.publish(String(data=json.dumps(frame(stamp,
                                                           [obj(d, ttc)]))))
            probe.spin_for(0.15)
        probe.spin_for(0.2)
        got = [s for s in probe.states if s["level"] != "FAULT"]
        check("one_state_per_frame",
              [s["stamp_ns"] for s in got] == stamps,
              f"{len(got)}/{len(stamps)}")
        check("levels", [s["level"] for s in got] ==
              ["NORMAL", "NORMAL", "CAUTION", "WARNING"],
              str([s["level"] for s in got]))
        check("level_codes", probe.levels[:len(got)] == [0, 0, 1, 2]
              and probe.levels == [s["level_code"] for s in probe.states],
              str(probe.levels))
        dom = got[-1]["dominant"] if got else None
        check("dominant", dom is not None and dom["ttc_s"] == 2.5
              and dom["distance_m"] == 10.0 and dom["track_id"] == 1)
        ok = bool(probe.markers) and all(
            m.markers and m.markers[0].action == Marker.DELETEALL
            for m in probe.markers)
        ns = {mk.ns for m in probe.markers for mk in m.markers[1:]}
        check("markers", ok and {"risk_boundary", "risk_level",
                                 "risk_object"} <= ns,
              f"{len(probe.markers)} msgs, ns={sorted(ns)}")
        check("qos_best_effort_subscriber",
              probe.levels_be[:4] == [0, 0, 1, 2], str(probe.levels_be))

        probe.states.clear()
        probe.pub.publish(String(data=json.dumps(
            frame(101 * S, [obj(30.0)], world=False))))
        probe.spin_for(0.3)
        tf = [s for s in probe.states if s["stamp_ns"] == 101 * S]
        check("tf_fault", len(tf) == 1 and tf[0]["level_code"] == 3
              and tf[0]["fault"]["reason"] == "not_world_frame"
              and tf[0]["hysteresis"]["held_level"] == "WARNING")

        probe.states.clear()
        probe.spin_for(1.3)   # no input: stale after 0.5 s, repeated
        stale = [s for s in probe.states
                 if (s["fault"] or {}).get("reason") == "stale_input"]
        check("stale_input", len(stale) >= 2 and all(
            s["level_code"] == 3 for s in stale), f"{len(stale)} messages")
    finally:
        probe.destroy_node()
        rclpy.shutdown()
        node_proc.send_signal(signal.SIGINT)
        try:
            out, _ = node_proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            node_proc.kill()
            out, _ = node_proc.communicate()
        stats = [line for line in out.splitlines() if "Risk stats" in line]
        print(stats[-1] if stats else out[-2000:])
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
