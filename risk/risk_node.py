#!/usr/bin/env python3
"""ROS2 crane risk node: NORMAL / CAUTION / WARNING / FAULT from LiDAR TTC.

Inputs
    /lidar/objects    String JSON lidar-objects-v1 with motion / crane_boundary
                      (lidar/lidar_object_node.py)  -- the safety path
    /fusion/objects   String JSON fusion-objects-v1 (fusion/fusion_node.py,
                      other team member), optional: class labels only
Outputs (RELIABLE, KEEP_LAST 10)
    /risk/state       String JSON crane-risk-v1 (risk_assessor.py), one per
                      /lidar/objects frame, same stamp_ns; also FAULT
                      messages for missing / stale input
    /risk/level       UInt8: 0 NORMAL, 1 CAUTION, 2 WARNING, 3 FAULT
                      (development codes), published right after /risk/state
    /risk/markers     MarkerArray for RViz2 (risk_markers.py)

The level is computed as soon as a /lidar/objects frame arrives; the node
never waits for fusion. Fusion labels (class, score) are attached by
track_id from earlier frames (fusion_link.py) and do not change the level.

FAULT sources: object node frame not in the world frame (TF missing ->
gravity_aligned false), missing motion/TTC fields, unparsable input, and no
/lidar/objects for risk.stale_input_s of wall time ("no_input" before the
first frame, "stale_input" after), repeated every fault_period_s.

Thresholds and times are ROS parameters "risk.<name>" (config/risk.yaml).
Development thresholds, not safety criteria.

Run (system python3, ROS_DOMAIN_ID=11):
    python3 risk/risk_node.py --ros-args --params-file config/risk.yaml
    python3 risk/risk_node.py --ros-args -p risk.t_warn_s:=2.5
"""

import json
import signal
import time
from collections import Counter
from dataclasses import fields

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String, UInt8
from visualization_msgs.msg import MarkerArray

from fusion_link import FusionLink
from risk_assessor import InputWatchdog, RiskAssessor, RiskParams
from risk_markers import state_markers

RISK_PARAMS = tuple(f.name for f in fields(RiskParams))


class RiskNode(Node):
    def __init__(self):
        super().__init__("risk_node")
        p = self.declare_parameter
        input_topic = p("input_topic", "/lidar/objects").value
        fusion_topic = p("fusion_topic", "/fusion/objects").value
        state_topic = p("state_topic", "/risk/state").value
        level_topic = p("level_topic", "/risk/level").value
        marker_topic = p("marker_topic", "/risk/markers").value
        self.publish_markers = bool(p("publish_markers", True).value)
        # demo screen: "person 4.5m" labels instead of the debug text
        self.short_labels = bool(p("short_labels", False).value)
        self.use_fusion = bool(p("use_fusion", True).value)
        fault_period_s = float(p("fault_period_s", 0.5).value)
        values = {name: p(f"risk.{name}", getattr(RiskParams, name)).value
                  for name in RISK_PARAMS}
        params = RiskParams(**values)
        self.assessor = RiskAssessor(params)
        self.watchdog = InputWatchdog(params.stale_input_s, fault_period_s,
                                      time.monotonic())
        self.link = FusionLink(
            max_frames=int(p("fusion.cache_frames", 100).value),
            max_age_s=float(p("fusion.label_max_age_s", 2.0).value))

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.state_pub = self.create_publisher(String, state_topic, qos)
        self.level_pub = self.create_publisher(UInt8, level_topic, qos)
        self.marker_pub = (self.create_publisher(MarkerArray, marker_topic,
                                                 qos)
                           if self.publish_markers else None)
        self.create_subscription(String, input_topic, self.on_objects, qos)
        if self.use_fusion:
            self.create_subscription(String, fusion_topic, self.on_fusion,
                                     qos)

        self.boundary = None          # last crane_boundary_model.boundary
        self.last_stamp_ns = None
        self.last_fusion_wall = None
        self.counts = Counter()
        self.levels = Counter()
        self.assess_ms = []
        self.create_timer(min(0.1, params.stale_input_s / 2),
                          self.check_stale)
        self.get_logger().info(
            f"risk node started: {input_topic} -> {state_topic}, "
            f"{level_topic}, {marker_topic if self.publish_markers else '-'};"
            f" fusion {'on' if self.use_fusion else 'off'} ({fusion_topic});"
            f" thresholds {self.assessor.thresholds()}")

    # ---- publishing --------------------------------------------------------
    def publish(self, state):
        if not self.context.ok():
            return   # shutting down (SIGTERM): nothing can be sent
        self.state_pub.publish(String(data=json.dumps(state)))
        self.level_pub.publish(UInt8(data=int(state["level_code"])))
        if self.marker_pub is not None:
            self.marker_pub.publish(state_markers(
                state, self.boundary, self.assessor.params.world_frame,
                zones=(self.assessor.params.d_warn_m,
                       self.assessor.params.d_caution_m),
                short_labels=self.short_labels))
        self.levels[state["level"]] += 1

    # ---- inputs ------------------------------------------------------------
    def on_fusion(self, msg):
        self.last_fusion_wall = time.monotonic()
        try:
            status = self.link.add_fusion(json.loads(msg.data))
        except (ValueError, KeyError, TypeError) as exc:
            status = "parse_error"
            self.get_logger().warn(f"bad /fusion/objects: {exc}",
                                   throttle_duration_sec=5.0)
        self.counts[f"fusion_{status}"] += 1

    def on_objects(self, msg):
        rx_wall_ns = time.time_ns()
        self.watchdog.received(time.monotonic())
        self.counts["input"] += 1
        start = time.perf_counter()
        try:
            frame = json.loads(msg.data)
            stamp = int(frame["stamp_ns"])
        except (ValueError, KeyError, TypeError) as exc:
            self.counts["parse_error"] += 1
            self.get_logger().error(f"bad /lidar/objects: {exc}")
            self.publish(self.assessor.fault_state(
                "bad_input", self.last_stamp_ns, str(exc)))
            return
        self.last_stamp_ns = stamp
        model = frame.get("crane_boundary_model") or {}
        if model.get("boundary"):
            self.boundary = model["boundary"]
        try:
            state = self.assessor.assess(frame)
        except Exception as exc:  # keep publishing: never silent
            self.counts["assess_error"] += 1
            self.get_logger().error(f"risk assessment failed: {exc}")
            state = self.assessor.fault_state("assess_error", stamp,
                                              str(exc))
        if state["fault"]:
            self.get_logger().warn(
                f"FAULT {state['fault']['reason']}: "
                f"{state['fault']['detail']}", throttle_duration_sec=5.0)
        if self.use_fusion:
            self.link.add_lidar_frame(stamp, frame.get("objects", []))
            self.annotate(state, stamp)
        assess_ms = (time.perf_counter() - start) * 1e3
        state["timing"] = {"rx_wall_ns": rx_wall_ns,
                           "assess_ms": round(assess_ms, 3),
                           "pub_wall_ns": time.time_ns()}
        self.publish(state)
        self.assess_ms.append(assess_ms)

    def annotate(self, state, stamp):
        labeled = 0
        for entry in state["objects"] + state["predicted_tracks"]:
            entry["fusion"] = self.link.label(entry.get("track_id"), stamp)
            labeled += entry["fusion"] is not None
        if state.get("dominant") is not None:
            state["dominant"]["fusion"] = self.link.label(
                state["dominant"].get("track_id"), stamp)
        self.link.prune(stamp)
        age = (None if self.last_fusion_wall is None else
               round(time.monotonic() - self.last_fusion_wall, 3))
        state["fusion"] = {"enabled": True, "labeled_objects": labeled,
                           "last_rx_age_s": age,
                           "label_max_age_s": self.link.max_age_ns * 1e-9,
                           "affects_level": False}

    # ---- stale input -------------------------------------------------------
    def check_stale(self):
        now = time.monotonic()
        reason = self.watchdog.check(now)
        if reason is None:
            return
        self.counts[reason] += 1
        state = self.assessor.fault_state(
            reason, self.last_stamp_ns,
            {"since_last_input_s": round(self.watchdog.since_input(now), 3)})
        state["timing"] = {"pub_wall_ns": time.time_ns()}
        self.publish(state)

    def report(self):
        timing = "n/a"
        if self.assess_ms:
            p50, p95 = np.percentile(self.assess_ms, [50, 95])
            timing = (f"p50={p50:.2f} p95={p95:.2f} "
                      f"max={max(self.assess_ms):.2f} ms")
        text = (f"Risk stats: counts={dict(self.counts)}, "
                f"levels={dict(self.levels)}, resets={self.assessor.resets}, "
                f"fusion_link={dict(self.link.counts)}, assess {timing}")
        if self.context.ok():
            self.get_logger().info(text)
        else:
            # After SIGTERM the context is gone; the logger's /rosout
            # publisher would print "context is invalid".
            print(f"[risk_node] {text}", flush=True)


def main():
    # SIGINT: Python's KeyboardInterrupt (rclpy's SIGINT handler is not
    # installed). rclpy's handler shut the context down from the signal
    # while the executor could still run an /lidar/objects callback, whose
    # publish then raised "publisher's context is invalid" (standalone
    # run + Ctrl-C, 2026-11-30); the context now stays valid until the
    # report below and the explicit shutdown. SIGTERM keeps rclpy's handler
    # (ExternalShutdownException); publish() is a no-op after it.
    rclpy.init(signal_handler_options=SignalHandlerOptions.SIGTERM)
    # Explicit: Python skips its own SIGINT handler when SIGINT starts out
    # ignored (e.g. "risk_node.py &" in a script), and rclpy's is off.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    node = RiskNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
