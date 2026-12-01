#!/usr/bin/env python3
"""Integration monitor for risk_node: records /lidar/objects, /risk/state,
/risk/level, /risk/markers (and /fusion/objects when present) while a bag
plays.

Report (JSON, written on Ctrl-C / SIGTERM / SIGINT):
    frames      /lidar/objects stamps; /risk/state frame stamps (states that
                answer a frame, i.e. not stale/no_input faults)
    missing     /lidar/objects stamps with no /risk/state, duplicates, extra
    level_topic /risk/level codes equal the /risk/state level_code sequence
    problems    JSON rule violations (check_state) by type
    states      compact states for tools/eval_risk_gt.py

Usage:
    python3 tools/risk_topic_monitor.py --out report.json
"""

import argparse
import json
import signal
import sys
import time
from collections import Counter
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String, UInt8
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "risk"))

from risk_assessor import FAULT, FAULT_CODE, LEVELS, SCHEMA  # noqa: E402

REQUIRED = ("schema", "stamp_ns", "source", "level", "level_code", "fault",
            "reasons", "dominant", "objects", "predicted_tracks",
            "hysteresis", "counts", "thresholds", "note")
STALE_REASONS = ("stale_input", "no_input")


def check_state(state):
    """JSON rule violations of one /risk/state message."""
    problems = [f"missing_{k}" for k in REQUIRED if k not in state]
    if problems:
        return problems
    if state["schema"] != SCHEMA:
        problems.append("bad_schema")
    level, code = state["level"], state["level_code"]
    if level == FAULT:
        if code != FAULT_CODE:
            problems.append("fault_code_mismatch")
        if not state["fault"] or not state["fault"].get("reason"):
            problems.append("fault_without_reason")
        if state["dominant"] is not None:
            problems.append("fault_with_dominant")
        return problems
    if level not in LEVELS or LEVELS.index(level) != code:
        problems.append("level_code_mismatch")
    if state["fault"] is not None:
        problems.append("fault_on_normal_state")
    if not state["reasons"]:
        problems.append("no_reasons")
    levels = []
    for obj in state["objects"]:
        if obj["ttc_s"] is not None and obj["ttc_status"] != "valid":
            problems.append("ttc_without_valid_status")
        if obj["excluded"] != (obj["ttc_status"] == "excluded"):
            problems.append("excluded_mismatch")
        if obj["excluded"] and obj["level"] is not None:
            problems.append("excluded_with_level")
        if not obj["excluded"]:
            levels.append(LEVELS.index(obj["level"]))
    raw = max(levels, default=0)
    hyst = state["hysteresis"]
    if hyst["raw_level"] != LEVELS[raw]:
        problems.append("raw_level_mismatch")
    # Below the raw level only while a raise needs more frames
    # (raise_frames_<level> > 1); then by at most that wait.
    if code < raw:
        need = state["thresholds"].get(
            "raise_frames_warning" if raw == 2 else "raise_frames_caution", 1)
        if need <= 1 or hyst.get("transition") == "raised":
            problems.append("level_below_raw")
    dom = state["dominant"]
    if levels and dom is None:
        problems.append("missing_dominant")
    if dom is not None and not dom["predicted"] and dom["level"] != LEVELS[
            raw]:
        problems.append("dominant_not_highest")
    return problems


def compact(state):
    def obj(o):
        if o is None:
            return None
        fusion = o.get("fusion") or {}
        return {k: o.get(k) for k in (
            "track_id", "predicted", "level", "reasons", "ttc_s",
            "ttc_status", "distance_m", "closing_speed_mps",
            "motion_state", "center_reference")} | {
                "fusion_class": fusion.get("class")}
    return {
        "stamp_ns": state["stamp_ns"],
        "level": state["level"],
        "fault": (state["fault"] or {}).get("reason"),
        "reasons": state["reasons"],
        "raw_level": state["hysteresis"].get("raw_level"),
        "transition": state["hysteresis"].get("transition"),
        "dominant": obj(state["dominant"]),
        "objects": [obj(o) for o in state["objects"]],
        "counts": state["counts"],
        "fusion": state.get("fusion"),
        "assess_ms": (state.get("timing") or {}).get("assess_ms"),
        "thresholds": state.get("thresholds"),
        "rx_wall_ns": time.time_ns(),
    }


class RiskMonitor(Node):
    def __init__(self):
        super().__init__("risk_topic_monitor")
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=100,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.input_stamps = []
        self.state_codes = []
        self.level_codes = []
        self.states = []
        self.faults = Counter()
        self.problems = Counter()
        self.problem_examples = {}
        self.fusion = Counter()
        self.fusion_rx = {}   # lidar_stamp_ns -> first rx wall ns
        self.create_subscription(String, "/lidar/objects", self.on_input,
                                 qos)
        self.create_subscription(String, "/risk/state", self.on_state, qos)
        self.create_subscription(UInt8, "/risk/level", self.on_level, qos)
        self.create_subscription(String, "/fusion/objects", self.on_fusion,
                                 qos)
        self.markers = Counter()
        self.create_subscription(MarkerArray, "/risk/markers",
                                 self.on_markers, qos)

    def on_markers(self, msg):
        self.markers["messages"] += 1
        if not msg.markers or msg.markers[0].action != Marker.DELETEALL:
            self.markers["no_deleteall_first"] += 1
        for m in msg.markers[1:]:
            self.markers[f"ns_{m.ns}"] += 1

    def on_input(self, msg):
        self.input_stamps.append(json.loads(msg.data)["stamp_ns"])

    def on_level(self, msg):
        self.level_codes.append(int(msg.data))

    def on_fusion(self, msg):
        data = json.loads(msg.data)
        self.fusion[data.get("status")] += 1
        if data.get("lidar_stamp_ns") is not None:
            self.fusion_rx.setdefault(int(data["lidar_stamp_ns"]),
                                      time.time_ns())

    def on_state(self, msg):
        state = json.loads(msg.data)
        self.state_codes.append(state.get("level_code"))
        for problem in check_state(state):
            self.problems[problem] += 1
            self.problem_examples.setdefault(problem, state.get("stamp_ns"))
        fault = (state.get("fault") or {}).get("reason")
        if fault:
            self.faults[fault] += 1
        if fault in STALE_REASONS:
            return
        self.states.append(compact(state))

    def report(self):
        inputs = Counter(self.input_stamps)
        answered = Counter(s["stamp_ns"] for s in self.states)
        missing = sorted(set(inputs) - set(answered))
        extra = sorted(set(answered) - set(inputs))
        dup = sorted(s for s, n in answered.items() if n > inputs.get(s, 0))
        levels = Counter(s["level"] for s in self.states)
        times = sorted(s["assess_ms"] for s in self.states
                       if s["assess_ms"] is not None)

        # How much later fusion for a LiDAR frame arrived than its risk state
        # (positive = risk did not wait for fusion).
        lead = sorted((self.fusion_rx[s["stamp_ns"]] - s["rx_wall_ns"]) / 1e6
                      for s in self.states if s["stamp_ns"] in self.fusion_rx)
        labeled = [s["fusion"]["labeled_objects"] for s in self.states
                   if s.get("fusion")]
        dom_class = Counter(
            (s["dominant"] or {}).get("fusion_class") for s in self.states
            if s["dominant"] is not None)

        def pct(q):
            return times[min(len(times) - 1, int(q * len(times)))] \
                if times else None
        return {
            "input_frames": len(self.input_stamps),
            "input_duplicates": sum(n - 1 for n in inputs.values()),
            "risk_frames": len(self.states),
            "missing": len(missing),
            "missing_stamps": missing[:20],
            "duplicate": len(dup),
            "extra": len(extra),
            "level_topic_messages": len(self.level_codes),
            "state_messages": len(self.state_codes),
            "level_topic_matches_state": self.level_codes == self.state_codes,
            "markers": dict(self.markers),
            "levels": dict(levels),
            "faults": dict(self.faults),
            "problems": dict(self.problems),
            "problem_examples": self.problem_examples,
            "fusion_status": dict(self.fusion),
            "fusion_frames_matched": len(lead),
            "fusion_after_risk_ms": None if not lead else {
                "p50": round(lead[len(lead) // 2], 1),
                "min": round(lead[0], 1), "max": round(lead[-1], 1)},
            "frames_with_fusion_label": sum(n > 0 for n in labeled),
            "dominant_fusion_class": {str(k): v
                                      for k, v in dom_class.items()},
            "assess_ms": {"p50": pct(0.5), "p95": pct(0.95),
                          "max": times[-1] if times else None},
            "states": self.states,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rclpy.init()
    node = RiskMonitor()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(
        KeyboardInterrupt()))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Drain what is already queued before writing.
        for _ in range(50):
            try:
                rclpy.spin_once(node, timeout_sec=0.01)
            except Exception:
                break
        report = node.report()
        with open(args.out, "w", encoding="utf8") as handle:
            json.dump(report, handle, indent=1)
        summary = {k: v for k, v in report.items() if k != "states"}
        print(json.dumps(summary), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
