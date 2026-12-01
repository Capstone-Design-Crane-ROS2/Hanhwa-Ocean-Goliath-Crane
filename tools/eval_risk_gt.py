#!/usr/bin/env python3
"""Compare published risk levels (tools/risk_topic_monitor.py report) with
levels computed from the bag's ground truth.

GT per frame (/eval/ground_truth, keyed by the LiDAR stamp = /risk/state
stamp_ns):
    distance  nearest GT box corner to the crane face, eval frame
              (x = dx * (world_x - ox) - crane travel; travel is 0 unless
              the crane moves, then world_x - ox - eval x of the object)
    closing   -d(distance)/dt, central difference over GT frames
    TTC       distance / closing when closing >= 0.3 m/s and distance > 0
    level     the risk rules on these values (thresholds from the
              published state; no uncertain-velocity rule: GT velocity is
              exact). This is the "ideal raw level", not a safety truth.

Reported per bag:
    raw confusion (GT level x published raw level), onset latency of
    CAUTION / WARNING (first GT frame >= level vs first published frame),
    release delay, frames published below GT ("under") and above GT
    ("over", split into hysteresis hold after a GT episode and the rest),
    distance / TTC error of published objects matched to a GT box.

Usage:
    python3 tools/eval_risk_gt.py <monitor.json> <bag_dir> [--json out.json]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "risk"))
sys.path.insert(0, str(ROOT / "lidar"))
sys.path.insert(0, str(ROOT / "tools"))

from eval_tracking_topics import read_gt  # noqa: E402
from risk_assessor import LEVELS, RiskParams, rule_level  # noqa: E402

MIN_CLOSING = 0.3
MATCH_MARGIN = 1.0   # m, horizontal margin around the GT footprint


def gt_tracks(gt_frames, scene):
    """{stamp: [(id, class, distance, footprint (min_xy, max_xy))]}."""
    ef = scene["eval_frame"]
    ox, dx = float(ef["ox"]), float(ef.get("dx", 1))
    static = {item["object_id"]: item["box_corners_world"]
              for item in scene["ground_truth"]}
    per_frame = {}
    for stamp, frame in sorted(gt_frames.items()):
        items = []
        for obj in frame["objects"]:
            corners = np.asarray(obj.get("box_corners_world")
                                 or static[obj["object_id"]], dtype=float)
            travel = 0.0
            ev, wd = obj.get("ground_truth"), obj.get("ground_truth_world")
            if ev and wd:
                travel = dx * (wd["x"] - ox) - ev["x"]
            dist = float(np.min(dx * (corners[:, 0] - ox)) - travel)
            items.append((obj["object_id"], obj["object_class"], dist,
                          (corners[:, :2].min(0), corners[:, :2].max(0)),
                          travel))
        per_frame[stamp] = items
    # closing speed by central difference per object
    series = defaultdict(list)
    for stamp, items in per_frame.items():
        for oid, _, dist, _, _ in items:
            series[oid].append((stamp, dist))
    closing = {}
    for oid, pts in series.items():
        pts.sort()
        for k, (stamp, _) in enumerate(pts):
            a, b = pts[max(k - 1, 0)], pts[min(k + 1, len(pts) - 1)]
            dt = (b[0] - a[0]) * 1e-9
            closing[(oid, stamp)] = (0.0 if dt <= 0
                                     else -(b[1] - a[1]) / dt)
    return per_frame, closing


def gt_level(dist, close, params):
    ttc = dist / close if close >= MIN_CLOSING and dist > 0 else None
    level, _ = rule_level(ttc, dist, False, params, widen=False)
    return level, ttc


def params_from(state_thresholds):
    if not state_thresholds:
        return RiskParams()
    names = RiskParams.__dataclass_fields__
    return RiskParams(**{k: v for k, v in state_thresholds.items()
                         if k in names})


def matched_gt(center, items):
    if center is None:
        return None
    for item in items:
        lo, hi = item[3]
        if np.all(center[:2] >= lo - MATCH_MARGIN) and np.all(
                center[:2] <= hi + MATCH_MARGIN):
            return item
    return None


def onset(stamps, levels, k):
    for stamp, level in zip(stamps, levels):
        if level is not None and level >= k:
            return stamp
    return None


def last(stamps, levels, k):
    found = None
    for stamp, level in zip(stamps, levels):
        if level is not None and level >= k:
            found = stamp
    return found


def evaluate(report, gt_frames, scene, thresholds=None):
    params = params_from(thresholds)
    per_frame, closing = gt_tracks(gt_frames, scene)
    states = {s["stamp_ns"]: s for s in report["states"]}
    stamps = sorted(set(states) & set(per_frame))
    gt_levels, pub_raw, pub_level = [], [], []
    confusion = Counter()
    dist_err, ttc_err, gt_ttc_frames = [], [], 0
    valid_ttc_unmatched = 0
    faults = Counter()
    for stamp in stamps:
        state, items = states[stamp], per_frame[stamp]
        best = 0
        gt_by_id = {}
        for item in items:
            level, ttc = gt_level(item[2], closing[(item[0], stamp)],
                                  params)
            gt_by_id[item[0]] = (item[2], ttc)
            best = max(best, level)
            gt_ttc_frames += ttc is not None
        gt_levels.append(best)
        if state["level"] == "FAULT":
            faults[state["fault"]] += 1
            pub_raw.append(None)
            pub_level.append(None)
            continue
        raw = LEVELS.index(state["raw_level"])
        pub_raw.append(raw)
        pub_level.append(LEVELS.index(state["level"]))
        confusion[(LEVELS[best], LEVELS[raw])] += 1
        for obj in state["objects"]:
            if obj["ttc_status"] == "excluded":
                continue
            center = (None if obj["center_reference"] is None
                      else np.asarray(obj["center_reference"]))
            item = matched_gt(center, items)
            if item is None:
                if obj["ttc_s"] is not None:
                    valid_ttc_unmatched += 1
                continue
            gdist, gttc = gt_by_id[item[0]]
            dist_err.append(obj["distance_m"] - gdist)
            if obj["ttc_s"] is not None and gttc is not None:
                ttc_err.append(obj["ttc_s"] - gttc)

    def secs(a, b):
        return None if a is None or b is None else round((b - a) * 1e-9, 3)

    episodes = {}
    for k in (1, 2):
        name = LEVELS[k]
        g0, g1 = onset(stamps, gt_levels, k), last(stamps, gt_levels, k)
        r0 = onset(stamps, pub_raw, k)
        p0, p1 = onset(stamps, pub_level, k), last(stamps, pub_level, k)
        episodes[name] = {
            "gt_frames": sum(g is not None and g >= k for g in gt_levels),
            "published_frames": sum(p is not None and p >= k
                                    for p in pub_level),
            "gt_onset_s": secs(stamps[0], g0) if stamps else None,
            "onset_latency_raw_s": secs(g0, r0),
            "onset_latency_level_s": secs(g0, p0),
            "release_delay_s": secs(g1, p1),
        }
    under = over_hold = over_other = 0
    over_reasons = Counter()
    # Cause of each published level: reasons of the last non-hold state
    # (over all states, also those without a GT frame).
    cause_at, cause = {}, "start"
    for stamp in sorted(states):
        reasons = states[stamp]["reasons"]
        if states[stamp]["level"] != "FAULT" and not any(
                r.startswith("hold") for r in reasons):
            cause = "+".join(sorted(reasons))
        cause_at[stamp] = cause
    hold_ns = params.clear_hold_s * 1e9 + 2e8
    last_gt_at = {1: None, 2: None}
    for stamp, g, p in zip(stamps, gt_levels, pub_level):
        for k in (1, 2):
            if g >= k:
                last_gt_at[k] = stamp
        if p is None:
            continue
        if p < g:
            under += 1
        elif p > g:
            ref = last_gt_at[p]
            if ref is not None and stamp - ref <= hold_ns:
                over_hold += 1
            else:
                over_other += 1
                over_reasons[cause_at[stamp]] += 1

    def stats(values):
        if not values:
            return None
        a = np.abs(np.asarray(values))
        return {"n": len(values), "mean": round(float(np.mean(values)), 3),
                "mae": round(float(a.mean()), 3),
                "p95_abs": round(float(np.percentile(a, 95)), 3),
                "max_abs": round(float(a.max()), 3)}
    return {
        "frames": len(stamps),
        "gt_frames_with_ttc": gt_ttc_frames,
        "faults": dict(faults),
        "confusion_gt_x_raw": {f"{a}->{b}": n
                               for (a, b), n in sorted(confusion.items())},
        "episodes": episodes,
        "under_frames": under,
        "over_frames_hold": over_hold,
        "over_frames_other": over_other,
        "over_other_by_cause": dict(over_reasons),
        "distance_error_m": stats(dist_err),
        "ttc_error_s": stats(ttc_err),
        "valid_ttc_not_on_gt": valid_ttc_unmatched,
        "timeline": [
            {"t_s": round((s - stamps[0]) * 1e-9, 2),
             "gt": LEVELS[g], "raw": None if r is None else LEVELS[r],
             "level": "FAULT" if p is None else LEVELS[p]}
            for s, g, r, p in zip(stamps, gt_levels, pub_raw, pub_level)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("monitor")
    parser.add_argument("bag_dir")
    parser.add_argument("--json")
    args = parser.parse_args()
    with open(args.monitor, encoding="utf8") as handle:
        report = json.load(handle)
    gt_frames, scene = read_gt(args.bag_dir)
    thresholds = None
    for state in report["states"]:
        if state.get("thresholds"):
            thresholds = state["thresholds"]
            break
    result = evaluate(report, gt_frames, scene, thresholds)
    result["bag"] = Path(args.bag_dir).name
    summary = {k: v for k, v in result.items() if k != "timeline"}
    print(json.dumps(summary, indent=1))
    if args.json:
        with open(args.json, "w", encoding="utf8") as handle:
            json.dump(result, handle, indent=1)


if __name__ == "__main__":
    main()
