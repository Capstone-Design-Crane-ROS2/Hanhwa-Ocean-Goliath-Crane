#!/usr/bin/env python3
"""Aggregate measure_runtime.py runs (system Python, results only).

Per run directory: manifest.json, camera_stats.json, fusion_stats.json,
recorder.json and the LiDAR node logs (their shutdown statistics lines).

Throughput (per node, ms): pooled per-frame values where the run records
them (camera node, fusion node via recorder.json); for the LiDAR team nodes
only their own per-run p50/p95/max lines exist, so the report gives the
median of the per-run p50, the max of the per-run p95 and the share of runs
whose p95 is within the budget. lidar_roi_node prints no timing (unmeasured).

Latency (wall clock, same machine): camera node receives /rgb -> fusion node
publishes, full frames; split into camera path (rx -> detections published)
and LiDAR path (rx -> /lidar/objects + points received by fusion).

Frames: /rgb messages in the bag (metadata.yaml), camera received /
processed / dropped, merge published / skipped, fusion status counts, and
coverage of the MEASURING camera stamps (from the LiDAR cache) by full frames.

Usage: python3 tools/runtime_report.py RUN_ROOT [--budget 66.7] [--out FILE]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

LIDAR_CACHE = Path.home() / "fusion_work" / "lidar_cache"
PATTERNS = {
    "merge": re.compile(r"merge p50=([\d.]+) p95=([\d.]+) max=([\d.]+) ms"),
    "voxel": re.compile(r"Voxel stats:.*p50=([\d.]+)ms, p95=([\d.]+)ms, "
                        r"max=([\d.]+)ms"),
    "ground": re.compile(r"Ground stats:.*p50=([\d.]+)ms, p95=([\d.]+)ms, "
                         r"max=([\d.]+)ms"),
    "object": re.compile(r"total p50=([\d.]+) p95=([\d.]+) max=([\d.]+)ms"),
}
MERGE_COUNTS = re.compile(r"Counts=(\{[^}]*\})")


def pct(values, q):
    return round(float(np.percentile(values, q)), 1) if len(values) else None


def run_record(run):
    m = json.loads((run / "manifest.json").read_text())
    bag = Path(m["bag"])
    meta = yaml.safe_load((bag / "bag" / "metadata.yaml").read_text())
    rgb = next(t["message_count"] for t in
               meta["rosbag2_bagfile_information"]["topics_with_message_count"]
               if t["topic_metadata"]["name"] == "/rgb")
    rec = {"run": run.name, "bag": bag.name,
           "split": "S7" if bag.name.startswith("cap07") else "holdout",
           "rate": m["rate"], "rgb_in_bag": rgb,
           "exit_codes": m.get("exit_codes"), "play_rc": m.get("play_rc"),
           "loadavg_at_play": m.get("loadavg_at_play")}
    cam = json.loads((run / "camera_stats.json").read_text())
    rec["camera_counts"] = cam["counts"]
    fus = json.loads((run / "fusion_stats.json").read_text())
    rec["fusion_status"] = fus["status_counts"]
    for node, pat in PATTERNS.items():
        text = (run / f"{node}.log").read_text(errors="replace")
        hit = pat.findall(text)
        rec[f"{node}_ms"] = [float(v) for v in hit[-1]] if hit else None
    hit = MERGE_COUNTS.findall((run / "merge.log").read_text(errors="replace"))
    rec["merge_counts"] = eval(hit[-1]) if hit else None   # dict literal

    r = json.loads((run / "recorder.json").read_text())
    cam_total = [d["timing"]["total_ms"] for d in r["detections"]
                 if "total_ms" in d["timing"]]
    fusion_ms, latency, cam_path, lidar_path = [], [], [], []
    full = set()
    for f in r["fusion"]:
        t = f["timing"]
        fusion_ms.append(t["fusion_ms"])
        rx = t.get("camera_rx_wall_ns")
        if f["status"] == "full" and rx:
            full.add(f["camera"])
            latency.append((t["fusion_pub_wall_ns"] - rx) / 1e6)
            if t.get("det_pub_wall_ns"):
                cam_path.append((t["det_pub_wall_ns"] - rx) / 1e6)
            if t.get("lidar_rx_wall_ns"):
                lidar_path.append((t["lidar_rx_wall_ns"] - rx) / 1e6)
    rec.update(camera_total=cam_total, fusion_ms=fusion_ms, latency=latency,
               camera_path=cam_path, lidar_path=lidar_path)
    cache = next(LIDAR_CACHE.glob(f"*/{bag.name}.npz"), None)
    if cache is not None:
        measuring = set(np.load(cache)["camera_stamps"].tolist())
        rec["measuring_frames"] = len(measuring)
        rec["measuring_full"] = len(measuring & full)
    return rec


def aggregate(recs, budget):
    out = {}
    for key in ("camera_total", "fusion_ms", "latency", "camera_path",
                "lidar_path"):
        v = np.concatenate([r[key] for r in recs]) if recs else []
        out[key] = {"n": int(len(v)), "p50": pct(v, 50), "p95": pct(v, 95),
                    "max": pct(v, 100),
                    "within_budget": round(float(np.mean(np.asarray(v) <= budget)), 4)
                    if key in ("camera_total", "fusion_ms") and len(v) else None}
    for node in PATTERNS:
        rows = [r[f"{node}_ms"] for r in recs if r[f"{node}_ms"]]
        if rows:
            a = np.array(rows)
            out[f"{node}_node"] = {
                "runs": len(rows),
                "median_of_run_p50": round(float(np.median(a[:, 0])), 1),
                "max_of_run_p95": round(float(a[:, 1].max()), 1),
                "max": round(float(a[:, 2].max()), 1),
                "runs_p95_within_budget": round(float(np.mean(a[:, 1] <= budget)), 3)}
    out["roi_node"] = "unmeasured (lidar_roi_node prints no timing)"
    tot = defaultdict(int)
    for r in recs:
        tot["rgb_in_bag"] += r["rgb_in_bag"]
        for k, v in r["camera_counts"].items():
            tot[f"camera_{k}"] += v
        for k, v in (r["merge_counts"] or {}).items():
            tot[f"merge_{k}"] += v
        for k, v in r["fusion_status"].items():
            tot[f"fusion_{k}"] += v
        tot["measuring_frames"] += r.get("measuring_frames", 0)
        tot["measuring_full"] += r.get("measuring_full", 0)
    out["frames"] = dict(tot)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--budget", type=float, default=66.7)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    runs = sorted(p for p in Path(args.root).iterdir()
                  if (p / "recorder.json").exists())
    recs = [run_record(r) for r in runs]
    report = {"budget_ms": args.budget, "runs": len(recs), "groups": {}}
    groups = defaultdict(list)
    for r in recs:
        groups[f"rate{r['rate']:g}/all"].append(r)
        groups[f"rate{r['rate']:g}/{r['split']}"].append(r)
    for name, rows in sorted(groups.items()):
        report["groups"][name] = aggregate(rows, args.budget)
    report["nonzero_exit"] = sorted({(n, c) for r in recs
                                     for n, c in (r["exit_codes"] or {}).items()
                                     if c})
    report["loadavg_at_play_range"] = [
        min(float(r["loadavg_at_play"][0]) for r in recs),
        max(float(r["loadavg_at_play"][0]) for r in recs)]
    text = json.dumps(report, indent=1, ensure_ascii=False)
    out = Path(args.out or Path(args.root) / "runtime_report.json")
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
