#!/usr/bin/env python3
"""Run the whole pipeline on one bag and record timing (system Python).

    LiDAR (system python3): lidar_merge_360 -> lidar_roi_node ->
        lidar_voxel_node -> lidar_ground_node (output_topic :=
        /lidar/points_preprocessed) -> lidar_object_node   (team code, as is)
    camera (venv):          camera/camera_detector_node.py
    fusion (system):        fusion/fusion_node.py
    optional display:       fusion/fusion_overlay_node.py (--overlay; not part
                            of measured runs, it adds an /rgb subscriber)
    recorder (system):      tools/fusion_recorder.py (stamps and wall times of
                            /camera/detections, /lidar/merge_sync,
                            /lidar/objects, /fusion/objects)

Bag: `ros2 bag play <bag>/bag --rate R` WITHOUT --clock (user decision); nodes
use wall time, frames are matched by message stamps. The bag file is read
once before playing (USB disk; cold reads stall the player).

Writes to <out>/<run_id>/: manifest.json (conditions), *.log per process,
camera_stats.json, fusion_stats.json, recorder.json, overlay/ (if --overlay).

Usage:
    python3 tools/measure_runtime.py BAG_DIR [--rate 1.0] [--overlay]
        [--out DIR] [--tag NAME] [--settle 20]
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYS_PY = "/usr/bin/python3"
VENV_PY = str(Path.home() / "venv_camera" / "bin" / "python")
MODEL = str(Path.home() / "capstone_rt"
            / "yolo26s_capstone_varied_20261104_openvino_model")


def loadavg():
    return Path("/proc/loadavg").read_text().split()[:3]


def git_head():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def git_dirty():
    out = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                         capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=str(Path.home() / "fusion_work"
                                         / "results" / "runtime"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--settle", type=float, default=20.0,
                    help="seconds to wait for nodes (model warm-up) before play")
    args = ap.parse_args()

    if os.environ.get("ROS_DOMAIN_ID") != "11":
        sys.exit(f"ROS_DOMAIN_ID is {os.environ.get('ROS_DOMAIN_ID')!r}, "
                 "expected 11 (not changed by this tool)")
    bag = Path(args.bag)
    run_id = args.tag or (f"{bag.name}_r{args.rate:g}_"
                          + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               YOLO_CONFIG_DIR=str(Path.home() / "fusion_work" / ".ultralytics"),
               YOLO_OFFLINE="true")
    lidar = ROOT / "lidar"
    procs = {
        "merge": [SYS_PY, str(lidar / "lidar_merge_360.py")],
        "roi": [SYS_PY, str(lidar / "lidar_roi_node.py")],
        "voxel": [SYS_PY, str(lidar / "lidar_voxel_node.py")],
        "ground": [SYS_PY, str(lidar / "lidar_ground_node.py"), "--ros-args",
                   "-p", "output_topic:=/lidar/points_preprocessed"],
        "object": [SYS_PY, str(lidar / "lidar_object_node.py")],
        "camera": [VENV_PY, str(ROOT / "camera" / "camera_detector_node.py"),
                   "--ros-args", "-p", f"model:={args.model}",
                   "-p", f"imgsz:={args.imgsz}",
                   "-p", f"stats_file:={out / 'camera_stats.json'}"],
        "fusion": [SYS_PY, str(ROOT / "fusion" / "fusion_node.py"),
                   "--ros-args", "-p", f"stats_file:={out / 'fusion_stats.json'}"],
        "recorder": [SYS_PY, str(ROOT / "tools" / "fusion_recorder.py"),
                     "--out", str(out / "recorder.json")],
    }
    if args.overlay:
        procs["overlay"] = [SYS_PY, str(ROOT / "fusion" / "fusion_overlay_node.py"),
                            "--ros-args", "-p", f"save_dir:={out / 'overlay'}"]

    manifest = {
        "run_id": run_id, "bag": str(bag), "rate": args.rate,
        "clock": "no --clock (wall time); frames matched by message stamps",
        "model": args.model, "imgsz": args.imgsz, "device": "intel:gpu",
        "overlay_node": args.overlay,
        "git_head": git_head(), "git_uncommitted": git_dirty(),
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "loadavg_before": loadavg(),
    }

    t0 = time.time()
    with open(bag / "bag" / "bag_0.db3", "rb") as handle:   # pre-read (USB)
        while handle.read(1 << 24):
            pass
    manifest["precache_s"] = round(time.time() - t0, 1)

    running = {}
    try:
        for name, cmd in procs.items():
            log = open(out / f"{name}.log", "w")
            running[name] = (subprocess.Popen(cmd, stdout=log,
                                              stderr=subprocess.STDOUT,
                                              env=env, start_new_session=True),
                             log)
        time.sleep(args.settle)
        dead = [n for n, (p, _) in running.items() if p.poll() is not None]
        if dead:
            raise RuntimeError(f"processes exited before play: {dead}")
        manifest["loadavg_at_play"] = loadavg()
        t_play = time.time()
        play_log = open(out / "play.log", "w")
        play = subprocess.run(["ros2", "bag", "play", str(bag / "bag"),
                               "--rate", str(args.rate)],
                              stdout=play_log, stderr=subprocess.STDOUT,
                              env=env)
        manifest["play_rc"] = play.returncode
        manifest["play_wall_s"] = round(time.time() - t_play, 2)
        manifest["loadavg_after_play"] = loadavg()
        time.sleep(3.0)
    finally:
        for name, (p, _) in running.items():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
        deadline = time.time() + 30
        for name, (p, log) in running.items():
            try:
                p.wait(timeout=max(1.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=10)
            log.close()
            manifest.setdefault("exit_codes", {})[name] = p.returncode
        manifest["finished"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        with open(out / "manifest.json", "w", encoding="utf8") as handle:
            json.dump(manifest, handle, indent=1)
    print(out)


if __name__ == "__main__":
    main()
