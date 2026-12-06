#!/usr/bin/env python3
"""Offline step (a): run YOLO on bag images and cache the detections.

Runs in ~/venv_camera (ultralytics, OpenVINO). Bags are opened read-only
(sqlite immutable). Images are converted with numpy (no cv_bridge, which is
broken in the venv). The GT topic is read only to choose the frames
(MEASURING by default) and to store measurement_state for the evaluation.

Output: <out>/<model>_<imgsz>_c<conf>/<scenario>/<bag>.json
        (camera-detections-cache-v1, see fusion/detections.py)
Existing files are skipped, so an interrupted run can be resumed.

Usage (venv):
    ~/venv_camera/bin/python tools/cache_detections.py [scenario_or_bag ...] \
        [--model DIR] [--imgsz 960] [--conf 0.05] [--device intel:gpu] \
        [--all-frames] [--limit N] [--out DIR] [--overwrite]
"""

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))

from detections import CACHE_SCHEMA, Detection  # noqa: E402

DATA = Path("/srv/capstone_data/캡스톤디자인2_ROSbag_20261009")
DEFAULT_MODEL = (Path.home() / "capstone_rt"
                 / "yolo26s_capstone_varied_20261104_openvino_model")


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def bag_dirs(paths):
    """Bag directories (containing bag/ and gt.json) under the given paths."""
    out = []
    for path in map(Path, paths):
        if (path / "bag").is_dir():
            out.append(path)
        else:
            # dataset root (<scenario>/<bag>/bag) or one scenario (<bag>/bag)
            out += sorted(p.parent.parent
                          for p in path.glob("**/bag/metadata.yaml"))
    return out


def model_digest(model_dir):
    """sha256 over the model files (OpenVINO dir or a single file)."""
    path = Path(model_dir)
    files = sorted(p for p in path.rglob("*") if p.is_file()) \
        if path.is_dir() else [path]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        with open(file, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


class BagImages:
    """Read-only /rgb and GT access for one bag."""

    def __init__(self, bag_dir):
        self.db = sqlite3.connect(
            f"file:{bag_dir}/bag/bag_0.db3?mode=ro&immutable=1", uri=True)
        self.topics = {name: i for i, name in self.db.execute(
            "select id, name from topics")}
        rows = self.db.execute(
            "select id, timestamp from messages where topic_id=? "
            "order by timestamp", (self.topics["/rgb"],)).fetchall()
        self.rgb_ids = np.array([r[0] for r in rows])
        self.rgb_recorded = np.array([r[1] for r in rows], dtype=np.int64)

    def gt_frames(self):
        """[(recorded timestamp, camera_stamp_ns, measurement_state)]."""
        out = []
        for recorded, data in self.db.execute(
                "select timestamp, data from messages where topic_id=? "
                "order by timestamp", (self.topics["/eval/ground_truth"],)):
            gt = json.loads(deserialize_message(data, String).data)
            out.append((recorded, int(gt["camera_stamp_ns"]),
                        gt.get("measurement_state")))
        return out

    def image(self, recorded, camera_stamp):
        """BGR image whose header stamp equals camera_stamp, or None."""
        order = np.argsort(np.abs(self.rgb_recorded - recorded))[:6]
        for k in order:
            data = self.db.execute("select data from messages where id=?",
                                   (int(self.rgb_ids[k]),)).fetchone()[0]
            msg = deserialize_message(data, Image)
            if stamp_ns(msg.header) != camera_stamp:
                continue
            if msg.encoding != "rgb8":
                raise ValueError(f"Unexpected encoding {msg.encoding}")
            rgb = np.frombuffer(msg.data, np.uint8).reshape(
                msg.height, msg.step // 3, 3)[:, :msg.width]
            return rgb[:, :, ::-1]
        return None


def run_bag(model, bag_dir, args, header):
    images = BagImages(bag_dir)
    frames = images.gt_frames()
    wanted = frames if args.all_frames else [
        f for f in frames if f[2] == "MEASURING"]
    if args.limit:
        wanted = wanted[:args.limit]

    records, missing = [], 0
    start = time.perf_counter()
    for recorded, camera_stamp, state in wanted:
        t0 = time.perf_counter()
        bgr = images.image(recorded, camera_stamp)
        t1 = time.perf_counter()
        if bgr is None:
            missing += 1
            continue
        result = model.predict(bgr, imgsz=args.imgsz, conf=args.conf,
                               device=args.device, verbose=False)[0]
        detections = [
            Detection(int(c), model.names[int(c)], float(s),
                      tuple(float(v) for v in box))
            for c, s, box in zip(result.boxes.cls.tolist(),
                                 result.boxes.conf.tolist(),
                                 result.boxes.xyxy.tolist())
        ]
        records.append({
            "stamp_ns": camera_stamp,
            "measurement_state": state,
            "timing": {
                "read_ms": round((t1 - t0) * 1e3, 2),
                "pre_ms": round(result.speed["preprocess"], 2),
                "infer_ms": round(result.speed["inference"], 2),
                "post_ms": round(result.speed["postprocess"], 2),
            },
            "detections": [d.to_dict() for d in detections],
        })

    data = dict(header)
    data.update({
        "bag": bag_dir.name,
        "scenario": bag_dir.parent.name,
        "frame_selection": "all" if args.all_frames else "MEASURING",
        "frames_requested": len(wanted),
        "frames_missing_image": missing,
        "frames": records,
    })
    return data, time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[str(DATA)])
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="intel:gpu")
    ap.add_argument("--all-frames", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="frames per bag (smoke test)")
    ap.add_argument("--out", default=str(
        Path.home() / "fusion_work" / "det_cache"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import openvino
    import ultralytics
    from ultralytics import YOLO

    model_path = Path(args.model).expanduser()
    model = YOLO(str(model_path), task="detect")
    model.predict(np.zeros((1080, 1920, 3), np.uint8), imgsz=args.imgsz,
                  conf=args.conf, device=args.device, verbose=False)  # warm-up

    stem = model_path.name.removesuffix("_openvino_model")
    stem = stem.removeprefix("yolo26s_capstone_").removesuffix("_20261104")
    out_root = Path(args.out).expanduser() / (
        f"{stem}_{args.imgsz}_c{args.conf:g}"
        + ("_all" if args.all_frames else "")
        + (f"_limit{args.limit}" if args.limit else ""))

    header = {
        "schema": CACHE_SCHEMA,
        "model": str(model_path),
        "model_sha256": model_digest(model_path),
        "class_names": [model.names[i] for i in sorted(model.names)],
        "imgsz": args.imgsz,
        "conf_threshold": args.conf,
        "device": args.device,
        "versions": {
            "ultralytics": ultralytics.__version__,
            "openvino": openvino.get_version(),
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    bags = bag_dirs(args.paths)
    print(f"{len(bags)} bags -> {out_root}", flush=True)
    total_start = time.perf_counter()
    for i, bag_dir in enumerate(bags, 1):
        target = out_root / bag_dir.parent.name / f"{bag_dir.name}.json"
        if target.exists() and not args.overwrite:
            print(f"[{i}/{len(bags)}] skip {bag_dir.name}", flush=True)
            continue
        data, elapsed = run_bag(model, bag_dir, args, header)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf8") as handle:
            json.dump(data, handle, ensure_ascii=False)
        tmp.replace(target)
        infer = [f["timing"]["infer_ms"] for f in data["frames"]]
        print(f"[{i}/{len(bags)}] {bag_dir.name}: "
              f"{len(data['frames'])}/{data['frames_requested']} frames, "
              f"missing {data['frames_missing_image']}, "
              f"infer p50 {np.median(infer) if infer else float('nan'):.1f} ms, "
              f"{elapsed:.1f} s (total {time.perf_counter() - total_start:.0f} s)",
              flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
