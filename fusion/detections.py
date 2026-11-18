"""Camera detection records shared by the camera node, the cache and fusion.

Standard library only: imported by the camera venv (numpy 2, ultralytics)
and by the system Python (fusion, LiDAR).

camera-detections-v1 (one /camera/detections message per processed image):
    {"schema", "stamp_ns", "frame_id", "image_wh", "model", "imgsz",
     "conf_threshold", "timing": {...}, "detections": [
        {"class_id", "class_name", "score", "box_xyxy": [u0, v0, u1, v1]}]}

camera-detections-cache-v1 (one file per bag, offline):
    {"schema", "model", "model_sha256", "imgsz", "conf_threshold", "device",
     "versions", "created", "bag", "frame_selection",
     "frames": [{"stamp_ns", "measurement_state", "timing", "detections"}]}

stamp_ns is the /rgb header stamp, unchanged, so it is the key that joins
camera results with /lidar/merge_sync and the GT.
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

SCHEMA = "camera-detections-v1"
CACHE_SCHEMA = "camera-detections-cache-v1"


@dataclass(frozen=True)
class Detection:
    """One 2D detection in image pixels (x right, y down)."""

    class_id: int
    class_name: str
    score: float
    box_xyxy: Tuple[float, float, float, float]

    def to_dict(self):
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "score": round(float(self.score), 4),
            "box_xyxy": [round(float(v), 1) for v in self.box_xyxy],
        }

    @classmethod
    def from_dict(cls, data):
        box = tuple(float(v) for v in data["box_xyxy"])
        if len(box) != 4:
            raise ValueError(f"box_xyxy needs 4 values, got {len(box)}")
        return cls(int(data["class_id"]), str(data["class_name"]),
                   float(data["score"]), box)


def filter_detections(detections, conf_threshold):
    """Detections with score >= conf_threshold (for cache threshold sweeps)."""
    return [d for d in detections if d.score >= conf_threshold]


def encode_frame(stamp_ns, detections, *, frame_id="camera_A",
                 image_wh=(1920, 1080), model="", imgsz=0,
                 conf_threshold=0.0, timing=None):
    """camera-detections-v1 JSON text for one image."""
    return json.dumps({
        "schema": SCHEMA,
        "stamp_ns": int(stamp_ns),
        "frame_id": frame_id,
        "image_wh": [int(image_wh[0]), int(image_wh[1])],
        "model": model,
        "imgsz": int(imgsz),
        "conf_threshold": float(conf_threshold),
        "timing": timing or {},
        "detections": [d.to_dict() for d in detections],
    })


def decode_frame(text):
    """Parse camera-detections-v1 text; detections become Detection objects."""
    data = json.loads(text)
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Unexpected schema: {data.get('schema')}")
    data["stamp_ns"] = int(data["stamp_ns"])
    data["detections"] = [Detection.from_dict(d) for d in data["detections"]]
    return data


def load_cache(path, conf_threshold: Optional[float] = None):
    """Read a cache file.

    Returns:
        (header, frames): header without "frames"; frames maps stamp_ns to
        {"measurement_state", "timing", "detections": [Detection]}, filtered
        to conf_threshold when given.
    """
    with open(path, encoding="utf8") as handle:
        data = json.load(handle)
    if data.get("schema") != CACHE_SCHEMA:
        raise ValueError(f"Unexpected cache schema: {data.get('schema')}")
    frames: Dict[int, dict] = {}
    for frame in data.pop("frames"):
        detections: List[Detection] = [
            Detection.from_dict(d) for d in frame["detections"]]
        if conf_threshold is not None:
            detections = filter_detections(detections, conf_threshold)
        frames[int(frame["stamp_ns"])] = {
            "measurement_state": frame.get("measurement_state"),
            "timing": frame.get("timing", {}),
            "detections": detections,
        }
    return data, frames
