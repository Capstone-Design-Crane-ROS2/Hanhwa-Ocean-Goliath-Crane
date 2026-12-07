"""Steadier overlay for the demo screen (no ROS, no OpenCV).

The fusion node decides every camera frame on its own (fusion/frame_sync.py):
when a frame has no detections (camera node dropped it) all its objects are
lidar_only (orange "UNKNOWN"), when it has no LiDAR result (scan missing in
the bag, LiDAR late) all are camera_only (yellow), and a timeout frame has no
objects. On the screen the same worker then flips colors from frame to frame
and timeout frames are empty (truck crossing, 2026-12-07: 16-26 of 482
frames, most of them in the first 1.5 s and at 7 frames whose scan is
missing in the bag).

OverlayHold.plan(frame, tracks) -> Plan, for one /fusion/objects frame:
  warmup  the first warmup_s (sensor time) after the node's first frame:
          image with "준비 중". The demo window starts a new launch (new
          node) for every playback, so this is the start of playback.
          A bag loop inside one playback (camera stamp more than
          restart_back_s behind the newest one; /fusion/objects is not
          strictly in stamp order: a frame that waited for its other half
          comes after newer full frames) only clears the held objects, with
          no new warm-up: the warning scene (cap02 row sweep) is 3.9 s of
          sensor time and loops about every 1.5 s, and a warm-up on every
          loop showed "준비 중" on 53 % of its images (2026-12-07).
  keep    timeout frame: the previous drawn image is shown again, with a
          small note in the status lines
  draw    objects to draw; in a camera_only / lidar_only frame up to hold_s
          (sensor time) after the last full frame, the fused objects of
          that frame are drawn again, marked "held" (drawn dimmed), and the
          current objects that are the same object are left out:
            same object = a LiDAR track id in common (tracks: lidar object
            id -> track id of /lidar/objects at the frame's LiDAR stamp),
            or detection boxes with IoU >= box_iou
          Other current objects are drawn as they are.
The fusion results themselves are not changed: this only decides what the
overlay image shows (fusion_overlay_node.py, stabilize:=true; the demo
window turns it on).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
             - inter)
    return inter / union if union > 0 else 0.0


def track_set(obj, tracks):
    """Confirmed track ids of an object's LiDAR ids (None ids left out)."""
    if not tracks:
        return set()
    return {tracks.get(i) for i in obj.get("lidar_ids") or []} - {None}


@dataclass
class Plan:
    kind: str                                    # warmup / keep / draw
    objects: List[dict] = field(default_factory=list)
    held: int = 0                                # objects drawn as held
    note: str = ""


class OverlayHold:

    def __init__(self, hold_s=0.5, warmup_s=2.0, box_iou_min=0.3,
                 restart_back_s=1.0):
        self.hold_ns = int(hold_s * 1e9)
        self.warmup_ns = int(warmup_s * 1e9)
        self.restart_back_ns = int(restart_back_s * 1e9)
        self.box_iou_min = float(box_iou_min)
        self.warm = False         # warm-up over: never shown again
        self.reset()

    def reset(self):
        self.first = None
        self.last_stamp = None
        self.memory = []          # [(fused object, track ids)] of last full
        self.memory_stamp = None

    def _same(self, obj, obj_tracks, held, held_tracks):
        if obj_tracks & held_tracks:
            return True
        return box_iou(obj.get("box_xyxy"),
                       held.get("box_xyxy")) >= self.box_iou_min

    def plan(self, frame, tracks: Optional[Dict[int, Optional[int]]] = None):
        stamp = int(frame["camera_stamp_ns"])
        if self.last_stamp is not None and \
                stamp < self.last_stamp - self.restart_back_ns:
            self.reset()                  # bag loop: no new warm-up
        if self.first is None:
            self.first = stamp
        late = self.last_stamp is not None and stamp < self.last_stamp
        self.last_stamp = max(stamp, self.last_stamp or stamp)
        status = frame.get("status")
        objects = frame.get("objects") or []
        if status == "full" and not (late and self.memory_stamp is not None
                                     and stamp < self.memory_stamp):
            self.memory = [(o, track_set(o, tracks)) for o in objects
                           if o.get("source") == "fused"]
            self.memory_stamp = stamp
        if not self.warm:
            if stamp - self.first < self.warmup_ns:
                return Plan("warmup", note="warmup")
            self.warm = True      # late frames after this are not warm-up
        if status == "timeout":
            return Plan("keep", note="timeout: previous image kept")
        if status == "full" or not self.memory or \
                abs(stamp - self.memory_stamp) > self.hold_ns:
            return Plan("draw", list(objects))
        drawn = []
        for obj in objects:
            mine = track_set(obj, tracks)
            if not any(self._same(obj, mine, held, held_tracks)
                       for held, held_tracks in self.memory):
                drawn.append(obj)         # else shown by the held copy
        held = [dict(o, held=True) for o, _ in self.memory]
        age = (stamp - self.memory_stamp) / 1e9
        return Plan("draw", held + drawn, held=len(held),
                    note=f"{len(held)} held ({age:.2f} s)")
