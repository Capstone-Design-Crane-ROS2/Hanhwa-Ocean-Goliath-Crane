"""Join camera detections and LiDAR results per camera frame (no ROS).

Key: the camera stamp (ns, exact). /lidar/merge_sync maps the camera stamp to
the stamp of the last merged scan, which /lidar/objects and
/lidar/objects/points carry unchanged (team nodes reuse the header).

A frame is emitted
    full          detections + merge_sync + objects + points are present
    camera_only   detections present, LiDAR for this frame will not come:
                  merge_sync of a LATER camera stamp has arrived without one
                  for this stamp (the merge node handles cameras in order and
                  skips frames whose scans are missing), or the wall-clock
                  wait exceeded max_wait_s
    lidar_only    LiDAR complete, detections will not come: the camera node
                  has published a later stamp (it drops frames it cannot
                  keep up with), or max_wait_s exceeded
    timeout       neither side complete after max_wait_s (nothing to fuse;
                  reported for counting)
At most max_frames camera stamps are buffered; older ones are emitted as
timeout ("evicted") when the buffer overflows.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Pending:
    camera_stamp: int
    first_wall: float
    detections: Any = None
    det_wall: Optional[float] = None
    lidar_stamp: Optional[int] = None


@dataclass
class ReadyFrame:
    status: str                     # full / camera_only / lidar_only / timeout
    camera_stamp: int
    lidar_stamp: Optional[int]
    detections: Any = None
    objects: Any = None
    points: Any = None
    walls: Dict[str, float] = field(default_factory=dict)
    reason: str = ""


class FrameAssembler:

    def __init__(self, max_wait_s=0.5, max_frames=30):
        self.max_wait_s = float(max_wait_s)
        self.max_frames = int(max_frames)
        self.pending: Dict[int, Pending] = {}
        self.lidar: Dict[int, Dict[str, Any]] = {}   # lidar stamp -> parts
        self.lidar_walls: Dict[int, Dict[str, float]] = {}
        self.latest_sync_camera: Optional[int] = None
        self.latest_det_camera: Optional[int] = None
        self.counts: Dict[str, int] = {}
        # camera stamp -> wall time it was emitted. A detection or
        # merge_sync for that stamp arriving within max_wait_s after it is a
        # late input and is dropped, so a frame is not published twice. A
        # later one is a new frame with the same stamp (bag loop restart).
        self.emitted: Dict[int, float] = {}
        self._now = 0.0

    # ---- inputs -----------------------------------------------------------
    def _pending(self, camera_stamp, wall):
        done = self.emitted.get(camera_stamp)
        if done is not None and wall - done <= self.max_wait_s:
            self.counts["late_input"] = self.counts.get("late_input", 0) + 1
            return None
        p = self.pending.get(camera_stamp)
        if p is None:
            p = self.pending[camera_stamp] = Pending(camera_stamp, wall)
        return p

    def add_detections(self, camera_stamp, detections, wall):
        p = self._pending(int(camera_stamp), wall)
        if p is None:
            return
        p.detections, p.det_wall = detections, wall
        if self.latest_det_camera is None or camera_stamp > self.latest_det_camera:
            self.latest_det_camera = int(camera_stamp)

    def add_sync(self, camera_stamp, lidar_stamp, wall):
        p = self._pending(int(camera_stamp), wall)
        if p is None:
            return
        p.lidar_stamp = int(lidar_stamp)
        self.lidar_walls.setdefault(int(lidar_stamp), {})["sync"] = wall
        if (self.latest_sync_camera is None
                or camera_stamp > self.latest_sync_camera):
            self.latest_sync_camera = int(camera_stamp)

    def add_objects(self, lidar_stamp, objects, wall):
        self.lidar.setdefault(int(lidar_stamp), {})["objects"] = objects
        self.lidar_walls.setdefault(int(lidar_stamp), {})["objects"] = wall

    def add_points(self, lidar_stamp, points, wall):
        self.lidar.setdefault(int(lidar_stamp), {})["points"] = points
        self.lidar_walls.setdefault(int(lidar_stamp), {})["points"] = wall

    # ---- output -----------------------------------------------------------
    def _lidar_complete(self, p):
        parts = self.lidar.get(p.lidar_stamp) if p.lidar_stamp else None
        return bool(parts) and "objects" in parts and "points" in parts

    def _emit(self, p, status, reason=""):
        parts = self.lidar.pop(p.lidar_stamp, {}) if p.lidar_stamp else {}
        walls = dict(self.lidar_walls.pop(p.lidar_stamp, {})) \
            if p.lidar_stamp else {}
        if p.det_wall is not None:
            walls["detections"] = p.det_wall
        del self.pending[p.camera_stamp]
        self.emitted[p.camera_stamp] = self._now
        while len(self.emitted) > 4 * self.max_frames:
            del self.emitted[next(iter(self.emitted))]
        self.counts[status] = self.counts.get(status, 0) + 1
        return ReadyFrame(status, p.camera_stamp, p.lidar_stamp,
                          p.detections if status in ("full", "camera_only")
                          else None,
                          parts.get("objects") if status in ("full", "lidar_only")
                          else None,
                          parts.get("points") if status in ("full", "lidar_only")
                          else None,
                          walls, reason)

    def poll(self, now_wall) -> List[ReadyFrame]:
        self._now = now_wall
        out = []
        for stamp in sorted(self.pending):
            p = self.pending[stamp]
            has_det = p.detections is not None
            lidar_done = self._lidar_complete(p)
            waited = now_wall - p.first_wall > self.max_wait_s
            if has_det and lidar_done:
                out.append(self._emit(p, "full"))
            elif has_det and p.lidar_stamp is None and (
                    (self.latest_sync_camera is not None
                     and self.latest_sync_camera > stamp)):
                out.append(self._emit(p, "camera_only", "merge skipped"))
            elif lidar_done and not has_det and (
                    self.latest_det_camera is not None
                    and self.latest_det_camera > stamp):
                out.append(self._emit(p, "lidar_only", "camera dropped"))
            elif waited:
                status = ("camera_only" if has_det else
                          "lidar_only" if lidar_done else "timeout")
                out.append(self._emit(p, status, "max_wait"))
        while len(self.pending) > self.max_frames:
            oldest = self.pending[min(self.pending)]
            out.append(self._emit(oldest, "timeout", "evicted"))
        # LiDAR parts whose sync never arrived (should not happen)
        known = {p.lidar_stamp for p in self.pending.values()}
        if len(self.lidar) > 2 * self.max_frames:
            for stamp in sorted(self.lidar)[:len(self.lidar) - self.max_frames]:
                if stamp not in known:
                    self.lidar.pop(stamp, None)
                    self.lidar_walls.pop(stamp, None)
                    self.counts["orphan_lidar"] = \
                        self.counts.get("orphan_lidar", 0) + 1
        return out
