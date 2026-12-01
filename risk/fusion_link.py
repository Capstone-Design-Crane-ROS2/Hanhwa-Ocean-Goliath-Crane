"""Class labels from /fusion/objects attached to LiDAR tracks (ROS-free).

The fusion node (other team member, fusion/fusion_node.py, fusion-objects-v1)
outputs class / score per object with "lidar_ids": the frame-local LiDAR
object "id" of /lidar/objects (NOT the track_id), and "lidar_stamp_ns": the
/lidar/objects stamp_ns of that frame (camera frames are joined through
/lidar/merge_sync). Both come unchanged from the same /lidar/objects message,
so (lidar_stamp_ns, id) identifies one LiDAR object exactly.

Link:
    1. add_lidar_frame(): remember id -> track_id of the last LiDAR frames.
    2. add_fusion(): for each fused / lidar_only object, look up its LiDAR
       frame by lidar_stamp_ns (exact) and map lidar_ids -> track_ids; the
       label is stored per track_id with the LiDAR stamp it came from.
       Frames whose stamp is unknown (too old, other run) are not linked.
    3. label(track_id, stamp_ns): last label of the track if it is at most
       max_age_s older than the current frame.

Fusion arrives later than /lidar/objects (it waits for the camera, up to
max_wait_s = 0.5 s), so the risk node never waits for it: a frame gets the
label of an EARLIER frame of the same track. Labels are information only;
they do not change the risk level (class-specific thresholds need a
decision first).
"""

from collections import Counter, OrderedDict

FUSION_SCHEMA = "fusion-objects-v1"
LINKED_SOURCES = ("fused", "lidar_only")


class FusionLink:
    def __init__(self, max_frames=100, max_age_s=2.0):
        if max_frames < 1 or max_age_s <= 0:
            raise ValueError("max_frames >= 1 and max_age_s > 0 required")
        self.max_frames = int(max_frames)
        self.max_age_ns = int(max_age_s * 1e9)
        self.frames = OrderedDict()   # lidar stamp -> {id: track_id}
        self.labels = {}              # track_id -> label dict
        self.counts = Counter()
        self.last_stamp_ns = None

    def clear(self):
        self.frames.clear()
        self.labels.clear()
        self.last_stamp_ns = None

    def add_lidar_frame(self, stamp_ns, objects):
        stamp_ns = int(stamp_ns)
        if self.last_stamp_ns is not None and stamp_ns < self.last_stamp_ns:
            # Restarted bag or node: old ids and stamps mean nothing now.
            self.clear()
            self.counts["reset"] += 1
        self.last_stamp_ns = stamp_ns
        self.frames[stamp_ns] = {
            int(o["id"]): o.get("track_id") for o in objects if "id" in o}
        while len(self.frames) > self.max_frames:
            self.frames.popitem(last=False)

    def add_fusion(self, data):
        """Link one parsed /fusion/objects message. Returns a status string."""
        if data.get("schema") != FUSION_SCHEMA:
            status = "bad_schema"
        elif data.get("lidar_stamp_ns") is None:
            status = "no_lidar_stamp"
        elif int(data["lidar_stamp_ns"]) not in self.frames:
            status = "unknown_lidar_stamp"
        else:
            status = "linked"
            stamp = int(data["lidar_stamp_ns"])
            ids = self.frames[stamp]
            best = {}
            for obj in data.get("objects", []):
                if obj.get("source") not in LINKED_SOURCES:
                    continue
                for lidar_id in obj.get("lidar_ids") or []:
                    track = ids.get(int(lidar_id))
                    if track is None:
                        self.counts["untracked_or_unknown_id"] += 1
                        continue
                    score = obj.get("score")
                    old = best.get(track)
                    if old is not None:
                        self.counts["conflict"] += 1
                        if (old["score"] or 0.0) >= (score or 0.0):
                            continue
                    best[track] = {
                        "class": obj.get("class"),
                        "score": score,
                        "source": obj.get("source"),
                        "flags": list(obj.get("flags") or []),
                        "lidar_stamp_ns": stamp,
                        "camera_stamp_ns": data.get("camera_stamp_ns"),
                    }
            for track, label in best.items():
                old = self.labels.get(track)
                if old is None or old["lidar_stamp_ns"] <= stamp:
                    self.labels[track] = label
            self.counts["linked_objects"] += len(best)
        self.counts[status] += 1
        return status

    def label(self, track_id, stamp_ns):
        """Label of a track usable at stamp_ns, or None."""
        if track_id is None:
            return None
        label = self.labels.get(track_id)
        if label is None:
            return None
        age = int(stamp_ns) - label["lidar_stamp_ns"]
        if age < 0 or age > self.max_age_ns:
            return None
        return dict(label, age_s=round(age * 1e-9, 3))

    def prune(self, stamp_ns):
        """Drop labels too old to be used again."""
        for track in [t for t, lab in self.labels.items()
                      if int(stamp_ns) - lab["lidar_stamp_ns"]
                      > self.max_age_ns]:
            del self.labels[track]
