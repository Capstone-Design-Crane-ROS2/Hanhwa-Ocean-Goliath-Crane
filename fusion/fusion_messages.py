"""ROS message builders for fusion results (no node, no subscriptions).

/fusion/objects   std_msgs/String, JSON fusion-objects-v1:
    {"schema", "camera_stamp_ns", "lidar_stamp_ns", "status", "camera_ok",
     "lidar_ok", "frame_id": "world", "counts": {...},
     "timing": {"camera_rx_wall_ns", "det_pub_wall_ns", "det_rx_wall_ns",
                "lidar_rx_wall_ns", "fusion_ms", "fusion_pub_wall_ns"},
     "objects": [fusion_core.object_to_dict(...)]}
/fusion/markers   visualization_msgs/MarkerArray in "world": one box per
    object with a position (extent of its points) and a text label.
"""

import json

from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray

SCHEMA = "fusion-objects-v1"

COLORS = {
    "fused": (0.25, 0.85, 0.25),
    "camera_only": (1.0, 0.85, 0.0),
    "lidar_only": (1.0, 0.55, 0.0),
}
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7))


def frame_to_json(camera_stamp, lidar_stamp, status, objects, counts,
                  timing):
    """JSON text for /fusion/objects; objects are already dicts."""
    return json.dumps({
        "schema": SCHEMA,
        "camera_stamp_ns": int(camera_stamp),
        "lidar_stamp_ns": None if lidar_stamp is None else int(lidar_stamp),
        "status": status,
        "camera_ok": status in ("full", "camera_only"),
        "lidar_ok": status in ("full", "lidar_only"),
        "frame_id": "world",
        "counts": counts,
        "timing": timing,
        "objects": objects,
    })


def _corners(center, size):
    cx, cy, cz = center
    hx, hy, hz = (s / 2.0 for s in size)
    return [(cx + sx * hx, cy + sy * hy, cz + sz * hz)
            for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def frame_to_markers(stamp, objects):
    """MarkerArray (frame world): DELETEALL, then box + label per object.

    Label: class, plus the object's front_distance_m (fusion node, crane
    front of that frame) when it has one."""
    header = Header(frame_id="world")
    header.stamp.sec = int(stamp // 1_000_000_000)
    header.stamp.nanosec = int(stamp % 1_000_000_000)
    clear = Marker(header=header, action=Marker.DELETEALL)
    markers = [clear]
    k = 0
    for obj in objects:
        center = obj.get("center_raw_world")
        size = obj.get("size_observed_m")
        if center is None or size is None:
            continue
        r, g, b = COLORS.get(obj["source"], (1.0, 1.0, 1.0))
        box = Marker(header=header, ns="fusion_box", id=k,
                     type=Marker.LINE_LIST, action=Marker.ADD)
        box.pose.orientation.w = 1.0
        box.scale.x = 0.06
        box.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
        c = _corners(center, size)
        box.points = [Point(x=c[i][0], y=c[i][1], z=c[i][2])
                      for e in EDGES for i in e]
        label = Marker(header=header, ns="fusion_label", id=k,
                       type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        label.pose.position.x = float(center[0])
        label.pose.position.y = float(center[1])
        label.pose.position.z = float(center[2] + size[2] / 2.0 + 0.8)
        label.pose.orientation.w = 1.0
        label.scale.z = 0.7
        label.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
        text = obj["class"]
        d = obj.get("front_distance_m")
        if d is not None:
            text += f" {d:.1f}m"
        label.text = text
        markers += [box, label]
        k += 1
    return MarkerArray(markers=markers)
