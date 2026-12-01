"""RViz2 markers for /risk/markers from one crane-risk-v1 state dict.

Frame: the world frame of the state (object positions are center_reference
in world). Stamp: the state's stamp_ns (sensor time). Every message starts
with DELETEALL, so markers of objects that are gone disappear.

    risk_boundary  crane face plane as a line on the ground, colored by the
                   system level (from crane_boundary_model.boundary, the
                   plane has no width limit: drawn +-half_width_m)
    risk_level     system level text above the face point
    risk_object    disc + label for every CAUTION / WARNING object and every
                   predicted track used for holding (fainter)
Colors: NORMAL green, CAUTION yellow, WARNING red, FAULT magenta.
"""

import math

from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray

COLORS = {
    "NORMAL": (0.2, 0.85, 0.2),
    "CAUTION": (1.0, 0.85, 0.0),
    "WARNING": (1.0, 0.1, 0.1),
    "FAULT": (1.0, 0.0, 1.0),
}


def _header(stamp_ns, frame_id):
    header = Header(frame_id=frame_id)
    if stamp_ns is not None:
        header.stamp.sec = int(stamp_ns // 1_000_000_000)
        header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
    return header


def _color(level, alpha=1.0):
    r, g, b = COLORS.get(level, (1.0, 1.0, 1.0))
    return ColorRGBA(r=r, g=g, b=b, a=alpha)


def _label(obj, with_level=True):
    track = "T?" if obj.get("track_id") is None else f"T{obj['track_id']}"
    parts = [f"{track} {obj.get('level')}" if with_level else track]
    if obj.get("ttc_s") is not None:
        parts.append(f"TTC {obj['ttc_s']:.1f}s")
    if obj.get("distance_m") is not None:
        parts.append(f"d {obj['distance_m']:.1f}m")
    fusion = obj.get("fusion") or {}
    if fusion.get("class"):
        parts.append(fusion["class"])
    if obj.get("predicted"):
        parts.append("(pred)")
    return " ".join(parts)


def state_markers(state, boundary=None, frame_id="world",
                  half_width_m=30.0, text_height_m=10.0):
    """MarkerArray of one state. boundary: crane_boundary_model.boundary."""
    header = _header(state.get("stamp_ns"), frame_id)
    level = state.get("level", "FAULT")
    markers = [Marker(header=header, action=Marker.DELETEALL)]

    face = None
    if boundary and boundary.get("type") == "plane":
        px, py = boundary["point_xy"]
        nx, ny = boundary["normal_xy"]
        face = (px, py)
        tx, ty = -ny, nx
        line = Marker(header=header, ns="risk_boundary", id=0,
                      type=Marker.LINE_STRIP, action=Marker.ADD)
        line.pose.orientation.w = 1.0
        line.scale.x = 0.25
        line.color = _color(level)
        line.points = [Point(x=px + s * half_width_m * tx,
                             y=py + s * half_width_m * ty, z=0.1)
                       for s in (-1.0, 1.0)]
        markers.append(line)

    if face is not None:
        text = Marker(header=header, ns="risk_level", id=0,
                      type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        text.pose.position.x, text.pose.position.y = face
        text.pose.position.z = text_height_m
        text.pose.orientation.w = 1.0
        text.scale.z = 1.5
        text.color = _color(level)
        dominant = state.get("dominant")
        caption = level
        if state.get("fault"):
            caption += f" ({state['fault'].get('reason')})"
        elif dominant is not None and level != "NORMAL":
            caption += " " + _label(dominant, with_level=False)
        text.text = caption
        markers.append(text)

    shown = [o for o in state.get("objects", [])
             if o.get("level") in ("CAUTION", "WARNING")]
    shown += [t for t in state.get("predicted_tracks", []) if t.get("used")]
    k = 0
    for obj in shown:
        center = obj.get("center_reference")
        if center is None or not all(math.isfinite(v) for v in center):
            continue
        alpha = 0.3 if obj.get("predicted") else 0.6
        disc = Marker(header=header, ns="risk_object", id=k,
                      type=Marker.CYLINDER, action=Marker.ADD)
        disc.pose.position.x = float(center[0])
        disc.pose.position.y = float(center[1])
        disc.pose.position.z = 0.15
        disc.pose.orientation.w = 1.0
        disc.scale.x = disc.scale.y = 2.0
        disc.scale.z = 0.3
        disc.color = _color(obj.get("level") or level, alpha)
        label = Marker(header=header, ns="risk_object_label", id=k,
                       type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        label.pose.position.x = float(center[0])
        label.pose.position.y = float(center[1])
        label.pose.position.z = float(center[2]) + 2.5
        label.pose.orientation.w = 1.0
        label.scale.z = 0.8
        label.color = _color(obj.get("level") or level)
        label.text = _label(obj)
        markers += [disc, label]
        k += 1
    return MarkerArray(markers=markers)
