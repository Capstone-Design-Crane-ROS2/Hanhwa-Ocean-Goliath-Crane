"""TF at a message stamp, with the LiDAR object node's fallback rule.

lidar/lidar_object_node.py (tf.lookup_time "stamp"): the transform at the
stamp; if the buffer has not reached the stamp (ExtrapolationException),
the latest transform when it is at most max_latest_age_s (0.1 s) away from
the stamp; otherwise the lookup fails (tf2_ros.TransformException) and the
caller reports the frame without it. A static transform (/tf_static)
answers every stamp, so fixed-crane data behave as with one lookup.
"""

import tf2_ros
from rclpy.time import Time

EXACT, LATEST = "exact", "latest_fallback"


def stamp_to_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def lookup_at(buffer, target, source, stamp_ns, max_latest_age_s=0.1):
    """(TransformStamped target <- source, EXACT or LATEST).

    Raises tf2_ros.TransformException when neither applies.
    """
    try:
        return buffer.lookup_transform(
            target, source, Time(nanoseconds=int(stamp_ns))), EXACT
    except tf2_ros.ExtrapolationException:
        latest = buffer.lookup_transform(target, source, Time())
        age = abs(int(stamp_ns) - stamp_to_ns(latest.header.stamp)) * 1e-9
        if age > max_latest_age_s:
            raise
        return latest, LATEST


def pose_parts(stamped):
    """((qx, qy, qz, qw), (x, y, z)) of a TransformStamped."""
    r, t = stamped.transform.rotation, stamped.transform.translation
    return (r.x, r.y, r.z, r.w), (t.x, t.y, t.z)
