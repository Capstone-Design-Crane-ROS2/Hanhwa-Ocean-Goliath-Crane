"""Third-party reader cross-check (rosbags package): open orig + Isaac bag, deserialize EVERY message, compare.

python rosbags_check.py <Sxx> [...] -> results/<bag>.rosbags.json
"""
import json
import os
import sys
import time

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bag import SRC, ISA, OUT, find_bag  # noqa: E402  (path helpers only)

LIVOX = {
    "livox_ros_driver2/msg/CustomPoint": "uint32 offset_time\nfloat32 x\nfloat32 y\nfloat32 z\nuint8 reflectivity\n"
                                         "uint8 tag\nuint8 line\n",
    "livox_ros_driver2/msg/CustomMsg": "std_msgs/Header header\nuint64 timebase\nuint32 point_num\nuint8 lidar_id\n"
                                       "uint8[3] rsvd\nCustomPoint[] points\n",
}
ts = get_typestore(Stores.ROS2_HUMBLE)
add = {}
for k, v in LIVOX.items():
    add.update(get_types_from_msg(v, k))
ts.register(add)


def stamp(h):
    return h.stamp.sec * 10**9 + h.stamp.nanosec


def summarize(conn, msg):
    t = conn.msgtype
    if t == "tf2_msgs/msg/TFMessage":
        return ("tf", [(stamp(x.header), x.header.frame_id, x.child_frame_id,
                        x.transform.translation.x, x.transform.translation.y, x.transform.translation.z,
                        x.transform.rotation.x, x.transform.rotation.y, x.transform.rotation.z,
                        x.transform.rotation.w) for x in msg.transforms]), None
    h = (stamp(msg.header), msg.header.frame_id)
    if t == "sensor_msgs/msg/Image":
        return ("img", h, msg.height, msg.width, msg.encoding, msg.is_bigendian, msg.step, len(msg.data)), msg.data
    if t == "sensor_msgs/msg/CameraInfo":
        return ("ci", h, msg.height, msg.width, msg.distortion_model, tuple(msg.d), tuple(msg.k), tuple(msg.r),
                tuple(msg.p), msg.binning_x, msg.binning_y, msg.roi.x_offset, msg.roi.y_offset, msg.roi.height,
                msg.roi.width, msg.roi.do_rectify), None
    if t == "sensor_msgs/msg/PointCloud2":
        return ("pc2", h, msg.height, msg.width, tuple((f.name, f.offset, f.datatype, f.count) for f in msg.fields),
                msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense, len(msg.data)), msg.data
    if t == "livox_ros_driver2/msg/CustomMsg":
        p = msg.points
        a = dict(ot=np.array([q.offset_time for q in p], np.uint32),
                 xyz=np.array([(q.x, q.y, q.z) for q in p], np.float32),
                 refl=np.array([q.reflectivity for q in p], np.uint8),
                 tag=np.array([q.tag for q in p], np.uint8), line=np.array([q.line for q in p], np.uint8))
        return ("cm", h, msg.timebase, msg.point_num, msg.lidar_id, tuple(int(x) for x in msg.rsvd), len(p)), a
    raise KeyError(t)


def main(scen):
    t0 = time.time()
    _, bag, od = find_bag(scen, SRC)
    _, _, idir = find_bag(scen, ISA)
    R = dict(bag=bag, reader="rosbags %s" % __import__("importlib.metadata").metadata.version("rosbags"))
    with Reader(od) as ro, Reader(idir) as ri:
        R["connections_equal"] = [(c.topic, c.msgtype, c.msgcount, str(c.ext.offered_qos_profiles))
                                  for c in ro.connections] == \
                                 [(c.topic, c.msgtype, c.msgcount, str(c.ext.offered_qos_profiles))
                                  for c in ri.connections]
        R["connections_isaac"] = [(c.topic, c.msgtype, c.msgcount) for c in ri.connections]
        R["duration_start_count_equal"] = (ro.duration, ro.start_time, ro.end_time, ro.message_count) == \
                                          (ri.duration, ri.start_time, ri.end_time, ri.message_count)
        n = nbad = 0
        bad = []
        img_diff_frames = 0
        lid = dict(pts=0, xyz_equal=0, ot_line_equal_scans=0, scans=0)
        for (co, to, bo), (ci, ti, bi) in zip(ro.messages(), ri.messages()):
            n += 1
            mo = ts.deserialize_cdr(bo, co.msgtype)
            mi = ts.deserialize_cdr(bi, ci.msgtype)
            so, do = summarize(co, mo)
            si, di = summarize(ci, mi)
            ok = co.topic == ci.topic and to == ti and so == si
            if co.msgtype == "sensor_msgs/msg/Image":
                img_diff_frames += not np.array_equal(do, di)
            elif co.msgtype == "livox_ros_driver2/msg/CustomMsg":
                lid["scans"] += 1
                lid["pts"] += len(do["ot"])
                lid["xyz_equal"] += int((do["xyz"].view(np.uint32) == di["xyz"].view(np.uint32)).all(1).sum())
                lid["ot_line_equal_scans"] += bool(np.array_equal(do["ot"], di["ot"]) and
                                                   np.array_equal(do["line"], di["line"]))
            if not ok:
                nbad += 1
                if len(bad) < 5:
                    bad.append([n, co.topic, ci.topic, to, ti, str(so)[:200], str(si)[:200]])
        R.update(messages=n, header_fields_mismatch=nbad, mismatch_examples=bad, image_frames_differing=img_diff_frames,
                 lidar=lid, frac_xyz_equal=lid["xyz_equal"] / max(lid["pts"], 1), seconds=round(time.time() - t0, 1))
    with open(os.path.join(OUT, bag + ".rosbags.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    print(json.dumps(R, ensure_ascii=False))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
