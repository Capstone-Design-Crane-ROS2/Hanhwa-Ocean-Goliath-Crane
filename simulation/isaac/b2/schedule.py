"""Message schedule of every original 2nd-release bag: topic table, and per message (in recorded order) the
topic, record timestamp and the stamp it carries. run_isaac.py replays it (Recorder.run_replay) so the Isaac
bag has exactly the same messages at the same stamps and record times, dropped frames included.

  python b2/schedule.py        -> b2/sched/<bag>.json
"""
import glob, json, os, sqlite3, struct, sys
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = _BAGS_2ND
OUT = os.path.join(ROOT, "b2", "sched")
os.makedirs(OUT, exist_ok=True)


def stamp_at(b, off):
    sec, nsec = struct.unpack_from("<iI", b, off)
    return sec * 1_000_000_000 + nsec


def cdr_string(b):
    n = struct.unpack_from("<I", b, 4)[0]
    return b[8:8 + n - 1].decode("utf-8")


for d in sorted(glob.glob(os.path.join(SRC, "*", "*", "bag"))):
    bag = d.split(os.sep)[-2]
    c = sqlite3.connect("file:" + os.path.join(d, "bag_0.db3").replace("\\", "/") + "?mode=ro&immutable=1", uri=True)
    cols = [r[1] for r in c.execute("pragma table_info(topics)")]
    topics = [dict(zip(cols, r)) for r in c.execute("select * from topics order by id")]
    name = {t["id"]: t["name"] for t in topics}
    msgs = []
    for tid, ts, b in c.execute("select topic_id, timestamp, data from messages order by timestamp, id"):
        n, b = name[tid], bytes(b)
        if n in ("/rgb", "/point_cloud_A", "/camera_info", "/clock", "/tf_static"):
            st = stamp_at(b, 8 if n == "/tf_static" else 4)
            msgs.append([n, ts, st])
        elif n == "/tf":
            msgs.append([n, ts, stamp_at(b, 8)])
        elif n == "/eval/ground_truth":
            g = json.loads(cdr_string(b))
            msgs.append([n, ts, g["camera_stamp_ns"], dict(state=g["measurement_state"], index=g["measurement_frame_index"],
                                                         lidar=g.get("lidar_stamps_ns"))])
        else:
            msgs.append([n, ts, None])
    meta = open(os.path.join(d, "metadata.yaml"), "rb").read().decode("utf-8")
    json.dump(dict(bag=bag, topics=[dict(id=t["id"], name=t["name"], type=t["type"], qos=t.get("offered_qos_profiles") or "") for t in topics],
                   messages=msgs, metadata=meta), open(os.path.join(OUT, bag + ".json"), "w"))
    from collections import Counter
    print(bag, len(msgs), dict(Counter(m[0] for m in msgs)))
