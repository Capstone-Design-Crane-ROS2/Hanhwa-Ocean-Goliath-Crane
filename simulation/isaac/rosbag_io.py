"""Minimal rosbag2 (sqlite3, ROS 2 Humble) reader/writer with CDR (de)serialisers.

Pure Python + numpy. No ROS installation needed, so it runs inside Isaac Sim's
bundled Python on Windows as well as on a plain desktop Python.

Only the message types used by the capstone bags are supported:
  sensor_msgs/msg/Image, sensor_msgs/msg/PointCloud2, sensor_msgs/msg/CameraInfo,
  tf2_msgs/msg/TFMessage, rosgraph_msgs/msg/Clock, std_msgs/msg/String
"""
import os
import sqlite3
import struct

import numpy as np

TF_STATIC_QOS = (
    "- history: 1\n  depth: 1\n  reliability: 1\n  durability: 1\n  deadline:\n    sec: 2147483647\n"
    "    nsec: 4294967295\n  lifespan:\n    sec: 2147483647\n    nsec: 4294967295\n  liveliness: 1\n"
    "  liveliness_lease_duration:\n    sec: 2147483647\n    nsec: 4294967295\n"
    "  avoid_ros_namespace_conventions: false\n"
)

TYPES = {
    "image": "sensor_msgs/msg/Image",
    "pc2": "sensor_msgs/msg/PointCloud2",
    "caminfo": "sensor_msgs/msg/CameraInfo",
    "tf": "tf2_msgs/msg/TFMessage",
    "clock": "rosgraph_msgs/msg/Clock",
    "string": "std_msgs/msg/String",
}


# --------------------------------------------------------------------------- CDR read
class _R:
    def __init__(self, b):
        self.b = b
        self.o = 4  # skip encapsulation header

    def al(self, n):
        self.o += (-(self.o - 4)) % n

    def u8(self):
        v = self.b[self.o]
        self.o += 1
        return v

    def u32(self):
        self.al(4)
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def i32(self):
        self.al(4)
        v = struct.unpack_from("<i", self.b, self.o)[0]
        self.o += 4
        return v

    def f64(self):
        self.al(8)
        v = struct.unpack_from("<d", self.b, self.o)[0]
        self.o += 8
        return v

    def str(self):
        n = self.u32()
        v = self.b[self.o:self.o + n - 1].decode("utf-8", "replace")
        self.o += n
        return v

    def bytes(self):
        n = self.u32()
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def header(self):
        sec = self.i32()
        ns = self.u32()
        return sec + ns * 1e-9, self.str()


def read_pc2(b):
    r = _R(b)
    t, fid = r.header()
    h, w = r.u32(), r.u32()
    fields = [(r.str(), r.u32(), r.u8(), r.u32()) for _ in range(r.u32())]
    r.u8()
    ps, rs = r.u32(), r.u32()
    data = r.bytes()
    return dict(t=t, frame=fid, h=h, w=w, fields=fields, point_step=ps, row_step=rs, data=data)


def pc2_xyz(msg):
    """xyz float32 points of a PointCloud2 (x,y,z at offsets 0,4,8), zero/no-return points removed."""
    a = np.frombuffer(msg["data"], np.float32).reshape(-1, msg["point_step"] // 4)[:, :3]
    a = a[np.isfinite(a).all(1)]
    return a[np.einsum("ij,ij->i", a, a) > 1e-4]


def read_image(b):
    r = _R(b)
    t, fid = r.header()
    h, w = r.u32(), r.u32()
    enc = r.str()
    r.u8()
    step = r.u32()
    return dict(t=t, frame=fid, h=h, w=w, enc=enc, step=step, data=r.bytes())


def read_string(b):
    return _R(b).str()


def read_tf(b):
    r = _R(b)
    out = []
    for _ in range(r.u32()):
        t, fid = r.header()
        child = r.str()
        tr = [r.f64() for _ in range(3)]
        q = [r.f64() for _ in range(4)]
        out.append(dict(parent=fid, child=child, t=tr, q_xyzw=q))
    return out


def read_caminfo(b):
    r = _R(b)
    t, fid = r.header()
    h, w = r.u32(), r.u32()
    model = r.str()
    d = [r.f64() for _ in range(r.u32())]
    k = [r.f64() for _ in range(9)]
    return dict(frame=fid, h=h, w=w, model=model, D=d, K=k)


# --------------------------------------------------------------------------- CDR write
class _W:
    def __init__(self):
        self.b = bytearray(b"\x00\x01\x00\x00")  # CDR little endian

    def al(self, n):
        self.b += b"\x00" * ((-(len(self.b) - 4)) % n)

    def u8(self, v):
        self.b += struct.pack("<B", v)

    def u32(self, v):
        self.al(4)
        self.b += struct.pack("<I", v)

    def i32(self, v):
        self.al(4)
        self.b += struct.pack("<i", v)

    def f64(self, v):
        self.al(8)
        self.b += struct.pack("<d", v)

    def str(self, s):
        e = s.encode("utf-8") + b"\x00"
        self.u32(len(e))
        self.b += e

    def bytes(self, data):
        self.u32(len(data))
        self.b += data

    def header(self, stamp_ns, frame):
        self.i32(int(stamp_ns // 1_000_000_000))
        self.u32(int(stamp_ns % 1_000_000_000))
        self.str(frame)


def ser_image(stamp_ns, frame, rgb):
    rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    m = _W()
    m.header(stamp_ns, frame)
    m.u32(h)
    m.u32(w)
    m.str("rgb8")
    m.u8(0)
    m.u32(w * 3)
    m.bytes(rgb.tobytes())
    return bytes(m.b)


def ser_pc2(stamp_ns, frame, xyz, width=None):
    """xyz: (N,3) float32. width pads with zero points to a fixed buffer size, like the Isaac publisher does."""
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
    if width is not None and len(xyz) < width:
        xyz = np.concatenate([xyz, np.zeros((width - len(xyz), 3), np.float32)])
    n = len(xyz)
    m = _W()
    m.header(stamp_ns, frame)
    m.u32(1)
    m.u32(n)
    m.u32(3)
    for name, off in (("x", 0), ("y", 4), ("z", 8)):
        m.str(name)
        m.u32(off)
        m.u8(7)  # FLOAT32
        m.u32(1)
    m.u8(0)
    m.u32(12)
    m.u32(12 * n)
    m.bytes(xyz.tobytes())
    m.u8(1)
    return bytes(m.b)


def ser_caminfo(stamp_ns, frame, w, h, K, D=(0.0,) * 5):
    m = _W()
    m.header(stamp_ns, frame)
    m.u32(h)
    m.u32(w)
    m.str("plumb_bob")
    m.u32(len(D))
    for v in D:
        m.f64(v)
    for v in K:
        m.f64(v)
    for v in (1, 0, 0, 0, 1, 0, 0, 0, 1):
        m.f64(v)
    P = (K[0], K[1], K[2], 0.0, K[3], K[4], K[5], 0.0, K[6], K[7], K[8], 0.0)
    for v in P:
        m.f64(v)
    for _ in range(2):
        m.u32(0)  # binning
    for _ in range(4):
        m.u32(0)  # roi
    m.u8(0)
    while len(m.b) % 4:  # the recordings' serializer pads the message to a 4-byte multiple (368 bytes)
        m.u8(0)
    return bytes(m.b)


def ser_tf(stamp_ns, transforms):
    """transforms: list of dict(parent, child, t=[x,y,z], q_xyzw=[x,y,z,w])"""
    m = _W()
    m.u32(len(transforms))
    for tf in transforms:
        m.header(stamp_ns, tf["parent"])
        m.str(tf["child"])
        for v in list(tf["t"]) + list(tf["q_xyzw"]):
            m.f64(float(v))
    return bytes(m.b)


def ser_clock(stamp_ns):
    m = _W()
    m.i32(int(stamp_ns // 1_000_000_000))
    m.u32(int(stamp_ns % 1_000_000_000))
    return bytes(m.b)


def ser_string(s):
    m = _W()
    m.str(s)
    return bytes(m.b)


# --------------------------------------------------------------------------- bag files
class BagReader:
    def __init__(self, path):
        db = path if path.endswith(".db3") else os.path.join(path, "bag_0.db3")
        self.c = sqlite3.connect(db)
        self.topics = {n: (i, t) for i, n, t in self.c.execute("select id,name,type from topics")}

    def messages(self, topic):
        if topic not in self.topics:
            return []
        q = "select timestamp,data from messages where topic_id=? order by timestamp"
        return [(t, bytes(b)) for t, b in self.c.execute(q, (self.topics[topic][0],))]

    def first(self, topic):
        m = self.messages(topic)
        return m[0][1] if m else None


class BagWriter:
    """Writes <out_dir>/bag_0.db3 + metadata.yaml in the same layout as the capstone bags."""

    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.dir = out_dir
        self.db_path = os.path.join(out_dir, "bag_0.db3")
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        self.c = sqlite3.connect(self.db_path)
        self.c.executescript(
            "CREATE TABLE schema(schema_version INTEGER PRIMARY KEY,ros_distro TEXT NOT NULL);"
            "CREATE TABLE metadata(id INTEGER PRIMARY KEY,metadata_version INTEGER NOT NULL,metadata TEXT NOT NULL);"
            "CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT NOT NULL,type TEXT NOT NULL,"
            "serialization_format TEXT NOT NULL,offered_qos_profiles TEXT NOT NULL);"
            "CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER NOT NULL,timestamp INTEGER NOT NULL, data BLOB NOT NULL);"
            "CREATE INDEX timestamp_idx ON messages (timestamp ASC);"
        )
        self.c.execute("insert into schema values (3, 'humble')")
        self.topics = {}
        self.counts = {}
        self.t_min = None
        self.t_max = None

    def add_topic(self, name, kind, qos="", tid=None):
        tid = tid if tid is not None else len(self.topics) + 1
        self.topics[name] = (tid, TYPES[kind], qos)
        self.counts[name] = 0
        self.c.execute("insert into topics values (?,?,?,?,?)", (tid, name, TYPES[kind], "cdr", qos))

    def write(self, topic, recv_ns, data):
        self.c.execute("insert into messages (topic_id,timestamp,data) values (?,?,?)",
                       (self.topics[topic][0], int(recv_ns), sqlite3.Binary(data)))
        self.counts[topic] += 1
        self.t_min = recv_ns if self.t_min is None else min(self.t_min, recv_ns)
        self.t_max = recv_ns if self.t_max is None else max(self.t_max, recv_ns)

    def close(self):
        self.c.commit()
        self.c.close()
        total = sum(self.counts.values())
        dur = (self.t_max - self.t_min) if total else 0
        start = self.t_min or 0
        lines = [
            "rosbag2_bagfile_information:", "  version: 5", "  storage_identifier: sqlite3",
            "  duration:", f"    nanoseconds: {dur}",
            "  starting_time:", f"    nanoseconds_since_epoch: {start}",
            f"  message_count: {total}", "  topics_with_message_count:",
        ]
        for name, (_, typ, qos) in self.topics.items():
            q = "''" if not qos else '"' + qos.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"') + '"'
            lines += ["  - topic_metadata:", f"      name: {name}", f"      type: {typ}",
                      "      serialization_format: cdr", f"      offered_qos_profiles: {q}",
                      f"    message_count: {self.counts[name]}"]
        lines += ["  compression_format: ''", "  compression_mode: ''", "  relative_file_paths:", "  - bag_0.db3",
                  "  files:", "  - path: bag_0.db3", "    starting_time:", f"      nanoseconds_since_epoch: {start}",
                  "    duration:", f"      nanoseconds: {dur}", f"    message_count: {total}"]
        with open(os.path.join(self.dir, "metadata.yaml"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
