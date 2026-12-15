"""Read-only rosbag2 sqlite3 reader with a minimal CDR decoder (no ROS needed)."""
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np


class Cdr:
    def __init__(self, buf):
        self.b = buf
        self.o = 4  # skip encapsulation header

    def _align(self, n):
        rel = self.o - 4
        self.o += (n - rel % n) % n

    def u8(self):
        v = self.b[self.o]
        self.o += 1
        return v

    def u32(self):
        self._align(4)
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def i32(self):
        self._align(4)
        v = struct.unpack_from("<i", self.b, self.o)[0]
        self.o += 4
        return v

    def f64s(self, n):
        self._align(8)
        v = struct.unpack_from(f"<{n}d", self.b, self.o)
        self.o += 8 * n
        return list(v)

    def s(self):
        n = self.u32()
        v = bytes(self.b[self.o:self.o + n - 1]).decode("utf-8") if n else ""
        self.o += n
        return v

    def blob(self):
        n = self.u32()
        v = memoryview(self.b)[self.o:self.o + n]
        self.o += n
        return v

    def header(self):
        sec = self.i32()
        nsec = self.u32()
        return sec * 1_000_000_000 + nsec, self.s()


def open_bag(bag_dir):
    db = Path(bag_dir) / "bag_0.db3"
    con = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)
    topics = {name: tid for tid, name in con.execute("SELECT id,name FROM topics")}
    return con, topics


def msgs(con, topics, name):
    cur = con.execute(
        "SELECT timestamp,data FROM messages WHERE topic_id=? ORDER BY timestamp",
        (topics[name],),
    )
    return cur


def decode_string(buf):
    return Cdr(buf).s()


def decode_tf(buf):
    c = Cdr(buf)
    out = []
    for _ in range(c.u32()):
        stamp, parent = c.header()
        child = c.s()
        t = c.f64s(3)
        q = c.f64s(4)
        out.append({"parent": parent, "child": child, "t": t, "q_xyzw": q, "stamp": stamp})
    return out


def decode_camera_info(buf):
    c = Cdr(buf)
    stamp, frame = c.header()
    h, w = c.u32(), c.u32()
    model = c.s()
    d = c.f64s(c.u32()) if True else []
    k = c.f64s(9)
    r = c.f64s(9)
    p = c.f64s(12)
    return dict(stamp=stamp, frame=frame, h=h, w=w, model=model, d=d, k=k, r=r, p=p)


def decode_image(buf):
    c = Cdr(buf)
    stamp, frame = c.header()
    h, w = c.u32(), c.u32()
    enc = c.s()
    c.u8()
    step = c.u32()
    data = c.blob()
    img = np.frombuffer(data, dtype=np.uint8).reshape(h, step)[:, : w * 3].reshape(h, w, 3)
    return stamp, frame, enc, img


def decode_cloud(buf):
    c = Cdr(buf)
    stamp, frame = c.header()
    h, w = c.u32(), c.u32()
    fields = {}
    for _ in range(c.u32()):
        name = c.s()
        off = c.u32()
        dt = c.u8()
        cnt = c.u32()
        fields[name] = (off, dt, cnt)
    c.u8()
    step = c.u32()
    c.u32()
    data = c.blob()
    n = h * w
    raw = np.frombuffer(data, dtype=np.uint8)
    pts = np.empty((n, 3), dtype=np.float32)
    for i, a in enumerate("xyz"):
        off = fields[a][0]
        pts[:, i] = np.ndarray(n, dtype="<f4", buffer=raw, offset=off, strides=(step,))
    valid = np.isfinite(pts).all(axis=1) & np.any(pts != 0, axis=1)
    return stamp, frame, fields, pts[valid]


def quat_to_R(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_static(con, topics):
    tfs = {}
    for _, buf in msgs(con, topics, "/tf_static"):
        for t in decode_tf(buf):
            tfs[t["child"]] = t
    _, buf = next(iter(msgs(con, topics, "/camera_info")))
    return tfs, decode_camera_info(buf)


def load_gt_frames(con, topics):
    return [json.loads(decode_string(buf)) for _, buf in msgs(con, topics, "/eval/ground_truth")]
