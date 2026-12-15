"""Byte-exact rosbag2 I/O for the real-sensor recording of 2026-11-19 (RealSense D435i colour + Livox MID-360).

Pure Python + numpy (no ROS). Reads/writes ROS 2 Humble sqlite3 bags in exactly the layout of the originals in
  %USERPROFILE%\\Downloads\\rosbag_20261119\\캡스톤디자인2_ROSbag_실측_20261119\\<scenario>\\<bag>\\bag

Topics (types)
  /camera/camera/color/image_raw    sensor_msgs/msg/Image        rgb8 1280x720, camera_color_optical_frame
  /camera/camera/color/camera_info  sensor_msgs/msg/CameraInfo
  /livox/points                     sensor_msgs/msg/PointCloud2  x y z intensity(f32) tag line(u8) timestamp(f64 abs ns)
  /livox/lidar                      livox_ros_driver2/msg/CustomMsg
  /tf_static                        tf2_msgs/msg/TFMessage

CDR notes (XCDR1, little endian, what the recorder stored):
  * every blob starts with the 4-byte encapsulation header 00 01 00 00 (CDR_LE, options 0); alignment is
    relative to the byte after it (offset 4 in the blob); primitives align to their own size (u64/f64 -> 8).
  * strings: u32 length incl. NUL, bytes, NUL. Sequences: u32 count, then elements (elements of a struct sequence
    are each aligned to the struct's first member -> CustomPoint is 19 bytes + 1 pad = 20-byte stride, but the
    LAST point has no pad).
  * the alignment padding is NOT always zero: the publishers' serialisers leave stale buffer bytes in some pads
    (e.g. PointCloud2 PointField pads, TFMessage pads after strings). Decoders therefore return `pads` =
    {blob offset: non-zero pad bytes}; encoders take `pads=` and put them back at the same offsets (zero
    otherwise), which is what makes decode -> encode byte-identical. For Isaac-made messages pass the pads of the
    original message in the same schedule slot (stored in sched/<bag>.json) to get the same bytes as the
    original publisher would have produced, or leave them out (zeros) - ROS readers ignore pad bytes.
  * CameraInfo blobs carry 3 extra trailing bytes (message padded to a 4-byte multiple); returned as `tail`
    and re-appended (default: pad to 4 like the original).
"""
import json
import os
import re
import sqlite3
import struct
import sys

import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))

SRC = _BAGS_REAL
HERE = os.path.dirname(os.path.abspath(__file__))
SCHED_DIR = os.path.join(HERE, "sched")

T_IMAGE = "/camera/camera/color/image_raw"
T_CINFO = "/camera/camera/color/camera_info"
T_POINTS = "/livox/points"
T_LIDAR = "/livox/lidar"
T_TF_STATIC = "/tf_static"

TYPES = {
    T_IMAGE: "sensor_msgs/msg/Image",
    T_CINFO: "sensor_msgs/msg/CameraInfo",
    T_POINTS: "sensor_msgs/msg/PointCloud2",
    T_LIDAR: "livox_ros_driver2/msg/CustomMsg",
    T_TF_STATIC: "tf2_msgs/msg/TFMessage",
}
ENC_LE = b"\x00\x01\x00\x00"

# PointField datatypes -> numpy
PF_DTYPE = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}
PF_CODE = {np.dtype(v).str.lstrip("<|"): k for k, v in PF_DTYPE.items()}

# The /livox/points layout of the originals (point_step 26, packed, no alignment inside a point)
LIVOX_PC2_FIELDS = [("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1), ("intensity", 12, 7, 1),
                    ("tag", 16, 2, 1), ("line", 17, 2, 1), ("timestamp", 18, 8, 1)]
# livox_ros_driver2/CustomPoint as laid out in a CDR sequence (19 bytes + 1 alignment byte -> stride 20)
CUSTOM_POINT_DTYPE = np.dtype({"names": ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"],
                               "formats": ["<u4", "<f4", "<f4", "<f4", "u1", "u1", "u1"],
                               "offsets": [0, 4, 8, 12, 16, 17, 18], "itemsize": 20})
CUSTOM_POINT_FIELDS = ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"]


def pc2_dtype(fields, point_step):
    """numpy structured dtype (itemsize = point_step) of a PointCloud2 field list [(name, offset, datatype, count)]."""
    names, formats, offsets = [], [], []
    for name, off, dt, cnt in fields:
        names.append(name)
        formats.append(PF_DTYPE[dt] if cnt == 1 else (PF_DTYPE[dt], (cnt,)))
        offsets.append(off)
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})


LIVOX_PC2_DTYPE = pc2_dtype(LIVOX_PC2_FIELDS, 26)


# --------------------------------------------------------------------------------------------- CDR primitives
class CdrReader:
    """XCDR1 little-endian reader that remembers non-zero alignment pad bytes (offset -> bytes)."""

    def __init__(self, b):
        self.b = b if isinstance(b, (bytes, bytearray, memoryview)) else bytes(b)
        if bytes(self.b[:2]) != b"\x00\x01":
            raise ValueError("not CDR little endian: %r" % bytes(self.b[:4]))
        self.enc = bytes(self.b[:4])
        self.o = 4
        self.pads = {}

    def align(self, n):
        k = (-(self.o - 4)) % n
        if k:
            p = bytes(self.b[self.o:self.o + k])
            if p.strip(b"\x00"):
                self.pads[self.o] = p
            self.o += k

    def _un(self, fmt, size):
        self.align(size)
        v = struct.unpack_from(fmt, self.b, self.o)[0]
        self.o += size
        return v

    def u8(self):
        v = self.b[self.o]
        self.o += 1
        return v

    def u32(self):
        return self._un("<I", 4)

    def i32(self):
        return self._un("<i", 4)

    def u64(self):
        return self._un("<Q", 8)

    def f64(self):
        return self._un("<d", 8)

    def string(self):
        n = self.u32()
        s = bytes(self.b[self.o:self.o + n])
        self.o += n
        if not s or s[-1:] != b"\x00":
            raise ValueError("unterminated CDR string")
        return s[:-1].decode("utf-8")

    def f64_array(self, n):
        if n == 0:
            return np.zeros(0)
        self.align(8)
        a = np.frombuffer(self.b, "<f8", n, self.o).copy()
        self.o += 8 * n
        return a

    def u8_seq(self):
        n = self.u32()
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def stamp(self):
        sec = self.i32()
        nsec = self.u32()
        return sec * 1_000_000_000 + nsec

    def header(self):
        return self.stamp(), self.string()

    def tail(self):
        return bytes(self.b[self.o:])


class CdrWriter:
    """XCDR1 little-endian writer; `pads` (offset -> bytes) restores non-zero alignment bytes at those offsets."""

    def __init__(self, pads=None, enc=ENC_LE):
        self.parts = [bytes(enc)]
        self.n = len(enc)
        self.pads = pads or {}

    def _put(self, b):
        self.parts.append(b)
        self.n += len(b)

    def align(self, k):
        m = (-(self.n - 4)) % k
        if m:
            p = self.pads.get(self.n)
            self._put(p if p is not None and len(p) == m else b"\x00" * m)

    def u8(self, v):
        self._put(bytes((int(v) & 0xFF,)))

    def u32(self, v):
        self.align(4)
        self._put(struct.pack("<I", int(v)))

    def i32(self, v):
        self.align(4)
        self._put(struct.pack("<i", int(v)))

    def u64(self, v):
        self.align(8)
        self._put(struct.pack("<Q", int(v)))

    def f64(self, v):
        self.align(8)
        self._put(struct.pack("<d", float(v)))

    def string(self, s):
        e = s.encode("utf-8") + b"\x00"
        self.u32(len(e))
        self._put(e)

    def f64_array(self, a):
        a = np.ascontiguousarray(a, "<f8").ravel()
        if len(a):
            self.align(8)
            self._put(a.tobytes())

    def u8_seq(self, data):
        self.u32(len(data))
        self._put(bytes(data) if not isinstance(data, bytes) else data)

    def stamp(self, ns):
        ns = int(ns)
        self.i32(ns // 1_000_000_000)
        self.u32(ns % 1_000_000_000)

    def header(self, stamp_ns, frame_id):
        self.stamp(stamp_ns)
        self.string(frame_id)

    def getvalue(self, tail=b""):
        return b"".join(self.parts) + bytes(tail)


def _pads_in(pads):
    """Accept pads as {int: bytes} (decoder output) or {str: hex} (JSON schedule)."""
    if not pads:
        return {}
    return {int(k): (bytes.fromhex(v) if isinstance(v, str) else bytes(v)) for k, v in pads.items()}


def pads_to_json(pads):
    return {str(k): v.hex() for k, v in sorted(pads.items())}


# --------------------------------------------------------------------------------------------- sensor_msgs/Image
def decode_image(b):
    """-> dict(stamp_ns, frame_id, height, width, encoding, is_bigendian, step, image (HxWx3 uint8 for rgb8/bgr8,
    else HxW(xC) raw), pads, enc, tail)."""
    r = CdrReader(b)
    stamp, fid = r.header()
    h, w = r.u32(), r.u32()
    encoding = r.string()
    big = r.u8()
    step = r.u32()
    n = r.u32()
    o = r.o
    r.o += n
    rows = np.frombuffer(r.b, np.uint8, n, o).reshape(h, step) if h else np.zeros((0, step), np.uint8)
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if ch is not None and step == w * ch:
        img = rows.reshape(h, w, ch) if ch > 1 else rows.reshape(h, w)
    else:
        img = rows
    return dict(stamp_ns=stamp, frame_id=fid, height=h, width=w, encoding=encoding, is_bigendian=big, step=step,
                image=img, pads=r.pads, enc=r.enc, tail=r.tail())


def encode_image(stamp_ns, frame_id, image, encoding="rgb8", is_bigendian=0, step=None, pads=None, enc=ENC_LE,
                 tail=b""):
    """image: HxWx3 uint8 (rgb8). Same bytes as the RealSense driver: step = W*3, no row padding."""
    img = np.ascontiguousarray(image, np.uint8)
    h, w = img.shape[:2]
    data = img.tobytes()
    step = step if step is not None else (len(data) // h if h else 0)
    m = CdrWriter(_pads_in(pads), enc)
    m.header(stamp_ns, frame_id)
    m.u32(h)
    m.u32(w)
    m.string(encoding)
    m.u8(is_bigendian)
    m.u32(step)
    m.u8_seq(data)
    return m.getvalue(tail)


# --------------------------------------------------------------------------------------------- sensor_msgs/CameraInfo
def decode_camera_info(b):
    r = CdrReader(b)
    stamp, fid = r.header()
    h, w = r.u32(), r.u32()
    model = r.string()
    d = r.f64_array(r.u32())
    k = r.f64_array(9)
    rr = r.f64_array(9)
    p = r.f64_array(12)
    bx, by = r.u32(), r.u32()
    roi = dict(x_offset=r.u32(), y_offset=r.u32(), height=r.u32(), width=r.u32(), do_rectify=r.u8())
    return dict(stamp_ns=stamp, frame_id=fid, height=h, width=w, distortion_model=model, D=d, K=k.reshape(3, 3),
                R=rr.reshape(3, 3), P=p.reshape(3, 4), binning_x=bx, binning_y=by, roi=roi,
                pads=r.pads, enc=r.enc, tail=r.tail())


def encode_camera_info(stamp_ns, frame_id, height, width, K, D=(0.0,) * 5, R=None, P=None,
                       distortion_model="plumb_bob", binning_x=0, binning_y=0, roi=None, pads=None, enc=ENC_LE,
                       tail=None):
    """Defaults reproduce the RealSense message: R = I, P = [K | 0], roi all 0, and the blob padded to 4 bytes."""
    K = np.asarray(K, float).reshape(3, 3)
    R = np.eye(3) if R is None else np.asarray(R, float)
    P = np.hstack([K, np.zeros((3, 1))]) if P is None else np.asarray(P, float)
    roi = roi or {}
    m = CdrWriter(_pads_in(pads), enc)
    m.header(stamp_ns, frame_id)
    m.u32(height)
    m.u32(width)
    m.string(distortion_model)
    D = np.asarray(D, float).ravel()
    m.u32(len(D))
    m.f64_array(D)
    m.f64_array(K)
    m.f64_array(R)
    m.f64_array(P)
    m.u32(binning_x)
    m.u32(binning_y)
    for key in ("x_offset", "y_offset", "height", "width"):
        m.u32(roi.get(key, 0))
    m.u8(roi.get("do_rectify", 0))
    if tail is None:
        tail = b"\x00" * ((-m.n) % 4)
    return m.getvalue(tail)


# --------------------------------------------------------------------------------------------- tf2_msgs/TFMessage
def decode_tf(b):
    """-> dict(transforms=[dict(stamp_ns, frame_id(parent), child_frame_id, translation[3], rotation_xyzw[4])], pads...)"""
    r = CdrReader(b)
    out = []
    for _ in range(r.u32()):
        stamp, fid = r.header()
        child = r.string()
        v = [r.f64() for _ in range(7)]
        out.append(dict(stamp_ns=stamp, frame_id=fid, child_frame_id=child, translation=v[:3], rotation_xyzw=v[3:]))
    return dict(transforms=out, pads=r.pads, enc=r.enc, tail=r.tail())


def encode_tf(transforms, pads=None, enc=ENC_LE, tail=b""):
    m = CdrWriter(_pads_in(pads), enc)
    m.u32(len(transforms))
    for t in transforms:
        m.header(t["stamp_ns"], t["frame_id"])
        m.string(t["child_frame_id"])
        for v in list(t["translation"]) + list(t["rotation_xyzw"]):
            m.f64(v)
    return m.getvalue(tail)


# --------------------------------------------------------------------------------------------- sensor_msgs/PointCloud2
def decode_pointcloud2(b):
    """-> dict(stamp_ns, frame_id, height, width, fields[(name, offset, datatype, count)], is_bigendian,
    point_step, row_step, is_dense, points (structured array, len = height*width, read-only view), pads, enc, tail).
    /livox/points: fields x,y,z,intensity (f32), tag,line (u8), timestamp (f64, absolute ns of each point)."""
    r = CdrReader(b)
    stamp, fid = r.header()
    h, w = r.u32(), r.u32()
    fields = []
    for _ in range(r.u32()):
        name = r.string()
        off = r.u32()
        dt = r.u8()
        cnt = r.u32()
        fields.append((name, off, dt, cnt))
    big = r.u8()
    ps, rs = r.u32(), r.u32()
    n = r.u32()
    o = r.o
    r.o += n
    dtype = pc2_dtype(fields, ps)
    pts = np.frombuffer(r.b, dtype, n // ps if ps else 0, o)
    if n != len(pts) * ps:
        raise ValueError("PointCloud2 data length %d not a multiple of point_step %d" % (n, ps))
    dense = r.u8()
    return dict(stamp_ns=stamp, frame_id=fid, height=h, width=w, fields=fields, is_bigendian=big, point_step=ps,
                row_step=rs, is_dense=dense, points=pts, pads=r.pads, enc=r.enc, tail=r.tail())


def encode_pointcloud2(stamp_ns, frame_id, points, fields=None, height=1, width=None, point_step=None, row_step=None,
                       is_bigendian=0, is_dense=1, pads=None, enc=ENC_LE, tail=b""):
    """points: structured array. With fields=None the /livox/points layout (LIVOX_PC2_FIELDS, point_step 26) is used
    and `points` may be any structured array with at least x,y,z (missing fields are 0); for exactness pass the
    per-point `timestamp` (float64 absolute ns), `intensity`, `tag`, `line` too."""
    fields = [tuple(f) for f in (fields or LIVOX_PC2_FIELDS)]
    point_step = point_step or (26 if fields == LIVOX_PC2_FIELDS else
                                max(o + np.dtype(PF_DTYPE[d]).itemsize * c for _, o, d, c in fields))
    dtype = pc2_dtype(fields, point_step)
    points = np.asarray(points)
    if points.dtype != dtype:
        buf = np.zeros(len(points), dtype)
        for name in dtype.names:
            if points.dtype.names and name in points.dtype.names:
                buf[name] = points[name]
        points = buf
    data = np.ascontiguousarray(points).tobytes()
    width = len(points) if width is None else width
    row_step = point_step * width if row_step is None else row_step
    m = CdrWriter(_pads_in(pads), enc)
    m.header(stamp_ns, frame_id)
    m.u32(height)
    m.u32(width)
    m.u32(len(fields))
    for name, off, dt, cnt in fields:
        m.string(name)
        m.u32(off)
        m.u8(dt)
        m.u32(cnt)
    m.u8(is_bigendian)
    m.u32(point_step)
    m.u32(row_step)
    m.u8_seq(data)
    m.u8(is_dense)
    return m.getvalue(tail)


# --------------------------------------------------------------------------------------------- livox_ros_driver2/CustomMsg
# Header header | uint64 timebase | uint32 point_num | uint8 lidar_id | uint8[3] rsvd | CustomPoint[] points
# CustomPoint: uint32 offset_time | float32 x, y, z | uint8 reflectivity | uint8 tag | uint8 line
def decode_custom(b):
    """-> dict(stamp_ns, frame_id, timebase (ns), point_num, lidar_id, rsvd[3], points (structured, fields
    offset_time,x,y,z,reflectivity,tag,line), point_pad (per-point stride byte, None if all zero), pads, enc, tail)."""
    r = CdrReader(b)
    stamp, fid = r.header()
    timebase = r.u64()
    point_num = r.u32()
    lidar_id = r.u8()
    rsvd = [r.u8(), r.u8(), r.u8()]
    n = r.u32()
    point_pad = None
    if n:
        r.align(4)
        o = r.o
        nbytes = 20 * n - 1
        end = o + nbytes
        if end > len(r.b):
            raise ValueError("CustomMsg truncated")
        raw = np.empty(20 * n, np.uint8)
        raw[:nbytes] = np.frombuffer(r.b, np.uint8, nbytes, o)
        raw[-1] = 0
        pts = raw.view(CUSTOM_POINT_DTYPE)
        pp = raw.reshape(n, 20)[:-1, 19]
        if pp.any():
            point_pad = pp.copy()
        r.o = end
    else:
        pts = np.zeros(0, CUSTOM_POINT_DTYPE)
    return dict(stamp_ns=stamp, frame_id=fid, timebase=timebase, point_num=point_num, lidar_id=lidar_id, rsvd=rsvd,
                points=pts, point_pad=point_pad, pads=r.pads, enc=r.enc, tail=r.tail())


def encode_custom(stamp_ns, frame_id, timebase, points, lidar_id=192, rsvd=(0, 0, 0), point_num=None,
                  point_pad=None, pads=None, enc=ENC_LE, tail=b""):
    """points: structured array with offset_time (ns since timebase), x, y, z (m), reflectivity, tag, line."""
    points = np.asarray(points)
    n = len(points)
    buf = np.zeros(n, CUSTOM_POINT_DTYPE)
    for name in CUSTOM_POINT_FIELDS:
        if points.dtype.names and name in points.dtype.names:
            buf[name] = points[name]
    raw = buf.view(np.uint8).reshape(n, 20) if n else np.zeros((0, 20), np.uint8)
    raw[:, 19] = 0
    if point_pad is not None and n:
        raw[:-1, 19] = point_pad
    m = CdrWriter(_pads_in(pads), enc)
    m.header(stamp_ns, frame_id)
    m.u64(timebase)
    m.u32(n if point_num is None else point_num)
    m.u8(lidar_id)
    for v in rsvd:
        m.u8(v)
    m.u32(n)
    if n:
        m.align(4)
        m._put(raw.tobytes()[:-1])
    return m.getvalue(tail)


def custom_to_pc2_points(custom):
    """/livox/points point array of a scan from its /livox/lidar CustomMsg (decoded dict or (timebase, points)):
    x,y,z copied, intensity = float32(reflectivity), tag, line copied, timestamp = float64(timebase + offset_time).
    This is exactly how the driver built the originals (verified bit-for-bit on all bags)."""
    timebase, p = (custom["timebase"], custom["points"]) if isinstance(custom, dict) else custom
    out = np.zeros(len(p), LIVOX_PC2_DTYPE)
    for a in ("x", "y", "z", "tag", "line"):
        out[a] = p[a]
    out["intensity"] = p["reflectivity"].astype(np.float32)
    out["timestamp"] = (np.uint64(timebase) + p["offset_time"].astype(np.uint64)).astype(np.float64)
    return out


DECODERS = {T_IMAGE: decode_image, T_CINFO: decode_camera_info, T_POINTS: decode_pointcloud2,
            T_LIDAR: decode_custom, T_TF_STATIC: decode_tf}
TYPE_DECODERS = {"sensor_msgs/msg/Image": decode_image, "sensor_msgs/msg/CameraInfo": decode_camera_info,
                 "sensor_msgs/msg/PointCloud2": decode_pointcloud2, "livox_ros_driver2/msg/CustomMsg": decode_custom,
                 "tf2_msgs/msg/TFMessage": decode_tf}


def reencode(type_name, d):
    """Encode a decoded message dict back to bytes (used by the self-test; also a template for Isaac encoders)."""
    common = dict(pads=d["pads"], enc=d["enc"], tail=d["tail"])
    if type_name == "sensor_msgs/msg/Image":
        return encode_image(d["stamp_ns"], d["frame_id"], d["image"], d["encoding"], d["is_bigendian"], d["step"],
                            **common)
    if type_name == "sensor_msgs/msg/CameraInfo":
        return encode_camera_info(d["stamp_ns"], d["frame_id"], d["height"], d["width"], d["K"], d["D"], d["R"],
                                  d["P"], d["distortion_model"], d["binning_x"], d["binning_y"], d["roi"], **common)
    if type_name == "sensor_msgs/msg/PointCloud2":
        return encode_pointcloud2(d["stamp_ns"], d["frame_id"], d["points"], d["fields"], d["height"], d["width"],
                                  d["point_step"], d["row_step"], d["is_bigendian"], d["is_dense"], **common)
    if type_name == "livox_ros_driver2/msg/CustomMsg":
        return encode_custom(d["stamp_ns"], d["frame_id"], d["timebase"], d["points"], d["lidar_id"], d["rsvd"],
                             d["point_num"], d["point_pad"], **common)
    if type_name == "tf2_msgs/msg/TFMessage":
        return encode_tf(d["transforms"], **common)
    raise KeyError(type_name)


# --------------------------------------------------------------------------------------------- partial decode helpers
def decode_image_header(b):
    """Image fields without the pixel data (works on a blob prefix of >= ~80 bytes)."""
    r = CdrReader(b)
    stamp, fid = r.header()
    h, w = r.u32(), r.u32()
    encoding = r.string()
    big = r.u8()
    step = r.u32()
    n = r.u32()
    return dict(stamp_ns=stamp, frame_id=fid, height=h, width=w, encoding=encoding, is_bigendian=big, step=step,
                data_offset=r.o, data_len=n, pads=r.pads, enc=r.enc)


def message_stamp(type_name, b):
    """header.stamp in ns (for TFMessage: the first transform's stamp)."""
    sec, nsec = struct.unpack_from("<iI", b, 8 if type_name == "tf2_msgs/msg/TFMessage" else 4)
    return sec * 1_000_000_000 + nsec


# --------------------------------------------------------------------------------------------- bag access
def bag_dirs(src=SRC):
    """{bag name: bag dir} of the 9 original bags."""
    out = {}
    for scen in sorted(os.listdir(src)):
        p = os.path.join(src, scen)
        if not os.path.isdir(p):
            continue
        for bag in sorted(os.listdir(p)):
            d = os.path.join(p, bag, "bag")
            if os.path.isfile(os.path.join(d, "bag_0.db3")):
                out[bag] = d
    return out


def open_ro(bag_dir):
    db = bag_dir if bag_dir.endswith(".db3") else os.path.join(bag_dir, "bag_0.db3")
    return sqlite3.connect("file:" + db.replace("\\", "/").replace("?", "%3f").replace("#", "%23")
                           + "?mode=ro&immutable=1", uri=True)


def read_topics(c):
    cols = [r[1] for r in c.execute("pragma table_info(topics)")]
    return [dict(zip(cols, r)) for r in c.execute("select * from topics order by id")]


def iter_messages(bag_dir, topics=None):
    """Yield (id, topic name, type, record timestamp ns, blob) in recorded (id) order."""
    c = open_ro(bag_dir)
    tt = {t["id"]: (t["name"], t["type"]) for t in read_topics(c)}
    q = "select id, topic_id, timestamp, data from messages"
    args = ()
    if topics:
        ids = [i for i, (n, _) in tt.items() if n in topics]
        q += " where topic_id in (%s)" % ",".join("?" * len(ids))
        args = ids
    for mid, tid, ts, b in c.execute(q + " order by id", args):
        yield mid, tt[tid][0], tt[tid][1], ts, b
    c.close()


# --------------------------------------------------------------------------------------------- schedule
def schedule(bag_dir):
    """Message schedule of an original bag.

    -> dict(bag, topics=[dict(id, name, type, serialization_format, offered_qos_profiles)],   (exact db rows)
            metadata=<metadata.yaml text>, yaml_topic_order=[names as listed in metadata.yaml],
            messages=[dict(id, topic, t (record ns), stamp (header ns), size, [pads], [tail], ...)])
      /livox/lidar  : + timebase, n (point_num = points.size), lidar_id, t_last (timebase + last offset_time),
                      [point_pad] (hex, only if non-zero)
      /livox/points : + n (width), t_first / t_last (int of the float64 per-point timestamp), height, is_dense
      /tf_static    : + transforms (decoded)
      image         : + height, width, encoding
    Recorded order = messages.id order (== timestamp order; /livox/lidar and /livox/points of a scan share the
    record timestamp, lidar first)."""
    c = open_ro(bag_dir)
    topics = read_topics(c)
    tt = {t["id"]: t for t in topics}
    msgs = []
    rows = c.execute("select id, topic_id, timestamp, length(data) from messages order by id").fetchall()
    for mid, tid, ts, size in rows:
        name, typ = tt[tid]["name"], tt[tid]["type"]
        if typ == "sensor_msgs/msg/Image":
            with c.blobopen("messages", "data", mid, readonly=True) as bl:
                d = decode_image_header(bl.read(256))
            e = dict(height=d["height"], width=d["width"], encoding=d["encoding"])
        else:
            b = c.execute("select data from messages where id=?", (mid,)).fetchone()[0]
            d = TYPE_DECODERS[typ](b)
            if typ == "livox_ros_driver2/msg/CustomMsg":
                p = d["points"]
                e = dict(timebase=d["timebase"], n=d["point_num"], lidar_id=d["lidar_id"],
                         t_last=int(d["timebase"] + (int(p["offset_time"][-1]) if len(p) else 0)))
                if d["point_num"] != len(p):
                    e["n_seq"] = len(p)
                if d["rsvd"] != [0, 0, 0]:
                    e["rsvd"] = d["rsvd"]
                if d["point_pad"] is not None:
                    e["point_pad"] = d["point_pad"].tobytes().hex()
            elif typ == "sensor_msgs/msg/PointCloud2":
                p = d["points"]
                e = dict(n=d["width"], height=d["height"], is_dense=d["is_dense"])
                if len(p) and "timestamp" in p.dtype.names:
                    e.update(t_first=int(p["timestamp"][0]), t_last=int(p["timestamp"][-1]))
            elif typ == "tf2_msgs/msg/TFMessage":
                e = dict(transforms=d["transforms"])
            else:
                e = {}
        m = dict(id=mid, topic=name, t=ts, stamp=d["stamp_ns"] if "stamp_ns" in d else
                 (d["transforms"][0]["stamp_ns"] if d.get("transforms") else None), size=size)
        m.update(e)
        if d["pads"]:
            m["pads"] = pads_to_json(d["pads"])
        if d.get("tail"):
            m["tail"] = d["tail"].hex()
        if d["enc"] != ENC_LE:
            m["enc"] = d["enc"].hex()
        msgs.append(m)
    c.close()
    meta = open(os.path.join(bag_dir, "metadata.yaml"), "rb").read().decode("utf-8")
    return dict(bag=os.path.basename(os.path.dirname(os.path.normpath(bag_dir))), topics=topics, metadata=meta,
                yaml_topic_order=re.findall(r"^\s+name: (\S+)\s*$", meta, re.M), messages=msgs)


def load_schedule(bag):
    """bag name (or path to sched json) -> schedule dict."""
    p = bag if bag.endswith(".json") else os.path.join(SCHED_DIR, bag + ".json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------------------------- writer
def _yaml_q(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def metadata_yaml(topics, counts, t_min, t_max, order=None, file_name="bag_0.db3"):
    """metadata.yaml text in the layout of the originals (rosbag2 Humble, version 5, no trailing newline)."""
    total = sum(counts.values())
    dur = (t_max - t_min) if total else 0
    start = t_min if total else 0
    by_name = {t["name"]: t for t in topics}
    order = [n for n in (order or []) if n in by_name] or [t["name"] for t in sorted(topics, key=lambda t: -t["id"])]
    order += [t["name"] for t in topics if t["name"] not in order]
    L = ["rosbag2_bagfile_information:", "  version: 5", "  storage_identifier: sqlite3", "  duration:",
         f"    nanoseconds: {dur}", "  starting_time:", f"    nanoseconds_since_epoch: {start}",
         f"  message_count: {total}", "  topics_with_message_count:"]
    for n in order:
        t = by_name[n]
        L += ["    - topic_metadata:", f"        name: {n}", f"        type: {t['type']}",
              f"        serialization_format: {t['serialization_format']}",
              f"        offered_qos_profiles: {_yaml_q(t['offered_qos_profiles'])}",
              f"      message_count: {counts.get(n, 0)}"]
    L += ['  compression_format: ""', '  compression_mode: ""', "  relative_file_paths:", f"    - {file_name}",
          "  files:", f"    - path: {file_name}", "      starting_time:", f"        nanoseconds_since_epoch: {start}",
          "      duration:", f"        nanoseconds: {dur}", f"      message_count: {total}"]
    return "\n".join(L)


class RealBagWriter:
    """Writes <out_dir>/bag_0.db3 + metadata.yaml exactly like the original real bags.

    sched: schedule dict (schedule()/load_schedule()); its topics table (ids, names, types, QoS strings) is copied
    verbatim and metadata.yaml lists the topics in the original's order.

        w = RealBagWriter(out, sched)
        for k, m in enumerate(sched["messages"]):
            w.write_slot(k, blob)          # or w.write(topic, record_ns, blob)
        w.close()
    Messages get consecutive ids 1..N in write order, so write them in schedule order to reproduce the original
    (ties such as /livox/lidar + /livox/points with the same record time keep their order)."""

    def __init__(self, out_dir, sched, overwrite=True):
        os.makedirs(out_dir, exist_ok=True)
        self.dir = out_dir
        self.sched = sched
        self.db_path = os.path.join(out_dir, "bag_0.db3")
        for p in (self.db_path, self.db_path + "-journal", os.path.join(out_dir, "metadata.yaml")):
            if os.path.exists(p):
                if not overwrite:
                    raise FileExistsError(p)
                os.remove(p)
        self.c = sqlite3.connect(self.db_path)
        self.c.execute("pragma synchronous=OFF")
        self.c.executescript(
            "CREATE TABLE schema(schema_version INTEGER PRIMARY KEY,ros_distro TEXT NOT NULL);"
            "CREATE TABLE metadata(id INTEGER PRIMARY KEY,metadata_version INTEGER NOT NULL,metadata TEXT NOT NULL);"
            "CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT NOT NULL,type TEXT NOT NULL,"
            "serialization_format TEXT NOT NULL,offered_qos_profiles TEXT NOT NULL);"
            "CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER NOT NULL,timestamp INTEGER NOT NULL, "
            "data BLOB NOT NULL);"
            "CREATE INDEX timestamp_idx ON messages (timestamp ASC);")
        self.c.execute("insert into schema values (3, 'humble')")
        self.topics = [dict(t) for t in sched["topics"]]
        for t in self.topics:
            self.c.execute("insert into topics values (?,?,?,?,?)", (t["id"], t["name"], t["type"],
                                                                     t["serialization_format"],
                                                                     t["offered_qos_profiles"]))
        self.tid = {t["name"]: t["id"] for t in self.topics}
        self.counts = {t["name"]: 0 for t in self.topics}
        self.t_min = self.t_max = None
        self.next_id = 1
        self._batch = []

    def write(self, topic, record_ns, data):
        record_ns = int(record_ns)
        self._batch.append((self.next_id, self.tid[topic], record_ns, sqlite3.Binary(data)))
        self.next_id += 1
        self.counts[topic] += 1
        self.t_min = record_ns if self.t_min is None else min(self.t_min, record_ns)
        self.t_max = record_ns if self.t_max is None else max(self.t_max, record_ns)
        if len(self._batch) >= 64:
            self.flush()

    def write_slot(self, k, data):
        """Write schedule message k (its topic and record timestamp) with blob `data`."""
        m = self.sched["messages"][k]
        if self.next_id != k + 1:
            raise ValueError("slot %d written out of order (next id %d)" % (k, self.next_id))
        self.write(m["topic"], m["t"], data)

    def flush(self):
        if self._batch:
            self.c.executemany("insert into messages (id,topic_id,timestamp,data) values (?,?,?,?)", self._batch)
            self._batch = []

    def close(self):
        self.flush()
        self.c.commit()
        self.c.close()
        txt = metadata_yaml(self.topics, self.counts, self.t_min, self.t_max, self.sched.get("yaml_topic_order"))
        with open(os.path.join(self.dir, "metadata.yaml"), "wb") as f:
            f.write(txt.encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if a[0] is None:
            self.close()
        else:
            self.c.close()


# --------------------------------------------------------------------------------------------- LiDAR rays
def _fill_line_dirs(idx_ok, u_ok, idx_bad, n_lines=4):
    """Directions for the no-return points of ONE laser line from its returns, in firing (index) order.
    Each MID-360 line spins in azimuth at a near-constant rate (~1.34 deg per same-line step, i.e. ~13 turns per
    0.1 s scan) while its elevation drifts slowly, so (unwrapped azimuth, elevation) are interpolated linearly
    in the point index; the azimuth is unwrapped with the line's own spin rate, so gaps longer than half a turn
    (sky) are handled. Ends are extrapolated with the spin rate (azimuth) / held (elevation)."""
    k = idx_ok // n_lines
    kb = idx_bad // n_lines
    az = np.arctan2(u_ok[:, 1], u_ok[:, 0])
    el = np.arcsin(np.clip(u_ok[:, 2], -1, 1))
    if len(k) == 1:
        rate = 0.0
        azu = az
    else:
        dk = np.diff(k)
        dz = (np.diff(az) + np.pi) % (2 * np.pi) - np.pi
        one = dk == 1
        rate = float(np.median(dz[one])) if one.any() else float(np.median(dz / dk))
        dz = dz + 2 * np.pi * np.round((rate * dk - dz) / (2 * np.pi))
        azu = az[0] + np.concatenate([[0.0], np.cumsum(dz)])
    a = np.interp(kb, k, azu)
    lo, hi = kb < k[0], kb > k[-1]
    a[lo] = azu[0] + rate * (kb[lo] - k[0])
    a[hi] = azu[-1] + rate * (kb[hi] - k[-1])
    e = np.interp(kb, k, el)
    ce = np.cos(e)
    return np.stack([ce * np.cos(a), ce * np.sin(a), np.sin(e)], 1)


def scan_rays(points, fill_missing=True):
    """Ray directions of one Livox scan in livox_frame (to replay the scan pattern in Isaac).

    points: /livox/lidar CustomMsg points (offset_time, x, y, z, line, ...) or /livox/points PointCloud2 points
            (x, y, z, line, timestamp -> offset_time = timestamp - timestamp[0] as float64 ns; those carry the
            float64 rounding of absolute ns (~256 ns), so prefer the CustomMsg's exact uint32 offset_time).
    -> (dirs (N,3) float64 unit vectors, ranges (N,) float64 m (0 = no return), offset_time (N,) ns)
    in the message's point order (= firing order: lines 0,1,2,3 interleaved, 4.95 us per point).
    NB offset_time is NOT monotonic in the point order: the scan is 96-point packets whose base times jitter
    (backward jumps of ~0.46 ms ~150 times per scan), while the directions ARE continuous in point order.
    Points without a return (x=y=z=0, ~51 % outdoors, mostly sky) have no direction of their own; with
    fill_missing they get one interpolated from the returns of the same `line` (see _fill_line_dirs),
    otherwise NaN."""
    p = np.asarray(points)
    xyz = np.stack([p["x"], p["y"], p["z"]], 1).astype(np.float64)
    if "offset_time" in p.dtype.names:
        t = p["offset_time"].astype(np.int64)
    else:
        ts = p["timestamp"].astype(np.float64)
        t = ts - ts[0] if len(ts) else ts
    rng = np.linalg.norm(xyz, axis=1)
    ok = rng > 0
    dirs = np.full_like(xyz, np.nan)
    dirs[ok] = xyz[ok] / rng[ok, None]
    rng = np.where(ok, rng, 0.0)
    if fill_missing and (~ok).any() and ok.any():
        lines = p["line"] if "line" in p.dtype.names else np.arange(len(p)) % 4
        idx = np.arange(len(p))
        for ln in np.unique(lines):
            sel = lines == ln
            good, bad = idx[sel & ok], idx[sel & ~ok]
            if not len(bad):
                continue
            if not len(good):  # whole line without returns: borrow the neighbouring line's trajectory
                good = idx[ok]
            dirs[bad] = _fill_line_dirs(good, dirs[good], bad)
    return dirs, rng, t


def az_el(dirs):
    """(azimuth, elevation) in degrees of livox_frame unit vectors (azimuth from +X towards +Y, elevation from XY)."""
    d = np.asarray(dirs)
    return np.degrees(np.arctan2(d[:, 1], d[:, 0])), np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))


# --------------------------------------------------------------------------------------------- CLI
def main(argv):
    """python real/bagio_real.py [bag-name-substring ...]  -> real/sched/<bag>.json"""
    os.makedirs(SCHED_DIR, exist_ok=True)
    from collections import Counter
    for bag, d in bag_dirs().items():
        if argv and not any(a in bag for a in argv):
            continue
        s = schedule(d)
        with open(os.path.join(SCHED_DIR, bag + ".json"), "w", encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False, separators=(",", ":"))
        print(bag, len(s["messages"]), dict(Counter(m["topic"] for m in s["messages"])), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
