"""Independent format check: Isaac re-created real bag vs original (own sqlite + CDR parsing, no bagio_real).

python verify_bag.py <Sxx> -> results/<bag>.json
"""
import json
import os
import sqlite3
import struct
import sys
import time

import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))

SRC = _BAGS_REAL
ISA = os.path.join(_ISAAC_DIR, "out", "real_bags")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def ro(db):
    return sqlite3.connect("file:" + db.replace("\\", "/") + "?mode=ro&immutable=1", uri=True)


class Cur:
    def __init__(s, b):
        assert bytes(b[:4]) == b"\x00\x01\x00\x00", bytes(b[:4])
        s.b, s.o = b, 4

    def al(s, n):
        s.o += (-(s.o - 4)) % n

    def u(s, fmt, n):
        s.al(n)
        v = struct.unpack_from(fmt, s.b, s.o)[0]
        s.o += n
        return v

    def u8(s):
        v = s.b[s.o]
        s.o += 1
        return v

    def s(s):
        n = s.u("<I", 4)
        v = bytes(s.b[s.o:s.o + n - 1]).decode()
        assert s.b[s.o + n - 1] == 0
        s.o += n
        return v

    def hdr(s):
        sec = s.u("<i", 4)
        ns = s.u("<I", 4)
        return sec * 10**9 + ns, s.s()


def p_image(b):
    c = Cur(b)
    st, fid = c.hdr()
    h, w = c.u("<I", 4), c.u("<I", 4)
    enc = c.s()
    be = c.u8()
    step = c.u("<I", 4)
    n = c.u("<I", 4)
    return dict(stamp=st, fid=fid, h=h, w=w, enc=enc, be=be, step=step, n=n, off=c.o)


def p_pc2(b):
    c = Cur(b)
    st, fid = c.hdr()
    h, w = c.u("<I", 4), c.u("<I", 4)
    fields = []
    for _ in range(c.u("<I", 4)):
        fields.append((c.s(), c.u("<I", 4), c.u8(), c.u("<I", 4)))
    be = c.u8()
    ps, rs = c.u("<I", 4), c.u("<I", 4)
    n = c.u("<I", 4)
    off = c.o
    c.o += n
    dense = c.u8()
    return dict(stamp=st, fid=fid, h=h, w=w, fields=fields, be=be, ps=ps, rs=rs, n=n, off=off, dense=dense, end=c.o)


def p_custom(b):
    c = Cur(b)
    st, fid = c.hdr()
    tb = c.u("<Q", 8)
    pn = c.u("<I", 4)
    lid = c.u8()
    rsvd = [c.u8(), c.u8(), c.u8()]
    n = c.u("<I", 4)
    c.al(4)
    off = c.o
    end = off + (20 * n - 1 if n else 0)
    return dict(stamp=st, fid=fid, tb=tb, pn=pn, lid=lid, rsvd=rsvd, n=n, off=off, end=end)


def p_stamp_generic(b):
    c = Cur(b)
    return c.hdr()


def p_tf(b):
    c = Cur(b)
    n = c.u("<I", 4)
    return c.hdr() if n else (None, None)


PC2_DT = np.dtype({"names": ["x", "y", "z", "intensity", "tag", "line", "timestamp"],
                   "formats": ["<f4", "<f4", "<f4", "<f4", "u1", "u1", "<f8"],
                   "offsets": [0, 4, 8, 12, 16, 17, 18], "itemsize": 26})
CP_DT = np.dtype({"names": ["ot", "x", "y", "z", "refl", "tag", "line", "pad"],
                  "formats": ["<u4", "<f4", "<f4", "<f4", "u1", "u1", "u1", "u1"],
                  "offsets": [0, 4, 8, 12, 16, 17, 18, 19], "itemsize": 20})


def custom_pts(b, d):
    raw = np.zeros(20 * d["n"], np.uint8)
    raw[:20 * d["n"] - 1] = np.frombuffer(b, np.uint8, 20 * d["n"] - 1, d["off"])
    return raw.view(CP_DT), raw.reshape(-1, 20)


def find_bag(scen, root):
    for s in os.listdir(root):
        if s.startswith(scen):
            p = os.path.join(root, s)
            for bag in os.listdir(p):
                d = os.path.join(p, bag, "bag")
                if os.path.isfile(os.path.join(d, "bag_0.db3")):
                    return s, bag, d
    raise FileNotFoundError(scen)


class Acc:
    """counts of mismatches with the first few examples"""

    def __init__(s):
        s.d = {}

    def bad(s, key, ex):
        e = s.d.setdefault(key, [0, []])
        e[0] += 1
        if len(e[1]) < 3:
            e[1].append(ex)

    def out(s):
        return {k: {"count": v[0], "examples": v[1]} for k, v in s.d.items()}


def main(scen):
    t0 = time.time()
    sname, bag, od = find_bag(scen, SRC)
    _, bag2, idir = find_bag(scen, ISA)
    assert bag == bag2
    co, ci = ro(os.path.join(od, "bag_0.db3")), ro(os.path.join(idir, "bag_0.db3"))
    R = dict(scenario=sname, bag=bag, orig=od, isaac=idir)
    A = Acc()
    # ---------------- sqlite structure
    q = lambda c, s: c.execute(s).fetchall()
    R["sqlite_master_equal"] = q(co, "select type,name,tbl_name,sql from sqlite_master order by name") == \
        q(ci, "select type,name,tbl_name,sql from sqlite_master order by name")
    R["schema_table_equal"] = q(co, "select * from schema") == q(ci, "select * from schema")
    R["schema_table"] = q(ci, "select * from schema")
    R["metadata_table_equal"] = q(co, "select * from metadata") == q(ci, "select * from metadata")
    to, ti = q(co, "select * from topics order by id"), q(ci, "select * from topics order by id")
    R["topics_table_equal"] = to == ti
    R["topics"] = [dict(id=t[0], name=t[1], type=t[2], fmt=t[3]) for t in ti]
    tn = {t[0]: t[1] for t in to}
    R["file_size"] = dict(orig=os.path.getsize(os.path.join(od, "bag_0.db3")),
                          isaac=os.path.getsize(os.path.join(idir, "bag_0.db3")))
    R["isaac_integrity_check"] = q(ci, "pragma quick_check")[0][0]
    # metadata.yaml
    mo = open(os.path.join(od, "metadata.yaml"), "rb").read()
    mi = open(os.path.join(idir, "metadata.yaml"), "rb").read()
    R["metadata_yaml_identical"] = mo == mi
    if mo != mi:
        import difflib
        R["metadata_yaml_diff"] = list(difflib.unified_diff(mo.decode().splitlines(), mi.decode().splitlines(),
                                                              lineterm="", n=0))[:40]
    # ---------------- index (id, topic, ts) arrays
    io_ = np.array(q(co, "select id,topic_id,timestamp from messages order by id"), np.int64)
    ii_ = np.array(q(ci, "select id,topic_id,timestamp from messages order by id"), np.int64)
    R["n_messages"] = dict(orig=len(io_), isaac=len(ii_))
    R["index_identical"] = bool(len(io_) == len(ii_) and (io_ == ii_).all())
    cnt = lambda a: {tn[int(k)]: int(v) for k, v in zip(*np.unique(a[:, 1], return_counts=True))}
    R["counts"] = dict(orig=cnt(io_), isaac=cnt(ii_))
    R["record_ts_monotonic_isaac"] = bool((np.diff(ii_[:, 2]) >= 0).all())
    if not R["index_identical"]:
        n = min(len(io_), len(ii_))
        bad = np.nonzero((io_[:n] != ii_[:n]).any(1))[0]
        R["index_first_mismatch"] = int(bad[0]) if len(bad) else n
    # ---------------- per message
    img = dict(n=0, byte_identical=0, mad=[], frac_px_equal=[], dup_prev_isaac=0, dup_prev_orig=0)
    lid = dict(scans=0, pts=0, xyz_bytes_equal=0, refl_equal=0, tag_equal=0, all5_equal=0,
               zero_orig=0, zero_isaac=0, zero_to_ret=0, ret_to_zero=0, ret_moved=0, nonfinite_isaac=0,
               changed_per_scan=[], max_range_isaac=0.0, other_fields_changed_where_xyz_equal=0)
    pcs = dict(scans=0, pts=0, consistent_isaac=0, consistent_orig=0, xyz_equal_orig=0)
    ident = {}
    prev_img = {"o": None, "i": None}
    last_lidar = {"o": None, "i": None}
    so = co.execute("select id,topic_id,timestamp,data from messages order by id")
    si = ci.execute("select id,topic_id,timestamp,data from messages order by id")
    for (ido, tid, tso, bo), (idi, tidi, tsi, bi) in zip(so, si):
        topic = tn[tid]
        if (ido, tid, tso) != (idi, tidi, tsi):
            A.bad("row", [ido, idi])
            continue
        e = ident.setdefault(topic, [0, 0])
        e[0] += 1
        e[1] += bo == bi
        if topic.endswith("image_raw"):
            do, di = p_image(bo), p_image(bi)
            for k in ("stamp", "fid", "h", "w", "enc", "be", "step", "n", "off"):
                if do[k] != di[k]:
                    A.bad("image_" + k, [ido, do[k], di[k]])
            if bo[:do["off"]] != bi[:di["off"]]:
                A.bad("image_nonpixel_prefix_bytes", ido)
            if bo[do["off"] + do["n"]:] != bi[di["off"] + di["n"]:]:
                A.bad("image_tail_bytes", ido)
            a = np.frombuffer(bo, np.uint8, do["n"], do["off"]).reshape(do["h"], do["step"])
            b = np.frombuffer(bi, np.uint8, di["n"], di["off"]).reshape(di["h"], di["step"])
            img["n"] += 1
            img["byte_identical"] += bo == bi
            img["mad"].append(float(np.abs(a.astype(np.int16) - b).mean()))
            img["frac_px_equal"].append(float((a.reshape(do["h"], do["w"], 3) == b.reshape(do["h"], do["w"], 3)).all(2).mean()))
            if prev_img["i"] is not None and prev_img["i"] == bi[di["off"]:]:
                img["dup_prev_isaac"] += 1
            if prev_img["o"] is not None and prev_img["o"] == bo[do["off"]:]:
                img["dup_prev_orig"] += 1
            prev_img = {"o": bo[do["off"]:], "i": bi[di["off"]:]}
        elif topic == "/livox/lidar":
            do, di = p_custom(bo), p_custom(bi)
            for k in ("stamp", "fid", "tb", "pn", "lid", "rsvd", "n", "off", "end"):
                if do[k] != di[k]:
                    A.bad("lidar_" + k, [ido, do[k], di[k]])
            if len(bo) != len(bi):
                A.bad("lidar_len", [ido, len(bo), len(bi)])
                continue
            if bo[:do["off"]] != bi[:di["off"]] or bo[do["end"]:] != bi[di["end"]:]:
                A.bad("lidar_nonpoint_bytes", ido)
            po, ro_ = custom_pts(bo, do)
            pi, ri = custom_pts(bi, di)
            for k in ("ot", "line", "pad"):
                if not (po[k] == pi[k]).all():
                    A.bad("lidar_point_" + k, [ido, int((po[k] != pi[k]).sum())])
            xe = (ro_[:, 4:16] == ri[:, 4:16]).all(1)
            re_ = po["refl"] == pi["refl"]
            te = po["tag"] == pi["tag"]
            zo = (po["x"] == 0) & (po["y"] == 0) & (po["z"] == 0)
            zi = (pi["x"] == 0) & (pi["y"] == 0) & (pi["z"] == 0)
            fin = np.isfinite(pi["x"]) & np.isfinite(pi["y"]) & np.isfinite(pi["z"])
            n = do["n"]
            lid["scans"] += 1
            lid["pts"] += n
            lid["xyz_bytes_equal"] += int(xe.sum())
            lid["refl_equal"] += int(re_.sum())
            lid["tag_equal"] += int(te.sum())
            lid["all5_equal"] += int((xe & re_ & te).sum())
            lid["other_fields_changed_where_xyz_equal"] += int((xe & ~(re_ & te)).sum())
            lid["zero_orig"] += int(zo.sum())
            lid["zero_isaac"] += int(zi.sum())
            lid["zero_to_ret"] += int((zo & ~zi).sum())
            lid["ret_to_zero"] += int((~zo & zi).sum())
            lid["ret_moved"] += int((~zo & ~zi & ~xe).sum())
            lid["nonfinite_isaac"] += int((~fin).sum())
            lid["changed_per_scan"].append(int((~xe).sum()))
            if fin.any():
                r = np.sqrt(pi["x"][fin].astype(float) ** 2 + pi["y"][fin] ** 2 + pi["z"][fin] ** 2)
                lid["max_range_isaac"] = max(lid["max_range_isaac"], float(r.max()))
            last_lidar = {"o": (tso, do, po), "i": (tsi, di, pi)}
        elif topic == "/livox/points":
            do, di = p_pc2(bo), p_pc2(bi)
            for k in ("stamp", "fid", "h", "w", "fields", "be", "ps", "rs", "n", "off", "dense", "end"):
                if do[k] != di[k]:
                    A.bad("points_" + k, [ido, str(do[k]), str(di[k])])
            if len(bo) != len(bi):
                A.bad("points_len", [ido, len(bo), len(bi)])
                continue
            if bo[:do["off"]] != bi[:di["off"]] or bo[do["off"] + do["n"]:] != bi[di["off"] + di["n"]:]:
                A.bad("points_nondata_bytes", ido)
            ao = np.frombuffer(bo, PC2_DT, do["n"] // 26, do["off"])
            ai = np.frombuffer(bi, PC2_DT, di["n"] // 26, di["off"])
            for k in ("timestamp", "line"):
                if ao[k].tobytes() != ai[k].tobytes():
                    A.bad("points_point_" + k, ido)
            pcs["scans"] += 1
            pcs["pts"] += len(ai)
            ro2 = np.frombuffer(bo, np.uint8, do["n"], do["off"]).reshape(-1, 26)
            ri2 = np.frombuffer(bi, np.uint8, di["n"], di["off"]).reshape(-1, 26)
            pcs["xyz_equal_orig"] += int((ro2[:, :12] == ri2[:, :12]).all(1).sum())
            for side, arr, rawp in (("orig", ao, None), ("isaac", ai, None)):
                L = last_lidar["o" if side == "orig" else "i"]
                ts = tso
                if L is None or L[0] != ts or len(L[2]) != len(arr):
                    A.bad("points_no_matching_lidar_" + side, ido)
                    continue
                _, dl, pl = L
                if dl["stamp"] != (do if side == "orig" else di)["stamp"]:
                    A.bad("points_vs_lidar_header_stamp_" + side, ido)
                ok = np.ones(len(arr), bool)
                for f in ("x", "y", "z"):
                    ok &= arr[f].view("<u4") == pl[f].view("<u4")
                ok &= arr["intensity"] == pl["refl"].astype(np.float32)
                ok &= arr["tag"] == pl["tag"]
                ok &= arr["line"] == pl["line"]
                ok &= arr["timestamp"] == (np.uint64(dl["tb"]) + pl["ot"].astype(np.uint64)).astype(np.float64)
                pcs["consistent_" + side] += int(ok.sum())
                if not ok.all():
                    A.bad("points_vs_lidar_" + side, [ido, int((~ok).sum())])
        elif topic.endswith("camera_info"):
            if p_stamp_generic(bo) != p_stamp_generic(bi):
                A.bad("camera_info_header", ido)
        elif topic == "/tf_static":
            if p_tf(bo) != p_tf(bi):
                A.bad("tf_header", ido)
    R["byte_identical_messages_per_topic"] = {k: dict(total=v[0], identical=int(v[1])) for k, v in ident.items()}
    mad = np.array(img["mad"])
    fe = np.array(img["frac_px_equal"])
    R["image"] = dict(n=img["n"], byte_identical_to_orig=int(img["byte_identical"]),
                      mean_abs_diff=dict(mean=float(mad.mean()), min=float(mad.min()), p5=float(np.percentile(mad, 5)),
                                         median=float(np.median(mad)), max=float(mad.max())),
                      frac_pixels_equal=dict(mean=float(fe.mean()), max=float(fe.max())),
                      frames_identical_to_previous=dict(isaac=img["dup_prev_isaac"], orig=img["dup_prev_orig"]))
    cps = np.array(lid.pop("changed_per_scan"))
    P = lid["pts"]
    lid.update(frac_xyz_bytes_equal=lid["xyz_bytes_equal"] / P, frac_all5_equal=lid["all5_equal"] / P,
               frac_zero_orig=lid["zero_orig"] / P, frac_zero_isaac=lid["zero_isaac"] / P,
               changed_per_scan=dict(mean=float(cps.mean()), median=float(np.median(cps)), max=int(cps.max()),
                                     scans_with_no_change=int((cps == 0).sum())))
    R["lidar"] = lid
    pcs.update(frac_consistent_isaac=pcs["consistent_isaac"] / max(pcs["pts"], 1),
               frac_consistent_orig=pcs["consistent_orig"] / max(pcs["pts"], 1),
               frac_xyz_equal_orig=pcs["xyz_equal_orig"] / max(pcs["pts"], 1))
    R["points"] = pcs
    R["mismatches"] = A.out()
    R["seconds"] = round(time.time() - t0, 1)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, bag + ".json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: R[k] for k in ("bag", "index_identical", "metadata_yaml_identical", "topics_table_equal",
                                        "mismatches", "seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
