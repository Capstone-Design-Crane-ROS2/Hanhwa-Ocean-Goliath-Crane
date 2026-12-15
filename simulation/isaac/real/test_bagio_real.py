"""Self-test of real/bagio_real.py against the original real bags (read-only).

  python real/test_bagio_real.py            # round-trip samples of all 9 bags + PC2/CustomMsg consistency + rays
  python real/test_bagio_real.py --rebuild  # + rebuild S07 completely through RealBagWriter, compare, delete
"""
import filecmp
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bagio_real as B  # noqa: E402

TMP = os.path.join(B.HERE, "_tmp_rebuild")
SAMPLES_PER_TOPIC = 25


def sample_ids(c, tid, k=SAMPLES_PER_TOPIC):
    ids = [r[0] for r in c.execute("select id from messages where topic_id=? order by id", (tid,))]
    if len(ids) <= k + 2:
        return ids
    pick = set(ids[i] for i in np.linspace(0, len(ids) - 1, k + 2).round().astype(int))
    return sorted(pick | {ids[0], ids[-1]})


def test_roundtrip():
    """decode -> encode == original bytes, for first/last/evenly spaced messages of every topic of every bag.
    Also: encoding WITHOUT the captured pads differs from the original only inside alignment pads."""
    tot, bad = Counter(), Counter()
    pad_only = Counter()
    for bag, d in B.bag_dirs().items():
        c = B.open_ro(d)
        for t in B.read_topics(c):
            for mid in sample_ids(c, t["id"]):
                b = c.execute("select data from messages where id=?", (mid,)).fetchone()[0]
                m = B.TYPE_DECODERS[t["type"]](b)
                e = B.reencode(t["type"], m)
                tot[t["name"]] += 1
                if e != b:
                    bad[t["name"]] += 1
                    print("  MISMATCH", bag, t["name"], mid, len(b), len(e))
                    continue
                # without pads: identical length, differences only at recorded pad offsets
                m2 = dict(m, pads={}, point_pad=None) if "point_pad" in m else dict(m, pads={})
                e2 = B.reencode(t["type"], m2)
                assert len(e2) == len(b)
                diff = np.nonzero(np.frombuffer(e2, np.uint8) != np.frombuffer(b, np.uint8))[0]
                allowed = set()
                for off, p in m["pads"].items():
                    allowed.update(range(off, off + len(p)))
                if m.get("point_pad") is not None:
                    n = len(m["points"])
                    start = len(b) - len(m["tail"]) - (20 * n - 1)
                    allowed.update(range(start + 19, start + 20 * n - 1, 20))
                assert set(diff.tolist()) <= allowed, (bag, t["name"], mid, diff[:10])
                if len(diff):
                    pad_only[t["name"]] += 1
        c.close()
    print("round-trip messages:", dict(tot))
    print("round-trip mismatches:", dict(bad) or "none")
    print("messages whose pads are non-zero (encoder needs pads= for byte equality):", dict(pad_only))
    assert not bad


def test_pc2_vs_custom():
    """The /livox/points scan equals the /livox/lidar scan with the same stamp: x,y,z, intensity=reflectivity,
    tag, line, timestamp = float64(timebase + offset_time)."""
    stats = Counter()
    for bag, d in B.bag_dirs().items():
        c = B.open_ro(d)
        tid = {t["name"]: t["id"] for t in B.read_topics(c)}
        lid = sample_ids(c, tid[B.T_LIDAR], 10)
        for mid in lid:
            ts, bl = c.execute("select timestamp, data from messages where id=?", (mid,)).fetchone()
            bp = c.execute("select data from messages where topic_id=? and timestamp=?", (tid[B.T_POINTS], ts)).fetchone()[0]
            L, P = B.decode_custom(bl), B.decode_pointcloud2(bp)
            lp, pp = L["points"], P["points"]
            assert L["stamp_ns"] == P["stamp_ns"] == L["timebase"], (bag, mid)
            assert len(lp) == len(pp) == L["point_num"] == P["width"]
            for a in "xyz":
                assert np.array_equal(lp[a], pp[a])
            assert np.array_equal(lp["reflectivity"].astype(np.float32), pp["intensity"])
            assert np.array_equal(lp["tag"], pp["tag"]) and np.array_equal(lp["line"], pp["line"])
            assert np.array_equal((np.uint64(L["timebase"]) + lp["offset_time"].astype(np.uint64)).astype(np.float64),
                                  pp["timestamp"])
            # an Isaac encoder can make the PointCloud2 from the CustomMsg arrays alone
            assert B.encode_pointcloud2(P["stamp_ns"], P["frame_id"], B.custom_to_pc2_points(L), pads=P["pads"]) == bytes(bp)
            stats["scans"] += 1
        c.close()
    print("PointCloud2 == CustomMsg (same scan) for", stats["scans"], "scan pairs")


def test_scan_rays():
    d = B.bag_dirs()
    bag = [k for k in d if "s07" in k][0]
    for mid, name, typ, ts, b in B.iter_messages(d[bag], {B.T_LIDAR}):
        L = B.decode_custom(b)
        dirs, rng, t = B.scan_rays(L["points"])
        p = L["points"]
        xyz = np.stack([p["x"], p["y"], p["z"]], 1).astype(np.float64)
        ok = rng > 0
        assert np.allclose(dirs[ok] * rng[ok, None], xyz[ok], atol=1e-6)
        assert np.allclose(np.linalg.norm(dirs, axis=1), 1)
        assert np.array_equal(t, p["offset_time"].astype(np.int64))
        # hide 10 % of the returns: interpolated directions vs the true ones
        hide = ok & (np.random.default_rng(0).random(len(p)) < 0.1)
        q = p.copy()
        for a in "xyz":
            q[a][hide] = 0
        d2, _, _ = B.scan_rays(q)
        err = np.degrees(np.arccos(np.clip((d2[hide] * dirs[hide]).sum(1), -1, 1)))
        assert np.median(err) < 0.05 and np.percentile(err, 99) < 1.0, np.percentile(err, [50, 99])
        break
    print("scan_rays: dirs*range == xyz for returns, unit dirs everywhere, offset_time exact; "
          "no-return fill error on hidden returns median %.3f deg, p99 %.3f deg" % (np.median(err), np.percentile(err, 99)))


def test_schedule_files():
    for bag, d in B.bag_dirs().items():
        s = B.load_schedule(bag)
        c = B.open_ro(d)
        rows = c.execute("select id, topic_id, timestamp, length(data) from messages order by id").fetchall()
        tn = {t["id"]: t["name"] for t in B.read_topics(c)}
        assert s["topics"] == B.read_topics(c)
        assert [(m["id"], m["topic"], m["t"], m["size"]) for m in s["messages"]] == [(i, tn[t], ts, n) for i, t, ts, n in rows]
        assert s["metadata"] == open(os.path.join(d, "metadata.yaml"), encoding="utf-8").read()
        counts = Counter(m["topic"] for m in s["messages"])
        ts = [m["t"] for m in s["messages"]]
        assert B.metadata_yaml(s["topics"], counts, min(ts), max(ts), s["yaml_topic_order"]) == s["metadata"], bag
        c.close()
    print("schedules: topics/QoS, message order/timestamps/sizes and regenerated metadata.yaml match all 9 bags")


def test_rebuild(key="s07"):
    d = B.bag_dirs()
    bag = [k for k in d if key in k][0]
    src = d[bag]
    out = os.path.join(TMP, bag)
    sched = B.schedule(src)
    t0 = time.time()
    try:
        w = B.RealBagWriter(out, sched)
        k = 0
        for mid, name, typ, ts, b in B.iter_messages(src):
            m = sched["messages"][k]
            assert (m["id"], m["topic"], m["t"]) == (mid, name, ts)
            w.write_slot(k, B.reencode(typ, B.TYPE_DECODERS[typ](b)))
            k += 1
        w.close()
        t1 = time.time()
        a, r = B.open_ro(src), sqlite3.connect(os.path.join(out, "bag_0.db3"))
        for tab in ("schema", "metadata", "topics"):
            assert a.execute("select * from " + tab).fetchall() == r.execute("select * from " + tab).fetchall(), tab
        assert [x[4] for x in a.execute("select * from sqlite_master order by name")] == \
               [x[4] for x in r.execute("select * from sqlite_master order by name")]
        q = "select id, topic_id, timestamp, data from messages order by id"
        n = 0
        for x, y in zip(a.execute(q), r.execute(q)):
            assert x == y, ("message differs", x[:3], y[:3])
            n += 1
        assert n == a.execute("select count(*) from messages").fetchone()[0] == r.execute("select count(*) from messages").fetchone()[0]
        a.close()
        r.close()
        same_yaml = filecmp.cmp(os.path.join(src, "metadata.yaml"), os.path.join(out, "metadata.yaml"), shallow=False)
        assert same_yaml
        sa, sr = os.path.getsize(os.path.join(src, "bag_0.db3")), os.path.getsize(os.path.join(out, "bag_0.db3"))
        same_file = filecmp.cmp(os.path.join(src, "bag_0.db3"), os.path.join(out, "bag_0.db3"), shallow=False)
        print(f"rebuild {bag}: {n} messages identical (id, topic, timestamp, blob), schema/topics/metadata tables "
              f"identical, metadata.yaml byte-identical; db3 size orig {sa} vs rebuilt {sr}, whole db3 file "
              f"{'byte-identical' if same_file else 'differs (sqlite page layout only, not part of the bag format)'}; "
              f"write {t1 - t0:.1f} s, compare {time.time() - t1:.1f} s")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        print("deleted", TMP, "->", "gone" if not os.path.exists(TMP) else "STILL THERE")


if __name__ == "__main__":
    test_schedule_files()
    test_roundtrip()
    test_pc2_vs_custom()
    test_scan_rays()
    if "--rebuild" in sys.argv:
        test_rebuild()
    print("ALL OK")
