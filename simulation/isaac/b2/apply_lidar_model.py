"""Apply b2/lidar_model.py to the /point_cloud_A messages of an existing Isaac bag in place (no re-render).
A marker file <bag>/lidar_model.json stops it from being applied twice; a fresh recording (run_isaac.py) applies
the model itself and writes the same marker.
  capstone_yolo\\venv\\Scripts\\python.exe b2\\apply_lidar_model.py [keys]"""
import glob, json, os, sqlite3, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lidar_model as lm  # noqa: E402
sys.path.insert(0, lm.ROOT)
import rosbag_io as rb  # noqa: E402
import scene_lib as sl  # noqa: E402


def header_ns(b):
    r = rb._R(b)
    sec = r.i32()
    ns = r.u32()
    return sec * 1_000_000_000 + ns


def apply(key):
    sc = glob.glob(os.path.join(lm.ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0]
    bag = os.path.basename(sc)[:-5]
    d = os.path.join(lm.ROOT, "out", bag + "_isaac")
    mark = os.path.join(d, "lidar_model.json")
    if os.path.exists(mark):
        print(key, "already applied", flush=True)
        return
    scene = sl.load_scene(sc)
    M = lm.LidarModel(scene, scene["rig"], log=lambda *a: print("  ", *a))
    c = sqlite3.connect(os.path.join(d, "bag_0.db3"))
    tid = c.execute("select id from topics where name='/point_cloud_A'").fetchone()[0]
    rows = c.execute("select id, data from messages where topic_id=?", (tid,)).fetchall()
    width = scene["rig"]["lidar"]["points_per_msg"]
    frame = scene["rig"]["lidar"]["frame"]
    t = time.time()
    for i, (rid, b) in enumerate(rows):
        b = bytes(b)
        m = rb.read_pc2(b)
        st = header_ns(b)
        pts = np.frombuffer(m["data"], np.float32).reshape(-1, m["point_step"] // 4)[:, :3]
        out = M.apply(pts, st)
        c.execute("update messages set data=? where id=?", (rb.ser_pc2(st, frame, out, width=width if len(out) <= width else None), rid))
        if i % 50 == 0:
            c.commit()
    c.commit()
    c.execute("vacuum")
    c.close()
    json.dump(dict(model="b2/lidar_model.py", background="b2/lidar_bg.npz", applied="offline", messages=len(rows)), open(mark, "w"), indent=1)
    print(key, bag, len(rows), "revolutions rewritten", f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:] or ["01", "02", "03", "04", "06", "07", "08", "09", "10", "12"]:
        apply(k)
