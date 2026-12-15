"""Rewrite the /eval/ground_truth messages of the Isaac b2 bags with the current scene_lib.ground_truth_json
(GT does not depend on rendering), keeping each message's record time and protocol fields."""
import glob, json, os, sqlite3, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import rosbag_io as rb, scene_lib as sl
for key in sys.argv[1:] or ["01", "02", "03", "04", "06", "07", "08", "09", "10", "12"]:
    sc_p = glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0]
    sc = json.load(open(sc_p, encoding="utf-8"))
    sched = json.load(open(os.path.join(ROOT, "b2", "sched", sc["bag_name"] + ".json")))
    c = sqlite3.connect(os.path.join(ROOT, "out", sc["bag_name"] + "_isaac", "bag_0.db3"))
    tid = c.execute("select id from topics where name='/eval/ground_truth'").fetchone()[0]
    rows = c.execute("select id, timestamp from messages where topic_id=? order by timestamp, id", (tid,)).fetchall()
    gts = [m for m in sched["messages"] if m[0] == "/eval/ground_truth"]
    assert len(rows) == len(gts) and all(r[1] == m[1] for r, m in zip(rows, gts)), "schedule mismatch"
    for (rid, _), m in zip(rows, gts):
        g = m[3]
        c.execute("update messages set data=? where id=?", (sqlite3.Binary(rb.ser_string(sl.ground_truth_json(sc, g["state"], g["index"], m[2], g["lidar"] or []))), rid))
    c.commit()
    print(key, len(rows), "GT messages rewritten")
