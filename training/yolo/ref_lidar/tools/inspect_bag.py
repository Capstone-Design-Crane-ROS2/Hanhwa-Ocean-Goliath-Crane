import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bagread import *  # noqa

bag = sys.argv[1]
con, topics = open_bag(bag)
print("topics:", sorted(topics))
tfs, ci = load_static(con, topics)
print("--- TF")
for k, t in tfs.items():
    print(k, json.dumps(t))
print("--- camera_info")
print({k: ci[k] for k in ("frame", "h", "w", "model", "d", "k")})
print("--- GT frames")
frames = load_gt_frames(con, topics)
print(Counter(f.get("measurement_state") for f in frames))
m = [f for f in frames if f.get("measurement_state") == "MEASURING"]
print(json.dumps(m[0], ensure_ascii=False)[:1800])
print("--- image/lidar stamps")
rgb_stamps = []
for _, buf in msgs(con, topics, "/rgb"):
    c = Cdr(buf)
    rgb_stamps.append(c.header()[0])
lidar = []
for i, (_, buf) in enumerate(msgs(con, topics, "/point_cloud_A")):
    c = Cdr(buf)
    lidar.append(c.header()[0])
print("rgb n", len(rgb_stamps), "median dt ms", float(np.median(np.diff(rgb_stamps))) / 1e6)
print("lidar n", len(lidar), "median dt ms", float(np.median(np.diff(lidar))) / 1e6)
cam = m[0]["camera_stamp_ns"]
ls = m[0].get("lidar_stamps_ns")
print("cam stamp in rgb:", cam in rgb_stamps, " lidar stamps in msgs:", [s in lidar for s in (ls or [])])
print("lidar-cam offsets ms:", [(s - cam) / 1e6 for s in (ls or [])])
