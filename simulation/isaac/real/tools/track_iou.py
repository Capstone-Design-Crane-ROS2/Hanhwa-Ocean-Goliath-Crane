"""track_iou.py <tracks dir> -> per scenario: mean best IoU of projected track boxes vs original detections (verify/camera/dets),
fraction of in-view projected people with IoU < 0.3 (misplaced / absent), and original boxes left unexplained."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag_people as dp
d = sys.argv[1]
for s in ["S0%d" % i for i in range(1, 10)]:
    tr = json.load(open(os.path.join(d, s + ".json"), encoding="utf-8"))
    T = {}
    for p in tr["people"]:
        S = np.array([x[:3] for x in p["samples"]], float)
        pose = [x[5] for x in p["samples"]]
        h = np.array([{"squat": 0.62, "bend": 0.8}.get(q, 1.0) for q in pose]) * float(p.get("height_m", 1.7))
        T[p["id"]] = dict(t=S[:, 0], x=S[:, 1], y=S[:, 2], h=h, segs=p["segments"])
    dets = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "verify", "camera", "dets", s + ".json")))["frames"]
    ious, unexpl, n_o = [], 0, 0
    for f in dets[::2]:
        t = f["stamp"]; pb = []
        for pid, P in T.items():
            if not any(g0 - 25e6 <= t <= g1 + 25e6 for g0, g1 in P["segs"]):
                continue
            b = dp.proj_box(np.interp(t, P["t"], P["x"]), np.interp(t, P["t"], P["y"]), np.interp(t, P["t"], P["h"]), t)
            if b is None or b[2] < 0 or b[0] > 1280 or b[3] < 0 or b[1] > 720:
                continue
            b = np.clip(b, [0, 0, 0, 0], [1280, 720, 1280, 720])
            if (b[3] - b[1]) < 40:
                continue
            pb.append(b)
            ious.append(max([dp.iou(b, o[:4]) for o in f["o"]] or [0]))
        for o in f["o"]:
            if o[3] - o[1] >= 40:
                n_o += 1
                unexpl += max([dp.iou(o[:4], b) for b in pb] or [0]) < 0.3
    ious = np.array(ious)
    print(s, "mean IoU %.3f  in-view tracks IoU<0.3: %.1f%%  orig boxes unexplained: %.1f%%" % (ious.mean(), 100 * (ious < 0.3).mean(), 100 * unexpl / max(n_o, 1)))
