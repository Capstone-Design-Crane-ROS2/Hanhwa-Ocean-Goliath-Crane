"""Synthetic images where a placed object stands INSIDE a parked yard object (common.BACKGROUND, incl. the three
unlabelled yard stackers): sample_layout never checked the parked positions, so these frames show fused shapes
(a truck through a forklift, a person inside a car) with both labels. Found by the independent label check
(2026-11-26); present since v1. They are left out of every v2 training, tune and test list (YOLO and LiDAR).

Test: the placed object's footprint (its 4 base corners, eval frame) and the parked footprint (half sizes from
BACKGROUND) overlap, separating-axis test, no margin.
Writes dataset/exclude_v2.txt with lines '<set>/<name>' (e.g. synth2/train/s1_000133).
"""
import json

import numpy as np

from common import BACKGROUND, ROOT

D = ROOT / "dataset"
OX, OY = 398.88435030873717, 0.052


def overlap(a, b):
    """convex polygons (4x2) intersect? (separating axis theorem)"""
    for P in (a, b):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]
            n = np.array([-e[1], e[0]])
            pa, pb = a @ n, b @ n
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def main():
    parked = [np.array([[x - hl, y - hw], [x + hl, y - hw], [x + hl, y + hw], [x - hl, y + hw]]) for x, y, _c, hl, hw, _h in BACKGROUND]
    out, per = [], {}
    for sub in ("synth2/train", "synth2_v/train", "synth2_v/vtest"):
        n = 0
        for m in sorted((D / sub / "meta").glob("*.json")):
            j = json.load(open(m, encoding="utf-8"))
            hit = False
            for o in j["all_objects"]:
                base = np.asarray(o["corners"])[:4, :2] - [OX, OY]
                if any(overlap(base, p) for p in parked):
                    hit = True
                    break
            if hit:
                out.append(f"{sub}/{m.stem}")
                n += 1
        per[sub] = n
    (D / "exclude_v2.txt").write_text("\n".join(out), encoding="utf-8")
    print("EXCLUDE_V2", json.dumps(per), flush=True)


if __name__ == "__main__":
    main()
