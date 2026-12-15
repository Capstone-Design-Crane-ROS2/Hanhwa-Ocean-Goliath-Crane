"""Second pass after fix_v2_labels.py (2026-11-26): parked yard objects (common.BACKGROUND).

fix_v2_labels.py dropped a parked object's label when a nearer placed object's BOX covered > 55 % of its box. A visual
check showed about half of those were still plainly visible (a box is mostly empty space around an arm or a lift), so
that rule is replaced here by a pixel test:
  * fixed camera (synth2/train): per weather, the empty yard is the per-pixel median of that weather's images (objects
    are placed at random, so the median is the empty scene with the parked objects in it). A parked object is hidden when
    > 50 % of its box differs from that plate (mean abs RGB difference > 25); 50 % chosen on a visual check of 20
    cases (covered by an excavator arm or a truck: 0.59-0.84; seen through a lift lattice or beside an arm: 0.00-0.41).
  * varied camera (synth2_v): no plate exists for a moving camera, so every parked object keeps its label, as generated.
Placed objects are not touched (fix_v2_labels.py already applied semi -> truck_empty, stacker unlabelled, hull depth).
Labels = parked objects kept + meta objects. Writes dataset/fix_v2_bg_report.json and plate previews.

  venv\\Scripts\\python.exe fix_v2_bg.py
"""
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image

import fix_v2_labels as F
from common import CID, Cam, ROOT, yolo_line

D = ROOT / "dataset"
PER_WEATHER, DIFF, SHARE = 80, 25.0, 0.5


def main():
    rep = dict(fixed=dict(kept=0, hidden=0), varied=dict(kept=0), plates={})
    # fixed camera: per-weather plates
    sub = "synth2/train"
    metas = sorted((D / sub / "meta").glob("*.json"))
    byw = defaultdict(list)
    info = {}
    for m in metas:
        j = json.load(open(m, encoding="utf-8"))
        assert j.get("fixed_v2"), m
        byw[j["weather"]].append(m.stem)
        info[m.stem] = j
    plates = {}
    rng = np.random.default_rng(0)
    for w, names in byw.items():
        pick = rng.choice(names, min(PER_WEATHER, len(names)), replace=False)
        stack = np.stack([np.asarray(Image.open(D / sub / "images" / f"{n}.jpg").convert("RGB")) for n in pick])
        plates[w] = np.median(stack, axis=0).astype(np.float32)
        Image.fromarray(plates[w].astype(np.uint8)).resize((960, 540)).save(D / f"_plate_{len(plates):02d}.jpg")
        rep["plates"][w] = dict(images=len(names), used=len(pick), preview=f"_plate_{len(plates):02d}.jpg")
        del stack
    for n, j in info.items():
        r = j["rig"]
        cam = Cam(r["cam_q"], r["cam_t"], r["K"])
        img = np.asarray(Image.open(D / sub / "images" / f"{n}.jpg").convert("RGB")).astype(np.float32)
        P = plates[j["weather"]]
        lines = []
        for c, b, _ in F.bg_list(cam):
            x0, y0, x1, y1 = (int(v) for v in b)
            roi = np.abs(img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] - P[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]).mean(2)
            if roi.size and float((roi > DIFF).mean()) > SHARE:
                rep["fixed"]["hidden"] += 1
                continue
            rep["fixed"]["kept"] += 1
            lines.append(yolo_line(CID[c], b))
        lines += [yolo_line(CID[o["cls"]], o["box"]) for o in j["objects"]]
        tmp = D / sub / "labels" / f"{n}.txt.tmp"
        tmp.write_text("\n".join(lines))
        os.replace(tmp, D / sub / "labels" / f"{n}.txt")
    # varied camera: every parked object labelled, as generated
    for sub in ("synth2_v/train", "synth2_v/vtest"):
        for m in sorted((D / sub / "meta").glob("*.json")):
            j = json.load(open(m, encoding="utf-8"))
            assert j.get("fixed_v2"), m
            r = j["rig"]
            cam = Cam(r["cam_q"], r["cam_t"], r["K"])
            bg = [yolo_line(CID[c], b) for c, b, _ in F.bg_list(cam)]
            rep["varied"]["kept"] += len(bg)
            lines = [yolo_line(CID[o["cls"]], o["box"]) for o in j["objects"]] + bg
            tmp = D / sub / "labels" / f"{m.stem}.txt.tmp"
            tmp.write_text("\n".join(lines))
            os.replace(tmp, D / sub / "labels" / f"{m.stem}.txt")
    json.dump(rep, open(D / "fix_v2_bg_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("FIX_V2_BG", json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
