"""Sim-to-real prep (2026-11-29), after the Isaac v8.1 rebuild of S03 S06 S07 S08.

1. isaac19 refresh: the S03/S08 (train) and S06/S07 (holdout_sim) Isaac frames are re-extracted from the v8.1 bags, run
   through the same teacher and labelled with the same rule as build_real19.py. The v8 copies YOLO v3 was trained on are
   moved to dataset/isaac19_v8/ first, so v3's exact training set stays reproducible.
2. simreal/twin_teacher: the S06/S07 Isaac twins at the real-holdout instants (stride 3), labelled with the REAL rule
   (teacher ensemble, same thresholds, same greyed ignore regions). Real holdout and this set then share one label
   convention, so a score difference between them is the image gap, not a label-rule gap.

  set PYTHONPATH=<repo>\\training\\lidar\\pylibs
  venv\\Scripts\\python.exe simreal_prep.py
"""
import glob
import json
import os
import shutil

import cv2

import build_real19 as br
from build_real import ignore_regions

D = br.D
REFRESH = {"S03": "train", "S08": "train", "S06": "holdout_sim", "S07": "holdout_sim"}
TWIN = D / "simreal" / "twin_teacher"


def extract(sc, bag, sub, st, off):
    os.makedirs(D / sub / "images", exist_ok=True)
    k = n = 0
    for _, _, _, _, b in br.bio.iter_messages(bag, [br.bio.T_IMAGE]):
        if k % st == off:
            im = br.bio.decode_image(b)
            assert im["image"].shape == (br.H, br.W, 3)
            cv2.imwrite(str(D / sub / "images" / f"{sc}_{im['stamp_ns']}.jpg"), im["image"][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
        k += 1
    return n


def teacher(files):
    from ultralytics import YOLO
    raw = {}
    for mp, tta in br.MODELS:
        m, key = YOLO(mp), os.path.basename(mp)
        for f in files:
            r = m.predict(f, imgsz=1280, conf=0.1, classes=[0], augment=tta, verbose=False, device=0)[0]
            raw.setdefault(os.path.relpath(f, D).replace(os.sep, "/"), {})[key] = \
                [[round(float(v), 1) for v in b] + [round(float(c), 3)] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    return raw


def label(rel, pm, rule, isaac_frames=None):
    f = D / rel
    img = cv2.imread(str(f))[..., ::-1]
    fz = br.fuse(pm)
    if rule == "real":
        keep = [b for b, mc, n, bc in fz if mc >= 0.45 or (n >= 2 and bc >= 0.5)]
        ign = [b for b, mc, n, bc in fz if bc >= 0.25 and b not in keep]
    else:
        L = isaac_frames[os.path.basename(rel)[:-4].split("_")[1]]
        keep = [r[1:5] for r in L if r[5] >= 150 and r[4] - r[2] >= 14]
        ign = [r[1:5] for r in L if not (r[5] >= 150 and r[4] - r[2] >= 14)]
        ign += [b for b, mc, n, bc in fz if bc >= 0.5 and not any(min(b[2], g[2]) > max(b[0], g[0]) and min(b[3], g[3]) > max(b[1], g[1]) for g in [r[1:5] for r in L])]
    img2 = ignore_regions(img, [(None, b) for b in ign], keep)
    if img2 is not img:
        cv2.imwrite(str(f), img2[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    lab = f.parent.parent / "labels"
    os.makedirs(lab, exist_ok=True)
    (lab / (f.name[:-4] + ".txt")).write_text("\n".join(br.yl(b) for b in keep), encoding="utf-8")
    return len(keep), len(ign)


def main():
    sd = br.scen_dirs()
    new, stats = [], {}
    # 1. isaac19 refresh
    for sc, split in REFRESH.items():
        sub = "isaac19/" + split
        bak = D / "isaac19_v8" / split
        for kind in ("images", "labels"):
            os.makedirs(bak / kind, exist_ok=True)
            for p in glob.glob(str(D / sub / kind / f"{sc}_*")):
                shutil.move(p, bak / kind / os.path.basename(p))
        n = extract(sc, sd[sc][1], sub, *br.ISAAC_STRIDE[split])
        new += sorted(glob.glob(str(D / sub / "images" / f"{sc}_*.jpg")))
        print(sub, sc, n, "frames (v8 copies in", bak, ")", flush=True)
    # 2. twin_teacher
    if TWIN.exists():
        shutil.rmtree(TWIN)
    for sc in ("S06", "S07"):
        n = extract(sc, sd[sc][1], "simreal/twin_teacher", *br.STRIDE["holdout"])
        print("twin_teacher", sc, n, flush=True)
    twin = sorted(glob.glob(str(TWIN / "images" / "*.jpg")))
    real = sorted(os.path.basename(p) for p in glob.glob(str(D / "real19" / "holdout" / "images" / "*.jpg")))
    assert [os.path.basename(p) for p in twin] == real, "twin and real holdout instants differ"
    raw = teacher(new + twin)
    allraw = json.load(open(br.RAW))
    allraw.update({k: v for k, v in raw.items() if k.startswith("isaac19/")})
    json.dump(allraw, open(br.RAW, "w"))
    json.dump({k: v for k, v in raw.items() if k.startswith("simreal/")}, open(D / "simreal_twin_teacher_raw.json", "w"))
    isaac_lab = {sc: json.load(open(sd[sc][2]))["frames"] for sc in REFRESH}
    for rel, pm in sorted(raw.items()):
        sc = os.path.basename(rel).split("_")[0]
        rule = "real" if rel.startswith("simreal/") else "isaac"
        k, i = label(rel, pm, rule, isaac_lab.get(sc))
        s = stats.setdefault(rel.split("/images/")[0] + " " + sc, dict(images=0, boxes=0, ignored=0))
        s["images"] += 1; s["boxes"] += k; s["ignored"] += i
    json.dump(stats, open(D / "simreal_prep_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
