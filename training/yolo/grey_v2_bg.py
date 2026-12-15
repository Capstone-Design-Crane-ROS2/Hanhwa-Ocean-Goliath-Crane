"""Parked yard objects in the moving-camera Isaac sets (synth2_v/train, synth2_v/vtest), 2026-11-26.

common.BACKGROUND was measured from the fixed recording camera: its positions are close, but cars and forklifts have
length and width swapped (dataset/yard_props.json, dumped from the Isaac stage by gen_synth2.py --dump-props, gives the
exact world boxes). In the fixed view the label boxes still sit on the objects (checked); once the camera moves they
drift off (labels on the hull's lower band next to the car). And the moving set has no depth to judge occlusion.
So in the moving set the parked objects are handled like the real images do it (build_real.ignore_regions): not
labelled, their exact projected boxes (+10 %) greyed out with the surrounding median (as build_real.ignore_regions),
but pixels inside a labelled box are kept, so a placed object in front stays intact and a parked one next to it is
still hidden. Labels = the placed objects of the meta only. Images are rewritten in place (regenerable with
gen_synth2.py, same seeds). Writes dataset/grey_v2_bg_report.json.
"""
import json
import os

import cv2
import numpy as np

from common import CID, Cam, ROOT, yolo_line

D = ROOT / "dataset"
PROPS = json.load(open(D / "yard_props.json"))["props"]
GROW = 0.10


def prop_boxes(cam):
    out = []
    for p in PROPS:
        mn, mx = np.array(p["min"]), np.array(p["max"])
        c, h = (mn + mx) / 2, (mx - mn) / 2 * (1 + GROW)
        P = np.array([[c[0] + a * h[0], c[1] + b * h[1], c[2] + z * h[2]] for a in (-1, 1) for b in (-1, 1) for z in (-1, 1)])
        u, v, z = cam.project(P)
        if (z <= 0.3).any() or u.max() < 0 or u.min() > 1920 or v.max() < 0 or v.min() > 1080:
            continue
        out.append((None, (max(u.min(), 0), max(v.min(), 0), min(u.max(), 1919), min(v.max(), 1079))))
    return out


def grey(img, regions, labelled):
    out = img.copy()
    keep = np.zeros(img.shape[:2], bool)
    for b in labelled:
        x0, y0, x1, y1 = (int(v) for v in b)
        keep[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] = True
    for _, (x0, y0, x1, y1) in regions:
        a, b, c, d = int(x0), int(y0), int(x1) + 1, int(y1) + 1
        ring = img[max(b - 6, 0):d + 6, max(a - 6, 0):c + 6].reshape(-1, 3)
        sl = (slice(b, d), slice(a, c))
        m = ~keep[sl]
        patch = out[sl]
        patch[m] = np.median(ring, axis=0)
        out[sl] = patch
    return out


def main():
    rep = {}
    for sub in ("synth2_v/train", "synth2_v/vtest"):
        n_img = n_reg = n_lab_removed = 0
        for m in sorted((D / sub / "meta").glob("*.json")):
            j = json.load(open(m, encoding="utf-8"))
            if j.get("grey_v2_bg"):
                continue
            r = j["rig"]
            cam = Cam(r["cam_q"], r["cam_t"], r["K"])
            objs = j["objects"]
            lines = [yolo_line(CID[o["cls"]], o["box"]) for o in objs]
            lp = D / sub / "labels" / f"{m.stem}.txt"
            old = [l for l in lp.read_text().split("\n") if l]
            n_lab_removed += len(old) - len(lines)
            regions = prop_boxes(cam)
            ip = D / sub / "images" / f"{m.stem}.jpg"
            img = cv2.imread(str(ip))[..., ::-1]
            out = grey(img, regions, [o["box"] for o in objs])
            cv2.imwrite(str(ip) + ".tmp.jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            os.replace(str(ip) + ".tmp.jpg", ip)
            lp.write_text("\n".join(lines))
            j["grey_v2_bg"] = dict(regions=len(regions), props="dataset/yard_props.json", grow=GROW)
            json.dump(j, open(str(m) + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(str(m) + ".tmp", m)
            n_img += 1
            n_reg += len(regions)
        rep[sub] = dict(images=n_img, regions=n_reg, parked_labels_removed=n_lab_removed)
        print(sub, rep[sub], flush=True)
    json.dump(rep, open(D / "grey_v2_bg_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
