"""Second pass on the moving-camera sets after grey_v2_bg.py (2026-11-26, v2.1).

grey_v2_bg.py kept every pixel inside a labelled box, so a parked yard object standing IN FRONT of a labelled object
stayed visible and unlabelled there (the final audit counted ~16 % of parked regions mostly kept). Here each parked
region is greyed again, keeping only the pixels inside the boxes of labelled objects that are NEARER to the camera
than the parked object (those pixels show the labelled object; a nearer parked object would hide it anyway).
Distances: camera position (meta rig cam_t) to the centre of the parked prop box (yard_props.json) and to the centre
of each labelled object's 3D corners. Already-greyed pixels are untouched in effect (grey on grey).
Writes dataset/grey_v2_bg2_report.json.
"""
import json
import os

import cv2
import numpy as np

import grey_v2_bg as G
from common import Cam, ROOT

D = ROOT / "dataset"


def main():
    rep = {}
    for sub in ("synth2_v/train", "synth2_v/vtest"):
        n_img = n_fixed = n_reg = 0
        for m in sorted((D / sub / "meta").glob("*.json")):
            j = json.load(open(m, encoding="utf-8"))
            if j.get("grey_v2_bg2"):
                continue
            r = j["rig"]
            cam = Cam(r["cam_q"], r["cam_t"], r["K"])
            ct = np.asarray(r["cam_t"], float)
            objs = [(o["box"], float(np.linalg.norm(np.asarray(o["corners"], float).mean(0) - ct))) for o in j["objects"]]
            ip = D / sub / "images" / f"{m.stem}.jpg"
            img = cv2.imread(str(ip))[..., ::-1]
            out = img.copy()
            changed = False
            for p, (_, (x0, y0, x1, y1)) in zip(*_props_in_view(cam)):
                n_reg += 1
                dp = float(np.linalg.norm(p - ct))
                a, b, c, d = int(x0), int(y0), int(x1) + 1, int(y1) + 1
                near = np.zeros((d - b, c - a), bool)  # pixels of labelled objects in front of the parked one: keep
                far = np.zeros((d - b, c - a), bool)  # pixels grey_v2_bg kept for labelled objects BEHIND it: grey now
                for box, dist in objs:
                    bx0, by0, bx1, by1 = (int(v) for v in box)
                    sl = (slice(max(by0 - b, 0), max(by1 + 1 - b, 0)), slice(max(bx0 - a, 0), max(bx1 + 1 - a, 0)))
                    (near if dist < dp else far)[sl] = True
                todo = far & ~near
                if todo.any():
                    ring = img[max(b - 6, 0):d + 6, max(a - 6, 0):c + 6].reshape(-1, 3)
                    patch = out[b:d, a:c]
                    patch[todo] = np.median(ring, axis=0)
                    out[b:d, a:c] = patch
                    changed = True
                    n_fixed += 1
            if changed:
                cv2.imwrite(str(ip) + ".tmp.jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                os.replace(str(ip) + ".tmp.jpg", ip)
            j["grey_v2_bg2"] = dict(rule="keep only pixels of labelled objects nearer than the parked object")
            json.dump(j, open(str(m) + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(str(m) + ".tmp", m)
            n_img += 1
        rep[sub] = dict(images=n_img, parked_regions=n_reg, regions_greyed_further=n_fixed)
        print(sub, rep[sub], flush=True)
    json.dump(rep, open(D / "grey_v2_bg2_report.json", "w"), indent=1)


def _props_in_view(cam):
    """prop centres and their projected regions, same selection and order as grey_v2_bg.prop_boxes."""
    cents, regs = [], []
    for p in G.PROPS:
        mn, mx = np.array(p["min"]), np.array(p["max"])
        c, h = (mn + mx) / 2, (mx - mn) / 2 * (1 + G.GROW)
        P = np.array([[c[0] + a * h[0], c[1] + b * h[1], c[2] + z * h[2]] for a in (-1, 1) for b in (-1, 1) for z in (-1, 1)])
        u, v, z = cam.project(P)
        if (z <= 0.3).any() or u.max() < 0 or u.min() > 1920 or v.max() < 0 or v.min() > 1080:
            continue
        cents.append(c)
        regs.append((None, (max(u.min(), 0), max(v.min(), 0), min(u.max(), 1919), min(v.max(), 1079))))
    assert regs == G.prop_boxes(cam)
    return cents, regs


if __name__ == "__main__":
    main()
