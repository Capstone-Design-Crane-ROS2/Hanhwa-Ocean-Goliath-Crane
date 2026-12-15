"""Per-scenario background plates for the final rig pose: per-pixel median of that scenario's own frames with every
tracked person masked out (projected body column, generous margin), so the plate holds what was really static in that
scenario (cart, bags, untracked people who stood still) and nothing from other scenarios (plate_s08 had a person at the
left edge who was only there in S08). Pixels covered in too few frames come from plate_s08 (gain-matched locally).
The overall level is matched to plate_s08, whose lighting calibration (DOME) the renders use.

python real/site/plate_scen.py [S02 ...]  -> real/site/plate_<sxx>.png
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(D)
sys.path.insert(0, R)
import refine_tracks as rt  # noqa: E402  (projection + rig pose helpers)
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))

SRC = _BAGS_REAL
rp = json.load(open(os.path.join(R, "rig_pose.json")))
T_STEADY = rp.get("move_end_ns", 0) + 300_000_000  # final rig pose from here on


def plate_for(scen, n_pick=220, ref_name="plate_s08.png", n_lo=6, n_hi=12):
    tr = json.load(open(os.path.join(R, "tracks_refined", scen + ".json"), encoding="utf-8"))
    files = sorted(glob.glob(os.path.join(SRC, scen + "*", "*", "color", "*.jpg")))
    files = [f for f in files if int(os.path.basename(f)[:-4]) > T_STEADY]
    pick = files[:: max(1, len(files) // n_pick)]
    people = []
    for p in tr["people"]:
        S = np.array([s[:3] for s in p["samples"]], float)
        people.append((S, p["segments"], float(p.get("height_m", 1.7))))
    stack = np.zeros((len(pick), 720, 1280, 3), np.uint8)
    valid = np.zeros((len(pick), 720, 1280), bool)
    for k, f in enumerate(pick):
        t = int(os.path.basename(f)[:-4])
        stack[k] = np.asarray(Image.open(f).convert("RGB"))
        m = np.ones((720, 1280), bool)
        for S, segs, H in people:
            if not any(g0 - 0.2e9 <= t <= g1 + 0.2e9 for g0, g1 in segs):
                continue
            x, y = np.interp(t, S[:, 0], S[:, 1]), np.interp(t, S[:, 0], S[:, 2])
            b, _ = rt.proj_box(x, y, -0.05, H + 0.3, t, half=0.55)
            if b is None:
                continue
            u0, v0, u1, v1 = (int(np.floor(b[0])) - 12, int(np.floor(b[1])) - 12, int(np.ceil(b[2])) + 12, int(np.ceil(b[3])) + 12)
            m[max(v0, 0):max(min(v1, 720), 0), max(u0, 0):max(min(u1, 1280), 0)] = False
        valid[k] = m
    # per-frame exposure / sky-light normalisation before the median: medians over different time subsets otherwise
    # left brighter / darker rectangular patches (S06, S07 in v3)
    ref0 = np.median(stack[:, ::8, ::8].astype(np.float32), axis=0)
    for k in range(len(pick)):
        v_ = valid[k, ::8, ::8]
        if v_.sum() > 500:
            g_ = np.median(stack[k, ::8, ::8][v_].astype(np.float32) / np.maximum(ref0[v_], 1.0), axis=0)
            stack[k] = np.clip(stack[k].astype(np.float32) / g_, 0, 255).astype(np.uint8)
    n = valid.sum(0)
    out = np.zeros((720, 1280, 3), np.float32)
    # masked median, row block by row block (memory)
    for r0 in range(0, 720, 48):
        A = stack[:, r0:r0 + 48].astype(np.float32)
        V = valid[:, r0:r0 + 48]
        A[~V] = np.nan
        out[r0:r0 + 48] = np.nanmedian(A, axis=0) if V.any() else 0
    ref = np.asarray(Image.open(os.path.join(D, ref_name)).convert("RGB")).astype(np.float32)
    good = n >= n_hi
    ref8 = np.asarray(Image.open(os.path.join(D, "plate_s08.png")).convert("RGB")).astype(np.float32)
    gain = np.array([np.median(out[..., c][good] / np.maximum(ref8[..., c][good], 1)) for c in range(3)])
    out = out / gain  # overall level of plate_s08 (the lighting calibration)
    # fill the rarely seen pixels from plate_s08 with a smooth local gain
    from scipy.ndimage import gaussian_filter
    w = gaussian_filter(good.astype(np.float32), 25)
    fill = np.empty_like(out)
    for c in range(3):
        num = gaussian_filter(np.where(good, out[..., c], 0), 25)
        den = gaussian_filter(np.where(good, ref[..., c], 0), 25)
        lg = np.where(w > 0.05, num / np.maximum(den, 1e-3), 1.0)
        fill[..., c] = ref[..., c] * np.clip(lg, 0.7, 1.4)
    alpha = gaussian_filter(np.clip((n - n_lo) / float(n_hi - n_lo), 0, 1), 8)[..., None]  # blend, feathered
    out = np.where(np.isnan(out), fill, out)
    out = alpha * out + (1 - alpha) * fill
    img = np.clip(out, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(os.path.join(D, f"plate_{scen.lower()}.png"))
    return dict(frames=len(pick), gain=gain.round(3).tolist(), filled_frac=float((n < 12).mean()))


if __name__ == "__main__":
    # crowded scenarios (people standing still) leave holes: fill them from the nearest complete plate in time
    # (the wet patches on the ground dry over the recording; plate_s08 is minutes later)
    REF = {"S02": "plate_s04.png", "S03": "plate_s04.png", "S05": "plate_s04.png"}
    for s in sys.argv[1:] or [f"S0{i}" for i in range(2, 10)]:
        lo_hi = (25, 50) if s in ("S02", "S05") else (6, 12)  # few-sample medians there kept ghosts of the standing crowd
        print(s, plate_for(s, ref_name=REF.get(s, "plate_s08.png"), n_lo=lo_hi[0], n_hi=lo_hi[1]), flush=True)
