"""Raw (un-greyed) 11/19 frames straight from the S06/S07 bags: the exact holdout instants (raw19/holdout_same) and
other instants of the same scenarios (raw19/other, k % 3 == 1, every 8th of those)."""
import glob, os, sys, json
import cv2, numpy as np
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.environ.get("CAPSTONE_ISAAC", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "simulation", "isaac")))
_YOLO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(_ISAAC_DIR, "real")); sys.path.insert(0, _YOLO_DIR)
import build_real19 as br, bagio_real as bio
OUT = os.path.join(_YOLO_DIR, "results", "verify_v3", "raw19")
D = os.path.join(_YOLO_DIR, "dataset")
hold = {os.path.basename(p)[:-4] for p in glob.glob(D + r"\real19\holdout\images\*.jpg")}
os.makedirs(OUT + r"\holdout_same\images", exist_ok=True); os.makedirs(OUT + r"\other\images", exist_ok=True)
sd = br.scen_dirs(); diffs = {}
for sc in ("S06", "S07"):
    k = 0
    for _, topic, _, _, b in bio.iter_messages(sd[sc][0], [bio.T_IMAGE]):
        im = bio.decode_image(b); assert im["encoding"] == "rgb8"
        name = f"{sc}_{im['stamp_ns']}"
        bgr = np.ascontiguousarray(im["image"][..., ::-1])
        if name in hold:
            cv2.imwrite(OUT + rf"\holdout_same\images\{name}.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            ds = cv2.imread(D + rf"\real19\holdout\images\{name}.jpg")
            d = np.abs(ds.astype(int) - bgr.astype(int)).max(2)
            diffs[name] = dict(frac_px_changed_gt30=float((d > 30).mean()), max_diff=int(d.max()))
        elif k % 3 == 1 and (k // 3) % 8 == 0:
            cv2.imwrite(OUT + rf"\other\images\{name}.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        k += 1
v = np.array([x["frac_px_changed_gt30"] for x in diffs.values()])
print(len(diffs), "holdout frames; frames with >0.1% px changed by >30:", int((v > 0.001).sum()), "mean frac", v.mean(), "max", v.max())
json.dump(diffs, open(OUT + r"\greyed_vs_raw.json", "w"), indent=0)
print(len(glob.glob(OUT + r"\other\images\*.jpg")), "other frames")
