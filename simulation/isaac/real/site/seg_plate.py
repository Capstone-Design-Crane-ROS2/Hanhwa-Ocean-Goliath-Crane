"""Clean plate for a steady rig pose segment: per-pixel median over its frames with people masked (YOLO
segmentation, dilated); pixels never clean are filled from the S08 plate warped through the ground plane to that
pose (local gain matched, feathered).
  python site/seg_plate.py <name> <t0_s> <t1_s> <yaw> <dx> <dy>   (seconds from the recording start)
  -> site/plate_<name>.png, site/<name>_pose.json"""
import glob, os, sys, json, numpy as np
from PIL import Image, ImageFilter
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(D, "..", "tools"))
SRC = _BAGS_REAL
from ultralytics import YOLO
m = YOLO(os.path.join(D, "models", "yolo11x-seg.pt"))
NAME, T0S, T1S = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
pose = dict(yaw=float(sys.argv[4]), dx=float(sys.argv[5]), dy=float(sys.argv[6]), t0_s=T0S, t1_s=T1S)
json.dump(pose, open(os.path.join(D, NAME + "_pose.json"), "w"), indent=1)
fs = sorted(glob.glob(os.path.join(SRC, "S01*", "*", "color", "*.jpg"))) + sorted(glob.glob(os.path.join(SRC, "S02*", "*", "color", "*.jpg")))
t0 = int(os.path.basename(fs[0])[:-4])
sel = [f for f in fs if T0S <= (int(os.path.basename(f)[:-4]) - t0) / 1e9 < T1S]
sel = sel[::max(1, len(sel) // 140)]
imgs, masks = [], []
for i in range(0, len(sel), 16):
    batch = sel[i:i + 16]
    res = m.predict(batch, classes=[0], conf=0.15, imgsz=1280, verbose=False, retina_masks=True)
    for f, r in zip(batch, res):
        a = np.asarray(Image.open(f))
        mk = np.zeros(a.shape[:2], bool)
        if r.masks is not None:
            mk = r.masks.data.cpu().numpy().any(0)
        mk = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(21))) > 0
        imgs.append(a); masks.append(mk)
A = np.stack(imgs).astype(np.float32); M = np.stack(masks)
A[M] = np.nan
plate = np.nanmedian(A, 0); cnt = (~M).sum(0)
import view_warp as vw
s08 = np.asarray(Image.open(os.path.join(D, "plate_s08.png")))
w, ok = vw.warp(s08, pose["yaw"], pose["dx"], pose["dy"])
hole = cnt < max(3, int(0.2 * len(imgs)))
plate = np.where(np.isnan(plate), 0, plate)
import cv2
hole = np.asarray(Image.fromarray(hole.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))) > 0
# fill from the warped S08 plate with a smooth local gain (exposure / light differences), feathered edge
valid = (~hole & ok).astype(np.float32)
wf = w.astype(np.float32)
num = cv2.GaussianBlur(plate.astype(np.float32) * valid[..., None], (0, 0), 25)
den = cv2.GaussianBlur(wf * valid[..., None], (0, 0), 25) + 1e-3
gain = np.clip(num / den, 0.6, 1.6)
fill = np.where(ok[..., None], wf * gain, plate)  # outside the S08 view there is nothing to warp
alpha = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
alpha = np.where(hole[..., None], 1.0, alpha) * ok[..., None]
plate = plate * (1 - alpha) + fill * alpha
nok = hole & ~ok
if nok.any():
    plate = cv2.inpaint(plate.clip(0, 255).astype(np.uint8), nok.astype(np.uint8), 9, cv2.INPAINT_TELEA).astype(float)
Image.fromarray(plate.clip(0, 255).astype(np.uint8)).save(os.path.join(D, "plate_" + NAME + ".png"))
Image.fromarray((hole * 255).astype(np.uint8)).save(os.path.join(D, "plate_" + NAME + "_holes.png"))
print(len(sel), "frames; hole pixels", int(hole.sum()), "filled from warped S08 (", int((hole & ~ok).sum()), "outside S08 view)")
