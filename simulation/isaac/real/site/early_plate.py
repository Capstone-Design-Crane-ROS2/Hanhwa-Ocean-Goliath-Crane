"""Clean plate for the early rig pose (S01 0-25.7 s, before the rig was moved): per-pixel median over frames with
people masked (YOLO segmentation, dilated); pixels never clean are filled from the S08 plate warped through the
ground plane to that pose."""
import glob, os, sys, json, numpy as np
from PIL import Image, ImageFilter
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(D, "..", "tools"))
SRC = _BAGS_REAL
from ultralytics import YOLO
m = YOLO(os.path.join(D, "models", "yolo11x-seg.pt"))
fs = sorted(glob.glob(os.path.join(SRC, "S01*", "*", "color", "*.jpg")))
t0 = int(os.path.basename(fs[0])[:-4])
sel = [f for f in fs if (int(os.path.basename(f)[:-4]) - t0) / 1e9 < 25.5][::2]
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
pose = json.load(open(os.path.join(D, "early_pose.json")))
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
fill = wf * gain
alpha = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
alpha = np.where(hole[..., None], 1.0, alpha)
plate = plate * (1 - alpha) + fill * alpha
nok = hole & ~ok
if nok.any():
    plate = cv2.inpaint(plate.clip(0, 255).astype(np.uint8), nok.astype(np.uint8), 9, cv2.INPAINT_TELEA).astype(float)
Image.fromarray(plate.clip(0, 255).astype(np.uint8)).save(os.path.join(D, "plate_early.png"))
Image.fromarray((hole * 255).astype(np.uint8)).save(os.path.join(D, "plate_early_holes.png"))
print(len(sel), "frames; hole pixels", int(hole.sum()), "filled from warped S08 (", int((hole & ~ok).sum()), "outside S08 view)")
