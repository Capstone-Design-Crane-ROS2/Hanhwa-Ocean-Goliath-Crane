"""Clean background plates from the empty-field scenario S08 (per-pixel median over ~300 frames spread over
the scene), plus a brightness trend over the whole recording (sun/sky change check)."""
import glob, os, numpy as np
from PIL import Image
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
D = os.path.dirname(os.path.abspath(__file__))
SRC = _BAGS_REAL
def frames(s):
    return sorted(glob.glob(os.path.join(SRC, s + "*", "*", "color", "*.jpg")))
f8 = frames("S08")
pick = f8[::6]
A = np.stack([np.asarray(Image.open(p)) for p in pick]).astype(np.uint8)
plate = np.median(A, axis=0).astype(np.uint8)
Image.fromarray(plate).save(os.path.join(D, "plate_s08.png"))
print("S08 plate from", len(pick), "frames")
# brightness trend
for s in ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09"]:
    fs = frames(s)
    m = [np.asarray(Image.open(p).reduce(8)).reshape(-1, 3).mean(0) for p in fs[::max(1, len(fs) // 6)]]
    print(s, np.round(np.mean(m, 0), 1), "range of mean luma", round(min(x.mean() for x in m), 1), round(max(x.mean() for x in m), 1))
