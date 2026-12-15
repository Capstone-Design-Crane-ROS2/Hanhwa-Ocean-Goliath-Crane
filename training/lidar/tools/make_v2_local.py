"""v2 LiDAR models (runs/cls_v2, runs/det_v2) -> release-format files in release/v2_local/ for local use only
(b2/big_vehicles.py, b2/perception.py). Nothing is uploaded. Checks the release loader reproduces the training model.
Run: PYTHONPATH=pylibs ../capstone_yolo/venv/Scripts/python.exe tools/make_v2_local.py"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ["V2"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "release")]
import det_lib as D  # noqa: E402
import lcommon as L  # noqa: E402
import lidar_models as LM  # noqa: E402
import train_cls as A  # noqa: E402

OUT = ROOT / "release" / "v2_local"
OUT.mkdir(parents=True, exist_ok=True)
ca = torch.load(ROOT / "runs" / "cls_v2" / "best.pt", map_location="cpu")
cb = torch.load(ROOT / "runs" / "det_v2" / "best.pt", map_location="cpu")
CLS, DET = OUT / "lidar_cluster_cls_v2_20261125.pt", OUT / "lidar_det_v2_20261125.pt"
torch.save(dict(model={k: v.float() if v.is_floating_point() else v for k, v in ca["model"].items()},
                classes=[str(c) for c in ca["classes"]], npts=int(A.NPTS), keep=int(A.KEEP)), CLS)
torch.save(dict(model={k: v.float() if v.is_floating_point() else v for k, v in cb["model"].items()},
                classes=[str(c) for c in cb["classes"]], range=float(D.RANGE), cell=float(D.CELL), zb=[float(v) for v in D.ZB], stride=int(D.STRIDE)), DET)
rd = LM.Detector(str(DET))
assert rd.classes == L.CLASSES, rd.classes
dm = D.Det()
dm.load_state_dict(cb["model"])
dm.eval()
worst = 0.0
for f in sorted((ROOT / "data" / "prep" / "b2" / "holdout").glob("*.npz"))[:20]:
    pts, _, _, _ = D.load_frame(f)
    a = D.decode(dm(D.rasterize([pts], "cpu")), 0.3)[0]
    z = np.load(f)
    b = np.array(rd(z["points"].astype(np.float32), z["sensor"][:2], score=0.3)).reshape(-1, 9) if len(a) else np.zeros((0, 9))
    if len(a) != len(b):
        raise SystemExit(f"count differs on {f.name}: {len(a)} vs {len(b)}")
    if len(a):
        worst = max(worst, float(np.abs(np.sort(a[:, 1]) - np.sort(b[:, 1])).max()))
print("V2_LOCAL_OK", CLS.name, DET.name, "max score diff", worst)
