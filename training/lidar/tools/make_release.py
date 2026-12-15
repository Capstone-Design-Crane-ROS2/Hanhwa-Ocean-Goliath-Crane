"""Build the release files from runs/*/best.pt, check they hold no local path or secret, and check that
release/lidar_models.py gives the same output as the training code on every original holdout frame (CPU).
Run: PYTHONPATH=pylibs ../capstone_yolo/venv/Scripts/python.exe tools/make_release.py"""
import hashlib
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "release")]
import det_lib as D  # noqa: E402
import eval_all as E  # noqa: E402
import lcommon as L  # noqa: E402
import lidar_models as LM  # noqa: E402
import train_cls as A  # noqa: E402

DAY = "20261108"
REL = ROOT / "release"
RUNS = Path(os.environ.get("RUNS", str(ROOT / "runs")))  # override only for a dry run
OUTD = Path(os.environ.get("OUTD", str(REL)))
CLS_OUT, DET_OUT = OUTD / f"lidar_cluster_cls_{DAY}.pt", OUTD / f"lidar_det_{DAY}.pt"

ca = torch.load(RUNS / "cls" / "best.pt", map_location="cpu")
cb = torch.load(RUNS / "det" / "best.pt", map_location="cpu")
torch.save(dict(model={k: v.float() if v.is_floating_point() else v for k, v in ca["model"].items()},
                classes=[str(c) for c in ca["classes"]], npts=int(A.NPTS), keep=int(A.KEEP)), CLS_OUT)
torch.save(dict(model={k: v.float() if v.is_floating_point() else v for k, v in cb["model"].items()},
                classes=[str(c) for c in cb["classes"]], range=float(D.RANGE), cell=float(D.CELL), zb=[float(v) for v in D.ZB], stride=int(D.STRIDE)), DET_OUT)

# the local user name and the GitHub login (env GITHUB_LOGIN) are read at run time instead of being written here
LOCAL_NAMES = tuple(x.encode() for x in (os.path.basename(os.path.expanduser("~")), os.environ.get("GITHUB_LOGIN", "")) if x)
BAD = LOCAL_NAMES + (b"Users", b"capstone", b"ghp_", b"github_pat", b"C:\\", b"C:/", b"/home/")
hits = []
for p in (CLS_OUT, DET_OUT):
    z = zipfile.ZipFile(p)
    for n in z.namelist():
        if "/data/" in n and not n.endswith("data.pkl"):
            continue  # raw tensor bytes
        d = z.read(n)
        hits += [(p.name, n, b) for b in BAD if b in d]
src = (REL / "lidar_models.py").read_bytes()
hits += [("lidar_models.py", "", b) for b in BAD if b in src]
assert not hits, hits

cm = A.PointNet()
cm.load_state_dict(ca["model"])
cm.eval()
dm = D.Det()
dm.load_state_dict(cb["model"])
dm.eval()
rc, rd = LM.ClusterClassifier(str(CLS_OUT)), LM.Detector(str(DET_OUT))
assert rc.classes == L.CLASSES + ["background"] and rd.classes == L.CLASSES
n_cl = n_det = 0
for f in sorted((ROOT / "data" / "prep" / "real" / "holdout").glob("*.npz")):
    z = np.load(f)
    world, cluster, s = z["points"].astype(np.float64), z["cluster"], z["sensor"]
    n = len(z["cluster_label"])
    if n:
        x, g = E.cls_inputs(world, cluster, n, s)
        with torch.no_grad():
            p0 = cm(x, g).softmax(1).numpy()
        names, p1 = rc([world[cluster == i] for i in range(n)], s)
        assert np.allclose(p0, p1, atol=1e-5) and names == [rc.classes[k] for k in p0.argmax(1)], f.name
        n_cl += n
    pts, _, _, _ = D.load_frame(f)
    with torch.no_grad():
        d0 = D.decode(dm(D.rasterize([pts], "cpu")), 0.3)[0]
    d1 = rd(z["points"], s, 0.3)
    d1[:, 2:4] -= s[:2]
    assert d0.shape == d1.shape and np.allclose(d0, d1, atol=1e-4), f.name
    n_det += len(d0)
print("same output on holdout: clusters", n_cl, "detections", n_det)
for p in (CLS_OUT, DET_OUT, REL / "lidar_models.py"):
    print(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
print("RELEASE_FILES_OK")
