"""v1 (22 classes, released 2026-11-08) vs v2 (23 classes, 2026-11-25) LiDAR models on the SAME v2 frames, scored once
with eval_all.py's rules. Sets: real_v2/holdout (1st release, S7 whole), b2/holdout (2nd release S06 S10; split in training/yolo/b2_data.SPLIT),
synth2_v/vtest (Isaac only). None of these frames is in a v2 train or tune source (checked).
The v1 models never output large_vehicle: their outputs are padded with an impossible large_vehicle score.

  set PYTHONPATH=pylibs
  ../yolo/venv/Scripts/python.exe eval_v2.py
"""
import json
import os

import torch
import torch.nn as nn

os.environ["V2"] = "1"
import det_lib as D  # noqa: E402
import eval_all as E  # noqa: E402
import lcommon as L  # noqa: E402
import train_cls as A  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training", "yolo")))

SETS = {"holdout_1st": ["real_v2/holdout"], "holdout_2nd": ["b2/holdout"], "vtest_isaac": ["synth2_v/vtest"]}
E.SCEN.update({"b2_S06": "2차 S06 대형 차량", "b2_S08": "2차 S08 사람 횡단", "b2_S10": "2차 S10 크레인 이동", "s99_": "Isaac 다양화"})
LV = L.CLASSES.index("large_vehicle")
E.SKIP = set(open(os.path.join(_YOLO_DIR, "dataset", "exclude_v2.txt"), encoding="utf-8").read().splitlines())


class PadCls(nn.Module):
    """v1 classifier: 22 classes + background -> v2 layout (large_vehicle never chosen, background last)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, g):
        o = self.m(x, g)
        return torch.cat([o[:, :LV], torch.full_like(o[:, :1], -1e9), o[:, LV:]], 1)


class PadDet(nn.Module):
    """v1 detector: heatmap gets an empty large_vehicle channel."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        hm, reg = self.m(x)
        return torch.cat([hm[:, :LV], torch.full_like(hm[:, :1], -50.0), hm[:, LV:]], 1), reg


def load(tag, dev):
    if tag == "v1":
        nc_d, nc_a = D.NC, A.NC
        D.NC, A.NC = LV, LV + 1  # build with the old head sizes
        cm, dm = A.PointNet(), D.Det()
        D.NC, A.NC = nc_d, nc_a
        cm.load_state_dict(torch.load(L.ROOT / "runs" / "cls" / "best.pt", map_location=dev)["model"])
        dm.load_state_dict(torch.load(L.ROOT / "runs" / "det" / "best.pt", map_location=dev)["model"])
        cm, dm = PadCls(cm), PadDet(dm)
    else:
        cm, dm = A.PointNet(), D.Det()
        cm.load_state_dict(torch.load(L.ROOT / "runs" / "cls_v2" / "best.pt", map_location=dev)["model"])
        dm.load_state_dict(torch.load(L.ROOT / "runs" / "det_v2" / "best.pt", map_location=dev)["model"])
    return cm.to(dev).eval(), dm.to(dev).eval()


def main():
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    used = set()
    for src in A.SOURCES["train"] + A.SOURCES["tune"]:
        used |= {f.name for f in (E.P / src).glob("*.npz")}
    report = {}
    for tag in ("v1", "v2"):
        cm, dm = load(tag, dev)
        report[tag] = {}
        for name, dirs in SETS.items():
            names = {f.name for d in dirs for f in (E.P / d).glob("*.npz") if f"{d}/{f.stem}" not in E.SKIP}
            assert names and not (names & used), (name, len(names), len(names & used))
            rows, frames, dets, gts = E.run(dirs, cm, dm, dev)
            report[tag][name] = E.summarize(rows, frames, dets, gts)
            print(tag, name, json.dumps(report[tag][name]["all"], ensure_ascii=False), flush=True)
    E.OUT.mkdir(exist_ok=True)  # results/ is git-ignored; eval_all.py may not have run first
    json.dump(report, open(E.OUT / "eval_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("EVAL_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
