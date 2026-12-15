"""Copy best.pt keeping only what inference needs, so no local path or training metadata goes public."""
import sys, torch
src, dst = sys.argv[1:3]
c = torch.load(src, map_location="cpu", weights_only=False)
m = c["ema"] or c["model"]
m.args = {k: v for k, v in (getattr(m, "args", {}) or {}).items() if k in ("imgsz", "task", "nms", "max_det", "conf", "iou", "single_cls", "agnostic_nms")} if isinstance(getattr(m, "args", {}), dict) else {"imgsz": 960, "task": "detect"}
for a in ("yaml_file",):
    if hasattr(m, a): setattr(m, a, None)
if isinstance(getattr(m, "yaml", None), dict):
    m.yaml.pop("yaml_file", None)
torch.save({"model": m.half(), "ema": None, "epoch": -1, "best_fitness": None, "optimizer": None, "updates": None, "train_args": {"imgsz": 960, "task": "detect"}, "license": c.get("license"), "version": c.get("version")}, dst)
