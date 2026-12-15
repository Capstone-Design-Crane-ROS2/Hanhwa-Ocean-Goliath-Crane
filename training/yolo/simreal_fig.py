"""results/simreal_fig.png: a real holdout frame next to its Isaac twin (same instant) + mAP50-95 real vs Isaac per model."""
import glob, json, os
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT
plt.rcParams["font.family"] = "Malgun Gothic"
R = json.load(open(ROOT / "results" / "simreal.json", encoding="utf-8"))["transfer"]
D = ROOT / "dataset"
name = sorted(os.listdir(D / "real19" / "holdout" / "images"))[140]
a = cv2.imread(str(D / "real19" / "holdout" / "images" / name))[..., ::-1]
b = cv2.imread(str(D / "simreal" / "twin_teacher" / "images" / name))[..., ::-1]
INK, INK2, SURF, C1, C2 = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6", "#eb6834"
fig = plt.figure(figsize=(14, 7.2), facecolor=SURF)
for k, (im, t) in enumerate(((a, "실제 (D435i)"), (b, "Isaac 쌍둥이 (같은 순간)"))):
    ax = fig.add_axes([0.02 + k * 0.33, 0.47, 0.31, 0.48]); ax.imshow(im); ax.set_axis_off()
    ax.set_title(t, color=INK, fontsize=13, loc="left")
ax = fig.add_axes([0.72, 0.52, 0.26, 0.40]); ax.set_facecolor(SURF)
ax.set_title("검출 재현 (같은 순간, YOLO v3)", color=INK, fontsize=12, loc="left")
p = json.load(open(ROOT / "results" / "simreal.json", encoding="utf-8"))["paired"]["yolo_v3"]
ax.text(0, 0.62, f"{p['twin_recall_of_real']*100:.1f} %", fontsize=34, color=INK); ax.text(0, 0.45, "실제 검출 중 Isaac에서도 나온 비율", fontsize=11, color=INK2)
ax.text(0, 0.18, f"{p['twin_precision']*100:.1f} %", fontsize=22, color=INK); ax.text(0, 0.05, "Isaac 검출 중 실제와 맞는 비율", fontsize=11, color=INK2)
ax.set_axis_off()
models = [("coco_zero_shot", "COCO (학습 안 함)"), ("R_real_only", "실제만 학습"), ("S_isaac_only", "Isaac만 학습"), ("SR_real_isaac", "실제+Isaac"), ("yolo_v3", "YOLO v3 (최종)")]
ax = fig.add_axes([0.16, 0.07, 0.80, 0.32]); ax.set_facecolor(SURF)
y = np.arange(len(models))[::-1]; h = 0.36
vr = [R[m]["real_hold"]["mAP50_95"] for m, _ in models]; vi = [R[m]["twin_teacher"]["mAP50_95"] for m, _ in models]
for yy, v1, v2 in zip(y, vr, vi):  # dot plot: the axis does not start at 0, so no bars
    ax.plot([v1, v2], [yy, yy], color="#c9c8c2", lw=2, zorder=1)
ax.scatter(vr, y, s=90, color=C1, label="실제 영상", zorder=3, edgecolors=SURF, linewidths=2)
ax.scatter(vi, y, s=90, color=C2, label="Isaac 영상", zorder=3, edgecolors=SURF, linewidths=2)
for yy, v1, v2 in zip(y, vr, vi):
    lo, hi = (v1, v2) if v1 < v2 else (v2, v1)
    ax.text(lo - 0.004, yy, f"{lo:.3f}", va="center", ha="right", fontsize=10, color=INK)
    ax.text(hi + 0.004, yy, f"{hi:.3f}", va="center", ha="left", fontsize=10, color=INK)
ax.set_yticks(y, [n for _, n in models], fontsize=11, color=INK)
ax.set_xlim(0.84, 0.98); ax.set_ylim(-0.6, len(models) - 0.4); ax.tick_params(axis="x", colors=INK2, labelsize=10); ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#d6d5d0"); ax.grid(axis="x", color="#ecebe7", lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("mAP50-95 (S06·S07 홀드아웃, 같은 순간·같은 라벨 방식)", color=INK2, fontsize=10)
ax.legend(loc="lower right", frameon=False, fontsize=10, labelcolor=INK)
fig.text(0.02, 0.41, "Isaac만 학습 → 실제: -0.045 (실제 학습의 95.5 %)", fontsize=13, color=INK)
fig.savefig(ROOT / "results" / "simreal_fig.png", dpi=130, facecolor=SURF)
print("ok", name)
